# EEG Representation Learning for Brain Signal Decoding — Report

**Question.** Can modern EEG representation models capture language information from EEG recorded during sentence
reading (ZuCo 1.0 / 2.0), and do these representations stay useful on unseen subjects, on the other dataset and under
degraded signal quality?

**Short answer.** No reliable sentence-level information transfers across people. Every EEG representation
we tested, including the pretrained EEG foundation model CBraMod and CBraMod adapted to ZuCo by self-supervised
learning, decodes sentences of **unseen subjects** no better than a **noise input that has the same length as the
real EEG**. The above-chance scores that all models reach come from **sentence length** (reading time), which a
3-number "duration only" baseline already captures better than any EEG model. The only EEG-specific signal we found
is **subject-specific**: band-power features beat their noise control once the decoder has seen other sentences from
the same person. The learned representations are strongly subject-identifying (60–92 % subject-ID accuracy, chance 6 %),
which explains why cross-subject transfer fails.

All numbers below come from `results/tables/*.csv`. Figures are in `results/figures/`.

---

## 1. Data collection and preparation

| | ZuCo 1.0 (NR) | ZuCo 2.0 (NR) |
|---|---|---|
| Subjects used | 12 (all) | 8 of 18 (the 8 smallest files; agreed subset because of disk space) |
| Sentence recordings kept | 3 347 | 2 521 |
| Unique sentences | 300 | 344 (50 also appear in ZuCo 1.0) |
| Median reading time | 5.9 s | 4.0 s |
| Sentences filling the 4 s window | 73 % | 50 % |

- Source: the authors' preprocessed `resultsXXX_NR.mat` files (sentence-level `rawData`, 105 channels, 500 Hz,
  already cleaned with Automagic + ICA by the ZuCo authors), streamed from OSF one subject at a time
  (`src/download_zuco.py`, `src/extract_zuco.py`; ZuCo 1.0 = MATLAB v7, ZuCo 2.0 = v7.3/HDF5).
- Kept per sentence: the text, EEG (resampled to 200 Hz), reading time, eye-tracking omission rate, and the authors'
  band-power features. Sentences the authors marked missing or shorter than 0.5 s were dropped (5 868 kept, 216–349 per
  subject).
- **Split (fixed in `src/common.py`, decided before any result):**
  - Subjects: ZuCo 1.0 — train ZAB, ZDM, ZGW, ZJN, ZJS, ZKH, ZMG, ZPH; validation ZJM; **test ZDN, ZKB, ZKW**.
    ZuCo 2.0 — train YAC, YFS, YHS, YRH, YSD; validation YAK; **test YDG, YDR**.
  - Sentences: 70 / 15 / 15 % of unique sentences (train / validation / test).
- **Two evaluation settings, both on unseen test subjects only:**
  - *Closed*: test subjects' EEG is matched to the correct sentence among **all** sentences of its dataset (300 / 344
    candidates). The decoder has seen other people read these sentences. This setting asks whether sentence-specific
    EEG transfers across people.
  - *Open*: unseen subjects **and** unseen sentences (41 / 55 candidates the decoder never saw). Success requires
    semantic content generalising through the sentence-embedding space (zero-shot).

## 2. EEG preprocessing (`src/preprocess.py`)

1. NaN → 0, linear detrend per channel.
2. 0.5–45 Hz zero-phase Butterworth band-pass (drift, 50 Hz line noise, muscle tail).
3. Common average reference.
4. Fixed **4 s window** from sentence onset (4 × 1 s patches for CBraMod); shorter sentences are zero-padded.
5. Per subject and channel: robust z-score (median / IQR over all that subject's sentences), clip to ±8.
   This removes subject-specific amplitude differences without using labels. ZuCo 2.0 raw amplitudes were ~3.6× larger
   than ZuCo 1.0.

**Signal-quality metrics** per sentence: 20–45 Hz power ratio (muscle), 48–52 Hz ratio (line noise), maximum
amplitude, fraction of flat or extreme channels, and eye-tracking omission rate. These are combined into a quality score in
[0, 1]. ZuCo 2.0 is on average of lower quality (0.43 vs 0.55), mainly from higher omission rates
(`results/figures/data_quality.png`).

## 3. EEG representation learning

| Representation | What it is | Dim. |
|---|---|---|
| Duration only (control) | reading time, log reading time, min(reading time, 4 s); **no EEG** | 3 |
| Band power (baseline) | log Welch power, δ θ α β γ (1–45 Hz) × 105 channels | 525 |
| **CBraMod** (pretrained, frozen) | criss-cross transformer EEG foundation model (Wang et al., ICLR 2025), official weights | 1000 |
| **CBraMod + ZuCo SSL** | CBraMod further trained on ZuCo with its own **self-supervised** objective (mask 50 % of 1 s patches, reconstruct them) | 1000 |
| CBraMod + denoising SSL | same, but the input is also randomly degraded while the target stays clean (quality-aware variant, §5) | 1000 |

CBraMod tokens (105 channels × 4 patches × 200) are pooled into a sentence vector: the per-patch mean over channels
(4 × 200) plus the across-channel spread (200).

**Self-supervised adaptation** (`src/ssl_cbramod.py`): only the **8 ZuCo 1.0 training subjects** were used (2 201
sentences), with ZJM for early stopping. The top 4 of 12 transformer layers and the reconstruction head were trained
for 55 minutes on CPU, with AdamW at learning rate 1e-4.

| | Validation loss before | Best | Change |
|---|---|---|---|
| Masked reconstruction | 0.0271 | 0.0152 | −44 % (15 epochs) |
| Denoising reconstruction | 0.0363 | 0.0227 | −37 % (14 epochs) |

So the SSL objective adapted well to ZuCo EEG (`results/figures/ssl_training.png`). One practical finding: with
CBraMod's dropout active, the frozen pretrained layers reconstructed ZuCo *worse than predicting zero* (MSE 0.071 vs
target variance 0.039). Fine-tuning in that regime made the model worse, so adaptation runs with dropout off.

## 4. EEG-to-language decoding

**Sentence representation:** all-MiniLM-L6-v2 sentence embeddings (384-d), mean-centred so that generic sentences do not
win every retrieval. **Two decoders** link EEG to text (`src/decode.py`):
- *ridge*: linear regression EEG → sentence embedding, regularisation chosen on validation subjects;
- *clip*: contrastive (CLIP / InfoNCE) alignment of an EEG MLP head and a text projection, early-stopped on validation
  subjects. Readings of the same sentence by different subjects count as positives for each other.

A test EEG sample is decoded by ranking the candidate sentences by cosine similarity. **Main metric: normalised rank of
the correct sentence** (0 = always first, 0.5 = chance), with 95 % confidence intervals from a bootstrap over sentences.

**Noise-input control:** each representation and decoder pipeline is rerun with the EEG replaced by Gaussian noise
**of exactly the same length** (padding pattern) as the real sentence. Anything the real EEG adds beyond this control
is information carried by brain activity rather than by sentence length.

### Results (normalised rank, lower is better; `decoding_main.csv`, figure `decoding_norm_rank.png`)

| Setting | Representation | Decoder | ZuCo 1.0 EEG | ZuCo 1.0 noise | ZuCo 2.0 EEG | ZuCo 2.0 noise |
|---|---|---|---|---|---|---|
| closed | Duration only | clip | **0.359** | – | **0.277** | – |
| closed | Duration only | ridge | 0.429 | – | 0.394 | – |
| closed | Band power | ridge | 0.486 | 0.481 | 0.476 | 0.464 |
| closed | Band power | clip | 0.506 | 0.498 | 0.458 | 0.471 |
| closed | CBraMod | ridge | 0.467 | 0.459 | 0.397 | 0.413 |
| closed | CBraMod | clip | 0.425 | 0.436 | 0.357 | 0.369 |
| closed | CBraMod + SSL | ridge | 0.467 | 0.456 | 0.400 | 0.412 |
| closed | CBraMod + SSL | clip | 0.448 | 0.434 | 0.367 | 0.372 |
| open | Duration only | clip | 0.419 | – | 0.429 | – |
| open | Band power | ridge | 0.524 | 0.484 | 0.473 | 0.451 |
| open | CBraMod | clip | 0.455 | 0.457 | 0.443 | 0.408 |
| open | CBraMod + SSL | clip | 0.493 | 0.454 | 0.438 | 0.440 |

Top-1 accuracy is at chance level everywhere: 0.3–1.2 % in the closed setting, where chance is 0.3 %. Semantic
similarity of the top-1 retrieved sentence is 0.00–0.05 (chance 0.004–0.02). RSA with sentence similarity is ≤ 0.015.

**EEG minus noise** (`eeg_vs_noise.csv`, `src/analysis.py`). This is the paired per-sample difference in normalised
rank, where negative means the EEG is better:
- In 68 of 72 comparisons (3 representations × 2 decoders × 2 settings × 3 dataset groupings (ZuCo 1.0, ZuCo 2.0,
  both) × 2 sentence subsets) the 95 % CI includes 0. For example, closed / CBraMod / clip, both datasets:
  −0.011 [−0.027, +0.004].
- The 4 exceptions are all small EEG advantages in the closed setting, on sentences that fill the whole 4 s window,
  where padding cannot reveal length: band power–clip −0.032 [−0.059, −0.004] (ZuCo 2.0 alone: −0.067),
  CBraMod–clip −0.023 [−0.044, −0.001], and CBraMod–ridge on ZuCo 2.0 −0.041 [−0.067, −0.014]. With 72 comparisons,
  about 4 intervals excluding zero are expected by chance alone, so we treat these as weak, unconfirmed hints.
- Averaging the predictions of all test subjects who read the same sentence (`subject_averaged.csv`) does not lift
  EEG above noise either. CBraMod on ZuCo 2.0: 0.386 EEG vs 0.407 noise. On ZuCo 1.0: 0.452 EEG vs 0.442 noise.

**Interpretation.**
1. The p-values of CBraMod (p < 0.001 against chance) are real but **not EEG evidence**. The noise control reaches the
   same ranks, so the representations decode the *length of the sentence* through the zero-padding of the window.
   Without the noise control this would look like successful EEG-to-language decoding. This confound is the same
   failure mode reported for EEG-to-text models on ZuCo (Jo et al., 2024).
2. Pretrained CBraMod and its ZuCo-SSL version do **not** encode more sentence information than hand-crafted band power.
   SSL adaptation improved reconstruction by 44 % but not decoding.
3. Reading time alone is the strongest "decoder" (0.28 / 0.36). Reading time does correlate with the sentence (longer
   sentences take longer to read), but it is behaviour, not brain activity.

## 5. EEG signal quality and robustness (`robustness*.csv`, `natural_quality.csv`, `representation_stability.csv`)

**Controlled degradations** of the test EEG, applied to the non-padded part only (`src/degrade.py`): white noise at
SNR 5 / 0 / −5 dB, 25 % / 50 % of channels lost, 20–45 Hz muscle bursts on 30 % of channels, and a 50 Hz line
sinusoid.

**Representation stability** is the cosine similarity between each sentence's representation computed from clean
EEG and from degraded EEG:

| | SNR 5 dB | SNR −5 dB | 25 % ch. lost | 50 % ch. lost | Muscle | 50 Hz |
|---|---|---|---|---|---|---|
| Band power | **0.69** | 0.03 | 0.05 | 0.02 | 0.45 | 1.00* |
| CBraMod | 0.43 | 0.12 | 0.46 | 0.17 | 0.60 | 0.87 |
| CBraMod + SSL | 0.46 | 0.08 | **0.51** | **0.25** | 0.64 | 0.85 |
| CBraMod + denoising SSL | 0.47 | **0.14** | 0.48 | 0.22 | **0.67** | **0.90** |

\*Band power stops at 45 Hz, so 50 Hz noise cannot reach it.

Band power is the most stable under mild noise but collapses under channel loss. The transformer representations
degrade more gracefully, because spatial attention fills in missing channels. ZuCo SSL and denoising SSL make CBraMod
a little more stable for channel loss, muscle and line noise.

**Decoding under degradation** (closed setting, ridge; mean normalised rank over the 7 degraded conditions):

| Training strategy | Band power | CBraMod | CBraMod + SSL | CBraMod + denoising SSL |
|---|---|---|---|---|
| Standard (clean training) | 0.490 | 0.460 | 0.452 | 0.453 |
| Quality-weighted training (weight ∝ quality²) | 0.489 | 0.461 | 0.451 | 0.452 |
| Quality metrics appended to the input | 0.493 | 0.464 | 0.463 | 0.464 |
| **Degradation-augmented training** | 0.494 | **0.441** | **0.438** | **0.437** |

(Clean-test values: 0.48 / 0.43 / 0.43 / 0.43.)

- **Degradation-augmented training** (the decoder also sees randomly degraded training EEG) is the only strategy that
  helps: CBraMod-based decoding stays almost flat across all conditions. **Denoising SSL** helps most against channel
  loss: 50 % of channels lost gives 0.464 vs 0.493 for pretrained CBraMod.
- Quality-weighted training and quality inputs do not help.
- **Caveat:** §4 showed that what these decoders exploit is mostly the length/padding pattern, so this section measures
  how well the *representations preserve information* under degradation, not robustness of genuine language decoding.
- **Natural quality:** decoding is no worse on the naturally noisiest third of test sentences than on the cleanest
  third. Spearman ρ between quality and rank is between −0.08 and +0.02 for all EEG representations
  (`natural_quality.png`). This is expected when there is no EEG signal to lose.

## 6. Generalization to new subjects and datasets (`generalization*.csv`, `seen_subject_noise_control.csv`)

**Unseen vs seen subjects.** On the same test sentences, we compare decoders trained without the test subject
("unseen") with decoders that also saw the test subject reading *the other half* of the sentences ("seen"; 2 folds
over sentences). The table gives normalised rank, ridge decoder:

| Representation | Input | Unseen | Seen | Gain from seeing the subject |
|---|---|---|---|---|
| Band power | EEG | 0.482 | **0.442** | **+0.039** |
| Band power | noise | 0.474 | 0.490 | −0.016 |
| CBraMod | EEG | 0.436 | 0.450 | −0.014 |
| CBraMod | noise | 0.439 | 0.455 | −0.016 |
| CBraMod + SSL | EEG | 0.438 | 0.449 | −0.012 |
| CBraMod + SSL | noise | 0.437 | 0.453 | −0.016 |

Band power is the **one EEG-specific effect** in the study. With a little calibration data from the same person,
band-power EEG gains 0.039 while its noise control loses 0.016. So EEG does carry some sentence-related information,
but in a **subject-specific** form that does not transfer to new people. CBraMod-based representations do not show
this gain.

**Why cross-subject transfer fails: subject identity.** We trained a linear classifier on each representation
(5-fold cross-validation, PCA-50 + logistic regression):

| Representation | Subject ID (20 classes, chance 6 %) | Dataset ID (chance 58 %) |
|---|---|---|
| Duration only | 13 % | 64 % |
| Band power | **92 %** | 82 % |
| CBraMod | 71 % | 82 % |
| CBraMod + SSL | **60 %** | 81 % |

Who is reading dominates the EEG representations far more than what is being read. ZuCo SSL reduces subject
information (71 → 60 %), but the remaining sentence information is still not enough to decode.

**Cross-dataset transfer** (open setting: retrieval among target-dataset test sentences that never occur in the source
dataset; figure `generalization.png`):

| Representation | ZuCo1 → ZuCo2 | ZuCo2 only (within) | ZuCo2 → ZuCo1 | ZuCo1 only (within) |
|---|---|---|---|---|
| Duration only | 0.457 | 0.474 | 0.436 | 0.434 |
| Band power | 0.535 | 0.515 | 0.490 | 0.503 |
| CBraMod | 0.499 | 0.457 | 0.484 | 0.477 |
| CBraMod + SSL (trained on ZuCo 1.0) | **0.455** | 0.462 | 0.460 | 0.501 |

All 95 % CIs (about ±0.07 with 35–49 candidates) include chance. In the transfer direction, CBraMod + SSL is
numerically the best EEG representation, but the difference is not significant. With no EEG signal within either
dataset, there is nothing to transfer.

## 7. Evaluation and analysis — main findings

1. **Informative?** Not across subjects. No representation, whether hand-crafted, pretrained foundation model or
   ZuCo-SSL-adapted, beats a length-matched noise input on unseen subjects, in either the closed or the open setting,
   with either decoder. Reading time alone explains all above-chance decoding.
2. **Pretrained vs ZuCo-SSL.** The self-supervised adaptation clearly learned ZuCo's signal statistics (−44 %
   reconstruction error) and made the representation less subject-specific (71 → 60 %) and slightly more robust to
   channel loss. It did not make the representation more informative about sentences.
3. **Robust?** CBraMod-based representations are more stable than band power under channel loss and muscle artefacts.
   Denoising SSL and degradation-augmented decoder training improve stability further. Quality weighting and quality
   inputs do not.
4. **Generalizable?** The only genuine EEG–sentence signal (band power) appears when the decoder has seen the same
   subject. Subject identity is decodable at 60–92 %, which is the core obstacle. Cross-dataset transfer cannot be
   assessed beyond chance because neither dataset alone gives a transferable signal.
5. **Methodological lesson.** Sentence-level EEG decoding on ZuCo needs (a) subject-held-out testing, (b) a
   length-matched noise control and (c) a duration baseline. Without them, our CBraMod results (p < 0.001) would have
   been reported as successful decoding.

### Limitations

- **CPU-only compute:** only the top 4 CBraMod layers were adapted (55 min per SSL run). Full fine-tuning, a supervised
  fine-tuning of CBraMod for alignment, and other foundation models (LaBraM, EEGPT) were out of budget.
- **Subset of ZuCo 2.0** (8 of 18 subjects) and a **single fixed subject split** (5 test subjects). Confidence
  intervals capture sentence variability, not split variability.
- **Fixed 4 s window from sentence onset.** It covers only the first words of long sentences, and padding of short ones
  introduces the length cue. Word-level, fixation-locked EEG (available in ZuCo through eye-tracking) is a more
  sensitive unit of analysis and the natural next step.
- **Sentence-level retrieval** is a hard target. Coarser targets such as relation type, sentiment (ZuCo SR task) or
  word frequency could reveal weaker semantic information.
- Many comparisons were made, and no multiple-comparison correction was applied. Single significant cells should not be
  over-interpreted.
- The quality score is a heuristic composite, and the synthetic degradations do not reproduce every real artefact.

## Reproducing

```
python src/download_zuco.py
python src/run_all.py
python src/analysis.py
```

Approximate CPU timings (4 threads): preprocessing 4 min, two SSL runs 2 × 55 min, features about 70 min,
experiments about 10 min.

### References

- Hollenstein et al. (2018). ZuCo, a simultaneous EEG and eye-tracking resource for natural sentence reading. *Scientific Data*.
- Hollenstein et al. (2020). ZuCo 2.0: A dataset of physiological recordings during natural reading and annotation. *LREC*.
- Wang et al. (2025). CBraMod: A criss-cross brain foundation model for EEG decoding. *ICLR*.
- Jo et al. (2024). Are EEG-to-text models working? *arXiv:2405.06459*.
- Reimers & Gurevych (2019). Sentence-BERT. *EMNLP* (all-MiniLM-L6-v2).
