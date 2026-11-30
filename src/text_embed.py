"""Sentence representations: all-MiniLM-L6-v2 (mean-pooled, L2-normalised, 384-d) for every unique sentence.

Output: data/features/text_emb.npy  (n_unique_sentences, 384), row i = text_id i in data/processed/meta.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FEATURES, PROCESSED, TEXT_MODEL  # noqa: E402


@torch.no_grad()
def embed(texts, bs=64):
    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    model = AutoModel.from_pretrained(TEXT_MODEL).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        h = model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=1).numpy())
    return np.concatenate(out)


def main():
    meta = pd.read_csv(PROCESSED / "meta.csv")
    texts = meta.drop_duplicates("text_id").sort_values("text_id")["text"].tolist()
    E = embed(texts)
    np.save(FEATURES / "text_emb.npy", E.astype(np.float32))
    print(f"text embeddings: {E.shape}")


if __name__ == "__main__":
    main()
