"""CBraMod: criss-cross transformer EEG foundation model (Wang et al., ICLR 2025).

Architecture copied from the official repository (github.com/wjq-learning/CBraMod, MIT licence) so the released
pretrained weights load unchanged. Input: (batch, channels, patches, 200), i.e. 1 s patches at 200 Hz, amplitude in
units of 100 uV. Output: one 200-d token per (channel, patch). The model is channel-agnostic (convolutional positional
encoding), so it accepts ZuCo's 105 channels directly.

Pretraining objective (also used for our ZuCo self-supervised adaptation, see ssl_cbramod.py): mask ~50% of the
patches and reconstruct the raw patch values from the output tokens (MSE on masked patches).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrissCrossLayer(nn.Module):
    """Half the embedding attends across channels (spatial), half across patches (temporal)."""

    def __init__(self, d_model=200, nhead=8, dim_feedforward=800, dropout=0.1):
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(d_model // 2, nhead // 2, dropout=dropout, batch_first=True)
        self.self_attn_t = nn.MultiheadAttention(d_model // 2, nhead // 2, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def _sa_block(self, x):
        bz, ch, pn, d = x.shape
        xs = x[..., : d // 2].transpose(1, 2).reshape(bz * pn, ch, d // 2)
        xt = x[..., d // 2:].reshape(bz * ch, pn, d // 2)
        xs = self.self_attn_s(xs, xs, xs, need_weights=False)[0].reshape(bz, pn, ch, d // 2).transpose(1, 2)
        xt = self.self_attn_t(xt, xt, xt, need_weights=False)[0].reshape(bz, ch, pn, d // 2)
        return self.dropout1(torch.cat((xs, xt), dim=3))

    def forward(self, x):
        x = x + self._sa_block(self.norm1(x))
        x = x + self.dropout2(self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(x))))))
        return x


class Encoder(nn.Module):
    def __init__(self, layer, n_layer):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layer)])

    def forward(self, x):
        for m in self.layers:
            x = m(x)
        return x


class PatchEmbedding(nn.Module):
    def __init__(self, in_dim=200, d_model=200):
        super().__init__()
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(19, 7), stride=(1, 1), padding=(9, 3), groups=d_model))
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, kernel_size=(1, 49), stride=(1, 25), padding=(0, 24)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)), nn.GroupNorm(5, 25), nn.GELU(),
        )
        self.spectral_proj = nn.Sequential(nn.Linear(101, d_model), nn.Dropout(0.1))

    def forward(self, x, mask=None):
        bz, ch, pn, ps = x.shape
        if mask is not None:
            x = x.clone()
            x[mask == 1] = self.mask_encoding
        flat = x.reshape(bz, 1, ch * pn, ps)
        emb = self.proj_in(flat).permute(0, 2, 1, 3).reshape(bz, ch, pn, self.d_model)
        spec = torch.abs(torch.fft.rfft(flat.reshape(-1, ps), dim=-1, norm="forward")).reshape(bz, ch, pn, 101)
        emb = emb + self.spectral_proj(spec)
        pos = self.positional_encoding(emb.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return emb + pos


class CBraMod(nn.Module):
    def __init__(self, in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, n_layer=12, nhead=8):
        super().__init__()
        self.patch_embedding = PatchEmbedding(in_dim, d_model)
        self.encoder = Encoder(CrissCrossLayer(d_model, nhead, dim_feedforward), n_layer)
        self.proj_out = nn.Sequential(nn.Linear(d_model, out_dim))   # reconstruction head (pretraining only)

    def tokens(self, x, mask=None):
        """(B, C, P, 200) -> (B, C, P, 200) contextual tokens."""
        return self.encoder(self.patch_embedding(x, mask))

    def forward(self, x, mask=None):
        return self.proj_out(self.tokens(x, mask))


def load_cbramod(path, device="cpu"):
    m = CBraMod()
    sd = torch.load(path, map_location=device, weights_only=True)
    missing, unexpected = m.load_state_dict(sd, strict=True), None
    return m.to(device).eval()


def pool_tokens(tok, valid_patches=None):
    """Sentence representation from tokens (B, C, P, D):
    per-patch mean over channels (P*D) concatenated with the channel-and-patch mean of the token std over channels.
    Kept simple and fixed: [mean_c tok]_p  (P*D)  ++  std_c(mean_p tok) (D)."""
    per_patch = tok.mean(dim=1)                       # B, P, D
    spatial = tok.mean(dim=2).std(dim=1)              # B, D  (how different channels look)
    return torch.cat([per_patch.flatten(1), spatial], dim=1)
