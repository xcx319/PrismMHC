#!/usr/bin/env python
"""Path A — pMHC student structure predictor.

Architecture (minimal but principled):
  - Input per residue:
      * peptide hidden state h_P[i]  ∈ R^960 (last 4 layers softmax-mixed)
      * MHC hidden state h_M[j]      ∈ R^960
      * MHC template Cα coords T_M[j] ∈ R^3
  - Pair representation:
      pair[i, j] = MLP(concat(proj_P(h_P[i]), proj_M(h_M[j]),
                               rbf(||T_M[j] - centroid||)))  ∈ R^128
  - Cross-attention encoder (4 layers):
      z_P[i] ← attention over MHC j with bias from pair[i, j]
      z_M[j] ← attention over peptide i (optional, can disable for simplicity)
  - Coord head:
      Δ[i] = MLP(z_P[i])  ∈ R^3
      Cα[i] = template_centroid + Δ[i]
  - Confidence head:
      c[i] = MLP(z_P[i]) ∈ R^1   (sigmoid → per-residue pLDDT-like)

Loss = FAPE (Cα-only, simplified):
  FAPE = mean_ij ||rotate(R_j^-1, pred[i] - T_M[j]) -
                  rotate(R_j^-1, true[i]  - T_M[j])||
  where R_j is identity (template MHC frame); equivalent to Cα MSE in
  template-aligned coords.

For training data convenience we use:
  loss = α * Cα_MSE_in_template_frame + β * pair_distance_loss + γ * confidence_loss
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


N_LAYERS_HIDDEN = 4   # last 4 ESM-C layers cached
D_MODEL = 960         # ESM-C 300M hidden size
D_PROJ = 128
D_PAIR = 128
N_HEADS = 8
N_CROSS_ATTN_LAYERS = 4
MAX_PEP_LEN = 15
MAX_MHC_LEN = 180


def rbf(x, n_bins=16, max_d=20.0):
    """Distance → smooth Gaussian basis."""
    centers = torch.linspace(0, max_d, n_bins, device=x.device)
    sigma = max_d / n_bins
    return torch.exp(-(x.unsqueeze(-1) - centers)**2 / (2 * sigma**2))


class LayerMix(nn.Module):
    def __init__(self, n_layers=N_LAYERS_HIDDEN):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))
    def forward(self, H):
        # H: (B, n_layers, n_tok, D)
        w = torch.softmax(self.w, dim=0)
        return (w[None, :, None, None] * H).sum(dim=1)


class CrossAttnBlock(nn.Module):
    def __init__(self, d_q=D_PROJ, d_pair=D_PAIR, n_heads=N_HEADS, drop=0.1):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_q)
        self.ln_kv = nn.LayerNorm(d_q)
        self.ln_pair = nn.LayerNorm(d_pair)
        self.q_proj = nn.Linear(d_q, d_q)
        self.k_proj = nn.Linear(d_q, d_q)
        self.v_proj = nn.Linear(d_q, d_q)
        self.pair_bias = nn.Linear(d_pair, n_heads)
        self.out_proj = nn.Linear(d_q, d_q)
        self.ffn = nn.Sequential(nn.Linear(d_q, 4*d_q), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(4*d_q, d_q))
        self.ln_ffn = nn.LayerNorm(d_q)
        self.n_heads = n_heads
        self.d_head = d_q // n_heads

    def forward(self, q, kv, pair, mask_kv=None):
        """q: (B, Lq, D), kv: (B, Lk, D), pair: (B, Lq, Lk, D_pair), mask_kv: (B, Lk)."""
        B, Lq, D = q.shape
        Lk = kv.shape[1]
        H = self.n_heads; d = self.d_head
        Qn = self.q_proj(self.ln_q(q)).view(B, Lq, H, d).transpose(1, 2)   # (B,H,Lq,d)
        Kn = self.k_proj(self.ln_kv(kv)).view(B, Lk, H, d).transpose(1, 2)
        Vn = self.v_proj(self.ln_kv(kv)).view(B, Lk, H, d).transpose(1, 2)
        attn = (Qn @ Kn.transpose(-1, -2)) / math.sqrt(d)                  # (B,H,Lq,Lk)
        bias = self.pair_bias(self.ln_pair(pair)).permute(0, 3, 1, 2)       # (B,H,Lq,Lk)
        attn = attn + bias
        if mask_kv is not None:
            attn = attn.masked_fill(~mask_kv[:, None, None, :].bool(), -1e9)
        attn = attn.softmax(dim=-1)
        out = (attn @ Vn).transpose(1, 2).contiguous().view(B, Lq, D)
        q2 = q + self.out_proj(out)
        q2 = q2 + self.ffn(self.ln_ffn(q2))
        return q2


class PMHCStudent(nn.Module):
    def __init__(self,
                 n_layers_hidden=N_LAYERS_HIDDEN,
                 d_model=D_MODEL,
                 d_proj=D_PROJ,
                 d_pair=D_PAIR,
                 n_cross=N_CROSS_ATTN_LAYERS,
                 n_heads=N_HEADS):
        super().__init__()
        self.layer_mix_p = LayerMix(n_layers_hidden)
        self.layer_mix_m = LayerMix(n_layers_hidden)
        self.ln_p = nn.LayerNorm(d_model)
        self.ln_m = nn.LayerNorm(d_model)
        self.proj_p = nn.Linear(d_model, d_proj)
        self.proj_m = nn.Linear(d_model, d_proj)
        # Pair builder: peptide × MHC features + RBF distance from MHC centroid
        self.pair_mlp = nn.Sequential(
            nn.Linear(d_proj * 2 + 16, d_pair),
            nn.GELU(),
            nn.Linear(d_pair, d_pair),
        )
        self.pos_pep = nn.Embedding(MAX_PEP_LEN, d_proj)
        self.pos_mhc = nn.Embedding(MAX_MHC_LEN, d_proj)
        self.cross = nn.ModuleList([
            CrossAttnBlock(d_q=d_proj, d_pair=d_pair, n_heads=n_heads)
            for _ in range(n_cross)
        ])
        # Anchor head: attention over MHC residues → soft pick of MHC Cα
        self.anchor_q = nn.Linear(d_proj, d_proj)
        self.anchor_k = nn.Linear(d_proj, d_proj)
        # Per-pair offset head (SE3-aware): pair → 3D vector "where peptide i sits
        # relative to MHC residue j". Aggregated via attention to give pep_ca.
        self.pair_offset_head = nn.Sequential(
            nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair), nn.GELU(),
            nn.Linear(d_pair, 3),
        )
        # Residual fine-tune
        self.coord_head = nn.Sequential(
            nn.LayerNorm(d_proj), nn.Linear(d_proj, d_proj), nn.GELU(),
            nn.Linear(d_proj, 3),
        )
        self.dist_head = nn.Sequential(
            nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair), nn.GELU(),
            nn.Linear(d_pair, 1),
        )
        self.conf_head = nn.Sequential(
            nn.LayerNorm(d_proj), nn.Linear(d_proj, d_proj), nn.GELU(),
            nn.Linear(d_proj, 1),
        )

    def forward(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask):
        """
        h_pep: (B, n_layers, L_pep, D_model)
        h_mhc: (B, n_layers, L_mhc, D_model)
        t_mhc_ca: (B, L_mhc, 3) - template MHC Cα coords
        pep_mask: (B, L_pep) - True = valid
        mhc_mask: (B, L_mhc) - True = valid
        Returns: dict {
            'pep_ca':      (B, L_pep, 3)
            'pair_dist':   (B, L_pep, L_mhc)   - predicted dist (regressor head)
            'confidence':  (B, L_pep)
        }
        """
        B, nl, Lp, D = h_pep.shape
        Lm = h_mhc.shape[2]
        # Mix layers
        hp = self.layer_mix_p(h_pep)         # (B, Lp, D)
        hm = self.layer_mix_m(h_mhc)         # (B, Lm, D)
        # Project
        p = self.proj_p(self.ln_p(hp))       # (B, Lp, d_proj)
        m = self.proj_m(self.ln_m(hm))       # (B, Lm, d_proj)
        # Positional encoding
        pep_pos = torch.arange(Lp, device=p.device).clamp(max=MAX_PEP_LEN-1)
        mhc_pos = torch.arange(Lm, device=m.device).clamp(max=MAX_MHC_LEN-1)
        p = p + self.pos_pep(pep_pos)[None]
        m = m + self.pos_mhc(mhc_pos)[None]
        # Pair: outer product features + dist-from-centroid RBF + 3D direction
        mhc_mask_f = mhc_mask[..., None].float()
        centroid = (t_mhc_ca * mhc_mask_f).sum(1) / mhc_mask_f.sum(1).clamp(min=1)
        rel = t_mhc_ca - centroid[:, None, :]                              # (B, Lm, 3) — 3D vec
        d_to_cent = torch.norm(rel, dim=-1)                                 # (B, Lm)
        rbf_d = rbf(d_to_cent)                                              # (B, Lm, 16)
        # Build (B, Lp, Lm, d_pair)
        p_exp = p[:, :, None, :].expand(-1, -1, Lm, -1)
        m_exp = m[:, None, :, :].expand(-1, Lp, -1, -1)
        rbf_exp = rbf_d[:, None, :, :].expand(-1, Lp, -1, -1)
        pair_in = torch.cat([p_exp, m_exp, rbf_exp], dim=-1)
        pair = self.pair_mlp(pair_in)
        # Cross-attention: peptide queries, MHC keys/values
        z = p
        for layer in self.cross:
            z = layer(z, m, pair, mask_kv=mhc_mask)
        # Peptide-aware attention over MHC → soft anchor on MHC Cα
        anchor_q = self.anchor_q(z)
        anchor_k = self.anchor_k(m)
        att = (anchor_q @ anchor_k.transpose(-1, -2)) / math.sqrt(anchor_q.shape[-1])
        att = att.masked_fill(~mhc_mask[:, None, :].bool(), -1e9)
        att = att.softmax(dim=-1)                          # (B, Lp, Lm)
        # SE(3)-aware: per-pair learned offset, then aggregate over MHC
        pair_offset = self.pair_offset_head(pair) * 8.0    # (B, Lp, Lm, 3) — ≤ ~8 Å
        per_pair_coord = t_mhc_ca[:, None, :, :] + pair_offset  # (B, Lp, Lm, 3)
        pep_ca_raw = (att[..., None] * per_pair_coord).sum(dim=2)   # (B, Lp, 3)
        # Residual refinement
        delta = self.coord_head(z) * 3.0   # small fine-tune
        pep_ca = pep_ca_raw + delta
        # Pair dist regression (auxiliary)
        pair_dist = self.dist_head(pair).squeeze(-1)
        pair_dist = F.softplus(pair_dist) + 2.0   # ≥ 2 Å
        # Confidence
        conf = torch.sigmoid(self.conf_head(z).squeeze(-1))
        return {"pep_ca": pep_ca, "pair_dist": pair_dist,
                "confidence": conf}


def kabsch_rmsd_loss(pred, true, mask):
    """Differentiable Kabsch-aligned RMSD across batched coord sets.
    pred, true: (B, L, 3); mask: (B, L)
    Returns scalar loss = mean per-complex RMSD."""
    losses = []
    for b in range(pred.shape[0]):
        m = mask[b].bool()
        if m.sum() < 3: continue
        P = pred[b][m]; Q = true[b][m]
        cp = P.mean(0); cq = Q.mean(0)
        Pc = P - cp; Qc = Q - cq
        # SVD
        H = Pc.T @ Qc
        U, _, Vt = torch.linalg.svd(H)
        d = torch.sign(torch.det(Vt.T @ U.T)).detach()
        diag = torch.tensor([1.0, 1.0, 1.0], device=P.device)
        diag[2] = d.item() if d.numel() == 1 else d
        R = Vt.T @ torch.diag(diag) @ U.T
        P_align = (R @ Pc.T).T + cq
        losses.append(torch.sqrt(((P_align - Q)**2).sum(-1).mean()))
    if not losses:
        return pred.new_zeros([])
    return torch.stack(losses).mean()


def pair_dist_loss(pred_dist, true_dist, pep_mask, mhc_mask):
    """SmoothL1 on log1p of true distance, masked by valid contacts < 20Å."""
    mask = pep_mask[:, :, None] & mhc_mask[:, None, :]
    valid_d = torch.isfinite(true_dist) & (true_dist < 30.0) & mask
    if valid_d.sum() == 0:
        return pred_dist.new_zeros([])
    pd_log = torch.log1p(torch.clamp(pred_dist, 2.0, 30.0) - 1.5)
    td_log = torch.log1p(torch.clamp(true_dist, 2.0, 30.0) - 1.5)
    return F.smooth_l1_loss(pd_log[valid_d], td_log[valid_d], beta=0.3)


def chain_bond_loss(pep_ca, pep_mask, target=3.8):
    """Encourage consecutive peptide Cα distance ≈ 3.8 Å."""
    b, L, _ = pep_ca.shape
    if L < 2:
        return pep_ca.new_zeros([])
    diff = pep_ca[:, 1:] - pep_ca[:, :-1]
    dist = torch.norm(diff, dim=-1)
    valid = (pep_mask[:, 1:] & pep_mask[:, :-1]).float()
    return ((dist - target) ** 2 * valid).sum() / valid.sum().clamp(min=1)


if __name__ == "__main__":
    # Smoke test
    B, nl, Lp, Lm = 2, 4, 9, 180
    h_pep = torch.randn(B, nl, Lp, 960)
    h_mhc = torch.randn(B, nl, Lm, 960)
    t_mhc = torch.randn(B, Lm, 3) * 10
    pep_mask = torch.ones(B, Lp, dtype=torch.bool)
    mhc_mask = torch.ones(B, Lm, dtype=torch.bool)
    model = PMHCStudent()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M")
    out = model(h_pep, h_mhc, t_mhc, pep_mask, mhc_mask)
    for k, v in out.items():
        print(f"  {k}: {v.shape}")
    # Loss
    true_pep = torch.randn(B, Lp, 3) * 5
    true_dist = torch.rand(B, Lp, Lm) * 20 + 2
    l1 = kabsch_rmsd_loss(out["pep_ca"], true_pep, pep_mask)
    l2 = pair_dist_loss(out["pair_dist"], true_dist, pep_mask, mhc_mask)
    l3 = chain_bond_loss(out["pep_ca"], pep_mask)
    print(f"Losses: kabsch={l1:.3f}  pair_dist={l2:.3f}  chain_bond={l3:.3f}")
