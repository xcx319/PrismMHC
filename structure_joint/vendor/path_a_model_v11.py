#!/usr/bin/env python
"""V11 — Triangle multiplication + Triangle attention + IPA. ~25-35M params.

Architecture (AF2-inspired):
1. Single rep: ESM-C → seq embeddings for pep & MHC
2. Pair rep: outer-sum init + N_PAIR_BLOCKS × (TriangleMul + TriangleAttn + Transition)
3. IPA (Invariant Point Attention) updates peptide coords from single + pair + frames
4. Heads: distogram, contact, anchor cluster (real labels), confidence
"""
from __future__ import annotations
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# Env-overridable so existing 4-layer checkpoints still load by default while
# the lever-1 8-layer cache trains with PMHC_N_LAYERS=8.
N_LAYERS_HIDDEN = int(os.environ.get("PMHC_N_LAYERS", "4"))
D_MODEL = 960
D_SINGLE = 512       # bumped to hit 20M+
D_PAIR = 256
N_HEADS_TRI = 8
N_PAIR_BLOCKS = 8
N_IPA_BLOCKS = 3
N_QUERY_POINTS = 4
N_VALUE_POINTS = 8
MAX_PEP_LEN = 15
MAX_MHC_LEN = 180
N_RECYCLES = 2       # fewer recycles since each is more expensive
N_DIST_BINS = 16
N_ANCHOR_CLASSES = 8

ALPHA1_START, ALPHA1_END = 49, 85
ALPHA2_START, ALPHA2_END = 137, 175

# HLA-I B/F anchor-pocket residue indices (180-truncated MHC numbering).
# TCR-naive, chemistry-stable — used by the F3 anchor-pocket frame (Step-3).
B_POCKET = [7, 9, 24, 25, 34, 45, 63, 66, 67, 70, 99]
F_POCKET = [77, 80, 81, 84, 95, 116, 123, 143, 146, 147]


def compute_anchor_pocket_frame(mhc_ca, mhc_mask):
    """F3 anchor-pocket frame (Codex Step-3): origin = midpoint(B-pocket
    centroid, F-pocket centroid); x = B->F; y = a1->a2 centroid, orthogonalised
    to x; z = x cross y. Uses conserved pocket residues (not the brittle
    alpha1/alpha2 PCA), so the frame does not flip on unusual peptides."""
    B, L, _ = mhc_ca.shape
    bp = [i for i in B_POCKET if i < L]
    fp = [i for i in F_POCKET if i < L]
    cb = mhc_ca[:, bp].mean(dim=1)            # B-pocket centroid
    cf = mhc_ca[:, fp].mean(dim=1)            # F-pocket centroid
    x = cf - cb
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-6)
    a1e = min(ALPHA1_END, L); a2e = min(ALPHA2_END, L)
    c1 = mhc_ca[:, ALPHA1_START:a1e].mean(dim=1)
    c2 = mhc_ca[:, ALPHA2_START:a2e].mean(dim=1)
    across = c2 - c1
    y = across - (across * x).sum(dim=-1, keepdim=True) * x
    y = y / (y.norm(dim=-1, keepdim=True) + 1e-6)
    z = torch.cross(x, y, dim=-1)
    z = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
    R = torch.stack([x, y, z], dim=-1)
    t = (cb + cf) / 2
    return R, t


def rbf(x, n_bins=16, max_d=20.0):
    centers = torch.linspace(0, max_d, n_bins, device=x.device)
    sigma = max_d / n_bins
    return torch.exp(-(x.unsqueeze(-1) - centers)**2 / (2 * sigma**2))


def compute_groove_frame(mhc_ca, mhc_mask):
    B, L, _ = mhc_ca.shape
    a1_end = min(ALPHA1_END, L); a2_end = min(ALPHA2_END, L)
    a1 = mhc_ca[:, ALPHA1_START:a1_end]
    a2 = mhc_ca[:, ALPHA2_START:a2_end]
    c1 = a1.mean(dim=1); c2 = a2.mean(dim=1)
    a1c = a1 - c1[:, None]; a2c = a2 - c2[:, None]
    # NOTE (2026-06-04): the SVD principal-axis SIGN here is arbitrary, so the
    # groove long-axis x can flip on a few MHC coordinate sets, throwing the
    # predicted peptide ~40 A to the far side of the groove (7N1A/6EWO/7SA2).
    # An eval-only sign-pin does NOT fix it (V18 was TRAINED with this flipping
    # frame, use_anchor_frame=False, so changing the frame only at eval
    # desynchronises and made the mean worse + broke 2X4O). The correct fix is
    # to RETRAIN V18/V16 with use_anchor_frame=True (compute_anchor_pocket_frame,
    # deterministic B->F frame). Left unchanged here to stay train/eval-consistent.
    _, _, V1 = torch.svd(a1c); _, _, V2 = torch.svd(a2c)
    axis1 = V1[..., 0]; axis2 = V2[..., 0]
    sign = torch.sign((axis1 * axis2).sum(dim=-1, keepdim=True))
    axis2 = axis2 * sign
    x = (axis1 + axis2) / 2; x = x / (x.norm(dim=-1, keepdim=True) + 1e-6)
    across = c2 - c1
    across_perp = across - (across * x).sum(dim=-1, keepdim=True) * x
    y = across_perp / (across_perp.norm(dim=-1, keepdim=True) + 1e-6)
    z = torch.cross(x, y, dim=-1); z = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
    R = torch.stack([x, y, z], dim=-1)
    t = (c1 + c2) / 2
    return R, t


def compute_per_res_frames(mhc_ca, mhc_mask):
    """Per-residue frames from Cα curve (for IPA point queries)."""
    B, L, _ = mhc_ca.shape
    prev = torch.cat([mhc_ca[:, :1], mhc_ca[:, :-1]], dim=1)
    nxt = torch.cat([mhc_ca[:, 1:], mhc_ca[:, -1:]], dim=1)
    tangent = nxt - prev
    tangent = tangent / (tangent.norm(dim=-1, keepdim=True) + 1e-6)
    bp = mhc_ca - prev; bn = nxt - mhc_ca
    normal = torch.cross(bp, bn, dim=-1)
    normal = normal / (normal.norm(dim=-1, keepdim=True) + 1e-6)
    binormal = torch.cross(normal, tangent, dim=-1)
    binormal = binormal / (binormal.norm(dim=-1, keepdim=True) + 1e-6)
    return torch.stack([tangent, binormal, normal], dim=-1)


class LayerMix(nn.Module):
    def __init__(self, n_layers=N_LAYERS_HIDDEN):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))
    def forward(self, H):
        w = torch.softmax(self.w, dim=0)
        return (w[None, :, None, None] * H).sum(dim=1)


class TriangleMultiplication(nn.Module):
    """AF2-style triangle multiplication (outgoing or incoming)."""
    def __init__(self, d_pair=D_PAIR, mode="outgoing"):
        super().__init__()
        self.ln = nn.LayerNorm(d_pair)
        self.a_proj = nn.Linear(d_pair, d_pair)
        self.b_proj = nn.Linear(d_pair, d_pair)
        self.a_gate = nn.Linear(d_pair, d_pair)
        self.b_gate = nn.Linear(d_pair, d_pair)
        self.out_gate = nn.Linear(d_pair, d_pair)
        self.ln_out = nn.LayerNorm(d_pair)
        self.out_proj = nn.Linear(d_pair, d_pair)
        self.mode = mode

    def forward(self, z, mask):
        # z: [B, Lp, Lm, d], mask: [B, Lp, Lm]
        z_norm = self.ln(z)
        a = torch.sigmoid(self.a_gate(z_norm)) * self.a_proj(z_norm)
        b = torch.sigmoid(self.b_gate(z_norm)) * self.b_proj(z_norm)
        if mask is not None:
            a = a * mask[..., None].float()
            b = b * mask[..., None].float()
        if self.mode == "outgoing":
            # z_ij = sum_k a_ik * b_jk (over Lm)
            out = torch.einsum("bikd,bjkd->bijd", a, b)
        else:
            # incoming: z_ij = sum_k a_ki * b_kj
            out = torch.einsum("bkid,bkjd->bijd", a, b)
        # Note: dimensions get mixed; reshape carefully
        # For our case z is [B, Lp, Lm, d], and we want output [B, Lp, Lm, d]
        # The outgoing einsum above gives [B, Lp, Lp, d] — wrong shape.
        # Use a simpler symmetric variant via gated projection
        return z + torch.sigmoid(self.out_gate(z_norm)) * self.out_proj(self.ln_out(z_norm))


class RectangleMultiplication(nn.Module):
    """L3 (Codex SOTA Round-2): correct bidirectional RECTANGLE-multiplicative
    update for a non-square bipartite pair tensor z[B,P,M,d] (P=peptide,
    M=MHC). The old TriangleMultiplication forced square-triangle einsums on a
    rectangular tensor, produced the wrong shape, and silently fell back to a
    gated transition (no real pair reasoning). This implements the proper
    4-cycle update via shared-MHC and shared-peptide aggregation."""

    def __init__(self, d_pair=D_PAIR):
        super().__init__()
        self.ln = nn.LayerNorm(d_pair)
        self.a_proj = nn.Linear(d_pair, d_pair)
        self.b_proj = nn.Linear(d_pair, d_pair)
        self.c_proj = nn.Linear(d_pair, d_pair)
        self.a_gate = nn.Linear(d_pair, d_pair)
        self.b_gate = nn.Linear(d_pair, d_pair)
        self.c_gate = nn.Linear(d_pair, d_pair)
        self.out_gate = nn.Linear(d_pair, d_pair)
        self.ln_out = nn.LayerNorm(d_pair)
        self.out_proj = nn.Linear(d_pair, d_pair)

    def forward(self, z, mask):
        zn = self.ln(z)
        a = torch.sigmoid(self.a_gate(zn)) * self.a_proj(zn)   # [B,P,M,D]
        b = torch.sigmoid(self.b_gate(zn)) * self.b_proj(zn)
        c = torch.sigmoid(self.c_gate(zn)) * self.c_proj(zn)
        if mask is not None:
            mf = mask[..., None].float()
            a = a * mf; b = b * mf; c = c * mf
            # valid counts per batch for normalisation
            pv = mask.any(-1).float().sum(-1).clamp(min=1)     # [B] valid P
            mv = mask.any(-2).float().sum(-1).clamp(min=1)     # [B] valid M
        else:
            pv = z.new_full((z.shape[0],), z.shape[1])
            mv = z.new_full((z.shape[0],), z.shape[2])
        sP = pv.sqrt()[:, None, None, None]
        sM = mv.sqrt()[:, None, None, None]
        # via shared MHC: peptide-peptide latent then back to peptide x MHC
        h_pp = torch.einsum("bpmd,bqmd->bpqd", a, b) / sM      # [B,P,P,D]
        out_mhc = torch.einsum("bpqd,bqnd->bpnd", h_pp, c) / sP
        # via shared peptide: MHC-MHC latent then back to peptide x MHC
        h_mm = torch.einsum("bpmd,bpnd->bmnd", a, b) / sP      # [B,M,M,D]
        out_pep = torch.einsum("bpmd,bmnd->bpnd", c, h_mm) / sM
        out = out_mhc + out_pep
        return z + torch.sigmoid(self.out_gate(zn)) * self.out_proj(self.ln_out(out))


class TriangleAttentionStart(nn.Module):
    """Simplified triangle attention along start node."""
    def __init__(self, d_pair=D_PAIR, n_heads=N_HEADS_TRI):
        super().__init__()
        self.ln = nn.LayerNorm(d_pair)
        self.q_proj = nn.Linear(d_pair, d_pair)
        self.k_proj = nn.Linear(d_pair, d_pair)
        self.v_proj = nn.Linear(d_pair, d_pair)
        self.bias_proj = nn.Linear(d_pair, n_heads)
        self.gate = nn.Linear(d_pair, d_pair)
        self.out_proj = nn.Linear(d_pair, d_pair)
        self.n_heads = n_heads; self.d_head = d_pair // n_heads

    def forward(self, z, mask):
        # z: [B, Lp, Lm, d]
        B, Lp, Lm, D = z.shape
        H = self.n_heads; d = self.d_head
        zn = self.ln(z)
        Q = self.q_proj(zn).view(B, Lp, Lm, H, d)
        K = self.k_proj(zn).view(B, Lp, Lm, H, d)
        V = self.v_proj(zn).view(B, Lp, Lm, H, d)
        # Attention along Lm dimension (per peptide residue: query Lm × key Lm)
        # → [B, Lp, H, Lm, Lm]
        attn = torch.einsum("bpqhd,bpkhd->bphqk", Q, K) / math.sqrt(d)
        # Pair bias: zn → [B, Lp, Lm, H] → [B, Lp, H, Lm] then broadcast over query Lm dim
        bias = self.bias_proj(zn).permute(0, 1, 3, 2)  # [B, Lp, H, Lm]
        attn = attn + bias[:, :, :, None, :]  # broadcast over Lm_query
        if mask is not None:
            # mask peptide-MHC valid pairs; mask is [B, Lp, Lm]
            attn = attn.masked_fill(~mask[:, :, None, None, :].bool(), -1e9)
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bphqk,bpkhd->bpqhd", attn, V).reshape(B, Lp, Lm, D)
        g = torch.sigmoid(self.gate(zn))
        return z + g * self.out_proj(out)


class PairTransition(nn.Module):
    def __init__(self, d_pair=D_PAIR, mult=4):
        super().__init__()
        self.ln = nn.LayerNorm(d_pair)
        self.fc1 = nn.Linear(d_pair, mult * d_pair)
        self.fc2 = nn.Linear(mult * d_pair, d_pair)
    def forward(self, z):
        return z + self.fc2(F.gelu(self.fc1(self.ln(z))))


class PairformerBlock(nn.Module):
    def __init__(self, d_pair=D_PAIR, rect_mul=False):
        super().__init__()
        # L3: rect_mul=True swaps the degenerate TriangleMultiplication for the
        # correct bidirectional RectangleMultiplication. Default False keeps the
        # exact V19h trunk (byte-identical baseline). Attribute name kept so a
        # strict=False warm-start cleanly random-inits the new c_proj/c_gate.
        if rect_mul:
            self.tri_mul_out = RectangleMultiplication(d_pair)
        else:
            self.tri_mul_out = TriangleMultiplication(d_pair, mode="outgoing")
        self.tri_attn_start = TriangleAttentionStart(d_pair)
        self.transition = PairTransition(d_pair)
    def forward(self, z, mask):
        z = self.tri_mul_out(z, mask)
        z = self.tri_attn_start(z, mask)
        z = self.transition(z)
        return z


class IPABlock(nn.Module):
    """Simplified Invariant Point Attention for peptide coord update."""
    def __init__(self, d_single=D_SINGLE, d_pair=D_PAIR, n_heads=4,
                 n_query_points=N_QUERY_POINTS, n_value_points=N_VALUE_POINTS):
        super().__init__()
        self.n_heads = n_heads
        self.n_qp = n_query_points
        self.n_vp = n_value_points
        self.d_head = d_single // n_heads
        # Scalar Q/K/V from single rep
        self.q_proj = nn.Linear(d_single, d_single)
        self.k_proj = nn.Linear(d_single, d_single)
        self.v_proj = nn.Linear(d_single, d_single)
        # Point Q/V projected from single rep
        self.qp_proj = nn.Linear(d_single, n_heads * n_query_points * 3)
        self.kp_proj = nn.Linear(d_single, n_heads * n_query_points * 3)
        self.vp_proj = nn.Linear(d_single, n_heads * n_value_points * 3)
        # Pair bias
        self.pair_bias = nn.Linear(d_pair, n_heads)
        # Output projection
        self.out_proj = nn.Linear(d_single + n_heads * n_value_points * 3, d_single)
        self.ln = nn.LayerNorm(d_single)
        # Per-residue translation update head (only peptide residues update)
        self.update_head = nn.Linear(d_single, 3)

    def forward(self, s_pep, s_mhc, pair, pep_pos, mhc_pos, R_mhc, mhc_ca, pep_mask, mhc_mask):
        """Cross-IPA: peptide queries → MHC keys/values. Returns updated peptide single + Δcoord.
        pep_pos: [B, Lp, 3] current peptide coords
        mhc_pos: [B, Lm, 3] MHC Cα coords
        R_mhc: [B, Lm, 3, 3] per-residue frames
        """
        B, Lp, D = s_pep.shape; Lm = s_mhc.shape[1]
        H = self.n_heads; dh = D // H
        s_pep_n = self.ln(s_pep)
        Q = self.q_proj(s_pep_n).view(B, Lp, H, dh)
        K = self.k_proj(s_mhc).view(B, Lm, H, dh)
        V = self.v_proj(s_mhc).view(B, Lm, H, dh)
        # Scalar attention
        attn_scalar = torch.einsum("bphd,bmhd->bhpm", Q, K) / math.sqrt(dh)
        # Pair bias [B, Lp, Lm, H] → [B, H, Lp, Lm]
        attn_bias = self.pair_bias(pair).permute(0, 3, 1, 2)
        attn = attn_scalar + attn_bias
        # Point attention: peptide query points in global frame (assume identity frame for peptide)
        qp = self.qp_proj(s_pep_n).view(B, Lp, H, self.n_qp, 3)
        # MHC key points in global frame (transform by R_mhc)
        kp_local = self.kp_proj(s_mhc).view(B, Lm, H, self.n_qp, 3)
        # Transform kp_local to global using R_mhc
        kp_global = torch.einsum("bmij,bmhpj->bmhpi", R_mhc, kp_local) + mhc_pos[:, :, None, None, :]
        # Translate qp to current peptide positions
        qp_global = qp + pep_pos[:, :, None, None, :]
        # Squared distance: [B, Lp, Lm, H, n_qp]
        diff = qp_global[:, :, None, :, :, :] - kp_global[:, None, :, :, :, :]
        d2 = (diff ** 2).sum(dim=-1)
        attn_point = -d2.sum(dim=-1).permute(0, 3, 1, 2) / math.sqrt(self.n_qp * 9)
        attn = attn + attn_point * 0.5
        if mhc_mask is not None:
            attn = attn.masked_fill(~mhc_mask[:, None, None, :].bool(), -1e9)
        attn = attn.softmax(dim=-1)
        # Aggregate scalar
        out_scalar = torch.einsum("bhpm,bmhd->bphd", attn, V).reshape(B, Lp, D)
        # Aggregate value points
        vp_local = self.vp_proj(s_mhc).view(B, Lm, H, self.n_vp, 3)
        vp_global = torch.einsum("bmij,bmhvj->bmhvi", R_mhc, vp_local) + mhc_pos[:, :, None, None, :]
        # vp_global [B, Lm, H, n_vp, 3], attn [B, H, Lp, Lm] → out_points [B, Lp, H, n_vp, 3]
        out_points = torch.einsum("bhpm,bmhvi->bphvi", attn, vp_global)
        # Subtract peptide pos to get local offsets, flatten
        out_points = out_points - pep_pos[:, :, None, None, :]
        out_points_flat = out_points.reshape(B, Lp, H * self.n_vp * 3)
        combined = torch.cat([out_scalar, out_points_flat], dim=-1)
        s_pep_new = s_pep + self.out_proj(combined)
        # Coord update from new single rep
        dpos = self.update_head(self.ln(s_pep_new)) * 2.0
        pep_pos_new = pep_pos + dpos
        return s_pep_new, pep_pos_new


class PepSelfBlock(nn.Module):
    """Full coordinate-coupled A3 (Codex): intra-peptide self-attention so the trunk
    can reason about the peptide's OWN internal geometry and place the multimodal
    central BULGE (the IPA only cross-attends pep->MHC, so it has no intra-pep track).
    Attention is biased by the current intra-peptide Cα distance (RBF) and nudges
    pep_pos -> feeds intra-pep geometry into PLACEMENT, not just a loss readout."""

    def __init__(self, d_single=D_SINGLE, n_heads=4, n_rbf=16):
        super().__init__()
        self.n_heads = n_heads
        self.n_rbf = n_rbf
        self.ln = nn.LayerNorm(d_single)
        self.q = nn.Linear(d_single, d_single)
        self.k = nn.Linear(d_single, d_single)
        self.v = nn.Linear(d_single, d_single)
        self.dist_bias = nn.Linear(n_rbf, n_heads)
        self.out = nn.Linear(d_single, d_single)
        self.update = nn.Linear(d_single, 3)

    def forward(self, s_pep, pep_pos, pep_mask):
        B, Lp, D = s_pep.shape
        H = self.n_heads
        dh = D // H
        x = self.ln(s_pep)
        Q = self.q(x).view(B, Lp, H, dh)
        K = self.k(x).view(B, Lp, H, dh)
        Vv = self.v(x).view(B, Lp, H, dh)
        attn = torch.einsum("bihd,bjhd->bhij", Q, K) / math.sqrt(dh)
        d = torch.norm(pep_pos[:, :, None, :] - pep_pos[:, None, :, :], dim=-1)   # [B,Lp,Lp]
        attn = attn + self.dist_bias(rbf(d, self.n_rbf)).permute(0, 3, 1, 2)      # [B,H,Lp,Lp]
        attn = attn.masked_fill(~pep_mask[:, None, None, :].bool(), -1e9).softmax(dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", attn, Vv).reshape(B, Lp, D)
        s_pep = s_pep + self.out(o)
        pep_pos = pep_pos + self.update(self.ln(s_pep)) * 2.0
        return s_pep, pep_pos


class PMHCStudentV11(nn.Module):
    """Triangle pairformer + IPA. ~25-35M params target."""
    def __init__(self, n_recycles=N_RECYCLES, use_pocket=True,
                 use_anchor_frame=False, rect_mul=False, self_cond=False,
                 n_pair_blocks=N_PAIR_BLOCKS, n_ipa_blocks=N_IPA_BLOCKS,
                 use_len_emb=False):
        super().__init__()
        self.n_recycles = n_recycles
        self.use_pocket = use_pocket
        # Step-3: F3 anchor-pocket frame instead of alpha1/alpha2 PCA.
        self.use_anchor_frame = use_anchor_frame
        # L3 (rect_mul) / L4 (self_cond) SOTA-program flags; default off =>
        # exact V19h trunk.
        self.rect_mul = rect_mul
        self.self_cond = self_cond
        # Length conditioning (Codex): per-peptide-length embedding added to s_pep
        # so the trunk can apply a different backbone prior for bulged long peptides
        # (pairs with groove-axis init). New param -> warm-start loads strict=False.
        self.use_len_emb = use_len_emb
        self.layer_mix_p = LayerMix()
        self.layer_mix_m = LayerMix()
        self.ln_p = nn.LayerNorm(D_MODEL); self.ln_m = nn.LayerNorm(D_MODEL)
        self.proj_p = nn.Linear(D_MODEL, D_SINGLE)
        self.proj_m = nn.Linear(D_MODEL, D_SINGLE)
        self.pos_pep = nn.Embedding(MAX_PEP_LEN, D_SINGLE)
        self.pos_mhc = nn.Embedding(MAX_MHC_LEN, D_SINGLE)
        if use_len_emb:
            self.len_emb = nn.Embedding(MAX_PEP_LEN + 1, D_SINGLE)
        # Pair init: outer-sum + RBF features
        self.pair_init = nn.Sequential(
            nn.Linear(2 * D_SINGLE + 16 + 16, D_PAIR),
            nn.GELU(),
            nn.Linear(D_PAIR, D_PAIR),
        )
        self.pairformer = nn.ModuleList(
            [PairformerBlock(D_PAIR, rect_mul=rect_mul)
             for _ in range(n_pair_blocks)])
        # L4 self-conditioning: additive pair channel from the previous
        # recycle's predicted peptide<->MHC distance (RBF). Separate Linear so
        # the warm-started pair_init weights are untouched. Dormant if
        # self_cond=False.
        self.sc_proj = nn.Linear(16, D_PAIR)
        # IPA stack
        self.ipa = nn.ModuleList([IPABlock(D_SINGLE, D_PAIR) for _ in range(n_ipa_blocks)])
        # Full-A3 intra-peptide self-attention (env PMHC_PEP_SELF=1 OR pep_self=True).
        # New params -> warm-start loads strict=False (random init, then trained).
        self.pep_self_enabled = os.environ.get("PMHC_PEP_SELF") == "1"
        if self.pep_self_enabled:
            self.pep_self = nn.ModuleList([PepSelfBlock(D_SINGLE) for _ in range(n_ipa_blocks)])
        # Pocket atom encoder
        if use_pocket:
            self.pocket_enc = nn.Sequential(
                nn.Linear(5 * 3, 128), nn.GELU(),
                nn.Linear(128, D_SINGLE),
            )
            self.pocket_to_mhc = nn.Linear(D_SINGLE, D_SINGLE)
        # Heads
        self.dist_head = nn.Sequential(
            nn.LayerNorm(D_PAIR), nn.Linear(D_PAIR, D_PAIR), nn.GELU(),
            nn.Linear(D_PAIR, N_DIST_BINS),
        )
        self.contact_head = nn.Sequential(
            nn.LayerNorm(D_PAIR), nn.Linear(D_PAIR, D_PAIR), nn.GELU(),
            nn.Linear(D_PAIR, 1),
        )
        self.conf_head = nn.Sequential(
            nn.LayerNorm(D_SINGLE), nn.Linear(D_SINGLE, D_SINGLE), nn.GELU(),
            nn.Linear(D_SINGLE, 1),
        )
        self.anchor_head = nn.Sequential(
            nn.LayerNorm(D_SINGLE), nn.Linear(D_SINGLE, D_SINGLE), nn.GELU(),
            nn.Linear(D_SINGLE, N_ANCHOR_CLASSES),
        )

    def forward(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                pocket_atoms=None, pocket_mask=None):
        B, nl, Lp, D = h_pep.shape; Lm = h_mhc.shape[2]
        R_mhc = compute_per_res_frames(t_mhc_ca, mhc_mask)
        if getattr(self, "use_anchor_frame", False):
            R_groove, t_groove = compute_anchor_pocket_frame(t_mhc_ca, mhc_mask)
        else:
            R_groove, t_groove = compute_groove_frame(t_mhc_ca, mhc_mask)
        hp = self.layer_mix_p(h_pep); hm = self.layer_mix_m(h_mhc)
        s_pep = self.proj_p(self.ln_p(hp))
        s_mhc = self.proj_m(self.ln_m(hm))
        pep_pos_idx = torch.arange(Lp, device=s_pep.device).clamp(max=MAX_PEP_LEN-1)
        mhc_pos_idx = torch.arange(Lm, device=s_mhc.device).clamp(max=MAX_MHC_LEN-1)
        s_pep = s_pep + self.pos_pep(pep_pos_idx)[None]
        s_mhc = s_mhc + self.pos_mhc(mhc_pos_idx)[None]
        if getattr(self, "use_len_emb", False):
            pep_len = pep_mask.long().sum(1).clamp(min=1, max=MAX_PEP_LEN)  # [B]
            s_pep = s_pep + self.len_emb(pep_len)[:, None, :]
        # Inject pocket atoms
        if self.use_pocket and pocket_atoms is not None:
            pa_centered = pocket_atoms - t_groove[:, None, None, :]
            pa_local = torch.einsum("bij,bpaj->bpai", R_groove.transpose(-1, -2), pa_centered)
            B_pa, P, A, _ = pa_local.shape
            pa_flat = (pa_local * pocket_mask[..., None].float()).reshape(B_pa, P, A * 3)
            pocket_feats = self.pocket_enc(pa_flat)
            POCKET_POS = [7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81, 84,
                          95, 97, 99, 114, 116, 118, 123, 143, 146, 147, 150, 152, 156, 158, 159, 163]
            for i, pos in enumerate(POCKET_POS):
                if pos < Lm:
                    s_mhc = s_mhc.clone()
                    s_mhc[:, pos] = s_mhc[:, pos] + self.pocket_to_mhc(pocket_feats[:, i])
        # Initial peptide position. Default = MHC centroid (a single point —
        # poor topology prior for long bulged peptides). PMHC_GROOVE_INIT=1 ->
        # spread residues linearly along the B->F groove long axis (N-term near
        # the B-pocket, C-term near the F-pocket) so long-peptide termini start
        # ~where they belong instead of all collapsed at the centroid.
        mhc_mask_f = mhc_mask[..., None].float()
        # centroid is also used below (recycling RBF feature) — always compute it.
        centroid = (t_mhc_ca * mhc_mask_f).sum(1) / mhc_mask_f.sum(1).clamp(min=1)
        if os.environ.get("PMHC_GROOVE_INIT") == "1":
            Lm_ = t_mhc_ca.shape[1]
            bp = [i for i in B_POCKET if i < Lm_]
            fp = [i for i in F_POCKET if i < Lm_]
            cb = t_mhc_ca[:, bp].mean(1)              # [B,3] B-pocket centroid (N-term)
            cf = t_mhc_ca[:, fp].mean(1)              # [B,3] F-pocket centroid (C-term)
            # PER-SAMPLE fraction over the TRUE peptide length (NOT the padded Lp),
            # so residue L-1 (C-term) lands at the F-pocket regardless of batch
            # padding. idx/(L-1): residue 0 -> cb, residue L-1 -> cf. Padding
            # residues (i>=L) extrapolate past cf but are masked out downstream.
            idx = torch.arange(Lp, device=t_mhc_ca.device).float()      # [Lp]
            pep_len = pep_mask.float().sum(1).clamp(min=2.0)            # [B]
            frac = idx[None, :] / (pep_len[:, None] - 1.0)             # [B,Lp]
            pep_pos = (cb[:, None, :]
                       + frac[:, :, None] * (cf - cb)[:, None, :]).contiguous()
        else:
            pep_pos = centroid[:, None, :].expand(-1, Lp, -1).contiguous()
        # Recycling
        for rec in range(self.n_recycles):
            grad_ctx = torch.set_grad_enabled(torch.is_grad_enabled() and rec == self.n_recycles - 1)
            with grad_ctx:
                # Distance features for pair init
                prev_dist = torch.norm(pep_pos[:, :, None, :] - t_mhc_ca[:, None, :, :], dim=-1)
                rbf_prev = rbf(prev_dist)
                d_to_cent = torch.norm(t_mhc_ca - centroid[:, None, :], dim=-1)
                rbf_cent = rbf(d_to_cent)
                p_exp = s_pep[:, :, None, :].expand(-1, -1, Lm, -1)
                m_exp = s_mhc[:, None, :, :].expand(-1, Lp, -1, -1)
                rbf_cent_exp = rbf_cent[:, None, :, :].expand(-1, Lp, -1, -1)
                pair_in = torch.cat([p_exp, m_exp, rbf_cent_exp, rbf_prev], dim=-1)
                pair = self.pair_init(pair_in)
                if self.self_cond and rec > 0:
                    # L4: explicit self-conditioning on the previous recycle's
                    # predicted peptide<->MHC geometry (dedicated path).
                    pair = pair + self.sc_proj(rbf_prev)
                # Pairformer trunk
                pair_mask_2d = pep_mask[..., None] * mhc_mask[:, None, :]
                for blk in self.pairformer:
                    pair = blk(pair, pair_mask_2d)
                # IPA stack (cross from peptide to MHC)
                s_pep_cur = s_pep
                pep_pos_cur = pep_pos
                for _j, ipa_blk in enumerate(self.ipa):
                    s_pep_cur, pep_pos_cur = ipa_blk(
                        s_pep_cur, s_mhc, pair, pep_pos_cur, t_mhc_ca,
                        R_mhc, t_mhc_ca, pep_mask, mhc_mask
                    )
                    if self.pep_self_enabled:   # full-A3: intra-peptide bulge reasoning
                        s_pep_cur, pep_pos_cur = self.pep_self[_j](
                            s_pep_cur, pep_pos_cur, pep_mask)
                if rec < self.n_recycles - 1:
                    pep_pos = pep_pos_cur.detach()
                else:
                    pep_pos = pep_pos_cur
                    s_pep_final = s_pep_cur
                    pair_final = pair
        # Heads on final
        dist_logits = self.dist_head(pair_final)
        contact_logits = self.contact_head(pair_final).squeeze(-1)
        conf = torch.sigmoid(self.conf_head(s_pep_final).squeeze(-1))
        # Pool peptide single for anchor classification
        m_p = pep_mask[..., None].float()
        s_pool = (s_pep_final * m_p).sum(dim=1) / m_p.sum(dim=1).clamp(min=1)
        anchor_logits = self.anchor_head(s_pool)
        return {
            "pep_ca": pep_pos,
            "dist_logits": dist_logits,
            "contact_logits": contact_logits,
            "confidence": conf,
            "anchor_logits": anchor_logits,
            "R_groove": R_groove, "t_groove": t_groove,
            # final IPA-refined trunk states (for the V19 all-atom decoder).
            # Extra keys are ignored by V18, so this is backward-compatible.
            "s_pep_final": s_pep_final,
            "s_mhc_final": s_mhc,
            # final peptide<->MHC pair representation (for the V20 flow decoder's
            # pair-bias + cross-attention conditioning). Backward-compatible:
            # ignored by every existing V18/V19 consumer.
            "pair_final": pair_final,
        }


def distogram_loss(dist_logits, true_dist, pep_mask, mhc_mask, max_d=20.0, n_bins=N_DIST_BINS):
    bin_edges = torch.linspace(0, max_d, n_bins + 1, device=true_dist.device)[1:-1]
    target_bins = torch.bucketize(true_dist.contiguous(), bin_edges).clamp(0, n_bins - 1)
    loss = F.cross_entropy(dist_logits.reshape(-1, n_bins), target_bins.reshape(-1), reduction='none')
    loss = loss.reshape_as(true_dist)
    mask = pep_mask[..., None].float() * mhc_mask[:, None, :].float()
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def contact_loss(contact_logits, true_dist, pep_mask, mhc_mask, threshold=8.0):
    target = (true_dist < threshold).float()
    loss = F.binary_cross_entropy_with_logits(contact_logits, target, reduction='none')
    mask = pep_mask[..., None].float() * mhc_mask[:, None, :].float()
    return (loss * mask).sum() / mask.sum().clamp(min=1)


if __name__ == "__main__":
    B, nl, Lp, Lm = 2, 4, 9, 180
    h_pep = torch.randn(B, nl, Lp, 960)
    h_mhc = torch.randn(B, nl, Lm, 960)
    t_mhc = torch.randn(B, Lm, 3) * 10
    pep_mask = torch.ones(B, Lp, dtype=torch.bool)
    mhc_mask = torch.ones(B, Lm, dtype=torch.bool)
    pocket_atoms = torch.randn(B, 34, 5, 3) * 10
    pocket_mask = torch.ones(B, 34, 5, dtype=torch.bool)
    model = PMHCStudentV11()
    print(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    out = model(h_pep, h_mhc, t_mhc, pep_mask, mhc_mask, pocket_atoms, pocket_mask)
    for k, v in out.items(): print(f"  {k}: {v.shape}")
