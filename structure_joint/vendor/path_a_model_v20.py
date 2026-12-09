#!/usr/bin/env python
"""V20 — conditional FLOW-MATCHING all-atom peptide decoder on the V11 trunk.

Replaces the V19 deterministic 6D-rot+torsion decoder (the proven weakest link:
all-atom L-RMSD gap 2.34 vs Boltz 0.81) with a generative coordinate decoder:

  trunk (frozen in P2, warm-started from V18r) -> s_pep_final / s_mhc_final /
  pair_final  ==>  PeptideFlowDecoder integrates an ODE from Gaussian noise to
  the peptide atom14 coordinates, IN THE GROOVE-CENTERED SCAFFOLD FRAME.

Why flow matching (not DDPM): straight-line conditional-OT paths -> 12-16
sampling steps (latency budget), simple regression-to-velocity objective (stable
on the small P2 data), and coordinate-space generation natively represents
multimodal long-peptide bulges (sample-and-rank by medoid / confidence).

Everything is in CENTERED ÅNGSTROM (peptide coords minus the groove origin
t_groove); the MHC scaffold is FIXED and never generated. Distances for the
cross-attention bias are computed in the same centered-Å frame (translation
invariant), so units stay consistent end to end.
"""
from __future__ import annotations
import math
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from path_a_model_v11 import (
    PMHCStudentV11, D_SINGLE, D_PAIR, MAX_PEP_LEN, rbf,
)
from path_a_model_v19 import ConfidenceHead  # reused; calibrated in P4

N_ATOM14 = 14
import os


def env_graded_sigma(pep_mask, fallback):
    """Option D: per-residue FM-prior sigma. Reads PMHC_SIGMA_ANCHOR / PMHC_SIGMA_BULGE;
    if both set, returns a [B,Lp,1,1] tensor with TIGHT sigma at the anchor positions
    {idx 0 (P1), 1 (P2), L-1 (PΩ)} and LOOSE sigma at the central bulge, so the (solved)
    decoder generates the multimodal bulge from the good anchors+MHC instead of copying
    the trunk's wrong bulge Cα. If unset, returns the scalar `fallback` (default behavior)."""
    sa = os.environ.get("PMHC_SIGMA_ANCHOR")
    sb = os.environ.get("PMHC_SIGMA_BULGE")
    if sa is None or sb is None:
        return fallback
    sa, sb = float(sa), float(sb)
    L = pep_mask.float().sum(1)                                          # [B]
    idx = torch.arange(pep_mask.shape[1], device=pep_mask.device).float()[None]  # [1,Lp]
    is_anchor = (idx == 0) | (idx == 1) | (idx == (L[:, None] - 1))      # [B,Lp]
    base = L[:, None].expand(-1, pep_mask.shape[1])                      # [B,Lp] (for shape/dtype/dev)
    sig = torch.where(is_anchor, torch.full_like(base, sa), torch.full_like(base, sb))
    return sig[:, :, None, None]                                        # [B,Lp,1,1]
# 34 HLA-I groove pocket positions (must match the trunk's internal pocket loop,
# path_a_model_v11.py:434) so a use_pocket=True warm-started trunk gets its
# pocket signal exactly as V18r did at train time.
POCKET_POS = [7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81,
              84, 95, 97, 99, 114, 116, 118, 123, 143, 146, 147, 150, 152, 156,
              158, 159, 163]


def timestep_embedding(t, dim=128, max_period=1000.0):
    """Sinusoidal embedding of a per-sample time t in [0,1]. t:[B] -> [B,dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device) / max(half, 1))
    args = t[:, None].float() * freqs[None] * 1000.0
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class FMBlock(nn.Module):
    """One flow-decoder block: peptide-atom self-attention + cross-attention to
    MHC residues (pair-bias from pair_final + distance-RBF docking bias) +
    transition. Reuses the V11 IPA cross-attention intuition (peptide attends to
    the groove walls) but operates on per-atom tokens."""

    def __init__(self, d_tok=256, n_heads=8, d_pair=D_PAIR, d_single=D_SINGLE):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d_tok // n_heads
        self.d_tok = d_tok
        # peptide-atom self-attention
        self.ln_sa = nn.LayerNorm(d_tok)
        self.q = nn.Linear(d_tok, d_tok)
        self.k = nn.Linear(d_tok, d_tok)
        self.v = nn.Linear(d_tok, d_tok)
        self.o = nn.Linear(d_tok, d_tok)
        # cross-attention peptide-atoms -> MHC residues
        self.ln_ca = nn.LayerNorm(d_tok)
        self.cq = nn.Linear(d_tok, d_tok)
        self.ck = nn.Linear(d_single, d_tok)
        self.cv = nn.Linear(d_single, d_tok)
        # pair bias is pre-projected to n_heads once in the decoder (shared
        # pair_bias_in); each block only learns a distance-RBF docking bias.
        self.dist_bias = nn.Linear(16, n_heads)
        self.co = nn.Linear(d_tok, d_tok)
        # transition
        self.ln_tr = nn.LayerNorm(d_tok)
        self.tr = nn.Sequential(
            nn.Linear(d_tok, 4 * d_tok), nn.GELU(), nn.Linear(4 * d_tok, d_tok))

    def forward(self, x, tok_res, atom_mask_flat, s_mhc, pair_bias_pm,
                mhc_mask, atom_xyz, mhc_ca_c):
        """x:[B,T,d]; tok_res:[T] residue idx per atom token;
        atom_mask_flat:[B,T] bool; s_mhc:[B,Lm,Ds]; pair_bias_pm:[B,Lp,Lm,H]
        (pre-projected pair bias); mhc_mask:[B,Lm]; atom_xyz:[B,T,3] current
        coords (centered Å); mhc_ca_c:[B,Lm,3] MHC Cα (centered Å)."""
        B, T, _ = x.shape
        H, dh, Lm = self.n_heads, self.dh, s_mhc.shape[1]
        # --- peptide-atom self-attention ---
        xn = self.ln_sa(x)
        q = self.q(xn).view(B, T, H, dh)
        k = self.k(xn).view(B, T, H, dh)
        v = self.v(xn).view(B, T, H, dh)
        a = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(dh)
        a = a.masked_fill(~atom_mask_flat[:, None, None, :], -1e9)
        a = a.softmax(-1)
        out = torch.einsum("bhts,bshd->bthd", a, v).reshape(B, T, self.d_tok)
        x = x + self.o(out)
        # --- cross-attention atoms -> MHC ---
        xn = self.ln_ca(x)
        cq = self.cq(xn).view(B, T, H, dh)
        ck = self.ck(s_mhc).view(B, Lm, H, dh)
        cv = self.cv(s_mhc).view(B, Lm, H, dh)
        ca = torch.einsum("bthd,bmhd->bhtm", cq, ck) / math.sqrt(dh)
        pb = pair_bias_pm[:, tok_res].permute(0, 3, 1, 2)        # [B,H,T,Lm]
        d = torch.norm(atom_xyz[:, :, None, :] - mhc_ca_c[:, None, :, :], dim=-1)
        db = self.dist_bias(rbf(d)).permute(0, 3, 1, 2)          # [B,H,T,Lm]
        ca = ca + pb + db
        ca = ca.masked_fill(~mhc_mask[:, None, None, :], -1e9)
        ca = ca.softmax(-1)
        cout = torch.einsum("bhtm,bmhd->bthd", ca, cv).reshape(B, T, self.d_tok)
        x = x + self.co(cout)
        # --- transition ---
        x = x + self.tr(self.ln_tr(x))
        return x


class PeptideFlowDecoder(nn.Module):
    """Predicts the flow velocity v(x_t, t | trunk) for peptide atom14 coords in
    the groove-centered scaffold frame."""

    def __init__(self, d_tok=256, n_blocks=4, n_heads=8,
                 d_single=D_SINGLE, d_pair=D_PAIR, self_cond=True):
        super().__init__()
        self.d_tok = d_tok
        self.self_cond = self_cond
        self.atom_emb = nn.Embedding(N_ATOM14, d_tok)
        # token input = [coord(3), self-cond coord(3), trunk pep_ca(3),
        #                residue single(Ds)]. The trunk's IPA Cα is the strongest
        # signal (V19 builds on it); the flow refines/places all-atom around it
        # instead of regenerating Cα from noise.
        self.in_proj = nn.Linear(3 + 3 + 3 + d_single, d_tok)
        with torch.no_grad():
            self.in_proj.weight[:, 3:6].zero_()         # self-cond starts inert
        self.time_mlp = nn.Sequential(
            nn.Linear(128, d_tok), nn.SiLU(), nn.Linear(d_tok, d_tok))
        self.pair_bias_in = nn.Linear(d_pair, n_heads)  # shared pair projection
        self.blocks = nn.ModuleList(
            [FMBlock(d_tok, n_heads, n_heads, d_single) for _ in range(n_blocks)])
        # NOTE: FMBlock now takes a pre-projected pair bias (n_heads channels);
        # pass d_pair=n_heads so its own pair_bias Linear is a cheap identity-ish
        # refinement. (kept per-block for capacity.)
        self.ln_out = nn.LayerNorm(d_tok)
        self.out = nn.Linear(d_tok, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_t, t, s_pep, s_mhc, pair_final, pep_mask, mhc_mask,
                atom14_mask, mhc_ca_c, pep_ca_c, x_self=None):
        """x_t:[B,Lp,14,3] (centered Å); t:[B]; s_pep:[B,Lp,Ds];
        s_mhc:[B,Lm,Ds]; pair_final:[B,Lp,Lm,Dp]; mhc_ca_c:[B,Lm,3] centered;
        pep_ca_c:[B,Lp,3] trunk IPA Cα (centered)."""
        B, Lp, A, _ = x_t.shape
        dev = x_t.device
        T = Lp * A
        tok_res = torch.arange(Lp, device=dev).repeat_interleave(A)   # [T]
        tok_atom = torch.arange(A, device=dev).repeat(Lp)            # [T]
        xyz = x_t.reshape(B, T, 3)
        if x_self is None:
            x_self = torch.zeros_like(x_t)
        feat = torch.cat([xyz, x_self.reshape(B, T, 3),
                          pep_ca_c[:, tok_res], s_pep[:, tok_res]], dim=-1)
        h = self.in_proj(feat) + self.atom_emb(tok_atom)[None]
        h = h + self.time_mlp(timestep_embedding(t, 128))[:, None, :]
        atom_mask_flat = atom14_mask.reshape(B, T).bool()
        pair_bias_pm = self.pair_bias_in(pair_final)                 # [B,Lp,Lm,H]
        for blk in self.blocks:
            h = blk(h, tok_res, atom_mask_flat, s_mhc, pair_bias_pm,
                    mhc_mask, xyz, mhc_ca_c)
        v = self.out(self.ln_out(h)).reshape(B, Lp, A, 3)
        return v * atom14_mask[..., None].to(v.dtype)


# B2 induced-fit: groove-lining MHC residues whose SIDECHAINS contact the peptide.
# Indices are 0-based in the SERVED scaffold frame (H-start, i.e. PMHC_MHC_SHIFT=2
# applied) = mature-MHC position - 1. The canonical MHC-I peptide-contact set.
# FLAG (Codex review): verify these indices vs the served scaffold numbering — the
# project has a history of MHC registration off-by-N (the GS-leader bug).
CONTACT_MHC = tuple(p - 1 for p in (
    5, 7, 9, 24, 33, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81, 84,
    95, 97, 99, 114, 116, 123, 124, 143, 146, 147, 152, 156, 159, 160, 163, 167, 171))


class PeptideGrooveFlowDecoder(nn.Module):
    """B2 induced-fit decoder: JOINT flow-matching over [peptide atom14] +
    [contact-MHC residues' atom14]. The peptide and the groove sidechains denoise
    in the SAME ODE and attend to each other (FMBlock self-attention), so the
    groove adapts to the peptide and the peptide sees the adapting groove — solving
    the chicken-and-egg Codex flagged. Peptide prior = trunk Cα anchor; contact-MHC
    prior = canonical-scaffold positions. Only contact-MHC SIDECHAINS (atoms>=4) are
    mobile; their backbone (N,CA,C,O) stays fixed at the scaffold (0.11Å backbone
    finding -> don't move it). Non-contact MHC is the fixed cross-attention context.
    """

    def __init__(self, d_tok=256, n_blocks=4, n_heads=8,
                 d_single=D_SINGLE, d_pair=D_PAIR, self_cond=True):
        super().__init__()
        self.d_tok = d_tok
        self.self_cond = self_cond
        self.n_contact = len(CONTACT_MHC)
        self.register_buffer("contact_idx",
                             torch.tensor(CONTACT_MHC, dtype=torch.long), persistent=False)
        self.atom_emb = nn.Embedding(N_ATOM14, d_tok)
        self.type_emb = nn.Embedding(2, d_tok)              # 0=peptide, 1=mhc
        self.in_proj = nn.Linear(3 + 3 + 3 + d_single, d_tok)
        with torch.no_grad():
            self.in_proj.weight[:, 3:6].zero_()             # self-cond starts inert
        self.time_mlp = nn.Sequential(
            nn.Linear(128, d_tok), nn.SiLU(), nn.Linear(d_tok, d_tok))
        self.pair_bias_in = nn.Linear(d_pair, n_heads)
        self.blocks = nn.ModuleList(
            [FMBlock(d_tok, n_heads, n_heads, d_single) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(d_tok)
        self.out = nn.Linear(d_tok, 3)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x_pep, x_mhc, t, s_pep, s_mhc, pair_final, pep_mask, mhc_mask,
                pep_atom14_mask, mhc_contact_atom_mask, mhc_ca_c, pep_ca_c,
                scaf_contact_ca_c, x_self_pep=None, x_self_mhc=None,
                mhc_present_atom_mask=None):
        # mhc_contact_atom_mask = MOBILE atoms (sidechains) -> velocity output mask.
        # mhc_present_atom_mask = ALL valid contact atoms (incl. fixed backbone) ->
        # self-attention CONTEXT mask, so the fixed groove backbone stays visible
        # (Codex bug #3). Defaults to the mobile mask if not given.
        if mhc_present_atom_mask is None:
            mhc_present_atom_mask = mhc_contact_atom_mask
        """x_pep:[B,Lp,14,3] centered; x_mhc:[B,Nc,14,3] centered (contact-residue
        atoms); pep_ca_c:[B,Lp,3] trunk anchor; scaf_contact_ca_c:[B,Nc,3] scaffold
        Cα of the contact residues; mhc_contact_atom_mask:[B,Nc,14] mobile mask
        (sidechains only). Returns (v_pep[B,Lp,14,3], v_mhc[B,Nc,14,3])."""
        B, Lp, A, _ = x_pep.shape
        Nc = x_mhc.shape[1]
        dev = x_pep.device
        Tp, Tm = Lp * A, Nc * A
        cidx = self.contact_idx.to(dev)
        if x_self_pep is None:
            x_self_pep = torch.zeros_like(x_pep)
        if x_self_mhc is None:
            x_self_mhc = torch.zeros_like(x_mhc)
        res_pep = torch.arange(Lp, device=dev).repeat_interleave(A)
        res_mhc = (Lp + torch.arange(Nc, device=dev)).repeat_interleave(A)
        tok_res = torch.cat([res_pep, res_mhc])                       # [Tp+Tm]
        tok_atom = torch.cat([torch.arange(A, device=dev).repeat(Lp),
                              torch.arange(A, device=dev).repeat(Nc)])
        tok_type = torch.cat([torch.zeros(Tp, dtype=torch.long, device=dev),
                              torch.ones(Tm, dtype=torch.long, device=dev)])
        xyz = torch.cat([x_pep.reshape(B, Tp, 3), x_mhc.reshape(B, Tm, 3)], 1)
        xself = torch.cat([x_self_pep.reshape(B, Tp, 3),
                           x_self_mhc.reshape(B, Tm, 3)], 1)
        anchor = torch.cat([pep_ca_c[:, res_pep],
                            scaf_contact_ca_c[:, res_mhc - Lp]], 1)
        s_contact = s_mhc[:, cidx]                                    # [B,Nc,Ds]
        single = torch.cat([s_pep[:, res_pep],
                            s_contact[:, res_mhc - Lp]], 1)
        feat = torch.cat([xyz, xself, anchor, single], -1)
        h = (self.in_proj(feat) + self.atom_emb(tok_atom)[None]
             + self.type_emb(tok_type)[None])
        h = h + self.time_mlp(timestep_embedding(t, 128))[:, None, :]
        amask = torch.cat([pep_atom14_mask.reshape(B, Tp),
                           mhc_present_atom_mask.reshape(B, Tm)], 1).bool()
        pb_pep = self.pair_bias_in(pair_final)                        # [B,Lp,Lm,H]
        Hh = pb_pep.shape[-1]
        pb = torch.cat([pb_pep, x_pep.new_zeros(B, Nc, mhc_mask.shape[1], Hh)], 1)
        for blk in self.blocks:
            h = blk(h, tok_res, amask, s_mhc, pb, mhc_mask, xyz, mhc_ca_c)
        v = self.out(self.ln_out(h))
        v_pep = v[:, :Tp].reshape(B, Lp, A, 3) * pep_atom14_mask[..., None].to(v.dtype)
        v_mhc = v[:, Tp:].reshape(B, Nc, A, 3) * mhc_contact_atom_mask[..., None].to(v.dtype)
        return v_pep, v_mhc


RANKER_N_GEOM = 11   # centered-ca(3)+disp(3)+|disp|(1)+bond_prev(1)+bond_next(1)+mhc_dmin(1)+ncontact(1)


class PeptideSampleRanker(nn.Module):
    """SAMPLE-AWARE confidence (P4): predicts a generated sample's mean peptide-Cα
    error from its OWN geometry + trunk context, so best-of-K can pick the best
    sample instead of the consensus medoid. (The old ConfidenceHead saw only the
    trunk s_pep -> identical across samples -> useless for ranking.)"""

    def __init__(self, c_s=D_SINGLE, n_geom=RANKER_N_GEOM):
        super().__init__()
        self.geom = nn.Sequential(nn.Linear(n_geom, 64), nn.GELU(),
                                  nn.Linear(64, 64), nn.GELU())
        self.res = nn.Sequential(nn.LayerNorm(c_s + 64), nn.Linear(c_s + 64, 128),
                                 nn.GELU(), nn.Linear(128, 1))

    @staticmethod
    def geom_feats(glob_ca, trunk_ca, mhc_ca, t_groove, mhc_mask):
        """glob_ca/trunk_ca [N,Lp,3]; mhc_ca [N,Lm,3]; t_groove [N,3];
        mhc_mask [N,Lm]. Returns [N,Lp,RANKER_N_GEOM] (no grad to coords needed)."""
        cac = glob_ca - t_groove[:, None, :]
        disp = glob_ca - trunk_ca
        dnorm = disp.norm(dim=-1, keepdim=True)
        prev = torch.cat([glob_ca[:, :1], glob_ca[:, :-1]], 1)
        nxt = torch.cat([glob_ca[:, 1:], glob_ca[:, -1:]], 1)
        dprev = (glob_ca - prev).norm(dim=-1, keepdim=True)
        dnext = (glob_ca - nxt).norm(dim=-1, keepdim=True)
        d_pm = torch.cdist(glob_ca, mhc_ca) + (~mhc_mask[:, None, :]).float() * 1e4
        dmin = d_pm.min(-1, keepdim=True).values
        ncont = (d_pm < 8.0).float().sum(-1, keepdim=True) / 50.0
        return torch.cat([cac, disp, dnorm, dprev, dnext, dmin, ncont], -1)

    def forward(self, s_pep, geom, pep_mask):
        # s_pep [N,Lp,c_s]; geom [N,Lp,n_geom]; pep_mask [N,Lp] -> [N] mean pred err
        h = torch.cat([s_pep, self.geom(geom)], -1)
        err_res = F.softplus(self.res(h).squeeze(-1))
        m = pep_mask.float()
        return (err_res * m).sum(1) / m.sum(1).clamp(min=1)


class PMHCStudentV20(nn.Module):
    """V11 trunk (warm-started from V18r) + flow-matching peptide decoder.

    P2: construct to MATCH V18r (use_pocket=True, use_anchor_frame=True,
    rect_mul=False, self_cond=False) and FREEZE the trunk; only `flow` learns.
    P3+: rect_mul=True and scale the trunk, train end-to-end.
    """

    def __init__(self, n_recycles=3, use_pocket=True, use_anchor_frame=True,
                 rect_mul=False, self_cond=False, fm_blocks=4, fm_self_cond=True,
                 sigma0=3.0, n_pair_blocks=8, n_ipa_blocks=3, use_len_emb=False,
                 b2_groove=False):
        super().__init__()
        self.trunk = PMHCStudentV11(
            n_recycles=n_recycles, use_pocket=use_pocket,
            use_anchor_frame=use_anchor_frame, rect_mul=rect_mul,
            self_cond=self_cond, n_pair_blocks=n_pair_blocks,
            n_ipa_blocks=n_ipa_blocks, use_len_emb=use_len_emb)
        self.flow = PeptideFlowDecoder(n_blocks=fm_blocks, self_cond=fm_self_cond)
        self.conf_head = ConfidenceHead()
        self.ranker = PeptideSampleRanker()
        self.b2_groove = b2_groove
        if b2_groove:   # B2 induced-fit: joint peptide+groove flow (replaces self.flow path)
            self.groove_flow = PeptideGrooveFlowDecoder(n_blocks=fm_blocks,
                                                        self_cond=fm_self_cond)
        self.use_pocket = use_pocket
        self.sigma0 = float(sigma0)

    def groove_velocity(self, tr, x_pep_c, x_mhc_c, t, pep_mask, mhc_mask,
                        pep_atom14_mask, mhc_contact_atom_mask, t_mhc_ca,
                        scaffold_atom14_mhc, x_self_pep=None, x_self_mhc=None,
                        mhc_present_atom_mask=None):
        """B2 joint velocity. x_pep_c [B,Lp,14,3] / x_mhc_c [B,Nc,14,3] are
        groove-CENTERED. scaffold_atom14_mhc [B,Lm,14,3] (served canonical MHC).
        Returns (v_pep, v_mhc)."""
        tg = tr["t_groove"][:, None, :]
        mhc_ca_c = t_mhc_ca - tg
        pep_ca_c = self.pep_ca_centered(tr)
        cidx = self.groove_flow.contact_idx.to(x_pep_c.device)
        scaf_contact_ca_c = scaffold_atom14_mhc[:, cidx, 1, :] - tg     # [B,Nc,3]
        return self.groove_flow(
            x_pep_c, x_mhc_c, t, tr["s_pep_final"], tr["s_mhc_final"],
            tr["pair_final"], pep_mask, mhc_mask, pep_atom14_mask,
            mhc_contact_atom_mask, mhc_ca_c, pep_ca_c, scaf_contact_ca_c,
            x_self_pep, x_self_mhc, mhc_present_atom_mask=mhc_present_atom_mask)

    def score_samples(self, s_pep_t, glob_ca_t, trunk_ca_t, mhc_ca_t, t_groove_t,
                      pep_mask_t, mhc_mask_t):
        """[N=B*S] predicted per-sample mean Cα error. All inputs tiled to B*S.
        Grad flows only through self.ranker (coords are inputs)."""
        geom = PeptideSampleRanker.geom_feats(
            glob_ca_t, trunk_ca_t, mhc_ca_t, t_groove_t, mhc_mask_t)
        return self.ranker(s_pep_t, geom, pep_mask_t)

    # ---- trunk conditioning (run once per batch) ----
    def run_trunk(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                  scaffold_atom14_mhc=None, scaffold_mask_mhc=None):
        pocket_atoms = pocket_mask = None
        if self.use_pocket and scaffold_atom14_mhc is not None:
            idx = torch.tensor(POCKET_POS, device=t_mhc_ca.device)
            pocket_atoms = scaffold_atom14_mhc[:, idx, :5, :]        # [B,34,5,3]
            if scaffold_mask_mhc is not None:
                pocket_mask = scaffold_mask_mhc[:, idx, :5].bool()
            else:
                pocket_mask = torch.ones(pocket_atoms.shape[:3],
                                         dtype=torch.bool,
                                         device=t_mhc_ca.device)
        return self.trunk(h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                          pocket_atoms, pocket_mask)

    # ---- training velocity (trunk states passed in to avoid recompute) ----
    @staticmethod
    def pep_ca_centered(tr):
        return tr["pep_ca"] - tr["t_groove"][:, None, :]

    def flow_velocity(self, tr, x_t_c, t, pep_mask, mhc_mask, atom14_mask,
                      t_mhc_ca, x_self=None):
        mhc_ca_c = t_mhc_ca - tr["t_groove"][:, None, :]
        pep_ca_c = self.pep_ca_centered(tr)
        return self.flow(x_t_c, t, tr["s_pep_final"], tr["s_mhc_final"],
                         tr["pair_final"], pep_mask, mhc_mask, atom14_mask,
                         mhc_ca_c, pep_ca_c, x_self)

    # ---- inference: ODE integrate + best-of-N (medoid) selection ----
    @staticmethod
    def flow_confidence(samples, pep_mask):
        """Parameter-free confidence from flow self-consistency (Codex-blessed
        primary mechanism). samples:[B,S,Lp,14,3]. Returns per-residue Calpha
        spread [B,Lp] (lower = more confident), a global mean spread [B], and a
        0-1 pLDDT-like score exp(-spread). Validated: ranks real peptide-Calpha
        error (blind-84 Spearman 0.66, worst-quartile AUROC 0.87)."""
        ca = samples[:, :, :, 1, :]                          # [B,S,Lp,3]
        var = (ca - ca.mean(1, keepdim=True)).pow(2).sum(-1).mean(1)  # [B,Lp]
        spread = var.clamp(min=0).sqrt()                     # [B,Lp]
        m = pep_mask.float()
        gspread = (spread * m).sum(1) / m.sum(1).clamp(min=1)
        return {"pep_spread": spread, "global_spread": gspread,
                "pep_plddt_spread": torch.exp(-spread)}

    @torch.no_grad()
    def sample(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask, atom14_mask,
               scaffold_atom14_mhc=None, scaffold_mask_mhc=None,
               n_steps=16, n_samples=8, self_cond=True, anchor_override=None,
               use_ranker=False, return_ctx=False, return_confidence=False):
        # anchor_override [B,Lp,3] (global frame): if given, the FM prior is
        # anchored here instead of the trunk's IPA Cα. DIAGNOSTIC ONLY (e.g.
        # crystal-Cα oracle anchor) to isolate trunk-Cα error from decoder error.
        tr = self.run_trunk(h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                            scaffold_atom14_mhc, scaffold_mask_mhc)
        if anchor_override is not None:
            tr["pep_ca"] = anchor_override
        t_groove = tr["t_groove"]                       # [B,3]
        B, Lp, _ = tr["s_pep_final"].shape
        S = n_samples
        dev = h_pep.device

        def tile(z):
            return z.repeat_interleave(S, dim=0)

        tr_t = {k: (tile(v) if torch.is_tensor(v) and v.dim() >= 1 else v)
                for k, v in tr.items()}
        pm_t, mm_t = tile(pep_mask), tile(mhc_mask)
        a14_t = tile(atom14_mask)
        ca_t = tile(t_mhc_ca)
        # prior anchored at the trunk's IPA Cα (per residue, all 14 atoms) +
        # local jitter -> the flow only has to correct Cα error + place
        # sidechains, not regenerate the backbone from the groove origin.
        pep_ca_c_t = tr_t["pep_ca"] - tr_t["t_groove"][:, None, :]   # [B*S,Lp,3]
        anchor = pep_ca_c_t[:, :, None, :].expand(-1, -1, N_ATOM14, -1)
        _sig = env_graded_sigma(pm_t, self.sigma0)          # Option D: per-residue sigma (or scalar)
        x = (anchor + torch.randn_like(anchor) * _sig) * a14_t[..., None]
        x_self = torch.zeros_like(x) if self_cond else None
        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=dev)
        for i in range(n_steps):
            tc = ts[i].expand(B * S)
            v = self.flow_velocity(tr_t, x, tc, pm_t, mm_t, a14_t, ca_t, x_self)
            dt = (ts[i + 1] - ts[i])
            if self_cond:
                x_self = (x + (1.0 - ts[i]) * v).detach()
            x_eul = x + dt * v
            tn = ts[i + 1].expand(B * S)
            v2 = self.flow_velocity(tr_t, x_eul, tn, pm_t, mm_t, a14_t, ca_t,
                                    x_self)
            x = x + dt * 0.5 * (v + v2)
            x = x * a14_t[..., None]
        # back to global scaffold frame
        glob = x + tile(t_groove)[:, None, None, :]
        glob = glob.reshape(B, S, Lp, N_ATOM14, 3)
        best = self._medoid_select(glob, pep_mask)
        out = {"pep_atom14_samples": glob, "pep_atom14": best,
               "t_groove": t_groove}
        if return_confidence:
            out.update(self.flow_confidence(glob, pep_mask))
        if use_ranker or return_ctx:
            glob_ca_t = glob[:, :, :, 1, :].reshape(B * S, Lp, 3)
            if use_ranker:
                scores = self.score_samples(
                    tr_t["s_pep_final"], glob_ca_t, tr_t["pep_ca"], ca_t,
                    tr_t["t_groove"], pm_t, mm_t).reshape(B, S)
                out["sample_scores"] = scores
                idx = scores.argmin(-1)                 # lower predicted err = better
                out["pep_atom14"] = glob[torch.arange(B, device=glob.device), idx]
            if return_ctx:
                out["ctx"] = {"s_pep": tr_t["s_pep_final"], "trunk_ca": tr_t["pep_ca"],
                              "mhc_ca": ca_t, "t_groove": tr_t["t_groove"],
                              "pep_mask": pm_t, "mhc_mask": mm_t}
        return out

    @torch.no_grad()
    def sample_b2(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask, atom14_mask,
                  scaffold_atom14_mhc, scaffold_mask_mhc, n_steps=16, n_samples=8,
                  sigma_mhc=1.0):
        """B2 joint inference: integrate peptide AND contact-MHC sidechains together.
        Peptide x0 = trunk anchor; groove x0 = scaffold contact atoms (sidechain
        jitter). MHC backbone held fixed at scaffold each step. Returns the peptide
        (scored) + medoid select."""
        tr = self.run_trunk(h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                            scaffold_atom14_mhc, scaffold_mask_mhc)
        t_groove = tr["t_groove"]
        B, Lp, _ = tr["s_pep_final"].shape
        S = n_samples; dev = h_pep.device
        SC0 = 4
        tile = lambda z: z.repeat_interleave(S, dim=0)
        tr_t = {k: (tile(v) if torch.is_tensor(v) and v.dim() >= 1 else v)
                for k, v in tr.items()}
        pm_t, mm_t, a14_t = tile(pep_mask), tile(mhc_mask), tile(atom14_mask)
        ca_t = tile(t_mhc_ca)
        sca_t = tile(scaffold_atom14_mhc)
        cidx = self.groove_flow.contact_idx.to(dev)
        tg = tr_t["t_groove"]
        # peptide prior
        pep_ca_c = tr_t["pep_ca"] - tg[:, None, :]
        x_pep = ((pep_ca_c[:, :, None, :].expand(-1, -1, N_ATOM14, -1)
                  + torch.randn(B * S, Lp, N_ATOM14, 3, device=dev) * self.sigma0)
                 * a14_t[..., None])
        # groove prior: scaffold contact atoms (centered), sidechains jittered
        scaf_c = sca_t[:, cidx] - tg[:, None, None, :]              # [BS,Nc,14,3]
        present = tile(scaffold_mask_mhc)[:, cidx].bool()
        mob = present.clone(); mob[:, :, :SC0] = False
        x_mhc = torch.where(
            mob[..., None],
            scaf_c + torch.randn(B * S, len(cidx), N_ATOM14, 3, device=dev) * sigma_mhc,
            scaf_c)
        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=dev)

        def vel(xp, xm, tc):
            return self.groove_velocity(tr_t, xp, xm, tc, pm_t, mm_t, a14_t, mob,
                                        ca_t, sca_t, mhc_present_atom_mask=present)
        for i in range(n_steps):
            tc = ts[i].expand(B * S); dt = ts[i + 1] - ts[i]
            vp, vm = vel(x_pep, x_mhc, tc)
            xp_e = x_pep + dt * vp
            xm_e = torch.where(mob[..., None], x_mhc + dt * vm, scaf_c)
            vp2, vm2 = vel(xp_e, xm_e, ts[i + 1].expand(B * S))
            x_pep = (x_pep + dt * 0.5 * (vp + vp2)) * a14_t[..., None]
            x_mhc = torch.where(mob[..., None], x_mhc + dt * 0.5 * (vm + vm2), scaf_c)
        glob = (x_pep + tg[:, None, None, :]).reshape(B, S, Lp, N_ATOM14, 3)
        best = self._medoid_select(glob, pep_mask)
        return {"pep_atom14_samples": glob, "pep_atom14": best, "t_groove": t_groove}

    @staticmethod
    def _medoid_select(samples, pep_mask):
        """samples:[B,S,Lp,14,3]; pick the Cα-medoid sample per b (min sum of
        pairwise peptide-Cα RMSD to the other samples). Parameter-free selector
        for P2; replaced by a calibrated confidence head in P4."""
        B, S, Lp, _, _ = samples.shape
        ca = samples[:, :, :, 1, :]                     # [B,S,Lp,3]
        m = pep_mask[:, None, :, None].float()          # [B,1,Lp,1]
        diff = ca[:, :, None] - ca[:, None, :, :]       # [B,S,S,Lp,3]
        d2 = (diff ** 2).sum(-1) * pep_mask[:, None, None, :].float()
        rmsd = torch.sqrt(d2.sum(-1) / pep_mask.sum(-1).clamp(min=1)[:, None, None])
        score = rmsd.sum(-1)                            # [B,S] total distance
        idx = score.argmin(-1)                          # [B]
        return samples[torch.arange(B, device=samples.device), idx]


if __name__ == "__main__":
    torch.manual_seed(0)
    B, nl, Lp, Lm = 2, 4, 9, 180
    m = PMHCStudentV20(n_recycles=2, use_pocket=True, use_anchor_frame=True)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    nf = sum(p.numel() for p in m.flow.parameters()) / 1e6
    print(f"V20 total {n:.2f}M  (flow decoder {nf:.2f}M)")
    h_pep = torch.randn(B, nl, Lp, 960)
    h_mhc = torch.randn(B, nl, Lm, 960)
    t_mhc = torch.randn(B, Lm, 3) * 10
    sc_a14 = torch.randn(B, Lm, 14, 3) * 10
    sc_msk = torch.ones(B, Lm, 14, dtype=torch.bool)
    pep_mask = torch.ones(B, Lp, dtype=torch.bool)
    mhc_mask = torch.ones(B, Lm, dtype=torch.bool)
    a14m = torch.ones(B, Lp, 14, dtype=torch.bool)
    tr = m.run_trunk(h_pep, h_mhc, t_mhc, pep_mask, mhc_mask, sc_a14, sc_msk)
    print("trunk pair_final", tuple(tr["pair_final"].shape))
    x_t = torch.randn(B, Lp, 14, 3)
    t = torch.rand(B)
    v = m.flow_velocity(tr, x_t, t, pep_mask, mhc_mask, a14m, t_mhc)
    print("velocity", tuple(v.shape))
    out = m.sample(h_pep, h_mhc, t_mhc, pep_mask, mhc_mask, a14m, sc_a14, sc_msk,
                   n_steps=4, n_samples=3)
    print("samples", tuple(out["pep_atom14_samples"].shape),
          "best", tuple(out["pep_atom14"].shape))
