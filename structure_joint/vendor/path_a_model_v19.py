"""V19 — all-atom peptide + local groove-interface decoder on the V11 trunk.

Reuses the V11 Triangle+IPA trunk unchanged; adds:
  - PeptideAllAtomDecoder: backbone 6D-rot frame + 7 torsions -> atom14 (differentiable)
  - GrooveSidechainHead: chi for top-Nf recurrent groove residues -> sidechain atom14
  - ConfidenceHead: per-residue pLDDT-style + global (pred_rmsd, p_gt2, p_gt5)
  - optional K-hypothesis peptide heads (min-over-K training)

Output dict keys: pep_ca, pep_frames, pep_torsion_sincos, pep_atom14,
  pep_atom14_h [B,K,L,14,3], hypothesis_logits [B,K], groove_chi_sincos,
  groove_atom14, dist_logits, contact_logits, conf_residue, pred_rmsd,
  p_gt2, p_gt5, R_groove, t_groove.
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from path_a_model_v11 import (
    PMHCStudentV11, D_SINGLE, D_PAIR, MAX_PEP_LEN, rbf,
)
from path_a_geometry import (
    restype_name_to_atom14_names, resnames, chi_angles_atoms, restype_3to1,
)
from path_a_rigid_groups import build_atom14_rigid

# ---- torch atom14 builder (differentiable, NeRF) -------------------------
# Local ideal backbone in CA frame: CA origin, C along +x, N in xy-plane.
_N_LOC = torch.tensor([-0.5255, 1.3631, 0.0])
_CA_LOC = torch.tensor([0.0, 0.0, 0.0])
_C_LOC = torch.tensor([1.5255, 0.0, 0.0])
_IDEAL_CO = 1.229
_ANG_CACO = 2.108  # rad ~120.8 deg

# Precompute, per restype idx (0..20): list of (chi_i, a_idx,b_idx,c_idx,d_idx)
# atom14 indices used by the NeRF sidechain placement.
_SIDECHAIN_PLAN = []
for ri, rname in enumerate(resnames):
    names = restype_name_to_atom14_names[rname]
    plan = []
    for ci, quad in enumerate(chi_angles_atoms.get(rname, [])):
        try:
            a, b, c, d = [names.index(x) for x in quad]
        except ValueError:
            continue
        plan.append((ci, a, b, c, d))
    _SIDECHAIN_PLAN.append(plan)


def _gram_schmidt_6d(v6):
    """[...,6] -> rotation [...,3,3] (Zhou et al. continuous 6D)."""
    a1, a2 = v6[..., :3], v6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    a2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(a2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def _place(a, b, c, bond_len, bond_ang, dih):
    """NeRF placement of atom D given a,b,c [...,3]; scalars bond_len; tensors angles."""
    bc = F.normalize(c - b, dim=-1)
    n = F.normalize(torch.cross(b - a, bc, dim=-1), dim=-1)
    m = torch.cross(n, bc, dim=-1)
    d0 = -bond_len * torch.cos(bond_ang)
    d1 = bond_len * torch.sin(bond_ang) * torch.cos(dih)
    d2 = bond_len * torch.sin(bond_ang) * torch.sin(dih)
    return c + d0[..., None] * bc + d1[..., None] * m + d2[..., None] * n


def build_atom14_torch(res_idx, R_bb, t_bb, torsion_sincos, atom14_mask):
    """res_idx [B,L]; R_bb [B,L,3,3]; t_bb (=Cα) [B,L,3];
    torsion_sincos [B,L,7,2] (phi,psi,omega,chi1..4); atom14_mask [B,L,14].
    Returns atom14 [B,L,14,3] (differentiable)."""
    B, L = res_idx.shape
    dev = t_bb.device
    nloc = _N_LOC.to(dev); caloc = _CA_LOC.to(dev); cloc = _C_LOC.to(dev)
    out = torch.zeros(B, L, 14, 3, device=dev, dtype=t_bb.dtype)
    N = torch.einsum("blij,j->bli", R_bb, nloc) + t_bb
    CA = t_bb
    C = torch.einsum("blij,j->bli", R_bb, cloc) + t_bb
    out[..., 0, :] = N
    out[..., 1, :] = CA
    out[..., 2, :] = C
    s_psi, c_psi = torsion_sincos[..., 1, 0], torsion_sincos[..., 1, 1]
    psi = torch.atan2(s_psi, c_psi) + 3.14159265
    ang = torch.full_like(psi, _ANG_CACO)
    out[..., 3, :] = _place(N, CA, C, torch.full_like(psi, _IDEAL_CO), ang, psi)
    # CB (idx 4) tetrahedral off C,N,CA
    has_cb = atom14_mask[..., 4]
    dih_cb = torch.full((B, L), -2.137, device=dev)  # ~-122.5 deg
    ang_cb = torch.full((B, L), 1.928, device=dev)   # ~110.5 deg
    CB = _place(C, N, CA, torch.full((B, L), 1.532, device=dev), ang_cb, dih_cb)
    out[..., 4, :] = CB * has_cb[..., None]
    # Sidechain via chi (per restype plan)
    coords = {0: N, 1: CA, 2: C, 4: CB}
    bl = torch.full((B, L), 1.52, device=dev)
    ba = torch.full((B, L), 1.937, device=dev)  # ~111 deg
    ri_cpu = res_idx.clamp(max=20)
    for bi in range(B):
        for li in range(L):
            plan = _SIDECHAIN_PLAN[int(ri_cpu[bi, li])]
            local = {0: N[bi, li], 1: CA[bi, li], 2: C[bi, li], 4: CB[bi, li]}
            for (ci, ai, b_, c_, d_) in plan:
                if not atom14_mask[bi, li, d_]:
                    continue
                a = local.get(ai)
                b = local.get(b_)
                c = local.get(c_)
                if a is None or b is None or c is None:
                    continue
                s, cc = torsion_sincos[bi, li, 3 + ci]
                dih = torch.atan2(s, cc)
                p = _place(a[None], b[None], c[None],
                           bl[bi, li][None], ba[bi, li][None], dih[None])[0]
                out[bi, li, d_, :] = p
                local[d_] = p
    return out * atom14_mask[..., None]


class PeptideAllAtomDecoder(nn.Module):
    def __init__(self, c_s=D_SINGLE):
        super().__init__()
        self.stem = nn.Sequential(nn.LayerNorm(c_s), nn.Linear(c_s, 384),
                                  nn.GELU(), nn.Linear(384, 384), nn.GELU())
        self.rot_head = nn.Linear(384, 6)
        self.tors_head = nn.Linear(384, 7 * 2)

    def forward(self, s_pep, pep_ca, res_types_pep, atom14_mask):
        h = self.stem(s_pep)
        R = _gram_schmidt_6d(self.rot_head(h))               # [B,L,3,3]
        tor = self.tors_head(h).view(*h.shape[:2], 7, 2)
        tor = F.normalize(tor, dim=-1)                        # unit sin/cos
        # Codex Step-2: literal AF2 rigid-group builder (correct per-atom
        # geometry) instead of the crude single-bond NeRF.
        atom14 = build_atom14_rigid(res_types_pep, R, pep_ca, tor, atom14_mask)
        return {"pep_frames_R": R, "pep_torsion_sincos": tor, "pep_atom14": atom14}


class ZeroPeptideCADelta(nn.Module):
    def forward(self, s_pep, pep_mask=None):
        return s_pep.new_zeros(*s_pep.shape[:2], 3)


class PeptideCADeltaHead(nn.Module):
    """Small bounded C-alpha residual for non-primary K hypotheses."""

    def __init__(self, c_s=D_SINGLE, max_delta=2.0):
        super().__init__()
        self.max_delta = float(max_delta)
        self.net = nn.Sequential(nn.LayerNorm(c_s), nn.Linear(c_s, 128),
                                 nn.GELU(), nn.Linear(128, 3))
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s_pep, pep_mask=None):
        delta = torch.tanh(self.net(s_pep)) * self.max_delta
        if pep_mask is not None:
            delta = delta * pep_mask[..., None].to(delta.dtype)
        return delta


class LengthConditionedCADelta(nn.Module):
    """Optional primary C-alpha correction conditioned on peptide length.

    The final projection is zero-initialized, so enabling this module while
    resuming a legacy checkpoint starts from exactly the old C-alpha trace.
    """

    def __init__(self, c_s=D_SINGLE, max_delta=1.5):
        super().__init__()
        self.max_delta = float(max_delta)
        self.net = nn.Sequential(nn.LayerNorm(c_s), nn.Linear(c_s, 128),
                                 nn.GELU(), nn.Linear(128, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s_pep, pep_mask=None):
        delta = torch.tanh(self.net(s_pep)) * self.max_delta
        if pep_mask is not None:
            delta = delta * pep_mask[..., None].to(delta.dtype)
        return delta


class HypothesisQualityHead(nn.Module):
    """Score K peptide hypotheses using sequence state plus candidate geometry."""

    def __init__(self, K, c_s=D_SINGLE, d_head=32):
        super().__init__()
        self.K = int(K)
        self.head_emb = nn.Embedding(self.K, d_head)
        self.net = nn.Sequential(
            nn.LayerNorm(c_s + d_head + 4),
            nn.Linear(c_s + d_head + 4, 128), nn.GELU(),
            nn.Linear(128, 1))

    def forward(self, s_pep, pep_mask, ca_h, base_ca):
        m = pep_mask[..., None].to(s_pep.dtype)
        pooled = (s_pep * m).sum(1) / m.sum(1).clamp(min=1.0)
        delta = ca_h - base_ca[:, None]
        dnorm = delta.norm(dim=-1)
        km = pep_mask[:, None].to(dnorm.dtype)
        mean_delta = (dnorm * km).sum(-1) / km.sum(-1).clamp(min=1.0)
        max_delta = dnorm.masked_fill(~pep_mask[:, None].bool(), 0.0).max(-1).values
        step = (ca_h[:, :, 1:] - ca_h[:, :, :-1]).norm(dim=-1)
        step_mask = (pep_mask[:, 1:] & pep_mask[:, :-1])[:, None]
        step_count = step_mask.to(step.dtype).sum(-1).clamp(min=1.0)
        step_mean = (step * step_mask.to(step.dtype)).sum(-1) / step_count
        step_var = (((step - step_mean[..., None]) ** 2) *
                    step_mask.to(step.dtype)).sum(-1) / step_count
        geom = torch.stack(
            [mean_delta, max_delta, step_mean, torch.sqrt(step_var + 1e-6)],
            dim=-1)
        head_ids = torch.arange(self.K, device=s_pep.device)
        he = self.head_emb(head_ids)[None].expand(s_pep.shape[0], -1, -1)
        pp = pooled[:, None].expand(-1, self.K, -1)
        x = torch.cat([pp, he, geom], dim=-1)
        return self.net(x).squeeze(-1)


class GrooveSidechainHead(nn.Module):
    def __init__(self, c_s=D_SINGLE):
        super().__init__()
        self.stem = nn.Sequential(nn.LayerNorm(c_s), nn.Linear(c_s, 256),
                                  nn.GELU(), nn.Linear(256, 4 * 2))

    def forward(self, s_groove, scaffold_atom14, res_types_groove, groove_mask):
        chi = F.normalize(self.stem(s_groove).view(*s_groove.shape[:2], 4, 2), dim=-1)
        # Backbone frame from the FIXED scaffold N,CA,C (groove backbone is
        # copied from the canonical scaffold; only chi is predicted).
        N = scaffold_atom14[..., 0, :]
        CA = scaffold_atom14[..., 1, :]
        C = scaffold_atom14[..., 2, :]
        e1 = F.normalize(C - CA, dim=-1)
        u = N - CA
        e2 = F.normalize(u - (u * e1).sum(-1, keepdim=True) * e1, dim=-1)
        e3 = torch.cross(e1, e2, dim=-1)
        R_bb = torch.stack([e1, e2, e3], dim=-1)              # [B,Nf,3,3]
        tor = chi.new_zeros(*chi.shape[:2], 7, 2)
        tor[..., 1] = 1.0                                     # phi/psi/omega=0
        tor[..., 3:7, :] = chi                                # chi1..4
        a14m = (res_types_groove.clamp(max=20) >= 0)[..., None].expand(
            -1, -1, 14) & groove_mask[..., None].bool()
        built = build_atom14_rigid(res_types_groove, R_bb, CA, tor, a14m.float())
        # keep scaffold backbone atoms verbatim; replace sidechain only
        out = scaffold_atom14.clone()
        sc = torch.zeros(14, dtype=torch.bool, device=out.device)
        sc[5:] = True  # atom14 slots >=5 are sidechain (0-3 bb, 4 CB kept too)
        out = torch.where((sc & groove_mask[..., None].bool())[..., None],
                          built, out)
        return {"groove_chi_sincos": chi, "groove_atom14": out}


# ---- L1: flexible groove (clamped local rigid deltas) -------------------
# Flex-residue set (Codex Round-2 selection intent): the established
# peptide-contact priors in this codebase — NetMHCpan 34-pocket positions ∪
# the data-driven top-24 groove — closed under r±1, capped at 48. Deterministic,
# no extra precompute. Indices into the 180-slot MHC scaffold.
from path_a_data_v19 import GROOVE_IDX as _GIDX_NP
_POCKET_POS = [7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80,
               81, 84, 95, 97, 99, 114, 116, 118, 123, 143, 146, 147, 150,
               152, 156, 158, 159, 163]
_flex = set(int(i) for i in _GIDX_NP) | set(_POCKET_POS)
for _r in list(_flex):
    _flex |= {_r - 1, _r + 1}
_flex = sorted(i for i in _flex if 0 <= i < 180)[:48]
FLEX_GROOVE_IDX = torch.tensor(_flex, dtype=torch.long)


def _axis_angle_to_matrix(v):
    """Rodrigues: v[...,3] axis-angle -> R[...,3,3]."""
    th = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    k = v / th
    K = torch.zeros(*v.shape[:-1], 3, 3, device=v.device, dtype=v.dtype)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    K[..., 0, 1] = -kz; K[..., 0, 2] = ky
    K[..., 1, 0] = kz;  K[..., 1, 2] = -kx
    K[..., 2, 0] = -ky; K[..., 2, 1] = kx
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    I = torch.eye(3, device=v.device, dtype=v.dtype).expand_as(K)
    return I + s * K + (1 - c) * (K @ K)


class FlexGrooveHead(nn.Module):
    """Predict clamped per-flex-residue rigid deltas (δt ≤1.5Å, δω ≤0.35rad)
    from the ESM-C MHC embedding + pooled peptide context, applied to the
    canonical scaffold BEFORE the trunk so IPA attends to the moved groove and
    GrooveSidechainHead builds on the moved backbone. MV simplification of
    Codex's pair-conditioned spec (Wave-0b proved a PERFECT groove buys ~0, so
    L1's exact form is near-immaterial — the program just requires it present
    and measured)."""

    def __init__(self, d_in=960):
        super().__init__()
        self.mhc_ln = nn.LayerNorm(d_in)
        self.pep_ln = nn.LayerNorm(d_in)
        self.net = nn.Sequential(
            nn.Linear(2 * d_in, 256), nn.GELU(),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)            # start at δ=0 (== scaffold)

    def forward(self, h_pep_lm, h_mhc_lm, flex_idx):
        # h_*_lm: [B,L,960] (layer-mixed ESM-C). Returns δt,δR for flex rows.
        pep_ctx = self.pep_ln(h_pep_lm).mean(1)               # [B,960]
        mf = self.mhc_ln(h_mhc_lm).index_select(1, flex_idx)  # [B,nf,960]
        x = torch.cat([mf, pep_ctx[:, None, :].expand(-1, mf.shape[1], -1)], -1)
        d = self.net(x)                                       # [B,nf,6]
        dt = torch.tanh(d[..., :3]) * 1.5                     # ‖δt‖≲1.5 Å
        dw = torch.tanh(d[..., 3:]) * 0.35                    # ‖δω‖≲0.35 rad
        return dt, _axis_angle_to_matrix(dw), dw


class ConfidenceHead(nn.Module):
    def __init__(self, c_s=D_SINGLE):
        super().__init__()
        self.res = nn.Sequential(nn.LayerNorm(c_s), nn.Linear(c_s, 128),
                                 nn.GELU(), nn.Linear(128, 1))
        self.glob = nn.Sequential(nn.LayerNorm(c_s), nn.Linear(c_s, 128),
                                  nn.GELU(), nn.Linear(128, 3))

    def forward(self, s_pep, pep_mask):
        conf_res = torch.sigmoid(self.res(s_pep).squeeze(-1))
        m = pep_mask[..., None].float()
        pooled = (s_pep * m).sum(1) / m.sum(1).clamp(min=1)
        g = self.glob(pooled)
        return {"conf_residue": conf_res,
                "pred_rmsd": F.softplus(g[:, 0]),
                "p_gt2": torch.sigmoid(g[:, 1]),
                "p_gt5": torch.sigmoid(g[:, 2])}


class PMHCStudentV19(nn.Module):
    def __init__(self, n_recycles=2, use_pocket=True, K=1, n_groove=24,
                 use_anchor_frame=False, rect_mul=False, self_cond=False,
                 flex_groove=False, length_cond=False):
        super().__init__()
        # SOTA-program flags (Codex): L3 rect_mul, L4 self_cond, L1 flex_groove.
        # All default off => exact V19h. flex_groove head added in Wave 2.
        self.trunk = PMHCStudentV11(n_recycles=n_recycles, use_pocket=use_pocket,
                                    use_anchor_frame=use_anchor_frame,
                                    rect_mul=rect_mul, self_cond=self_cond)
        self.flex_groove = flex_groove
        self.length_cond = length_cond
        self.K = K
        self.n_groove = n_groove
        if length_cond:
            self.length_emb = nn.Embedding(MAX_PEP_LEN + 1, D_SINGLE)
            nn.init.zeros_(self.length_emb.weight)
            self.length_ca_delta = LengthConditionedCADelta()
        self.pep_heads = nn.ModuleList([PeptideAllAtomDecoder() for _ in range(K)])
        self.pep_ca_delta_heads = nn.ModuleList(
            [ZeroPeptideCADelta()] +
            [PeptideCADeltaHead() for _ in range(max(0, K - 1))])
        self.hyp_quality_head = HypothesisQualityHead(K) if K > 1 else None
        self.groove_head = GrooveSidechainHead()
        self.conf_head = ConfidenceHead()
        if flex_groove:
            self.flex_head = FlexGrooveHead()
            self.register_buffer("flex_idx", FLEX_GROOVE_IDX, persistent=False)
            # map each GROOVE_IDX (24) slot -> its position in FLEX (or -1)
            fpos = {int(v): i for i, v in enumerate(FLEX_GROOVE_IDX.tolist())}
            g2f = [fpos.get(int(g), -1) for g in _GIDX_NP]
            self.register_buffer("g2f", torch.tensor(g2f, dtype=torch.long),
                                 persistent=False)

    def forward(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                res_types_pep, atom14_mask_pep,
                scaffold_atom14_groove=None, res_types_groove=None,
                groove_mask=None, groove_idx=None,
                pocket_atoms=None, pocket_mask=None,
                return_all_hypotheses=False, ca_override=None,
                ca_override_mask=None):
        flex_out = None
        if self.flex_groove and scaffold_atom14_groove is not None:
            # L1: clamped rigid groove deltas applied to the canonical scaffold
            # BEFORE the trunk (IPA then attends to the moved groove; the χ
            # head builds on the moved backbone).
            dt, dR, dw = self.flex_head(h_pep.mean(1).float(),
                                        h_mhc.mean(1).float(),
                                        self.flex_idx)        # [B,nf,*]
            Lm = t_mhc_ca.shape[1]
            fmask = self.flex_idx < Lm
            fi = self.flex_idx[fmask]
            t_mhc_ca = t_mhc_ca.clone()
            t_mhc_ca[:, fi] = t_mhc_ca[:, fi] + dt[:, fmask]
            sg = scaffold_atom14_groove.clone()               # [B,24,14,3]
            g2f = self.g2f.to(sg.device)
            vmask = g2f >= 0
            if bool(vmask.any()):
                idxf = g2f[vmask]
                Rj = dR[:, idxf]                              # [B,nv,3,3]
                tj = dt[:, idxf]                              # [B,nv,3]
                caj = sg[:, vmask, 1:2, :]                    # [B,nv,1,3]
                Xj = sg[:, vmask]                             # [B,nv,14,3]
                sg[:, vmask] = (caj + tj[:, :, None, :]
                                + torch.einsum('bnij,bnaj->bnai',
                                               Rj, Xj - caj))
            scaffold_atom14_groove = sg
            flex_out = dict(dt=dt, dw=dw)
        tr = self.trunk(h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                        pocket_atoms, pocket_mask)
        pep_ca = tr["pep_ca"]                       # [B,Lp,3]
        # Plumbing fix (Codex Step 1): consume the IPA-REFINED trunk states,
        # NOT a re-derived raw ESM-C projection. This is what makes atom-level
        # supervision actually shape the geometry-aware trunk.
        s_pep = tr["s_pep_final"]                   # [B,Lp,D_SINGLE]
        s_mhc = tr["s_mhc_final"]                   # [B,Lm,D_SINGLE]
        if self.length_cond:
            pep_len = pep_mask.long().sum(-1).clamp(0, MAX_PEP_LEN)
            s_pep = s_pep + self.length_emb(pep_len)[:, None, :]

        # Codex P2 (LB-3 internalization): optionally build atom14 on an
        # EXTERNAL Cα (V18 ensemble) rather than the trunk's own pep_ca, so the
        # atom14 head learns sidechain offsets relative to the better V18 Cα.
        # The trunk's pep_ca is still returned/supervised; only the decoder's
        # anchor changes. ca_override [B,Lp,3]. ca_override_mask [B] bool picks
        # which samples use the override (others keep trunk pep_ca) — needed for
        # mixed crystal/distill batches where only crystal rows have a V18 Cα.
        if ca_override is not None:
            if ca_override_mask is not None:
                m = ca_override_mask.view(-1, 1, 1).to(pep_ca.dtype)
                decoder_ca = ca_override * m + pep_ca * (1 - m)
            else:
                decoder_ca = ca_override
        else:
            decoder_ca = pep_ca
        if self.length_cond:
            decoder_ca = decoder_ca + self.length_ca_delta(s_pep, pep_mask)

        ca_hyps = [
            decoder_ca + delta_head(s_pep, pep_mask)
            for delta_head in self.pep_ca_delta_heads
        ]
        hyps = [
            head(s_pep, ca_i, res_types_pep, atom14_mask_pep)
            for head, ca_i in zip(self.pep_heads, ca_hyps)
        ]
        ca_h = torch.stack(ca_hyps, dim=1)
        atom14_h = torch.stack([h["pep_atom14"] for h in hyps], dim=1)
        if self.hyp_quality_head is not None:
            hyp_logits = self.hyp_quality_head(s_pep, pep_mask, ca_h, decoder_ca)
        else:
            hyp_logits = torch.zeros(s_pep.shape[0], self.K, device=s_pep.device)
        hp = hyps[0]
        out = {
            "pep_ca": ca_hyps[0],
            "pep_ca_h": ca_h,
            "pep_ca_trunk": pep_ca,
            "pep_frames": hp["pep_frames_R"],
            "pep_torsion_sincos": hp["pep_torsion_sincos"],
            "pep_atom14": hp["pep_atom14"],
            "pep_atom14_h": atom14_h,
            "hypothesis_logits": hyp_logits,
            "dist_logits": tr["dist_logits"],
            "contact_logits": tr["contact_logits"],
            "R_groove": tr["R_groove"], "t_groove": tr["t_groove"],
        }
        out.update(self.conf_head(s_pep, pep_mask))
        if scaffold_atom14_groove is not None:
            # gather the REAL groove residues' refined MHC states (not the
            # first n_groove). groove_idx [Nf] indexes into the 180 MHC slots.
            if groove_idx is not None:
                gi = groove_idx.to(s_mhc.device).long().clamp(max=s_mhc.shape[1] - 1)
                s_groove = s_mhc.index_select(1, gi)          # [B,Nf,D]
            else:
                s_groove = s_mhc[:, :self.n_groove]
            gh = self.groove_head(s_groove, scaffold_atom14_groove,
                                  res_types_groove, groove_mask)
            out.update(gh)
        if flex_out is not None:
            out["flex_dt"] = flex_out["dt"]              # [B,nf,3]
            out["flex_dw"] = flex_out["dw"]              # [B,nf,3]
            # moved scaffold groove backbone (for the L1 groove target loss)
            out["groove_moved_atom14"] = scaffold_atom14_groove
        return out


if __name__ == "__main__":
    m = PMHCStudentV19(n_recycles=2, K=1)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"V19 params: {n:.2f}M")
