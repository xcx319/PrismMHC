"""PrismMHC Joint A2: Induced-Fit MHC Groove Backbone + Joint Peptide/MHC-Sidechain Flow Matching.

Architecture:
1. PMHCStudentV11 trunk (31.8M params, 100% weight-compatible with clean adapted_seed43_50k.pt).
2. PairInformedMHCUpdater: 2 cross-attention + pair-bias blocks feeding 3D peptide geometry back into all 180 MHC groove residues.
3. GrooveBackboneInducedFitHead: zero-initialized bounded rigid frame residual (dt <= 2.0A, dw <= 0.25rad) across 180-aa alpha1-alpha2 groove.
4. JointPeptideGrooveFlowDecoder: 4-block joint atom14 flow matching over [peptide (0..13)] + [verified contact-MHC sidechains (4..13)]
   with updated MHC backbone (0..3) as fixed-per-step self-attention context and query-allele restype conditioning.
"""
from pathlib import Path
import math
import os, sys
os.environ.setdefault('PMHC_N_LAYERS', '4')
os.environ.setdefault('PMHC_PEP_SELF', '0')
os.environ.setdefault('PMHC_GROOVE_INIT', '1')
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "inherited_code/vendor"))
from path_a_model_v11 import PMHCStudentV11, D_SINGLE, D_PAIR, rbf
from path_a_geometry import restype_atom14_mask
N_ATOM14 = 14
from path_a_model_v20 import timestep_embedding, FMBlock, POCKET_POS


def _axis_angle_to_matrix(v):
    """Rodrigues formula: [..., 3] -> [..., 3, 3] in float32 for numerical stability."""
    orig_dtype = v.dtype
    v = v.float()
    th = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=1e-7)
    k = v / th
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)
    s = torch.sin(th)[..., None]
    c = torch.cos(th)[..., None]
    I = torch.eye(3, device=v.device, dtype=torch.float32).expand_as(K)
    R = I + s * K + (1.0 - c) * (K @ K)
    return R.to(orig_dtype)


class PairInformedMHCBlock(nn.Module):
    """Updates MHC single representations by cross-attending to 3D-placed peptide + pair_final + RBF distance."""
    def __init__(self, d_s=D_SINGLE, d_p=D_PAIR, n_heads=8):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d_s // n_heads
        self.ln_m = nn.LayerNorm(d_s)
        self.ln_p = nn.LayerNorm(d_s)
        self.q = nn.Linear(d_s, d_s, bias=False)
        self.k = nn.Linear(d_s, d_s, bias=False)
        self.v = nn.Linear(d_s, d_s, bias=False)
        self.pair_b = nn.Linear(d_p, n_heads, bias=False)
        self.dist_b = nn.Sequential(nn.Linear(16, n_heads))
        self.out = nn.Linear(d_s, d_s)
        self.ln_ff = nn.LayerNorm(d_s)
        self.ff = nn.Sequential(nn.Linear(d_s, d_s * 2), nn.GELU(), nn.Linear(d_s * 2, d_s))
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.ff[-1].weight); nn.init.zeros_(self.ff[-1].bias)

    def forward(self, s_mhc, s_pep, pair_final, rbf_mp, pep_mask):
        # s_mhc [B,Lm,Ds], s_pep [B,Lp,Ds], pair_final [B,Lp,Lm,Dp], rbf_mp [B,Lm,Lp,16], pep_mask [B,Lp]
        B, Lm, Ds = s_mhc.shape
        Lp = s_pep.shape[1]
        H, dh = self.n_heads, self.dh
        qm = self.q(self.ln_m(s_mhc)).view(B, Lm, H, dh)
        kp = self.k(self.ln_p(s_pep)).view(B, Lp, H, dh)
        vp = self.v(self.ln_p(s_pep)).view(B, Lp, H, dh)
        attn = torch.einsum("bmhd,bphd->bhmp", qm, kp) / math.sqrt(dh)
        pb = self.pair_b(pair_final).permute(0, 3, 2, 1)       # [B,H,Lm,Lp]
        db = self.dist_b(rbf_mp).permute(0, 3, 1, 2)           # [B,H,Lm,Lp]
        attn = (attn + pb + db).masked_fill(~pep_mask[:, None, None, :].bool(), -1e9)
        w = F.softmax(attn, dim=-1)
        upd = torch.einsum("bhmp,bphd->bmhd", w, vp).reshape(B, Lm, Ds)
        s_mhc = s_mhc + self.out(upd)
        s_mhc = s_mhc + self.ff(self.ln_ff(s_mhc))
        return s_mhc


class GrooveBackboneInducedFitHead(nn.Module):
    """Predicts smooth, bounded per-residue rigid deltas (dt, dR) across the 180-aa alpha1-alpha2 groove.

    Zero-initialized so step 0 starts identically at the canonical donor MHC scaffold.
    Uses 1D depthwise-separable local conv along the chain so adjacent backbone atoms move smoothly.
    """
    def __init__(self, d_s=D_SINGLE, max_dt=2.0, max_dw=0.25):
        super().__init__()
        self.max_dt = float(max_dt)
        self.max_dw = float(max_dw)
        self.rt_emb = nn.Embedding(21, 32)
        self.in_proj = nn.Sequential(nn.LayerNorm(d_s + 32), nn.Linear(d_s + 32, d_s), nn.GELU())
        self.local_conv = nn.Conv1d(d_s, d_s, kernel_size=5, padding=2, groups=8)
        self.ln2 = nn.LayerNorm(d_s)
        self.head = nn.Sequential(nn.Linear(d_s, 128), nn.GELU(), nn.Linear(128, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, s_mhc_refined, mhc_restypes, scaffold_atom14, scaffold_mask, mhc_mask):
        # s_mhc_refined [B,180,Ds], mhc_restypes [B,180], scaffold_atom14 [B,180,14,3]
        h = self.in_proj(torch.cat([s_mhc_refined, self.rt_emb(mhc_restypes.clamp(0, 20))], dim=-1))
        h = h + self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        delta = self.head(self.ln2(h))                         # [B,180,6]
        dt = torch.tanh(delta[..., :3]) * self.max_dt          # [B,180,3]
        dw = torch.tanh(delta[..., 3:]) * self.max_dw          # [B,180,3]
        mm = mhc_mask.bool()[..., None]
        dt = torch.where(mm, dt, torch.zeros_like(dt))
        dw = torch.where(mm, dw, torch.zeros_like(dw))
        dR = _axis_angle_to_matrix(dw)                         # [B,180,3,3]

        # Apply local rigid transform around each residue CA in float32
        sc = scaffold_atom14.float()
        ca = sc[:, :, 1:2, :]                                  # [B,180,1,3]
        rel = sc - ca                                          # [B,180,14,3]
        moved = torch.einsum("blaj,blij->blai", rel, dR.float()) + ca + dt.float()[:, :, None, :]
        moved = torch.where(scaffold_mask.bool()[..., None], moved, torch.zeros_like(moved))
        return moved, dt.float(), dw.float()


class JointPeptideGrooveFlowDecoder(nn.Module):
    """Joint atom14 flow-matching decoder over [peptide (0..13)] + [verified contact-MHC residues (4..13 mobile, 0..3 context)].

    Key improvements over legacy PeptideGrooveFlowDecoder:
    - Uses verified contact_idx (mature_pos - 3 union empirical <5A crystal contacts).
    - Conditions every atom token on query amino-acid identity (restype_emb), fixing donor-mismatch / mutant alleles.
    - Receives peptide-conditioned s_mhc_refined and induced-fit updated MHC backbone coordinates.
    """
    def __init__(self, contact_idx, d_tok=256, n_blocks=4, n_heads=8,
                 d_single=D_SINGLE, d_pair=D_PAIR, self_cond=True):
        super().__init__()
        self.d_tok = d_tok
        self.self_cond = self_cond
        cidx = torch.tensor(list(contact_idx), dtype=torch.long)
        self.n_contact = len(contact_idx)
        self.register_buffer("contact_idx", cidx, persistent=True)

        self.atom_emb = nn.Embedding(N_ATOM14, d_tok)
        self.type_emb = nn.Embedding(2, d_tok)                 # 0=peptide, 1=mhc
        self.rt_emb = nn.Embedding(21, d_tok)                  # amino-acid identity of query residue
        nn.init.zeros_(self.type_emb.weight)
        nn.init.zeros_(self.rt_emb.weight)
        self.in_proj = nn.Linear(3 + 3 + 3 + d_single, d_tok)
        with torch.no_grad():
            self.in_proj.weight[:, 3:6].zero_()                # self-conditioning starts inert
        self.time_mlp = nn.Sequential(nn.Linear(128, d_tok), nn.SiLU(), nn.Linear(d_tok, d_tok))
        self.pair_bias_in = nn.Linear(d_pair, n_heads)
        self.blocks = nn.ModuleList([FMBlock(d_tok, n_heads, n_heads, d_single) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(d_tok)
        self.out = nn.Linear(d_tok, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_pep, x_mhc, t, s_pep, s_mhc_refined, pair_final,
                pep_mask, mhc_mask, pep_restypes, mhc_contact_restypes,
                pep_atom14_mask, mhc_mobile_mask, mhc_context_mask,
                mhc_ca_c, pep_ca_c, contact_ca_c,
                x_self_pep=None, x_self_mhc=None):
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
        tok_res = torch.cat([res_pep, res_mhc])                # [Tp+Tm]
        tok_atom = torch.cat([
            torch.arange(A, device=dev).repeat(Lp),
            torch.arange(A, device=dev).repeat(Nc),
        ])
        tok_type = torch.cat([
            torch.zeros(Tp, dtype=torch.long, device=dev),
            torch.ones(Tm, dtype=torch.long, device=dev),
        ])
        tok_rt = torch.cat([
            pep_restypes[:, res_pep].clamp(0, 20),
            mhc_contact_restypes[:, res_mhc - Lp].clamp(0, 20),
        ], dim=1)                                              # [B, Tp+Tm]

        xyz = torch.cat([x_pep.reshape(B, Tp, 3), x_mhc.reshape(B, Tm, 3)], dim=1)
        xself = torch.cat([x_self_pep.reshape(B, Tp, 3), x_self_mhc.reshape(B, Tm, 3)], dim=1)
        anchor = torch.cat([pep_ca_c[:, res_pep], contact_ca_c[:, res_mhc - Lp]], dim=1)
        s_contact = s_mhc_refined[:, cidx]                     # [B, Nc, Ds]
        s_tok = torch.cat([s_pep[:, res_pep], s_contact[:, res_mhc - Lp]], dim=1)

        inp = torch.cat([xyz / 10.0, xself / 10.0, (xyz - anchor) / 10.0, s_tok], dim=-1)
        h = (self.in_proj(inp)
             + self.atom_emb(tok_atom)[None]
             + self.type_emb(tok_type)[None]
             + self.rt_emb(tok_rt)
             + self.time_mlp(timestep_embedding(t, 128))[:, None, :])

        # Context mask: peptide valid atoms + ALL valid contact-MHC atoms (backbone + sidechain)
        ctx_flat = torch.cat([
            pep_atom14_mask.bool().reshape(B, Tp),
            mhc_context_mask.bool().reshape(B, Tm),
        ], dim=1)

        # Pair bias over [Lp + Nc, Lm, H]: peptide uses pair_final, contact-MHC uses zero bias
        pb_pep = self.pair_bias_in(pair_final)                 # [B, Lp, Lm, H]
        pb_mhc = pb_pep.new_zeros(B, Nc, pair_final.shape[2], pb_pep.shape[-1])
        pair_bias_pm = torch.cat([pb_pep, pb_mhc], dim=1)      # [B, Lp+Nc, Lm, H]

        for blk in self.blocks:
            h = blk(h, tok_res, ctx_flat, s_mhc_refined, pair_bias_pm, mhc_mask, xyz, mhc_ca_c)

        v = self.out(self.ln_out(h))
        v_pep = v[:, :Tp].reshape(B, Lp, A, 3) * pep_atom14_mask.bool()[..., None]
        v_mhc = v[:, Tp:].reshape(B, Nc, A, 3) * mhc_mobile_mask.bool()[..., None]
        return v_pep, v_mhc


class PMHCJointA2(nn.Module):
    """End-to-end A2 joint peptide + MHC groove conformation predictor."""
    def __init__(self, contact_idx, n_recycles=4, use_pocket=True, use_anchor_frame=True,
                 rect_mul=True, self_cond=False, n_pair_blocks=16, n_ipa_blocks=6,
                 fm_blocks=4, fm_self_cond=True, sigma_pep=3.0, sigma_mhc=1.5,
                 max_mhc_dt=2.0, max_mhc_dw=0.25, mhc_upd_blocks=2):
        super().__init__()
        self.trunk = PMHCStudentV11(
            n_recycles=n_recycles, use_pocket=use_pocket,
            use_anchor_frame=use_anchor_frame, rect_mul=rect_mul,
            self_cond=self_cond, n_pair_blocks=n_pair_blocks,
            n_ipa_blocks=n_ipa_blocks, use_len_emb=False,
        )
        # Freeze dormant legacy heads in trunk
        for name, p in self.trunk.named_parameters():
            if name.startswith(("conf_head.", "anchor_head.", "sc_proj.")):
                p.requires_grad_(False)

        self.mhc_updater = nn.ModuleList([PairInformedMHCBlock(D_SINGLE, D_PAIR, n_heads=8) for _ in range(mhc_upd_blocks)])
        self.groove_bb_head = GrooveBackboneInducedFitHead(D_SINGLE, max_dt=max_mhc_dt, max_dw=max_mhc_dw)
        self.joint_flow = JointPeptideGrooveFlowDecoder(
            contact_idx=contact_idx, d_tok=256, n_blocks=fm_blocks, n_heads=8,
            d_single=D_SINGLE, d_pair=D_PAIR, self_cond=fm_self_cond,
        )
        self.use_pocket = use_pocket
        self.sigma_pep = float(sigma_pep)
        self.sigma_mhc = float(sigma_mhc)
        self.register_buffer("restype_a14_mask", torch.from_numpy(restype_atom14_mask.astype(bool)), persistent=False)

    @property
    def contact_idx(self):
        return self.joint_flow.contact_idx

    def run_trunk_and_mhc_bb(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                             scaffold_atom14_mhc, scaffold_mask_mhc, mhc_restypes):
        pocket_atoms = pocket_mask = None
        if self.use_pocket and scaffold_atom14_mhc is not None:
            idx = torch.tensor(POCKET_POS, device=t_mhc_ca.device)
            pocket_atoms = scaffold_atom14_mhc[:, idx, :5, :]
            pocket_mask = scaffold_mask_mhc[:, idx, :5].bool() if scaffold_mask_mhc is not None else torch.ones(
                pocket_atoms.shape[:3], dtype=torch.bool, device=t_mhc_ca.device)
        tr = self.trunk(h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask, pocket_atoms, pocket_mask)

        # Update MHC representations with 3D peptide geometry from trunk
        d_mp = torch.linalg.vector_norm(
            t_mhc_ca[:, :, None, :] - tr["pep_ca"][:, None, :, :], dim=-1
        )                                                      # [B, 180, Lp]
        rbf_mp = rbf(d_mp)                                     # [B, 180, Lp, 16]
        s_mhc_ref = tr["s_mhc_final"]
        for blk in self.mhc_updater:
            s_mhc_ref = blk(s_mhc_ref, tr["s_pep_final"], tr["pair_final"], rbf_mp, pep_mask)

        pred_mhc_bb_a14, mhc_dt, mhc_dw = self.groove_bb_head(
            s_mhc_ref, mhc_restypes, scaffold_atom14_mhc, scaffold_mask_mhc, mhc_mask
        )
        tr["s_mhc_refined"] = s_mhc_ref
        tr["pred_mhc_bb_atom14"] = pred_mhc_bb_a14
        tr["pred_mhc_ca"] = pred_mhc_bb_a14[:, :, 1, :]
        tr["mhc_dt"] = mhc_dt
        tr["mhc_dw"] = mhc_dw
        return tr

    def build_mhc_contact_prior(self, pred_mhc_bb_a14, scaffold_mask_mhc, mhc_restypes, donor_restypes,
                                t_groove, training=False, mismatch_aug_p=0.20):
        """Construct prior mean and chemical masks for contact-MHC residues in groove-centered frame.

        Handles mutant / unbanked alleles seamlessly:
        - Backbone (0..3) comes from pred_mhc_bb_a14.
        - Sidechain (4..13) uses pred_mhc_bb_a14 where query==donor residue and donor atom exists;
          otherwise falls back to updated contact CA (and randomly does so with p=mismatch_aug_p during training).
        """
        cidx = self.contact_idx.to(pred_mhc_bb_a14.device)
        tg = t_groove[:, None, None, :]
        pred_c = pred_mhc_bb_a14[:, cidx] - tg                 # [B, Nc, 14, 3]
        ca_c = pred_c[:, :, 1:2, :].expand_as(pred_c)          # [B, Nc, 14, 3]
        q_rt = mhc_restypes[:, cidx].clamp(0, 20)              # [B, Nc]
        d_rt = donor_restypes[:, cidx].clamp(0, 20)            # [B, Nc]
        chem_c = self.restype_a14_mask.to(pred_c.device)[q_rt] # [B, Nc, 14]
        scaf_m = scaffold_mask_mhc[:, cidx].bool()             # [B, Nc, 14]

        same_rt = (q_rt == d_rt)                               # [B, Nc]
        if training and mismatch_aug_p > 0.0:
            drop_sc = torch.rand(same_rt.shape, device=pred_c.device) < mismatch_aug_p
            use_donor_sc = same_rt & (~drop_sc)
        else:
            use_donor_sc = same_rt

        # Backbone slots (0..3) always come from pred_c when backbone exists
        bb_ok = scaf_m[:, :, :4] & chem_c[:, :, :4]
        sc_from_donor = use_donor_sc[:, :, None] & scaf_m[:, :, 4:] & chem_c[:, :, 4:]

        prior_bb = torch.where(bb_ok[..., None], pred_c[:, :, :4], ca_c[:, :, :4])
        prior_sc = torch.where(sc_from_donor[..., None], pred_c[:, :, 4:], ca_c[:, :, 4:])
        prior_mean = torch.cat([prior_bb, prior_sc], dim=2) * chem_c[..., None]

        mobile_mask = chem_c.clone()
        mobile_mask[:, :, :4] = False                          # only sidechain (CB + distal) is denoised in ODE
        context_mask = chem_c.clone()                          # backbone + sidechain visible in self-attention
        return prior_mean, mobile_mask, context_mask, q_rt, pred_c[:, :, 1, :]

    def joint_velocity(self, tr, x_pep_c, x_mhc_c, t, pep_mask, mhc_mask,
                       pep_restypes, mhc_contact_restypes,
                       pep_atom14_mask, mhc_mobile_mask, mhc_context_mask,
                       contact_ca_c, x_self_pep=None, x_self_mhc=None):
        tg = tr["t_groove"][:, None, :]
        mhc_ca_c = tr["pred_mhc_ca"] - tg
        pep_ca_c = tr["pep_ca"] - tg
        return self.joint_flow(
            x_pep_c, x_mhc_c, t,
            tr["s_pep_final"], tr["s_mhc_refined"], tr["pair_final"],
            pep_mask, mhc_mask, pep_restypes, mhc_contact_restypes,
            pep_atom14_mask, mhc_mobile_mask, mhc_context_mask,
            mhc_ca_c, pep_ca_c, contact_ca_c,
            x_self_pep=x_self_pep, x_self_mhc=x_self_mhc,
        )

    @torch.no_grad()
    def sample_joint(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                     pep_atom14_mask, pep_restypes, mhc_restypes, donor_restypes,
                     scaffold_atom14_mhc, scaffold_mask_mhc,
                     n_steps=16, n_samples=8):
        """Joint inference returning BOTH predicted peptide atom14 AND full 180-aa induced-fit MHC atom14."""
        tr = self.run_trunk_and_mhc_bb(
            h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
            scaffold_atom14_mhc, scaffold_mask_mhc, mhc_restypes
        )
        t_groove = tr["t_groove"]
        B, Lp, _ = tr["s_pep_final"].shape
        S = n_samples
        dev = h_pep.device
        cidx = self.contact_idx.to(dev)
        Nc = len(cidx)

        tile = lambda z: z.repeat_interleave(S, dim=0)
        tr_t = {k: (tile(v) if torch.is_tensor(v) and v.dim() >= 1 else v) for k, v in tr.items()}
        pm_t, mm_t = tile(pep_mask), tile(mhc_mask)
        a14_t = tile(pep_atom14_mask).bool()
        prt_t, mrt_t, drt_t = tile(pep_restypes), tile(mhc_restypes), tile(donor_restypes)
        sm_t = tile(scaffold_mask_mhc)
        tg = tr_t["t_groove"]

        prior_mhc, mob_mhc, ctx_mhc, q_rt_c, contact_ca_c = self.build_mhc_contact_prior(
            tr_t["pred_mhc_bb_atom14"], sm_t, mrt_t, drt_t, tg, training=False
        )
        # Anchor fixed backbone of contact MHC
        bb_fixed = prior_mhc.clone()

        pep_ca_c = tr_t["pep_ca"] - tg[:, None, :]
        x_pep = ((pep_ca_c[:, :, None, :].expand(-1, -1, N_ATOM14, -1)
                  + torch.randn(B * S, Lp, N_ATOM14, 3, device=dev) * self.sigma_pep)
                 * a14_t[..., None])
        x_mhc = torch.where(
            mob_mhc[..., None],
            prior_mhc + torch.randn(B * S, Nc, N_ATOM14, 3, device=dev) * self.sigma_mhc,
            bb_fixed,
        )

        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=dev)
        x_self_pep = None
        x_self_mhc = None

        def vel(xp, xm, tc, xsp, xsm):
            return self.joint_velocity(
                tr_t, xp, xm, tc, pm_t, mm_t, prt_t, q_rt_c,
                a14_t, mob_mhc, ctx_mhc, contact_ca_c,
                x_self_pep=xsp, x_self_mhc=xsm,
            )

        for i in range(n_steps):
            tc = ts[i].expand(B * S)
            dt = ts[i + 1] - ts[i]
            vp, vm = vel(x_pep, x_mhc, tc, x_self_pep, x_self_mhc)
            xp_hat = (x_pep + (1.0 - ts[i]) * vp) * a14_t[..., None]
            xm_hat = torch.where(mob_mhc[..., None], x_mhc + (1.0 - ts[i]) * vm, bb_fixed)
            if i < n_steps - 1:
                xp_e = (x_pep + dt * vp) * a14_t[..., None]
                xm_e = torch.where(mob_mhc[..., None], x_mhc + dt * vm, bb_fixed)
                vp2, vm2 = vel(xp_e, xm_e, ts[i + 1].expand(B * S), xp_hat, xm_hat)
                x_pep = (x_pep + 0.5 * dt * (vp + vp2)) * a14_t[..., None]
                x_mhc = torch.where(mob_mhc[..., None], x_mhc + 0.5 * dt * (vm + vm2), bb_fixed)
            else:
                x_pep = (x_pep + dt * vp) * a14_t[..., None]
                x_mhc = torch.where(mob_mhc[..., None], x_mhc + dt * vm, bb_fixed)
            x_self_pep = xp_hat
            x_self_mhc = xm_hat

        pep_glob = (x_pep + tg[:, None, None, :]).reshape(B, S, Lp, N_ATOM14, 3)
        mhc_c_glob = (x_mhc + tg[:, None, None, :]).reshape(B, S, Nc, N_ATOM14, 3)

        # Select joint medoid based on peptide CA + contact MHC sidechain centroid
        best_idx = self._medoid_select_idx(pep_glob, pep_mask)
        ar = torch.arange(B, device=dev)
        best_pep = pep_glob[ar, best_idx]
        best_mhc_c = mhc_c_glob[ar, best_idx]

        # Assemble full 180-aa MHC atom14: updated backbone everywhere + predicted sidechains on contact_idx
        full_mhc = tr["pred_mhc_bb_atom14"].clone()
        mob_one = mob_mhc.reshape(B, S, Nc, N_ATOM14)[:, 0]
        cur_c = full_mhc[:, cidx]
        full_mhc[:, cidx] = torch.where(mob_one[..., None], best_mhc_c, cur_c)
        return {
            "pep_atom14": best_pep,
            "pep_atom14_samples": pep_glob,
            "mhc_atom14": full_mhc,
            "mhc_contact_atom14": best_mhc_c,
            "mhc_contact_samples": mhc_c_glob,
            "mhc_bb_atom14": tr["pred_mhc_bb_atom14"],
            "pep_ca_trunk": tr["pep_ca"],
            "t_groove": t_groove,
        }

    @staticmethod
    def _medoid_select_idx(samples, pep_mask):
        B, S, Lp, _, _ = samples.shape
        ca = samples[:, :, :, 1, :]
        diff = ca[:, :, None] - ca[:, None, :, :]
        d2 = (diff ** 2).sum(-1) * pep_mask[:, None, None, :].float()
        rmsd = torch.sqrt(d2.sum(-1) / pep_mask.sum(-1).clamp(min=1)[:, None, None])
        return rmsd.sum(-1).argmin(-1)



    def load_warmstart_v20(self, ckpt_path, use_ema=True):
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        src = ck['ema'] if (use_ema and 'ema' in ck) else ck['model']
        dst = self.state_dict()
        loaded_trunk = loaded_flow = 0
        new_sd = dict(dst)
        for k, v in src.items():
            if k.startswith('trunk.') and k in dst and dst[k].shape == v.shape:
                new_sd[k] = v.to(dst[k].dtype)
                loaded_trunk += 1
            elif k.startswith('flow.'):
                jk = 'joint_flow.' + k[len('flow.'):]
                if jk in dst and dst[jk].shape == v.shape:
                    new_sd[jk] = v.to(dst[jk].dtype)
                    loaded_flow += 1
        self.load_state_dict(new_sd, strict=True)
        return {'loaded_trunk_tensors': loaded_trunk, 'loaded_flow_tensors': loaded_flow, 'source_step': ck.get('step')}

    def forward(self, b, cfg, step):
        """DDP-safe training forward pass (runs trunk, MHC updater, groove bb head, joint flow, and loss)."""
        from losses_a2 import joint_a2_objective
        return joint_a2_objective(self, b, cfg, step, raw_model=self)
