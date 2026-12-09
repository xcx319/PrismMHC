"""Joint peptide + MHC groove loss functions for PrismMHC-Joint-A2."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "inherited_code"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "inherited_code/vendor"))
from audited_losses import backbone_fape, masked_velocity_mse, weighted_mean
from path_a_losses_v19 import violation_loss, _vdw_table
from path_a_model_v11 import distogram_loss, contact_loss


def mhc_backbone_loss(pred_bb, true_mhc, mhc_obs, contact_idx, weights=None):
    """Coordinate Huber + inter-residue peptide-bond (C[i-1]-N[i] & CA[i-1]-CA[i]) loss on 180-aa MHC groove."""
    # Backbone atoms 0..3 (N, CA, C, O)
    obs_bb = mhc_obs[:, :, :4].bool()                          # [B, 180, 4]
    diff = torch.where(obs_bb[..., None], pred_bb[:, :, :4] - true_mhc[:, :, :4], torch.zeros_like(pred_bb[:, :, :4]))
    dist = torch.sqrt(diff.square().sum(-1) + 1e-6)            # [B, 180, 4]
    huber = F.smooth_l1_loss(dist, torch.zeros_like(dist), beta=1.0, reduction="none")

    # Upweight groove contact residues by 2.5x so pocket walls adapt accurately
    pos_w = torch.ones((1, 180, 1), device=pred_bb.device, dtype=pred_bb.dtype)
    pos_w[:, contact_idx, :] = 2.5
    wm = obs_bb.to(pred_bb.dtype) * pos_w
    per_sample = (huber * wm).sum((1, 2)) / wm.sum((1, 2)).clamp(min=1.0)
    coord_loss = weighted_mean(per_sample, weights)

    # Inter-residue C(i-1)-N(i) peptide bond preservation (1.329A) and CA(i-1)-CA(i) (3.80A)
    bb_ok = mhc_obs[:, :, 0].bool() & mhc_obs[:, :, 1].bool() & mhc_obs[:, :, 2].bool()
    adj = bb_ok[:, :-1] & bb_ok[:, 1:]
    # Only enforce where ground truth actually has normal peptide bond (skip chain breaks)
    true_cn = torch.linalg.vector_norm(true_mhc[:, :-1, 2] - true_mhc[:, 1:, 0], dim=-1)
    true_cc = torch.linalg.vector_norm(true_mhc[:, :-1, 1] - true_mhc[:, 1:, 1], dim=-1)
    adj = adj & (true_cn < 1.8) & (true_cc < 4.5)
    if adj.any():
        pred_cn = torch.linalg.vector_norm(pred_bb[:, :-1, 2] - pred_bb[:, 1:, 0], dim=-1)
        pred_cc = torch.linalg.vector_norm(pred_bb[:, :-1, 1] - pred_bb[:, 1:, 1], dim=-1)
        bond_reg = ((pred_cn - true_cn).square()[adj].mean() + 0.5 * (pred_cc - true_cc).square()[adj].mean())
    else:
        bond_reg = pred_bb.sum() * 0.0
    return coord_loss, bond_reg


def interface_allatom_distance_loss(pred_pep, pred_mhc_c, true_pep, true_mhc_c,
                                    obs_pep, obs_mhc_c, t, weights=None, cutoff=6.5):
    """Direct peptide <-> contact-MHC heavy-atom distance loss on denoised x1_hat for pairs within 6.5A.

    Directly supervises H-bond (3.5A), hydrophobic (4.5A), ionic (5.0A), and pi-stacking (6.5A) geometry.
    Weighted by t^2 so high-noise early ODE steps do not destabilize training.
    """
    B = pred_pep.shape[0]
    losses = []
    ws = []
    for b in range(B):
        pm = obs_pep[b].bool().reshape(-1)
        mm = obs_mhc_c[b].bool().reshape(-1)
        if not pm.any() or not mm.any():
            continue
        tp = true_pep[b].reshape(-1, 3)[pm]
        tm = true_mhc_c[b].reshape(-1, 3)[mm]
        d_true = torch.cdist(tp, tm)                           # [Np, Nm]
        near = d_true < cutoff
        if not near.any():
            continue
        pp = pred_pep[b].reshape(-1, 3)[pm]
        pm_xyz = pred_mhc_c[b].reshape(-1, 3)[mm]
        d_pred = torch.cdist(pp, pm_xyz)
        err = F.smooth_l1_loss(d_pred[near], d_true[near], beta=0.5, reduction="mean")
        losses.append(err)
        w = (t[b] ** 2) * (1.0 if weights is None else weights[b])
        ws.append(w)
    if not losses:
        return pred_pep.sum() * 0.0
    l_t = torch.stack(losses)
    w_t = torch.stack(ws).to(l_t.dtype)
    return (l_t * w_t).sum() / w_t.sum().clamp(min=1e-6)


def mhc_sidechain_local_geom_loss(pred_mhc_c, true_mhc_c, obs_mhc_c, t, weights=None):
    """Preserves internal intra-residue sidechain bond/distance geometry of predicted contact MHC residues."""
    B, Nc, A, _ = pred_mhc_c.shape
    obs_sc = obs_mhc_c.bool()                                  # [B, Nc, 14]
    # Intra-residue pairwise heavy-atom distances (e.g. CA-CB, CB-CG, aromatic ring distances)
    dp = torch.cdist(pred_mhc_c.reshape(B * Nc, A, 3), pred_mhc_c.reshape(B * Nc, A, 3)).reshape(B, Nc, A, A)
    dt = torch.cdist(true_mhc_c.reshape(B * Nc, A, 3), true_mhc_c.reshape(B * Nc, A, 3)).reshape(B, Nc, A, A)
    pair_ok = obs_sc[:, :, :, None] & obs_sc[:, :, None, :]
    # Focus on pairs involving at least one sidechain atom (slot >= 4) and distinct atoms
    idx = torch.arange(A, device=pred_mhc_c.device)
    sc_pair = (idx[:, None] != idx[None, :]) & ((idx[:, None] >= 4) | (idx[None, :] >= 4))
    m = pair_ok & sc_pair[None, None, :, :]
    err = torch.where(m, F.smooth_l1_loss(dp, dt, beta=0.25, reduction="none"), torch.zeros_like(dp))
    per_sample = err.sum((1, 2, 3)) / m.float().sum((1, 2, 3)).clamp(min=1.0)
    w = (t ** 2) * (torch.ones_like(t) if weights is None else weights)
    return weighted_mean(per_sample, w)


def joint_a2_objective(model, b, cfg, step, raw_model=None):
    """Full A2 joint loss combining trunk Cα/dist/contact, MHC backbone induced fit, and joint peptide+MHC flow matching."""
    m_ref = raw_model if raw_model is not None else model
    cidx = m_ref.contact_idx.to(b["h_pep"].device)

    tr = m_ref.run_trunk_and_mhc_bb(
        b["h_pep"], b["h_mhc"], b["t_mhc_ca"], b["pep_mask"], b["mhc_mask"],
        b["scaffold_atom14_mhc"], b["scaffold_mask_mhc"], b["mhc_restypes"]
    )
    true_pep = b["target_atom14"]                              # [B, 15, 14, 3]
    true_mhc = b["mhc_target_atom14"]                          # [B, 180, 14, 3]
    obs_pep = b["observed_mask"].bool()                        # [B, 15, 14]
    obs_mhc = b["mhc_observed_mask"].bool()                    # [B, 180, 14]
    pm = b["pep_mask"].bool()
    mm = b["mhc_mask"].bool()
    qual = b["quality"]

    # 1. Peptide Cα + true-cognate MHC distogram & contact losses
    ca_err = ((tr["pep_ca"] - true_pep[:, :, 1]).square().sum(-1) + 1e-6).sqrt()
    loss_ca = (ca_err * pm.float()).sum() / pm.float().sum().clamp(min=1.0)
    true_mhc_ca = torch.where(obs_mhc[:, :, 1:2], true_mhc[:, :, 1], b["t_mhc_ca"])
    dist_pm = torch.linalg.vector_norm(true_pep[:, :, 1, None] - true_mhc_ca[:, None], dim=-1)
    loss_dist = distogram_loss(tr["dist_logits"], dist_pm, pm, mm)
    loss_contact = contact_loss(tr["contact_logits"], dist_pm, pm, mm)

    # 2. MHC 180-aa groove backbone induced-fit coordinate + peptide-bond losses
    loss_mhc_bb, loss_mhc_bond = mhc_backbone_loss(
        tr["pred_mhc_bb_atom14"], true_mhc, obs_mhc, cidx, weights=qual
    )

    w = cfg["loss_weights"]
    loss = (
        w["ca"] * loss_ca
        + w["dist"] * loss_dist
        + w["contact"] * loss_contact
        + w["mhc_bb"] * loss_mhc_bb
        + w["mhc_bond"] * loss_mhc_bond
    )
    metrics = {
        "ca": loss_ca.detach(),
        "dist": loss_dist.detach(),
        "contact": loss_contact.detach(),
        "mhc_bb": loss_mhc_bb.detach(),
        "mhc_bond": loss_mhc_bond.detach(),
        "mhc_dt_mean": tr["mhc_dt"].detach().norm(dim=-1)[mm].mean(),
    }

    # 3. Joint Peptide + Contact-MHC Sidechain Flow Matching
    if step >= cfg["backbone_steps"]:
        chem_pep = b["chemical_mask"].bool()
        tg = tr["t_groove"].detach()
        B = true_pep.shape[0]
        dev = true_pep.device

        # Peptide interpolation (around trunk CA anchor)
        anchor_pep = (tr["pep_ca"] - tg[:, None])[:, :, None].detach()
        x0_pep = (anchor_pep + torch.randn_like(true_pep) * m_ref.sigma_pep) * chem_pep[..., None]
        tgt_pep = true_pep - tg[:, None, None]
        x1_pep = torch.where(obs_pep[..., None], tgt_pep, x0_pep)

        # Contact-MHC interpolation (backbone fixed at predicted MHC bb; sidechains 4..13 denoised)
        prior_mhc, mob_mhc, ctx_mhc, q_rt_c, contact_ca_c = m_ref.build_mhc_contact_prior(
            tr["pred_mhc_bb_atom14"].detach(), b["scaffold_mask_mhc"],
            b["mhc_restypes"], b["donor_restypes"], tg,
            training=True, mismatch_aug_p=cfg.get("mhc_mismatch_aug_p", 0.20),
        )
        tgt_mhc_c = true_mhc[:, cidx] - tg[:, None, None]
        obs_mhc_c = obs_mhc[:, cidx] & mob_mhc                 # observed & chemically valid mobile sidechain atoms
        obs_mhc_all_c = obs_mhc[:, cidx] & ctx_mhc             # all observed contact-MHC atoms (for interface dist loss)

        x0_mhc = torch.where(
            mob_mhc[..., None],
            prior_mhc + torch.randn_like(prior_mhc) * m_ref.sigma_mhc,
            prior_mhc,
        )
        # Keep backbone fixed at predicted MHC bb (or target bb? keep at pred_mhc_bb so inference matches training!)
        x1_mhc = torch.where(obs_mhc_c[..., None], tgt_mhc_c, x0_mhc)
        x1_mhc = torch.where(mob_mhc[..., None], x1_mhc, prior_mhc)

        t = torch.rand(B, device=dev)
        tb = t[:, None, None, None]
        xt_pep = ((1.0 - tb) * x0_pep + tb * x1_pep) * chem_pep[..., None]
        xt_mhc = torch.where(mob_mhc[..., None], (1.0 - tb) * x0_mhc + tb * x1_mhc, prior_mhc)

        vt_pep = x1_pep - x0_pep
        vt_mhc = (x1_mhc - x0_mhc) * mob_mhc[..., None]

        xself_pep = xself_mhc = None
        if torch.rand((), device=dev).item() < cfg["self_condition_probability"]:
            with torch.no_grad():
                vp0, vm0 = m_ref.joint_velocity(
                    tr, xt_pep, xt_mhc, t, pm, mm, b["restypes"], q_rt_c,
                    chem_pep, mob_mhc, ctx_mhc, contact_ca_c
                )
                xself_pep = ((xt_pep + (1.0 - tb) * vp0) * chem_pep[..., None]).detach()
                xself_mhc = torch.where(mob_mhc[..., None], xt_mhc + (1.0 - tb) * vm0, prior_mhc).detach()

        vp, vm = m_ref.joint_velocity(
            tr, xt_pep, xt_mhc, t, pm, mm, b["restypes"], q_rt_c,
            chem_pep, mob_mhc, ctx_mhc, contact_ca_c,
            x_self_pep=xself_pep, x_self_mhc=xself_mhc,
        )

        loss_fm_pep = masked_velocity_mse(vp, vt_pep, obs_pep, qual)
        loss_fm_mhc = masked_velocity_mse(vm, vt_mhc, obs_mhc_c, qual)

        # Denoised x1 estimates in global scaffold frame
        est_pep = xt_pep + (1.0 - tb) * vp + tg[:, None, None]
        est_mhc_c = torch.where(mob_mhc[..., None], xt_mhc + (1.0 - tb) * vm, prior_mhc) + tg[:, None, None]

        ramp = min(1.0, (step - cfg["backbone_steps"] + 1) / max(1, cfg["warmup_steps"]))
        loss_fape = backbone_fape(est_pep, true_pep, obs_pep, qual)
        loss_iface = interface_allatom_distance_loss(
            est_pep, est_mhc_c, true_pep, true_mhc[:, cidx], obs_pep, obs_mhc_all_c, t, qual, cutoff=6.5
        )
        loss_mhc_local = mhc_sidechain_local_geom_loss(
            est_mhc_c, true_mhc[:, cidx], obs_mhc_all_c, t, qual
        )
        # Peptide intra + peptide <-> predicted-contact-MHC steric clash & backbone bond violation
        loss_viol = violation_loss(
            est_pep, chem_pep, res_idx=b["restypes"],
            groove_atom14=est_mhc_c, groove_res_idx=q_rt_c,
            groove_mask=ctx_mhc.any(dim=-1),
        )

        loss = (
            loss
            + w["fm_pep"] * loss_fm_pep
            + w["fm_mhc"] * loss_fm_mhc
            + (w["fape"] * ramp) * loss_fape
            + (w["iface_dist"] * ramp) * loss_iface
            + (w["mhc_sc_local"] * ramp) * loss_mhc_local
            + (w["violation"] * ramp) * loss_viol
        )
        metrics.update({
            "fm_pep": loss_fm_pep.detach(),
            "fm_mhc": loss_fm_mhc.detach(),
            "fape": loss_fape.detach(),
            "iface_dist": loss_iface.detach(),
            "mhc_local": loss_mhc_local.detach(),
            "viol": loss_viol.detach(),
        })

    return loss, metrics
