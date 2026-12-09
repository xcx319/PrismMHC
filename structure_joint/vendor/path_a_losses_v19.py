"""V19 multi-task loss. Codex weights:
1.00 FAPE_pep + 0.70 atom14_pep + 0.25 torsion_pep + 0.20 chi_groove
+ 0.10 contact + 0.10 distogram + 0.15 violation + 0.10 conf + 0.05 ca_aux.
min-over-K for the K-hypothesis variant.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def _bb_angle(a, b, c):
    """Bond angle a-b-c, batched. a,b,c: [..., 3]. Returns angle in radians."""
    v1 = a - b; v2 = c - b
    cos = (v1 * v2).sum(-1) / (v1.norm(dim=-1) * v2.norm(dim=-1) + 1e-6)
    return torch.acos(cos.clamp(-0.9999, 0.9999))


def _bb_dihedral(a, b, c, d):
    """Dihedral a-b-c-d, batched. Returns radians in (-pi, pi]."""
    b1 = b - a; b2 = c - b; b3 = d - c
    n1 = torch.cross(b1, b2, dim=-1)
    n2 = torch.cross(b2, b3, dim=-1)
    b2n = b2 / (b2.norm(dim=-1, keepdim=True) + 1e-6)
    m1 = torch.cross(n1, b2n, dim=-1)
    x = (n1 * n2).sum(-1)
    y = (m1 * n2).sum(-1)
    return torch.atan2(y, x)

BB = [0, 1, 2, 3]  # N,CA,C,O in atom14


def _kabsch_R(P, Q):
    cp, cq = P.mean(-2, keepdim=True), Q.mean(-2, keepdim=True)
    H = (P - cp).transpose(-1, -2) @ (Q - cq)
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(Vt.transpose(-1, -2) @ U.transpose(-1, -2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = Vt.transpose(-1, -2) @ D @ U.transpose(-1, -2)
    return R, cp, cq


def fape_loss(pred_ca, true_ca, mask, clamp=10.0, eps=1e-4, wsamp=None):
    """Frame-free Cα FAPE proxy: clamped L2 after rigid align per sample.
    wsamp [B] applies per-sample (pseudo-label) weighting."""
    losses, ws = [], []
    B = pred_ca.shape[0]
    for b in range(B):
        m = mask[b].bool()
        if m.sum() < 3:
            continue
        P, Q = pred_ca[b, m], true_ca[b, m]
        R, cp, cq = _kabsch_R(P[None], Q[None])
        Pa = ((P[None] - cp) @ R.transpose(-1, -2) + cq)[0]
        d = torch.sqrt(((Pa - Q) ** 2).sum(-1) + eps).clamp(max=clamp)
        losses.append(d.mean())
        ws.append(wsamp[b] if wsamp is not None else pred_ca.new_ones(()))
    if not losses:
        return pred_ca.sum() * 0
    L = torch.stack(losses)
    W = torch.stack(ws)
    return (L * W).sum() / W.sum().clamp(min=1e-6)


def _residue_frames(atom14):
    """Per-residue local frame from N(0),CA(1),C(2). Returns R[B,L,3,3], t[B,L,3]."""
    N, CA, C = atom14[..., 0, :], atom14[..., 1, :], atom14[..., 2, :]
    e1 = F.normalize(C - CA, dim=-1)
    u = N - CA
    e2 = F.normalize(u - (u * e1).sum(-1, keepdim=True) * e1, dim=-1)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-1)            # [B,L,3,3]
    return R, CA


def true_fape_loss(pred_a14, true_a14, mask, clamp=10.0, eps=1e-4, wsamp=None):
    """True per-residue frame FAPE (Codex Step-4). For each residue i build a
    local frame from predicted (N,CA,C); express ALL predicted and ALL true
    backbone atoms in frame i; clamped L2 over (i, j, atom). Rotation/
    translation invariant — directly couples shape and pose like AF2."""
    B, Lp = pred_a14.shape[:2]
    bb = [0, 1, 2, 3]
    losses, ws = [], []
    for b in range(B):
        m = mask[b].bool()
        if m.sum() < 3:
            continue
        Rp, tp = _residue_frames(pred_a14[b:b + 1])    # [1,L,3,3],[1,L,3]
        Rt, tt = _residue_frames(true_a14[b:b + 1])
        P = pred_a14[b, :, bb][m[:, None].expand(-1, 4) if False else slice(None)]
        # gather valid residues
        idx = m.nonzero(as_tuple=True)[0]
        Pp = pred_a14[b][idx][:, bb]                    # [n,4,3]
        Tt = true_a14[b][idx][:, bb]
        Rpi = Rp[0, idx]                                # [n,3,3]
        tpi = tp[0, idx]                                # [n,3]
        Rti = Rt[0, idx]
        tti = tt[0, idx]
        # local coords of every atom (j,a) expressed in every frame i:
        #   d[i,j,a,:] = R_i^T (x_{j,a} - t_i)
        relp = Pp[None] - tpi[:, None, None]            # [ni,nj,4,3]
        relt = Tt[None] - tti[:, None, None]
        # local = R_i^T (x - t_i); R[...,:,c]=e_c so local_c = sum_x R[x,c]*rel_x
        dp = torch.einsum("nxc,njax->njac", Rpi, relp)
        dt = torch.einsum("nxc,njax->njac", Rti, relt)
        d = torch.sqrt(((dp - dt) ** 2).sum(-1) + eps).clamp(max=clamp)
        losses.append(d.mean())
        ws.append(wsamp[b] if wsamp is not None else pred_a14.new_ones(()))
    if not losses:
        return pred_a14.sum() * 0
    L = torch.stack(losses)
    W = torch.stack(ws)
    return (L * W).sum() / W.sum().clamp(min=1e-6)


def atom14_loss(pred, true, mask, huber_delta=2.0, wsamp=None):
    """Huber on atom14 coords after per-sample rigid alignment of predicted
    peptide onto true peptide (backbone Kabsch). pred/true may live in
    different global frames (scaffold vs crystal/Boltz2), so we must align
    before penalising shape. mask [B,L,14]. wsamp [B] = per-sample weight."""
    B = pred.shape[0]
    losses, ws = [], []
    for b in range(B):
        m = mask[b].bool()
        if m.sum() == 0:
            continue
        bb = mask[b, :, :4].bool()
        if bb.sum() < 3:
            P_all, Q_all = pred[b][m], true[b][m]
            diff = P_all - Q_all
            losses.append(F.huber_loss(diff, torch.zeros_like(diff), delta=huber_delta))
        else:
            Pb, Qb = pred[b, :, :4][bb], true[b, :, :4][bb]
            R, cp, cq = _kabsch_R(Pb[None], Qb[None])
            Pa = ((pred[b][m] - cp[0]) @ R[0].transpose(-1, -2) + cq[0])
            diff = Pa - true[b][m]
            losses.append(F.huber_loss(diff, torch.zeros_like(diff), delta=huber_delta))
        ws.append(wsamp[b] if wsamp is not None else pred.new_ones(()))
    if not losses:
        return pred.sum() * 0
    L = torch.stack(losses)
    W = torch.stack(ws)
    return (L * W).sum() / W.sum().clamp(min=1e-6)


def sidechain_aux_loss(pred, side_true, side_mask, base_true, base_mask,
                       huber_delta=2.0, wsamp=None):
    """Auxiliary loss for sidecar-only sidechain atoms.

    `side_mask` should contain only atoms newly supplied by the teacher sidecar.
    Alignment is computed from the original backbone target (`base_true`) so
    this term cannot redefine the primary backbone/CA supervision.
    """
    B = pred.shape[0]
    losses, ws = [], []
    for b in range(B):
        sm = side_mask[b].bool()
        if sm.sum() == 0:
            continue
        bb = base_mask[b, :, :4].bool()
        if bb.sum() >= 3:
            Pb, Qb = pred[b, :, :4][bb], base_true[b, :, :4][bb]
            R, cp, cq = _kabsch_R(Pb[None], Qb[None])
            Pa = ((pred[b][sm] - cp[0]) @ R[0].transpose(-1, -2) + cq[0])
        else:
            Pa = pred[b][sm]
        diff = Pa - side_true[b][sm]
        losses.append(F.huber_loss(diff, torch.zeros_like(diff),
                                   delta=huber_delta))
        ws.append(wsamp[b] if wsamp is not None else pred.new_ones(()))
    if not losses:
        return pred.sum() * 0
    L = torch.stack(losses)
    W = torch.stack(ws)
    return (L * W).sum() / W.sum().clamp(min=1e-6)


def multi_teacher_min_loss(pred, teacher_a14, teacher_mask, teacher_count,
                           pep_mask, teacher_weight=None, huber_delta=2.0,
                           pose_w=0.25, wsamp=None, select_mode="min"):
    """Min-over-teacher auxiliary loss for multi-modal L12 distill targets.

    The aligned atom14 term handles backbone/sidechain shape in a frame-free
    way; the small raw C-alpha term keeps docking pose evidence from the
    MHC-aligned sidecars. This is intentionally auxiliary: the primary label
    remains whatever `true_pep_atom14` contains.
    """
    B, T = teacher_a14.shape[:2]
    losses, ws = [], []
    for b in range(B):
        n = int(teacher_count[b].detach().item())
        if n <= 0:
            continue
        vals = []
        qvals = []
        for t in range(min(n, T)):
            m = teacher_mask[b, t].bool()
            if m.sum() == 0:
                continue
            target = teacher_a14[b, t]
            bb = teacher_mask[b, t, :, :4].bool()
            if bb.sum() >= 3:
                Pb, Qb = pred[b, :, :4][bb], target[:, :4][bb]
                R, cp, cq = _kabsch_R(Pb[None], Qb[None])
                Pa = ((pred[b][m] - cp[0]) @ R[0].transpose(-1, -2) + cq[0])
            else:
                Pa = pred[b][m]
            atom = F.huber_loss(Pa - target[m], torch.zeros_like(Pa),
                                delta=huber_delta)
            ca_m = teacher_mask[b, t, :, 1].bool() & pep_mask[b].bool()
            if ca_m.any():
                raw = F.huber_loss(
                    pred[b, :, 1, :][ca_m],
                    target[:, 1, :][ca_m],
                    delta=2.0)
            else:
                raw = atom * 0.0
            val = atom + float(pose_w) * raw
            if teacher_weight is not None:
                # Quality weights affect teacher selection, not batch/sample
                # weighting: low-quality teachers remain available but are less
                # likely to win the min-over-teacher assignment.
                q = teacher_weight[b, t].to(dtype=val.dtype, device=val.device)
                q = q.clamp(min=0.05, max=1.0)
                if select_mode == "min":
                    val = val / q
                qvals.append(q.detach())
            else:
                qvals.append(val.detach().new_tensor(1.0))
            vals.append(val)
        if vals:
            stacked = torch.stack(vals)
            if select_mode == "quality_best":
                qstack = torch.stack(qvals).to(device=stacked.device)
                losses.append(stacked[qstack.argmax()])
            else:
                losses.append(stacked.min())
            ws.append(wsamp[b] if wsamp is not None else pred.new_ones(()))
    if not losses:
        return pred.sum() * 0
    L = torch.stack(losses)
    W = torch.stack(ws)
    return (L * W).sum() / W.sum().clamp(min=1e-6)


def torsion_loss(pred_sc, true_sc, res_mask):
    """MSE on sin/cos; res_mask [B,L]."""
    m = res_mask.bool()
    if m.sum() == 0:
        return pred_sc.sum() * 0
    return F.mse_loss(pred_sc[m], true_sc[m])


_CHI_PI_PERIODIC_T = None


def torsion_loss_sym(pred_sc, true_sc, tor_mask, res_idx):
    """Periodicity-aware torsion loss on sin/cos [B,L,7,2].

    - Masked by tor_mask [B,L,7] (only valid torsions).
    - For π-periodic terminal chi (ASP chi2, GLU chi3, PHE/TYR chi2), the
      flipped target (angle+π => sin/cos negated) is equally correct; take the
      min over {true, -true} so the symmetric rotamer isn't penalised.
    - Adds a unit-norm regulariser so predicted (sin,cos) stays on the circle.
    pred_sc/true_sc: [B,L,7,2]; tor_mask: [B,L,7]; res_idx: [B,L].
    """
    global _CHI_PI_PERIODIC_T
    if pred_sc is None or tor_mask is None:
        return pred_sc.sum() * 0 if pred_sc is not None else 0.0
    dev = pred_sc.device
    if _CHI_PI_PERIODIC_T is None or _CHI_PI_PERIODIC_T.device != dev:
        from path_a_geometry import chi_pi_periodic
        _CHI_PI_PERIODIC_T = torch.as_tensor(chi_pi_periodic, device=dev,
                                             dtype=torch.float32)   # [21,4]
    m = tor_mask.bool()
    if m.sum() == 0:
        return pred_sc.sum() * 0
    # standard sin/cos sq error and the π-flipped alternative (negate sin/cos)
    e_std = ((pred_sc - true_sc) ** 2).sum(-1)             # [B,L,7]
    e_flip = ((pred_sc + true_sc) ** 2).sum(-1)            # [B,L,7]
    # periodic flag per (B,L,7): only the 4 chi slots (3..6) can be π-periodic
    ri = res_idx.clamp(0, 20).long()
    per_chi = _CHI_PI_PERIODIC_T[ri.clamp(max=19)]         # [B,L,4]
    periodic = torch.zeros_like(e_std)
    periodic[..., 3:7] = per_chi
    err = torch.where(periodic.bool(), torch.minimum(e_std, e_flip), e_std)
    loss = (err * m.float()).sum() / m.float().sum().clamp(min=1)
    # unit-norm regulariser (keep predictions on the circle)
    norm = (pred_sc ** 2).sum(-1)                          # [B,L,7]
    reg = ((norm - 1.0) ** 2 * m.float()).sum() / m.float().sum().clamp(min=1)
    return loss + 0.02 * reg


_VDW14 = None  # lazy [21,14] vdw radius table


def _vdw_table(device):
    global _VDW14
    if _VDW14 is None:
        from path_a_geometry import restype_atom14_vdw
        _VDW14 = torch.as_tensor(restype_atom14_vdw)
    return _VDW14.to(device)


def violation_loss(atom14, atom14_mask, res_idx=None,
                   groove_atom14=None, groove_mask=None, groove_res_idx=None,
                   chain_phys_boost=0.0):
    """Backbone bond-length + full atom14 vdw clash (Codex Step-2) + chain
    continuity physics (codex 2026-05-29 P1 add).

    Clash = softplus((vdw_i+vdw_j-tol) - d) over all non-bond-exempt atom14
    pairs: peptide intra (skip same-residue & i,i+1) AND peptide↔groove.

    chain_phys_boost > 0 enables: C(i-1)-N(i) bond (1.329Å), omega trans
    dihedral (180°), CA-C-N angle (116.2°), C-N-CA angle (121.7°). All
    averaged over valid (i, i+1) backbone pairs.
    """
    N, CA, C = atom14[..., 0, :], atom14[..., 1, :], atom14[..., 2, :]
    m = atom14_mask[..., 0].bool() & atom14_mask[..., 1].bool() & atom14_mask[..., 2].bool()
    if m.sum() == 0:
        return atom14.sum() * 0
    nca = torch.norm(N - CA, dim=-1)[m]
    cac = torch.norm(CA - C, dim=-1)[m]
    bond = ((nca - 1.459) ** 2).mean() + ((cac - 1.525) ** 2).mean()
    tol = 0.4
    B, L = atom14.shape[:2]
    dev = atom14.device
    clash = atom14.sum() * 0
    if res_idx is not None:
        vt = _vdw_table(dev)
        vp = vt[res_idx.clamp(max=20)]                       # [B,L,14]
        am = atom14_mask.bool()
        # peptide intra: flatten, exempt same-res & i,i+1
        xyz = atom14.reshape(B, L * 14, 3)
        vr = vp.reshape(B, L * 14)
        vm = am.reshape(B, L * 14)
        d = torch.cdist(xyz, xyz)                             # [B,LA,LA]
        sumv = vr[:, :, None] + vr[:, None, :] - tol
        pairm = vm[:, :, None] & vm[:, None, :]
        ridx = torch.arange(L, device=dev).repeat_interleave(14)
        exempt = (ridx[:, None] - ridx[None, :]).abs() <= 1   # same/adjacent res
        pairm = pairm & (~exempt)[None]
        clash = clash + F.softplus(sumv - d)[pairm].mean() if pairm.any() else clash
        # peptide ↔ groove
        if groove_atom14 is not None and groove_res_idx is not None:
            g = groove_atom14
            Bg, Ng = g.shape[:2]
            gv = vt[groove_res_idx.clamp(max=20)].reshape(Bg, Ng * 14)
            if groove_mask is not None:
                gm = groove_mask[..., None].bool().expand(Bg, Ng, 14)
            else:
                gm = torch.ones(Bg, Ng, 14, dtype=torch.bool, device=dev)
            gm = gm.reshape(Bg, Ng * 14)
            gx = g.reshape(Bg, Ng * 14, 3)
            dpg = torch.cdist(xyz, gx)
            spg = vr[:, :, None] + gv[:, None, :] - tol
            pgm = vm[:, :, None] & gm[:, None, :]
            if pgm.any():
                clash = clash + F.softplus(spg - dpg)[pgm].mean()
    else:
        if L > 2:
            dd = torch.cdist(CA, CA)
            offdiag = dd + torch.eye(L, device=dev)[None] * 100
            clash = F.relu(3.2 - offdiag).pow(2).mean()

    # ---- Chain continuity (NEW, codex P1) ----
    chain = atom14.sum() * 0
    if chain_phys_boost > 0 and L > 1:
        # backbone-valid per residue (need N, CA, C valid; O optional)
        bb_m = (atom14_mask[..., 0].bool() & atom14_mask[..., 1].bool()
                & atom14_mask[..., 2].bool())                          # [B, L]
        pair_m = bb_m[..., :-1] & bb_m[..., 1:]                         # [B, L-1]
        if pair_m.any():
            CA_im1, CA_i = CA[..., :-1, :], CA[..., 1:, :]
            C_im1 = C[..., :-1, :]
            N_i = N[..., 1:, :]
            # 1. C(i-1)-N(i) peptide bond
            cn_d = (C_im1 - N_i).norm(dim=-1)
            cn = ((cn_d - 1.329) ** 2 * pair_m.float()).sum() / pair_m.float().sum()
            # 2. Omega trans (CA(i-1)-C(i-1)-N(i)-CA(i) → π)
            om = _bb_dihedral(CA_im1, C_im1, N_i, CA_i)
            om_term = ((1.0 - torch.cos(om - math.pi)) * pair_m.float()).sum() \
                / pair_m.float().sum()
            # 3. CA(i-1)-C(i-1)-N(i) bond angle (~116.2°)
            cacn = _bb_angle(CA_im1, C_im1, N_i)
            cacn_loss = ((cacn - math.radians(116.2)) ** 2 * pair_m.float()).sum() \
                / pair_m.float().sum()
            # 4. C(i-1)-N(i)-CA(i) bond angle (~121.7°)
            cnca = _bb_angle(C_im1, N_i, CA_i)
            cnca_loss = ((cnca - math.radians(121.7)) ** 2 * pair_m.float()).sum() \
                / pair_m.float().sum()
            chain = cn + om_term + cacn_loss + cnca_loss

    return bond + 0.5 * clash + chain_phys_boost * chain


def confidence_loss(pred_rmsd, p_gt2, p_gt5, obs_rmsd):
    lr = F.huber_loss(pred_rmsd, obs_rmsd, delta=2.0)
    y2 = (obs_rmsd > 2).float()
    y5 = (obs_rmsd > 5).float()
    lb = F.binary_cross_entropy(p_gt2.clamp(1e-4, 1 - 1e-4), y2) + \
        F.binary_cross_entropy(p_gt5.clamp(1e-4, 1 - 1e-4), y5)
    return lr + 0.5 * lb


def distogram_loss(dist_logits, true_ca_pep, true_ca_mhc, pep_mask, mhc_mask,
                   n_bins=16, max_d=20.0):
    d = torch.norm(true_ca_pep[:, :, None, :] - true_ca_mhc[:, None, :, :], dim=-1)
    bins = (d / max_d * n_bins).long().clamp(0, n_bins - 1)
    m = (pep_mask[..., None] & mhc_mask[:, None, :])
    if m.sum() == 0:
        return dist_logits.sum() * 0
    return F.cross_entropy(dist_logits[m], bins[m])


def contact_loss(contact_logits, true_ca_pep, true_ca_mhc, pep_mask, mhc_mask, thr=8.0):
    d = torch.norm(true_ca_pep[:, :, None, :] - true_ca_mhc[:, None, :, :], dim=-1)
    y = (d < thr).float()
    m = (pep_mask[..., None] & mhc_mask[:, None, :])
    if m.sum() == 0:
        return contact_logits.sum() * 0
    return F.binary_cross_entropy_with_logits(contact_logits[m], y[m])


def _sample_weighted_mean(vals, sample_weight=None):
    if sample_weight is None:
        return vals.mean()
    w = sample_weight.to(vals.device, dtype=vals.dtype)
    return (vals * w).sum() / w.sum().clamp(min=1e-6)


def v19_total_loss(out, batch, w_sample=None, viol_boost=1.0, true_fape=False,
                   pose_w=None, W_override=None, chain_phys_boost=0.0,
                   pose_sample_weight=None, hyp_quality_w=0.0,
                   sidechain_aux_w=0.0, multi_teacher_w=0.0,
                   multi_teacher_select="min"):
    """out: model dict; batch: dict with true_* tensors + masks.
    Returns (loss, dict-of-terms). min-over-K applied to peptide terms."""
    pep_mask = batch["pep_mask"].bool()
    a14m = batch["pep_atom14_mask"].bool()
    true_a14 = batch["true_pep_atom14"]
    true_ca = true_a14[..., 1, :]

    # min-over-K peptide atom14
    K = out["pep_atom14_h"].shape[1]
    best_a14 = out["pep_atom14"]
    sel = None
    quality_sel = None
    if K > 1:
        hyp_mask = out.get("hypothesis_train_mask")
        errs = []
        raw_errs = []
        for k in range(K):
            e_raw = ((out["pep_atom14_h"][:, k] - true_a14) ** 2 * a14m[..., None]).sum((1, 2, 3))
            e = e_raw
            if hyp_mask is not None:
                allowed = hyp_mask[:, k].to(e.device).bool()
                e = torch.where(allowed, e, e.new_full(e.shape, 1e9))
            raw_errs.append(e_raw)
            errs.append(e)
        quality_sel = torch.stack(raw_errs, 1).argmin(1)
        sel = torch.stack(errs, 1).argmin(1)
        best_a14 = torch.stack([out["pep_atom14_h"][b, sel[b]] for b in range(sel.shape[0])])

    # Align predicted peptide onto true peptide once (backbone Kabsch, kept
    # differentiable) so ca_aux observes shape error not the scaffold-vs-
    # crystal frame gap. conf uses a detached copy.
    aligned_rows = []
    B = best_a14.shape[0]
    for b in range(B):
        bb = a14m[b, :, :4]
        if bb.sum() < 3:
            aligned_rows.append(best_a14[b, :, 1, :])
            continue
        Pb, Qb = best_a14[b, :, :4][bb], true_a14[b, :, :4][bb]
        R, cp, cq = _kabsch_R(Pb[None], Qb[None])
        aligned_rows.append((best_a14[b, :, 1, :] - cp[0]) @ R[0].transpose(-1, -2) + cq[0])
    aligned_ca = torch.stack(aligned_rows, 0)

    # per-sample weight vector (Codex fix: was a batch-mean scalar). Route it
    # into the dominant per-sample terms; auxiliary pair terms use mean(w).
    wv = w_sample if (w_sample is not None and torch.is_tensor(w_sample)
                      and w_sample.dim() == 1) else None
    w_mean = wv.mean() if wv is not None else (w_sample if w_sample is not None else 1.0)

    L = {}
    if true_fape:
        L["fape"] = true_fape_loss(best_a14, true_a14, pep_mask, wsamp=wv)
    else:
        L["fape"] = fape_loss(best_a14[..., 1, :], true_ca, pep_mask, wsamp=wv)
    L["atom14"] = atom14_loss(best_a14, true_a14, a14m, wsamp=wv)
    if (sidechain_aux_w > 0 and "sidecar_pep_atom14" in batch
            and "sidecar_pep_atom14_mask" in batch):
        L["sidechain_aux"] = sidechain_aux_loss(
            best_a14, batch["sidecar_pep_atom14"],
            batch["sidecar_pep_atom14_mask"].bool(),
            true_a14, a14m, wsamp=wv)
    else:
        L["sidechain_aux"] = best_a14.sum() * 0
    if (multi_teacher_w > 0 and "teacher_pep_atom14_multi" in batch
            and "teacher_pep_atom14_mask_multi" in batch
            and "teacher_target_count" in batch):
        L["multi_teacher"] = multi_teacher_min_loss(
            best_a14,
            batch["teacher_pep_atom14_multi"],
            batch["teacher_pep_atom14_mask_multi"].bool(),
            batch["teacher_target_count"],
            pep_mask,
            teacher_weight=batch.get("teacher_quality_weight_multi", None),
            select_mode=multi_teacher_select,
            wsamp=wv)
    else:
        L["multi_teacher"] = best_a14.sum() * 0
    # TOR1: direct torsion supervision. `true_pep_torsion`/`true_pep_torsion_mask`
    # are computed on-the-fly from the full-sidechain crystal/Boltz atom14 truth
    # (path_a_geometry.atom14_to_torsions_sincos) and injected by the trainer.
    # Periodicity-aware loss handles the 180°-symmetric terminal chi.
    if ("pep_torsion_sincos" in out and "true_pep_torsion" in batch
            and "true_pep_torsion_mask" in batch):
        L["torsion"] = torsion_loss_sym(out["pep_torsion_sincos"],
                                        batch["true_pep_torsion"],
                                        batch["true_pep_torsion_mask"],
                                        batch.get("res_types_pep"))
    elif "pep_torsion_sincos" in out and "true_pep_torsion" in batch:
        L["torsion"] = torsion_loss(out["pep_torsion_sincos"],
                                    batch["true_pep_torsion"], pep_mask)
    else:
        L["torsion"] = best_a14.sum() * 0
    if "groove_atom14" in out and "true_groove_atom14" in batch:
        L["chi_groove"] = atom14_loss(out["groove_atom14"],
                                      batch["true_groove_atom14"],
                                      batch["groove_atom14_mask"].bool())
    else:
        L["chi_groove"] = best_a14.sum() * 0
    mhc_mask = batch["mhc_mask"].bool()
    true_mhc_ca = batch["t_mhc_ca"]
    L["contact"] = contact_loss(out["contact_logits"], true_ca, true_mhc_ca,
                                pep_mask, mhc_mask)
    L["distogram"] = distogram_loss(out["dist_logits"], true_ca, true_mhc_ca,
                                    pep_mask, mhc_mask)
    L["violation"] = violation_loss(
        best_a14, a14m,
        res_idx=batch.get("res_types_pep"),
        groove_atom14=out.get("groove_atom14"),
        groove_mask=batch.get("groove_mask"),
        groove_res_idx=batch.get("res_types_groove"),
        chain_phys_boost=chain_phys_boost)
    with torch.no_grad():
        # Confidence target = RAW scaffold-frame docking error (pred Cα vs the
        # crystal peptide mapped into scaffold frame), NOT Kabsch-aligned shape.
        # Shape RMSD is uniformly small (~0.5-0.9Å) even when the pose
        # catastrophically collapses (40-100Å), so training conf on shape made
        # p_gt2≈0 everywhere and pred_rmsd decorrelated from real failures —
        # which killed the hybrid-router. This makes conf predict the quantity
        # the router must gate on (== eval's raw_mhcframe_ca).
        ts_conf = batch.get("true_pep_atom14_scaf")
        if ts_conf is not None:
            diff = (best_a14[..., 1, :].detach() - ts_conf[..., 1, :]) ** 2
        else:
            diff = (aligned_ca.detach() - true_ca) ** 2
        obs = torch.sqrt((diff.sum(-1) * pep_mask).sum(-1)
                         / pep_mask.sum(-1).clamp(min=1) + 1e-6)
    L["conf"] = confidence_loss(out["pred_rmsd"], out["p_gt2"], out["p_gt5"], obs)
    L["ca_aux"] = F.huber_loss(aligned_ca[pep_mask], true_ca[pep_mask], delta=4.0)
    if hyp_quality_w > 0 and sel is not None and "hypothesis_logits" in out:
        L["hyp_quality"] = F.cross_entropy(
            out["hypothesis_logits"], quality_sel.detach())
        with torch.no_grad():
            L["hyp_acc"] = (
                out["hypothesis_logits"].argmax(-1) == quality_sel).float().mean()
    else:
        L["hyp_quality"] = best_a14.sum() * 0.0
        L["hyp_acc"] = best_a14.sum() * 0.0

    # ---- Codex docking repair: bounded scaffold-frame pose losses ----
    # NOT Kabsch-aligned: targets are the crystal peptide mapped into the
    # scaffold frame (true_pep_atom14_scaf). pred peptide = best_a14 (raw,
    # scaffold frame). All Huber/clamped so they cannot explode like raw-L2.
    for k in ("pose_cent", "pose_anchor", "pose_dist", "mhc_fape"):
        L[k] = best_a14.sum() * 0.0
    ts = batch.get("true_pep_atom14_scaf")
    if ts is not None and pose_w and any(pose_w.get(k, 0) for k in
            ("pose_cent", "pose_anchor", "pose_dist", "mhc_fape")):
        pca = best_a14[..., 1, :]                       # [B,Lp,3] raw pred Cα
        tca = ts[..., 1, :]                             # [B,Lp,3] scaffold-frame
        pm = pep_mask.float()[..., None]
        # 1) centroid anchor
        pc = (pca * pm).sum(1) / pm.sum(1).clamp(min=1)
        qc = (tca * pm).sum(1) / pm.sum(1).clamp(min=1)
        cent = F.huber_loss(pc, qc, delta=2.0, reduction="none").mean(-1)
        L["pose_cent"] = _sample_weighted_mean(cent, pose_sample_weight)
        # 2) anchor residues: P2 (idx1) + terminal (last valid)
        last = pep_mask.float().sum(1).long().clamp(min=1) - 1
        bidx = torch.arange(best_a14.shape[0], device=pca.device)
        a_p = 0.5 * F.huber_loss(
            pca[:, 1], tca[:, 1], delta=2.0, reduction="none").mean(-1)
        a_p = a_p + 0.5 * F.huber_loss(
            pca[bidx, last], tca[bidx, last],
            delta=2.0, reduction="none").mean(-1)
        L["pose_anchor"] = _sample_weighted_mean(a_p, pose_sample_weight)
        # 3) peptide↔groove-CA pairwise distance (top-24 scaffold groove)
        g = batch.get("scaffold_atom14_groove")
        if g is not None:
            gca = g[:, :, 1, :]                          # [B,Nf,3]
            dp = torch.cdist(pca, gca)                   # [B,Lp,Nf]
            dt = torch.cdist(tca, gca)
            mm2 = (pep_mask[..., None] & batch["groove_mask"][:, None, :]).float()
            denom = mm2.sum((1, 2)).clamp(min=1)
            per_b = (F.huber_loss(dp, dt, delta=2.0, reduction="none")
                     * mm2).sum((1, 2)) / denom
            valid = (mm2.sum((1, 2)) > 0)
            if valid.any():
                sw = pose_sample_weight[valid] if pose_sample_weight is not None else None
                L["pose_dist"] = _sample_weighted_mean(per_b[valid], sw)
        # 4) true MHC-frame FAPE: pep bb atoms in fixed scaffold-groove frames
        if g is not None and pose_w.get("mhc_fape", 0) > 0:
            gN, gCA, gC = g[:, :, 0, :], g[:, :, 1, :], g[:, :, 2, :]
            e1 = F.normalize(gC - gCA, dim=-1)
            u = gN - gCA
            e2 = F.normalize(u - (u * e1).sum(-1, keepdim=True) * e1, dim=-1)
            e3 = torch.cross(e1, e2, dim=-1)
            Rj = torch.stack([e1, e2, e3], dim=-1)       # [B,Nf,3,3]
            bb = [0, 1, 2, 3]
            pp = best_a14[:, :, bb, :]                   # [B,Lp,4,3]
            tt = ts[:, :, bb, :]
            # rel[b,l,n,a,x] = pep_atom[b,l,a] - groove_CA[b,n]  -> [B,Lp,Nf,4,3]
            relp = pp[:, :, None, :, :] - gCA[:, None, :, None, :]
            relt = tt[:, :, None, :, :] - gCA[:, None, :, None, :]
            # local = R_n^T rel ; R[...,:,c]=e_c so local_c = sum_x R[b,n,x,c]*rel_x
            dp4 = torch.einsum("bnxc,blnax->blnac", Rj, relp)
            dt4 = torch.einsum("bnxc,blnax->blnac", Rj, relt)
            df = torch.sqrt(((dp4 - dt4) ** 2).sum(-1) + 1e-4).clamp(max=10.0)
            per_b = df.mean((1, 2, 3))
            L["mhc_fape"] = _sample_weighted_mean(per_b, pose_sample_weight)

    # ---- L1 (flex-groove) losses: move the canonical scaffold groove toward
    # the true cognate groove (crystal) / stay put (distill, already correct).
    # Guarded: inert unless the flex model + true_groove_atom14_scaf present. ----
    for k in ("groove_l1", "delta_prior", "delta_smooth"):
        L[k] = best_a14.sum() * 0.0
    gmv = out.get("groove_moved_atom14")
    tg = batch.get("true_groove_atom14_scaf")
    if gmv is not None and tg is not None:
        gm = batch.get("groove_mask")
        bbm = gm[..., None].float() if gm is not None else torch.ones_like(gmv[..., :1])
        # backbone (N,CA,C,O) Huber over valid groove residues
        d = (gmv[:, :, :4, :] - tg[:, :, :4, :])
        L["groove_l1"] = (F.huber_loss(d, torch.zeros_like(d), delta=1.0,
                                       reduction="none").mean(-1).mean(-1)
                          * bbm[..., 0]).sum() / bbm[..., 0].sum().clamp(min=1)
    if "flex_dt" in out:
        dt = out["flex_dt"]; dw = out["flex_dw"]
        L["delta_prior"] = (dt.pow(2).sum(-1) / 1.5 ** 2).mean() \
            + 0.25 * (dw.pow(2).sum(-1) / 0.35 ** 2).mean()
        if dt.shape[1] > 1:
            ds = dt[:, 1:] - dt[:, :-1]
            L["delta_smooth"] = F.huber_loss(ds, torch.zeros_like(ds), delta=0.5)

    W = dict(fape=1.0, atom14=0.7, torsion=0.25, chi_groove=0.2,
             contact=0.1, distogram=0.1, violation=0.15 * viol_boost,
             conf=0.1, ca_aux=0.05,
             sidechain_aux=sidechain_aux_w,
             multi_teacher=multi_teacher_w,
             hyp_quality=hyp_quality_w,
             groove_l1=0.25, delta_prior=0.03, delta_smooth=0.02)
    if pose_w:
        W.update({k: pose_w.get(k, 0.0) for k in
                  ("pose_cent", "pose_anchor", "pose_dist", "mhc_fape")})
    if W_override:
        W.update(W_override)
    # fape & atom14 already carry per-sample weighting internally; scale the
    # remaining (batch-reduced) terms by mean(w) so weighting isn't double-applied.
    per_sample_keys = {"fape", "atom14", "sidechain_aux", "multi_teacher"}
    total = sum(W[k] * L[k] for k in per_sample_keys)
    total = total + w_mean * sum(W[k] * L[k] for k in W if k not in per_sample_keys)
    return total, {k: float(v.detach()) for k, v in L.items()}
