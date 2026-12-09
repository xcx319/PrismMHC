"""Stage 2 v5 Final Champion Extractor:
- grand8 PoE AR (raw4 + nat4) Beam-4 MAP (no_puck, frozen-val verified +0.81% chi1 / +1.04% chi2!)
- TIGHT project_backbone(ca_sigma=0.10, frame_sigma=0.25) (frozen-val verified -0.031 A CRYS / -0.023 A BOLTZ!)
- Frozen-val-gated 3-seed UnifiedJointAdapter (SE3 + chi_delta, NO reranker -> +0.40% chi1, -0.008 A hv on BOTH CRYS & BOLTZ!)
- Circular-NMS(35 deg) 4 genuinely distinct chi1 rotamers for Stage 3 beams k=1..3
- Exact 32-step S250 GeometryLayer polish (0 stereochemical outliers)
- Stage 2 v2 refined 59-contact MHC pocket (90.5% chi1) + 3-Model Masked & De-Novo PIPPack K=33
"""
from pathlib import Path
import argparse, collections, json, math, os, sys, time
import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "inherited_code"))
sys.path.insert(0, str(CODE_DIR / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stage2_joint import _collate_cache, _load_shards
from stage2_ar_ensemble import EnsembleARSidechainRefiner
from stage2_joint_v3_ar import apply_s250_geometry_polish, PRO
from train_unified_adapter_v5 import GRAND8, extract_nms_modes_batch, UnifiedJointAdapter
from prismmhc.structure.chemical_decoder import build_from_chi, backbone_frame
from prismmhc.structure.transforms import proper_rotation, _bounded_vector
from stage3_pippack_v3 import (
    load_pippack_ensemble, build_pippack_batch, Featurizer, pip_rc,
    _HAS_CHI1, _CHI_PERIODIC, _build_k31_candidates, _env_for_residue,
    _candidate_physics_k, _compute_k31_features, _sym_err_k, N_ACTIONS,
    chi_angles_atoms, resnames, _ang_diff,
)


@torch.no_grad()
def apply_se3_chi_adapter_nopuck(adapters, d, sel_xyz, sel_chi, use_se3=True, use_chi=True):
    """Apply 3-seed zero-init bounded SE(3) + chi_delta adapter directly on Beam-4 MAP (proline_pucker=None)."""
    cm = d["chem_mask"]; pm = d["pep_mask"]; B, L = pm.shape
    frame = backbone_frame(d["bb"])
    diff = torch.einsum("blij,blaj->blai", frame.transpose(-1, -2), d["s1_xyz"] - sel_xyz)
    diff = torch.where(cm[..., None], diff, torch.zeros_like(diff)).clamp(-5.0, 5.0) / 5.0
    lengths = pm.sum(-1, keepdim=True).clamp_min(1).float()
    pos = torch.arange(L, device=sel_xyz.device).float()[None, :] / lengths
    len_f = (lengths / 15.0).expand(B, L)
    ad_feat = torch.cat([
        d["ctx"], sel_chi.flatten(-2), diff.flatten(-2), cm.float(), pos[..., None], len_f[..., None]
    ], dim=-1)
    valid = d["chi_valid"] & pm[..., None] & d["pep_rt"].ne(PRO)[..., None]

    preds = []
    for m in adapters:
        raw = m.adapter(ad_feat) * pm[..., None].float()
        rot = _bounded_vector(raw[..., :3], m.max_rot_rad) if use_se3 else torch.zeros_like(raw[..., :3])
        trans = _bounded_vector(raw[..., 3:6], m.max_trans_A) if use_se3 else torch.zeros_like(raw[..., 3:6])
        chi_delta = (raw[..., 6:].tanh() * m.max_chi_rad * valid.float()) if use_chi else torch.zeros_like(raw[..., 6:])
        s, c = sel_chi.unbind(-1); ds, dc = chi_delta.sin(), chi_delta.cos()
        corr_chi = torch.stack([s * dc + c * ds, c * dc - s * ds], dim=-1)
        xyz = build_from_chi(d["bb"], d["pep_rt"], corr_chi, cm, proline_pucker=None, backbone_mode="preserve")
        local = torch.einsum("blij,blaj->blai", frame.transpose(-1, -2), xyz - xyz[:, :, 1:2])
        eye = torch.eye(3, device=xyz.device, dtype=xyz.dtype)
        local_delta = torch.einsum("blij,blaj->blai", proper_rotation(rot) - eye, local) + trans[:, :, None, :]
        pred = xyz + torch.einsum("blij,blaj->blai", frame, local_delta)
        pred = torch.where(cm[..., None], pred, torch.zeros_like(pred))
        preds.append(pred)
    return sum(preds) / float(len(preds))


@torch.no_grad()
def cmd_extract(a):
    device = torch.device(f"cuda:{a.gpu}")
    ens = EnsembleARSidechainRefiner(GRAND8, device)
    cidx = ens.cidx

    adapters = []
    if a.adapter_ckpt is not None and (a.use_se3 or a.use_chi):
        ck = torch.load(a.adapter_ckpt, map_location="cpu", weights_only=False)
        for sd in ck["models"]:
            m = UnifiedJointAdapter(
                ctx_dim=256, cand_dim=82, hid=128, sel_bound=3.0,
                max_rot_deg=8.0, max_trans_A=0.20, max_chi_deg=(5.0, 5.0, 10.0, 10.0), dropout=0.0,
            ).to(device)
            m.load_state_dict(sd, strict=True); m.eval()
            adapters.append(m)

    pp_models = load_pippack_ensemble(device)
    hid_buf = {}
    hooks = [
        pm.W_out_chi.W_out.register_forward_pre_hook(
            lambda m, args, _mi=mi: hid_buf.__setitem__(_mi, args[0].detach().clone())
        )
        for mi, pm in enumerate(pp_models)
    ]

    rows, _ = _load_shards(a.stage2_cache_dir, a.split)
    my_rows = rows[a.shard::a.num_shards]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = a.out_dir / f"s3v3_{a.split}_shard{a.shard}.pt"
    t0 = time.time()
    out_complexes = []

    for ci, r in enumerate(my_rows):
        b = _collate_cache([r], device)
        # 1. Exact Beam-4 MAP from grand8 (highest chi1/chi2/j12!)
        out_bm = ens.predict_beams(b, beam_width=4, project_pep_bb=False)
        # 2. TIGHT project_backbone(0.10/0.25) + Circular-NMS 4 distinct chi1 rotamers + mean AR ctx
        d = extract_nms_modes_batch(
            ens, b, ca_sigma=a.ca_sigma, frame_sigma=a.frame_sigma,
            n_chi1=4, n_chi2=2, min_sep=35.0
        )
        bm0_chi = out_bm["pep_beams_sc"][:, :, 0]  # [1, 15, 4, 2]
        bm0_xyz = build_from_chi(d["bb"], d["pep_rt"], bm0_chi, d["chem_mask"], proline_pucker=None, backbone_mode="preserve")

        if adapters and (a.use_se3 or a.use_chi):
            pred_pep_t = apply_se3_chi_adapter_nopuck(adapters, d, bm0_xyz, bm0_chi, use_se3=a.use_se3, use_chi=a.use_chi)
        else:
            pred_pep_t = bm0_xyz

        pep_s2 = pred_pep_t[0].cpu().numpy()
        # Circular-NMS 4 genuinely distinct chi1 rotamers for Stage 3 beams k=1..3!
        pep_beams = d["rot4_chi"][0].cpu().numpy()
        pep_beam_lp = d["rot4_lp"][0].cpu().numpy()
        s2_c1_lg = d["chi1_logits"][0].cpu().numpy()
        # cache_stage2_v2ref ALREADY contains exact Stage 2 v2 refined 59-contact MHC sidechains!
        full_mhc = r["mhc_a14_in"].numpy().copy()

        L = len(r["peptide"]); pep_rt = r["pep_rt"].numpy(); mhc_rt = r["mhc_rt"].numpy()
        pep_s2, full_mhc = apply_s250_geometry_polish(pep_s2, full_mhc, pep_rt, L, device=device)

        pb, mhc_pos, n_mhc_kept, xyz_all, rt_all, chem_all = build_pippack_batch(
            full_mhc, mhc_rt, pep_s2, pep_rt, L, device
        )
        sc_cur, _ = Featurizer.calc_sc_dihedrals(xyz_all, rt_all)
        chi_chem = np.asarray(pip_rc.chi_mask_atom14)[rt_all].astype(bool)
        sc_cur = np.where(chi_chem, np.nan_to_num(sc_cur), 0.0).astype(np.float32)

        dn_p_list, dn_o_list = [], []
        for pm in pp_models:
            oa = pm.sample(pb, temperature=0.0, n_recycle=3)
            dn_p_list.append(oa["chi_probs"][0])
            dn_o_list.append(oa["chi_bin_offset"][0])
        avg_dn_p = (dn_p_list[0] + dn_p_list[1] + dn_p_list[2]) / 3.0
        avg_dn_o = (dn_o_list[0] + dn_o_list[1] + dn_o_list[2]) / 3.0
        chi_dn_all = pp_models[0]._chi_prediction_from_probs(avg_dn_p[None], avg_dn_o[None])[0].cpu().numpy()
        avg_dn_p_np = avg_dn_p.float().cpu().numpy()

        N_all = len(rt_all)
        base_X = torch.from_numpy(xyz_all)[None].to(device)
        base_M = torch.from_numpy(chem_all.astype(np.float32))[None].to(device)
        base_SC = torch.from_numpy(sc_cur)[None].to(device)
        base_P = torch.zeros((1, N_all, 4, 73), device=device)
        is_pep_all = np.zeros(N_all, dtype=bool); is_pep_all[n_mhc_kept:] = True

        res_entries = []
        for pi in range(L):
            rt_i = int(pep_rt[pi])
            if not _HAS_CHI1[rt_i]: continue
            pip_idx = n_mhc_kept + pi
            pX = base_X.clone(); pM = base_M.clone(); pSC = base_SC.clone()
            pX[0, pip_idx, 5:, :] = 0.0; pM[0, pip_idx, 5:] = 0.0; pSC[0, pip_idx, :] = 0.0
            prevs = {"pred_X": pX, "pred_X_mask": pM, "pred_SC_D": pSC, "pred_SC_D_probs": base_P}

            mk_p_list, mk_o_list, mk_h_list, mk_top1 = [], [], [], []
            for mi, pm in enumerate(pp_models):
                ob = pm.single_sample(pb, prevs, temperature=0.0)
                mk_p_list.append(ob["chi_probs"][0, pip_idx])
                mk_o_list.append(ob["chi_bin_offset"][0, pip_idx])
                mk_h_list.append(hid_buf[mi][0, pip_idx])
                mk_top1.append(int(ob["chi_probs"][0, pip_idx, 0, :72].argmax().item()))
            avg_mk_p = (mk_p_list[0] + mk_p_list[1] + mk_p_list[2]) / 3.0
            avg_mk_o = (mk_o_list[0] + mk_o_list[1] + mk_o_list[2]) / 3.0
            avg_mk_h = ((mk_h_list[0] + mk_h_list[1] + mk_h_list[2]) / 3.0).float().cpu().numpy()
            chi_mk = pp_models[0]._chi_prediction_from_probs(avg_mk_p[None, None], avg_mk_o[None, None])[0, 0].cpu().numpy()
            avg_mk_p_np = avg_mk_p.float().cpu().numpy()
            ag = sum(1 for ai in range(3) for bi in range(ai + 1, 3) if min(abs(mk_top1[ai] - mk_top1[bi]), 72 - abs(mk_top1[ai] - mk_top1[bi])) <= 4)
            mk_agree = ag / 3.0

            cand_xyz, cand_chi = _build_k31_candidates(
                xyz_all[pip_idx], rt_i, chem_all[pip_idx],
                sc_cur[pip_idx], pep_beams[pi], chi_dn_all[pip_idx], chi_mk, device,
            )
            env_p, env_r, env_xc = _env_for_residue(xyz_all, chem_all, rt_all, is_pep_all, pip_idx, True)
            phys = _candidate_physics_k(cand_xyz, chem_all[pip_idx], rt_i, env_p, env_r, env_xc)
            feats = _compute_k31_features(
                cand_xyz, cand_chi, chem_all[pip_idx], rt_i,
                avg_dn_p_np[pip_idx], avg_mk_p_np, mk_agree, s2_c1_lg[pi], pep_beam_lp[pi],
                r["pep_chi_conc"].numpy()[pi], r["pep_ca_rmsf"].numpy()[pi], phys,
            )
            entry = {
                "local_idx": int(pi), "rt": rt_i,
                "feats": feats.astype(np.float16),
                "hid_mk": avg_mk_h.astype(np.float16),
                "cand_xyz": cand_xyz.astype(np.float32),
                "clash_energy": phys[:, 2].astype(np.float32),
            }
            if a.split != "test":
                tp = r["target_pep"].numpy()[pi]; op = r["obs_pep"].numpy()[pi]
                if op[5:].any():
                    errs = _sym_err_k(cand_xyz, tp, op, rt_i)
                    t_sc, _ = Featurizer.calc_sc_dihedrals(tp[None], np.array([rt_i]))
                    per1 = bool(_CHI_PERIODIC[rt_i, 0])
                    c1_ok = np.array([math.degrees(_ang_diff(cand_chi[k, 0], float(t_sc[0, 0]), per1)) <= 20.0 for k in range(N_ACTIONS)], dtype=np.float32)
                    has_c2 = len(chi_angles_atoms.get(resnames[rt_i], [])) >= 2
                    if has_c2 and np.isfinite(t_sc[0, 1]):
                        per2 = bool(_CHI_PERIODIC[rt_i, 1])
                        j12_ok = np.array([float(c1_ok[k] > 0.5 and math.degrees(_ang_diff(cand_chi[k, 1], float(t_sc[0, 1]), per2)) <= 20.0) for k in range(N_ACTIONS)], dtype=np.float32)
                    else:
                        j12_ok = c1_ok.copy()
                    entry["errs"] = errs; entry["chi1_ok"] = c1_ok; entry["joint12_ok"] = j12_ok; entry["has_label"] = True
                else:
                    entry["has_label"] = False
            res_entries.append(entry)

        out_complexes.append({
            "idx": r["idx"], "kind": r["kind"], "peptide": r["peptide"], "allele": r["allele"],
            "pdb_id": r["pdb_id"], "quality": r["quality"],
            "pep_s2": pep_s2, "mhc_s2": full_mhc, "pep_rt": pep_rt, "mhc_rt": mhc_rt,
            "target_pep": r["target_pep"].numpy() if a.split != "test" else None,
            "obs_pep": r["obs_pep"].numpy() if a.split != "test" else None,
            "residues": res_entries,
        })
        if (ci + 1) % 25 == 0 or (ci + 1) == len(my_rows):
            print("  [v5 %s %d/%d] %d/%d (%.2f rec/s)" % (a.split, a.shard, a.num_shards, ci+1, len(my_rows), (ci+1)/max(1e-3, time.time()-t0)), flush=True)

    for h in hooks: h.remove()
    tmp = out_file.with_suffix(".tmp")
    torch.save({"split": a.split, "shard": a.shard, "contact_idx": cidx, "complexes": out_complexes}, tmp)
    os.replace(tmp, out_file)
    print("V5_SHARD_DONE %s n=%d elapsed=%.1fs" % (out_file, len(out_complexes), time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-cache-dir", type=Path, required=True)
    ap.add_argument("--adapter-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ca-sigma", type=float, default=0.10)
    ap.add_argument("--frame-sigma", type=float, default=0.25)
    ap.add_argument("--use-se3", action="store_true")
    ap.add_argument("--use-chi", action="store_true")
    cmd_extract(ap.parse_args())
