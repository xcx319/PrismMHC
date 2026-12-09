"""Multi-seed Joint AR Sidechain Ensemble + Stage 2 v2 MHC + 3-Model Masked PIPPack K=33 Extractor.

Averages the 36-bin autoregressive probabilities and probability-weighted within-bin offsets
across M diverse Stage 2 v3 AR seeds BEFORE beam search (W=4), reducing single-seed variance on
the 641 crystal training set while preserving exact multimodal rotamer structure.
"""
from pathlib import Path
import argparse, collections, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "inherited_code"))
sys.path.insert(0, str(CODE_DIR / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stage2_joint import JointSidechainRefiner, _collate_cache, _load_shards
from stage2_joint_v3_ar import JointARSidechainRefiner, apply_s250_geometry_polish, _tables, PRO, N_BINS as AR_BINS
from stage3_pippack_v3 import (
    load_pippack_ensemble, build_pippack_batch, Featurizer, pip_rc,
    _HAS_CHI1, _CHI_PERIODIC, _build_k31_candidates, _env_for_residue,
    _candidate_physics_k, _compute_k31_features, _sym_err_k, N_ACTIONS,
    chi_angles_atoms, resnames, _ang_diff,
)
from prismmhc.structure.chemical_decoder import build_from_chi
from prismmhc.structure.graph_projector import project_backbone


class EnsembleARSidechainRefiner:
    def __init__(self, ckpt_paths, device):
        self.models = []
        self.cidx = None
        self.n_bins = AR_BINS
        for p in ckpt_paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            self.cidx = list(ck["contact_idx"])
            self.n_bins = ck.get("n_bins", AR_BINS)
            m = JointARSidechainRefiner(
                n_contact=len(self.cidx), d_model=256, n_blocks=4, n_heads=8,
                n_bins=self.n_bins, dropout=0.0,
            ).to(device)
            m.load_state_dict(ck["ema"], strict=True)
            m.eval()
            self.models.append(m)
        self.centers = self.models[0].centers
        self.device = device

    @torch.no_grad()
    def predict_beams(self, b, beam_width=4, project_pep_bb=True):
        ctxs = []
        node_mask = rt_all = None
        for m in self.models:
            ctx, nm, rt = m.encode(b)
            ctxs.append(ctx)
            node_mask, rt_all = nm, rt

        B, Lp = b["pep_rt"].shape
        N, D = ctxs[0].shape[1], ctxs[0].shape[2]
        n = self.n_bins
        M = B * N
        ctxs_f = [c.reshape(M, D) for c in ctxs]
        rt_f = rt_all.reshape(M).clamp(0, 20)
        chem_chi = _tables(self.device)["valid"][rt_f] & (~rt_f.eq(PRO)[:, None])

        prefix = ctxs[0].new_zeros((M, 1, 4, 2))
        valid = torch.zeros((M, 1, 4), device=self.device, dtype=torch.bool)
        scores = ctxs[0].new_zeros((M, 1))
        chi1_logits_all = None

        for ci in range(4):
            w = prefix.shape[1]
            p_sum = None
            lp_sum = None
            off_num = None
            for m, cf in zip(self.models, ctxs_f):
                lg, off = m._ar_step(cf[:, None].expand(-1, w, -1), prefix, valid, ci)
                pr = lg.softmax(-1)
                lpr = lg.log_softmax(-1)
                p_sum = pr if p_sum is None else (p_sum + pr)
                lp_sum = lpr if lp_sum is None else (lp_sum + lpr)
                off_num = (pr * off) if off_num is None else (off_num + pr * off)
            avg_off = off_num / p_sum.clamp_min(1e-8)
            lp = (lp_sum / float(len(self.models))).log_softmax(-1)
            if ci == 0:
                chi1_logits_all = lp[:, 0].reshape(B, N, n)

            absent = torch.full_like(lp, -torch.inf); absent[..., 0] = 0.0
            lp = torch.where(chem_chi[:, ci, None, None], lp, absent)
            new_sc, idx = (scores[..., None] + lp).flatten(1).topk(min(beam_width, w * n), dim=-1)
            parent = idx // n
            choice = idx % n
            gather = parent[..., None, None].expand(-1, -1, 4, 2)
            next_p = prefix.gather(1, gather)
            next_v = valid.gather(1, parent[..., None].expand(-1, -1, 4))
            sel_off = avg_off.gather(1, parent[..., None].expand(-1, -1, n)).gather(-1, choice[..., None]).squeeze(-1)
            ang = self.centers[choice] + sel_off
            sc = torch.stack((ang.sin(), ang.cos()), dim=-1)
            fb = torch.zeros_like(sc); fb[..., 1] = 1.0
            sc = torch.where(chem_chi[:, ci, None, None], sc, fb)
            next_p[:, :, ci] = sc
            next_v[:, :, ci] = chem_chi[:, ci, None]
            prefix, valid, scores = next_p, next_v, new_sc

        pro_p_sum = sum(m.proline_head(c).softmax(-1) for m, c in zip(self.models, ctxs))
        pro_puck = pro_p_sum.argmax(-1)
        beams = prefix.reshape(B, N, -1, 4, 2)
        beam_lp = scores.reshape(B, N, -1)

        pep_bb = b["pep_a14_in"].float()
        chem_p = b["chem_pep"].bool()
        if project_pep_bb:
            proj = project_backbone(pep_bb, b["pep_rt"].long(), chem_p, iterations=128, ca_sigma=0.5, frame_sigma=0.75, damping=0.01)
            pep_bb = torch.cat((proj[:, :, :4], torch.zeros_like(proj[:, :, 4:])), dim=2)

        pred_pep = build_from_chi(
            pep_bb, b["pep_rt"].long(), beams[:, :Lp, 0], chem_p,
            proline_pucker=pro_puck[:, :Lp], backbone_mode="preserve",
        )
        pred_mhc_c = build_from_chi(
            b["mhc_c_in"].float(), b["mhc_c_rt"].long(), beams[:, Lp:, 0], b["chem_mhc_c"].bool(),
            proline_pucker=pro_puck[:, Lp:], backbone_mode="preserve",
        )
        return {
            "pred_pep": pred_pep,
            "pred_mhc_c": pred_mhc_c,
            "pep_beams_sc": beams[:, :Lp],
            "pep_beam_lp": beam_lp[:, :Lp],
            "pep_chi1_logits36": chi1_logits_all[:, :Lp],
        }


@torch.no_grad()
def cmd_extract(a):
    device = torch.device(f"cuda:{a.gpu}")
    ens = EnsembleARSidechainRefiner(a.stage2_ckpts, device)
    cidx = ens.cidx

    ckm = torch.load(a.stage2_mhc_ckpt, map_location="cpu", weights_only=False)
    s2_mhc = JointSidechainRefiner(
        n_contact=len(cidx), d_model=256, n_blocks=4, n_heads=8,
        max_pep_bb_shift=ckm.get("max_bb_shift", 0.15), dropout=0.0,
    ).to(device)
    s2_mhc.load_state_dict(ckm["ema"], strict=True); s2_mhc.eval()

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
        mhc_out = s2_mhc(b)
        if getattr(a, "use_v2_bb_ref", False):
            p_ref = b["pep_a14_in"].clone()
            p_ref[:, :, :4, :] = mhc_out["pred_pep"][:, :, :4, :]
            b["pep_a14_in"] = p_ref
            b["mhc_c_in"] = mhc_out["pred_mhc_c"]
        s2_out = ens.predict_beams(b, beam_width=4, project_pep_bb=True)

        pep_s2 = s2_out["pred_pep"][0].cpu().numpy()
        pep_beams = s2_out["pep_beams_sc"][0].cpu().numpy()
        pep_beam_lp = s2_out["pep_beam_lp"][0].cpu().numpy()
        s2_c1_lg = s2_out["pep_chi1_logits36"][0].cpu().numpy()
        full_mhc = r["mhc_a14_in"].numpy().copy()
        full_mhc[cidx] = mhc_out["pred_mhc_c"][0].cpu().numpy()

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
            print(f"  [ens {a.split} {a.shard}/{a.num_shards}] {ci+1}/{len(my_rows)} ({(ci+1)/max(1e-3, time.time()-t0):.2f} rec/s)", flush=True)

    for h in hooks: h.remove()
    tmp = out_file.with_suffix(".tmp")
    torch.save({"split": a.split, "shard": a.shard, "contact_idx": cidx, "complexes": out_complexes}, tmp)
    os.replace(tmp, out_file)
    print(f"ENS_SHARD_DONE {out_file} n={len(out_complexes)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-cache-dir", type=Path, required=True)
    ap.add_argument("--stage2-ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--stage2-mhc-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--use-v2-bb-ref", action="store_true")
    cmd_extract(ap.parse_args())
