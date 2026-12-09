"""Stage 2 v2: 2-Fold OOF + Full JointSidechainRefiner with exact S250 32-step GeometryLayer.

Key upgrades over Stage 2 v1:
1. Exact S250 tight GeometryLayer (iterations=32, ca_sigma=0.05, atom_sigma=0.75, torsion_sigma_deg=1.0)
   with NO heuristic Cartesian sidechain push -> eliminates pep_bb/sc drift completely.
2. Tighter max_pep_bb_shift=0.15 + explicit N/CA/C/O backbone L2 supervision -> improves pep_ca & pep_bb.
3. Native --fold {all,0,1} peptide-grouped 2-fold OOF training so Stage 3 trains on 100% true out-of-sample
   Stage 2 error distributions (eliminating Stage 2 in-sample optimism and Stage 3 over-editing!).
"""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "inherited_code"))
sys.path.insert(0, str(CODE_DIR / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stage2_joint import (
    JointSidechainRefiner,
    symmetry_aware_atom_rmsd,
    chi_torsion_losses,
    interface_clash_and_dist_loss,
    _collate_cache,
    _load_shards,
    _eval_val_stage2,
    N_BINS,
    _RESTYPE_1,
)
from dataset_a2 import LockedTestA2Dataset
from eval_a2_full import score_predictions
from path_a_geometry import restype_atom14_mask
from prismmhc.structure.integrated_geometry import GeometryLayer, GeometryConfig


def peptide_fold(peptide: str) -> int:
    """Deterministic peptide-level 2-fold split so identical peptides never cross folds."""
    return int(hashlib.md5(peptide.encode("utf-8")).hexdigest()[:8], 16) % 2


_GEOM_CACHE = {}


def apply_s250_geometry_polish(pred_pep_np, pred_mhc_np, pep_rt_np, pep_len, device="cuda:0"):
    """Exact S250 32-step damped Gauss-Newton GeometryLayer (ca_sigma=0.05, torsion_sigma_deg=1.0)."""
    L = int(pep_len)
    seq = "".join(_RESTYPE_1[int(r)] for r in pep_rt_np[:L])
    chem_p = restype_atom14_mask[pep_rt_np[:L]].astype(bool)
    key = str(device)
    if key not in _GEOM_CACHE:
        _GEOM_CACHE[key] = GeometryLayer(GeometryConfig(
            iterations=32, damping=0.1, max_atom_step=0.20,
            ca_sigma=0.05, atom_sigma=0.75, plane_sigma=0.05,
            clash_overlap=0.30, clash_sigma=0.05,
            chirality_min_volume=0.50, chirality_weight=100.0,
            torsion_sigma_deg=1.0, omega_sigma=0.10,
        ))
    geom_layer = _GEOM_CACHE[key]
    p_t = torch.from_numpy(pred_pep_np[:L].copy()).to(device=device, dtype=torch.float32)
    m_t = torch.from_numpy(chem_p).to(device=device, dtype=torch.bool)
    p_proj = geom_layer(p_t, m_t, seq, return_diagnostics=False)
    out_pep = pred_pep_np.copy()
    out_pep[:L] = p_proj.cpu().numpy()
    return out_pep, pred_mhc_np


def cmd_train(a):
    device = torch.device(f"cuda:{a.gpu}")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)

    train_rows_all, cidx = _load_shards(a.cache_dir, "train")
    val_rows, _ = _load_shards(a.cache_dir, "val")

    if a.fold == "all":
        train_rows = train_rows_all
    else:
        held = int(a.fold)
        # fold=0 trains on peptide_fold != 0 (heldout fold 0), fold=1 trains on peptide_fold != 1
        train_rows = [r for r in train_rows_all if peptide_fold(r["peptide"]) != held]

    crys_rows = [r for r in train_rows if r["kind"] == "crystal"]
    boltz_rows = [r for r in train_rows if r["kind"] != "crystal"]
    print(f"Stage 2 v2 [fold={a.fold}] train: crystal={len(crys_rows)}, boltz_fullsc={len(boltz_rows)} | val={len(val_rows)}", flush=True)

    c_bkt = collections.defaultdict(list)
    for r in crys_rows:
        c_bkt[min(max(len(r["peptide"]), 8), 13)].append(r)
    b_bkt = collections.defaultdict(list)
    for r in boltz_rows:
        b_bkt[min(max(len(r["peptide"]), 8), 13)].append(r)

    len_w = {8: 0.12, 9: 0.36, 10: 0.18, 11: 0.17, 12: 0.14, 13: 0.03}
    def sample_bkt(bkt, n, rng):
        ks = [k for k in sorted(bkt.keys()) if len(bkt[k]) > 0]
        ps = np.array([len_w.get(k, 0.02) for k in ks], dtype=np.float64)
        ps /= ps.sum()
        chosen = rng.choice(ks, size=n, p=ps)
        return [bkt[int(L)][rng.integers(len(bkt[int(L)]))] for L in chosen]

    model = JointSidechainRefiner(
        n_contact=len(cidx), d_model=256, n_blocks=4, n_heads=8,
        max_pep_bb_shift=a.max_bb_shift, dropout=a.dropout,
    ).to(device)
    print(f"JointSidechainRefiner v2 params: {sum(p.numel() for p in model.parameters()):,} (max_bb_shift={a.max_bb_shift}, dropout={a.dropout})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02, betas=(0.9, 0.95))
    ema = {k: (v.detach().float().clone() if torch.is_floating_point(v) else v.detach().clone()) for k, v in model.state_dict().items()}
    a.run_dir.mkdir(parents=True, exist_ok=True)

    val0 = _eval_val_stage2(model, val_rows, device)
    print(f"VAL [fold={a.fold}] step=0 {json.dumps(val0)}", flush=True)
    best_score = 1e9
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    for step in range(1, a.steps + 1):
        # 50/50 crystal & full-all-atom Boltz batch (8 crystals + 8 full-sc Boltz)
        batch_rows = sample_bkt(c_bkt, 8, rng) + sample_bkt(b_bkt, 8, rng)
        b = _collate_cache(batch_rows, device)

        if step < 200:
            lr = a.lr * step / 200.0
        else:
            prog = (step - 200) / max(1, a.steps - 200)
            lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        out = model(b)
        sw = torch.where(b["is_crystal"], 2.5, b["quality"].clamp(0.5, 1.0))

        # 1. Symmetry-aware all-atom RMSD + explicit N/CA/C/O backbone RMSD guard
        rmsd_p = symmetry_aware_atom_rmsd(out["pred_pep"], b["target_pep"], b["obs_pep"], b["pep_rt"])
        rmsd_m = symmetry_aware_atom_rmsd(out["pred_mhc_c"], b["target_mhc_c"], b["obs_mhc_c"], b["mhc_c_rt"])
        bb_obs = b["obs_pep"][:, :, :4].float()
        bb_sq = ((out["pred_pep"][:, :, :4] - b["target_pep"][:, :, :4]).square().sum(-1) * bb_obs).sum((1, 2))
        rmsd_bb = torch.sqrt(bb_sq / bb_obs.sum((1, 2)).clamp_min(1.0) + 1e-6)
        l_rmsd_p = (rmsd_p * sw).sum() / sw.sum()
        l_rmsd_m = (rmsd_m * sw).sum() / sw.sum()
        l_bb = (rmsd_bb * sw).sum() / sw.sum()

        # 2. Chi1..4 continuous + 72-bin CE losses
        l_chi_p, l_ce_p = chi_torsion_losses(out["pep_chi_sc"], out["pep_chi_logits"], b["target_pep"], b["obs_pep"], b["pep_rt"])
        l_chi_m, l_ce_m = chi_torsion_losses(out["mhc_chi_sc"], out["mhc_chi_logits"], b["target_mhc_c"], b["obs_mhc_c"], b["mhc_c_rt"])

        # 3. Interface <5.5A distance & steric clash hinge
        l_idist, l_clash = interface_clash_and_dist_loss(
            out["pred_pep"], out["pred_mhc_c"], b["target_pep"], b["target_mhc_c"],
            b["obs_pep"], b["obs_mhc_c"], b["chem_pep"], b["chem_mhc_c"], b["pep_rt"], b["mhc_c_rt"],
        )

        # 4. Tighter backbone-shift regularization so Stage 2 never inflates pep_bb
        l_bb_reg = out["pep_bb_delta"].square().mean()

        loss = (
            1.10 * l_rmsd_p + 0.50 * l_bb + 0.75 * l_rmsd_m
            + 0.45 * l_chi_p + 0.35 * l_chi_m
            + 0.12 * l_ce_p + 0.10 * l_ce_m
            + 0.40 * l_idist + 0.85 * l_clash + 0.25 * l_bb_reg
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite Stage 2 v2 loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            for k, v in model.state_dict().items():
                if torch.is_floating_point(v):
                    ema[k].mul_(0.995).add_(v.detach().float(), alpha=0.005)
                else:
                    ema[k].copy_(v)

        if step % 200 == 0 or step == a.steps:
            print(json.dumps({
                "fold": a.fold, "step": step, "lr": round(lr, 7), "loss": round(float(loss.item()), 4),
                "rmsd_p": round(float(l_rmsd_p.item()), 4), "bb": round(float(l_bb.item()), 4),
                "rmsd_m": round(float(l_rmsd_m.item()), 4), "clash": round(float(l_clash.item()), 4),
                "elapsed_s": round(time.time() - t0, 1),
            }), flush=True)

        if step % a.val_every == 0 or step == a.steps:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema, strict=True)
            val = _eval_val_stage2(model, val_rows, device)
            model.load_state_dict(backup, strict=True)
            c = val["crystal"]
            bv = val.get("boltz", c)
            score = (
                c["pep_heavy_mean"] + 0.40 * c["pep_heavy_med"] + 0.50 * c["mhc_sc_mean"]
                - 0.30 * c["pep_chi1"] - 0.25 * c["mhc_chi1"]
                + 0.25 * (bv["pep_heavy_mean"] + 0.50 * bv["mhc_sc_mean"])
            )
            print(f"VAL [fold={a.fold}] step={step} score={score:.4f} (best={best_score:.4f}) {json.dumps(val)}", flush=True)
            if score < best_score:
                best_score = score
                torch.save({
                    "ema": {k: v.cpu() for k, v in ema.items()},
                    "step": step, "fold": a.fold, "contact_idx": cidx,
                    "max_bb_shift": a.max_bb_shift, "val": val,
                }, a.run_dir / "best_stage2.pt")

    (a.run_dir / "COMPLETE.json").write_text(json.dumps({
        "fold": a.fold, "steps": a.steps, "best_val_score": best_score, "elapsed_s": round(time.time() - t0, 1)
    }, indent=2))
    print(f"STAGE2_V2_DONE [fold={a.fold}] best_score={best_score:.4f} elapsed={time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def cmd_eval(a):
    device = torch.device(f"cuda:{a.gpu}")
    ck = torch.load(a.stage2_ckpt, map_location="cpu", weights_only=False)
    cidx = list(ck["contact_idx"])
    max_bb = float(ck.get("max_bb_shift", 0.15))
    model = JointSidechainRefiner(
        n_contact=len(cidx), d_model=256, n_blocks=4, n_heads=8,
        max_pep_bb_shift=max_bb, dropout=0.0,
    ).to(device)
    model.load_state_dict(ck["ema"], strict=True)
    model.eval()

    a.outdir.mkdir(parents=True, exist_ok=True)
    test_rows, _ = _load_shards(a.cache_dir, "test")
    ds = LockedTestA2Dataset(a.gpfs_root)
    N = len(ds.records)
    pred_pep_geo = np.zeros((N, 15, 14, 3), dtype=np.float32)
    pred_mhc_geo = np.zeros((N, 180, 14, 3), dtype=np.float32)

    for s in range(0, len(test_rows), 8):
        chunk = test_rows[s:s + 8]
        b = _collate_cache(chunk, device)
        out = model(b)
        pp = out["pred_pep"].cpu().numpy()
        pm_c = out["pred_mhc_c"].cpu().numpy()
        for k, r in enumerate(chunk):
            idx = r["idx"]
            full_mhc = r["mhc_a14_in"].numpy().copy()
            full_mhc[cidx] = pm_c[k]
            p_g, m_g = apply_s250_geometry_polish(pp[k], full_mhc, r["pep_rt"].numpy(), len(r["peptide"]), device=device)
            pred_pep_geo[idx] = p_g
            pred_mhc_geo[idx] = m_g

    ret65_path = a.gpfs_root / "code/retained65_pdbs.json"
    retained65 = set(json.loads(ret65_path.read_text())) if ret65_path.exists() else None
    rows_geo, rep_geo = score_predictions(ds, pred_pep_geo, pred_mhc_geo, np.asarray(cidx), retained65)
    (a.outdir / "summary_full.json").write_text(json.dumps(rep_geo, indent=2))
    (a.outdir / "per_complex_full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_geo))
    np.savez_compressed(a.outdir / "predictions.npz", pep_atom14=pred_pep_geo, mhc_atom14=pred_mhc_geo)
    print("STAGE2_V2_EVAL_GEO " + json.dumps(rep_geo, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("train")
    p1.add_argument("--cache-dir", type=Path, required=True)
    p1.add_argument("--run-dir", type=Path, required=True)
    p1.add_argument("--fold", choices=["all", "0", "1"], default="all")
    p1.add_argument("--steps", type=int, default=4000)
    p1.add_argument("--val-every", type=int, default=400)
    p1.add_argument("--lr", type=float, default=3e-4)
    p1.add_argument("--min-lr", type=float, default=1e-5)
    p1.add_argument("--max-bb-shift", type=float, default=0.15)
    p1.add_argument("--dropout", type=float, default=0.15)
    p1.add_argument("--gpu", type=int, default=0)
    p1.add_argument("--seed", type=int, default=2031)

    p2 = sub.add_parser("eval")
    p2.add_argument("--gpfs-root", type=Path, default=Path.home() / "gpfs/prismmhc_a2_joint")
    p2.add_argument("--cache-dir", type=Path, required=True)
    p2.add_argument("--stage2-ckpt", type=Path, required=True)
    p2.add_argument("--outdir", type=Path, required=True)
    p2.add_argument("--gpu", type=int, default=0)

    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a)
    else:
        cmd_eval(a)


if __name__ == "__main__":
    main()
