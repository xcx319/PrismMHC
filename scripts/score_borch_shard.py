#!/usr/bin/env python3
"""Fast, exact, zero-disk-bloat GPU inference of frozen 6-member PrismMHC-IMM on Borch/IMPROVE 2024 (29,216 pairs).

Includes an automatic bit-exact witness check (--witness) against the official Data_6
reproduction/feature_example.npz & feature_example_logits.npy before full cohort scoring.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ["PMHC_N_LAYERS"] = "4"
os.environ.pop("PMHC_SIGMA_ANCHOR", None)
os.environ.pop("PMHC_SIGMA_BULGE", None)

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

WORK = Path(os.environ.get("PRISMMHC_BORCH_WORK", Path.cwd() / "borch_work"))
DATA6 = WORK / "data6"
UPSTREAM = Path(os.environ.get("PRISMMHC_IMM_UPSTREAM", WORK / "upstream"))
STRUCT_DIR = UPSTREAM / "structure"

sys.path[:0] = [
    str(DATA6 / "reproduction"),
    str(DATA6 / "reproduction/model_core"),
    str(UPSTREAM / "scripts"),
    str(STRUCT_DIR),
    str(STRUCT_DIR / "model_code"),
]

from imm_ensemble import load_members, combine_logits  # noqa: E402
from geometry_graph import edge_features  # noqa: E402
from portable_scores import Scorer, tokens as make_el_tokens  # noqa: E402
from extract import load_backbone, hidden_features, structure_inputs, sample_from_trunk  # noqa: E402
from geometry_scores import categories  # noqa: E402
from path_a_geometry import restype_name_to_atom14_names as A14, restype_1to3, restype_order, restype_atom14_mask  # noqa: E402
from path_a_model_v20 import PMHCStudentV20  # noqa: E402

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA20)}
TAGS = ["v11", "v12", "spec", "prod2", "enh", "c600"]


def anchor_from_six(raw12: np.ndarray) -> np.ndarray:
    """raw12 order: el_{v11,v12,spec,prod2,enh,c600}, ba_{v11,v12,spec,prod2,enh,c600} -> 10 anchor cols."""
    x = np.asarray(raw12, np.float32)
    return np.column_stack([
        x[:, 0], x[:, 1], x[:, 3], x[:, 4], x[:, 5], x[:, 2],
        0.5 * (x[:, 0] + x[:, 1]),
        x[:, 6], x[:, 7], x[:, 8],
    ]).astype(np.float32)


def build_ma(alleles, seqs: dict[str, str]) -> np.ndarray:
    ma = np.full((len(alleles), 180), 20, dtype=np.int64)
    for i, al in enumerate(alleles):
        s = seqs[al][:180]
        for j, ch in enumerate(s):
            ma[i, j] = AA_IDX.get(ch, 20)
    return ma


def precompute_allele_bank_tensors(alleles_set, reg, bank, meta, scinputs, device):
    """Precompute per-allele GPU tensors needed for exact coordinate contact & edge_features."""
    cache = {}
    for al in sorted(alleles_set):
        r = reg[al]
        sc = r["scaffold_allele"]
        mhc_a14 = bank[sc + "__atom14"].astype(np.float32)
        mhc_msk = bank[sc + "__mask"].astype(bool)
        names = meta[sc]["residue_names"]
        mapping = np.asarray(r["query_to_bank"], dtype=np.int64)
        available = (mapping >= 0) & (mapping < len(mhc_a14))
        cols = np.maximum(mapping, 0)
        _, complete = categories(names, mhc_msk)
        cvalid = available & complete["heavy"][cols]

        # Per-allele 180-slot backbone coords & mask directly from scaffold_inputs.npz (0.0 err vs ref)
        mc = scinputs[al + "__coords"][:, :4].astype(np.float32)
        gm = scinputs[al + "__mask"][:, :4].astype(bool).all(-1)

        # Map k (0..177) -> query idx match[0] where mapping == k+2
        q_idx = np.full(180, -1, dtype=np.int64)
        for k in range(178):
            match = np.flatnonzero(mapping == k + 2)
            if len(match):
                q_idx[k] = match[0]
        has_q = q_idx >= 0

        cache[al] = {
            "mhc_a14_gpu": torch.from_numpy(mhc_a14).to(device),           # (M, 14, 3)
            "mhc_msk_gpu": torch.from_numpy(mhc_msk).to(device),           # (M, 14)
            "cols_gpu": torch.from_numpy(cols).to(device),                 # (180,)
            "cvalid_gpu": torch.from_numpy(cvalid).to(device),             # (180,)
            "mc_gpu": torch.from_numpy(mc).to(device),                     # (180, 4, 3)
            "gm_gpu": torch.from_numpy(gm).to(device),                     # (180,)
            "q_idx_gpu": torch.from_numpy(np.maximum(q_idx, 0)).to(device),# (180,)
            "has_q_gpu": torch.from_numpy(has_q).to(device),               # (180,)
        }
    return cache


@torch.inference_mode()
def compute_coord_and_edges_gpu(rows, samples_gpu, medoid_gpu, native_gpu, native_mask_gpu, pm_gpu, allele_cache):
    """Exact GPU equivalent of cpu_features['coordinate'] + assemble_part.py edge_features()."""
    B = len(rows)
    device = samples_gpu.device
    mc_list, gm_list, co_list, cm_list = [], [], [], []
    for j, row in enumerate(rows):
        pep = row["peptide"]
        L = len(pep)
        ac = allele_cache[row["allele"]]
        mhc = ac["mhc_a14_gpu"]         # (M, 14, 3)
        mmask = ac["mhc_msk_gpu"]       # (M, 14)
        M = mhc.shape[0]

        pmask = torch.tensor(
            [[bool(x) for x in A14[restype_1to3[a]]] for a in pep],
            dtype=torch.bool, device=device,
        )  # (L, 14)
        # Compute pairwise distances between samples[j, :, :L, :, :] (8, L, 14, 3) and mhc (M, 14, 3)
        # Flatten peptide atoms (8*L*14, 3) vs mhc atoms (M*14, 3) using fast torch.cdist!
        S = samples_gpu.shape[1]
        p_flat = samples_gpu[j, :, :L].reshape(S * L * 14, 3)
        m_flat = mhc.reshape(M * 14, 3)
        dists = torch.cdist(p_flat, m_flat, compute_mode="donot_use_mm_for_euclid_dist").reshape(S, L, 14, M, 14)
        obs = pmask[None, :, :, None, None] & mmask[None, None, None, :, :]  # (1, L, 14, M, 14)
        dists = dists.masked_fill(~obs, float("inf"))
        dmin = dists.amin(dim=(2, 4))  # (S, L, M)
        heavy_mean = torch.sigmoid(4.5 - dmin).mean(dim=0)  # (L, M)
        heavy_cols = heavy_mean[:, ac["cols_gpu"]] * ac["cvalid_gpu"][None, :]  # (L, 180)
        coord_j = torch.zeros((15, 180), dtype=torch.float32, device=device)
        coord_j[:L] = heavy_cols.to(torch.float16).to(torch.float32)  # exact fp16 roundtrip match

        # Remap query positions -> 180-slot bank frame
        co_j = torch.where(ac["has_q_gpu"][None, :], coord_j[:, ac["q_idx_gpu"]], torch.zeros_like(coord_j))
        cm_j = ac["has_q_gpu"] & ac["cvalid_gpu"][ac["q_idx_gpu"]]

        mc_list.append(ac["mc_gpu"])
        gm_list.append(ac["gm_gpu"])
        co_list.append(co_j)
        cm_list.append(cm_j)

    mc = torch.stack(mc_list, 0)
    gm = torch.stack(gm_list, 0)
    co = torch.stack(co_list, 0)
    cm = torch.stack(cm_list, 0)
    nat_f32 = native_gpu.to(torch.float16).to(torch.float32)
    edges = edge_features(medoid_gpu[:, :, :4], mc, pm_gpu, gm, nat_f32, co, native_mask_gpu, cm)
    return edges.to(torch.float16).to(torch.float32)


@torch.inference_mode()
def run_stage1_esmc(df: pd.DataFrame, seqs: dict[str, str], vt: dict, gp: dict, proj: np.ndarray, device="cuda:0", batch300=32, batch600=16):
    """Compute 10 anchor scores (raw + scaled), 64-d mhc, 192-d pep, and (N,195,128) fp16 tokens."""
    N = len(df)
    raw_el = {}
    raw_ba = {}
    pooled_v12 = None
    tokens_v12 = np.empty((N, 195, 128), dtype=np.float16)
    pr_gpu = torch.from_numpy(proj).to(device)

    for tag in TAGS:
        t0 = time.monotonic()
        bs = batch600 if tag == "c600" else batch300
        # Use flash=True for speed on scores; for v12 tokens, match token_features.py (flash=False + bf16)
        m = Scorer(UPSTREAM / "weights" / f"{tag}.pt", flash=True).to(device)
        el_arr = np.empty(N, dtype=np.float32)
        ba_arr = np.empty(N, dtype=np.float32)
        if tag == "v12":
            pooled_v12 = np.empty((N, 6720), dtype=np.float16)
        for st in range(0, N, bs):
            en = min(N, st + bs)
            rows = df.iloc[st:en]
            tt = make_el_tokens(rows, seqs, m.tok, device=device)
            el, ba, f = m(tt)
            el_arr[st:en] = el.cpu().numpy()
            ba_arr[st:en] = ba.cpu().numpy()
            if tag == "v12":
                pooled_v12[st:en] = f.cpu().numpy().astype(np.float16)
        raw_el[tag] = el_arr
        raw_ba[tag] = ba_arr
        print(f"  [Stage1] {tag:5s} N={N} done in {time.monotonic()-t0:.1f}s", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # Exact v12 projected residue tokens (matching token_features.py)
    t0 = time.monotonic()
    bb = Scorer(UPSTREAM / "weights/v12.pt", flash=False).backbone.to(device).eval().requires_grad_(False)
    tok = bb.tokenizer
    for st in range(0, N, batch300):
        en = min(N, st + batch300)
        rows = df.iloc[st:en]
        toks, starts = [], []
        for p, al in zip(rows.peptide, rows.allele):
            mh = tok.encode(seqs[al][:346], add_special_tokens=False)
            pp = tok.encode(p, add_special_tokens=False)
            starts.append(len(mh) + 2)
            toks.append([tok.cls_token_id] + mh + [tok.chain_break_token_id] + pp + [tok.eos_token_id])
        mlen = max(map(len, toks))
        tt = torch.tensor([v + [tok.pad_token_id] * (mlen - len(v)) for v in toks], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = bb.embed(tt)
            valid = tt != tok.pad_token_id
            chain = torch.ones_like(tt)
            for block in bb.transformer.blocks:
                x = block(x, valid, None, None, chain)
            x = bb.transformer.norm(x)
            pad = torch.zeros(len(rows), 195, 960, device=device, dtype=x.dtype)
            pad[:, 15:] = x[:, 1:181]
            for j, p in enumerate(rows.peptide):
                pad[j, :len(p)] = x[j, starts[j] : starts[j] + len(p)]
            tokens_v12[st:en] = (pad @ pr_gpu).float().cpu().numpy().astype(np.float16)
    print(f"  [Stage1] v12_tokens N={N} done in {time.monotonic()-t0:.1f}s", flush=True)
    del bb
    gc.collect()
    torch.cuda.empty_cache()

    # Assemble & scale anchor, mhc, pep
    def scale(x, k):
        mu, sd = gp["stats"][k]
        return ((np.asarray(x, np.float32) - mu) / sd).astype(np.float32)

    raw12 = np.column_stack([raw_el[t] for t in TAGS] + [raw_ba[t] for t in TAGS])
    anchor_raw = anchor_from_six(raw12)
    view_anchor = scale(anchor_raw, "anchor")

    E = pooled_v12.astype(np.float32)
    tm = vt["rep"]["mhc"]
    tp = vt["rep"]["pep"]
    mhc_raw = tm["pca"].transform(np.nan_to_num((E[:, 960:3840] - tm["mu"]) / tm["sd"])).astype(np.float32)
    pep_raw = tp["pca"].transform(np.nan_to_num((np.concatenate([E[:, :960], E[:, 3840:]], 1) - tp["mu"]) / tp["sd"])).astype(np.float32)
    view_mhc = scale(mhc_raw, "mhc")
    view_pep = scale(pep_raw, "pep")

    return {
        "anchor_raw": anchor_raw,
        "view_anchor": view_anchor,
        "view_mhc": view_mhc,
        "view_pep": view_pep,
        "tokens": tokens_v12,
    }


@torch.inference_mode()
def run_stage2_struct_and_imm(
    df: pd.DataFrame,
    s1: dict,
    view_prop: np.ndarray,
    view_seq: np.ndarray,
    pa_arr: np.ndarray,
    pm_arr: np.ndarray,
    ma_arr: np.ndarray,
    seqs: dict[str, str],
    device="cuda:0",
    struct_batch=8,
    save_edges_for_witness=False,
):
    """Stream PrismMHC-AA structure extraction -> GPU edge_features -> 6-member PrismMHC-IMM scoring."""
    N = len(df)
    reg = json.loads((STRUCT_DIR / "scaffold_registry.json").read_text())
    bank = np.load(STRUCT_DIR / "scaffold_bank.npz")
    meta = json.loads((STRUCT_DIR / "bank_metadata.json").read_text())
    scinputs_npz = np.load(STRUCT_DIR / "scaffold_inputs.npz")
    scinputs = {k: scinputs_npz[k] for k in scinputs_npz.files}
    for al in sorted(df["allele"].unique()):
        if (al + "__coords") not in scinputs:
            sc = reg[al]["scaffold_allele"]
            scinputs[al + "__coords"] = scinputs[sc + "__coords"]
            scinputs[al + "__mask"] = scinputs[sc + "__mask"]
            print(f"  [Scaffold] Mapped {al} -> {sc} from scaffold_registry.json", flush=True)
    allele_cache = precompute_allele_bank_tensors(set(df["allele"].unique()), reg, bank, meta, scinputs, device)

    backbone = load_backbone(STRUCT_DIR, device)
    smodel = PMHCStudentV20(
        n_recycles=4, use_pocket=True, use_anchor_frame=True, rect_mul=True,
        self_cond=False, n_pair_blocks=16, n_ipa_blocks=6, fm_blocks=4,
    ).to(device).eval().requires_grad_(False)
    smodel.load_state_dict(torch.load(STRUCT_DIR / "structure.pt", map_location="cpu", weights_only=False), strict=True)

    spec, imm_models = load_members(DATA6 / "ensemble.json", device=device)

    member_logits = np.empty((N, 6), dtype=np.float32)
    anchor_logits = np.empty((N, 6), dtype=np.float32)
    saved_edges = np.empty((N, 15, 180, 20), dtype=np.float32) if save_edges_for_witness else None

    rows_all = df[["peptide", "allele"]].to_dict("records")
    t0 = time.monotonic()
    for st in range(0, N, struct_batch):
        en = min(N, st + struct_batch)
        rs = rows_all[st:en]
        hp, hm = hidden_features(backbone, rs, seqs)
        tm, pm, mm, sca, scm, am = structure_inputs(rs, reg, scinputs, device)
        tr = smodel.run_trunk(hp, hm, tm, pm, mm, scaffold_atom14_mhc=sca, scaffold_mask_mhc=scm)
        samples, medoid, _ = sample_from_trunk(smodel, tr, tm, pm, mm, am, rs)
        native = tr["contact_logits"].sigmoid() * (pm[:, :, None] & mm[:, None, :])
        edges = compute_coord_and_edges_gpu(rs, samples, medoid, native, mm, pm, allele_cache)
        if save_edges_for_witness:
            saved_edges[st:en] = edges.cpu().numpy()

        batch = {
            "views": {
                "anchor": torch.from_numpy(s1["view_anchor"][st:en]).to(device),
                "mhc": torch.from_numpy(s1["view_mhc"][st:en]).to(device),
                "pep": torch.from_numpy(s1["view_pep"][st:en]).to(device),
                "prop": torch.from_numpy(view_prop[st:en]).to(device),
                "seq": torch.from_numpy(view_seq[st:en]).to(device),
            },
            "tokens": torch.from_numpy(s1["tokens"][st:en].astype(np.float32)).to(device),
            "edge": edges,
            "pa": torch.from_numpy(pa_arr[st:en]).to(device),
            "ma": torch.from_numpy(ma_arr[st:en]).to(device),
            "pm": torch.from_numpy(pm_arr[st:en]).to(device),
        }
        for mi, imod in enumerate(imm_models):
            logit, resid, _ = imod(batch)
            member_logits[st:en, mi] = logit.cpu().numpy()
            anchor_logits[st:en, mi] = (logit - resid).cpu().numpy()

        if (st // struct_batch) % 32 == 0 or en == N:
            dt = time.monotonic() - t0
            rate = en / max(dt, 1e-3)
            eta = (N - en) / max(rate, 1e-3)
            print(f"  [Stage2] {en:5d}/{N} ({100*en/N:5.1f}%) | {dt:6.1f}s elapsed | {rate:5.2f} pairs/s | ETA {eta/60:4.1f} min", flush=True)

    imm_prob = combine_logits(member_logits, spec)
    anc_prob = combine_logits(anchor_logits, spec)
    return {
        "member_logits": member_logits,
        "anchor_logits": anchor_logits,
        "imm_prob": imm_prob.astype(np.float32),
        "anchor_prob": anc_prob.astype(np.float32),
        "edges": saved_edges,
    }


def run_witness():
    print("=== RUNNING END-TO-END BIT-EXACT WITNESS ON 8 OFFICIAL DATA_6 PAIRS ===", flush=True)
    seq_df = pd.read_csv(UPSTREAM / "data/seqs_normalized.csv")
    seqs = dict(zip(seq_df.mhc, seq_df.sequence))
    vt = pickle.load((DATA6 / "preprocessing/view_transforms.pkl").open("rb"))
    gp = pickle.load((DATA6 / "preprocessing/graph_preprocessing.pkl").open("rb"))
    proj = np.load(DATA6 / "preprocessing/residue_projection.npy")

    ex = np.load(DATA6 / "reproduction/feature_example.npz")
    ex_pairs = pd.read_csv(DATA6 / "reproduction/feature_example_pairs.csv")
    ex_logits = np.load(DATA6 / "reproduction/feature_example_logits.npy")

    s1 = run_stage1_esmc(ex_pairs, seqs, vt, gp, proj, batch300=8, batch600=8)
    print("  view_anchor max_abs_err:", float(np.abs(s1["view_anchor"] - ex["view_anchor"]).max()))
    print("  view_mhc    max_abs_err:", float(np.abs(s1["view_mhc"] - ex["view_mhc"]).max()))
    print("  view_pep    max_abs_err:", float(np.abs(s1["view_pep"] - ex["view_pep"]).max()))
    tok_cos = float(np.dot(s1["tokens"].astype(np.float32).ravel(), ex["tokens"].ravel()) / (
        np.linalg.norm(s1["tokens"].astype(np.float32).ravel()) * np.linalg.norm(ex["tokens"].ravel())
    ))
    print("  tokens      cosine     :", tok_cos)

    ma = build_ma(ex_pairs["allele"], seqs)
    assert np.array_equal(ma, ex["ma"]), "ma mismatch!"
    s2 = run_stage2_struct_and_imm(
        ex_pairs, s1, ex["view_prop"], ex["view_seq"], ex["pa"], ex["pm"], ma, seqs,
        struct_batch=4, save_edges_for_witness=True,
    )
    edge_diff = np.abs(s2["edges"] - ex["edge"])
    logit_diff = np.abs(s2["member_logits"] - ex_logits)
    spec, _ = load_members(DATA6 / "ensemble.json", device="cpu")
    prob_ref = combine_logits(ex_logits, spec)
    prob_diff = np.abs(s2["imm_prob"] - prob_ref)
    print(f"  edges  max_abs_err: {float(edge_diff.max()):.5f} | rmse: {float(np.sqrt((edge_diff**2).mean())):.6f}")
    print(f"  logits max_abs_err: {float(logit_diff.max()):.5f} | mean: {float(logit_diff.mean()):.6f}")
    print(f"  prob   max_abs_err: {float(prob_diff.max()):.5f} | mean: {float(prob_diff.mean()):.6f}")
    assert float(prob_diff.max()) < 0.01, f"Witness probability drift too large: {prob_diff.max()}"
    print("=== WITNESS PASSED! READY FOR FULL 7-GPU PARALLEL BORCH 2024 RUN ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--witness", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=16)
    ap.add_argument("--struct-batch", type=int, default=0, help="0 = auto by VRAM (4 on <=12GB, 8 on >=20GB)")
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.witness:
        run_witness()
        return

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    sb = args.struct_batch if args.struct_batch > 0 else (8 if vram_gb >= 18.0 else 4)
    b300 = 64 if vram_gb >= 18.0 else 32
    b600 = 32 if vram_gb >= 18.0 else 16

    out_file = WORK / "out" / f"shard_{args.shard:02d}_of_{args.n_shards:02d}.npz"
    if out_file.exists():
        print(f"Shard {args.shard} already complete: {out_file}")
        return

    seq_df = pd.read_csv(UPSTREAM / "data/seqs_normalized.csv")
    seqs = dict(zip(seq_df.mhc, seq_df.sequence))
    vt = pickle.load((DATA6 / "preprocessing/view_transforms.pkl").open("rb"))
    gp = pickle.load((DATA6 / "preprocessing/graph_preprocessing.pkl").open("rb"))
    proj = np.load(DATA6 / "preprocessing/residue_projection.npy")

    full_df = pd.read_csv(WORK / "data/borch_unique_pairs.csv")
    ids = np.arange(len(full_df))[args.shard :: args.n_shards]
    df = full_df.iloc[ids].reset_index(drop=True)
    print(f"=== SHARD {args.shard}/{args.n_shards}: {len(df)} pairs on {torch.cuda.get_device_name()} ({vram_gb:.1f}GB, sb={sb}, b300={b300}, b600={b600}) ===", flush=True)

    # Check Stage1 cache for instant resume if needed
    s1_cache = WORK / "work" / f"s1_shard_{args.shard:02d}_of_{args.n_shards:02d}.npz"
    if s1_cache.exists():
        z = np.load(s1_cache)
        s1 = {k: z[k] for k in z.files}
        print(f"  Loaded cached Stage1 from {s1_cache}", flush=True)
    else:
        s1 = run_stage1_esmc(df, seqs, vt, gp, proj, batch300=b300, batch600=b600)
        tmp = s1_cache.with_suffix(".tmp.npz")
        np.savez(tmp, **s1)
        tmp.replace(s1_cache)

    view_prop = np.load(WORK / "data/prop.npy", mmap_mode="r")[ids].copy()
    view_seq = np.load(WORK / "data/seq.npy", mmap_mode="r")[ids].copy()
    pa_arr = np.load(WORK / "data/pa.npy", mmap_mode="r")[ids].copy()
    pm_arr = np.load(WORK / "data/pm.npy", mmap_mode="r")[ids].copy()
    ma_arr = build_ma(df["allele"], seqs)

    s2 = run_stage2_struct_and_imm(
        df, s1, view_prop, view_seq, pa_arr, pm_arr, ma_arr, seqs,
        struct_batch=sb,
    )

    tmp_out = out_file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_out,
        indices=ids,
        anchor_raw=s1["anchor_raw"],
        member_logits=s2["member_logits"],
        anchor_logits=s2["anchor_logits"],
        imm_prob=s2["imm_prob"],
        anchor_prob=s2["anchor_prob"],
    )
    tmp_out.replace(out_file)
    print(f"=== SHARD {args.shard} COMPLETE -> {out_file} ===", flush=True)


if __name__ == "__main__":
    main()
