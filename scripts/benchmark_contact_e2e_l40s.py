#!/usr/bin/env python3
"""End-to-end NVIDIA L40S timing & numerical-replay benchmark for PrismMHC-Contact.

Measures COMPLETE sequence-to-6-channel chemical interaction fingerprint latency
and high-throughput atlas batch throughput — INCLUDING:
  - raw (peptide, allele) tokenization (pad346)
  - online forward pass & explicit cross-attention extraction through ALL 11 frozen
    PLM backbones (1 pretrained ESM-C-300M + 4 adapted ESM-C-300M +
    4 adapted ESM-C-600M + 2 adapted ESM2-35M)
  - per-backbone standardization & exact 62-dim sequence_views construction
  - GPU forward pass through ALL 30 ContactFusion decoder heads (10 backbones x 3 seeds)
    + seed averaging + ensemble weighting -> 6-channel probability output on CPU

ZERO cached attention, ZERO precomputed features, ZERO 3D folding, ZERO geometry, ZERO MSA.
Verifies exact numerical replay & 6-channel AP on all 109 primary crystal structures (83/84 queries)
against frozen Data_4/contact/typed_predictions.npz in both FP32 (TF32-off) and BF16.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

REPO = Path(os.environ.get("PRISMMHC_REPO_ROOT", Path(__file__).resolve().parents[1]))
WORK = Path(os.environ.get("PRISMMHC_CONTACT_BENCH_DIR", Path.cwd() / "contact_e2e_bench"))
RELEASE = WORK / "assets/release"
CKPTS = WORK / "assets/checkpoints"
REF = WORK / "assets/ref"
OUT = WORK / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RELEASE))
from pmhcuni.contact_fusion_decoder import sequence_views  # noqa: E402
from reference_model import ContactFusion  # noqa: E402

BACKBONE_ORDER = [
    "v11", "v12", "prod_esmc300", "esmc_spec",
    "esmc600_140k", "a10k", "b100k", "c50k",
    "prod_esm2_35m", "esm2_spec",
]
HLA34_MATURE = np.array([
    7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81, 84,
    95, 97, 99, 114, 116, 118, 143, 147, 150, 152, 156, 158, 159, 163, 167, 171,
], dtype=np.int64)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_all_models(device: torch.device, dtype: torch.dtype):
    """Load pretrained ESMC-300M + all 10 adapted backbones + 30 ContactFusion heads + norm tensors."""
    from esm.models.esmc import ESMC
    from esm.pretrained import ESMC_300M_202412, data_root
    from esm.tokenization import EsmSequenceTokenizer
    from transformers import EsmConfig, EsmModel

    t0 = time.perf_counter()
    spec = json.loads((RELEASE / "release.json").read_text())
    assert spec["label_version"] == "prolif_2.2.2_his_stable_20260923"

    # 1. Pretrained official ESM-C-300M
    w_pre = data_root("esmc-300") / "data/weights/esmc_300m_2024_12_v0.pth"
    assert sha256(w_pre) == "323dff9fbf3fef297a74f4f18b6528e6f2e599b0bcf72b6927516804015becea"
    m_pre = ESMC_300M_202412(device="cpu", use_flash_attn=False)
    m_pre.sequence_head = nn.Identity()
    m_pre = m_pre.eval().requires_grad_(False).to(device=device, dtype=dtype)
    esmc_tok = m_pre.tokenizer

    shared_npz = np.load(RELEASE / spec["shared_normalization"]["path"])
    pre_mean = torch.tensor(shared_npz["pretrained_mean"], dtype=torch.float32, device=device)
    pre_sd = torch.tensor(shared_npz["pretrained_sd"], dtype=torch.float32, device=device)

    # 2. All 10 adapted backbones + 30 ContactFusion heads (heads stay FP32 for exact readout!)
    backbones = {}
    archs = {}
    heads = {}
    norms = {}
    weights = spec["weights"]

    for name in BACKBONE_ORDER:
        item = spec["backbones"][name]
        if name == "v11":
            p = Path(os.environ.get("PRISMMHC_V11_BACKBONE", WORK / "assets/v11_backbone.pt"))
            saved = torch.load(p, map_location="cpu", weights_only=False)
            assert saved["source_checkpoint"]["sha256"] == "6417fe5d1b474000a8be0a248f9d7ad2fd6b32077c0c5ef20b46f66c3072536d"
            arch = dict(family="esmc", d_model=960, n_heads=15, n_layers=30)
        else:
            p = CKPTS / f"{name}.pt"
            meta = json.loads(p.with_suffix(".json").read_text())
            assert sha256(p) == meta["slim_sha256"], f"SHA mismatch for {name}"
            saved = torch.load(p, map_location="cpu", weights_only=False)
            arch = saved["architecture"]

        if arch["family"] == "esmc":
            m = ESMC(
                d_model=arch["d_model"], n_heads=arch["n_heads"], n_layers=arch["n_layers"],
                tokenizer=EsmSequenceTokenizer(), use_flash_attn=False,
            )
            m.sequence_head = nn.Identity()
        else:
            cfg = EsmConfig.from_dict(arch["config"])
            cfg._attn_implementation = "eager"
            m = EsmModel(cfg, add_pooling_layer=False)
        m.load_state_dict(saved["state"], strict=True)
        m = m.eval().requires_grad_(False).to(device=device, dtype=dtype)
        backbones[name] = m
        archs[name] = arch

        nz = np.load(RELEASE / item["normalization"]["path"])
        norms[name] = (
            torch.tensor(nz["mean"], dtype=torch.float32, device=device),
            torch.tensor(nz["sd"], dtype=torch.float32, device=device),
        )

        d = item["attention_dim"]
        h_list = []
        for s in item["models"]:
            hp = RELEASE / s["path"]
            assert sha256(hp) == s["sha256"]
            sd_h = torch.load(hp, map_location="cpu", weights_only=False)
            hm = ContactFusion(450)
            if d != 450:
                hm.encoders[0][0] = nn.LayerNorm(d)
                hm.encoders[0][1] = nn.Linear(d, 32)
            hm.dimensions = (d, 450, 20, 20, 6, 16)
            hm.load_state_dict(sd_h["state"], strict=True)
            h_list.append(hm.eval().requires_grad_(False).to(device=device, dtype=torch.float32))
        heads[name] = h_list
        print(f"  loaded {name:14s} ({arch['family']:4s}, dim={d:3d})", flush=True)

    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    print(f"[LOADED] 11 backbones + 30 heads in {load_s:.2f}s | dtype={dtype} | VRAM={vram_gb:.2f} GB", flush=True)
    return dict(
        spec=spec, pre=m_pre, pre_mean=pre_mean, pre_sd=pre_sd, esmc_tok=esmc_tok,
        backbones=backbones, archs=archs, heads=heads, norms=norms, weights=weights,
        load_seconds=load_s, resident_vram_gb=vram_gb,
    )


def tokenize_batch_esmc(items, seqs, tok, device):
    cls, pad, sep, eos = tok.cls_token_id, tok.pad_token_id, tok.chain_break_token_id, tok.eos_token_id
    rows = []
    for allele, peptide in items:
        mt = tok.encode(seqs[allele][:346], add_special_tokens=False)
        pt = tok.encode(peptide, add_special_tokens=False)
        rows.append([cls] + mt + [pad] * (346 - len(mt)) + [sep] + pt + [eos] + [pad] * (15 - len(pt)))
    return torch.tensor(rows, dtype=torch.long, device=device)


def tokenize_batch_esm2(items, seqs, arch, device):
    v = arch["vocab"]
    cls, pad, eos = arch["cls"], arch["pad"], arch["eos"]
    rows = []
    for allele, peptide in items:
        mt = [v[c] for c in seqs[allele][:346]]
        pt = [v[c] for c in peptide]
        rows.append([cls] + mt + [pad] * (346 - len(mt)) + [eos] + pt + [eos] + [pad] * (15 - len(pt)))
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.inference_mode()
def extract_esmc_attn_gpu(model, t: torch.Tensor, max_pep_len: int = 15) -> torch.Tensor:
    """Returns (B, n_layers*n_heads, max_pep_len, 180) on GPU matching worker.py contract."""
    x = model.embed(t)
    sid = t.ne(model.tokenizer.pad_token_id)
    allowed = (sid[:, :, None] == sid[:, None, :])[:, None]
    out = []
    p_end = 348 + max_pep_len
    for block in model.transformer.blocks:
        a = block.attn
        q, k, v = a.layernorm_qkv(x).chunk(3, -1)
        q, k = a.q_ln(q).to(q.dtype), a.k_ln(k).to(k.dtype)
        q, k = a._apply_rotary(q, k)
        B, L, D = q.shape
        H = a.n_heads
        dh = D // H
        q = q.reshape(B, L, H, dh).transpose(1, 2)
        k = k.reshape(B, L, H, dh).transpose(1, 2)
        v = v.reshape(B, L, H, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(dh))
        scores = scores.masked_fill(~allowed, float("-inf"))
        alpha = torch.softmax(scores, dim=-1, dtype=torch.float32)
        alpha = torch.nan_to_num(alpha, nan=0.0).to(q.dtype)
        out.append(alpha[:, :, 348:p_end, 1:181])
        x = x + a.out_proj(torch.matmul(alpha, v).transpose(1, 2).reshape(B, L, D)) / block.scaling_factor
        x = x + block.ffn(x) / block.scaling_factor
    # Stack (B, n_layers, n_heads, P, 180) -> (B, C, P, 180)
    stacked = torch.stack(out, dim=1)
    B, nL, nH, P, M = stacked.shape
    return stacked.reshape(B, nL * nH, P, M)


@torch.inference_mode()
def extract_esm2_attn_gpu(model, t: torch.Tensor, pad_id: int, max_pep_len: int = 15) -> torch.Tensor:
    """Returns (B, n_layers*n_heads, max_pep_len, 180) on GPU matching worker.py contract."""
    o = model(input_ids=t, attention_mask=t.ne(pad_id).long(), output_attentions=True, return_dict=True)
    p_end = 348 + max_pep_len
    stacked = torch.stack([a[:, :, 348:p_end, 1:181] for a in o.attentions], dim=1)
    B, nL, nH, P, M = stacked.shape
    return stacked.reshape(B, nL * nH, P, M)


def gather_pairs_gpu(attn_b_c_p_180: torch.Tensor, pep_lens: list[int], pos_list: list[torch.Tensor], simulate_fp16_cache: bool = True) -> torch.Tensor:
    """Gather (sum_i L_i*M_i, C) float32 tensor on GPU in exact peptide-major order."""
    chunks = []
    for i, (L, pos_t) in enumerate(zip(pep_lens, pos_list)):
        # (C, L, M) -> (L, M, C) -> (L*M, C)
        sub = attn_b_c_p_180[i, :, :L, :].index_select(2, pos_t)
        if simulate_fp16_cache:
            sub = sub.half()
        chunks.append(sub.permute(1, 2, 0).reshape(-1, attn_b_c_p_180.shape[1]).float())
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def infer_batch_e2e(bundle, batch_records, seqs, device, backbone_subset=None, simulate_fp16_cache=True, breakdown=False):
    """Full end-to-end inference from raw (allele, peptide, pos, mature_pos) -> (N_pairs, 6) numpy float32."""
    active_names = BACKBONE_ORDER if backbone_subset is None else backbone_subset
    raw_pairs = [(r["allele"], r["peptide"]) for r in batch_records]
    pep_lens = [len(r["peptide"]) for r in batch_records]
    max_p = max(pep_lens)

    timings = {}
    if breakdown:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

    # 1. Tokenize + build exact sequence_views + GPU position tensors
    t_esmc = tokenize_batch_esmc(raw_pairs, seqs, bundle["esmc_tok"], device)
    need_esm2 = any(bundle["archs"][n]["family"] == "esm2" for n in active_names)
    t_esm2 = None
    if need_esm2:
        esm2_arch = bundle["archs"]["prod_esm2_35m"]
        t_esm2 = tokenize_batch_esm2(raw_pairs, seqs, esm2_arch, device)

    seq_tail_np = np.concatenate([
        sequence_views(r["peptide"], seqs[r["allele"]], r["positions"], r["mature_positions"])
        for r in batch_records
    ], axis=0)
    seq_tail = torch.from_numpy(seq_tail_np).to(device=device, dtype=torch.float32)
    pos_tensors = [torch.as_tensor(r["positions"], dtype=torch.long, device=device) for r in batch_records]
    n_pairs = seq_tail.shape[0]

    if breakdown:
        torch.cuda.synchronize()
        timings["prep_tok_seqviews"] = time.perf_counter() - t0
        t0 = time.perf_counter()

    # 2. Pretrained ESM-C-300M attention -> GPU standardize
    pre_raw = extract_esmc_attn_gpu(bundle["pre"], t_esmc, max_pep_len=max_p)
    pre_flat = gather_pairs_gpu(pre_raw, pep_lens, pos_tensors, simulate_fp16_cache=simulate_fp16_cache)
    pre_z = (pre_flat - bundle["pre_mean"]) / bundle["pre_sd"]
    del pre_raw, pre_flat

    if breakdown:
        torch.cuda.synchronize()
        timings["pretrained_esmc300"] = time.perf_counter() - t0

    # 3. Adapted backbones + 30 ContactFusion heads (all on GPU!)
    total = torch.zeros((n_pairs, 6), dtype=torch.float64, device=device)
    w_sum = sum(bundle["weights"][n] for n in active_names)
    t_esmc300 = t_esmc600 = t_esm2_f = t_heads = 0.0

    for name in active_names:
        arch = bundle["archs"][name]
        if breakdown:
            torch.cuda.synchronize()
            tb = time.perf_counter()

        if arch["family"] == "esmc":
            raw_a = extract_esmc_attn_gpu(bundle["backbones"][name], t_esmc, max_pep_len=max_p)
        else:
            raw_a = extract_esm2_attn_gpu(bundle["backbones"][name], t_esm2, arch["pad"], max_pep_len=max_p)

        if breakdown:
            torch.cuda.synchronize()
            dt_b = time.perf_counter() - tb
            if arch["family"] == "esm2":
                t_esm2_f += dt_b
            elif arch["d_model"] == 960:
                t_esmc300 += dt_b
            else:
                t_esmc600 += dt_b
            th = time.perf_counter()

        flat_a = gather_pairs_gpu(raw_a, pep_lens, pos_tensors, simulate_fp16_cache=simulate_fp16_cache)
        mu, sd = bundle["norms"][name]
        a_z = (flat_a - mu) / sd
        x = torch.cat([a_z, pre_z, seq_tail], dim=1)

        # Run 3 seed heads in FP32 on GPU
        p_sum = torch.zeros((n_pairs, 6), dtype=torch.float64, device=device)
        for hm in bundle["heads"][name]:
            # Chunk if huge batch to keep activation VRAM low
            if n_pairs <= 65536:
                p_sum += torch.sigmoid(hm(x)).double()
            else:
                for lo in range(0, n_pairs, 65536):
                    p_sum[lo:lo + 65536] += torch.sigmoid(hm(x[lo:lo + 65536])).double()
        p_mean = (p_sum / 3.0).float().double()
        total += p_mean * (bundle["weights"][name] / w_sum)
        del raw_a, flat_a, a_z, x, p_sum, p_mean

        if breakdown:
            torch.cuda.synchronize()
            t_heads += time.perf_counter() - th

    out_np = total.float().cpu().numpy()
    torch.cuda.synchronize()
    if breakdown:
        timings["adapted_4x_esmc300"] = t_esmc300
        timings["adapted_4x_esmc600"] = t_esmc600
        timings["adapted_2x_esm2_35m"] = t_esm2_f
        timings["norm_and_30heads_gpu"] = t_heads
        return out_np, timings
    return out_np


def build_crystal_records(seqs):
    """Load all 109 primary benchmark crystal structures with exact aligned positions."""
    pc = pd.read_csv(REF / "primary_cases.csv")
    records = []
    for r in pc.itertuples():
        z = np.load(REPO / "results/contact_repair_20260916/labels" / f"{r.pdb_id}.npz")
        pos = z["positions"].astype(np.int64)
        mat = z["mature_positions"].astype(np.int64)
        # Also locate the 34 canonical groove subset indices within pos/mat
        m34 = np.isin(mat, HLA34_MATURE)
        records.append(dict(
            pdb_id=r.pdb_id, allele=r.allele, peptide=r.peptide,
            case_index=int(r.case_index), start=int(r.start), stop=int(r.stop),
            positions=pos, mature_positions=mat,
            positions34=pos[m34], mature_positions34=mat[m34],
        ))
    return records


def run_precision_suite(precision_name: str, dtype: torch.dtype, crystal_recs: list[dict], seqs: dict,
                        ref_att_all: np.ndarray, tp_npz, ri_npz, device: torch.device):
    print(f"\n==================== SUITE: {precision_name} ({dtype}) ====================", flush=True)
    if precision_name == "fp32_strict":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    bundle = load_all_models(device, dtype)
    res = dict(
        precision=precision_name, dtype=str(dtype), gpu=torch.cuda.get_device_name(device),
        load_seconds=bundle["load_seconds"], resident_vram_gb=bundle["resident_vram_gb"],
    )

    # ------------------------------------------------------------------
    # 1. EXACT REPLAY & AP VERIFICATION ON ALL 109 PRIMARY STRUCTURES
    # ------------------------------------------------------------------
    # Warmup 2 batches
    _ = infer_batch_e2e(bundle, crystal_recs[:4], seqs, device)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    preds_all = np.zeros_like(ref_att_all, dtype=np.float32)
    bs_replay = 16
    for lo in range(0, len(crystal_recs), bs_replay):
        sub = crystal_recs[lo:lo + bs_replay]
        p = infer_batch_e2e(bundle, sub, seqs, device)
        cur = 0
        for r in sub:
            n_r = len(r["peptide"]) * len(r["positions"])
            preds_all[r["start"]:r["stop"]] = p[cur:cur + n_r]
            cur += n_r
    torch.cuda.synchronize()
    t_109_bs16 = time.perf_counter() - t0

    ridxs = ri_npz["row_index"]
    pred_33k = preds_all[ridxs]
    ref_33k = tp_npz["attention"]
    diff = np.abs(pred_33k.astype(np.float64) - ref_33k.astype(np.float64))
    y_tp, v_tp = tp_npz["y"], tp_npz["valid"]
    ch_names = ["H-bond", "Ionic", "Pi-stack", "Hydrophobic", "Union_FP", "Heavy45"]
    ap_fresh, ap_ref = {}, {}
    for ch, cname in enumerate(ch_names):
        m = v_tp[:, ch]
        ap_fresh[cname] = float(average_precision_score(y_tp[m, ch], pred_33k[m, ch]))
        ap_ref[cname] = float(average_precision_score(y_tp[m, ch], ref_33k[m, ch]))
    max_ap_delta = max(abs(ap_fresh[c] - ap_ref[c]) for c in ch_names)
    res["replay_109_structures"] = dict(
        n_structures=len(crystal_recs),
        n_eval_pairs=int(len(ridxs)),
        batch_size=bs_replay,
        total_seconds_109_full180=float(t_109_bs16),
        ms_per_complex_109_full180=float(1000.0 * t_109_bs16 / len(crystal_recs)),
        max_abs_diff=float(diff.max()),
        mean_abs_diff=float(diff.mean()),
        p99_abs_diff=float(np.quantile(diff, 0.99)),
        ap_fresh=ap_fresh,
        ap_ref=ap_ref,
        max_ap_delta=float(max_ap_delta),
    )
    print(f"[REPLAY 109] {precision_name}: total={t_109_bs16:.3f}s ({1000*t_109_bs16/109:.1f} ms/complex) | "
          f"max_abs={diff.max():.6f} mae={diff.mean():.6f} | max_AP_delta={max_ap_delta:.6f}", flush=True)
    for c in ch_names:
        print(f"    {c:12s}: fresh={ap_fresh[c]:.4f} vs ref={ap_ref[c]:.4f} (diff={ap_fresh[c]-ap_ref[c]:+.5f})", flush=True)

    # ------------------------------------------------------------------
    # 2. SINGLE-COMPLEX LATENCY (batch=1, warm, 3 repeats x first 16 crystal cases)
    # ------------------------------------------------------------------
    sub16 = crystal_recs[:16]
    # Prepare 34-groove view copies
    sub16_g34 = [dict(allele=r["allele"], peptide=r["peptide"], positions=r["positions34"], mature_positions=r["mature_positions34"]) for r in sub16]

    for _ in range(3):
        _ = infer_batch_e2e(bundle, [sub16[0]], seqs, device)

    lat_180, lat_34 = [], []
    bd_accum = {}
    for rep in range(3):
        for r in sub16:
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _, bd = infer_batch_e2e(bundle, [r], seqs, device, breakdown=True)
            lat_180.append(time.perf_counter() - ts)
            for k, v in bd.items():
                bd_accum.setdefault(k, []).append(v)
        for r in sub16_g34:
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = infer_batch_e2e(bundle, [r], seqs, device)
            lat_34.append(time.perf_counter() - ts)

    lat_180_arr = np.array(lat_180)
    lat_34_arr = np.array(lat_34)
    res["batch1_latency"] = dict(
        n_cases=16, repeats=3,
        full180_median_s=float(np.median(lat_180_arr)),
        full180_p5_s=float(np.quantile(lat_180_arr, 0.05)),
        full180_p95_s=float(np.quantile(lat_180_arr, 0.95)),
        groove34_median_s=float(np.median(lat_34_arr)),
        groove34_p5_s=float(np.quantile(lat_34_arr, 0.05)),
        groove34_p95_s=float(np.quantile(lat_34_arr, 0.95)),
        breakdown_median_ms={k: float(1000.0 * np.median(v)) for k, v in bd_accum.items()},
        speedup_vs_af3_30_956s_full180=float(30.956 / np.median(lat_180_arr)),
        speedup_vs_af3_30_956s_groove34=float(30.956 / np.median(lat_34_arr)),
    )
    print(f"[BATCH=1] {precision_name}: full180={np.median(lat_180_arr)*1000:.1f} ms "
          f"(groove34={np.median(lat_34_arr)*1000:.1f} ms) | vs AF3={30.956/np.median(lat_180_arr):.1f}x | "
          f"bd_ms={res['batch1_latency']['breakdown_median_ms']}", flush=True)

    # ------------------------------------------------------------------
    # 3. HIGH-THROUGHPUT ATLAS BATCH SCALING (batch = 8, 16, 32, 64, 128 on 256 complexes!)
    # ------------------------------------------------------------------
    # Construct 256 real pMHC complexes by cycling the 109 primary crystal cases (realistic length 8-12 & allele mix)
    atlas256_180 = [crystal_recs[i % len(crystal_recs)] for i in range(256)]
    atlas256_34 = [
        dict(allele=r["allele"], peptide=r["peptide"], positions=r["positions34"], mature_positions=r["mature_positions34"])
        for r in atlas256_180
    ]

    scaling = {}
    for bs in [8, 16, 32, 64, 128]:
        entry = {}
        for mode_lbl, dataset in [("groove34", atlas256_34), ("full180", atlas256_180)]:
            try:
                # Warmup 1 full batch
                _ = infer_batch_e2e(bundle, dataset[:bs], seqs, device)
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for lo in range(0, len(dataset), bs):
                    _ = infer_batch_e2e(bundle, dataset[lo:lo + bs], seqs, device)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                ms_c = 1000.0 * dt / len(dataset)
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                entry[mode_lbl] = dict(
                    n_complexes=len(dataset),
                    total_seconds=float(dt),
                    ms_per_complex=float(ms_c),
                    complexes_per_second=float(len(dataset) / dt),
                    extrapolated_83_queries_s=float(83.0 * ms_c / 1000.0),
                    extrapolated_10k_atlas_min=float(10000.0 * ms_c / 60000.0),
                    speedup_vs_af3_30_956s=float(30.956 / (ms_c / 1000.0)),
                    peak_vram_gb=float(peak_gb),
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                entry[mode_lbl] = dict(status="OOM")
        scaling[str(bs)] = entry
        g_ms = entry["groove34"].get("ms_per_complex", -1)
        f_ms = entry["full180"].get("ms_per_complex", -1)
        print(f"[BATCH={bs:3d}] {precision_name}: groove34={g_ms:.1f} ms/complex "
              f"({entry['groove34'].get('extrapolated_10k_atlas_min', -1):.2f} min/10k, "
              f"{entry['groove34'].get('speedup_vs_af3_30_956s', -1):.0f}x vs AF3) | "
              f"full180={f_ms:.1f} ms/complex | peakVRAM={entry['groove34'].get('peak_vram_gb', -1):.1f} GB", flush=True)

    res["atlas_batch_scaling_10backbones"] = scaling

    # ------------------------------------------------------------------
    # 4. BONUS: SINGLE-BACKBONE (v11 + pretrained ESMC-300M) THROUGHPUT AT BATCH=64
    # ------------------------------------------------------------------
    _ = infer_batch_e2e(bundle, atlas256_34[:64], seqs, device, backbone_subset=["v11"])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for lo in range(0, len(atlas256_34), 64):
        _ = infer_batch_e2e(bundle, atlas256_34[lo:lo + 64], seqs, device, backbone_subset=["v11"])
    torch.cuda.synchronize()
    dt_s1 = time.perf_counter() - t0
    res["single_backbone_v11_bs64_groove34"] = dict(
        n_complexes=256,
        total_seconds=float(dt_s1),
        ms_per_complex=float(1000.0 * dt_s1 / 256.0),
        extrapolated_10k_atlas_min=float(10000.0 * (dt_s1 / 256.0) / 60.0),
        speedup_vs_af3_30_956s=float(30.956 / (dt_s1 / 256.0)),
    )
    print(f"[SINGLE-BB v11 bs=64] {precision_name}: {1000*dt_s1/256:.1f} ms/complex "
          f"({10000*(dt_s1/256)/60:.2f} min/10k)", flush=True)

    del bundle
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda:0")

    reg = pd.read_csv(REPO / "data/seqs_normalized.csv")
    seqs = dict(zip(reg.mhc, reg.sequence))
    crystal_recs = build_crystal_records(seqs)
    ref_att_all = np.load(REF / "attention.npy", mmap_mode="r")
    tp_npz = np.load(REF / "typed_predictions.npz")
    ri_npz = np.load(REF / "row_identifiers.npz")

    print(f"[INIT] GPU={torch.cuda.get_device_name(device)} | PyTorch={torch.__version__} | "
          f"crystal_recs={len(crystal_recs)} | ref_att={ref_att_all.shape}", flush=True)

    summary = dict(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        gpu=torch.cuda.get_device_name(device),
        torch_version=torch.__version__,
        scope=(
            "Full end-to-end pure-sequence PrismMHC-Contact (arm=attention): raw (peptide, allele) "
            "tokenization -> ALL 11 frozen PLM backbones (1 pretrained ESMC-300M + 4 adapted ESMC-300M + "
            "4 adapted ESMC-600M + 2 adapted ESM2-35M) explicit cross-attention extraction -> "
            "per-backbone GPU standardization + 62-dim sequence_views -> ALL 30 ContactFusion heads "
            "GPU forward + ensemble aggregation -> 6-channel probability output on CPU. "
            "Excludes model loading and disk export; zero cached features, zero folding, zero MSA."
        ),
        af3_reference_l40s_seconds=30.956,
        prismmhc_aa_reference_l40s_seconds=0.659,
        suites={},
    )

    summary["suites"]["bf16"] = run_precision_suite(
        "bf16", torch.bfloat16, crystal_recs, seqs, ref_att_all, tp_npz, ri_npz, device
    )
    summary["suites"]["fp32_strict"] = run_precision_suite(
        "fp32_strict", torch.float32, crystal_recs, seqs, ref_att_all, tp_npz, ri_npz, device
    )

    out_json = OUT / "timing_e2e_l40s.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[DONE] Saved full audited benchmark -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
