import os
"""Exact End-to-End Warm NVIDIA L40S Latency & Batch Throughput Benchmark + 179-Complex Accuracy Audit
for Accelerated PrismMHC-AA (Final Clash-Free, Zero-Loss Engine).

Measures BOTH:
  - Full 179-complex Stage 2+3+Clash-Free accuracy equivalence vs frozen eval/stage3_v5_clashfree
  - Full End-to-End warm L40S latency & throughput (ESM-C SDPA + Compacted Compiled Stage 1 Flow
    + Stage 2 MHC/Fused-Grand8/fast_project_backbone/Adapter/C++-GeometryLayer
    + Stage 3 Vectorized-Batched-PIPPack/K=33/GainNet/Clash-Free/PDB) across B = 1, 4, 8, 16!
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = Path(os.environ.get("PRISMMHC_JOINT_ROOT", "."))
OUT_PATH = ROOT / "eval/nmi_complex_bench_v5/timing/V5_FAST_LATENCY_L40S.json"
os.chdir(ROOT)
for p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "vendor"), str(Path(__file__).resolve().parent / "vendor"), str(Path(__file__).resolve().parents[1] / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_a2 import LockedTestA2Dataset
from eval_a2_full import score_predictions
from stage2_joint import _load_shards, _collate_cache
from resolve_iface_clashes_torsion import _count_clashes_np
from prismmhc_fast_engine import FastPrismMHCEngine


def sync():
    torch.cuda.synchronize()


def bench_esmc_sdpa(ds, idxs_all, device):
    from esm.models.esmc import ESMC
    from esm.tokenization import EsmSequenceTokenizer
    ck = torch.load(ROOT / "checkpoints/v12.slim.ckpt", map_location="cpu", weights_only=False)
    sd_e = ck["state_dict"] if "state_dict" in ck else ck
    state_e = {
        k.replace("._orig_mod", "")[len("backbone."):]: v
        for k, v in sd_e.items()
        if k.replace("._orig_mod", "").startswith("backbone.")
        and not k.replace("._orig_mod", "").startswith("backbone.sequence_head.")
    }
    esmc = ESMC(d_model=960, n_heads=15, n_layers=30, tokenizer=EsmSequenceTokenizer(), use_flash_attn=False)
    esmc.sequence_head = torch.nn.Identity()
    esmc.load_state_dict(state_e, strict=True)
    esmc = esmc.to(device).eval()
    tok = esmc.tokenizer

    def run_b(idxs):
        seqs = []
        for idx in idxs:
            rec = ds.records[idx]
            m_ids = tok.encode(rec["feature_input_sequence"][:346], add_special_tokens=False)
            p_ids = tok.encode(rec["peptide"], add_special_tokens=False)
            seqs.append([tok.cls_token_id] + m_ids + [tok.chain_break_token_id] + p_ids + [tok.eos_token_id])
        maxL = max(len(s) for s in seqs)
        tokens = torch.full((len(seqs), maxL), tok.pad_token_id, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            tokens[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        valid_tok = tokens != tok.pad_token_id
        attn_mask = (valid_tok[:, :, None] == valid_tok[:, None, :])[:, None]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = esmc.embed(tokens)
            for block in esmc.transformer.blocks:
                att = block.attn
                q, k, v = att.layernorm_qkv(x).chunk(3, -1)
                q, k = att.q_ln(q).to(q.dtype), att.k_ln(k).to(k.dtype)
                q, k = att._apply_rotary(q, k)
                b_, l_, d_ = q.shape; h_ = att.n_heads
                q = q.reshape(b_, l_, h_, d_ // h_).transpose(1, 2)
                k = k.reshape(b_, l_, h_, d_ // h_).transpose(1, 2)
                v = v.reshape(b_, l_, h_, d_ // h_).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
                x = x + att.out_proj(out.transpose(1, 2).reshape(b_, l_, d_)) / block.scaling_factor
                x = x + block.ffn(x) / block.scaling_factor
        return x

    res = {}
    for B in (1, 4, 8, 16, 32):
        sub = idxs_all[:B]
        _ = run_b(sub); _ = run_b(sub); sync()
        ts = []
        for _ in range(7):
            sync(); t0 = time.perf_counter(); _ = run_b(sub); sync()
            ts.append(time.perf_counter() - t0)
        med = float(np.median(ts))
        res[str(B)] = {"batch_median_s": round(med, 5), "per_complex_s": round(med / B, 5)}
        print(f"  [ESM-C SDPA bf16] B={B:2d}: {med*1000:6.2f} ms total ({med/B*1000:5.2f} ms/complex)", flush=True)
    del esmc; torch.cuda.empty_cache()
    return res


def main():
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    ds = LockedTestA2Dataset(ROOT)
    p37_idx = [i for i, r in enumerate(ds.records) if "post_af3" in r.get("cohorts", []) and r["pdb_id"] not in ("8ESA", "8ESB")]

    print(f"=== Benchmarking Accelerated PrismMHC-AA on {gpu_name} ===", flush=True)
    esmc_res = bench_esmc_sdpa(ds, p37_idx, device)

    eng = FastPrismMHCEngine("cuda:0", compile_flow=True)

    # 1. Exact 179-complex Stage 2+3+Clash-Free accuracy & 0-clash verification
    print("\n=== 1. Verifying 179-Complex Exact Accuracy & Zero Clashes ===", flush=True)
    rows, _ = _load_shards(ROOT / "cache_stage2_v2ref", "test")
    N = len(ds.records)
    pred_pep = np.zeros((N, 15, 14, 3), dtype=np.float32)
    pred_mhc = np.zeros((N, 180, 14, 3), dtype=np.float32)
    t_v0 = time.perf_counter()
    for s in range(0, len(rows), 16):
        chunk = rows[s:s + 16]
        bc = _collate_cache(chunk, device)
        full_mhc = np.stack([r["mhc_a14_in"].numpy() for r in chunk], axis=0)
        mhc_rt = np.stack([r["mhc_rt"].numpy() for r in chunk], axis=0)
        Ls = [len(r["peptide"]) for r in chunk]
        p_out, m_out, _ = eng.predict_stage23_batch(bc, full_mhc, mhc_rt, Ls, run_s2_mhc=False, export_pdb=False)
        for bi, r in enumerate(chunk):
            pred_pep[r["idx"]] = p_out[bi]; pred_mhc[r["idx"]] = m_out[bi]
    dt_s23 = time.perf_counter() - t_v0
    ret65 = set(json.loads((ROOT / "code/retained65_pdbs.json").read_text()))
    _, rep_fast = score_predictions(ds, pred_pep, pred_mhc, np.asarray(eng.cidx), ret65)
    rep_ref = json.loads((ROOT / "eval/stage3_v5_clashfree/summary_full.json").read_text())

    tot_if20 = tot_intra = 0
    for i in range(N):
        L = int(ds.pep_len[i]); bi = ds.collate([i], "cpu")
        if20, _, _, _, intra = _count_clashes_np(pred_pep[i, :L], pred_mhc[i], bi["restypes"][0].numpy()[:L], bi["mhc_restypes"][0].numpy())
        tot_if20 += if20; tot_intra += intra

    print(f"  179 complexes Stage 2+3+ClashFree: {dt_s23:.2f} s ({dt_s23/179*1000:.1f} ms/cx) | iface<2A={tot_if20} | intra<2A={tot_intra}", flush=True)
    for coh in ("post2021_37", "heldout_165"):
        a, r = rep_fast[coh], rep_ref[coh]
        print(f"  [{coh}] Cα={a['pep_ca']['median']:.4f} (ref {r['pep_ca']['median']:.4f}) | Heavy={a['pep_heavy']['median']:.4f} (ref {r['pep_heavy']['median']:.4f}) | "
              f"χ1={a['pep_chi1_acc']*100:.2f}% (ref {r['pep_chi1_acc']*100:.2f}%) | mBB={a['mhc_bb']['median']:.4f} (ref {r['mhc_bb']['median']:.4f}) | "
              f"MHCχ1={a['mhc_chi1_acc']*100:.2f}% (ref {r['mhc_chi1_acc']*100:.2f}%)", flush=True)

    # 2. Full End-to-End Warm L40S Timing across B = 1, 4, 8, 16 (on all 37 post2021_37 complexes!)
    print("\n=== 2. Full End-to-End Warm L40S Benchmark (Stage 1 Flow + Stage 2 + Stage 3 + Clash-Free + PDB) ===", flush=True)
    bench_out = {}

    # B = 1 across ALL 37 post2021_37 complexes (2 warmups first for torch.compile!)
    for idx in p37_idx[:2]:
        _ = eng.predict_batch(ds, [idx], n_steps=20, n_samples=16, export_pdb=True)
    sync()
    b1_totals = []; b1_profs = []
    for idx in p37_idx:
        pf = {}
        sync(); t0 = time.perf_counter()
        _ = eng.predict_batch(ds, [idx], n_steps=20, n_samples=16, export_pdb=True, profile=pf)
        sync(); dt = time.perf_counter() - t0
        b1_totals.append(dt); b1_profs.append(pf)
    b1_med = float(np.median(b1_totals)); b1_mean = float(np.mean(b1_totals))
    b1_p5 = float(np.percentile(b1_totals, 5)); b1_p95 = float(np.percentile(b1_totals, 95))
    b1_e2e = b1_med + esmc_res["1"]["per_complex_s"]
    b1_e2e_mean = b1_mean + esmc_res["1"]["per_complex_s"]
    bk1 = {k: round(float(np.median([p[k] for p in b1_profs])), 2) for k in b1_profs[0] if k != "n_clashed"}
    bk1_mean = {k: round(float(np.mean([p[k] for p in b1_profs])), 2) for k in b1_profs[0] if k != "n_clashed"}
    bench_out["1"] = {
        "n_complexes": len(p37_idx),
        "prepared_median_s": round(b1_med, 4),
        "prepared_mean_s": round(b1_mean, 4),
        "prepared_p5_s": round(b1_p5, 4),
        "prepared_p95_s": round(b1_p95, 4),
        "esmc_per_complex_s": esmc_res["1"]["per_complex_s"],
        "e2e_median_s": round(b1_e2e, 4),
        "e2e_mean_s": round(b1_e2e_mean, 4),
        "speedup_e2e_median_vs_af3_30_956s": round(30.956 / b1_e2e, 2),
        "speedup_vs_prev_v5_8_97s": round(8.97 / b1_e2e, 2),
        "n_clashed": int(sum(p["n_clashed"] for p in b1_profs)),
        "breakdown_median_ms": bk1,
        "breakdown_mean_ms": bk1_mean,
    }
    print(f"  [B= 1, n=37] Prepared med={b1_med:.3f}s (mean={b1_mean:.3f}s, P5-P95=[{b1_p5:.3f},{b1_p95:.3f}]) | "
          f"E2E+ESMC med={b1_e2e:.3f}s ({30.956/b1_e2e:.1f}x vs AF3, {8.97/b1_e2e:.1f}x vs old v5!) | breakdown_mean_ms={bk1_mean}", flush=True)

    # Batched B = 4, 8, 16 (running ALL 37 post2021_37 + exact end-to-end scoring at B=16!)
    for BS in (4, 8, 16, 32):
        # 2 warmups at this BS
        _ = eng.predict_batch(ds, p37_idx[:BS], n_steps=20, n_samples=16, export_pdb=True)
        _ = eng.predict_batch(ds, p37_idx[:BS], n_steps=20, n_samples=16, export_pdb=True)
        sync()
        chunks = [p37_idx[i:i + BS] for i in range(0, len(p37_idx), BS)]
        full_chunks = [c for c in chunks if len(c) == BS]
        p_e2e_all = np.zeros((N, 15, 14, 3), dtype=np.float32)
        m_e2e_all = np.zeros((N, 180, 14, 3), dtype=np.float32)

        t_wall0 = time.perf_counter()
        chunk_times = []; chunk_profs = []
        for c in chunks:
            pf = {}
            sync(); tc0 = time.perf_counter()
            po, mo, _ = eng.predict_batch(ds, c, n_steps=20, n_samples=16, export_pdb=True, profile=pf)
            sync(); tc = time.perf_counter() - tc0
            if len(c) == BS:
                chunk_times.append(tc); chunk_profs.append(pf)
            for bi, idx in enumerate(c):
                p_e2e_all[idx] = po[bi]; m_e2e_all[idx] = mo[bi]
        t_wall = time.perf_counter() - t_wall0

        per_cx_full = float(np.mean(chunk_times)) / BS
        per_cx_wall = t_wall / len(p37_idx)
        esmc_s = esmc_res[str(BS)]["per_complex_s"]
        e2e_per_cx = per_cx_full + esmc_s
        bk_b = {k: round(float(np.mean([p[k] for p in chunk_profs])) / BS, 2) for k in chunk_profs[0] if k != "n_clashed"}
        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

        bench_out[str(BS)] = {
            "n_complexes_full_batches": len(full_chunks) * BS,
            "n_complexes_wall": len(p37_idx),
            "full_batch_mean_s": round(float(np.mean(chunk_times)), 4),
            "prepared_per_complex_s": round(per_cx_full, 4),
            "wall_37_total_s": round(t_wall, 4),
            "wall_37_per_complex_s": round(per_cx_wall, 4),
            "esmc_per_complex_s": esmc_s,
            "e2e_per_complex_s": round(e2e_per_cx, 4),
            "complexes_per_sec": round(1.0 / e2e_per_cx, 2),
            "speedup_e2e_vs_af3_30_956s": round(30.956 / e2e_per_cx, 2),
            "speedup_vs_prev_v5_8_97s": round(8.97 / e2e_per_cx, 2),
            "peak_vram_gb": peak_gb,
            "breakdown_per_complex_ms": bk_b,
        }
        print(f"  [B={BS:2d}] Wall(37)={t_wall:.2f}s ({per_cx_wall:.3f}s/cx) | Full-batch E2E+ESMC={e2e_per_cx:.3f}s/cx "
              f"({1.0/e2e_per_cx:.2f} cx/s, {30.956/e2e_per_cx:.1f}x vs AF3, {8.97/e2e_per_cx:.1f}x vs old v5!) | VRAM={peak_gb}GB | bk_ms/cx={bk_b}", flush=True)

        if BS == 16:
            # Verify full end-to-end (including fresh Stage 1 Flow!) accuracy & 0 clashes on post2021_37!
            _, rep_e2e = score_predictions(ds, p_e2e_all, m_e2e_all, np.asarray(eng.cidx), ret65)
            e37 = rep_e2e["post2021_37"]
            c_if = c_in = 0
            for idx in p37_idx:
                L = int(ds.pep_len[idx]); bi = ds.collate([idx], "cpu")
                if20, _, _, _, intra = _count_clashes_np(p_e2e_all[idx, :L], m_e2e_all[idx], bi["restypes"][0].numpy()[:L], bi["mhc_restypes"][0].numpy())
                c_if += if20; c_in += intra
            print(f"  [End-to-End Fresh Flow Check post2021_37 (n=37)]: Cα={e37['pep_ca']['median']:.4f} Å | Heavy={e37['pep_heavy']['median']:.4f} Å | "
                  f"χ1={e37['pep_chi1_acc']*100:.2f}% | mBB={e37['mhc_bb']['median']:.4f} Å | MHCχ1={e37['mhc_chi1_acc']*100:.2f}% | iface<2A={c_if} | intra<2A={c_in}", flush=True)
            bench_out["e2e_fresh_post2021_37_check"] = {
                "pep_ca_med": round(float(e37["pep_ca"]["median"]), 4),
                "pep_heavy_med": round(float(e37["pep_heavy"]["median"]), 4),
                "pep_chi1_pct": round(float(e37["pep_chi1_acc"] * 100), 2),
                "mhc_bb_med": round(float(e37["mhc_bb"]["median"]), 4),
                "mhc_chi1_pct": round(float(e37["mhc_chi1_acc"] * 100), 2),
                "iface_clashes_20": c_if,
                "intra_clashes_20": c_in,
            }

    report = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "af3_l40s_reference_s": 30.956,
        "prev_unoptimized_v5_b1_s": 8.97,
        "esmc_sdpa_bf16": esmc_res,
        "stage23_179_equivalence": {
            "total_s_b16": round(dt_s23, 3),
            "per_complex_ms": round(dt_s23 / 179 * 1000, 1),
            "iface_clashes_179": tot_if20,
            "intra_clashes_179": tot_intra,
            "post2021_37_fast_vs_frozen": {
                "pep_ca_med": [round(rep_fast["post2021_37"]["pep_ca"]["median"], 4), round(rep_ref["post2021_37"]["pep_ca"]["median"], 4)],
                "pep_heavy_med": [round(rep_fast["post2021_37"]["pep_heavy"]["median"], 4), round(rep_ref["post2021_37"]["pep_heavy"]["median"], 4)],
                "pep_chi1_pct": [round(rep_fast["post2021_37"]["pep_chi1_acc"] * 100, 2), round(rep_ref["post2021_37"]["pep_chi1_acc"] * 100, 2)],
                "mhc_bb_med": [round(rep_fast["post2021_37"]["mhc_bb"]["median"], 4), round(rep_ref["post2021_37"]["mhc_bb"]["median"], 4)],
                "mhc_chi1_pct": [round(rep_fast["post2021_37"]["mhc_chi1_acc"] * 100, 2), round(rep_ref["post2021_37"]["mhc_chi1_acc"] * 100, 2)],
            },
            "heldout_165_fast_vs_frozen": {
                "pep_ca_med": [round(rep_fast["heldout_165"]["pep_ca"]["median"], 4), round(rep_ref["heldout_165"]["pep_ca"]["median"], 4)],
                "pep_heavy_med": [round(rep_fast["heldout_165"]["pep_heavy"]["median"], 4), round(rep_ref["heldout_165"]["pep_heavy"]["median"], 4)],
                "pep_chi1_pct": [round(rep_fast["heldout_165"]["pep_chi1_acc"] * 100, 2), round(rep_ref["heldout_165"]["pep_chi1_acc"] * 100, 2)],
                "mhc_bb_med": [round(rep_fast["heldout_165"]["mhc_bb"]["median"], 4), round(rep_ref["heldout_165"]["mhc_bb"]["median"], 4)],
                "mhc_chi1_pct": [round(rep_fast["heldout_165"]["mhc_chi1_acc"] * 100, 2), round(rep_ref["heldout_165"]["mhc_chi1_acc"] * 100, 2)],
            },
        },
        "end_to_end_by_batch_size": bench_out,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nSAVED FULL BENCHMARK REPORT -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
