import os
"""Run finalized joint MHC+peptide PrismMHC-AA (v5_clashfree / FastPrismMHCEngine)
on all AS4.3 HLA-B*27:05 vs HLA-B*27:09 complexes + exact sanity check on test:8CX4."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(os.environ.get("PRISMMHC_JOINT_ROOT", "."))
OUT = Path(os.environ.get("PRISMMHC_AS43_OUT", Path.cwd() / "as43_b2709_out"))
os.chdir(ROOT)
for p in (
    str(Path(__file__).resolve().parents[2] / "structure_joint"),
    str(Path(__file__).resolve().parents[2] / "structure_joint/vendor"),
    str(Path(__file__).resolve().parents[2] / "structure_joint/vendor"),
    str(Path(__file__).resolve().parents[2] / "src"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_a2 import LockedTestA2Dataset
from path_a_geometry import restype_atom14_mask
from resolve_iface_clashes_torsion import _count_clashes_np
from prismmhc_fast_engine import FastPrismMHCEngine

AA = "ARNDCQEGHILKMFPSTWYV"
AA_MAP = {c: i for i, c in enumerate(AA)}


def extract_esmc_hidden(pairs, device):
    """Exact ESM-C-300M v12.slim.ckpt last-4-layer extractor matching build_data_v2.py."""
    from esm.models.esmc import ESMC
    from esm.tokenization import EsmSequenceTokenizer

    ck = torch.load(ROOT / "checkpoints/v12.slim.ckpt", map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    state = {
        k.replace("._orig_mod", "")[len("backbone."):]: v
        for k, v in sd.items()
        if k.replace("._orig_mod", "").startswith("backbone.")
        and not k.replace("._orig_mod", "").startswith("backbone.sequence_head.")
    }
    model = ESMC(d_model=960, n_heads=15, n_layers=30, tokenizer=EsmSequenceTokenizer(), use_flash_attn=False)
    model.sequence_head = torch.nn.Identity()
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval().requires_grad_(False)
    tok = model.tokenizer

    mhc_hs, pep_hs = [], []
    with torch.inference_mode():
        for mhc_seq, pep_seq in pairs:
            mhc_ids = tok.encode(mhc_seq[:346], add_special_tokens=False)
            pep_ids = tok.encode(pep_seq, add_special_tokens=False)
            token_ids = [tok.cls_token_id] + mhc_ids + [tok.chain_break_token_id] + pep_ids + [tok.eos_token_id]
            tokens = torch.tensor([token_ids], dtype=torch.long, device=device)
            valid_tok = tokens != tok.pad_token_id
            allowed = (valid_tok[:, :, None] == valid_tok[:, None, :])[:, None]
            x = model.embed(tokens)
            mh_layers, ph_layers = [], []
            pep_start = 1 + len(mhc_ids) + 1
            L = len(pep_ids)
            for li, block in enumerate(model.transformer.blocks):
                att = block.attn
                q, k, v = att.layernorm_qkv(x).chunk(3, -1)
                q, k = att.q_ln(q).to(q.dtype), att.k_ln(k).to(k.dtype)
                q, k = att._apply_rotary(q, k)
                b, l, d = q.shape
                h = att.n_heads
                q, k, v = [z.reshape(b, l, h, d // h).transpose(1, 2) for z in (q, k, v)]
                alpha = torch.nan_to_num(
                    ((q @ k.transpose(-1, -2)) / math.sqrt(d // h)).masked_fill(~allowed, float("-inf")).softmax(-1),
                    nan=0.0,
                )
                x = x + att.out_proj((alpha @ v).transpose(1, 2).reshape(b, l, d)) / block.scaling_factor
                x = x + block.ffn(x) / block.scaling_factor
                if li >= 26:
                    mh_180 = x[0, 1:181].to(torch.float16).cpu().numpy()
                    ph_15 = np.zeros((15, 960), np.float16)
                    ph_15[:L] = x[0, pep_start:pep_start + L].to(torch.float16).cpu().numpy()
                    mh_layers.append(mh_180)
                    ph_layers.append(ph_15)
            mhc_hs.append(np.stack(mh_layers, axis=0))
            pep_hs.append(np.stack(ph_layers, axis=0))
    del model
    torch.cuda.empty_cache()
    return np.stack(mhc_hs, axis=0), np.stack(pep_hs, axis=0)


class CustomA2Dataset:
    def __init__(self, mhc_h, pep_h, pep_rt, pep_len, mhc_rt, donor_idx, donor_atom14, donor_mask, donor_rt):
        self.mhc_h = mhc_h
        self.pep_h = pep_h
        self.pep_rt = pep_rt
        self.pep_len = pep_len
        self.mhc_rt = mhc_rt
        self.donor_idx = donor_idx
        self.donor_atom14 = donor_atom14
        self.donor_mask = donor_mask
        self.donor_rt = donor_rt
        self.mhc_valid = np.ones((len(pep_len), 180), dtype=bool)

    def collate(self, indices, device):
        idx = np.asarray(indices, dtype=np.int64)
        di = self.donor_idx[idx]
        L = self.pep_len[idx]
        pm = np.arange(15)[None, :] < L[:, None]
        prt = np.asarray(self.pep_rt[idx], dtype=np.int64)
        chem_pep = restype_atom14_mask[prt].astype(bool) & pm[:, :, None]
        sc_a14 = np.asarray(self.donor_atom14[di], dtype=np.float32)
        sc_msk = np.asarray(self.donor_mask[di], dtype=bool)
        batch_np = {
            "h_pep": np.asarray(self.pep_h[idx], dtype=np.float32),
            "h_mhc": np.asarray(self.mhc_h[idx], dtype=np.float32),
            "pep_mask": pm,
            "mhc_mask": np.asarray(self.mhc_valid[idx], dtype=bool),
            "chemical_mask": chem_pep,
            "restypes": prt,
            "mhc_restypes": np.asarray(self.mhc_rt[idx], dtype=np.int64),
            "donor_restypes": np.asarray(self.donor_rt[di], dtype=np.int64),
            "t_mhc_ca": sc_a14[:, :, 1, :].copy(),
            "scaffold_atom14_mhc": sc_a14,
            "scaffold_mask_mhc": sc_msk,
        }
        return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch_np.items()}


def main():
    t_start = time.time()
    device = torch.device("cuda:0")

    # 1. Exact B*27:05 & B*27:09 sequences from PrismMHC-AA training manifest
    recs = [json.loads(x) for x in (ROOT / "data/prepared/manifest.jsonl").read_text().splitlines()]
    s05 = [r for r in recs if r.get("allele") == "HLA-B*27:05" and r.get("kind") == "crystal"][0]["feature_input_sequence"]
    s09 = [r for r in recs if r.get("allele") == "HLA-B*27:09" and r.get("kind") == "crystal"][0]["feature_input_sequence"]
    assert s05[113] == "D" and s09[113] == "H"
    assert sum(a != b for a, b in zip(s05, s09)) == 1

    # Donors: 240 = B*27:05 (1HSA, D116), 135 = B*27:09 (1JGD, H116)
    donor_atom14 = np.load(ROOT / "data/joint_targets/donor_atom14.npy")
    donor_mask = np.load(ROOT / "data/joint_targets/donor_mask.npy")
    donor_rt = np.load(ROOT / "data/joint_targets/donor_restypes.npy")
    assert AA[int(donor_rt[240][113])] == "D"
    assert AA[int(donor_rt[135][113])] == "H"

    cases = [
        # (case_id, gene, peptide, allele, donor_idx, donor_label, mhc_seq, activity)
        ("B2705_YEIH",            "YEIH",     "LRVMMLAPF", "HLA-B*27:05", 240, "1HSA_D116", s05, "+"),
        ("B2705_PRPF3",           "PRPF3",    "TRLALIAPK", "HLA-B*27:05", 240, "1HSA_D116", s05, "+"),
        ("B2705_RNASEH2B",        "RNASEH2B", "GQVMVVAPR", "HLA-B*27:05", 240, "1HSA_D116", s05, "+"),
        ("B2709_native_YEIH",     "YEIH",     "LRVMMLAPF", "HLA-B*27:09", 135, "1JGD_H116", s09, "control"),
        ("B2709_native_PRPF3",    "PRPF3",    "TRLALIAPK", "HLA-B*27:09", 135, "1JGD_H116", s09, "+"),
        ("B2709_native_RNASEH2B", "RNASEH2B", "GQVMVVAPR", "HLA-B*27:09", 135, "1JGD_H116", s09, "-"),
        ("B2709_x2705_YEIH",      "YEIH",     "LRVMMLAPF", "HLA-B*27:09", 240, "1HSA_D116_cross", s09, "control"),
        ("B2709_x2705_PRPF3",     "PRPF3",    "TRLALIAPK", "HLA-B*27:09", 240, "1HSA_D116_cross", s09, "+"),
        ("B2709_x2705_RNASEH2B",  "RNASEH2B", "GQVMVVAPR", "HLA-B*27:09", 240, "1HSA_D116_cross", s09, "-"),
    ]

    print("Step 1: Extracting online ESM-C-300M v12.slim.ckpt hidden states...", flush=True)
    mhc_h, pep_h = extract_esmc_hidden([(c[6], c[2]) for c in cases], device)

    # Sanity check against locked_test_packed 8CX4 (which is B2705_YEIH!)
    ds_ref = LockedTestA2Dataset(ROOT)
    i8 = [k for k, r in enumerate(ds_ref.records) if r.get("pdb_id") == "8CX4"][0]
    mh_diff = float(np.abs(mhc_h[0].astype(np.float32) - ds_ref.mhc_h[i8].astype(np.float32)).max())
    ph_diff = float(np.abs(pep_h[0, :, :9].astype(np.float32) - ds_ref.pep_h[i8, :, :9].astype(np.float32)).max())
    print(f"  [8CX4 ESM-C Parity Check] max|dmhc_h|={mh_diff:.6f}, max|dpep_h|={ph_diff:.6f}", flush=True)

    N = len(cases)
    pep_rt = np.full((N, 15), 20, dtype=np.int64)
    pep_len = np.zeros(N, dtype=np.int64)
    mhc_rt = np.zeros((N, 180), dtype=np.int64)
    donor_idx = np.zeros(N, dtype=np.int64)
    for idx, c in enumerate(cases):
        pep = c[2]
        pep_len[idx] = len(pep)
        for j, ch in enumerate(pep):
            pep_rt[idx, j] = AA_MAP[ch]
        for j, ch in enumerate(c[6][:180]):
            mhc_rt[idx, j] = AA_MAP[ch]
        donor_idx[idx] = c[4]

    ds_custom = CustomA2Dataset(mhc_h, pep_h, pep_rt, pep_len, mhc_rt, donor_idx, donor_atom14, donor_mask, donor_rt)

    print("Step 2: Loading finalized joint MHC+peptide FastPrismMHCEngine (v5_clashfree)...", flush=True)
    # compile_flow=False avoids 60s torch.compile warmup for a 9-complex run while producing identical math
    eng = FastPrismMHCEngine(device="cuda:0", compile_flow=False)

    print("Step 3: Predicting all 9 AS4.3 complexes (joint MHC 180-res + 59 pocket SC + peptide + clash-free)...", flush=True)
    # Predict one-by-one with identical seed=42 per complex so pairs share exact flow noise!
    pep_out_all = np.zeros((N, 15, 14, 3), dtype=np.float32)
    mhc_out_all = np.zeros((N, 180, 14, 3), dtype=np.float32)
    records = []
    for idx, c in enumerate(cases):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        t0 = time.perf_counter()
        p_b, m_b, pdbs = eng.predict_batch(ds_custom, [idx], n_steps=20, n_samples=16, export_pdb=True)
        dt = time.perf_counter() - t0
        pep_out_all[idx] = p_b[0]
        mhc_out_all[idx] = m_b[0]
        L = int(pep_len[idx])
        c_if20, c_if16, _, _, c_intra = _count_clashes_np(p_b[0, :L], m_b[0], pep_rt[idx, :L], mhc_rt[idx], cutoff=2.0)
        pdb_path = OUT / "pdbs_v5cf" / f"{c[0]}.pdb"
        pdb_path.write_text(pdbs[0] + "\n")
        rec = {
            "case_id": c[0], "gene": c[1], "peptide": c[2], "allele": c[3],
            "donor_idx": c[4], "donor_label": c[5], "activity": c[7],
            "seconds": round(dt, 3), "iface_clashes_2A": int(c_if20), "intra_clashes_2A": int(c_intra),
            "pdb": str(pdb_path),
        }
        records.append(rec)
        print("  ", json.dumps(rec), flush=True)

    # Verify 8CX4 accuracy against experimental crystal target in locked_test_packed!
    from eval_a2_full import kabsch_align_and_rmsd
    # Quick direct check vs locked_test_packed 8CX4 crystal
    gt_p = np.asarray(ds_ref.pep_atom14[i8, :9], dtype=np.float32)
    gt_m = np.asarray(ds_ref.mhc_atom14[i8], dtype=np.float32)
    gt_m_obs = np.asarray(ds_ref.mhc_obs[i8], dtype=bool)
    # Kabsch align pred MHC CA (180) onto crystal MHC CA
    def kabsch(P, Q):
        cP, cQ = P.mean(0), Q.mean(0)
        H = (P - cP).T @ (Q - cQ)
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
        R = Vt.T @ D @ U.T
        return R, cP, cQ
    ok_ca = gt_m_obs[:, 1]
    R, cP, cQ = kabsch(mhc_out_all[0, ok_ca, 1], gt_m[ok_ca, 1])
    p_al = (pep_out_all[0, :9] - cP) @ R.T + cQ
    m_al = (mhc_out_all[0] - cP) @ R.T + cQ
    ca_rmsd = float(np.sqrt(((p_al[:, 1] - gt_p[:, 1]) ** 2).sum(-1).mean()))
    mbb_rmsd = float(np.sqrt(((m_al[ok_ca, 1] - gt_m[ok_ca, 1]) ** 2).sum(-1).mean()))
    print(f"  [8CX4 Crystal Check] B2705_YEIH vs 8CX4 crystal: pep_CA={ca_rmsd:.4f} A, mhc_CA180={mbb_rmsd:.4f} A", flush=True)

    np.savez(
        OUT / "v5cf_predictions.npz",
        case_ids=np.array([c[0] for c in cases]),
        genes=np.array([c[1] for c in cases]),
        peptides=np.array([c[2] for c in cases]),
        alleles=np.array([c[3] for c in cases]),
        donor_idx=donor_idx,
        donor_labels=np.array([c[5] for c in cases]),
        activities=np.array([c[7] for c in cases]),
        pep_atom14=pep_out_all,
        mhc_atom14=mhc_out_all,
        pep_rt=pep_rt,
        pep_len=pep_len,
        mhc_rt=mhc_rt,
    )
    (OUT / "v5cf_run_summary.json").write_text(json.dumps({
        "esmc_8cx4_max_dmhc_h": mh_diff,
        "esmc_8cx4_max_dpep_h": ph_diff,
        "check_8cx4_pep_ca_A": round(ca_rmsd, 4),
        "check_8cx4_mhc_ca180_A": round(mbb_rmsd, 4),
        "total_seconds": round(time.time() - t_start, 2),
        "records": records,
    }, indent=2) + "\n")
    print(f"ALL 9 JOINT MHC+PEPTIDE PRISMMHC-AA (v5_clashfree) PREDICTIONS COMPLETE in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
