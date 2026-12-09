"""Zero-metadata-overhead GPFS memmap dataset for Stage 1.5 / Stage 2 / Stage 3 (data_v2).

Supports length-balanced and full-all-atom-sidechain-aware sampling while keeping
the exact frozen validation split (28 crystal + 987 Boltz) and 568 training-only donors.
"""
from pathlib import Path
import collections
import json
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "inherited_code/vendor"))
from path_a_geometry import restype_atom14_mask


# Target peptide-length sampling weights for length-balanced Boltz & crystal sampling
# Prevents L9/L13 dominance and directly lifts L8/L10/L11/L12 generalization.
BOLTZ_LEN_WEIGHTS = {8: 0.12, 9: 0.34, 10: 0.18, 11: 0.18, 12: 0.14, 13: 0.04}
CRYSTAL_LEN_WEIGHTS = {8: 0.14, 9: 0.44, 10: 0.20, 11: 0.12, 12: 0.06, 13: 0.04}


class JointA2DatasetV2:
    def __init__(self, gpfs_root):
        self.root = Path(gpfs_root)
        self.v2_dir = self.root / "data_v2"
        self.records = [json.loads(x) for x in (self.v2_dir / "manifest.jsonl").read_text().splitlines()]
        self.audit = json.loads((self.v2_dir / "AUDIT.json").read_text())
        self.audit_v2 = json.loads((self.v2_dir / "AUDIT_V2.json").read_text())
        self.contact_idx = list(self.audit["union_contact_idx"])

        self.mhc_h = np.load(self.v2_dir / "mhc_h.npy", mmap_mode="r")
        self.pep_h = np.load(self.v2_dir / "pep_h.npy", mmap_mode="r")
        self.pep_atom14 = np.load(self.v2_dir / "pep_atom14.npy", mmap_mode="r")
        self.pep_obs = np.load(self.v2_dir / "pep_obs.npy", mmap_mode="r")
        self.pep_rt = np.load(self.v2_dir / "pep_restypes.npy", mmap_mode="r")
        self.mhc_atom14 = np.load(self.v2_dir / "mhc_atom14.npy", mmap_mode="r")
        self.mhc_obs = np.load(self.v2_dir / "mhc_obs.npy", mmap_mode="r")
        self.mhc_rt = np.load(self.v2_dir / "mhc_restypes.npy", mmap_mode="r")
        self.mhc_valid = np.load(self.v2_dir / "mhc_valid.npy", mmap_mode="r")
        self.donor_idx = np.load(self.v2_dir / "donor_idx.npy", mmap_mode="r")
        self.pep_len = np.load(self.v2_dir / "pep_len.npy", mmap_mode="r")
        self.quality = np.load(self.v2_dir / "quality.npy", mmap_mode="r")
        self.has_full_sc = np.load(self.v2_dir / "has_full_sc.npy", mmap_mode="r")
        self.donor_atom14 = np.load(self.v2_dir / "donor_atom14.npy", mmap_mode="r")
        self.donor_mask = np.load(self.v2_dir / "donor_mask.npy", mmap_mode="r")
        self.donor_rt = np.load(self.v2_dir / "donor_restypes.npy", mmap_mode="r")

        # Standard pools
        self.pools = {}
        for split in ("train", "validation"):
            for kind in ("crystal", "boltz"):
                self.pools[(kind, split)] = np.array([
                    i for i, r in enumerate(self.records)
                    if r["kind"] == kind and r["split"] == split
                ], dtype=np.int64)
            self.pools[("boltz_fullsc", split)] = np.array([
                i for i, r in enumerate(self.records)
                if r["kind"] == "boltz" and r["split"] == split and r["has_full_sc"]
            ], dtype=np.int64)

        # Length-bucketed training pools for clean length-balanced sampling
        self.len_pools = {}
        for pname in ("crystal", "boltz", "boltz_fullsc"):
            buckets = collections.defaultdict(list)
            for idx in self.pools[(pname, "train")]:
                L = int(self.pep_len[idx])
                key = min(max(L, 8), 13)
                buckets[key].append(int(idx))
            self.len_pools[pname] = {k: np.asarray(v, dtype=np.int64) for k, v in sorted(buckets.items())}

    def sample_length_balanced(self, pool_name, n, rng, len_weights=None):
        """Sample n indices from pool_name stratified by peptide length."""
        buckets = self.len_pools[pool_name]
        w_map = len_weights if len_weights is not None else (
            CRYSTAL_LEN_WEIGHTS if pool_name == "crystal" else BOLTZ_LEN_WEIGHTS
        )
        keys = [k for k in sorted(buckets.keys()) if len(buckets[k]) > 0]
        probs = np.array([w_map.get(k, 0.02) for k in keys], dtype=np.float64)
        probs /= probs.sum()
        chosen_lens = rng.choice(keys, size=n, p=probs)
        out = []
        for L in chosen_lens:
            arr = buckets[int(L)]
            out.append(int(arr[rng.integers(len(arr))]))
        return out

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
            "target_atom14": np.asarray(self.pep_atom14[idx], dtype=np.float32),
            "observed_mask": np.asarray(self.pep_obs[idx], dtype=bool),
            "mhc_target_atom14": np.asarray(self.mhc_atom14[idx], dtype=np.float32),
            "mhc_observed_mask": np.asarray(self.mhc_obs[idx], dtype=bool),
            "quality": np.asarray(self.quality[idx], dtype=np.float32),
            "pep_len": np.asarray(L, dtype=np.int64),
            "has_full_sc": np.asarray(self.has_full_sc[idx], dtype=bool),
        }
        return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch_np.items()}
