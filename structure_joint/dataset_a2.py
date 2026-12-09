"""Zero-metadata-overhead GPFS memory-mapped dataset for PrismMHC-Joint-A2 4-GPU DDP training."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "inherited_code/vendor"))
from path_a_geometry import restype_atom14_mask


class JointA2Dataset:
    def __init__(self, gpfs_root):
        self.root = Path(gpfs_root)
        self.prep_dir = self.root / "data/prepared"
        self.jt_dir = self.root / "data/joint_targets"
        self.fp_dir = self.root / "data/features_packed"

        self.records = [json.loads(x) for x in (self.prep_dir / "manifest.jsonl").read_text().splitlines()]
        self.audit = json.loads((self.jt_dir / "AUDIT.json").read_text())
        self.contact_idx = list(self.audit["union_contact_idx"])

        # All arrays memory-mapped directly from contiguous GPFS .npy files
        self.mhc_h = np.load(self.fp_dir / "mhc_h.npy", mmap_mode="r")
        self.pep_h = np.load(self.fp_dir / "pep_h.npy", mmap_mode="r")
        self.pep_atom14 = np.load(self.jt_dir / "pep_atom14.npy", mmap_mode="r")
        self.pep_obs = np.load(self.jt_dir / "pep_obs.npy", mmap_mode="r")
        self.pep_rt = np.load(self.jt_dir / "pep_restypes.npy", mmap_mode="r")
        self.mhc_atom14 = np.load(self.jt_dir / "mhc_atom14.npy", mmap_mode="r")
        self.mhc_obs = np.load(self.jt_dir / "mhc_obs.npy", mmap_mode="r")
        self.mhc_rt = np.load(self.jt_dir / "mhc_restypes.npy", mmap_mode="r")
        self.donor_idx = np.load(self.jt_dir / "donor_idx.npy", mmap_mode="r")
        self.quality = np.load(self.jt_dir / "quality.npy", mmap_mode="r")
        self.mhc_valid = np.load(self.jt_dir / "mhc_valid.npy", mmap_mode="r")
        self.pep_len = np.load(self.jt_dir / "pep_len.npy", mmap_mode="r")
        self.donor_atom14 = np.load(self.jt_dir / "donor_atom14.npy", mmap_mode="r")
        self.donor_mask = np.load(self.jt_dir / "donor_mask.npy", mmap_mode="r")
        self.donor_rt = np.load(self.jt_dir / "donor_restypes.npy", mmap_mode="r")

        self.pools = {}
        for split in ("train", "validation"):
            for kind in ("crystal", "boltz"):
                self.pools[(kind, split)] = np.array([
                    i for i, r in enumerate(self.records)
                    if r["kind"] == kind and r["split"] == split
                ], dtype=np.int64)

    def collate(self, indices, device):
        idx = np.asarray(indices, dtype=np.int64)
        B = len(idx)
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
        }
        return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch_np.items()}


class LockedTestA2Dataset:
    def __init__(self, gpfs_root):
        self.root = Path(gpfs_root)
        self.jt_dir = self.root / "data/joint_targets"
        self.ev_dir = self.root / "eval/locked_test_packed"
        self.records = [json.loads(x) for x in (self.ev_dir / "manifest.jsonl").read_text().splitlines()]
        self.mhc_h = np.load(self.ev_dir / "mhc_h.npy", mmap_mode="r")
        self.pep_h = np.load(self.ev_dir / "pep_h.npy", mmap_mode="r")
        self.pep_atom14 = np.load(self.ev_dir / "pep_atom14.npy", mmap_mode="r")
        self.pep_obs = np.load(self.ev_dir / "pep_obs.npy", mmap_mode="r")
        self.pep_rt = np.load(self.ev_dir / "pep_restypes.npy", mmap_mode="r")
        self.mhc_atom14 = np.load(self.ev_dir / "mhc_atom14.npy", mmap_mode="r")
        self.mhc_obs = np.load(self.ev_dir / "mhc_obs.npy", mmap_mode="r")
        self.mhc_rt = np.load(self.ev_dir / "mhc_restypes.npy", mmap_mode="r")
        self.mhc_valid = np.load(self.ev_dir / "mhc_valid.npy", mmap_mode="r")
        self.donor_idx = np.load(self.ev_dir / "donor_idx.npy", mmap_mode="r")
        self.pep_len = np.load(self.ev_dir / "pep_len.npy", mmap_mode="r")
        self.donor_atom14 = np.load(self.jt_dir / "donor_atom14.npy", mmap_mode="r")
        self.donor_mask = np.load(self.jt_dir / "donor_mask.npy", mmap_mode="r")
        self.donor_rt = np.load(self.jt_dir / "donor_restypes.npy", mmap_mode="r")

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
        }
        return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch_np.items()}
