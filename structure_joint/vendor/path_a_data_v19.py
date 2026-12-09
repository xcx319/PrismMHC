"""V19 datasets: distilled all-atom (phase3 npz) + crystal all-atom (PDB +
scaffold-bank MHC + cached ESM-C). collate_v19 unifies them.

Anti-leakage: MHC input is ALWAYS the per-allele canonical scaffold from the
frozen bank, never the cognate crystal MHC. Crystal samples contribute the
peptide all-atom label only. Scaffold corruption is applied during training.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from path_a_geometry import (restype_name_to_atom14_names, restype_3to1,
                              restype_order, restype_atom14_mask)

BASE = Path(os.environ.get("PRISMMHC_DATA_ROOT", Path(__file__).resolve().parents[2]))
GROOVE_LEN = 180
MAX_PEP = 15
N_GROOVE = 24
MAX_TEACHERS = 4
THREE = {v: k for k, v in restype_3to1.items()}

# top-24 recurrent peptide-contact MHC residues (data-driven; falls back to
# the 34 NetMHCpan pocket positions truncated to 24 here, refined later).
GROOVE_IDX = np.array([7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73,
                       74, 76, 77, 80, 81, 84, 95, 97, 99, 114, 116, 123],
                      dtype=np.int64)


def _scaffold_bank():
    # PMHC_BANK=expanded -> 189-allele bank (14 curated + 175 distill-derived) so
    # B2/canon can use ALL distill alleles, not just the 14 curated. Same schema.
    name = ("scaffold_bank_expanded.npz"
            if os.environ.get("PMHC_BANK") == "expanded"
            else "scaffold_bank.npz")
    d = np.load(BASE / "results/phase3_distill" / name, allow_pickle=True)
    bank = {}
    for k in d.files:
        if k.endswith("__atom14"):
            al = k[:-len("__atom14")]
            bank[al] = (d[f"{al}__atom14"], d[f"{al}__mask"])
    return bank


def _pad_h(h, L):
    out = np.zeros((h.shape[0], L, 960), np.float16)
    k = min(h.shape[1], L)
    out[:, :k] = h[:, :k]
    return out


# --- all-allele support: nearest-allele scaffold fallback (the MHC-I groove backbone
# is conserved ~0.46A allele-to-allele, so any allele can borrow the closest bank
# allele's template; the ESM-C of the ACTUAL allele still drives specificity). Enable
# with PMHC_NEAREST_SCAFFOLD=1 -> the model serves ANY HLA allele. ---
_ALLELE_SEQS = None


def _allele_seq_map():
    global _ALLELE_SEQS
    if _ALLELE_SEQS is None:
        import pandas as _pd
        s = _pd.read_csv(BASE / "data/seqs_normalized.csv", header=None, names=["mhc", "seq"])
        _ALLELE_SEQS = dict(zip(s.mhc, s.seq))
    return _ALLELE_SEQS


def _nearest_bank_allele(allele, bank):
    """closest bank allele by sequence identity (None if unknown allele)."""
    seqs = _allele_seq_map()
    qs = seqs.get(allele)
    if qs is None:
        return None
    best, bi = None, -1.0
    for al in bank:
        s = seqs.get(al)
        if s is None:
            continue
        n = min(len(qs), len(s))
        if n < 250:
            continue
        idn = sum(a == b for a, b in zip(qs[:n], s[:n])) / n
        if idn > bi:
            bi, best = idn, al
    return best


def _robust_scaffold_map(cr_ca, pep_a14, pep_msk, sc_ca):
    """Map a crystal peptide into the served-scaffold frame for ANY allele, without a
    per-allele medoid: structure-align the crystal MHC groove Cα to the served scaffold
    Cα by the best registration offset (the MHC-I groove is co-linear+conserved), then
    apply that rigid transform to the peptide. Robust to numbering offsets (GS/H leader,
    signal peptide). Returns mapped peptide atom14 or None."""
    cr_ca = np.asarray(cr_ca, np.float32)
    sc_ca = np.asarray(sc_ca, np.float32)
    Ns = len(sc_ca)
    if len(cr_ca) < 100 or Ns < 100:
        return None
    best, best_rmsd = None, 1e18
    max_off = max(1, len(cr_ca) - Ns + 1)
    for off in range(0, min(40, max_off)):
        n = min(len(cr_ca) - off, Ns)
        if n < 100:
            continue
        P, Q = cr_ca[off:off + n], sc_ca[:n]
        try:
            R, cp, cq = _kabsch_np(P, Q)
        except Exception:
            continue
        rmsd = float(np.sqrt((((P - cp) @ R.T + cq - Q) ** 2).sum(-1).mean()))
        if rmsd < best_rmsd:
            best_rmsd, best = rmsd, (R, cp, cq)
    if best is None or best_rmsd > 8.0:          # >8A = no real correspondence
        return None
    R, cp, cq = best
    return (((pep_a14.reshape(-1, 3) - cp) @ R.T + cq)
            .reshape(pep_a14.shape).astype(np.float32)) * pep_msk[..., None]


class DistilledAllAtomDataset(torch.utils.data.Dataset):
    """phase3_distill/allatom_cache/*.npz — already in target schema."""

    def __init__(self, cache_dir, q_min=0.0, teacher_sidecar_csv="",
                 teacher_mode="replace"):
        self.files = sorted(Path(cache_dir).glob("*.npz"))
        self.teacher_mode = teacher_mode
        self.teacher_sidecars_by_pid = {}
        if teacher_sidecar_csv:
            import csv
            for row in csv.DictReader(open(teacher_sidecar_csv)):
                if str(row.get("status", "")) != "ok":
                    continue
                pid = row.get("pid")
                sidecar = row.get("sidecar")
                if not pid or not sidecar:
                    continue
                sf = Path(sidecar)
                if sf.exists():
                    qw = 1.0
                    for key in ("teacher_quality_weight", "teacher_weight",
                                "quality_weight"):
                        if row.get(key, "") != "":
                            try:
                                qw = float(row[key])
                            except Exception:
                                qw = 1.0
                            break
                    qw = max(0.05, min(1.0, qw))
                    self.teacher_sidecars_by_pid.setdefault(str(pid), []).append((sf, qw))
        # SC1: optional full-sidechain overlay. If PMHC_SC_SIDECAR is set, the
        # peptide atom14 / mask / res_types are replaced per-pid by the
        # Boltz-2-sidechain sidecar (rebuild_distill_sidechains.py), so distill
        # targets carry full sidechains instead of backbone+CB only.
        sc = os.environ.get("PMHC_SC_SIDECAR", "")
        self.sidecar = Path(sc) if sc else None
        aux_sc = os.environ.get("PMHC_SC_AUX_SIDECAR", "")
        self.aux_sidecar = Path(aux_sc) if aux_sc else None
        self.weight_by_pid = {}
        wf = os.environ.get("PMHC_DISTILL_WEIGHT_CSV", "")
        if wf:
            import csv
            with open(wf) as fh:
                for row in csv.DictReader(fh):
                    pid = row.get("pid")
                    if not pid:
                        continue
                    try:
                        self.weight_by_pid[str(pid)] = float(
                            row.get("weight", row.get("distill_weight", 1.0)))
                    except Exception:
                        pass
        if q_min > 0:
            keep = []
            for f in self.files:
                try:
                    if float(np.load(f, allow_pickle=True)["q_score"]) >= q_min:
                        keep.append(f)
                except Exception:
                    pass
            self.files = keep
        # CANON-MHC fix (2026-06-09): train/eval MHC consistency. Distill normally
        # feeds the per-complex Boltz (induced-fit) MHC, but inference feeds the
        # canonical per-allele scaffold -> mismatch that costs long peptides ~+0.88Å.
        # When PMHC_CANON_MHC=1, feed the canonical scaffold MHC and Kabsch-map the
        # Boltz peptide target into that scaffold frame (matches the eval contract).
        # Restricts to scaffold-bank alleles (only those have a canonical scaffold).
        self.canon_mhc = os.environ.get("PMHC_CANON_MHC", "") == "1"
        # B2 induced-fit: also emit the COGNATE (Boltz) MHC atom14 aligned into the
        # canonical scaffold frame as the groove-sidechain FM target. Needs canon_mhc.
        self.b2 = os.environ.get("PMHC_B2", "") == "1"
        if self.b2:
            self.canon_mhc = True
        if self.canon_mhc:
            self.bank = _scaffold_bank()
            keep = []
            for f in self.files:
                try:
                    if str(np.load(f, allow_pickle=True)["allele"]) in self.bank:
                        keep.append(f)
                except Exception:
                    pass
            self.files = keep
            print(f"[canon_mhc] restricted distill to {len(self.files)} "
                  f"bank-allele files", flush=True)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        try:
            d = np.load(self.files[i], allow_pickle=True)
            Lp = int(d["pep_len"])
        except Exception:
            return None   # corrupt/partial npz -> skip (collate_v19 drops None)
        pep_a14 = d["pep_atom14"].astype(np.float32)
        pep_msk = d["pep_atom14_mask"]
        res_pep = d["res_types_pep"].astype(np.int64)
        teacher_used = False
        teacher_sidecars = self.teacher_sidecars_by_pid.get(str(d["pid"]), [])
        teacher_a14_multi = np.zeros((MAX_TEACHERS,) + pep_a14.shape,
                                     dtype=np.float32)
        teacher_msk_multi = np.zeros((MAX_TEACHERS,) + pep_msk.shape,
                                     dtype=bool)
        teacher_weight_multi = np.zeros((MAX_TEACHERS,), dtype=np.float32)
        teacher_res = []
        teacher_count = 0
        for item in teacher_sidecars[:MAX_TEACHERS]:
            if isinstance(item, tuple):
                sf, teacher_qw = item
            else:
                sf, teacher_qw = item, 1.0
            sc = np.load(sf, allow_pickle=True)
            teacher_a14_multi[teacher_count] = sc["pep_atom14"].astype(np.float32)
            teacher_msk_multi[teacher_count] = sc["pep_atom14_mask"].astype(bool)
            teacher_weight_multi[teacher_count] = float(teacher_qw)
            teacher_res.append(sc["res_types_pep"].astype(np.int64))
            teacher_count += 1
        if teacher_count > 0 and self.teacher_mode == "replace":
            j = np.random.randint(teacher_count)
            pep_a14 = teacher_a14_multi[j].copy()
            pep_msk = teacher_msk_multi[j].copy()
            res_pep = teacher_res[j]
            teacher_used = True
        if self.sidecar is not None:
            sf = self.sidecar / f"{str(d['pid'])}.npz"
            if sf.exists():
                sc = np.load(sf, allow_pickle=True)
                pep_a14 = sc["pep_atom14"].astype(np.float32)
                pep_msk = sc["pep_atom14_mask"]
                res_pep = sc["res_types_pep"].astype(np.int64)
                teacher_used = False
        sidecar_a14 = np.zeros_like(pep_a14, dtype=np.float32)
        sidecar_msk = np.zeros_like(pep_msk, dtype=bool)
        if self.aux_sidecar is not None:
            sf = self.aux_sidecar / f"{str(d['pid'])}.npz"
            if sf.exists():
                sc = np.load(sf, allow_pickle=True)
                aux_a14 = sc["pep_atom14"].astype(np.float32)
                aux_msk = sc["pep_atom14_mask"].astype(bool)
                # Auxiliary target supervises only atoms newly supplied by the
                # sidecar, leaving the cache's backbone/CB targets untouched.
                sidecar_a14 = aux_a14
                sidecar_msk = aux_msk & ~pep_msk.astype(bool)
        mhc_atom14_out = d["mhc_atom14"].astype(np.float32)
        mhc_mask_out = d["mhc_atom14_mask"]
        mhc_len_out = int(d["mhc_len"])
        cognate_mhc = np.zeros((GROOVE_LEN, 14, 3), np.float32)
        cognate_msk = np.zeros((GROOVE_LEN, 14), bool)
        has_cognate = 0
        if getattr(self, "canon_mhc", False) and str(d["allele"]) in self.bank:
            sc_a14, sc_m = self.bank[str(d["allele"])]
            sc_a14 = sc_a14.astype(np.float32)
            bm = d["mhc_atom14_mask"][:, 1].astype(bool)
            cm = sc_m[:, 1].astype(bool)
            both = bm & cm
            if int(both.sum()) >= 20:
                # Kabsch: Boltz MHC Cα -> canonical scaffold Cα (same 180-groove
                # indexing); apply to the Boltz peptide target so it lives in the
                # canonical frame. Then serve the canonical scaffold as the MHC.
                R, cp, cq = _kabsch_np(d["mhc_atom14"][both, 1].astype(np.float32),
                                       sc_a14[both, 1])
                flat = pep_a14.reshape(-1, 3)
                pep_a14 = (((flat - cp) @ R.T + cq).reshape(pep_a14.shape)
                           .astype(np.float32) * pep_msk[..., None])
                mhc_atom14_out = sc_a14
                mhc_mask_out = sc_m
                mhc_len_out = int(cm.sum())
                if self.b2:
                    # cognate (Boltz) MHC -> canonical frame = the induced-fit target
                    cogf = d["mhc_atom14"].astype(np.float32).reshape(-1, 3)
                    cognate_mhc = (((cogf - cp) @ R.T + cq)
                                   .reshape(d["mhc_atom14"].shape).astype(np.float32))
                    cognate_msk = d["mhc_atom14_mask"].astype(bool)
                    has_cognate = 1
        if self.b2 and not has_cognate:
            # canonical alignment failed -> would contaminate with the cognate
            # frame; drop the sample (collate_v19 skips None). (Codex bug #4)
            return None
        return {
            "pid": str(d["pid"]),
            "h_pep": d["pep_h"].astype(np.float32),
            "h_mhc": d["mhc_h"].astype(np.float32),
            "t_mhc_ca": mhc_atom14_out[:, 1].astype(np.float32),
            "true_pep_atom14": pep_a14,
            "sidecar_pep_atom14": sidecar_a14,
            "sidecar_pep_atom14_mask": sidecar_msk,
            # distill peptide & MHC are from the SAME Boltz2 frame -> already
            # consistent with the fed MHC, so scaffold-frame label == label.
            "true_pep_atom14_scaf": pep_a14,
            "pep_atom14_mask": pep_msk,
            "res_types_pep": res_pep,
            "pep_mask": (np.arange(MAX_PEP) < Lp),
            "mhc_mask": (np.arange(GROOVE_LEN) < mhc_len_out),
            "scaffold_atom14_mhc": mhc_atom14_out,
            "scaffold_mask_mhc": mhc_mask_out,
            **({"cognate_mhc_atom14": cognate_mhc,
                "cognate_mhc_atom14_mask": cognate_msk,
                "has_cognate": np.int64(has_cognate)} if self.b2 else {}),
            "res_types_mhc": d["res_types_mhc"].astype(np.int64),
            "q_score": float(d["q_score"]),
            "distill_weight": float(self.weight_by_pid.get(str(d["pid"]), 1.0)),
            "teacher_sidecar_used": teacher_used,
            "teacher_pep_atom14_multi": teacher_a14_multi,
            "teacher_pep_atom14_mask_multi": teacher_msk_multi,
            "teacher_quality_weight_multi": teacher_weight_multi,
            "teacher_target_count": teacher_count,
            "source": "distill",
        }


def _pep_atom14_from_pdb(pdb, chain, L):
    per, order = {}, []
    for ln in open(pdb):
        if not ln.startswith("ATOM") or ln[21] != chain:
            continue
        # altLoc: keep default (' ') and primary 'A' only; reject 'B'/'C'/...
        alt = ln[16] if len(ln) > 16 else " "
        if alt not in (" ", "A"):
            continue
        rn, rs, an = ln[17:20].strip(), int(ln[22:26]), ln[12:16].strip()
        try:
            xyz = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
        except ValueError:
            continue
        if rs not in per:
            per[rs] = (rn, {}); order.append(rs)
        if an in per[rs][1]:
            continue   # first conformer wins (deterministic w/ altLoc filter)
        per[rs][1][an] = xyz
    order = sorted(order)[:L]
    a14 = np.zeros((MAX_PEP, 14, 3), np.float32)
    msk = np.zeros((MAX_PEP, 14), bool)
    rt = np.full(MAX_PEP, 20, np.int64)
    for i, rs in enumerate(order):
        rn, atoms = per[rs]            # rn = 3-letter resname (e.g. "TRP")
        # FIX (2026-05-30): the previous code went THREE.get(rn) (a 1->3
        # letter map applied to a 3-letter key, always "X") and then
        # restype_3to1.get(one) (3->1 map applied to a 1-letter key, always
        # "UNK"), so EVERY residue degraded to the UNK atom14 layout
        # [N,CA,C,O,CB] — sidechains were never loaded or supervised.
        # Correct: use restype_3to1 for the 1-letter restype index, and key
        # restype_name_to_atom14_names directly by the 3-letter resname.
        one = restype_3to1.get(rn, "X")
        rt[i] = restype_order.get(one, 20)
        names = restype_name_to_atom14_names.get(
            rn, restype_name_to_atom14_names["UNK"])
        for ai, nm in enumerate(names):
            if nm and nm in atoms:
                a14[i, ai] = atoms[nm]
                msk[i, ai] = True
    return a14, msk, rt, len(order)


def _kabsch_np(P, Q):
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cp, cq


def _crystal_mhc_ca(pdb, chain, n=GROOVE_LEN):
    cas = []
    seen = set()
    for ln in open(pdb):
        if ln.startswith("ATOM") and ln[21] == chain and ln[12:16].strip() == "CA":
            alt = ln[16] if len(ln) > 16 else " "
            if alt not in (" ", "A"):
                continue
            try:
                rs = int(ln[22:26])
            except ValueError:
                continue
            if rs in seen:
                continue
            seen.add(rs)
            try:
                cas.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                pass
    return np.array(cas[:n], np.float32)


class CrystalAllAtomDataset(torch.utils.data.Dataset):
    """Crystal peptide atom14 label + scaffold-bank MHC + cached ESM-C.

    Codex repair: the crystal peptide is in CRYSTAL frame but the model is fed
    the SCAFFOLD MHC. We Kabsch-align crystal-MHC-CA -> scaffold-MHC-CA (same
    allele, near-identical backbone) and apply that transform to the crystal
    peptide -> `true_pep_atom14_scaf` (label for the non-invariant pose losses)."""

    def __init__(self, df, hidden_dir, pdb_dir, corrected_scaf=False):
        # corrected_scaf (Codex frozen plan, default OFF -> exact legacy
        # behavior): use the correspondence-aware groove-only MHC->scaffold
        # transform + geometry chain reassignment (path_a_label_fix). Fixes
        # the 64/330 off-groove label-pipeline bug; validated PASS by
        # path_a_label_fix_validate.py. Old naive-index path preserved.
        self.df = df.reset_index(drop=True)
        self.hidden_dir = Path(hidden_dir)
        self.pdb_dir = Path(pdb_dir)
        self.bank = _scaffold_bank()
        self.corrected_scaf = corrected_scaf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        pid, allele, pep = r["pdb_id"], r["allele"], r["peptide"]
        sc_allele = allele
        if allele not in self.bank:
            if os.environ.get("PMHC_NEAREST_SCAFFOLD"):       # all-allele support
                sc_allele = _nearest_bank_allele(allele, self.bank)
                if sc_allele is None:
                    return None
            else:
                return None
        hf = self.hidden_dir / f"{pid}_h.npz"
        pf = self.pdb_dir / f"{pid}.pdb"
        if not (hf.exists() and pf.exists()):
            return None
        hd = np.load(hf, allow_pickle=True)
        mhc_h = hd["mhc_h"].astype(np.float32)
        pep_h = hd["pep_h"].astype(np.float32)
        L = len(pep)
        a14, msk, rt, nres = _pep_atom14_from_pdb(pf, r.get("pep_chain", "C"), L)
        if nres < L:
            return None
        sc_a14, sc_m = self.bank[sc_allele]               # sc_allele=allele, or nearest (fallback)
        rt_mhc = np.full(GROOVE_LEN, 20, np.int64)  # placeholder; not used in loss
        # --- scaffold-frame peptide label ---
        a14_scaf = a14.copy()
        if self.corrected_scaf:
            # Codex-adjudicated fix (2026-05-18): the metadata pep_chain is
            # WRONG for the off-groove cases, so re-extract the peptide from
            # the GEOMETRY chain and transform THAT onto the served
            # bank/medoid scaffold; override a14/msk/rt consistently so the
            # whole record is internally coherent. Legacy
            # corrected_scaf_label retained in path_a_label_fix (superseded).
            try:
                from path_a_label_fix import corrected_scaf_label_geom
                a14g, a14g_scaf, mskg, rtg, nresg, _info = \
                    corrected_scaf_label_geom(
                        str(pf), allele, L,
                        r.get("mhc_chain", "A"), r.get("pep_chain", "C"))
                if _info["status"] == "ok" and nresg >= L:
                    a14, msk, rt = a14g, mskg, rtg
                    a14_scaf = a14g_scaf
                else:
                    a14_scaf = a14.copy()      # flagged -> raw (excluded)
                    if os.environ.get("PMHC_NEAREST_SCAFFOLD"):
                        # all-allele: no per-allele medoid -> robust structure-align the
                        # crystal MHC groove to the SERVED scaffold, map the peptide.
                        try:
                            cr_ca = _crystal_mhc_ca(pf, r.get("mhc_chain", "A"))
                            mapped = _robust_scaffold_map(
                                cr_ca, a14, msk, sc_a14[sc_m[:, 1].astype(bool), 1])
                            if mapped is not None:
                                a14_scaf = mapped
                        except Exception:
                            pass
            except Exception:
                a14_scaf = a14.copy()
        else:
            # Legacy naive index-order Kabsch (preserved; known 64/330 bug).
            try:
                xtal_ca = _crystal_mhc_ca(pf, r.get("mhc_chain", "A"))
                sc_ca = sc_a14[sc_m[:, 1].astype(bool), 1]
                k = min(len(xtal_ca), len(sc_ca))
                if k >= 20:
                    R, cp, cq = _kabsch_np(xtal_ca[:k], sc_ca[:k])
                    flat = a14.reshape(-1, 3)
                    a14_scaf = ((flat - cp) @ R.T + cq).reshape(a14.shape).astype(np.float32)
                    a14_scaf = a14_scaf * msk[..., None]
            except Exception:
                pass
        # FIX-REG: served scaffold MHC to H-start (drop GS leader) so crystal
        # training matches distill's H-start ESM-C↔coord registration. Label
        # (a14_scaf, absolute scaffold frame) is unchanged — only the FED MHC is
        # re-indexed. Distill already H-start, so only crystal needs this.
        _sh = int(os.environ.get("PMHC_MHC_SHIFT", "0"))
        if _sh:
            _a = np.zeros_like(sc_a14); _mk = np.zeros_like(sc_m)
            _a[:GROOVE_LEN - _sh] = sc_a14[_sh:]
            _mk[:GROOVE_LEN - _sh] = sc_m[_sh:]
            sc_a14, sc_m = _a, _mk
        return {
            "pid": pid,
            "h_pep": _pad_h(pep_h, MAX_PEP),
            "h_mhc": _pad_h(mhc_h, GROOVE_LEN),
            "t_mhc_ca": sc_a14[:, 1].astype(np.float32),
            "true_pep_atom14": a14,
            "sidecar_pep_atom14": np.zeros_like(a14, dtype=np.float32),
            "sidecar_pep_atom14_mask": np.zeros_like(msk, dtype=bool),
            "true_pep_atom14_scaf": a14_scaf,
            "pep_atom14_mask": msk,
            "res_types_pep": rt,
            "pep_mask": (np.arange(MAX_PEP) < L),
            "mhc_mask": (np.arange(GROOVE_LEN) < (sc_m[:, 1].sum())),
            "scaffold_atom14_mhc": sc_a14.astype(np.float32),
            "scaffold_mask_mhc": sc_m,
            # B2: crystals have no cognate-MHC groove target (would need crystal
            # sidechain parsing) -> emit zeros + has_cognate=0 so they join B2
            # batches for the PEPTIDE loss only (groove loss masked off).
            **({"cognate_mhc_atom14": np.zeros((GROOVE_LEN, 14, 3), np.float32),
                "cognate_mhc_atom14_mask": np.zeros((GROOVE_LEN, 14), bool),
                "has_cognate": np.int64(0)}
               if os.environ.get("PMHC_B2") == "1" else {}),
            "res_types_mhc": rt_mhc,
            "q_score": 1.0,
            "distill_weight": 1.0,
            "teacher_sidecar_used": False,
            "teacher_pep_atom14_multi": np.zeros((MAX_TEACHERS,) + a14.shape,
                                                 dtype=np.float32),
            "teacher_pep_atom14_mask_multi": np.zeros((MAX_TEACHERS,) + msk.shape,
                                                      dtype=bool),
            "teacher_quality_weight_multi": np.zeros((MAX_TEACHERS,), dtype=np.float32),
            "teacher_target_count": 0,
            "source": "crystal",
        }


def corrupt_scaffold(mhc_ca, sigma=0.2):
    return mhc_ca + np.random.randn(*mhc_ca.shape).astype(np.float32) * sigma


def collate_v19(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    out = {}
    keys_stack = ["h_pep", "h_mhc", "t_mhc_ca", "true_pep_atom14",
                  "sidecar_pep_atom14", "sidecar_pep_atom14_mask",
                  "teacher_pep_atom14_multi",
                  "teacher_pep_atom14_mask_multi",
                  "teacher_quality_weight_multi",
                  "true_pep_atom14_scaf",
                  "pep_atom14_mask", "res_types_pep", "pep_mask", "mhc_mask",
                  "scaffold_atom14_mhc", "scaffold_mask_mhc", "res_types_mhc"]
    for k in keys_stack:
        arr = np.stack([b[k] for b in batch])
        out[k] = torch.from_numpy(arr)
    if "cognate_mhc_atom14" in batch[0]:   # B2 induced-fit target
        for k in ["cognate_mhc_atom14", "cognate_mhc_atom14_mask"]:
            out[k] = torch.from_numpy(np.stack([b[k] for b in batch]))
        out["has_cognate"] = torch.tensor([int(b["has_cognate"]) for b in batch],
                                          dtype=torch.long)
    out["pid"] = [b["pid"] for b in batch]
    out["q_score"] = torch.tensor([b["q_score"] for b in batch], dtype=torch.float32)
    out["distill_weight"] = torch.tensor(
        [b.get("distill_weight", 1.0) for b in batch], dtype=torch.float32)
    out["teacher_sidecar_used"] = torch.tensor(
        [b.get("teacher_sidecar_used", False) for b in batch], dtype=torch.bool)
    out["teacher_target_count"] = torch.tensor(
        [b.get("teacher_target_count", 0) for b in batch], dtype=torch.long)
    out["source"] = [b["source"] for b in batch]
    # groove gather (top-24)
    gi = torch.from_numpy(GROOVE_IDX)
    out["groove_idx"] = gi
    out["scaffold_atom14_groove"] = out["scaffold_atom14_mhc"][:, gi]
    out["groove_atom14_mask"] = out["scaffold_mask_mhc"][:, gi]
    out["res_types_groove"] = out["res_types_mhc"][:, gi]
    out["groove_mask"] = out["groove_atom14_mask"][:, :, 1].bool()
    return out
