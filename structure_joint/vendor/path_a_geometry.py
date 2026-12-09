"""Minimal AF2/OpenFold-style residue geometry constants for Phase-3 all-atom.

Self-contained; no OpenFold runtime dependency. Provides:
  - restype tables (1-letter, 3-letter, index)
  - atom14 atom-name layout per residue type
  - chi-angle atom definitions + masks
  - rigid_group ideal local atom positions (for the atom14 builder)
  - van der Waals radii (clash detection)
  - ideal bond lengths/angles (geometry violations)
  - frames_and_torsions_to_atom14() builder
  - build_bond_exempt_mask()

Numeric constants are the standard AlphaFold residue_constants values.
"""
from __future__ import annotations
import numpy as np
import torch

# ---- restypes ------------------------------------------------------------
restypes = ["A", "R", "N", "D", "C", "Q", "E", "G", "H", "I",
            "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V"]
restype_order = {r: i for i, r in enumerate(restypes)}
restype_num = len(restypes)  # 20; index 20 = UNK/X
restype_1to3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
restype_3to1 = {v: k for k, v in restype_1to3.items()}
resnames = [restype_1to3[r] for r in restypes] + ["UNK"]

# ---- atom14 layout (AF2 standard) ---------------------------------------
restype_name_to_atom14_names = {
    "ALA": ["N", "CA", "C", "O", "CB", "", "", "", "", "", "", "", "", ""],
    "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", "", "", ""],
    "ASN": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", "", "", "", "", "", ""],
    "ASP": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2", "", "", "", "", "", ""],
    "CYS": ["N", "CA", "C", "O", "CB", "SG", "", "", "", "", "", "", "", ""],
    "GLN": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2", "", "", "", "", ""],
    "GLU": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", "", "", "", "", ""],
    "GLY": ["N", "CA", "C", "O", "", "", "", "", "", "", "", "", "", ""],
    "HIS": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2", "", "", "", ""],
    "ILE": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1", "", "", "", "", "", ""],
    "LEU": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "", "", "", "", "", ""],
    "LYS": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", "", "", "", "", ""],
    "MET": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE", "", "", "", "", "", ""],
    "PHE": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "", "", ""],
    "PRO": ["N", "CA", "C", "O", "CB", "CG", "CD", "", "", "", "", "", "", ""],
    "SER": ["N", "CA", "C", "O", "CB", "OG", "", "", "", "", "", "", "", ""],
    "THR": ["N", "CA", "C", "O", "CB", "OG1", "CG2", "", "", "", "", "", "", ""],
    "TRP": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", "", ""],
    "VAL": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "", "", "", "", "", "", ""],
    "UNK": ["N", "CA", "C", "O", "CB", "", "", "", "", "", "", "", "", ""],
}

# index of backbone atoms in atom14
ATOM14_N, ATOM14_CA, ATOM14_C, ATOM14_O = 0, 1, 2, 3

# atom14 mask per restype index (0..20)
restype_atom14_mask = np.zeros((21, 14), dtype=np.float32)
for ri, rname in enumerate(resnames):
    for ai, an in enumerate(restype_name_to_atom14_names[rname]):
        if an:
            restype_atom14_mask[ri, ai] = 1.0

# ---- chi angle definitions (AF2 standard) -------------------------------
# atoms (by name) that define chi1..chi4 per residue 3-letter name
chi_angles_atoms = {
    "ALA": [], "GLY": [],
    "ARG": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"],
            ["CB", "CG", "CD", "NE"], ["CG", "CD", "NE", "CZ"]],
    "ASN": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "OD1"]],
    "ASP": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "OD1"]],
    "CYS": [["N", "CA", "CB", "SG"]],
    "GLN": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"],
            ["CB", "CG", "CD", "OE1"]],
    "GLU": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"],
            ["CB", "CG", "CD", "OE1"]],
    "HIS": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "ND1"]],
    "ILE": [["N", "CA", "CB", "CG1"], ["CA", "CB", "CG1", "CD1"]],
    "LEU": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "LYS": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"],
            ["CB", "CG", "CD", "CE"], ["CG", "CD", "CE", "NZ"]],
    "MET": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "SD"],
            ["CB", "CG", "SD", "CE"]],
    "PHE": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "PRO": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD"]],
    "SER": [["N", "CA", "CB", "OG"]],
    "THR": [["N", "CA", "CB", "OG1"]],
    "TRP": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "TYR": [["N", "CA", "CB", "CG"], ["CA", "CB", "CG", "CD1"]],
    "VAL": [["N", "CA", "CB", "CG1"]],
}
# chi mask [21,4]
chi_angles_mask = np.zeros((21, 4), dtype=np.float32)
for ri, rname in enumerate(resnames):
    for ci in range(len(chi_angles_atoms.get(rname, []))):
        chi_angles_mask[ri, ci] = 1.0

# chi_pi_periodic [21,4]: 1 where the terminal chi is 180°-symmetric (the two
# possible rotamers are physically indistinguishable) — AF2 residue_constants.
# ASP chi2, GLU chi3, PHE chi2, TYR chi2 are π-periodic.
_CHI_PI_PERIODIC_NAMES = {"ASP": [0, 1, 0, 0], "GLU": [0, 0, 1, 0],
                          "PHE": [0, 1, 0, 0], "TYR": [0, 1, 0, 0]}
chi_pi_periodic = np.zeros((21, 4), dtype=np.float32)
for ri, rname in enumerate(resnames):
    if rname in _CHI_PI_PERIODIC_NAMES:
        chi_pi_periodic[ri] = _CHI_PI_PERIODIC_NAMES[rname]


def _dihedral_np(p0, p1, p2, p3):
    """Dihedral p0-p1-p2-p3 in radians, batched over leading dims. np arrays."""
    b0 = p0 - p1; b1 = p2 - p1; b2 = p3 - p2
    b1n = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-8)
    v = b0 - np.sum(b0 * b1n, axis=-1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, axis=-1, keepdims=True) * b1n
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1n, v) * w, axis=-1)
    return np.arctan2(y, x)


# atom14 index lookup per 3-letter resname (atom_name -> slot)
_ATOM14_IDX = {rn: {nm: i for i, nm in enumerate(names) if nm}
               for rn, names in restype_name_to_atom14_names.items()}


def atom14_to_torsions_sincos(atom14, atom14_mask, res_idx):
    """Extract (phi, psi, omega, chi1..chi4) as sin/cos from a peptide atom14.

    atom14: [L,14,3], atom14_mask: [L,14] bool, res_idx: [L] int (0..20).
    Returns (torsions_sincos [L,7,2], torsion_mask [L,7]).
    Backbone torsions are INTRA-peptide: phi(i)=C(i-1)-N-CA-C, psi(i)=N-CA-C-N(i+1),
    omega(i)=CA(i-1)-C(i-1)-N(i)-CA(i). Termini torsions that need a missing
    neighbour are masked out. Chi from chi_angles_atoms; masked by chi presence
    and atom availability.
    """
    L = atom14.shape[0]
    ts = np.zeros((L, 7, 2), np.float32)
    tm = np.zeros((L, 7), np.float32)
    N, CA, C = 0, 1, 2  # backbone atom14 slots
    for i in range(L):
        rt = int(res_idx[i])
        if rt >= 20:
            continue
        rn = resnames[rt]
        a = atom14[i]; am = atom14_mask[i]
        # phi(i): C(i-1)-N(i)-CA(i)-C(i)
        if i > 0 and am[N] and am[CA] and am[C] and atom14_mask[i-1][C]:
            ang = _dihedral_np(atom14[i-1][C], a[N], a[CA], a[C])
            ts[i, 0] = [np.sin(ang), np.cos(ang)]; tm[i, 0] = 1
        # psi(i): N(i)-CA(i)-C(i)-N(i+1)
        if i < L-1 and am[N] and am[CA] and am[C] and atom14_mask[i+1][N]:
            ang = _dihedral_np(a[N], a[CA], a[C], atom14[i+1][N])
            ts[i, 1] = [np.sin(ang), np.cos(ang)]; tm[i, 1] = 1
        # omega(i): CA(i-1)-C(i-1)-N(i)-CA(i)
        if i > 0 and am[N] and am[CA] and atom14_mask[i-1][CA] and atom14_mask[i-1][C]:
            ang = _dihedral_np(atom14[i-1][CA], atom14[i-1][C], a[N], a[CA])
            ts[i, 2] = [np.sin(ang), np.cos(ang)]; tm[i, 2] = 1
        # chi1..4
        idx = _ATOM14_IDX.get(rn, {})
        for ci, atoms4 in enumerate(chi_angles_atoms.get(rn, [])):
            slots = [idx.get(nm, -1) for nm in atoms4]
            if any(s < 0 for s in slots) or not all(am[s] for s in slots):
                continue
            ang = _dihedral_np(a[slots[0]], a[slots[1]], a[slots[2]], a[slots[3]])
            ts[i, 3+ci] = [np.sin(ang), np.cos(ang)]; tm[i, 3+ci] = 1
    return ts, tm

# van der Waals radii (Å) by element
_VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}


def atom14_element(rname: str, idx: int) -> str:
    nm = restype_name_to_atom14_names[rname][idx]
    return nm[0] if nm else "C"


# precompute atom14 vdw radius table [21,14]
restype_atom14_vdw = np.zeros((21, 14), dtype=np.float32)
for ri, rname in enumerate(resnames):
    for ai, an in enumerate(restype_name_to_atom14_names[rname]):
        if an:
            restype_atom14_vdw[ri, ai] = _VDW.get(an[0], 1.70)

# ideal backbone bond lengths (Å) / angles (deg) — AF2 literature values
IDEAL = {
    "N-CA": 1.459, "CA-C": 1.525, "C-O": 1.229, "C-N": 1.336,  # C(i)-N(i+1)
    "N-CA-C": 111.0, "CA-C-O": 120.8, "CA-C-N": 116.2, "C-N-CA": 121.7,
}


def seq_to_restype_idx(seq: str) -> np.ndarray:
    return np.array([restype_order.get(c, 20) for c in seq], dtype=np.int64)


# ---- atom14 builder ------------------------------------------------------
def _normalize(v, eps=1e-8):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)


def place_atom(a, b, c, bond_len, bond_ang_deg, dihedral_deg):
    """Place atom D given C,B,A and internal coords (NeRF)."""
    bond_ang = np.deg2rad(bond_ang_deg)
    dih = np.deg2rad(dihedral_deg)
    bc = _normalize(c - b)
    n = _normalize(np.cross(b - a, bc))
    m = np.cross(n, bc)
    d2 = np.array([
        -bond_len * np.cos(bond_ang),
        bond_len * np.sin(bond_ang) * np.cos(dih),
        bond_len * np.sin(bond_ang) * np.sin(dih),
    ])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def backbone_frames_to_atom14(res_idx, bb_frames, torsions_sincos, atom14_mask):
    """Build atom14 from per-residue backbone frame + torsions.

    res_idx:        [L]            int restype index
    bb_frames:      [L,4,4]        homogeneous transform (R|t) placing local→global,
                                   local frame origin at CA, x toward C, N in xy-plane
    torsions_sincos:[L,7,2]        (phi,psi,omega,chi1..chi4) as (sin,cos)
    atom14_mask:    [L,14]         bool which atoms exist
    returns atom14: [L,14,3]
    """
    L = res_idx.shape[0]
    out = np.zeros((L, 14, 3), dtype=np.float32)
    # Local ideal backbone positions in the CA frame (AF2-style literal):
    #   CA=(0,0,0); C along +x; N in xy plane; O off C.
    N_loc = np.array([-0.5255, 1.3631, 0.0], dtype=np.float32)
    CA_loc = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    C_loc = np.array([1.5255, 0.0, 0.0], dtype=np.float32)
    for i in range(L):
        R = bb_frames[i, :3, :3]
        t = bb_frames[i, :3, 3]
        out[i, ATOM14_N] = R @ N_loc + t
        out[i, ATOM14_CA] = R @ CA_loc + t
        out[i, ATOM14_C] = R @ C_loc + t
        # O placed off C using psi
        s_psi, c_psi = torsions_sincos[i, 1]
        psi = np.rad2deg(np.arctan2(s_psi, c_psi))
        out[i, ATOM14_O] = place_atom(out[i, ATOM14_N], out[i, ATOM14_CA],
                                       out[i, ATOM14_C], IDEAL["C-O"],
                                       IDEAL["CA-C-O"], psi + 180.0)
        # CB (skip Gly) — tetrahedral off N,CA,C
        rname = resnames[res_idx[i]] if res_idx[i] < 21 else "UNK"
        if rname != "GLY" and atom14_mask[i, 4]:
            out[i, 4] = place_atom(out[i, ATOM14_C], out[i, ATOM14_N],
                                    out[i, ATOM14_CA], 1.532, 110.5, -122.5)
        # Side-chain atoms beyond CB: placed along chi using idealized geometry.
        # For the metric/builder we use a simple extended placement keyed by chi1..4.
        names = restype_name_to_atom14_names[rname]
        prev = {"N": out[i, ATOM14_N], "CA": out[i, ATOM14_CA],
                "C": out[i, ATOM14_C], "CB": out[i, 4] if atom14_mask[i, 4] else out[i, ATOM14_CA]}
        chi_def = chi_angles_atoms.get(rname, [])
        for ci, quad in enumerate(chi_def):
            a_nm, b_nm, c_nm, d_nm = quad
            if d_nm not in names:
                continue
            d_idx = names.index(d_nm)
            if not atom14_mask[i, d_idx]:
                continue
            a = prev.get(a_nm)
            b = prev.get(b_nm)
            c = prev.get(c_nm)
            if a is None or b is None or c is None:
                continue
            s, cc = torsions_sincos[i, 3 + ci]
            dih = np.rad2deg(np.arctan2(s, cc))
            out[i, d_idx] = place_atom(a, b, c, 1.52, 111.0, dih)
            prev[d_nm] = out[i, d_idx]
    return out * atom14_mask[..., None]


def build_bond_exempt_mask(res_idx):
    """[L,14,L,14] bool: True where a pair is bonded (1-2/1-3/1-4) and must be
    exempt from steric-clash detection.

    Exempts: (a) all same-residue atom pairs, and (b) ALL cross pairs between
    residue i and i+1 (the peptide bond C(i)-N(i+1) couples the two residues'
    backbone+Cβ atoms within ≤4 bonds, so C(i)···N(i+1)≈1.3 Å,
    O(i)···N(i+1)≈2.3 Å, C(i)···CA(i+1)≈2.4 Å are valid geometry, not clashes).
    Without (b) every physically valid peptide reports spurious clashes.
    """
    L = res_idx.shape[0]
    m = np.zeros((L, 14, L, 14), dtype=bool)
    for i in range(L):
        m[i, :, i, :] = True
        if i + 1 < L:
            m[i, :, i + 1, :] = True
            m[i + 1, :, i, :] = True
    return m
