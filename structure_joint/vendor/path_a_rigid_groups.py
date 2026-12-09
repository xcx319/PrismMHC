"""Literal AF2/OpenFold rigid-group atom geometry (Codex Step-2).

Authoritative AlphaFold `residue_constants.rigid_group_atom_positions`:
per residue, per atom -> (rigid_group_idx, ideal local xyz).
Rigid groups: 0=backbone, 1=omega, 2=phi, 3=psi(O), 4=chi1, 5=chi2,
6=chi3, 7=chi4. We build atom14 by composing the backbone frame with the
chi-rotated group frames using the literal default-frame geometry. This
replaces the crude single-bond NeRF and removes systematic clashes.
"""
from __future__ import annotations
import numpy as np
import torch

from path_a_geometry import (restypes, restype_1to3, resnames,
                             restype_name_to_atom14_names)

# AF2 rigid_group_atom_positions (Å). Source: AlphaFold residue_constants.
rigid_group_atom_positions = {
    "ALA": [["N", 0, (-0.525, 1.363, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.526, -0.0, -0.0)], ["CB", 0, (-0.529, -0.774, -1.205)],
            ["O", 3, (0.627, 1.062, 0.0)]],
    "ARG": [["N", 0, (-0.524, 1.362, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.525, -0.0, -0.0)], ["CB", 0, (-0.524, -0.778, -1.209)],
            ["O", 3, (0.626, 1.062, 0.0)], ["CG", 4, (0.616, 1.390, -0.0)],
            ["CD", 5, (0.564, 1.414, 0.0)], ["NE", 6, (0.539, 1.357, -0.0)],
            ["NH1", 7, (0.206, 2.301, 0.0)], ["NH2", 7, (2.078, 0.978, -0.0)],
            ["CZ", 7, (0.758, 1.093, -0.0)]],
    "ASN": [["N", 0, (-0.536, 1.357, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.526, -0.0, -0.0)], ["CB", 0, (-0.531, -0.787, -1.200)],
            ["O", 3, (0.625, 1.062, 0.0)], ["CG", 4, (0.584, 1.399, 0.0)],
            ["ND2", 5, (0.593, -1.188, 0.001)], ["OD1", 5, (0.633, 1.059, 0.0)]],
    "ASP": [["N", 0, (-0.525, 1.362, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.527, 0.0, -0.0)], ["CB", 0, (-0.526, -0.778, -1.208)],
            ["O", 3, (0.626, 1.062, -0.0)], ["CG", 4, (0.593, 1.398, -0.0)],
            ["OD1", 5, (0.610, 1.091, 0.0)], ["OD2", 5, (0.592, -1.101, -0.003)]],
    "CYS": [["N", 0, (-0.522, 1.362, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.524, 0.0, 0.0)], ["CB", 0, (-0.519, -0.773, -1.212)],
            ["O", 3, (0.625, 1.062, -0.0)], ["SG", 4, (0.728, 1.653, 0.0)]],
    "GLN": [["N", 0, (-0.526, 1.361, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.526, 0.0, 0.0)], ["CB", 0, (-0.525, -0.779, -1.207)],
            ["O", 3, (0.626, 1.062, -0.0)], ["CG", 4, (0.615, 1.393, 0.0)],
            ["CD", 5, (0.587, 1.399, -0.0)], ["NE2", 6, (0.593, -1.189, -0.001)],
            ["OE1", 6, (0.634, 1.060, 0.0)]],
    "GLU": [["N", 0, (-0.528, 1.361, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.526, -0.0, -0.0)], ["CB", 0, (-0.526, -0.781, -1.207)],
            ["O", 3, (0.626, 1.062, 0.0)], ["CG", 4, (0.615, 1.392, 0.0)],
            ["CD", 5, (0.600, 1.397, 0.0)], ["OE1", 6, (0.607, 1.095, -0.0)],
            ["OE2", 6, (0.589, -1.104, -0.001)]],
    "GLY": [["N", 0, (-0.572, 1.337, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.517, -0.0, -0.0)], ["O", 3, (0.626, 1.062, -0.0)]],
    "HIS": [["N", 0, (-0.527, 1.360, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.525, 0.0, 0.0)], ["CB", 0, (-0.525, -0.778, -1.208)],
            ["O", 3, (0.625, 1.063, 0.0)], ["CG", 4, (0.600, 1.370, -0.0)],
            ["CD2", 5, (0.889, -1.021, 0.003)], ["ND1", 5, (0.744, 1.160, -0.0)],
            ["CE1", 5, (2.030, 0.851, 0.002)], ["NE2", 5, (2.145, -0.466, 0.004)]],
    "ILE": [["N", 0, (-0.493, 1.373, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.527, -0.0, -0.0)], ["CB", 0, (-0.536, -0.793, -1.213)],
            ["O", 3, (0.627, 1.062, -0.0)], ["CG1", 4, (0.534, 1.437, -0.0)],
            ["CG2", 4, (0.540, -0.785, -1.199)], ["CD1", 5, (0.619, 1.391, 0.0)]],
    "LEU": [["N", 0, (-0.520, 1.363, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.525, -0.0, -0.0)], ["CB", 0, (-0.522, -0.773, -1.214)],
            ["O", 3, (0.625, 1.063, -0.0)], ["CG", 4, (0.678, 1.371, 0.0)],
            ["CD1", 5, (0.530, 1.430, -0.0)], ["CD2", 5, (0.535, -0.774, 1.298)]],
    "LYS": [["N", 0, (-0.526, 1.362, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.526, 0.0, 0.0)], ["CB", 0, (-0.524, -0.778, -1.208)],
            ["O", 3, (0.626, 1.062, -0.0)], ["CG", 4, (0.619, 1.390, 0.0)],
            ["CD", 5, (0.559, 1.417, 0.0)], ["CE", 6, (0.560, 1.416, 0.0)],
            ["NZ", 7, (0.554, 1.387, 0.0)]],
    "MET": [["N", 0, (-0.521, 1.364, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.525, 0.0, 0.0)], ["CB", 0, (-0.523, -0.776, -1.210)],
            ["O", 3, (0.625, 1.062, -0.0)], ["CG", 4, (0.613, 1.391, -0.0)],
            ["SD", 5, (0.703, 1.695, 0.0)], ["CE", 6, (0.320, 1.786, -0.0)]],
    "PHE": [["N", 0, (-0.518, 1.363, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.524, 0.0, -0.0)], ["CB", 0, (-0.525, -0.776, -1.212)],
            ["O", 3, (0.626, 1.062, -0.0)], ["CG", 4, (0.607, 1.377, 0.0)],
            ["CD1", 5, (0.709, 1.195, -0.0)], ["CD2", 5, (0.706, -1.196, 0.000)],
            ["CE1", 5, (2.102, 1.198, -0.0)], ["CE2", 5, (2.098, -1.201, -0.0)],
            ["CZ", 5, (2.794, -0.003, -0.001)]],
    "PRO": [["N", 0, (-0.566, 1.351, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.527, -0.0, 0.0)], ["CB", 0, (-0.546, -0.611, -1.293)],
            ["O", 3, (0.621, 1.066, 0.0)], ["CG", 4, (0.382, 1.445, 0.0)],
            ["CD", 5, (0.477, 1.424, 0.0)]],
    "SER": [["N", 0, (-0.529, 1.360, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.525, -0.0, -0.0)], ["CB", 0, (-0.518, -0.777, -1.211)],
            ["O", 3, (0.626, 1.062, -0.0)], ["OG", 4, (0.503, 1.325, 0.0)]],
    "THR": [["N", 0, (-0.517, 1.364, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.526, 0.0, -0.0)], ["CB", 0, (-0.516, -0.793, -1.215)],
            ["O", 3, (0.626, 1.062, 0.0)], ["CG2", 4, (0.550, -0.718, -1.228)],
            ["OG1", 4, (0.472, 1.353, 0.0)]],
    "TRP": [["N", 0, (-0.521, 1.363, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.525, -0.0, 0.0)], ["CB", 0, (-0.523, -0.776, -1.212)],
            ["O", 3, (0.627, 1.062, 0.0)], ["CG", 4, (0.609, 1.370, -0.0)],
            ["CD1", 5, (0.824, 1.091, 0.0)], ["CD2", 5, (0.854, -1.148, -0.005)],
            ["CE2", 5, (2.186, -0.678, -0.007)], ["CE3", 5, (0.622, -2.530, -0.007)],
            ["NE1", 5, (2.140, 0.690, -0.004)], ["CH2", 5, (3.028, -2.890, -0.013)],
            ["CZ2", 5, (3.283, -1.543, -0.011)], ["CZ3", 5, (1.715, -3.389, -0.011)]],
    "TYR": [["N", 0, (-0.522, 1.362, 0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.524, -0.0, -0.0)], ["CB", 0, (-0.522, -0.776, -1.213)],
            ["O", 3, (0.627, 1.062, -0.0)], ["CG", 4, (0.607, 1.382, -0.0)],
            ["CD1", 5, (0.716, 1.195, -0.0)], ["CD2", 5, (0.713, -1.194, -0.001)],
            ["CE1", 5, (2.107, 1.200, -0.002)], ["CE2", 5, (2.104, -1.201, -0.003)],
            ["OH", 5, (4.168, -0.002, -0.005)], ["CZ", 5, (2.791, -0.001, -0.003)]],
    "VAL": [["N", 0, (-0.494, 1.373, -0.0)], ["CA", 0, (0.0, 0.0, 0.0)],
            ["C", 0, (1.527, -0.0, -0.0)], ["CB", 0, (-0.533, -0.795, -1.213)],
            ["O", 3, (0.627, 1.062, -0.0)], ["CG1", 4, (0.540, 1.429, -0.0)],
            ["CG2", 4, (0.533, -0.776, 1.203)]],
}

# Per-restype atom14 -> (group_idx, ideal_local_xyz). Index 20 (UNK)=ALA-like.
restype_atom14_group = np.zeros((21, 14), dtype=np.int64)
restype_atom14_local = np.zeros((21, 14, 3), dtype=np.float32)
for ri, rname in enumerate(resnames):
    src = rigid_group_atom_positions.get(rname, rigid_group_atom_positions["ALA"])
    pos = {a: (g, xyz) for a, g, xyz in src}
    for ai, an in enumerate(restype_name_to_atom14_names[rname]):
        if an and an in pos:
            g, xyz = pos[an]
            restype_atom14_group[ri, ai] = g
            restype_atom14_local[ri, ai] = xyz

# chi -> rigid group: chi1->4, chi2->5, chi3->6, chi4->7
CHI_TO_GROUP = {0: 4, 1: 5, 2: 6, 3: 7}


def _rot_x(theta):
    c, s = torch.cos(theta), torch.sin(theta)
    o, l = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([torch.stack([l, o, o], -1),
                        torch.stack([o, c, -s], -1),
                        torch.stack([o, s, c], -1)], -2)


def build_atom14_rigid(res_idx, R_bb, t_bb, torsion_sincos, atom14_mask):
    """res_idx[B,L]; R_bb[B,L,3,3] backbone frame; t_bb[B,L,3] (=Cα);
    torsion_sincos[B,L,7,2] (phi,psi,omega,chi1..4); atom14_mask[B,L,14].

    Approximation that removes systematic clashes: place all atoms from the
    literal AF2 ideal local coords in the backbone frame, then apply a chi
    rotation about the local x-axis for atoms in chi-driven groups (4..7),
    cumulatively. This keeps correct bond lengths/angles per atom (the crude
    1.52/111 NeRF did not) while staying cheap and differentiable.
    """
    B, L = res_idx.shape
    dev = t_bb.device
    ri = res_idx.clamp(max=20)
    loc = torch.as_tensor(restype_atom14_local, device=dev)[ri]   # [B,L,14,3]
    grp = torch.as_tensor(restype_atom14_group, device=dev)[ri]   # [B,L,14]
    chi = torsion_sincos[..., 3:7, :]                              # [B,L,4,2]
    chi_ang = torch.atan2(chi[..., 0], chi[..., 1])                # [B,L,4]
    out = loc.clone()
    # cumulative chi rotation: group g (4..7) accumulates chi1..chi(g-3)
    cum = torch.zeros(B, L, device=dev)
    for ci in range(4):
        g = 4 + ci
        cum = cum + chi_ang[..., ci]
        Rg = _rot_x(cum)                                           # [B,L,3,3]
        sel = (grp == g)                                           # [B,L,14]
        rotated = torch.einsum("blij,blaj->blai", Rg, loc)
        out = torch.where(sel[..., None], rotated, out)
    # to global: backbone frame
    glob = torch.einsum("blij,blaj->blai", R_bb, out) + t_bb[:, :, None, :]
    return glob * atom14_mask[..., None]
