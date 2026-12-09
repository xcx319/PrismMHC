from __future__ import annotations

import torch

from .chemistry import chi_angles_atoms, restype_1to3, restype_name_to_atom14_names

def torsion_indices(peptide, top):
    lookup = {int(flat): i for i, flat in enumerate(top['flat'])}
    indices = []
    for pos, aa in enumerate(peptide):
        name = restype_1to3[aa]; atoms = restype_name_to_atom14_names[name]
        for torsion in chi_angles_atoms[name]:
            ids = [lookup.get(pos*14+atoms.index(atom)) for atom in torsion]
            if all(i is not None for i in ids): indices.append(ids)
    return torch.as_tensor(indices, dtype=torch.long).reshape(-1, 4)
