from __future__ import annotations

import torch

from .chemistry import chi_angles_atoms, resnames

def _chemistry(rt):
    n=[len(chi_angles_atoms[r]) if r!='PRO' else 0 for r in resnames[:20]]+[0]
    return torch.arange(4,device=rt.device)[None]<torch.tensor(n,device=rt.device)[rt][:,None]
