from __future__ import annotations

import torch

import torch.nn as nn

import torch.nn.functional as F

from .trunk import D_SINGLE

class ConfidenceHead(nn.Module):
    def __init__(self, c_s=D_SINGLE):
        super().__init__()
        self.res = nn.Sequential(nn.LayerNorm(c_s), nn.Linear(c_s, 128),
                                 nn.GELU(), nn.Linear(128, 1))
        self.glob = nn.Sequential(nn.LayerNorm(c_s), nn.Linear(c_s, 128),
                                  nn.GELU(), nn.Linear(128, 3))

    def forward(self, s_pep, pep_mask):
        conf_res = torch.sigmoid(self.res(s_pep).squeeze(-1))
        m = pep_mask[..., None].float()
        pooled = (s_pep * m).sum(1) / m.sum(1).clamp(min=1)
        g = self.glob(pooled)
        return {"conf_residue": conf_res,
                "pred_rmsd": F.softplus(g[:, 0]),
                "p_gt2": torch.sigmoid(g[:, 1]),
                "p_gt5": torch.sigmoid(g[:, 2])}
