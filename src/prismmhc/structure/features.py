from __future__ import annotations

import torch

from .rollout_sampler import RolloutConfig, sample_from_trunk

from .sidechain_head import make_features

def tensor_inputs(labels,indices,device):
    return {k:torch.from_numpy(v).to(device) for k,v in labels.inputs(indices).items()}
