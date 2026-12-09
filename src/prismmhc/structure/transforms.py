from __future__ import annotations

import torch

def _bounded_vector(raw, maximum):
    """Smooth radial bound with identity derivative at zero before scaling."""
    return maximum * raw / torch.sqrt(1. + raw.square().sum(-1, keepdim=True))

def proper_rotation(rotvec):
    """True SO(3) exponential, including its ordinary derivative at zero."""
    x, y, z = rotvec.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((torch.stack((zero, -z, y), -1),
                        torch.stack((z, zero, -x), -1),
                        torch.stack((-y, x, zero), -1)), -2)
    return torch.matrix_exp(skew)
