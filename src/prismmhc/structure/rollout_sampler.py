from __future__ import annotations

from dataclasses import dataclass

from typing import Callable

import torch

from torch.utils.checkpoint import checkpoint

@dataclass(frozen=True)
class RolloutConfig:
    n_steps: int = 16
    n_samples: int = 8
    grad_last_k: int = 4
    checkpoint_velocity: bool = True
    self_cond: bool = True
    final_euler: bool = False

    def validate(self):
        if self.n_steps < 1 or self.n_samples < 1:
            raise ValueError("n_steps and n_samples must be positive")
        if not 0 <= self.grad_last_k <= self.n_steps:
            raise ValueError("grad_last_k must be in [0,n_steps]")

def _tile_context(tr, repeats):
    return {k: (v.repeat_interleave(repeats, dim=0)
                if torch.is_tensor(v) and v.ndim else v)
            for k, v in tr.items()}

def _medoid_indices(samples, pep_mask):

    ca = samples[:, :, :, 1, :]
    diff = ca[:, :, None] - ca[:, None, :, :]
    d2 = (diff ** 2).sum(-1) * pep_mask[:, None, None, :].float()
    rmsd = torch.sqrt(d2.sum(-1) /
                      pep_mask.sum(-1).clamp(min=1)[:, None, None])
    return rmsd.sum(-1).argmin(-1)

def _velocity(model, tr, pm, mm, a14, mhc_ca, x, t, xs, use_checkpoint):
    def evaluate(xx, tt, ss):
        return model.flow_velocity(tr, xx, tt, pm, mm, a14, mhc_ca,
                                   x_self=ss)
    if use_checkpoint and torch.is_grad_enabled():

        return checkpoint(evaluate, x, t, xs, use_reentrant=False,
                          preserve_rng_state=True)
    return evaluate(x, t, xs)

def _heun_step(model, tr, pm, mm, a14, mhc_ca, x, xs, ts, i,
               self_cond, use_checkpoint, final_euler=False):
    batch = x.shape[0]
    tc = ts[i].expand(batch)
    v = _velocity(model, tr, pm, mm, a14, mhc_ca, x, tc, xs,
                  use_checkpoint)
    dt = ts[i + 1] - ts[i]
    if self_cond:
        
        xs = (x + (1.0 - ts[i]) * v).detach()
    x_eul = x + dt * v
    if final_euler and i == len(ts) - 2:

        return x_eul * a14[..., None], xs
    tn = ts[i + 1].expand(batch)
    v2 = _velocity(model, tr, pm, mm, a14, mhc_ca, x_eul, tn, xs,
                   use_checkpoint)
    return (x + dt * 0.5 * (v + v2)) * a14[..., None], xs

def sample_from_trunk(model, tr, pep_mask, mhc_mask, atom14_mask, t_mhc_ca,
                      config=None, *, noise=None, gradient=False,
                      endpoint_transform: Callable | None = None):

    cfg = config or RolloutConfig()
    cfg.validate()
    if gradient and cfg.grad_last_k == 0:
        raise ValueError("Gradient rollout requires grad_last_k > 0")
    B, L, _ = tr['s_pep_final'].shape
    S = cfg.n_samples
    t = lambda z: z.repeat_interleave(S, dim=0)

    if gradient and any(torch.is_tensor(v) and v.requires_grad for v in tr.values()):
        raise ValueError("Rollout training requires an explicitly detached trunk")
    tr_t = _tile_context(tr, S)
    pm, mm, a14, ca = t(pep_mask), t(mhc_mask), t(atom14_mask), t(t_mhc_ca)
    from .flow import env_graded_sigma
    with torch.no_grad():
        anchor = (tr_t['pep_ca'] - tr_t['t_groove'][:, None, :])[:, :, None, :].expand(-1, -1, 14, -1)
        if noise is None:
            noise = torch.randn_like(anchor)
        elif noise.shape != anchor.shape or noise.device != anchor.device:
            raise ValueError("Explicit noise shape/device does not match tiled prior")
        x = (anchor + noise * env_graded_sigma(pm, model.sigma0)) * a14[..., None]
        xs = torch.zeros_like(x) if cfg.self_cond else None
        ts = torch.linspace(0., 1., cfg.n_steps + 1, device=x.device)
        start = cfg.n_steps - cfg.grad_last_k
        prefix_x = prefix_xs = None
        for i in range(cfg.n_steps):
            if i == start:
                prefix_x = x.clone()
                prefix_xs = None if xs is None else xs.clone()
            x, xs = _heun_step(model, tr_t, pm, mm, a14, ca, x, xs,
                               ts, i, cfg.self_cond, False, cfg.final_euler)
        glob = x + t(tr['t_groove'])[:, None, None, :]
        if endpoint_transform is not None:
            glob = endpoint_transform(glob)
        samples = glob.reshape(B, S, L, 14, 3)
        indices = _medoid_indices(samples, pep_mask)
        flat_indices = torch.arange(B, device=x.device) * S + indices
        reference = samples[torch.arange(B, device=x.device), indices]
    pred = reference
    replay_error = reference.new_zeros(())
    if gradient:
        x = prefix_x[flat_indices].detach()
        xs = None if prefix_xs is None else prefix_xs[flat_indices].detach()
        
        for i in range(start, cfg.n_steps):
            x, xs = _heun_step(model, tr, pep_mask, mhc_mask, atom14_mask,
                               t_mhc_ca, x, xs, ts, i, cfg.self_cond,
                               cfg.checkpoint_velocity, cfg.final_euler)
        pred = x + tr['t_groove'][:, None, None, :]
        if endpoint_transform is not None:

            pred = endpoint_transform(pred)
        replay_error = (pred.detach() - reference).abs().max()

        pred = pred + (reference - pred).detach()
    return dict(pep_atom14=pred, pep_atom14_samples=samples,
                t_groove=tr['t_groove'], medoid_index=indices,
                reference_endpoint=reference, replay_max_abs=replay_error)
