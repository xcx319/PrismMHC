import torch

import torch.nn as nn

import torch.nn.functional as F

class ViewEncoder(nn.Module):
    def __init__(self, d_in, d_out, p_drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_out), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(d_out, d_out), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)

class PairModel(nn.Module):
    """views: dict name -> input dim. anchor_dims: indices into the anchor view."""

    def __init__(self, view_dims, d_view=64, d_hidden=128, n_env=8,
                 p_drop=0.1, view_dropout=0.2, use_anchor=True,
                 anchor_idx=(0, 1, 2), ba_idx=(3, 4, 5), resid_cap=0.0):
        super().__init__()
        self.view_names = list(view_dims)
        self.encoders = nn.ModuleDict(
            {k: ViewEncoder(d, d_view, p_drop) for k, d in view_dims.items()})
        self.view_dropout = view_dropout
        
        self.gate = nn.Parameter(torch.zeros(len(self.view_names)))
        self.trunk = nn.Sequential(
            nn.Linear(d_view * len(self.view_names), d_hidden), nn.GELU(),
            nn.Dropout(p_drop), nn.Linear(d_hidden, d_hidden), nn.GELU())
        self.residual_head = nn.Linear(d_hidden, 1)
        self.env_head = nn.Sequential(nn.Linear(d_hidden, 64), nn.GELU(), nn.Linear(64, n_env))

        self.use_anchor = use_anchor
        self.anchor_idx = list(anchor_idx)
        self.ba_idx = list(ba_idx)

        self.resid_cap = float(resid_cap)
        self.w_el = nn.Parameter(torch.tensor(0.5413))   
        self.w_ba = nn.Parameter(torch.tensor(-1.0))     
        self.bias = nn.Parameter(torch.zeros(1))

    def encode(self, views):
        hs = []
        for i, k in enumerate(self.view_names):
            h = self.encoders[k](views[k])
            if self.training and self.view_dropout > 0 and len(self.view_names) > 1:
                mask = (torch.rand(h.shape[0], 1, device=h.device) > self.view_dropout).float()
                h = h * mask
            hs.append(h)
        w = torch.softmax(self.gate, 0)
        hs = [w[i] * h for i, h in enumerate(hs)]
        return self.trunk(torch.cat(hs, dim=-1))

    def forward(self, views, anchor, lambd_adv=0.0):
        h = self.encode(views)
        resid = self.residual_head(h).squeeze(-1)
        if self.resid_cap > 0:
            resid = self.resid_cap * torch.tanh(resid / self.resid_cap)
        if self.use_anchor:
            z_el = anchor[:, self.anchor_idx].mean(dim=1)
            z_ba = anchor[:, self.ba_idx].mean(dim=1) if self.ba_idx else torch.zeros_like(z_el)
            logit = F.softplus(self.w_el) * z_el + F.softplus(self.w_ba) * z_ba + self.bias + resid
        else:
            logit = resid + self.bias
        env_logits = None
        return logit, resid, env_logits
