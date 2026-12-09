from __future__ import annotations

from dataclasses import dataclass

import torch

from torch import nn

FEATURE_DIM=83

@dataclass(frozen=True)
class RerankerConfig:
    context_dim:int=256
    hidden_dim:int=128
    residual_bound:float=4.

class ResidualModeReranker(nn.Module):

    def __init__(self,config=None):
        super().__init__();self.config=config or RerankerConfig();c=self.config
        if c.residual_bound<=0 or c.context_dim<1 or c.hidden_dim<1:raise ValueError('Invalid reranker config')
        self.context=nn.Sequential(nn.Linear(c.context_dim,c.hidden_dim),nn.LayerNorm(c.hidden_dim),nn.SiLU())
        self.candidate=nn.Sequential(nn.Linear(FEATURE_DIM,c.hidden_dim),nn.LayerNorm(c.hidden_dim),nn.SiLU())
        self.combine=nn.Sequential(nn.Linear(2*c.hidden_dim,c.hidden_dim),nn.SiLU(),nn.Linear(c.hidden_dim,1))
        nn.init.zeros_(self.combine[-1].weight);nn.init.zeros_(self.combine[-1].bias)
    def forward(self,prepared):
        lp=prepared['log_prior'];finite=lp.isfinite()&prepared['pep_mask'][...,None].bool()
        if prepared['candidate_features'].shape!=(*lp.shape,FEATURE_DIM):raise ValueError('Candidate feature shape')
        context=self.context(prepared['context'])[:,:,None].expand(-1,-1,lp.shape[-1],-1)
        candidate=self.candidate(prepared['candidate_features'])
        residual=self.config.residual_bound*torch.tanh(self.combine(torch.cat((context,candidate),-1)).squeeze(-1))
        residual=torch.where(finite,residual,torch.zeros_like(residual))
        logits=torch.where(finite,lp+residual,torch.full_like(lp,-torch.inf))
        return dict(logits=logits,residual=residual,finite_mask=finite)
