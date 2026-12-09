from __future__ import annotations

from . import integrated_model as v3

from .selection import augment, reselect, ResidualModeReranker, RerankerConfig

class UnifiedModel(v3.UnifiedModel):
    def __init__(self,base,plan):
        super().__init__(base,plan)
        self.selector=ResidualModeReranker(RerankerConfig(context_dim=base.config.width,
            hidden_dim=plan['selector_hidden_dim'],residual_bound=plan['selector_bound']))

    def prepare(self,backend,x):
        p=super().prepare(backend,x)
        if 'ranking' not in p:augment(p,self.base.config.width)
        return p

    def forward(self,p):
        scores=self.selector(p['ranking'])
        selected=reselect(p,scores['logits'],self.base.config.width)
        out=super().forward(selected)
        out['selector_output']=scores
        return out
