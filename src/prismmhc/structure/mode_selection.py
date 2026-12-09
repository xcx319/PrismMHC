from contextlib import contextmanager
from types import SimpleNamespace
import torch
from .sidechain_modes import HierarchicalConfig,predict_diverse_modes

SHARED='fp32_mha_fastpath_disabled'
CONFIG=HierarchicalConfig(chi1_modes=4,chi2_modes=4,min_separation_deg=35.,distal_beam_width=2)
FEATURE_KEYS={'pep_context','neighbor_mhc','neighbor_pair','neighbor_local','neighbor_mask','backbone_features','input_chi','input_chi_valid','res_types','pep_mask','sampled_atom14'}

@contextmanager
def numerical_path(mode):
    if mode!=SHARED:raise ValueError('Unsupported numerical configuration')
    previous=torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:yield
    finally:torch.backends.mha.set_fastpath_enabled(previous)

class ContextGenerator:
    def __init__(self,head):
        self.head=head;self.config=head.config;self.centers=head.centers;self.context=None
    def encode(self,f):self.context=self.head.encode(f);return self.context
    def _one(self,*args):return self.head._one(*args)
    def proline(self,c):return self.head.proline(c)

@torch.no_grad()
def select_paths(head,features,*,numerical_mode=SHARED):
    if head.training:raise ValueError('Inference requires evaluation mode')
    if set(features)!=FEATURE_KEYS:raise ValueError('Invalid structure feature contract')
    if features['res_types'].shape[0]!=1:raise ValueError('Structure inference accepts one query at a time')
    if features['sampled_atom14'].dtype!=torch.float32:raise ValueError('FP32 features required')
    if not features['pep_mask'].bool().any():raise ValueError('Empty peptide')
    if any(not torch.isfinite(v).all() for v in features.values()):raise ValueError('Nonfinite input')
    if head.config.bins!=36:raise ValueError('Expected 36 torsion bins')
    with numerical_path(numerical_mode):
        proxy=ContextGenerator(head)
        modes=predict_diverse_modes(proxy,features,CONFIG)
    return SimpleNamespace(modes=modes,context=proxy.context.detach())
