from __future__ import annotations

from .flow import FlowStructureModel

def model_new(device):
    return FlowStructureModel(n_recycles=4,use_pocket=True,use_anchor_frame=True,rect_mul=True,self_cond=False,fm_blocks=4,fm_self_cond=True,sigma0=3.,n_pair_blocks=16,n_ipa_blocks=6,use_len_emb=False).to(device)
