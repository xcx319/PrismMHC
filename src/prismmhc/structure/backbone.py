from __future__ import annotations

from prismmhc.resources import resource

import torch

def load_backbone(root,device):
    from esm.models.esmc import ESMC
    from esm.tokenization import EsmSequenceTokenizer
    saved=torch.load(resource('binding/v12.pt'),map_location='cpu',weights_only=False,mmap=True)
    state={k.replace('._orig_mod','').removeprefix('backbone.'):v for k,v in saved['state_dict'].items() if k.replace('._orig_mod','').startswith('backbone.')}
    state={k:v for k,v in state.items() if not k.startswith('sequence_head.')}
    model=ESMC(d_model=960,n_heads=15,n_layers=30,tokenizer=EsmSequenceTokenizer(),use_flash_attn=False)
    model.sequence_head=torch.nn.Identity();model.load_state_dict(state,strict=True)
    for k,v in model.state_dict().items():assert torch.equal(v,state[k]),k
    return model.to(device).eval().requires_grad_(False)
