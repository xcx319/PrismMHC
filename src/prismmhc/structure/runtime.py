from __future__ import annotations

import torch

from prismmhc.resources import resource

from .inputs import write_pdb

from .sidechain_head import HeadConfig, SidechainModeHead

from .model import UnifiedModel

from .backbone import load_backbone

from .flow_factory import model_new

from .integrated_geometry import chemical_topology

from .precision import numerical_settings

class OnlinePredictor:
    def __init__(self):
        numerical_settings()
        torch.set_default_dtype(torch.float32)
        saved=torch.load(resource('structure/head.pt'),map_location='cpu',weights_only=False)
        base=SidechainModeHead(HeadConfig(**saved['head_config']))
        self.head=UnifiedModel(base,saved['config']).cuda().eval().requires_grad_(False)
        self.head.load_state_dict(saved['state_dict'],strict=True)
        self.backbone=load_backbone(resource('structure'),'cuda:0')
        self.structure=model_new('cuda:0')
        self.structure.load_state_dict(torch.load(resource('structure/flow.pt'),map_location='cpu',weights_only=False),strict=True)
        self.structure.eval().requires_grad_(False)
    def clear_query_caches(self):
        self.head.cache.clear()
        self.head.final_geometry.tables.clear()
        chemical_topology.cache_clear()
