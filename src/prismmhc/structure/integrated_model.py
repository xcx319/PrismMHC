from __future__ import annotations

from types import SimpleNamespace

import torch

from . import adapter as parent

from .integrated_geometry import GeometryLayer, GeometryConfig

from .chemistry import resnames

from .graph_projector import project_backbone

class UnifiedModel(parent.Candidate):
    def __init__(self,base,plan):
        super().__init__(base,plan)
        self.final_geometry=GeometryLayer(GeometryConfig(**plan['geometry']))
        self.input_spec=SimpleNamespace(iterations=128,ca_sigma=0.5,frame_sigma=0.75,damping=0.01)
        self.input_projector=project_backbone
    def input_backbone(self,x):
        f=x.features;c=self.input_spec;cm=x.chemical_mask.bool()&f['pep_mask'][...,None].bool()

        projected=self.input_projector(f['sampled_atom14'],f['res_types'],cm,iterations=c.iterations,ca_sigma=c.ca_sigma,frame_sigma=c.frame_sigma,damping=c.damping)
        return torch.cat((projected[:,:,:4],torch.zeros_like(projected[:,:,4:])),2)
    def prepare(self,backend,x):
        p=super().prepare(SimpleNamespace(provider=self.input_backbone),x)
        if 'sequence' not in p:
            L=int(x.features['pep_mask'][0].sum());rt=x.features['res_types'][0,:L].cpu().tolist()
            
            assert x.features['pep_mask'][0,:L].all() and not x.features['pep_mask'][0,L:].any()
            from .integrated_geometry import chemistry
            inverse={v:k for k,v in chemistry.restype_1to3.items()}
            p['sequence']=''.join(inverse[resnames[i]] for i in rt);p['length']=L
        return p
    def forward(self,p):
        out=super().forward(p);raw=out['pred_fullprecision'];L=p['length']
        final,diag=self.final_geometry(raw[0,:L],p['mask'][0,:L],p['sequence'],True)
        out['pre_geometry']=raw
        out['pred_fullprecision']=torch.cat((final[None],raw[:,L:]),1)
        out['geometry_terms']=diag['terms'];out['geometry_atoms']=diag['active_atoms']
        return out
    @torch.no_grad()
    def predict(self,backend,x):return self(self.prepare(backend,x))
    def serve(self,features,chemical_mask):
        
        x=SimpleNamespace(index=-1,features=features,chemical_mask=chemical_mask)
        self.cache.pop(-1,None)
        try:return self.predict(None,x)
        finally:self.cache.pop(-1,None)
