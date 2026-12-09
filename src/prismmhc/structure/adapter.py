from __future__ import annotations

import math

import torch

from torch import nn

from . import mode_selection as op

from .sidechain_coordinates import mode_coordinates

from .chemical_decoder import backbone_frame

from .transforms import proper_rotation, _bounded_vector

class Candidate(nn.Module):
 def __init__(self,base,plan):
  super().__init__();self.base=base.eval().requires_grad_(False);self.plan=plan;self.cache={}
  n=base.config.width+8+23+42
  self.adapter=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,plan['hidden_dim']),nn.SiLU(),nn.Linear(plan['hidden_dim'],10))
  nn.init.zeros_(self.adapter[-1].weight);nn.init.zeros_(self.adapter[-1].bias)
 def train(self,mode=True):
  super().train(mode);self.base.eval();return self
 @torch.no_grad()
 def prepare(self,backend,x):
  key=x.index
  if key in self.cache:return self.cache[key]
  f=x.features;selection=op.select_paths(self.base,f,numerical_mode=op.SHARED);m=selection.modes
  bb=backend.provider(x);cm=x.chemical_mask.bool()&f['pep_mask'][...,None].bool()
  xyz,lp,puck,chi=mode_coordinates(bb,f['res_types'],cm,m['chi_beams'],m['beam_log_probs'],proline_logits=m['proline_pucker_logits'],proline_pucker=m['proline_pucker'])
  scores=lp.masked_fill(~(torch.isfinite(lp)&f['pep_mask'][...,None].bool()),-torch.inf);sel=scores.argmax(-1)
  bi=torch.arange(xyz.shape[0],device=xyz.device)[:,None];ri=torch.arange(xyz.shape[1],device=xyz.device)[None]
  original=xyz[bi,ri,sel];selected_chi=chi[bi,ri,sel];frame=backbone_frame(bb)
  diff=torch.einsum('blij,blaj->blai',frame.transpose(-1,-2),f['sampled_atom14']-original)
  diff=torch.where(cm[...,None],diff,0.).clamp(-5,5)/5.
  features=torch.cat([selection.context,selected_chi.flatten(-2),f['backbone_features'],diff.flatten(-2)],-1)
  valid=m['chi_valid'].bool()&f['pep_mask'][...,None].bool()&f['res_types'].ne(14)[...,None]
  value=dict(f=f,features=features,frame=frame,bb=bb,mask=cm,modes=m,original=original,selected=sel,scores=scores,valid=valid,bi=bi,ri=ri)
  self.cache[key]=value;return value
 def forward(self,p):
  f=p['f'];m=p['modes'];pm=f['pep_mask'].bool();raw=self.adapter(p['features']);raw=raw*pm[...,None]
  rotation=_bounded_vector(raw[...,:3],math.radians(self.plan['max_rotation_deg']))
  translation=_bounded_vector(raw[...,3:6],self.plan['max_translation_A'])
  bounds=raw.new_tensor(self.plan['max_chi_deg'])*math.pi/180
  chi_delta=raw[...,6:].tanh()*bounds*p['valid']
  
  slot=torch.nn.functional.one_hot(p['selected'],m['chi_beams'].shape[2]).to(raw.dtype)
  delta=chi_delta[:,:,None,:]*slot[...,None]
  sin,cos=m['chi_beams'].unbind(-1);ds,dc=delta.sin(),delta.cos()
  corrected=torch.stack([sin*dc+cos*ds,cos*dc-sin*ds],-1)
  xyz,_,_,_=mode_coordinates(p['bb'],f['res_types'],p['mask'],corrected,m['beam_log_probs'],proline_logits=m['proline_pucker_logits'],proline_pucker=m['proline_pucker'])
  xyz=xyz[p['bi'],p['ri'],p['selected']]
  local=torch.einsum('blij,blaj->blai',p['frame'].transpose(-1,-2),xyz-xyz[:,:,1:2])
  eye=torch.eye(3,device=xyz.device,dtype=xyz.dtype)
  local_delta=torch.einsum('blij,blaj->blai',proper_rotation(rotation)-eye,local)+translation[:,:,None]
  pred=xyz+torch.einsum('blij,blaj->blai',p['frame'],local_delta)
  pred=torch.where(p['mask'][...,None],pred,0.)
  penalty=(rotation.square().sum(-1)/math.radians(self.plan['max_rotation_deg'])**2+translation.square().sum(-1)/self.plan['max_translation_A']**2+((chi_delta/bounds).square()*p['valid']).sum(-1)/p['valid'].sum(-1).clamp_min(1))
  penalty=(penalty*pm).sum()/pm.sum().clamp_min(1)
  return dict(pred_fullprecision=pred,selected_mode=p['selected'],logits=p['scores'],chemical_mask=p['mask'],penalty=penalty,rotation=rotation,translation=translation,chi_delta=chi_delta)
 @torch.no_grad()
 def predict(self,backend,x):return self(self.prepare(backend,x))
