from __future__ import annotations

import inspect
import textwrap
import types

import torch

from . import features as cf

def install_trunk(model):
 original=model.run_trunk.__func__;env=dict(original.__globals__)
 env['_POCKET_POS_GPU']=torch.tensor(env['POCKET_POS'],device='cuda:0')
 source=textwrap.dedent(inspect.getsource(original)).replace('torch.tensor(POCKET_POS, device=t_mhc_ca.device)','_POCKET_POS_GPU')
 exec(compile(source,__file__+':run_trunk','exec'),env)
 model.run_trunk=types.MethodType(env['run_trunk'],model)

def make_features_function():
 original=inspect.unwrap(cf.make_features);env=dict(original.__globals__);source=textwrap.dedent(inspect.getsource(original))
 source=source.replace("    if not mm.any(-1).all():raise ValueError('Every sample needs an observed MHC context')\n",'')
 source=source.replace("    if not torch.isfinite(p[cm]).all():raise ValueError('Nonfinite sampled coordinates')\n",'')
 exec(compile(source,__file__+':make_features','exec'),env)
 return env['make_features']

_POCKETS={}

def install_anchor_frame(model):
 original=inspect.unwrap(model.trunk.forward.__func__);env=dict(original.__globals__)
 anchor=env['compute_anchor_pocket_frame'];ae=dict(anchor.__globals__)
 def indices(name,length,device):
  key=(name,length,str(device))
  if key not in _POCKETS:
   _POCKETS[key]=torch.tensor([i for i in ae[name+'_POCKET'] if i<length],device=device)
  return _POCKETS[key]
 ae['_pocket_indices']=indices
 src=textwrap.dedent(inspect.getsource(anchor)).replace('[i for i in B_POCKET if i < L]',"_pocket_indices('B',L,mhc_ca.device)").replace('[i for i in F_POCKET if i < L]',"_pocket_indices('F',L,mhc_ca.device)")
 exec(compile(src,__file__+':anchor_frame','exec'),ae)
 env['compute_anchor_pocket_frame']=ae['compute_anchor_pocket_frame'];env['_pocket_indices']=indices
 src=textwrap.dedent(inspect.getsource(original)).replace('[i for i in B_POCKET if i < Lm_]',"_pocket_indices('B',Lm_,t_mhc_ca.device)").replace('[i for i in F_POCKET if i < Lm_]',"_pocket_indices('F',Lm_,t_mhc_ca.device)")
 exec(compile(src,__file__+':trunk_forward','exec'),env)
 model.trunk.forward=types.MethodType(env['forward'],model.trunk)
