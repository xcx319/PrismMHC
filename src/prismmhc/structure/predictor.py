from __future__ import annotations

import math
import time

import numpy as np
import torch

from .runtime import OnlinePredictor, write_pdb, numerical_settings

from . import features as cf

from . import graph_geometry as gg
from . import graph_projector as gp

from .cuda_graph import GraphCall

from .graph_features import install_trunk, make_features_function, install_anchor_frame

class FastPredictor:
 def __init__(self):
  self.original=OnlinePredictor()
  self.head=self.original.head;self.backbone=self.original.backbone;self.structure=self.original.structure
  install_trunk(self.structure);install_anchor_frame(self.structure);self.make_features=make_features_function()
  self.feature_graphs={};self.projector_graph=None;self.geometry_graphs={};self.compile_records=[];self.solver_infos=[]
  self.geometry=gg.GeometryLayer(gg.GeometryConfig(**self.head.plan['geometry']))
  self.head.input_backbone=self.input_backbone
  self.head.final_geometry.forward=self.final_geometry
  self.raw_table=self.head.final_geometry.table
  gen=torch.Generator(device='cuda:0').manual_seed(42)
  self.noise=torch.randn((8,15,14,3),device='cuda:0',generator=gen)
 def make_graph(self,label,fn,args):
  t=time.perf_counter();g=GraphCall(fn,args);self.compile_records.append({'label':label,'seconds':time.perf_counter()-t});return g
 @torch.inference_mode()
 def hidden(self,tokens,pep_start,pep_length):
  model=self.backbone;valid=tokens!=model.tokenizer.pad_token_id;allowed=(valid[:,:,None]==valid[:,None,:])[:,None];x=model.embed(tokens);mh=[];ph=[]
  for li,block in enumerate(model.transformer.blocks):
   att=block.attn;q,k,v=att.layernorm_qkv(x).chunk(3,-1);q,k=att.q_ln(q).to(q.dtype),att.k_ln(k).to(k.dtype);q,k=att._apply_rotary(q,k)
   b,l,d=q.shape;h=att.n_heads;q,k,v=[z.reshape(b,l,h,d//h).transpose(1,2) for z in (q,k,v)]
   alpha=torch.nan_to_num(((q@k.transpose(-1,-2))/math.sqrt(d//h)).masked_fill(~allowed,float('-inf')).softmax(-1),nan=0.)
   x=x+att.out_proj((alpha@v).transpose(1,2).reshape(b,l,d))/block.scaling_factor
   x=x+block.ffn(x)/block.scaling_factor
   if li>=26:
    mh.append(x[:,1:181].to(torch.float16).float());p=torch.zeros(b,15,d,device=x.device)
    p[0,:pep_length]=x[0,pep_start:pep_start+pep_length].to(torch.float16).float();ph.append(p)
  return torch.stack(ph,1),torch.stack(mh,1)
 def features(self,inputs,index):
  row=inputs.rows[index];tok=self.backbone.tokenizer
  mhc=tok.encode(inputs.seq[row['allele']][:346],add_special_tokens=False);pep=tok.encode(row['peptide'],add_special_tokens=False)
  token_ids=[tok.cls_token_id]+mhc+[tok.chain_break_token_id]+pep+[tok.eos_token_id]
  tokens=torch.tensor([token_ids],device='cuda:0');values=cf.tensor_inputs(inputs,[index],'cuda:0');key=(len(token_ids),len(mhc)+2,len(pep))
  if key not in self.feature_graphs:
   def fn(tokens,values,noise):
    hp,hm=self.hidden(tokens,key[1],key[2]);iv=dict(values,h_pep=hp,h_mhc=hm)
    tr=self.structure.run_trunk(hp,hm,iv['t_mhc_ca'],iv['pep_mask'],iv['mhc_mask'],iv['scaffold_atom14_mhc'],iv['scaffold_mask_mhc'])
    output=cf.sample_from_trunk(self.structure,tr,iv['pep_mask'],iv['mhc_mask'],iv['chemical_mask'],iv['t_mhc_ca'],cf.RolloutConfig(n_steps=16,n_samples=8,grad_last_k=0,final_euler=True),noise=noise)
    ok=iv['mhc_mask'].any(-1).all() & (torch.isfinite(output['pep_atom14']).all(-1) | ~iv['chemical_mask'].bool()).all()
    return self.make_features(tr,iv,output['pep_atom14'],k_neighbors=12),iv['chemical_mask'],ok
   self.feature_graphs[key]=self.make_graph('features_'+str(key),fn,(tokens,values,self.noise))
  f,cm,ok=self.feature_graphs[key](tokens,values,self.noise);self.feature_valid=ok
  return f,cm
 def input_backbone(self,x):
  f=x.features;cm=x.chemical_mask.bool()&f['pep_mask'][...,None].bool()
  if self.projector_graph is None:
   def fn(a,rt,cm):
    gp._SOLVE_INFOS.clear();c=self.head.input_spec
    result=gp.project_backbone(a,rt,cm,iterations=c.iterations,ca_sigma=c.ca_sigma,frame_sigma=c.frame_sigma,damping=c.damping)
    return result,torch.stack(gp._SOLVE_INFOS).abs().amax()
   self.projector_graph=self.make_graph('projector',fn,(f['sampled_atom14'],f['res_types'],cm))
  projected,info=self.projector_graph(f['sampled_atom14'],f['res_types'],cm);self.solver_infos.append(info)
  return torch.cat((projected[:,:,:4],torch.zeros_like(projected[:,:,4:])),2)
 def final_geometry(self,pred,mask,sequence,return_diagnostics=False):
  
  gg.chemical_topology.cache_clear();self.geometry.tables.clear()
  table=self.geometry.table(sequence,mask,pred.device,torch.float64)
  key=(tuple(pred.shape),tuple((k,tuple(v.shape),str(v.dtype)) for k,v in sorted(table.items())))
  if key not in self.geometry_graphs:
   def fn(a,mask,t):
    gg._SOLVE_INFOS.clear();out=self.geometry(a,mask,'A'*len(sequence),False,table=t)
    return out,torch.stack(gg._SOLVE_INFOS).abs().amax()
   self.geometry_graphs[key]=self.make_graph('geometry_'+str(len(self.geometry_graphs)),fn,(pred,mask,table))
  out,info=self.geometry_graphs[key](pred,mask,table);self.solver_infos.append(info)
  if return_diagnostics:return out,{'terms':{},'active_atoms':len(table['flat'])}
  return out
 @torch.no_grad()
 def predict(self,inputs,index,path):
  torch.cuda.synchronize();start=time.perf_counter();self.original.clear_query_caches();self.solver_infos=[];numerical_settings()
  f,cm=self.features(inputs,index);out=self.head.serve(f,cm)
  full=out['pred_fullprecision'][0].cpu().numpy();mask=out['chemical_mask'][0].cpu().numpy()
  if torch.stack(self.solver_infos).abs().amax().item()!=0:raise RuntimeError('Linear solve failed')
  if not self.feature_valid.item():raise RuntimeError('Invalid online features')
  if not np.isfinite(full).all():raise RuntimeError('Nonfinite output')
  row=inputs.rows[index];L=len(row['peptide']);export=np.round(full[:L].astype(np.float64),3).astype(np.float32)
  write_pdb(path,row['peptide'],row['allele'],export,mask[:L],inputs,index)
  torch.cuda.synchronize();elapsed=time.perf_counter()-start
  assert not inputs.target_access_attempts
  return dict(seconds=elapsed,fullprecision=full.copy(),export=export,mask=mask.copy(),features=f)
