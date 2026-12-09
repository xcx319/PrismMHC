from __future__ import annotations

from dataclasses import dataclass, asdict

import math

import torch

from .chemistry import chi_pi_periodic

from .sidechain_chemistry import _chemistry

VERSION='hierarchical_diverse_modes_v2'

@dataclass(frozen=True)
class HierarchicalConfig:
    chi1_modes:int=4
    chi2_modes:int=2
    min_separation_deg:float=35.
    distal_beam_width:int=2
    @property
    def max_modes(self):return self.chi1_modes*self.chi2_modes

def circular_nms(sincos,log_probs,n_select,*,pi_periodic,min_separation_deg):

    if sincos.shape!=(*log_probs.shape,2):raise ValueError('NMS pool shape')
    if not 1<=n_select<=log_probs.shape[-1] or not 0<min_separation_deg<=180:raise ValueError('NMS settings')
    available=log_probs.isfinite();rows=torch.arange(len(log_probs),device=log_probs.device)
    choices=[];values=[];threshold=min_separation_deg*math.pi/180
    s,c=sincos.unbind(-1)
    for _ in range(n_select):
        value,index=log_probs.masked_fill(~available,-torch.inf).max(-1)
        ss,cc=sincos[rows,index].unbind(-1)
        delta=torch.atan2(s*cc[:,None]-c*ss[:,None],s*ss[:,None]+c*cc[:,None]).abs()
        delta=torch.where(pi_periodic[:,None],torch.minimum(delta,(math.pi-delta).abs()),delta)
        available=available&((delta>=threshold)|~value.isfinite()[:,None])
        choices.append(index);values.append(value)
    return torch.stack(choices,-1),torch.stack(values,-1)

@torch.no_grad()
def predict_diverse_modes(head,features,config=None):

    cfg=config or HierarchicalConfig();n=head.config.bins
    if not (1<=cfg.chi1_modes<=n and 1<=cfg.chi2_modes<=n and 1<=cfg.distal_beam_width<=n):raise ValueError('Invalid branch widths')
    if cfg.max_modes>64:raise ValueError('Bounded interface supports at most64 slots')
    context=head.encode(features);B,L,D=context.shape;N=B*L;ctx=context.reshape(N,D)
    rt=features['res_types'].reshape(N).clamp(0,20);valid_chi=_chemistry(rt)
    pm=features['pep_mask'].reshape(N).bool();periodic=torch.as_tensor(chi_pi_periodic,device=ctx.device).bool()[rt]
    rows=torch.arange(N,device=ctx.device);R,C=cfg.chi1_modes,cfg.chi2_modes
    empty=ctx.new_zeros(N,1,4,2);empty_valid=torch.zeros(N,1,4,device=ctx.device,dtype=torch.bool)
    logits,offset=head._one(ctx[:,None],empty,empty_valid,0)
    lp=logits[:,0].log_softmax(-1);absent=torch.full_like(lp,-torch.inf);absent[:,0]=0
    lp=torch.where(valid_chi[:,0,None],lp,absent).masked_fill(~pm[:,None],-torch.inf)
    angle=head.centers[None]+offset[:,0];sc=torch.stack((angle.sin(),angle.cos()),-1)
    fallback=torch.zeros_like(sc);fallback[...,1]=1
    sc=torch.where(valid_chi[:,0,None,None],sc,fallback)
    root_index,root_lp=circular_nms(sc,lp,R,pi_periodic=periodic[:,0],min_separation_deg=cfg.min_separation_deg)
    prefix=ctx.new_zeros(N,R,4,2);valid=torch.zeros(N,R,4,device=ctx.device,dtype=torch.bool)
    prefix[:,:,0]=sc[rows[:,None],root_index];valid[:,:,0]=valid_chi[:,0,None]
    bins=torch.zeros(N,R,4,device=ctx.device,dtype=torch.long);bins[:,:,0]=root_index
    logits,offset=head._one(ctx[:,None].expand(-1,R,-1),prefix,valid,1)
    lp2=logits.log_softmax(-1);absent=torch.full_like(lp2,-torch.inf);absent[...,0]=0
    lp2=torch.where(valid_chi[:,1,None,None],lp2,absent)
    lp2=lp2.masked_fill(~root_lp.isfinite()[...,None],-torch.inf)
    angle=head.centers[None,None]+offset;sc2=torch.stack((angle.sin(),angle.cos()),-1)
    fallback=torch.zeros_like(sc2);fallback[...,1]=1
    sc2=torch.where(valid_chi[:,1,None,None,None],sc2,fallback)
    index2,score2=circular_nms(sc2.flatten(0,1),lp2.flatten(0,1),C,
        pi_periodic=periodic[:,1,None].expand(-1,R).reshape(-1),min_separation_deg=cfg.min_separation_deg)
    index2=index2.reshape(N,R,C);score2=score2.reshape(N,R,C)
    prefix=prefix[:,:,None].expand(-1,-1,C,-1,-1).clone();valid=valid[:,:,None].expand(-1,-1,C,-1).clone();bins=bins[:,:,None].expand(-1,-1,C,-1).clone()
    prefix[:,:,:,1]=sc2.gather(2,index2[...,None].expand(-1,-1,-1,2));valid[:,:,:,1]=valid_chi[:,1,None,None]
    bins[:,:,:,1]=index2
    branch=R*C;prefix=prefix.reshape(N,branch,1,4,2);valid=valid.reshape(N,branch,1,4);bins=bins.reshape(N,branch,1,4)
    score=(root_lp[:,:,None]+score2).reshape(N,branch,1)
    for ci in (2,3):
        W=prefix.shape[2]
        logits,offset=head._one(ctx[:,None,None].expand(-1,branch,W,-1),prefix,valid,ci)
        lp=logits.log_softmax(-1);absent=torch.full_like(lp,-torch.inf);absent[...,0]=0
        lp=torch.where(valid_chi[:,ci,None,None,None],lp,absent)
        score,which=(score[...,None]+lp).flatten(-2).topk(min(cfg.distal_beam_width,W*n),-1)
        parent=which//n;choice=which%n
        prefix=prefix.gather(2,parent[...,None,None].expand(-1,-1,-1,4,2))
        valid=valid.gather(2,parent[...,None].expand(-1,-1,-1,4));bins=bins.gather(2,parent[...,None].expand(-1,-1,-1,4))
        selected_offset=offset.gather(2,parent[...,None].expand(-1,-1,-1,n)).gather(-1,choice[...,None]).squeeze(-1)
        angle=head.centers[choice]+selected_offset;sc=torch.stack((angle.sin(),angle.cos()),-1)
        fallback=torch.zeros_like(sc);fallback[...,1]=1
        sc=torch.where(valid_chi[:,ci,None,None,None],sc,fallback)
        prefix[:,:,:,ci]=sc;valid[:,:,:,ci]=valid_chi[:,ci,None,None];bins[:,:,:,ci]=choice
    
    pool=prefix[:,:,0];pool_bins=bins[:,:,0];scores=score[:,:,0]
    order=scores.argsort(dim=-1,descending=True,stable=True)
    pool=pool.gather(1,order[...,None,None].expand(-1,-1,4,2));pool_bins=pool_bins.gather(1,order[...,None].expand(-1,-1,4));scores=scores.gather(1,order)
    plogits=head.proline(context)
    return dict(chi_sincos=pool[:,0].reshape(B,L,4,2),chi_valid=valid_chi.reshape(B,L,4),
        chi_beams=pool.reshape(B,L,branch,4,2),beam_log_probs=scores.reshape(B,L,branch),beam_bins=pool_bins.reshape(B,L,branch,4),
        proline_pucker_logits=plogits,proline_pucker=plogits.argmax(-1),
        diversity=dict(version=VERSION,**asdict(cfg),max_modes=branch,
            finite_modes=scores.isfinite().sum(-1).reshape(B,L),
            root_order='marginal chi1 probability',chi2_order='conditional probability at selected root',
            distal_completion='best of bounded beam',log_probabilities='original summed autoregressive conditional logprob'))
