from __future__ import annotations

import torch

from .chemical_decoder import build_from_chi

def mode_coordinates(backbone,res_types,atom_mask,chi_beams,beam_log_probs,*,
                     proline_logits=None,proline_pucker=None):

    B,L,K=chi_beams.shape[:3]
    if chi_beams.shape!=(B,L,K,4,2) or beam_log_probs.shape!=(B,L,K):raise ValueError('Mode shape')
    if K<2 and proline_logits is not None:
        chi_beams=chi_beams.expand(-1,-1,2,-1,-1)
        beam_log_probs=torch.cat((beam_log_probs,torch.full_like(beam_log_probs,-torch.inf)),-1);K=2
    chi=chi_beams
    if proline_pucker is None:proline_pucker=(chi[...,0,0,0]>=0).long()
    puck=proline_pucker[:,:,None].expand(-1,-1,K).clone()
    lp=beam_log_probs
    if proline_logits is not None:
        pro=res_types.eq(14);classes=torch.arange(K,device=backbone.device).clamp_max(1)
        puck=torch.where(pro[...,None],classes[None,None],puck)
        plp=proline_logits.log_softmax(-1)
        if K>2:plp=torch.cat((plp,torch.full_like(lp[...,2:],-torch.inf)),-1)
        lp=torch.where(pro[...,None],plp,lp)
    
    bb=backbone[:,None].expand(-1,K,-1,-1,-1).flatten(0,1)
    rt=res_types[:,None].expand(-1,K,-1).flatten(0,1)
    mm=atom_mask[:,None].expand(-1,K,-1,-1).flatten(0,1)
    cc=chi.permute(0,2,1,3,4).flatten(0,1);pp=puck.transpose(1,2).flatten(0,1)
    xyz=build_from_chi(bb,rt,cc,mm,proline_pucker=pp).reshape(B,K,L,14,3).transpose(1,2)
    xyz=torch.cat((backbone[:,:,:4][:,:,None].expand(-1,-1,K,-1,-1),xyz[:,:,:,4:]),-2)
    return xyz,lp,puck,chi
