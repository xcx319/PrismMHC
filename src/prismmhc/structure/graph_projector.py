from __future__ import annotations

import torch

from .chemical_decoder import _tables, backbone_frame, _skew, _rotation_vector, _choose_cis_proline, _link_residual_jacobian, _unit

ALPHAS=tuple(2.**(-k) for k in range(10))+(0.,)

def project_backbone(coords_backbone,res_types,mask=None,*,iterations=128,
                     ca_sigma=.50,frame_sigma=.75,damping=.01,cis_proline=None,
                     return_diagnostics=False):

    original_dtype=coords_backbone.dtype
    if original_dtype not in (torch.float32,torch.float64):
        raise TypeError('Stable projection accepts FP32 or FP64 coordinates')
    coords_backbone=coords_backbone.to(torch.float64)
    if iterations not in (128,192,256):raise ValueError('Fixed iteration budget must be128,192,or256')
    if min(ca_sigma,frame_sigma,damping)<=0:raise ValueError('Positive scales required')
    rt=res_types.long().clamp(0,20);tab=_tables(coords_backbone.device,coords_backbone.dtype)
    am=tab['mask'][rt]
    if mask is not None:am=am&mask.bool()
    p=torch.where(am[...,None],coords_backbone,torch.zeros_like(coords_backbone))
    B,L=p.shape[:2];ca0=p[:,:,1];r0=backbone_frame(p)
    local=tab['local'][rt][:,:,:3]
    initial=torch.einsum('blij,blaj->blai',r0,local)+ca0[:,:,None]
    ca=ca0;rot=r0
    exists=am[:,:,:3].all(-1)&rt.ne(20)
    valid=exists[:,:-1]&exists[:,1:]
    if cis_proline is not None:
        if cis_proline.shape!=(B,L-1):raise ValueError('cis_proline must be [B,L-1]')
        cis=cis_proline.bool()&rt[:,1:].eq(14)
    
    ident=torch.eye(L,device=p.device,dtype=p.dtype)
    eye3=torch.eye(3,device=p.device,dtype=p.dtype)
    eye6l=torch.eye(6*L,device=p.device,dtype=p.dtype)
    scales=_constant(p,(frame_sigma,ca_sigma,frame_sigma))
    trace=[]
    for _ in range(iterations if L>1 else 0):
        offsets=torch.einsum('blij,blaj->blai',rot,local)
        x=offsets+ca[:,:,None]
        pts=torch.stack((ca[:,:-1],x[:,:-1,2],x[:,1:,0],ca[:,1:]),-2)
        if cis_proline is None:cis=_choose_cis_proline(pts,rt)
        residual,jac=_link_residual_jacobian(pts,ca,rt,cis,valid)
        tether=(x-initial)/scales[None,None,:,None]
        jt=torch.cat((eye3.expand(B,L,3,3,3),-_skew(offsets)),-1)/scales[None,None,:,None,None]
        jt=(jt[:,:,:,:,None,:]*ident[None,:,None,None,:,None]).flatten(1,3).flatten(-2)
        residual=torch.cat((residual,tether.flatten(1)),-1)
        jac=torch.cat((jac,jt),1)
        jtr=(jac.transpose(-1,-2)@residual[...,None]).squeeze(-1)
        h=jac.transpose(-1,-2)@jac+damping*eye6l
        delta=-_solve(h,jtr).reshape(B,L,6)
        shift,turn=delta[...,:3],delta[...,3:]

        ratio=torch.maximum(shift.norm(dim=-1).amax(-1)/.25,
                            turn.norm(dim=-1).amax(-1)/.30).clamp_min(1.)
        shift=shift/ratio[:,None,None];turn=turn/ratio[:,None,None]
        shift=torch.where(exists[...,None],shift,0.)
        turn=torch.where(exists[...,None],turn,0.)

        alpha=_constant(p,ALPHAS);n_alpha=len(ALPHAS)
        candidate_ca=ca[:,None]+alpha[None,:,None,None]*shift[:,None]
        candidate_r=_rotation_vector(alpha[None,:,None,None]*turn[:,None])@rot[:,None]
        candidate_x=torch.einsum('bslij,blaj->bslai',candidate_r,local)+candidate_ca[:,:,:,None]
        candidate_pts=torch.stack((candidate_ca[:,:,:-1],candidate_x[:,:,:-1,2],
                                   candidate_x[:,:,1:,0],candidate_ca[:,:,1:]),-2)
        candidate_rt=rt[:,None].expand(-1,n_alpha,-1).flatten(0,1)
        candidate_cis=(_choose_cis_proline(candidate_pts.flatten(0,1),candidate_rt)
                       if cis_proline is None else cis[:,None].expand(-1,n_alpha,-1).flatten(0,1))
        cr,_=_link_residual_jacobian(candidate_pts.flatten(0,1),candidate_ca.flatten(0,1),
                    candidate_rt,candidate_cis,
                    valid[:,None].expand(-1,n_alpha,-1).flatten(0,1))
        ct=(candidate_x-initial[:,None])/scales[None,None,None,:,None]
        energy=cr.square().sum(-1).reshape(B,n_alpha)+ct.square().sum((-1,-2,-3))
        chosen=energy.argmin(-1);batch=torch.arange(B,device=p.device)
        if return_diagnostics:
            trace.append(dict(alpha_index=chosen.detach(),cis_before=cis.detach(),
                objective_before=residual.square().sum(-1).detach(),
                objective_after=energy[batch,chosen].detach(),
                link_energy=cr.square().sum(-1).reshape(B,n_alpha)[batch,chosen].detach(),
                tether_energy=ct.square().sum((-1,-2,-3))[batch,chosen].detach(),
                gradient_max=jtr.abs().amax(-1).detach(),
                shift_max=shift.norm(dim=-1).amax(-1).detach(),
                turn_max=turn.norm(dim=-1).amax(-1).detach(),
                cis_after=candidate_cis.reshape(B,n_alpha,L-1)[batch,chosen].detach()))
        ca=candidate_ca[batch,chosen];rot=candidate_r[batch,chosen]
    
    transport=rot@r0.transpose(-1,-2)
    out=torch.einsum('blij,blaj->blai',transport,p-ca0[:,:,None])+ca[:,:,None]
    xyz=torch.einsum('blij,blaj->blai',rot,local)+ca[:,:,None]
    out=torch.cat((xyz,out[:,:,3:]),-2)

    if L>1:
        c=xyz[:,:-1,2];axis=_unit(c-ca[:,:-1]);toward=xyz[:,1:,0]-c
        perp=_unit(toward-(toward*axis).sum(-1,keepdim=True)*axis)
        oxy_local=tab['local'][rt[:,:-1],3]
        oxy=c+oxy_local[...,0,None]*axis-oxy_local[...,1,None].abs()*perp
        oxy=torch.where(valid[...,None],oxy,out[:,:-1,3])
        oxy=torch.cat((oxy,out[:,-1:,3]),1)
        out=torch.cat((out[:,:,:3],oxy[:,:,None],out[:,:,4:]),2)
    out=torch.where(am[...,None],out,torch.zeros_like(out)).to(original_dtype)
    if return_diagnostics:
        records={k:torch.stack([item[k] for item in trace]) for k in trace[0]} if trace else {}
        return out,dict(iterations=iterations,internal_dtype='float64',output_dtype=str(original_dtype),
                        valid_links=valid.detach(),alphas=ALPHAS,trace=records)
    return out

_SOLVE_INFOS=[]

def _solve(a,b):
    result,info=torch.linalg.solve_ex(a,b,check_errors=False)
    _SOLVE_INFOS.append(info)
    return result

_CONST={}

def _constant(ref,values):
    key=(str(ref.device),ref.dtype,tuple(values))
    if key not in _CONST:_CONST[key]=ref.new_tensor(values)
    return _CONST[key]
