from __future__ import annotations

from dataclasses import dataclass, asdict

from functools import lru_cache

import math

import numpy as np

import torch

from torch import nn

from . import fast_geometry as chemistry

from .torsion_preserving_geometry import torsion_indices

@dataclass(frozen=True)
class GeometryConfig:
    iterations: int = 32
    damping: float = .1
    max_atom_step: float = .20
    ca_sigma: float = .05
    atom_sigma: float = .75
    plane_sigma: float = .05
    clash_overlap: float = .30
    clash_sigma: float = .05
    chirality_min_volume: float = .50
    chirality_weight: float = 100.
    torsion_sigma_deg: float = 1.
    omega_sigma: float = .10
    outlier_guard_sigma: float = 3.0
    outlier_guard_weight: float = 100.0

def norm(x): return (x.square().sum(-1)+1e-16).sqrt()

def unit(x): return x/norm(x)[..., None]

def bond(p): return norm(p[0]-p[1]).reshape(1)

def angle(p): return (unit(p[0]-p[1])*unit(p[2]-p[1])).sum().reshape(1)

def plane(p): return ((p[3]-p[0])*unit(torch.linalg.cross(p[1]-p[0],p[2]-p[0]))).sum().reshape(1)

def chirality(p): return (torch.linalg.cross(unit(p[1]-p[0]),unit(p[2]-p[0]))*unit(p[3]-p[0])).sum().reshape(1)

def torsion(p):
    a,b,c,d=p.unbind(0);axis=unit(c-b)
    v=a-b;v=unit(v-(v*axis).sum()*axis)
    w=d-c;w=unit(w-(w*axis).sum()*axis)
    return torch.stack(((torch.linalg.cross(axis,v)*w).sum(),(v*w).sum()))

def batched_torsion(p):
    
    return p.new_empty((0,2)) if p.shape[0]==0 else torch.func.vmap(torsion)(p)

@lru_cache(maxsize=4096)
def chemical_topology(sequence,mask_bytes):
    mask=np.frombuffer(mask_bytes,dtype=np.bool_).reshape(len(sequence),14)
    t=chemistry._topology(sequence,mask)
    t['chi_idx']=torsion_indices(sequence,t).numpy()

    intra=sum(1 for r,aa in enumerate(sequence) for ats,_,_ in chemistry.ANGLES[chemistry.restype_1to3[aa]]
              if all(mask[r,chemistry.restype_name_to_atom14_names[chemistry.restype_1to3[aa]].index(a)] for a in ats))
    t['angle_degree_units']=np.array([True]*intra+[False]*(len(t['angle_idx'])-intra),dtype=bool)

    lu={int(f):i for i,f in enumerate(t['flat'])};omega=[];pro=[]
    for i in range(len(sequence)-1):
        ids=[lu.get(i*14+1),lu.get(i*14+2),lu.get((i+1)*14),lu.get((i+1)*14+1)]
        if all(j is not None for j in ids):omega.append(ids);pro.append(sequence[i+1]=='P')
    t['omega_idx']=np.asarray(omega,dtype=np.int64).reshape(-1,4)
    t['omega_pro']=np.asarray(pro,dtype=np.bool_)
    return t

class GeometryLayer(nn.Module):

    def __init__(self,config=GeometryConfig()):
        super().__init__();self.config=config
        if not 1<=config.iterations<=32:raise ValueError('Fixed iterations 1..32')
        self.tables={}
    def table(self,sequence,mask,device,dtype):
        mb=mask.detach().cpu().numpy().astype(bool).tobytes()
        key=(sequence,mb,str(device),dtype)
        if key not in self.tables:
            t=chemical_topology(sequence,mb)
            self.tables[key]={k:torch.as_tensor(v,device=device,dtype=(torch.bool if np.asarray(v).dtype.kind=='b' else torch.long if np.asarray(v).dtype.kind in 'iu' else dtype)) for k,v in t.items() if k!='mask'}
        return self.tables[key]
    def blocks(self,x,start,t):
        """(name, local function, index, target, weight); Jacobians stay live."""
        c=self.config
        yield 'bond',bond,t['bond_idx'],t['bond_mean'][:,None],1/t['bond_sd'][:,None]
        yield 'angle',angle,t['angle_idx'],t['angle_mean'][:,None],1/t['angle_sd'][:,None]
        yield 'plane',plane,t['plane_idx'],0.,1/c.plane_sigma
        def chiral_res(p):return torch.relu(c.chirality_min_volume-chirality(p))
        yield 'chirality',chiral_res,t['chiral_idx'],0.,math.sqrt(c.chirality_weight)
        def clash_res(p):return -bond(p)
        
        yield 'clash',clash_res,t['clash_idx'],(-t['clash_radii']+c.clash_overlap)[:,None],1/c.clash_sigma
        idx=t['chi_idx'];original=batched_torsion(start[idx])
        yield 'predicted_torsion_restraint',torsion,idx,original,1/math.radians(c.torsion_sigma_deg)
        idx=t['omega_idx'];omega=batched_torsion(start[idx]);cis=t['omega_pro']&(omega[:,1]>0)
        target=torch.stack((torch.zeros_like(omega[:,0]),torch.where(cis,1.,-1.)),-1)
        yield 'omega',torsion,idx,target,1/c.omega_sigma
    def residuals_and_jacobian(self,x,start,t,linearize=True):
        n=x.numel();rs=[];js=[];terms={}
        for name,fun,idx,target,weight in self.blocks(x,start,t):
            if idx.shape[0]==0:
                terms[name]=x.sum()*0.
                if name in ('bond','angle'):terms[name+'_guard']=x.sum()*0.
                continue
            p=x[idx];v=torch.func.vmap(fun)(p);r=(v-target)*weight
            if linearize:
                local=torch.func.vmap(torch.func.jacrev(fun))(p)
                w=weight.to(device=x.device,dtype=x.dtype) if isinstance(weight,torch.Tensor) else torch.full((),weight,device=x.device,dtype=x.dtype)
                if w.ndim:local=local*w[...,None,None]
                else:local=local*w
            if name=='clash':
                active=r>0;r=r.relu()
                if linearize:local=local*active[...,None,None]
            terms[name]=r.square().sum();rs.append(r.flatten())
            guard=None
            if name in ('bond','angle'):
                margin=self.config.outlier_guard_sigma
                lo=torch.full_like(r,-margin);hi=torch.full_like(r,margin)
                if name=='angle':
                    mu=t['angle_mean'][:,None];sd=t['angle_sd'][:,None]
                    theta=torch.acos(mu.clamp(-1.+1e-12,1.-1e-12))
                    angular_sd=sd/(1.-mu.square()).sqrt()
                    exactlo=(torch.cos((theta+margin*angular_sd).clamp(max=math.pi))-mu)/sd
                    exacthi=(torch.cos((theta-margin*angular_sd).clamp(min=0.))-mu)/sd
                    degree=t['angle_degree_units'][:,None]
                    lo=torch.where(degree,exactlo,lo);hi=torch.where(degree,exacthi,hi)

                w=math.sqrt(self.config.outlier_guard_weight)
                guard=w*(torch.relu(lo-r)+torch.relu(r-hi))
                terms[name+'_guard']=guard.square().sum();rs.append(guard.flatten())
            if linearize:

                cols=(idx[...,None]*3+torch.arange(3,device=x.device)).flatten(1)
                cols=cols[:,None,:].expand(-1,r.shape[1],-1).flatten(0,1)
                local=local.flatten(-2).flatten(0,1)
                j=x.new_zeros((r.numel(),n)).scatter_add(1,cols,local);js.append(j)
                if guard is not None:
                    multiplier=w*((r>hi).to(r.dtype)-(r<lo).to(r.dtype))
                    js.append(j*multiplier.flatten()[:,None])
        for name,idx,sigma in [('all_atom_restraint',torch.arange(len(x),device=x.device),self.config.atom_sigma),('ca_restraint',t['ca'],self.config.ca_sigma)]:
            r=(x[idx]-start[idx])/sigma;terms[name]=r.square().sum();rs.append(r.flatten())
            if linearize:
                cols=(idx[:,None]*3+torch.arange(3,device=x.device)).flatten()
                js.append(torch.eye(n,device=x.device,dtype=x.dtype)[cols]/sigma)
        return torch.cat(rs),torch.cat(js) if linearize else None,terms
    def forward(self,pred,mask,sequence,return_diagnostics=False,table=None):
        if pred.shape!=(len(sequence),14,3) or mask.shape!=pred.shape[:-1]:raise ValueError('Unpadded L14 coordinates required')
        input_dtype=pred.dtype;t=table if table is not None else self.table(sequence,mask,pred.device,torch.float64)
        start=pred.reshape(-1,3)[t['flat']].double();x=start
        identity=torch.eye(x.numel(),device=x.device,dtype=x.dtype)
        histories=[]
        for _ in range(self.config.iterations):
            r,j,terms=self.residuals_and_jacobian(x,start,t)
            h=j.T@j+self.config.damping*identity
            delta=_solve(h,-j.T@r).reshape(-1,3)
            scale=(norm(delta).amax()/self.config.max_atom_step).clamp_min(1.)
            delta=delta/scale
            choices=[x]+[x+a*delta for a in (1.,.5,.25,.125)]
            energies=torch.func.vmap(lambda v: self.residuals_and_jacobian(v,start,t,False)[0].square().sum())(torch.stack(choices))
            chosen=energies.argmin();x=torch.index_select(torch.stack(choices),0,chosen.reshape(1)).squeeze(0)
            if return_diagnostics:histories.append(energies[chosen].detach())
        flat=pred.reshape(-1,3).index_copy(0,t['flat'],x.to(input_dtype));out=flat.reshape_as(pred)
        if not return_diagnostics:return out
        r,_,terms=self.residuals_and_jacobian(x,start,t,False)
        return out,dict(energy_history=torch.stack(histories),terms=terms,final_energy=r.square().sum()/len(x),active_atoms=len(x),config=asdict(self.config))

_SOLVE_INFOS=[]

def _solve(a,b):
    result,info=torch.linalg.solve_ex(a,b,check_errors=False)
    _SOLVE_INFOS.append(info)
    return result
