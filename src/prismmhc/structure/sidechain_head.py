from __future__ import annotations

import math

from functools import lru_cache

from dataclasses import dataclass

import numpy as np

import torch

from torch import nn

from torch.nn import functional as F

from .chemistry import resnames, restype_name_to_atom14_names, chi_angles_atoms

_SYMMETRY = {'ASP':[('OD1','OD2')], 'GLU':[('OE1','OE2')],
             'PHE':[('CD1','CD2'),('CE1','CE2')],
             'TYR':[('CD1','CD2'),('CE1','CE2')],
             'VAL':[('CG1','CG2')], 'LEU':[('CD1','CD2')],
             'ARG':[('NH1','NH2')]}

def _constants():
    idx=np.zeros((21,4,4),np.int64);valid=np.zeros((21,4),bool)
    perm=np.tile(np.arange(14),(21,1))
    for ri,rn in enumerate(resnames[:20]):
        names=restype_name_to_atom14_names[rn]
        for ci,atoms in enumerate(chi_angles_atoms[rn]):
            idx[ri,ci]=[names.index(x) for x in atoms];valid[ri,ci]=True
        for x,y in _SYMMETRY.get(rn,[]):
            i,j=names.index(x),names.index(y);perm[ri,i]=j;perm[ri,j]=i
    return dict(idx=idx,valid=valid,perm=perm)

_CONSTANTS=_constants()

PRO=resnames.index('PRO')

@lru_cache(maxsize=8)
def _tables(device):
    return {k:torch.as_tensor(v,device=device) for k,v in _CONSTANTS.items()}

def _unit(v):
    return v/torch.linalg.vector_norm(v,dim=-1,keepdim=True).clamp_min(1e-8)

def _torsion(p):
    a,b,c,d=p.unbind(-2);axis=_unit(c-b)
    v=a-b;v=v-(v*axis).sum(-1,keepdim=True)*axis
    w=d-c;w=w-(w*axis).sum(-1,keepdim=True)*axis
    valid=(torch.linalg.vector_norm(v,dim=-1)>1e-5)&(torch.linalg.vector_norm(w,dim=-1)>1e-5)&(torch.linalg.vector_norm(c-b,dim=-1)>1e-5)
    v,w=_unit(v),_unit(w)
    sc=torch.stack(((torch.cross(axis,v,dim=-1)*w).sum(-1),(v*w).sum(-1)),-1)
    fallback=torch.zeros_like(sc);fallback[...,1]=1
    return torch.where(valid[...,None],sc,fallback),valid

def chi_from_coordinates(coords,res_types,mask):
    """Observed torsion sin/cos and eligibility; degeneracies stay ineligible."""
    tab=_tables(coords.device);rt=res_types.long().clamp(0,20)
    m=mask.bool();p=torch.where(m[...,None],coords,torch.zeros_like(coords))
    ci=tab['idx'][rt];B,L=p.shape[:2]
    bi=torch.arange(B,device=p.device)[:,None,None,None]
    li=torch.arange(L,device=p.device)[None,:,None,None]
    sc,geometric=_torsion(p[bi,li,ci])
    valid=tab['valid'][rt]&m[bi,li,ci].all(-1)&geometric
    fallback=torch.zeros_like(sc);fallback[...,1]=1
    return torch.where(valid[...,None],sc,fallback),valid

@torch.no_grad()
def make_features(tr,batch,sampled_coords,k_neighbors=12):
    """Deterministic compact cache; every geometric feature is from a sample.

    tr: frozen s_pep_final[B,L,512], s_mhc_final[B,M,512], pair_final[B,L,M,256].
    batch: res_types_pep, pep_mask, mhc_mask, chemical_mask and t_mhc_ca.
    Returned neighbor slots are nearest valid MHC C-alpha atoms in ascending
    distance. No true peptide coordinates are read. K stays fixed in protocol.
    """
    if not 1<=k_neighbors<=batch['t_mhc_ca'].shape[1]:
        raise ValueError('Invalid fixed nearest-MHC context size')
    p=sampled_coords;rt=batch['res_types_pep'].long();pm=batch['pep_mask'].bool()
    cm=batch['chemical_mask'].bool();mhc=batch['t_mhc_ca'];mm=batch['mhc_mask'].bool()
    if not mm.any(-1).all():raise ValueError('Every sample needs an observed MHC context')
    if not torch.isfinite(p[cm]).all():raise ValueError('Nonfinite sampled coordinates')
    p=torch.where(cm[...,None],p,torch.zeros_like(p))
    ca=p[:,:,1];ex=_unit(p[:,:,2]-ca);raw=p[:,:,0]-ca
    orth=raw-(raw*ex).sum(-1,keepdim=True)*ex;ey=_unit(orth)
    rotation=torch.stack((ex,ey,torch.cross(ex,ey,dim=-1)),-1)
    frame_ok=cm[:,:,:3].all(-1)&(torch.linalg.vector_norm(orth,dim=-1)>1e-5)&(torch.linalg.vector_norm(p[:,:,2]-ca,dim=-1)>1e-5)
    delta=mhc[:,None]-ca[:,:,None];dist=torch.linalg.vector_norm(delta,dim=-1)
    ni=dist.masked_fill(~mm[:,None],float('inf')).topk(k_neighbors,largest=False,sorted=True).indices
    B,L=pm.shape;bi=torch.arange(B,device=p.device)[:,None,None];li=torch.arange(L,device=p.device)[None,:,None]
    local=torch.einsum('blij,blkj->blki',rotation.transpose(-1,-2),delta[bi,li,ni])
    nm=mm[bi,ni]&pm[...,None]
    local=torch.where(nm[...,None],local,torch.zeros_like(local))
    input_chi,input_valid=chi_from_coordinates(p,rt,cm)
    bbt=torch.zeros(B,L,2,2,device=p.device,dtype=p.dtype);bbt[...,1]=1
    bbv=torch.zeros(B,L,2,device=p.device,dtype=torch.bool)
    if L>1:
        sc,v=_torsion(torch.stack((p[:,:-1,2],p[:,1:,0],p[:,1:,1],p[:,1:,2]),-2))
        bbt[:,1:,0]=sc;bbv[:,1:,0]=v&cm[:,:-1,2]&cm[:,1:,:3].all(-1)
        sc,v=_torsion(torch.stack((p[:,:-1,0],p[:,:-1,1],p[:,:-1,2],p[:,1:,0]),-2))
        bbt[:,:-1,1]=sc;bbv[:,:-1,1]=v&cm[:,:-1,:3].all(-1)&cm[:,1:,0]
    missing_torsion=torch.zeros_like(bbt);missing_torsion[...,1]=1
    bbt=torch.where(bbv[...,None],bbt,missing_torsion)
    length=pm.sum(-1).clamp_min(1).to(p.dtype)
    position=torch.arange(L,device=p.device,dtype=p.dtype)[None].expand(B,-1)/length[:,None]
    ca_n=torch.linalg.vector_norm(p[:,:,0]-ca,dim=-1)/1.46-1
    ca_c=torch.linalg.vector_norm(p[:,:,2]-ca,dim=-1)/1.53-1
    bbfeat=torch.cat((bbt.flatten(-2),bbv.to(p.dtype),input_chi.flatten(-2),
        input_valid.to(p.dtype),position[...,None],(length[:,None].expand(B,L)/15)[...,None],
        frame_ok.to(p.dtype)[...,None],ca_n[...,None],ca_c[...,None]),-1)
    assert bbfeat.shape[-1]==23
    return dict(pep_context=tr['s_pep_final'].detach(),
        neighbor_mhc=torch.where(nm[...,None],tr['s_mhc_final'][bi,ni],torch.zeros_like(tr['s_mhc_final'][bi,ni])).detach(),
        neighbor_pair=torch.where(nm[...,None],tr['pair_final'][bi,li,ni],torch.zeros_like(tr['pair_final'][bi,li,ni])).detach(),
        neighbor_local=local.detach(),neighbor_mask=nm,backbone_features=bbfeat.detach(),
        input_chi=input_chi.detach(),input_chi_valid=input_valid,
        res_types=rt,pep_mask=pm,sampled_atom14=sampled_coords.detach())

@dataclass(frozen=True)
class HeadConfig:
    bins:int=36
    width:int=256
    neighbor_width:int=64
    transformer_layers:int=1
    beam_width:int=4

class SidechainModeHead(nn.Module):
    """Autoregressive categorical modes; never average conformer coordinates."""
    def __init__(self,config=None):
        super().__init__();self.config=config or HeadConfig();c=self.config
        if c.bins<6 or c.width%4:raise ValueError('Invalid sidechain head dimensions')
        self.residue=nn.Embedding(21,32);self.pep=nn.Linear(512,128)
        self.mhc=nn.Linear(512,c.neighbor_width);self.pair=nn.Linear(256,c.neighbor_width)
        self.geom=nn.Sequential(nn.Linear(19,c.neighbor_width),nn.SiLU(),nn.Linear(c.neighbor_width,c.neighbor_width))
        self.attn=nn.Sequential(nn.Linear(3*c.neighbor_width,64),nn.SiLU(),nn.Linear(64,1))
        self.context=nn.Sequential(nn.Linear(128+c.neighbor_width+32+23,c.width),nn.LayerNorm(c.width),nn.SiLU(),nn.Linear(c.width,c.width))
        layer=nn.TransformerEncoderLayer(d_model=c.width,nhead=4,dim_feedforward=c.width*2,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.sequence=nn.TransformerEncoder(layer,num_layers=c.transformer_layers,enable_nested_tensor=False)
        self.step=nn.Embedding(4,16)
        self.chi=nn.Sequential(nn.Linear(c.width+12+16,128),nn.SiLU(),nn.Linear(128,2*c.bins))
        self.proline=nn.Sequential(nn.Linear(c.width,64),nn.SiLU(),nn.Linear(64,2))
        self.register_buffer('centers',-math.pi+(torch.arange(c.bins)+.5)*(2*math.pi/c.bins),persistent=True)

    def encode(self,features):
        f=features;x=f['neighbor_local'].float();dist=torch.linalg.vector_norm(x,dim=-1)
        centers=torch.linspace(0,20,16,device=x.device);rbf=torch.exp(-((dist[...,None]-centers)/2.)**2)
        geo=self.geom(torch.cat((rbf,_unit(x)),-1));mhc=self.mhc(f['neighbor_mhc']);pair=self.pair(f['neighbor_pair'])
        logits=self.attn(torch.cat((mhc,pair,geo),-1)).squeeze(-1)
        mask=f['neighbor_mask'].bool();logits=logits.masked_fill(~mask,-1e9)
        weights=logits.softmax(-1)*mask.to(logits.dtype)
        context=(weights[...,None]*(mhc+pair+geo)).sum(-2)
        h=self.context(torch.cat((self.pep(f['pep_context']),context,self.residue(f['res_types'].clamp(0,20)),f['backbone_features']),-1))
        h=self.sequence(h,src_key_padding_mask=~f['pep_mask'].bool())
        return h*f['pep_mask'][...,None]

    def _one(self,context,prefix,prefix_valid,ci):
        step=self.step.weight[ci].expand(*context.shape[:-1],16)
        inputs=torch.cat((context,prefix.flatten(-2),prefix_valid.to(context.dtype),step),-1)
        out=self.chi(inputs);n=self.config.bins
        return out[...,:n],out[...,n:].tanh()*(math.pi/n)

    def conditional(self,context,target,target_valid):
        """Teacher-forced factorization of the observed joint angle density."""
        prefix=torch.zeros_like(target);valid=torch.zeros_like(target_valid)
        logits=[];offsets=[]
        for ci in range(4):
            logit,offset=self._one(context,prefix,valid,ci)
            logits.append(logit);offsets.append(offset)
            ix=logit.argmax(-1);angle=self.centers[ix]+offset.gather(-1,ix[...,None]).squeeze(-1)
            fallback=torch.stack((angle.sin(),angle.cos()),-1).detach()
            value=torch.where(target_valid[...,ci,None],target[...,ci,:],fallback)

            selector=F.one_hot(torch.full_like(ix,ci),4).bool()
            prefix=torch.where(selector[...,None],value[...,None,:],prefix)
            valid=valid|selector
        return torch.stack(logits,-2),torch.stack(offsets,-2)

    def loss(self,features,targets,sample_weight=None,residual_weight=.2,proline_weight=1.):
        context=self.encode(features);B,L=context.shape[:2];n=self.config.bins
        target=targets['chi'];valid=targets['valid'].bool();branch_logs=[];branch_residual=[];bins=[]
        for branch in range(2):
            sc=target[:,:,branch];vm=valid[:,:,branch]
            angle=torch.atan2(sc[...,0],sc[...,1]);ix=torch.floor((angle+math.pi)/(2*math.pi/n)).long().remainder(n);bins.append(ix)
            logits,offsets=self.conditional(context,sc,vm)
            lp=logits.log_softmax(-1).gather(-1,ix[...,None]).squeeze(-1)
            branch_logs.append((lp*vm).sum(-1))
            observed_offset=torch.atan2(torch.sin(angle-self.centers[ix]),torch.cos(angle-self.centers[ix]))
            predicted=offsets.gather(-1,ix[...,None]).squeeze(-1)
            residual=F.smooth_l1_loss(predicted/(math.pi/n),observed_offset/(math.pi/n),reduction='none')
            branch_residual.append((residual*vm).sum(-1)/vm.sum(-1).clamp_min(1))

        same_valid=(valid[:,:,0]==valid[:,:,1]).all(-1)
        distinct=((bins[0]!=bins[1])&valid[:,:,0]).any(-1)
        use_alt=same_valid&distinct
        lp=torch.stack(branch_logs,-1);lp=torch.stack((lp[...,0],lp[...,1].masked_fill(~use_alt,-torch.inf)),-1)
        nchi=valid[:,:,0].sum(-1);nll=-torch.logsumexp(lp,-1)/nchi.clamp_min(1)
        resp=lp.softmax(-1).detach();residual=(torch.stack(branch_residual,-1)*resp).sum(-1)
        eligible=(nchi>0)&features['pep_mask'].bool()
        sw=torch.ones(B,device=context.device) if sample_weight is None else sample_weight.to(context).clamp_min(0)
        def aggregate(v,m):
            weight=m.to(v.dtype)*sw[:,None]
            return (v*weight).sum()/weight.sum().clamp_min(1e-8)
        nl=aggregate(nll,eligible);rl=aggregate(residual,eligible)
        plogits=self.proline(context);pv=targets['proline_valid']&features['pep_mask'].bool()
        pl=aggregate(F.cross_entropy(plogits.reshape(-1,2),targets['proline_pucker'].flatten(),reduction='none').reshape(B,L),pv)
        loss=nl+residual_weight*rl+proline_weight*pl
        terms=dict(sidechain_total=float(loss.detach()),chi_joint_nll=float(nl.detach()),
            chi_bin_residual=float(rl.detach()),proline_nll=float(pl.detach()),
            eligible_chi_residues=int(eligible.sum()),eligible_proline_residues=int(pv.sum()))
        return loss,terms

    @torch.no_grad()
    def predict(self,features,beam_width=None):
        """Return a joint categorical mode with within-bin offsets, per residue."""
        context=self.encode(features);B,L,D=context.shape;N=B*L;n=self.config.bins
        W=self.config.beam_width if beam_width is None else int(beam_width)
        if not 1<=W<=n:raise ValueError('Beam width outside valid range')
        ctx=context.reshape(N,D);rt=features['res_types'].reshape(N).clamp(0,20)
        chemistry=_tables(context.device)['valid'][rt]&~rt.eq(PRO)[:,None]
        prefix=context.new_zeros(N,1,4,2);valid=torch.zeros(N,1,4,device=context.device,dtype=torch.bool)
        scores=context.new_zeros(N,1)
        for ci in range(4):
            width=prefix.shape[1]
            logits,offset=self._one(ctx[:,None].expand(-1,width,-1),prefix,valid,ci)
            lp=logits.log_softmax(-1)
            absent=torch.full_like(lp,-torch.inf);absent[...,0]=0
            lp=torch.where(chemistry[:,ci,None,None],lp,absent)
            new_scores,indices=(scores[...,None]+lp).flatten(1).topk(min(W,width*n),dim=-1)
            parent=indices//n;choice=indices%n
            gather=parent[...,None,None].expand(-1,-1,4,2)
            next_prefix=prefix.gather(1,gather)
            next_valid=valid.gather(1,parent[...,None].expand(-1,-1,4))
            selected_offset=offset.gather(1,parent[...,None].expand(-1,-1,n)).gather(-1,choice[...,None]).squeeze(-1)
            angle=self.centers[choice]+selected_offset
            sc=torch.stack((angle.sin(),angle.cos()),-1)
            fallback=torch.zeros_like(sc);fallback[...,1]=1
            sc=torch.where(chemistry[:,ci,None,None],sc,fallback)
            next_prefix[:,:,ci]=sc;next_valid[:,:,ci]=chemistry[:,ci,None]
            prefix,valid,scores=next_prefix,next_valid,new_scores
        return dict(chi_sincos=prefix[:,0].reshape(B,L,4,2),
            chi_valid=chemistry.reshape(B,L,4),chi_beams=prefix.reshape(B,L,-1,4,2),
            beam_log_probs=scores.reshape(B,L,-1),
            proline_pucker_logits=self.proline(context),
            proline_pucker=self.proline(context).argmax(-1))

    @torch.no_grad()
    def reconstruct(self,features,chemical_mask,beam_width=None,backbone_mode='ideal_residue'):
        from .chemical_decoder import build_from_chi
        pred=self.predict(features,beam_width)
        pred['atom14']=build_from_chi(features['sampled_atom14'],features['res_types'],
            pred['chi_sincos'],chemical_mask,proline_pucker=pred['proline_pucker'],
            backbone_mode=backbone_mode)
        return pred
