import torch

import torch.nn.functional as F

CENTERS=[4.,6.,8.,10.,12.,16.,20.,24.]

EDGE_DIM=20

def frames(x):
    
    ca=x[...,1,:];u=F.normalize(x[...,2,:]-ca,dim=-1,eps=1e-6)
    v=x[...,0,:]-ca;v=F.normalize(v-(u*v).sum(-1,keepdim=True)*u,dim=-1,eps=1e-6)
    return torch.stack([u,v,torch.cross(u,v,dim=-1)],-1)

def edge_features(pc,mc,pm,gm,native,coordinate,nm,cm):
    """B,P,4,3 / B,M,4,3; all masks are explicit, finite zero fill for missing."""
    delta=mc[:,None,:,1,:]-pc[:,:,None,1,:]
    distance=torch.linalg.vector_norm(delta,dim=-1)
    unit=delta/distance.clamp_min(1e-6)[...,None]
    fp,fm=frames(pc),frames(mc)
    dp=torch.einsum('bpmd,bpdk->bpmk',unit,fp)
    dm=torch.einsum('bpmd,bmdk->bpmk',-unit,fm)
    centers=distance.new_tensor(CENTERS)
    widths=distance.new_tensor([2.,2.,2.,2.,3.,4.,4.,4.])
    rbf=torch.exp(-((distance[...,None]-centers)/widths)**2)
    geo=pm[:,:,None]&gm[:,None,:]
    na=pm[:,:,None]&nm[:,None,:];co=pm[:,:,None]&cm[:,None,:]
    return torch.cat([rbf*geo[...,None],dp*geo[...,None],dm*geo[...,None],
        (native*na)[...,None],(coordinate*co)[...,None],geo[...,None],na[...,None],co[...,None],
        (distance.clamp(max=100)/30*geo)[...,None]],-1).float()

def adjacency(edge,pm,mode):
    valid=pm[:,:,None].expand(-1,-1,edge.shape[2])
    if mode=='none':return valid
    if mode=='contact':
        rank=edge[...,14]+edge[...,15];avail=(edge[...,17]+edge[...,18])>0
    else:
        rank=-edge[...,19]
        avail=edge[...,16]>0
    rank=rank.masked_fill(~avail,-1e4)
    top=rank.topk(min(16,rank.shape[-1]),dim=-1).indices
    keep=torch.zeros_like(valid).scatter_(-1,top,True)
    return valid&keep&avail
