import math

import torch

from torch import nn

import torch.nn.functional as F

from .geometry_graph import EDGE_DIM, adjacency

from .pair_model import PairModel

class InteractionLayer(nn.Module):
    def __init__(self,attention=False,d=64):
        super().__init__();self.attention=attention;self.heads=4
        self.edge=nn.Sequential(nn.Linear(EDGE_DIM,32),nn.GELU(),nn.Linear(32,4))
        self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.vp=nn.Linear(d,d);self.vm=nn.Linear(d,d)
        self.outp=nn.Linear(d,d);self.outm=nn.Linear(d,d)
        self.chainp=nn.Linear(d,d);self.chainm=nn.Linear(d,d)
        self.lnp=nn.LayerNorm(d);self.lnm=nn.LayerNorm(d)
        self.ffp=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(.1),nn.Linear(2*d,d))
        self.ffm=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(.1),nn.Linear(2*d,d))
        self.normp=nn.LayerNorm(d);self.normm=nn.LayerNorm(d);self.drop=nn.Dropout(.1)
    def forward(self,p,m,edge,pm,mask,no_cross=False):
        b,P,d=p.shape;M=m.shape[1]
        bias=self.edge(edge).permute(0,3,1,2)
        
        q=self.q(p).view(b,P,4,d//4).transpose(1,2)
        k=self.k(m).view(b,M,4,d//4).transpose(1,2)
        raw=(q@k.transpose(-1,-2))/math.sqrt(d//4)+bias
        support=mask[:,None]
        if self.attention:
            weights=torch.exp(raw.masked_fill(~support,-1e4)-raw.masked_fill(~support,-1e4).amax(-1,keepdim=True))*support
        else:weights=torch.sigmoid(raw)*support
        if no_cross:weights=weights*0
        wp=weights/weights.sum(-1,keepdim=True).clamp_min(1e-6)
        
        if self.attention:
            reverse=torch.exp(raw.masked_fill(~support,-1e4)-raw.masked_fill(~support,-1e4).amax(-2,keepdim=True))*support
            if no_cross:reverse=reverse*0
        else:reverse=weights
        wm=reverse/ reverse.sum(-2,keepdim=True).clamp_min(1e-6)
        pv=self.vp(p).view(b,P,4,d//4).transpose(1,2)
        mv=self.vm(m).view(b,M,4,d//4).transpose(1,2)
        cp=(wp@mv).transpose(1,2).reshape(b,P,d)
        cm=(wm.transpose(-1,-2)@pv).transpose(1,2).reshape(b,M,d)
        
        clean=p*pm[...,None]
        left=F.pad(clean[:,:-1],(0,0,1,0));right=F.pad(clean[:,1:],(0,0,0,1))
        pc=(left+right)*.5
        mc=(F.pad(m[:,:-1],(0,0,1,0))+F.pad(m[:,1:],(0,0,0,1)))*.5
        p=self.lnp(p+self.drop(self.outp(cp)+self.chainp(pc)))*pm[...,None]
        m=self.lnm(m+self.drop(self.outm(cm)+self.chainm(mc)))
        p=self.normp(p+self.drop(self.ffp(p)))*pm[...,None]
        m=self.normm(m+self.drop(self.ffm(m)))
        return p,m

class InteractionEncoder(nn.Module):
    def __init__(self,attention=False,d=64,depth=3,d_out=64):
        super().__init__()
        self.input=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,d))
        self.aa=nn.Embedding(21,d,padding_idx=20);self.position=nn.Embedding(180,d);self.chain=nn.Embedding(2,d)
        self.layers=nn.ModuleList([InteractionLayer(attention,d=d) for _ in range(depth)])
        self.poolscore=nn.Linear(d,1);self.pool=nn.Sequential(nn.Linear(3*d,d_out),nn.GELU(),nn.LayerNorm(d_out))
    def forward(self,tokens,pa,ma,pm,edge,mode,no_cross=False):
        p=self.input(tokens[:,:15])+self.aa(pa)+self.position(torch.arange(15,device=pa.device))[None]+self.chain.weight[0]
        m=self.input(tokens[:,15:])+self.aa(ma)+self.position(torch.arange(180,device=pa.device))[None]+self.chain.weight[1]
        p=p*pm[...,None]
        support=adjacency(edge,pm,mode)
        for layer in self.layers:p,m=layer(p,m,edge,pm,support,no_cross)
        score=self.poolscore(p).squeeze(-1).masked_fill(~pm,-1e4)
        weights=score.softmax(-1);mean=(p*pm[...,None]).sum(1)/pm.sum(1)[:,None]
        maximum=p.masked_fill(~pm[...,None],-1e4).max(1).values
        return self.pool(torch.cat([mean,maximum,(p*weights[...,None]).sum(1)],-1))

class Fusion(nn.Module):
    def __init__(self,arm,dims,anchor_names,n_env=8,graph_width=64,graph_depth=3,d_view=64,d_hidden=256,resid_cap=.5):
        super().__init__();self.arm=arm
        self.graph=InteractionEncoder(arm.startswith('attention'),d=graph_width,depth=graph_depth)
        all_dims={k:v for k,v in dims.items()};all_dims['geo']=64
        self.pair=PairModel(all_dims,d_view=d_view,d_hidden=d_hidden,n_env=n_env,p_drop=.3,view_dropout=.2,
            anchor_idx=[i for i,k in enumerate(anchor_names) if k.startswith('el_')],
            ba_idx=[i for i,k in enumerate(anchor_names) if k.startswith('ba_')],resid_cap=resid_cap)
    def forward(self,batch,no_cross=False):
        edge=batch['edge']
        if self.arm.endswith('none'):edge=torch.zeros_like(edge);mode='none'
        elif self.arm.endswith('contact'):
            edge=edge.clone();edge[...,:14]=0;edge[...,16]=0;edge[...,19]=0;mode='contact'
        else:mode='geometry'
        if self.arm.startswith('attention'):
            
            mode='none'
        graph=self.graph(batch['tokens'],batch['pa'],batch['ma'],batch['pm'],edge,mode,no_cross)
        views={**batch['views'],'geo':graph}
        return self.pair(views,views['anchor'])
