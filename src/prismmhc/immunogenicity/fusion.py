from pathlib import Path

import sys, math

import torch

from torch import nn

import torch.nn.functional as F

from .graph_model import Fusion, InteractionLayer

from .geometry_graph import adjacency

class FreeFusion(Fusion):
    def __init__(self,variant,dims,anchor_names,n_env=8,**model_kwargs):
        super().__init__('graph_geometry',dims,anchor_names,n_env,**model_kwargs);self.variant=variant
        
        if variant!='full_bias':raise ValueError('Only the final full-bias model is available')
    def forward(self,batch,no_cross=False,support_override=None,edge_override=None,diagnostic=False):
        g=self.graph;e=batch['edge'];pm=batch['pm'];pa=batch['pa'];ma=batch['ma'];tokens=batch['tokens']
        support_kind='none'
        mask=adjacency(e,pm,support_kind)
        p=g.input(tokens[:,:15])+g.aa(pa)+g.position(torch.arange(15,device=pa.device))[None]+g.chain.weight[0]
        m=g.input(tokens[:,15:])+g.aa(ma)+g.position(torch.arange(180,device=pa.device))[None]+g.chain.weight[1]
        p=p*pm[...,None]
        for layer in g.layers:p,m=layer(p,m,e,pm,mask,no_cross)
        weights=g.poolscore(p).squeeze(-1).masked_fill(~pm,-1e4).softmax(-1)
        features=g.pool(torch.cat([(p*pm[...,None]).sum(1)/pm.sum(1)[:,None],p.masked_fill(~pm[...,None],-1e4).max(1).values,(p*weights[...,None]).sum(1)],-1))
        views={**batch['views'],'geo':features};result=self.pair(views,views['anchor'])
        return (result[0],features,mask) if diagnostic else result
