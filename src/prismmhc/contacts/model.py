import torch
from torch import nn

class ContactFusion(nn.Module):
    def __init__(self,attention_dim=450):
        super().__init__()
        self.dimensions=(attention_dim,450,20,20,6,16)
        self.encoders=nn.ModuleList([nn.Sequential(nn.LayerNorm(d),nn.Linear(d,32),nn.GELU(),
            nn.Dropout(.1),nn.Linear(32,32),nn.GELU()) for d in self.dimensions])
        self.gate=nn.Parameter(torch.zeros(6))
        self.trunk=nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Dropout(.1),
            nn.Linear(128,128),nn.GELU(),nn.Linear(128,6))

    def forward(self,x):
        assert x.shape[-1]==sum(self.dimensions)
        weights=torch.softmax(self.gate,dim=0);parts=[];start=0
        for i,d in enumerate(self.dimensions):
            h=self.encoders[i](x[:,start:start+d]);start+=d
            parts.append(h*weights[i])
        return self.trunk(torch.cat(parts,dim=1))
