import torch

import torch.nn.functional as F

from .pair_model import PairModel

class BoundedSoftsign(torch.autograd.Function):
    @staticmethod
    def forward(ctx,raw,cap):
        den=cap+raw.abs();ctx.save_for_backward(den);ctx.cap=cap
        return cap*(raw/den)
    @staticmethod
    def backward(ctx,grad):
        (den,)=ctx.saved_tensors
        
        return grad*(ctx.cap/den).square(),None

def bounded(raw,cap,kind):
    if kind=='tanh':return cap*torch.tanh(raw/cap)
    if kind=='softsign':return BoundedSoftsign.apply(raw,cap)
    raise ValueError(kind)

class ControlledPair(PairModel):
    def forward(self,views,anchor,lambd_adv=0.0):
        h=self.encode(views);raw=self.residual_head(h).squeeze(-1)
        resid=bounded(raw,self.resid_cap,self.residual_kind)
        z_el=anchor[:,self.anchor_idx].mean(dim=1)
        z_ba=anchor[:,self.ba_idx].mean(dim=1) if self.ba_idx else torch.zeros_like(z_el)
        logit=F.softplus(self.w_el)*z_el+F.softplus(self.w_ba)*z_ba+self.bias+resid
        assert lambd_adv==0,'Unused environment head remains disabled'
        self.last_raw=raw;self.last_residual=resid
        return logit,resid,None

def configure(m,kind,training_scope='frozen'):
    if kind not in ['tanh','softsign']:raise ValueError('Invalid residual kind')
    m.pair.__class__=ControlledPair
    m.pair.residual_kind=kind
    return m.eval().requires_grad_(False)

