from __future__ import annotations

import torch

from .chemical_decoder import backbone_frame

from .sidechain_coordinates import mode_coordinates

from .mode_reranker import ResidualModeReranker, RerankerConfig

@torch.no_grad()
def augment(p, context_dim):
    """Cache only frozen-generator quantities, never learned selections."""
    f=p['f'];m=p['modes'];raw=f['sampled_atom14'];rt=f['res_types'];pm=f['pep_mask'].bool();cm=p['mask']
    xyz,lp,pucker,chi=mode_coordinates(p['bb'],rt,cm,m['chi_beams'],m['beam_log_probs'],
        proline_logits=m['proline_pucker_logits'],proline_pucker=m['proline_pucker'])
    K=lp.shape[-1];finite=lp.isfinite()&pm[...,None]
    frame=backbone_frame(raw)
    local=torch.einsum('blij,blkaj->blkai',frame.transpose(-1,-2),xyz-raw[:,:,None,1,None,:])
    local=torch.where(cm[:,:,None,:,None],local,torch.zeros_like(local))/5.
    input_chi=f['input_chi'];iv=f['input_chi_valid'].bool()
    s,c=chi.unbind(-1);si,ci=input_chi.unbind(-1)
    diff=torch.stack((s*ci[:,:,None]-c*si[:,:,None],c*ci[:,:,None]+s*si[:,:,None]),-1)
    diff=torch.where(iv[:,:,None,:,None],diff,torch.zeros_like(diff))
    feat=torch.cat((chi.flatten(-2),m['chi_valid'][:,:,None].expand(-1,-1,K,-1).to(raw.dtype),
        diff.flatten(-2),iv[:,:,None].expand(-1,-1,K,-1).to(raw.dtype),local.flatten(-2),
        cm[:,:,None].expand(-1,-1,K,-1).to(raw.dtype),torch.where(lp.isfinite(),lp,0.).clamp(-50,0)[...,None]/10.,
        torch.nn.functional.one_hot(pucker.long().clamp(0,1),2).to(raw.dtype)),-1)
    feat=torch.where(finite[...,None],feat,torch.zeros_like(feat))
    assert feat.shape[-1]==83 and torch.isfinite(feat).all()
    assert not (pm&~finite.any(-1)).any()
    p['ranking']=dict(context=p['features'][...,:context_dim],candidate_features=feat,log_prior=lp,
        candidates=xyz,chemical_mask=cm,res_types=rt,pep_mask=pm,chi_beams=chi,proline_pucker=pucker)
    return p

def reselect(p, logits, context_dim):

    r=p['ranking'];f=p['f'];choice=logits.argmax(-1)
    xyz=r['candidates'][p['bi'],p['ri'],choice];chi=r['chi_beams'][p['bi'],p['ri'],choice]
    diff=torch.einsum('blij,blaj->blai',p['frame'].transpose(-1,-2),f['sampled_atom14']-xyz)
    diff=torch.where(p['mask'][...,None],diff,0.).clamp(-5,5)/5.
    features=torch.cat((r['context'],chi.flatten(-2),f['backbone_features'],diff.flatten(-2)),-1)
    assert features.shape[-1]==context_dim+8+23+42
    return dict(p,selected=choice,original=xyz,features=features,scores=logits)
