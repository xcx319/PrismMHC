from __future__ import annotations

from functools import lru_cache

import numpy as np

import torch

from .chemistry import resnames, restype_name_to_atom14_names, chi_angles_atoms

from .rigid_groups import rigid_group_atom_positions

def _frame(ex, ey, t):
    ex = ex / np.linalg.norm(ex)
    ey = ey - np.dot(ey, ex) * ex
    ey = ey / np.linalg.norm(ey)
    return np.stack((ex, ey, np.cross(ex, ey)), -1), t

def _constants():
    default_r = np.broadcast_to(np.eye(3), (21, 8, 3, 3)).copy().astype(np.float32)
    default_t = np.zeros((21, 8, 3), np.float32)
    local = np.zeros((21, 14, 3), np.float32)
    group = np.zeros((21, 14), np.int64)
    mask = np.zeros((21, 14), bool)
    chi_idx = np.zeros((21, 4, 4), np.int64)
    chi_valid = np.zeros((21, 4), bool)
    for ri, rn in enumerate(resnames[:20]):
        names = restype_name_to_atom14_names[rn]
        positions = {a: np.array(xyz) for a, _, xyz in rigid_group_atom_positions[rn]}
        for atom, g, xyz in rigid_group_atom_positions[rn]:
            ai = names.index(atom)
            local[ri, ai] = xyz
            group[ri, ai] = g
            mask[ri, ai] = True
        default_r[ri, 2], default_t[ri, 2] = _frame(
            positions['N']-positions['CA'], np.array([1., 0., 0.]), positions['N'])
        default_r[ri, 3], default_t[ri, 3] = _frame(
            positions['C']-positions['CA'], positions['CA']-positions['N'], positions['C'])
        for ci, atoms in enumerate(chi_angles_atoms[rn]):
            chi_idx[ri, ci] = [names.index(a) for a in atoms]
            chi_valid[ri, ci] = True
            if ci == 0:
                a, b, c = [positions[n] for n in atoms[:3]]
                default_r[ri, 4], default_t[ri, 4] = _frame(c-b, a-b, c)
            else:
                c = positions[atoms[2]]
                default_r[ri, 4+ci], default_t[ri, 4+ci] = _frame(
                    c, np.array([-1., 0., 0.]), c)
    return dict(default_r=default_r, default_t=default_t, local=local, group=group,
                mask=mask, chi_idx=chi_idx, chi_valid=chi_valid)

_CONSTANTS = _constants()

@lru_cache(maxsize=16)
def _tables(device, dtype):
    return {k: torch.as_tensor(v, device=device, dtype=dtype if v.dtype.kind=='f' else None)
            for k, v in _CONSTANTS.items()}

def _unit(x):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)

def _torsion(p):
    a, b, c, d = p.unbind(-2)
    axis = _unit(c-b)
    v, w = a-b, d-c
    v = _unit(v-(v*axis).sum(-1, keepdim=True)*axis)
    w = _unit(w-(w*axis).sum(-1, keepdim=True)*axis)
    sc = torch.stack(((torch.cross(axis, v, dim=-1)*w).sum(-1), (v*w).sum(-1)), -1)
    norm = torch.linalg.vector_norm(sc, dim=-1, keepdim=True)
    
    fallback = torch.stack((torch.zeros_like(norm[..., 0]), torch.ones_like(norm[..., 0])), -1)
    return torch.where(norm>1e-6, sc/norm.clamp_min(1e-8), fallback)

def _rotation_x(sc):
    s, c = sc.unbind(-1)
    z, o = torch.zeros_like(s), torch.ones_like(s)
    return torch.stack((torch.stack((o,z,z),-1), torch.stack((z,c,-s),-1),
                        torch.stack((z,s,c),-1)), -2)

def ideal_atom14(res_types, rotation, ca, torsions, atom_mask=None):
    """Build [B,L,14,3] from proper BB frames and AF [omega,phi,psi,chi1..4].

    torsions [B,L,7,2] are normalized sin/cos, rotation [B,L,3,3] maps local
    x=C-CA and local y=orthogonal N-CA to global; ca [B,L,3]. No model weights.
    """
    tab = _tables(ca.device, ca.dtype)
    rt = res_types.long().clamp(0,20)
    identity_sc = torch.zeros_like(torsions[..., :1, :])
    identity_sc[..., 1] = 1
    angles = torch.cat((identity_sc, torsions), -2)
    r = tab['default_r'][rt] @ _rotation_x(angles)
    t = tab['default_t'][rt]
    
    rr = [r[..., i, :, :] for i in range(5)]
    tt = [t[..., i, :] for i in range(5)]
    for i in range(5,8):
        tt.append((rr[-1] @ t[..., i, :, None]).squeeze(-1)+tt[-1])
        rr.append(rr[-1] @ r[..., i, :, :])
    rr, tt = torch.stack(rr,-3), torch.stack(tt,-2)
    gi = tab['group'][rt]
    ar = torch.gather(rr, 2, gi[...,None,None].expand(*gi.shape,3,3))
    at = torch.gather(tt, 2, gi[...,None].expand(*gi.shape,3))
    local = (ar @ tab['local'][rt][...,None]).squeeze(-1)+at
    glob = torch.einsum('blij,blaj->blai', rotation, local)+ca[...,None,:]
    mask = tab['mask'][rt]
    if atom_mask is not None: mask = mask & atom_mask.bool()
    return torch.where(mask[...,None], glob, torch.zeros_like(glob))

PROLINE_PUCKER_RADIANS = ((-0.4651896359291035, 0.414535781526455),
                         (0.4651896161033688, -0.41453576926538943))

def _normalize_sincos(sc):
    norm=torch.linalg.vector_norm(sc,dim=-1,keepdim=True)
    default=torch.stack((torch.zeros_like(norm[...,0]),torch.ones_like(norm[...,0])),-1)
    return torch.where(norm>1e-7,sc/norm.clamp_min(1e-8),default)

def backbone_frame(coords):
    """Right-handed AF frame x=C-CA, y=orthogonal N-CA; no reference input."""
    e1=_unit(coords[...,2,:]-coords[...,1,:])
    v=coords[...,0,:]-coords[...,1,:]
    e2=_unit(v-(v*e1).sum(-1,keepdim=True)*e1)
    return torch.stack((e1,e2,torch.cross(e1,e2,dim=-1)),-1)

def _skew(v):
    x,y,z=v.unbind(-1);o=torch.zeros_like(x)
    return torch.stack((torch.stack((o,-z,y),-1),torch.stack((z,o,-x),-1),
                        torch.stack((-y,x,o),-1)),-2)

def _rotation_vector(v):
    """SO(3) exponential, including finite derivatives at the identity."""
    theta=torch.linalg.vector_norm(v,dim=-1)
    k=_skew(v);eye=torch.eye(3,dtype=v.dtype,device=v.device)
    a=torch.sinc(theta/torch.pi)[...,None,None]
    b=(.5*torch.sinc(theta/(2*torch.pi)).square())[...,None,None]
    return eye+a*k+b*(k@k)

def _dihedral_cosine(points):
    a,b,c,d=points.unbind(-2);u,v,w=a-b,c-b,d-c
    vn=v.norm(dim=-1).clamp_min(1e-8);e=v/vn[...,None]
    ua=(u*e).sum(-1,keepdim=True);wa=(w*e).sum(-1,keepdim=True)
    vp=u-ua*e;wp=w-wa*e
    vnorm=vp.norm(dim=-1).clamp_min(1e-8);wnorm=wp.norm(dim=-1).clamp_min(1e-8)
    uv=vp/vnorm[...,None];uw=wp/wnorm[...,None];cos=(uv*uw).sum(-1)
    gv=(uw-cos[...,None]*uv)/vnorm[...,None]
    gw=(uv-cos[...,None]*uw)/wnorm[...,None]
    gu=gv-(gv*e).sum(-1,keepdim=True)*e
    gc=gw-(gw*e).sum(-1,keepdim=True)*e
    ge=-ua*gv-(gv*e).sum(-1,keepdim=True)*u-wa*gw-(gw*e).sum(-1,keepdim=True)*w
    gb=(ge-(ge*e).sum(-1,keepdim=True)*e)/vn[...,None]
    return cos,torch.stack((gu,-gu-gb,gb-gc,gc),-2)

def _link_targets(points,rt):
    tab=_tables(points.device,points.dtype)
    bond=torch.where(rt[:,1:].eq(14),1.341,1.329).to(points.dtype)
    left=tab['local'][rt[:,:-1],2].norm(dim=-1)
    right=tab['local'][rt[:,1:],0].norm(dim=-1)
    x=bond+.4473*left+.5203*right
    yl=left*(1-.4473**2)**.5;yr=right*(1-.5203**2)**.5
    return bond,torch.sqrt(x.square()+(yl+yr).square()),torch.sqrt(x.square()+(yl-yr).square())

def _choose_cis_proline(points,rt):
    """Local two-branch chemical energy, recomputed on predicted frames only."""
    _,trans,cis=_link_targets(points,rt)
    distance=(points[...,0,:]-points[...,3,:]).norm(dim=-1)
    cos,_=_dihedral_cosine(points)
    e_trans=(distance-trans).square()+(cos+1).square()
    e_cis=(distance-cis).square()+(cos-1).square()
    return (e_cis<e_trans)&rt[:,1:].eq(14)

def _link_residual_jacobian(points,ca,rt,cis,valid):
    """Analytic Jacobian wrt left/right residue translations and rotations.

    points[...,4,3] = (CA_i,C_i,N_j,CA_j). Rotation increments act about CA.
    Six residuals are C-N distance, its two bond angles (cosines), normalized
    peptide out-of-plane height, cis/trans CA separation, and omega cosine.
    The paired sine-like and cosine terms avoid an artificial cis minimum
    created by a squared planarity constraint alone. Their derivatives remain
    well behaved at the desired planar structure.
    """
    a,b,c,d=points.unbind(-2)
    zero=torch.zeros_like(a)
    def distance(x,y):
        v=x-y;n=torch.linalg.vector_norm(v,dim=-1).clamp_min(1e-8)
        return n,v/n[...,None]
    def cosine(x,center,y):
        v,w=x-center,y-center
        vn=torch.linalg.vector_norm(v,dim=-1).clamp_min(1e-8)
        wn=torch.linalg.vector_norm(w,dim=-1).clamp_min(1e-8)
        u,vv=v/vn[...,None],w/wn[...,None]
        co=(u*vv).sum(-1)
        gx=(vv-co[...,None]*u)/vn[...,None]
        gy=(u-co[...,None]*vv)/wn[...,None]
        return co,gx,-gx-gy,gy
    length,gb=distance(b,c)
    bond,target_trans,target_cis=_link_targets(points,rt)
    r0=(length-bond)/.014
    g0=torch.stack((zero,gb,-gb,zero),-2)/.014
    co,gx,gy,gz=cosine(a,b,c)
    r1=(co+.4473)/.0311
    g1=torch.stack((gx,gy,gz,zero),-2)/.0311
    co,gx,gy,gz=cosine(b,c,d)
    r2=(co+.5203)/.0353
    g2=torch.stack((zero,gx,gy,gz),-2)/.0353
    u,v,w=a-b,c-b,d-c
    cross=torch.cross(u,v,dim=-1)
    cn=torch.linalg.vector_norm(cross,dim=-1).clamp_min(1e-8)
    wn=torch.linalg.vector_norm(w,dim=-1).clamp_min(1e-8)
    nn=cross/cn[...,None];uw=w/wn[...,None]
    plane=(nn*uw).sum(-1)
    gw=(nn-plane[...,None]*uw)/wn[...,None]
    gcross=(uw-plane[...,None]*nn)/cn[...,None]
    gu=torch.cross(v,gcross,dim=-1)
    gv=torch.cross(gcross,u,dim=-1)
    r3=plane/.05
    g3=torch.stack((gu,-gu-gv,gv-gw,gw),-2)/.05
    target=torch.where(cis,target_cis,target_trans)
    length,ga=distance(a,d)
    r4=(length-target)/.05
    g4=torch.stack((ga,zero,zero,-ga),-2)/.05
    omega_cos,omega_grad=_dihedral_cosine(points)
    r5=(omega_cos-torch.where(cis,1.,-1.))/.05
    g5=omega_grad/.05
    res=torch.stack((r0,r1,r2,r3,r4,r5),-1)*valid[...,None]
    grad=torch.stack((g0,g1,g2,g3,g4,g5),-3)*valid[...,None,None,None]
    gl=torch.cat((grad[...,0,:]+grad[...,1,:],
                  torch.cross((b-ca[:,:-1])[...,None,:],grad[...,1,:],dim=-1)),-1)
    gr=torch.cat((grad[...,2,:]+grad[...,3,:],
                  torch.cross((c-ca[:,1:])[...,None,:],grad[...,2,:],dim=-1)),-1)
    length=rt.shape[1];eye=torch.eye(length,device=points.device,dtype=points.dtype)
    jac=(gl[...,None,:]*eye[:-1][None,:,None,:,None]
         +gr[...,None,:]*eye[1:][None,:,None,:,None])
    return res.flatten(1),jac.flatten(1,2).flatten(-2)

def project_backbone(coords_backbone,res_types,mask=None,*,iterations=8,
                     ca_sigma=.10,frame_sigma=.75,damping=.01,cis_proline=None):
    """Bounded differentiable rigid-residue peptide-link projection.

    Fixed-budget Gauss-Newton, including the analytic Jacobian, is differentiated
    through exactly as executed. It uses no optimizer state, ground truth,
    straight-through estimator or train/eval-dependent branch. Local N/CA/C
    geometry remains exactly ideal; CA is softly tethered, so this OPTIONAL
    operation can move CA. It is not a general clash/energy minimizer and finite
    iterations do not guarantee closure for arbitrary broken input chains.

    cis_proline optional bool[B,L-1] fixes cis links preceding Pro. Otherwise
    the two Pro branches compete by their current chemical residual energy
    (CA separation and omega cosine) during every step, without true labels.
    All non-Pro links are trans. The discrete branch has no surrogate gradient.
    Masked residues break chains; no constraint spans a missing residue.

    Returns [B,L,14,3]. Non-backbone atoms are rigidly transported only; call
    build_from_chi(...,backbone_mode='projected_peptide') for full chemical atoms.
    """
    if iterations<0 or iterations>32:raise ValueError('iterations must be 0..32')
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
    scales=p.new_tensor((frame_sigma,ca_sigma,frame_sigma))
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
        delta=-torch.linalg.solve(h,jtr).reshape(B,L,6)
        shift,turn=delta[...,:3],delta[...,3:]

        ratio=torch.maximum(shift.norm(dim=-1).amax(-1)/.25,
                            turn.norm(dim=-1).amax(-1)/.30).clamp_min(1.)
        shift=shift/ratio[:,None,None];turn=turn/ratio[:,None,None]
        shift=torch.where(exists[...,None],shift,0.)
        turn=torch.where(exists[...,None],turn,0.)

        alpha=p.new_tensor((1.,.5,.25,0.))
        candidate_ca=ca[:,None]+alpha[None,:,None,None]*shift[:,None]
        candidate_r=_rotation_vector(alpha[None,:,None,None]*turn[:,None])@rot[:,None]
        candidate_x=torch.einsum('bslij,blaj->bslai',candidate_r,local)+candidate_ca[:,:,:,None]
        candidate_pts=torch.stack((candidate_ca[:,:,:-1],candidate_x[:,:,:-1,2],
                                   candidate_x[:,:,1:,0],candidate_ca[:,:,1:]),-2)
        candidate_rt=rt[:,None].expand(-1,4,-1).flatten(0,1)
        candidate_cis=(_choose_cis_proline(candidate_pts.flatten(0,1),candidate_rt)
                       if cis_proline is None else cis[:,None].expand(-1,4,-1).flatten(0,1))
        cr,_=_link_residual_jacobian(candidate_pts.flatten(0,1),candidate_ca.flatten(0,1),
                    candidate_rt,candidate_cis,
                    valid[:,None].expand(-1,4,-1).flatten(0,1))
        ct=(candidate_x-initial[:,None])/scales[None,None,None,:,None]
        energy=cr.square().sum(-1).reshape(B,4)+ct.square().sum((-1,-2,-3))
        chosen=energy.argmin(-1);batch=torch.arange(B,device=p.device)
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
    return torch.where(am[...,None],out,torch.zeros_like(out))

def build_from_chi(coords_backbone,res_types,chi_sincos,mask=None,*,
                   proline_pucker=None,backbone_mode='ideal_residue'):
    """Build [B,L,14,3] from predicted frames and learned chi [B,L,4,2].

    Pro pucker is int[B,L] class0=negative chi1/class1=positive chi1. Ordinary
    Pro chi1/chi2 inputs are replaced by exact closed templates; train a pucker
    categorical loss, not independent continuous Pro chi losses. If omitted,
    class is inferred from predicted chi1 sine sign, never from true coordinates.
    The discrete pucker decision has no surrogate/straight-through gradient.

    ideal_residue: CA exactly preserved, N/C/O/CB idealized; all other local
    coordinates are generated by proper AF rigid-group composition. preserve:
    copies raw N/CA/C/O after building sidechains and therefore makes NO claim
    about backbone or attachment geometry. projected_peptide: first runs the
    fixed 8-step differentiable peptide-link projection, then ideal_residue.
    This optional mode moves CA under a 0.10A tether; see project_backbone.
    """
    if coords_backbone.ndim!=4 or coords_backbone.shape[-2:]!=(14,3):
        raise ValueError('coords_backbone must be [B,L,14,3]')
    if chi_sincos.shape!=(*coords_backbone.shape[:2],4,2):
        raise ValueError('chi_sincos must be [B,L,4,2]')
    if backbone_mode not in ('ideal_residue','preserve','projected_peptide'):
        raise ValueError('Unknown backbone_mode')
    if backbone_mode=='projected_peptide':
        coords_backbone=project_backbone(coords_backbone,res_types,mask)
    rt=res_types.long().clamp(0,20);tab=_tables(coords_backbone.device,coords_backbone.dtype)
    am=tab['mask'][rt]
    if mask is not None:am=am&mask.bool()
    p=torch.where(am[...,None],coords_backbone,torch.zeros_like(coords_backbone))
    sc=_normalize_sincos(chi_sincos)
    if proline_pucker is None:proline_pucker=(sc[...,0,0]>=0).long()
    if proline_pucker.shape!=rt.shape:raise ValueError('Pro pucker must be [B,L]')
    pro=coords_backbone.new_tensor(PROLINE_PUCKER_RADIANS)[proline_pucker.long().clamp(0,1)]
    ps=torch.stack((pro.sin(),pro.cos()),-1)
    sc=torch.cat((torch.where(rt.eq(14)[...,None,None],ps,sc[...,:2,:]),sc[...,2:,:]),-2)
    psi=-_torsion(p[...,[0,1,2,3],:])
    empty=torch.zeros((*rt.shape,2,2),dtype=p.dtype,device=p.device);empty[...,1]=1
    torsions=torch.cat((empty,psi[...,None,:],sc),-2)
    out=ideal_atom14(rt,backbone_frame(p),p[...,1,:],torsions,am)
    if backbone_mode=='preserve':out=torch.cat((p[...,:4,:],out[...,4:,:]),-2)
    return out
