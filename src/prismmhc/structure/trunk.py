from __future__ import annotations

import math

import torch

import torch.nn as nn

import torch.nn.functional as F

N_LAYERS_HIDDEN = 4

D_MODEL = 960

D_SINGLE = 512       

D_PAIR = 256

N_HEADS_TRI = 8

N_PAIR_BLOCKS = 8

N_IPA_BLOCKS = 3

N_QUERY_POINTS = 4

N_VALUE_POINTS = 8

MAX_PEP_LEN = 15

MAX_MHC_LEN = 180

N_RECYCLES = 2       

N_DIST_BINS = 16

N_ANCHOR_CLASSES = 8

ALPHA1_START, ALPHA1_END = 49, 85

ALPHA2_START, ALPHA2_END = 137, 175

B_POCKET = [7, 9, 24, 25, 34, 45, 63, 66, 67, 70, 99]

F_POCKET = [77, 80, 81, 84, 95, 116, 123, 143, 146, 147]

def compute_anchor_pocket_frame(mhc_ca, mhc_mask):




    B, L, _ = mhc_ca.shape
    bp = [i for i in B_POCKET if i < L]
    fp = [i for i in F_POCKET if i < L]
    cb = mhc_ca[:, bp].mean(dim=1)            
    cf = mhc_ca[:, fp].mean(dim=1)            
    x = cf - cb
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-6)
    a1e = min(ALPHA1_END, L); a2e = min(ALPHA2_END, L)
    c1 = mhc_ca[:, ALPHA1_START:a1e].mean(dim=1)
    c2 = mhc_ca[:, ALPHA2_START:a2e].mean(dim=1)
    across = c2 - c1
    y = across - (across * x).sum(dim=-1, keepdim=True) * x
    y = y / (y.norm(dim=-1, keepdim=True) + 1e-6)
    z = torch.cross(x, y, dim=-1)
    z = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
    R = torch.stack([x, y, z], dim=-1)
    t = (cb + cf) / 2
    return R, t

def rbf(x, n_bins=16, max_d=20.0):
    centers = torch.linspace(0, max_d, n_bins, device=x.device)
    sigma = max_d / n_bins
    return torch.exp(-(x.unsqueeze(-1) - centers)**2 / (2 * sigma**2))

def compute_groove_frame(mhc_ca, mhc_mask):
    B, L, _ = mhc_ca.shape
    a1_end = min(ALPHA1_END, L); a2_end = min(ALPHA2_END, L)
    a1 = mhc_ca[:, ALPHA1_START:a1_end]
    a2 = mhc_ca[:, ALPHA2_START:a2_end]
    c1 = a1.mean(dim=1); c2 = a2.mean(dim=1)
    a1c = a1 - c1[:, None]; a2c = a2 - c2[:, None]

    _, _, V1 = torch.svd(a1c); _, _, V2 = torch.svd(a2c)
    axis1 = V1[..., 0]; axis2 = V2[..., 0]
    sign = torch.sign((axis1 * axis2).sum(dim=-1, keepdim=True))
    axis2 = axis2 * sign
    x = (axis1 + axis2) / 2; x = x / (x.norm(dim=-1, keepdim=True) + 1e-6)
    across = c2 - c1
    across_perp = across - (across * x).sum(dim=-1, keepdim=True) * x
    y = across_perp / (across_perp.norm(dim=-1, keepdim=True) + 1e-6)
    z = torch.cross(x, y, dim=-1); z = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
    R = torch.stack([x, y, z], dim=-1)
    t = (c1 + c2) / 2
    return R, t

def compute_per_res_frames(mhc_ca, mhc_mask):
    """Per-residue frames from Cα curve (for IPA point queries)."""
    B, L, _ = mhc_ca.shape
    prev = torch.cat([mhc_ca[:, :1], mhc_ca[:, :-1]], dim=1)
    nxt = torch.cat([mhc_ca[:, 1:], mhc_ca[:, -1:]], dim=1)
    tangent = nxt - prev
    tangent = tangent / (tangent.norm(dim=-1, keepdim=True) + 1e-6)
    bp = mhc_ca - prev; bn = nxt - mhc_ca
    normal = torch.cross(bp, bn, dim=-1)
    normal = normal / (normal.norm(dim=-1, keepdim=True) + 1e-6)
    binormal = torch.cross(normal, tangent, dim=-1)
    binormal = binormal / (binormal.norm(dim=-1, keepdim=True) + 1e-6)
    return torch.stack([tangent, binormal, normal], dim=-1)

class LayerMix(nn.Module):
    def __init__(self, n_layers=N_LAYERS_HIDDEN):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))
    def forward(self, H):
        w = torch.softmax(self.w, dim=0)
        return (w[None, :, None, None] * H).sum(dim=1)

class TriangleMultiplication(nn.Module):
    """AF2-style triangle multiplication (outgoing or incoming)."""
    def __init__(self, d_pair=D_PAIR, mode="outgoing"):
        super().__init__()
        self.ln = nn.LayerNorm(d_pair)
        self.a_proj = nn.Linear(d_pair, d_pair)
        self.b_proj = nn.Linear(d_pair, d_pair)
        self.a_gate = nn.Linear(d_pair, d_pair)
        self.b_gate = nn.Linear(d_pair, d_pair)
        self.out_gate = nn.Linear(d_pair, d_pair)
        self.ln_out = nn.LayerNorm(d_pair)
        self.out_proj = nn.Linear(d_pair, d_pair)
        self.mode = mode

    def forward(self, z, mask):
        
        z_norm = self.ln(z)
        a = torch.sigmoid(self.a_gate(z_norm)) * self.a_proj(z_norm)
        b = torch.sigmoid(self.b_gate(z_norm)) * self.b_proj(z_norm)
        if mask is not None:
            a = a * mask[..., None].float()
            b = b * mask[..., None].float()
        if self.mode == "outgoing":
            
            out = torch.einsum("bikd,bjkd->bijd", a, b)
        else:
            
            out = torch.einsum("bkid,bkjd->bijd", a, b)

        return z + torch.sigmoid(self.out_gate(z_norm)) * self.out_proj(self.ln_out(z_norm))

class RectangleMultiplication(nn.Module):







    def __init__(self, d_pair=D_PAIR):
        super().__init__()
        self.ln = nn.LayerNorm(d_pair)
        self.a_proj = nn.Linear(d_pair, d_pair)
        self.b_proj = nn.Linear(d_pair, d_pair)
        self.c_proj = nn.Linear(d_pair, d_pair)
        self.a_gate = nn.Linear(d_pair, d_pair)
        self.b_gate = nn.Linear(d_pair, d_pair)
        self.c_gate = nn.Linear(d_pair, d_pair)
        self.out_gate = nn.Linear(d_pair, d_pair)
        self.ln_out = nn.LayerNorm(d_pair)
        self.out_proj = nn.Linear(d_pair, d_pair)

    def forward(self, z, mask):
        zn = self.ln(z)
        a = torch.sigmoid(self.a_gate(zn)) * self.a_proj(zn)   
        b = torch.sigmoid(self.b_gate(zn)) * self.b_proj(zn)
        c = torch.sigmoid(self.c_gate(zn)) * self.c_proj(zn)
        if mask is not None:
            mf = mask[..., None].float()
            a = a * mf; b = b * mf; c = c * mf
            
            pv = mask.any(-1).float().sum(-1).clamp(min=1)     
            mv = mask.any(-2).float().sum(-1).clamp(min=1)     
        else:
            pv = z.new_full((z.shape[0],), z.shape[1])
            mv = z.new_full((z.shape[0],), z.shape[2])
        sP = pv.sqrt()[:, None, None, None]
        sM = mv.sqrt()[:, None, None, None]
        
        h_pp = torch.einsum("bpmd,bqmd->bpqd", a, b) / sM      
        out_mhc = torch.einsum("bpqd,bqnd->bpnd", h_pp, c) / sP
        
        h_mm = torch.einsum("bpmd,bpnd->bmnd", a, b) / sP      
        out_pep = torch.einsum("bpmd,bmnd->bpnd", c, h_mm) / sM
        out = out_mhc + out_pep
        return z + torch.sigmoid(self.out_gate(zn)) * self.out_proj(self.ln_out(out))

class TriangleAttentionStart(nn.Module):
    """Simplified triangle attention along start node."""
    def __init__(self, d_pair=D_PAIR, n_heads=N_HEADS_TRI):
        super().__init__()
        self.ln = nn.LayerNorm(d_pair)
        self.q_proj = nn.Linear(d_pair, d_pair)
        self.k_proj = nn.Linear(d_pair, d_pair)
        self.v_proj = nn.Linear(d_pair, d_pair)
        self.bias_proj = nn.Linear(d_pair, n_heads)
        self.gate = nn.Linear(d_pair, d_pair)
        self.out_proj = nn.Linear(d_pair, d_pair)
        self.n_heads = n_heads; self.d_head = d_pair // n_heads

    def forward(self, z, mask):
        
        B, Lp, Lm, D = z.shape
        H = self.n_heads; d = self.d_head
        zn = self.ln(z)
        Q = self.q_proj(zn).view(B, Lp, Lm, H, d)
        K = self.k_proj(zn).view(B, Lp, Lm, H, d)
        V = self.v_proj(zn).view(B, Lp, Lm, H, d)

        attn = torch.einsum("bpqhd,bpkhd->bphqk", Q, K) / math.sqrt(d)
        
        bias = self.bias_proj(zn).permute(0, 1, 3, 2)  
        attn = attn + bias[:, :, :, None, :]  
        if mask is not None:
            
            attn = attn.masked_fill(~mask[:, :, None, None, :].bool(), -1e9)
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bphqk,bpkhd->bpqhd", attn, V).reshape(B, Lp, Lm, D)
        g = torch.sigmoid(self.gate(zn))
        return z + g * self.out_proj(out)

class PairTransition(nn.Module):
    def __init__(self, d_pair=D_PAIR, mult=4):
        super().__init__()
        self.ln = nn.LayerNorm(d_pair)
        self.fc1 = nn.Linear(d_pair, mult * d_pair)
        self.fc2 = nn.Linear(mult * d_pair, d_pair)
    def forward(self, z):
        return z + self.fc2(F.gelu(self.fc1(self.ln(z))))

class PairformerBlock(nn.Module):
    def __init__(self, d_pair=D_PAIR, rect_mul=False):
        super().__init__()

        if rect_mul:
            self.tri_mul_out = RectangleMultiplication(d_pair)
        else:
            self.tri_mul_out = TriangleMultiplication(d_pair, mode="outgoing")
        self.tri_attn_start = TriangleAttentionStart(d_pair)
        self.transition = PairTransition(d_pair)
    def forward(self, z, mask):
        z = self.tri_mul_out(z, mask)
        z = self.tri_attn_start(z, mask)
        z = self.transition(z)
        return z

class IPABlock(nn.Module):
    """Simplified Invariant Point Attention for peptide coord update."""
    def __init__(self, d_single=D_SINGLE, d_pair=D_PAIR, n_heads=4,
                 n_query_points=N_QUERY_POINTS, n_value_points=N_VALUE_POINTS):
        super().__init__()
        self.n_heads = n_heads
        self.n_qp = n_query_points
        self.n_vp = n_value_points
        self.d_head = d_single // n_heads
        
        self.q_proj = nn.Linear(d_single, d_single)
        self.k_proj = nn.Linear(d_single, d_single)
        self.v_proj = nn.Linear(d_single, d_single)
        
        self.qp_proj = nn.Linear(d_single, n_heads * n_query_points * 3)
        self.kp_proj = nn.Linear(d_single, n_heads * n_query_points * 3)
        self.vp_proj = nn.Linear(d_single, n_heads * n_value_points * 3)
        
        self.pair_bias = nn.Linear(d_pair, n_heads)
        
        self.out_proj = nn.Linear(d_single + n_heads * n_value_points * 3, d_single)
        self.ln = nn.LayerNorm(d_single)
        
        self.update_head = nn.Linear(d_single, 3)

    def forward(self, s_pep, s_mhc, pair, pep_pos, mhc_pos, R_mhc, mhc_ca, pep_mask, mhc_mask):
        """Cross-IPA: peptide queries → MHC keys/values. Returns updated peptide single + Δcoord.
        pep_pos: [B, Lp, 3] current peptide coords
        mhc_pos: [B, Lm, 3] MHC Cα coords
        R_mhc: [B, Lm, 3, 3] per-residue frames
        """
        B, Lp, D = s_pep.shape; Lm = s_mhc.shape[1]
        H = self.n_heads; dh = D // H
        s_pep_n = self.ln(s_pep)
        Q = self.q_proj(s_pep_n).view(B, Lp, H, dh)
        K = self.k_proj(s_mhc).view(B, Lm, H, dh)
        V = self.v_proj(s_mhc).view(B, Lm, H, dh)
        
        attn_scalar = torch.einsum("bphd,bmhd->bhpm", Q, K) / math.sqrt(dh)
        
        attn_bias = self.pair_bias(pair).permute(0, 3, 1, 2)
        attn = attn_scalar + attn_bias
        
        qp = self.qp_proj(s_pep_n).view(B, Lp, H, self.n_qp, 3)
        
        kp_local = self.kp_proj(s_mhc).view(B, Lm, H, self.n_qp, 3)
        
        kp_global = torch.einsum("bmij,bmhpj->bmhpi", R_mhc, kp_local) + mhc_pos[:, :, None, None, :]
        
        qp_global = qp + pep_pos[:, :, None, None, :]
        
        diff = qp_global[:, :, None, :, :, :] - kp_global[:, None, :, :, :, :]
        d2 = (diff ** 2).sum(dim=-1)
        attn_point = -d2.sum(dim=-1).permute(0, 3, 1, 2) / math.sqrt(self.n_qp * 9)
        attn = attn + attn_point * 0.5
        if mhc_mask is not None:
            attn = attn.masked_fill(~mhc_mask[:, None, None, :].bool(), -1e9)
        attn = attn.softmax(dim=-1)
        
        out_scalar = torch.einsum("bhpm,bmhd->bphd", attn, V).reshape(B, Lp, D)
        
        vp_local = self.vp_proj(s_mhc).view(B, Lm, H, self.n_vp, 3)
        vp_global = torch.einsum("bmij,bmhvj->bmhvi", R_mhc, vp_local) + mhc_pos[:, :, None, None, :]
        
        out_points = torch.einsum("bhpm,bmhvi->bphvi", attn, vp_global)
        
        out_points = out_points - pep_pos[:, :, None, None, :]
        out_points_flat = out_points.reshape(B, Lp, H * self.n_vp * 3)
        combined = torch.cat([out_scalar, out_points_flat], dim=-1)
        s_pep_new = s_pep + self.out_proj(combined)
        
        dpos = self.update_head(self.ln(s_pep_new)) * 2.0
        pep_pos_new = pep_pos + dpos
        return s_pep_new, pep_pos_new

class PepSelfBlock(nn.Module):






    def __init__(self, d_single=D_SINGLE, n_heads=4, n_rbf=16):
        super().__init__()
        self.n_heads = n_heads
        self.n_rbf = n_rbf
        self.ln = nn.LayerNorm(d_single)
        self.q = nn.Linear(d_single, d_single)
        self.k = nn.Linear(d_single, d_single)
        self.v = nn.Linear(d_single, d_single)
        self.dist_bias = nn.Linear(n_rbf, n_heads)
        self.out = nn.Linear(d_single, d_single)
        self.update = nn.Linear(d_single, 3)

    def forward(self, s_pep, pep_pos, pep_mask):
        B, Lp, D = s_pep.shape
        H = self.n_heads
        dh = D // H
        x = self.ln(s_pep)
        Q = self.q(x).view(B, Lp, H, dh)
        K = self.k(x).view(B, Lp, H, dh)
        Vv = self.v(x).view(B, Lp, H, dh)
        attn = torch.einsum("bihd,bjhd->bhij", Q, K) / math.sqrt(dh)
        d = torch.norm(pep_pos[:, :, None, :] - pep_pos[:, None, :, :], dim=-1)   
        attn = attn + self.dist_bias(rbf(d, self.n_rbf)).permute(0, 3, 1, 2)      
        attn = attn.masked_fill(~pep_mask[:, None, None, :].bool(), -1e9).softmax(dim=-1)
        o = torch.einsum("bhij,bjhd->bihd", attn, Vv).reshape(B, Lp, D)
        s_pep = s_pep + self.out(o)
        pep_pos = pep_pos + self.update(self.ln(s_pep)) * 2.0
        return s_pep, pep_pos

class StructuralTrunk(nn.Module):
    """Triangle pairformer + IPA. ~25-35M params target."""
    def __init__(self, n_recycles=N_RECYCLES, use_pocket=True,
                 use_anchor_frame=False, rect_mul=False, self_cond=False,
                 n_pair_blocks=N_PAIR_BLOCKS, n_ipa_blocks=N_IPA_BLOCKS,
                 use_len_emb=False):
        super().__init__()
        self.n_recycles = n_recycles
        self.use_pocket = use_pocket
        
        self.use_anchor_frame = use_anchor_frame

        self.rect_mul = rect_mul
        self.self_cond = self_cond

        self.use_len_emb = use_len_emb
        self.layer_mix_p = LayerMix()
        self.layer_mix_m = LayerMix()
        self.ln_p = nn.LayerNorm(D_MODEL); self.ln_m = nn.LayerNorm(D_MODEL)
        self.proj_p = nn.Linear(D_MODEL, D_SINGLE)
        self.proj_m = nn.Linear(D_MODEL, D_SINGLE)
        self.pos_pep = nn.Embedding(MAX_PEP_LEN, D_SINGLE)
        self.pos_mhc = nn.Embedding(MAX_MHC_LEN, D_SINGLE)
        if use_len_emb:
            self.len_emb = nn.Embedding(MAX_PEP_LEN + 1, D_SINGLE)
        
        self.pair_init = nn.Sequential(
            nn.Linear(2 * D_SINGLE + 16 + 16, D_PAIR),
            nn.GELU(),
            nn.Linear(D_PAIR, D_PAIR),
        )
        self.pairformer = nn.ModuleList(
            [PairformerBlock(D_PAIR, rect_mul=rect_mul)
             for _ in range(n_pair_blocks)])

        self.sc_proj = nn.Linear(16, D_PAIR)
        
        self.ipa = nn.ModuleList([IPABlock(D_SINGLE, D_PAIR) for _ in range(n_ipa_blocks)])

        self.pep_self_enabled = False
        if self.pep_self_enabled:
            self.pep_self = nn.ModuleList([PepSelfBlock(D_SINGLE) for _ in range(n_ipa_blocks)])
        
        if use_pocket:
            self.pocket_enc = nn.Sequential(
                nn.Linear(5 * 3, 128), nn.GELU(),
                nn.Linear(128, D_SINGLE),
            )
            self.pocket_to_mhc = nn.Linear(D_SINGLE, D_SINGLE)
        
        self.dist_head = nn.Sequential(
            nn.LayerNorm(D_PAIR), nn.Linear(D_PAIR, D_PAIR), nn.GELU(),
            nn.Linear(D_PAIR, N_DIST_BINS),
        )
        self.contact_head = nn.Sequential(
            nn.LayerNorm(D_PAIR), nn.Linear(D_PAIR, D_PAIR), nn.GELU(),
            nn.Linear(D_PAIR, 1),
        )
        self.conf_head = nn.Sequential(
            nn.LayerNorm(D_SINGLE), nn.Linear(D_SINGLE, D_SINGLE), nn.GELU(),
            nn.Linear(D_SINGLE, 1),
        )
        self.anchor_head = nn.Sequential(
            nn.LayerNorm(D_SINGLE), nn.Linear(D_SINGLE, D_SINGLE), nn.GELU(),
            nn.Linear(D_SINGLE, N_ANCHOR_CLASSES),
        )

    def forward(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                pocket_atoms=None, pocket_mask=None):
        B, nl, Lp, D = h_pep.shape; Lm = h_mhc.shape[2]
        R_mhc = compute_per_res_frames(t_mhc_ca, mhc_mask)
        if getattr(self, "use_anchor_frame", False):
            R_groove, t_groove = compute_anchor_pocket_frame(t_mhc_ca, mhc_mask)
        else:
            R_groove, t_groove = compute_groove_frame(t_mhc_ca, mhc_mask)
        hp = self.layer_mix_p(h_pep); hm = self.layer_mix_m(h_mhc)
        s_pep = self.proj_p(self.ln_p(hp))
        s_mhc = self.proj_m(self.ln_m(hm))
        pep_pos_idx = torch.arange(Lp, device=s_pep.device).clamp(max=MAX_PEP_LEN-1)
        mhc_pos_idx = torch.arange(Lm, device=s_mhc.device).clamp(max=MAX_MHC_LEN-1)
        s_pep = s_pep + self.pos_pep(pep_pos_idx)[None]
        s_mhc = s_mhc + self.pos_mhc(mhc_pos_idx)[None]
        if getattr(self, "use_len_emb", False):
            pep_len = pep_mask.long().sum(1).clamp(min=1, max=MAX_PEP_LEN)  
            s_pep = s_pep + self.len_emb(pep_len)[:, None, :]
        
        if self.use_pocket and pocket_atoms is not None:
            pa_centered = pocket_atoms - t_groove[:, None, None, :]
            pa_local = torch.einsum("bij,bpaj->bpai", R_groove.transpose(-1, -2), pa_centered)
            B_pa, P, A, _ = pa_local.shape
            pa_flat = (pa_local * pocket_mask[..., None].float()).view(B_pa, P, A * 3)
            pocket_feats = self.pocket_enc(pa_flat)
            POCKET_POS = [7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81, 84,
                          95, 97, 99, 114, 116, 118, 123, 143, 146, 147, 150, 152, 156, 158, 159, 163]
            for i, pos in enumerate(POCKET_POS):
                if pos < Lm:
                    s_mhc = s_mhc.clone()
                    s_mhc[:, pos] = s_mhc[:, pos] + self.pocket_to_mhc(pocket_feats[:, i])

        mhc_mask_f = mhc_mask[..., None].float()
        
        centroid = (t_mhc_ca * mhc_mask_f).sum(1) / mhc_mask_f.sum(1).clamp(min=1)
        if False:
            Lm_ = t_mhc_ca.shape[1]
            bp = [i for i in B_POCKET if i < Lm_]
            fp = [i for i in F_POCKET if i < Lm_]
            cb = t_mhc_ca[:, bp].mean(1)              
            cf = t_mhc_ca[:, fp].mean(1)              

            idx = torch.arange(Lp, device=t_mhc_ca.device).float()      
            pep_len = pep_mask.float().sum(1).clamp(min=2.0)            
            frac = idx[None, :] / (pep_len[:, None] - 1.0)             
            pep_pos = (cb[:, None, :]
                       + frac[:, :, None] * (cf - cb)[:, None, :]).contiguous()
        else:
            pep_pos = centroid[:, None, :].expand(-1, Lp, -1).contiguous()
        
        for rec in range(self.n_recycles):
            grad_ctx = torch.no_grad() if rec < self.n_recycles - 1 else torch.enable_grad()
            with grad_ctx:
                
                prev_dist = torch.norm(pep_pos[:, :, None, :] - t_mhc_ca[:, None, :, :], dim=-1)
                rbf_prev = rbf(prev_dist)
                d_to_cent = torch.norm(t_mhc_ca - centroid[:, None, :], dim=-1)
                rbf_cent = rbf(d_to_cent)
                p_exp = s_pep[:, :, None, :].expand(-1, -1, Lm, -1)
                m_exp = s_mhc[:, None, :, :].expand(-1, Lp, -1, -1)
                rbf_cent_exp = rbf_cent[:, None, :, :].expand(-1, Lp, -1, -1)
                pair_in = torch.cat([p_exp, m_exp, rbf_cent_exp, rbf_prev], dim=-1)
                pair = self.pair_init(pair_in)
                if self.self_cond and rec > 0:

                    pair = pair + self.sc_proj(rbf_prev)
                
                pair_mask_2d = pep_mask[..., None] * mhc_mask[:, None, :]
                for blk in self.pairformer:
                    pair = blk(pair, pair_mask_2d)
                
                s_pep_cur = s_pep
                pep_pos_cur = pep_pos
                for _j, ipa_blk in enumerate(self.ipa):
                    s_pep_cur, pep_pos_cur = ipa_blk(
                        s_pep_cur, s_mhc, pair, pep_pos_cur, t_mhc_ca,
                        R_mhc, t_mhc_ca, pep_mask, mhc_mask
                    )
                    if self.pep_self_enabled:   
                        s_pep_cur, pep_pos_cur = self.pep_self[_j](
                            s_pep_cur, pep_pos_cur, pep_mask)
                if rec < self.n_recycles - 1:
                    pep_pos = pep_pos_cur.detach()
                else:
                    pep_pos = pep_pos_cur
                    s_pep_final = s_pep_cur
                    pair_final = pair
        
        dist_logits = self.dist_head(pair_final)
        contact_logits = self.contact_head(pair_final).squeeze(-1)
        conf = torch.sigmoid(self.conf_head(s_pep_final).squeeze(-1))
        
        m_p = pep_mask[..., None].float()
        s_pool = (s_pep_final * m_p).sum(dim=1) / m_p.sum(dim=1).clamp(min=1)
        anchor_logits = self.anchor_head(s_pool)
        return {
            "pep_ca": pep_pos,
            "dist_logits": dist_logits,
            "contact_logits": contact_logits,
            "confidence": conf,
            "anchor_logits": anchor_logits,
            "R_groove": R_groove, "t_groove": t_groove,

            "s_pep_final": s_pep_final,
            "s_mhc_final": s_mhc,

            "pair_final": pair_final,
        }
