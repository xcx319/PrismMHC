from __future__ import annotations

import math

import torch

import torch.nn as nn

import torch.nn.functional as F

from .trunk import StructuralTrunk, D_SINGLE, D_PAIR, rbf

from .atom_heads import ConfidenceHead

N_ATOM14 = 14

import os

def env_graded_sigma(pep_mask, fallback):
    """Option D: per-residue FM-prior sigma. Reads PMHC_SIGMA_ANCHOR / PMHC_SIGMA_BULGE;
    if both set, returns a [B,Lp,1,1] tensor with TIGHT sigma at the anchor positions
    {idx 0 (P1), 1 (P2), L-1 (PΩ)} and LOOSE sigma at the central bulge, so the (solved)
    decoder generates the multimodal bulge from the good anchors+MHC instead of copying
    the trunk's wrong bulge Cα. If unset, returns the scalar `fallback` (default behavior)."""
    sa = os.environ.get("PMHC_SIGMA_ANCHOR")
    sb = os.environ.get("PMHC_SIGMA_BULGE")
    if sa is None or sb is None:
        return fallback
    sa, sb = float(sa), float(sb)
    L = pep_mask.float().sum(1)                                          
    idx = torch.arange(pep_mask.shape[1], device=pep_mask.device).float()[None]  
    is_anchor = (idx == 0) | (idx == 1) | (idx == (L[:, None] - 1))      
    base = L[:, None].expand(-1, pep_mask.shape[1])                      
    sig = torch.where(is_anchor, torch.full_like(base, sa), torch.full_like(base, sb))
    return sig[:, :, None, None]                                        

POCKET_POS = [7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81,
              84, 95, 97, 99, 114, 116, 118, 123, 143, 146, 147, 150, 152, 156,
              158, 159, 163]

def timestep_embedding(t, dim=128, max_period=1000.0):
    """Sinusoidal embedding of a per-sample time t in [0,1]. t:[B] -> [B,dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device) / max(half, 1))
    args = t[:, None].float() * freqs[None] * 1000.0
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb

class FMBlock(nn.Module):

    def __init__(self, d_tok=256, n_heads=8, d_pair=D_PAIR, d_single=D_SINGLE):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d_tok // n_heads
        self.d_tok = d_tok
        
        self.ln_sa = nn.LayerNorm(d_tok)
        self.q = nn.Linear(d_tok, d_tok)
        self.k = nn.Linear(d_tok, d_tok)
        self.v = nn.Linear(d_tok, d_tok)
        self.o = nn.Linear(d_tok, d_tok)
        
        self.ln_ca = nn.LayerNorm(d_tok)
        self.cq = nn.Linear(d_tok, d_tok)
        self.ck = nn.Linear(d_single, d_tok)
        self.cv = nn.Linear(d_single, d_tok)

        self.dist_bias = nn.Linear(16, n_heads)
        self.co = nn.Linear(d_tok, d_tok)
        
        self.ln_tr = nn.LayerNorm(d_tok)
        self.tr = nn.Sequential(
            nn.Linear(d_tok, 4 * d_tok), nn.GELU(), nn.Linear(4 * d_tok, d_tok))

    def forward(self, x, tok_res, atom_mask_flat, s_mhc, pair_bias_pm,
                mhc_mask, atom_xyz, mhc_ca_c):
        """x:[B,T,d]; tok_res:[T] residue idx per atom token;
        atom_mask_flat:[B,T] bool; s_mhc:[B,Lm,Ds]; pair_bias_pm:[B,Lp,Lm,H]
        (pre-projected pair bias); mhc_mask:[B,Lm]; atom_xyz:[B,T,3] current
        coords (centered Å); mhc_ca_c:[B,Lm,3] MHC Cα (centered Å)."""
        B, T, _ = x.shape
        H, dh, Lm = self.n_heads, self.dh, s_mhc.shape[1]
        
        xn = self.ln_sa(x)
        q = self.q(xn).view(B, T, H, dh)
        k = self.k(xn).view(B, T, H, dh)
        v = self.v(xn).view(B, T, H, dh)
        a = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(dh)
        a = a.masked_fill(~atom_mask_flat[:, None, None, :], -1e9)
        a = a.softmax(-1)
        out = torch.einsum("bhts,bshd->bthd", a, v).reshape(B, T, self.d_tok)
        x = x + self.o(out)
        
        xn = self.ln_ca(x)
        cq = self.cq(xn).view(B, T, H, dh)
        ck = self.ck(s_mhc).view(B, Lm, H, dh)
        cv = self.cv(s_mhc).view(B, Lm, H, dh)
        ca = torch.einsum("bthd,bmhd->bhtm", cq, ck) / math.sqrt(dh)
        pb = pair_bias_pm[:, tok_res].permute(0, 3, 1, 2)        
        d = torch.norm(atom_xyz[:, :, None, :] - mhc_ca_c[:, None, :, :], dim=-1)
        db = self.dist_bias(rbf(d)).permute(0, 3, 1, 2)          
        ca = ca + pb + db
        ca = ca.masked_fill(~mhc_mask[:, None, None, :], -1e9)
        ca = ca.softmax(-1)
        cout = torch.einsum("bhtm,bmhd->bthd", ca, cv).reshape(B, T, self.d_tok)
        x = x + self.co(cout)
        
        x = x + self.tr(self.ln_tr(x))
        return x

class PeptideFlowDecoder(nn.Module):
    """Predicts the flow velocity v(x_t, t | trunk) for peptide atom14 coords in
    the groove-centered scaffold frame."""

    def __init__(self, d_tok=256, n_blocks=4, n_heads=8,
                 d_single=D_SINGLE, d_pair=D_PAIR, self_cond=True):
        super().__init__()
        self.d_tok = d_tok
        self.self_cond = self_cond
        self.atom_emb = nn.Embedding(N_ATOM14, d_tok)

        self.in_proj = nn.Linear(3 + 3 + 3 + d_single, d_tok)
        with torch.no_grad():
            self.in_proj.weight[:, 3:6].zero_()         
        self.time_mlp = nn.Sequential(
            nn.Linear(128, d_tok), nn.SiLU(), nn.Linear(d_tok, d_tok))
        self.pair_bias_in = nn.Linear(d_pair, n_heads)  
        self.blocks = nn.ModuleList(
            [FMBlock(d_tok, n_heads, n_heads, d_single) for _ in range(n_blocks)])

        self.ln_out = nn.LayerNorm(d_tok)
        self.out = nn.Linear(d_tok, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_t, t, s_pep, s_mhc, pair_final, pep_mask, mhc_mask,
                atom14_mask, mhc_ca_c, pep_ca_c, x_self=None):
        """x_t:[B,Lp,14,3] (centered Å); t:[B]; s_pep:[B,Lp,Ds];
        s_mhc:[B,Lm,Ds]; pair_final:[B,Lp,Lm,Dp]; mhc_ca_c:[B,Lm,3] centered;
        pep_ca_c:[B,Lp,3] trunk IPA Cα (centered)."""
        B, Lp, A, _ = x_t.shape
        dev = x_t.device
        T = Lp * A
        tok_res = torch.arange(Lp, device=dev).repeat_interleave(A)   
        tok_atom = torch.arange(A, device=dev).repeat(Lp)            
        xyz = x_t.reshape(B, T, 3)
        if x_self is None:
            x_self = torch.zeros_like(x_t)
        feat = torch.cat([xyz, x_self.reshape(B, T, 3),
                          pep_ca_c[:, tok_res], s_pep[:, tok_res]], dim=-1)
        h = self.in_proj(feat) + self.atom_emb(tok_atom)[None]
        h = h + self.time_mlp(timestep_embedding(t, 128))[:, None, :]
        atom_mask_flat = atom14_mask.reshape(B, T).bool()
        pair_bias_pm = self.pair_bias_in(pair_final)                 
        for blk in self.blocks:
            h = blk(h, tok_res, atom_mask_flat, s_mhc, pair_bias_pm,
                    mhc_mask, xyz, mhc_ca_c)
        v = self.out(self.ln_out(h)).reshape(B, Lp, A, 3)
        return v * atom14_mask[..., None].to(v.dtype)

RANKER_N_GEOM = 11   

class PeptideSampleRanker(nn.Module):
    """SAMPLE-AWARE confidence (P4): predicts a generated sample's mean peptide-Cα
    error from its OWN geometry + trunk context, so best-of-K can pick the best
    sample instead of the consensus medoid. (The old ConfidenceHead saw only the
    trunk s_pep -> identical across samples -> useless for ranking.)"""

    def __init__(self, c_s=D_SINGLE, n_geom=RANKER_N_GEOM):
        super().__init__()
        self.geom = nn.Sequential(nn.Linear(n_geom, 64), nn.GELU(),
                                  nn.Linear(64, 64), nn.GELU())
        self.res = nn.Sequential(nn.LayerNorm(c_s + 64), nn.Linear(c_s + 64, 128),
                                 nn.GELU(), nn.Linear(128, 1))

    @staticmethod
    def geom_feats(glob_ca, trunk_ca, mhc_ca, t_groove, mhc_mask):
        """glob_ca/trunk_ca [N,Lp,3]; mhc_ca [N,Lm,3]; t_groove [N,3];
        mhc_mask [N,Lm]. Returns [N,Lp,RANKER_N_GEOM] (no grad to coords needed)."""
        cac = glob_ca - t_groove[:, None, :]
        disp = glob_ca - trunk_ca
        dnorm = disp.norm(dim=-1, keepdim=True)
        prev = torch.cat([glob_ca[:, :1], glob_ca[:, :-1]], 1)
        nxt = torch.cat([glob_ca[:, 1:], glob_ca[:, -1:]], 1)
        dprev = (glob_ca - prev).norm(dim=-1, keepdim=True)
        dnext = (glob_ca - nxt).norm(dim=-1, keepdim=True)
        d_pm = torch.cdist(glob_ca, mhc_ca) + (~mhc_mask[:, None, :]).float() * 1e4
        dmin = d_pm.min(-1, keepdim=True).values
        ncont = (d_pm < 8.0).float().sum(-1, keepdim=True) / 50.0
        return torch.cat([cac, disp, dnorm, dprev, dnext, dmin, ncont], -1)

    def forward(self, s_pep, geom, pep_mask):
        
        h = torch.cat([s_pep, self.geom(geom)], -1)
        err_res = F.softplus(self.res(h).squeeze(-1))
        m = pep_mask.float()
        return (err_res * m).sum(1) / m.sum(1).clamp(min=1)

class FlowStructureModel(nn.Module):

    def __init__(self, n_recycles=3, use_pocket=True, use_anchor_frame=True,
                 rect_mul=False, self_cond=False, fm_blocks=4, fm_self_cond=True,
                 sigma0=3.0, n_pair_blocks=8, n_ipa_blocks=3, use_len_emb=False,
                 b2_groove=False):
        super().__init__()
        self.trunk = StructuralTrunk(
            n_recycles=n_recycles, use_pocket=use_pocket,
            use_anchor_frame=use_anchor_frame, rect_mul=rect_mul,
            self_cond=self_cond, n_pair_blocks=n_pair_blocks,
            n_ipa_blocks=n_ipa_blocks, use_len_emb=use_len_emb)
        self.flow = PeptideFlowDecoder(n_blocks=fm_blocks, self_cond=fm_self_cond)
        self.conf_head = ConfidenceHead()
        self.ranker = PeptideSampleRanker()
        self.b2_groove = b2_groove
        if b2_groove:raise ValueError('Only the fixed-scaffold final model is supported')
        self.use_pocket = use_pocket
        self.sigma0 = float(sigma0)

    def run_trunk(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                  scaffold_atom14_mhc=None, scaffold_mask_mhc=None):
        pocket_atoms = pocket_mask = None
        if self.use_pocket and scaffold_atom14_mhc is not None:
            idx = torch.tensor(POCKET_POS, device=t_mhc_ca.device)
            pocket_atoms = scaffold_atom14_mhc[:, idx, :5, :]        
            if scaffold_mask_mhc is not None:
                pocket_mask = scaffold_mask_mhc[:, idx, :5].bool()
            else:
                pocket_mask = torch.ones(pocket_atoms.shape[:3],
                                         dtype=torch.bool,
                                         device=t_mhc_ca.device)
        return self.trunk(h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                          pocket_atoms, pocket_mask)

    @staticmethod
    def pep_ca_centered(tr):
        return tr["pep_ca"] - tr["t_groove"][:, None, :]

    def flow_velocity(self, tr, x_t_c, t, pep_mask, mhc_mask, atom14_mask,
                      t_mhc_ca, x_self=None):
        mhc_ca_c = t_mhc_ca - tr["t_groove"][:, None, :]
        pep_ca_c = self.pep_ca_centered(tr)
        return self.flow(x_t_c, t, tr["s_pep_final"], tr["s_mhc_final"],
                         tr["pair_final"], pep_mask, mhc_mask, atom14_mask,
                         mhc_ca_c, pep_ca_c, x_self)

    @staticmethod
    def flow_confidence(samples, pep_mask):





        ca = samples[:, :, :, 1, :]                          
        var = (ca - ca.mean(1, keepdim=True)).pow(2).sum(-1).mean(1)  
        spread = var.clamp(min=0).sqrt()                     
        m = pep_mask.float()
        gspread = (spread * m).sum(1) / m.sum(1).clamp(min=1)
        return {"pep_spread": spread, "global_spread": gspread,
                "pep_plddt_spread": torch.exp(-spread)}

    @torch.no_grad()
    def sample_b2(self, h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask, atom14_mask,
                  scaffold_atom14_mhc, scaffold_mask_mhc, n_steps=16, n_samples=8,
                  sigma_mhc=1.0):
        """B2 joint inference: integrate peptide AND contact-MHC sidechains together.
        Peptide x0 = trunk anchor; groove x0 = scaffold contact atoms (sidechain
        jitter). MHC backbone held fixed at scaffold each step. Returns the peptide
        (scored) + medoid select."""
        tr = self.run_trunk(h_pep, h_mhc, t_mhc_ca, pep_mask, mhc_mask,
                            scaffold_atom14_mhc, scaffold_mask_mhc)
        t_groove = tr["t_groove"]
        B, Lp, _ = tr["s_pep_final"].shape
        S = n_samples; dev = h_pep.device
        SC0 = 4
        tile = lambda z: z.repeat_interleave(S, dim=0)
        tr_t = {k: (tile(v) if torch.is_tensor(v) and v.dim() >= 1 else v)
                for k, v in tr.items()}
        pm_t, mm_t, a14_t = tile(pep_mask), tile(mhc_mask), tile(atom14_mask)
        ca_t = tile(t_mhc_ca)
        sca_t = tile(scaffold_atom14_mhc)
        cidx = self.groove_flow.contact_idx.to(dev)
        tg = tr_t["t_groove"]
        
        pep_ca_c = tr_t["pep_ca"] - tg[:, None, :]
        x_pep = ((pep_ca_c[:, :, None, :].expand(-1, -1, N_ATOM14, -1)
                  + torch.randn(B * S, Lp, N_ATOM14, 3, device=dev) * self.sigma0)
                 * a14_t[..., None])
        
        scaf_c = sca_t[:, cidx] - tg[:, None, None, :]              
        present = tile(scaffold_mask_mhc)[:, cidx].bool()
        mob = present.clone(); mob[:, :, :SC0] = False
        x_mhc = torch.where(
            mob[..., None],
            scaf_c + torch.randn(B * S, len(cidx), N_ATOM14, 3, device=dev) * sigma_mhc,
            scaf_c)
        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=dev)

        def vel(xp, xm, tc):
            return self.groove_velocity(tr_t, xp, xm, tc, pm_t, mm_t, a14_t, mob,
                                        ca_t, sca_t, mhc_present_atom_mask=present)
        for i in range(n_steps):
            tc = ts[i].expand(B * S); dt = ts[i + 1] - ts[i]
            vp, vm = vel(x_pep, x_mhc, tc)
            xp_e = x_pep + dt * vp
            xm_e = torch.where(mob[..., None], x_mhc + dt * vm, scaf_c)
            vp2, vm2 = vel(xp_e, xm_e, ts[i + 1].expand(B * S))
            x_pep = (x_pep + dt * 0.5 * (vp + vp2)) * a14_t[..., None]
            x_mhc = torch.where(mob[..., None], x_mhc + dt * 0.5 * (vm + vm2), scaf_c)
        glob = (x_pep + tg[:, None, None, :]).reshape(B, S, Lp, N_ATOM14, 3)
        best = self._medoid_select(glob, pep_mask)
        return {"pep_atom14_samples": glob, "pep_atom14": best, "t_groove": t_groove}

    @staticmethod
    def _medoid_select(samples, pep_mask):
        """samples:[B,S,Lp,14,3]; pick the Cα-medoid sample per b (min sum of
        pairwise peptide-Cα RMSD to the other samples). Parameter-free selector
        for P2; replaced by a calibrated confidence head in P4."""
        B, S, Lp, _, _ = samples.shape
        ca = samples[:, :, :, 1, :]                     
        m = pep_mask[:, None, :, None].float()          
        diff = ca[:, :, None] - ca[:, None, :, :]       
        d2 = (diff ** 2).sum(-1) * pep_mask[:, None, None, :].float()
        rmsd = torch.sqrt(d2.sum(-1) / pep_mask.sum(-1).clamp(min=1)[:, None, None])
        score = rmsd.sum(-1)                            
        idx = score.argmin(-1)                          
        return samples[torch.arange(B, device=samples.device), idx]
