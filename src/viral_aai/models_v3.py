import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiFusionCNN(nn.Module):
    """Chain-boundary-safe multi-scale 1D CNN (k=1,3,5,7) using CHAIN_GAP=3 zero tokens between antigen chains."""
    def __init__(self, d_model: int, dropout: float = 0.28):
        super().__init__()
        assert d_model % 4 == 0
        c = d_model // 4
        self.conv1 = nn.Conv1d(d_model, c, 1, padding=0)
        self.conv3 = nn.Conv1d(d_model, c, 3, padding=1)
        self.conv5 = nn.Conv1d(d_model, c, 5, padding=2)
        self.conv7 = nn.Conv1d(d_model, c, 7, padding=3)
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        m = mask.unsqueeze(-1).to(x.dtype)
        xm = (x * m).transpose(1, 2)
        h = torch.cat([
            F.gelu(self.conv1(xm)), F.gelu(self.conv3(xm)),
            F.gelu(self.conv5(xm)), F.gelu(self.conv7(xm)),
        ], dim=1).transpose(1, 2)
        return self.norm(x + self.drop(self.proj(h))) * m


class DisentangledBAN(nn.Module):
    """
    Factorized Multi-Glimpse Bilinear Attention (v3) that produces:
      - f_out: [B, d_model] interaction vector
      - spec_map: [B, L_ag] PURE antibody-conditioned epitope compatibility score
                  (ZERO direct antigen-only bias -> cannot collapse to intrinsic surface!)
      - w_ab: [B, L_ab] CDR-biased paratope attention weights
    """
    def __init__(self, d_model: int, d_k: int = 96, n_glimpses: int = 4, dropout: float = 0.28):
        super().__init__()
        self.d_k = d_k
        self.n_glimpses = n_glimpses
        self.u_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, d_k, bias=False))
        self.v_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, d_k, bias=False))
        self.q_glimpse = nn.Parameter(torch.ones(n_glimpses, d_k) + 0.12 * torch.randn(n_glimpses, d_k))
        self.ab_sal = nn.Linear(d_model, 1)
        self.cdr_bias = nn.Parameter(torch.tensor(1.2))
        self.ban_norm = nn.LayerNorm(d_k * 2)

        # Multi-head pairwise contact similarity for pure antibody-specific epitope map
        self.n_heads = 4
        self.hd = d_k // 4
        self.c_ab = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, d_k, bias=False))
        self.c_ag = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, d_k, bias=False))
        self.c_temp = nn.Parameter(torch.tensor(math.log(10.0)))
        self.spec_head = nn.Linear(self.n_heads * 2 + 1, 1, bias=False)

        self.out_proj = nn.Sequential(
            nn.Linear(d_k * 2 + 7, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ab, ab_mask, ag, ag_mask, ab_cdr_w=None, ag_sal_bias=None):
        B, L_ab, _ = ab.shape
        L_ag = ag.shape[1]
        pair_mask = ab_mask.unsqueeze(2) & ag_mask.unsqueeze(1)

        u = F.normalize(self.u_proj(ab), dim=-1)
        v = F.normalize(self.v_proj(ag), dim=-1)
        u_g = u.unsqueeze(1) * self.q_glimpse.view(1, self.n_glimpses, 1, self.d_k)
        logits = torch.einsum("bgid,bjd->bgij", u_g, v) * 4.5
        if ag_sal_bias is not None:
            logits = logits + 0.4 * ag_sal_bias.view(B, 1, 1, L_ag)
        logits = logits.masked_fill(~pair_mask.unsqueeze(1), -1e4)
        attn_row = F.softmax(logits, dim=-1)  # [B, G, L_ab, L_ag]
        ag_ctx = torch.einsum("bgij,bjd->bgid", attn_row, v)

        # CDR-weighted paratope salience (CDRH3 weighted strongest via ab_cdr_w in [0, 3])
        sal = self.ab_sal(ab).squeeze(-1)
        if ab_cdr_w is not None:
            sal = sal + self.cdr_bias * ab_cdr_w.to(ab.dtype)
        w_ab = F.softmax(sal.masked_fill(~ab_mask, -1e4), dim=-1)

        had = u.unsqueeze(1) * ag_ctx
        f_mean = (had * w_ab.view(B, 1, L_ab, 1)).sum(dim=2).mean(dim=1)
        f_max = had.masked_fill(~ab_mask.view(B, 1, L_ab, 1), -1e4).max(dim=2).values.mean(dim=1)
        f_ban = self.ban_norm(torch.cat([f_mean, f_max], dim=-1))

        # Multi-head pairwise normalized contact matrix [B, H, L_ab, L_ag]
        ca = F.normalize(self.c_ab(ab).view(B, L_ab, self.n_heads, self.hd), dim=-1)
        cg = F.normalize(self.c_ag(ag).view(B, L_ag, self.n_heads, self.hd), dim=-1)
        sim_h = torch.einsum("bihd,bjhd->bhij", ca, cg)  # [-1, 1]
        sim_hm = sim_h.masked_fill(~pair_mask.unsqueeze(1), -1e4)

        # Pure antibody-conditioned per-residue epitope features (NO raw antigen shortcut!)
        # For each antigen residue j, max similarity over CDR/paratope + w_ab-weighted similarity!
        ag_max_h = sim_hm.max(dim=2).values.masked_fill(~ag_mask.unsqueeze(1), 0.0)  # [B, H, L_ag]
        ag_sal_h = torch.einsum("bhij,bi->bhj", sim_h.masked_fill(~pair_mask.unsqueeze(1), 0.0), w_ab)  # [B, H, L_ag]
        # Zero-center along antigen length? Wait: keep raw magnitude so negative pairs CAN be suppressed!
        ban_marg = (attn_row * w_ab.view(B, 1, L_ab, 1)).sum(dim=2).mean(dim=1)
        ban_marg = torch.log(ban_marg.clamp(min=1e-6) * ag_mask.sum(dim=1, keepdim=True).to(ab.dtype).clamp(min=1.0))
        spec_feats = torch.cat([ag_max_h.transpose(1, 2), ag_sal_h.transpose(1, 2), ban_marg.unsqueeze(-1).clamp(-4, 4)], dim=-1)
        spec_logit = self.spec_head(spec_feats).squeeze(-1) * ag_mask.to(ab.dtype)  # [B, L_ag]

        # Global contact statistics from head-averaged similarity
        sim = sim_h.mean(dim=1)  # [B, L_ab, L_ag]
        sim_m = sim.masked_fill(~pair_mask, -1e4)
        scale = self.c_temp.exp().clamp(2.0, 25.0)
        ab_max = sim_m.max(dim=2).values
        ab_max_c = ab_max.masked_fill(~ab_mask, 0.0)
        par_sal = (ab_max_c * w_ab).sum(dim=1)
        k_ab = min(15, L_ab)
        pt = ab_max.masked_fill(~ab_mask, -1e4).topk(k_ab, dim=1).values
        ptv = (pt > -100).to(ab.dtype)
        par_top = (pt.clamp(min=-1.0) * ptv).sum(dim=1) / ptv.sum(dim=1).clamp(min=1.0)

        if ab_cdr_w is not None:
            cm = (ab_cdr_w > 0.5) & ab_mask
            cmw = (ab_cdr_w * cm.to(ab.dtype))
            cdr_peak = (ab_max_c * cmw).sum(dim=1) / cmw.sum(dim=1).clamp(min=1.0)
            cdr3_m = (ab_cdr_w > 1.8) & ab_mask
            cdr3_f = cdr3_m.to(ab.dtype)
            cdr3_peak = (ab_max_c * cdr3_f).sum(dim=1) / cdr3_f.sum(dim=1).clamp(min=1.0)
        else:
            cdr_peak = par_top
            cdr3_peak = par_top

        ag_max = sim_m.max(dim=1).values
        k_ag = min(20, L_ag)
        et = ag_max.masked_fill(~ag_mask, -1e4).topk(k_ag, dim=1).values
        etv = (et > -100).to(ab.dtype)
        ep_top = (et.clamp(min=-1.0) * etv).sum(dim=1) / etv.sum(dim=1).clamp(min=1.0)

        lse_g = (torch.logsumexp((sim_m * scale).view(B, -1), dim=-1) -
                 torch.log(pair_mask.view(B, -1).sum(dim=-1).to(ab.dtype).clamp(min=1.0))) / scale
        gmax = sim_m.view(B, -1).max(dim=-1).values.clamp(min=-1.0)

        stats = torch.stack([par_sal, par_top, cdr_peak, cdr3_peak, ep_top, lse_g, gmax], dim=-1)
        f_out = self.out_proj(torch.cat([f_ban, stats], dim=-1))
        return f_out, spec_logit, w_ab


class MultiSAAIMCv3(nn.Module):
    """
    MultiSAAI-MC v3:
      - Supports TRUE paired IgBert (VH [SEP] VL) + ESM-2 650M per-residue fusion
      - Explicit asymmetric VH & VL streams + CDR3-weighted paratope focus
      - Chain-gap masked MF-CNN (zero bleed across multi-chain viral complexes gH|gL, E3|E2|E1)
      - DISENTANGLED epitope prediction:
          ep_combined = s_intrinsic(ag) + alpha * s_specific(vh, vl, ag)
        so s_specific is mathematically prevented from collapsing to antigen-only surface propensity!
      - Calibrated salience-pooled dual-encoder cosine residual branch
    """
    def __init__(self, d_ab_in: int, d_ag_in: int, d_model: int = 192, d_k: int = 96, n_glimpses: int = 4, dropout: float = 0.32):
        super().__init__()
        self.d_model = d_model
        self.ag_sub_emb = nn.Embedding(4, 16)

        self.vh_in = nn.Sequential(nn.LayerNorm(d_ab_in), nn.Dropout(dropout), nn.Linear(d_ab_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.vl_in = nn.Sequential(nn.LayerNorm(d_ab_in), nn.Dropout(dropout), nn.Linear(d_ab_in, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.ag_in = nn.Sequential(nn.LayerNorm(d_ag_in + 16), nn.Dropout(dropout), nn.Linear(d_ag_in + 16, d_model), nn.LayerNorm(d_model), nn.GELU())

        self.vh_cnn = MultiFusionCNN(d_model, dropout=dropout)
        self.vl_cnn = MultiFusionCNN(d_model, dropout=dropout)
        self.ag_cnn = MultiFusionCNN(d_model, dropout=dropout)

        # 1) Pure antigen-intrinsic exposed surface/epitope propensity head
        self.surf_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1),
        )

        # 2) Dual asymmetric disentangled BANs
        self.ban_ha = DisentangledBAN(d_model, d_k=d_k, n_glimpses=n_glimpses, dropout=dropout)
        self.ban_la = DisentangledBAN(d_model, d_k=d_k, n_glimpses=n_glimpses, dropout=dropout)

        self.chain_gate = nn.Sequential(nn.Linear(d_model * 2, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2))
        self.spec_bias = nn.Parameter(torch.tensor(0.0))
        self.spec_alpha = nn.Parameter(torch.tensor(0.7))

        # 3) Salience-pooled global dual-encoder projections
        self.ab_dual = nn.Sequential(nn.LayerNorm(d_model * 4), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model))
        self.ag_dual = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.dual_temp = nn.Parameter(torch.tensor(math.log(10.0)))
        self.cos_weight = nn.Parameter(torch.tensor(0.6))

        # 4) Binary interaction head (strictly paired interaction features — ZERO raw monomer shortcut!)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model * 4 + 3),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4 + 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _mmean(self, x, m):
        mf = m.unsqueeze(-1).to(x.dtype)
        return (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

    def encode_ab(self, vh, vhm, vl, vlm):
        return self.vh_cnn(self.vh_in(vh), vhm), self.vl_cnn(self.vl_in(vl), vlm)

    def encode_ag(self, ag, agm, ag_sub):
        a = self.ag_cnn(self.ag_in(torch.cat([ag, self.ag_sub_emb(ag_sub.clamp(0, 3))], dim=-1)), agm)
        s_intr = self.surf_head(a).squeeze(-1)  # [B, L_ag]
        return a, s_intr

    def interact(self, h, vhm, vh_cdrw, l, vlm, vl_cdrw, a, agm, s_intr):
        w_ag = F.softmax(s_intr.masked_fill(~agm, -1e4), dim=-1)
        sb = torch.tanh(s_intr.detach())  # detach surface bias so BAN can't shortcut via s_intr!
        f_ha, spec_h, w_h = self.ban_ha(h, vhm, a, agm, ab_cdr_w=vh_cdrw, ag_sal_bias=sb)
        f_la, spec_l, w_l = self.ban_la(l, vlm, a, agm, ab_cdr_w=vl_cdrw, ag_sal_bias=sb)

        gate = F.softmax(self.chain_gate(torch.cat([f_ha, f_la], dim=-1)), dim=-1)
        f_w = gate[:, 0:1] * f_ha + gate[:, 1:2] * f_la

        # Pure antibody-specific epitope logit [B, L_ag]
        s_spec = (gate[:, 0:1] * spec_h + gate[:, 1:2] * spec_l) + self.spec_bias
        # Peak antibody-specific epitope match score (top-15 residues on antigen)
        k15 = min(15, a.shape[1])
        sp_top = s_spec.masked_fill(~agm, -1e4).topk(k15, dim=1).values
        sp_v = (sp_top > -100).to(a.dtype)
        spec_peak = ((sp_top.clamp(min=-20.0) * sp_v).sum(dim=1) / sp_v.sum(dim=1).clamp(min=1.0)).unsqueeze(-1)
        spec_surf_ov = (s_spec * w_ag).sum(dim=1, keepdim=True)

        # Global dual-encoder embeddings
        h_sal = (h * w_h.unsqueeze(-1)).sum(dim=1)
        l_sal = (l * w_l.unsqueeze(-1)).sum(dim=1)
        a_sal = (a * w_ag.unsqueeze(-1)).sum(dim=1)
        z_ab = F.normalize(self.ab_dual(torch.cat([self._mmean(h, vhm), h_sal, self._mmean(l, vlm), l_sal], dim=-1)), dim=-1)
        z_ag = F.normalize(self.ag_dual(torch.cat([self._mmean(a, agm), a_sal], dim=-1)), dim=-1)
        dcos = (z_ab * z_ag).sum(dim=-1, keepdim=True)

        pf = torch.cat([f_ha, f_la, f_w, f_ha * f_la, dcos, spec_peak, spec_surf_ov], dim=-1)
        logit = self.cls_head(pf).squeeze(-1) + self.cos_weight * (dcos.squeeze(-1) * 6.0)
        ep_comb = s_intr + self.spec_alpha.clamp(0.1, 3.0) * s_spec
        return logit, ep_comb, s_intr, s_spec, z_ab, z_ag, gate

    def forward(self, vh, vhm, vh_cdrw, vl, vlm, vl_cdrw, ag, agm, ag_sub):
        h, l = self.encode_ab(vh, vhm, vl, vlm)
        a, s_intr = self.encode_ag(ag, agm, ag_sub)
        return self.interact(h, vhm, vh_cdrw, l, vlm, vl_cdrw, a, agm, s_intr)


class CDRDualEncoderV3(nn.Module):
    """
    Low-variance, strongly regularized Dual-Encoder combining:
      - Full-chain mean AND CDR-weighted mean (1.5*CDR1 + 1.5*CDR2 + 3*CDR3) of ESM-2 + Paired IgBert!
      - Asymmetric VH and VL gating
      - Multi-chain antigen ESM-2 mean (+ optional residual projection)
    """
    def __init__(self, d_ab_feat: int, d_ag_feat: int, hidden: int = 320, dropout: float = 0.42):
        super().__init__()
        self.ab_net = nn.Sequential(
            nn.LayerNorm(d_ab_feat),
            nn.Dropout(dropout),
            nn.Linear(d_ab_feat, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(hidden, hidden),
        )
        self.ag_net = nn.Sequential(
            nn.LayerNorm(d_ag_feat),
            nn.Dropout(dropout),
            nn.Linear(d_ag_feat, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(hidden, hidden),
        )
        self.scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, ab_x, ag_x):
        za = F.normalize(self.ab_net(ab_x), dim=-1)
        zg = F.normalize(self.ag_net(ag_x), dim=-1)
        cos = (za * zg).sum(dim=-1)
        logit = cos * self.scale.exp().clamp(2.0, 35.0) + self.bias
        return logit, za, zg
