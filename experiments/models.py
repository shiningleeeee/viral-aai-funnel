import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiFusionCNN(nn.Module):
    """
    Multi-scale 1D CNN (MF-CNN, inspired by MultiSAAI) with parallel receptive fields k=1,3,5,7.
    Multi-chain antigens include CHAIN_GAP=3 zero-padded gap tokens (valid=False) between adjacent chains,
    so masking inputs & outputs guarantees ZERO convolution bleed across chain boundaries (e.g. gH|gL, E3|E2|E1).
    """
    def __init__(self, d_model: int, dropout: float = 0.25):
        super().__init__()
        assert d_model % 4 == 0
        c = d_model // 4
        self.conv1 = nn.Conv1d(d_model, c, kernel_size=1, padding=0)
        self.conv3 = nn.Conv1d(d_model, c, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(d_model, c, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(d_model, c, kernel_size=7, padding=3)
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        xm = (x * m).transpose(1, 2)
        h = torch.cat([
            F.gelu(self.conv1(xm)),
            F.gelu(self.conv3(xm)),
            F.gelu(self.conv5(xm)),
            F.gelu(self.conv7(xm)),
        ], dim=1).transpose(1, 2)
        h = self.drop(self.proj(h))
        return self.norm(x + h) * m


class BilinearAttentionBlock(nn.Module):
    """
    Multi-glimpse Factorized Bidirectional Bilinear Attention (upgraded BAN from MultiSAAI).
    Replaces flat 2D softmax over L_ab*L_ag (~140k pairs, which suffers vanishing gradients) with:
      1) Salience-weighted Ab->Ag bilinear cross-attention (softmax over L_ag per antibody residue, CDR-biased)
      2) Low-rank Hadamard interaction pooling across G glimpses
      3) Normalized pairwise cosine contact matrix S[i,j] with peak paratope/CDR/epitope pooling
    """
    def __init__(self, d_model: int, d_k: int = 96, n_glimpses: int = 4, dropout: float = 0.25):
        super().__init__()
        self.d_k = d_k
        self.n_glimpses = n_glimpses
        self.u_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, d_k, bias=False))
        self.v_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, d_k, bias=False))
        self.q_glimpse = nn.Parameter(torch.ones(n_glimpses, d_k) + 0.1 * torch.randn(n_glimpses, d_k))
        self.ab_salience = nn.Linear(d_model, 1)
        self.cdr_bias = nn.Parameter(torch.tensor(0.8))  # gentle learnable bias toward CDR1/2/3 loops
        self.ban_norm = nn.LayerNorm(d_k * 2)

        self.s_ab = nn.Linear(d_model, d_k, bias=False)
        self.s_ag = nn.Linear(d_model, d_k, bias=False)
        self.temp = nn.Parameter(torch.tensor(math.log(10.0)))

        self.out_proj = nn.Sequential(
            nn.Linear(d_k * 2 + 6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ab, ab_mask, ag, ag_mask, ab_cdr_mask=None, ag_sal_bias=None):
        B, L_ab, _ = ab.shape
        L_ag = ag.shape[1]
        pair_mask = ab_mask.unsqueeze(2) & ag_mask.unsqueeze(1)

        # Normalized low-rank bilinear projections (unit-scale prevents tanh saturation!)
        u = F.normalize(self.u_proj(ab), dim=-1)  # [B, L_ab, d_k]
        v = F.normalize(self.v_proj(ag), dim=-1)  # [B, L_ag, d_k]

        u_g = u.unsqueeze(1) * self.q_glimpse.view(1, self.n_glimpses, 1, self.d_k)
        # Scale by sqrt(d_k) factor of ~6 since u,v are unit-normalized
        logits = torch.einsum("bgid,bjd->bgij", u_g, v) * 4.0
        if ag_sal_bias is not None:
            logits = logits + 0.5 * ag_sal_bias.view(B, 1, 1, L_ag)
        logits = logits.masked_fill(~pair_mask.unsqueeze(1), -1e4)

        # Row-wise softmax (for each antibody residue, attend over antigen residues)
        attn_row = F.softmax(logits, dim=-1)  # [B, G, L_ab, L_ag]
        ag_ctx = torch.einsum("bgij,bjd->bgid", attn_row, v)  # [B, G, L_ab, d_k]

        # Antibody residue salience (weighted toward CDR loops!)
        sal_ab = self.ab_salience(ab).squeeze(-1)  # [B, L_ab]
        if ab_cdr_mask is not None:
            sal_ab = sal_ab + self.cdr_bias * ab_cdr_mask.to(ab.dtype)
        w_ab = F.softmax(sal_ab.masked_fill(~ab_mask, -1e4), dim=-1)  # [B, L_ab]

        # Bilinear Hadamard interaction pooled over salient antibody residues & glimpses
        had = u.unsqueeze(1) * ag_ctx  # [B, G, L_ab, d_k]
        f_ban_mean = (had * w_ab.view(B, 1, L_ab, 1)).sum(dim=2).mean(dim=1)  # [B, d_k]
        f_ban_max = had.masked_fill(~ab_mask.view(B, 1, L_ab, 1), -1e4).max(dim=2).values.mean(dim=1)  # [B, d_k]
        f_ban = self.ban_norm(torch.cat([f_ban_mean, f_ban_max], dim=-1))

        # Normalized cosine contact map S[b, i, j]
        sa = F.normalize(self.s_ab(ab), dim=-1)
        sg = F.normalize(self.s_ag(ag), dim=-1)
        scale = self.temp.exp().clamp(2.0, 25.0)
        sim = torch.einsum("bid,bjd->bij", sa, sg)
        sim_m = sim.masked_fill(~pair_mask, -1e4)

        ab_max = sim_m.max(dim=2).values
        ab_max_c = ab_max.masked_fill(~ab_mask, 0.0)
        par_sal = (ab_max_c * w_ab).sum(dim=1)
        k_ab = min(15, L_ab)
        pt = ab_max.masked_fill(~ab_mask, -1e4).topk(k_ab, dim=1).values
        ptv = (pt > -100).to(ab.dtype)
        par_top = (pt.clamp(min=-1.0) * ptv).sum(dim=1) / ptv.sum(dim=1).clamp(min=1.0)

        if ab_cdr_mask is not None:
            cm = (ab_cdr_mask > 0.5) & ab_mask
            cmf = cm.to(ab.dtype)
            cdr_peak = (ab_max_c * cmf).sum(dim=1) / cmf.sum(dim=1).clamp(min=1.0)
        else:
            cdr_peak = par_top

        ag_max = sim_m.max(dim=1).values
        ag_max_c = ag_max.masked_fill(~ag_mask, 0.0)
        k_ag = min(20, L_ag)
        et = ag_max.masked_fill(~ag_mask, -1e4).topk(k_ag, dim=1).values
        etv = (et > -100).to(ab.dtype)
        ep_top = (et.clamp(min=-1.0) * etv).sum(dim=1) / etv.sum(dim=1).clamp(min=1.0)

        lse_global = (torch.logsumexp((sim_m * scale).view(B, -1), dim=-1) -
                      torch.log(pair_mask.view(B, -1).sum(dim=-1).to(ab.dtype).clamp(min=1.0))) / scale
        sim_gmax = sim_m.view(B, -1).max(dim=-1).values.clamp(min=-1.0)

        stats = torch.stack([par_sal, par_top, cdr_peak, ep_top, lse_global, sim_gmax], dim=-1)
        f_out = self.out_proj(torch.cat([f_ban, stats], dim=-1))

        # Per-residue antigen context attended from antibody (for auxiliary 3D epitope head)
        ag_to_ab = F.softmax((sim * scale).masked_fill(~pair_mask, -1e4), dim=1)
        ag_from_ab = torch.einsum("bij,bid->bjd", ag_to_ab, ab)
        ban_ag_marg = (attn_row * w_ab.view(B, 1, L_ab, 1)).sum(dim=2).mean(dim=1)
        ban_ag_marg = ban_ag_marg * ag_mask.sum(dim=1, keepdim=True).to(ab.dtype).clamp(min=1.0)
        return f_out, ag_from_ab, ag_max_c, ban_ag_marg, w_ab


class MultiSAAIMC(nn.Module):
    """
    Multi-Chain MultiSAAI-inspired Antibody-Antigen Interaction Classifier (v2).
    - Separate asymmetric VH and VL branches (no VH/VL concat artifact)
    - Chain-boundary-safe MF-CNN (zero bleed across gH|gL, E3|E2|E1 subunits)
    - Epitope-salience-aware antigen encoding (guided by SAbDab 3D <5A contacts!)
    - Dual Factorized Bilinear Attention (Heavy-Ag BAN + Light-Ag BAN) + Peak Contact Pooling
    - Residual calibrated CDR/epitope-pooled dual-encoder cosine branch (fast Epoch-1 gradients & InfoNCE!)
    """
    def __init__(
        self,
        d_ab_in: int,
        d_ag_in: int,
        d_model: int = 192,
        d_k: int = 96,
        n_glimpses: int = 4,
        dropout: float = 0.28,
        use_epitope_head: bool = True,
    ):
        super().__init__()
        self.use_epitope_head = use_epitope_head
        self.d_model = d_model

        self.ag_sub_emb = nn.Embedding(4, 16)
        self.vh_in = nn.Sequential(
            nn.LayerNorm(d_ab_in), nn.Dropout(dropout),
            nn.Linear(d_ab_in, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        self.vl_in = nn.Sequential(
            nn.LayerNorm(d_ab_in), nn.Dropout(dropout),
            nn.Linear(d_ab_in, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        self.ag_in = nn.Sequential(
            nn.LayerNorm(d_ag_in + 16), nn.Dropout(dropout),
            nn.Linear(d_ag_in + 16, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )

        self.vh_cnn = MultiFusionCNN(d_model, dropout=dropout)
        self.vl_cnn = MultiFusionCNN(d_model, dropout=dropout)
        self.ag_cnn = MultiFusionCNN(d_model, dropout=dropout)

        # Intrinsic antigen surface/epitope propensity predictor (helps pool 850aa spikes onto exposed patches!)
        self.ag_surf_head = nn.Linear(d_model, 1)

        self.ban_ha = BilinearAttentionBlock(d_model, d_k=d_k, n_glimpses=n_glimpses, dropout=dropout)
        self.ban_la = BilinearAttentionBlock(d_model, d_k=d_k, n_glimpses=n_glimpses, dropout=dropout)

        self.chain_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2),
        )

        # Salience-pooled global dual-encoder projections (CDR-pooled Ab vs epitope-pooled Ag)
        self.ab_dual_proj = nn.Sequential(
            nn.LayerNorm(d_model * 4), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model),
        )
        self.ag_dual_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
        )
        self.dual_temp = nn.Parameter(torch.tensor(math.log(10.0)))
        self.cos_weight = nn.Parameter(torch.tensor(0.5))

        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model * 4 + 1),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4 + 1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        if use_epitope_head:
            self.ep_head = nn.Sequential(
                nn.LayerNorm(d_model * 3 + 5),
                nn.Dropout(dropout),
                nn.Linear(d_model * 3 + 5, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )

    def _masked_mean(self, x, m):
        mf = m.unsqueeze(-1).to(x.dtype)
        return (x * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

    def forward(self, vh, vh_mask, vh_cdr, vl, vl_mask, vl_cdr, ag, ag_mask, ag_sub_id):
        h = self.vh_cnn(self.vh_in(vh), vh_mask)
        l = self.vl_cnn(self.vl_in(vl), vl_mask)
        sub_e = self.ag_sub_emb(ag_sub_id.clamp(0, 3))
        a = self.ag_cnn(self.ag_in(torch.cat([ag, sub_e], dim=-1)), ag_mask)

        surf_logit = self.ag_surf_head(a).squeeze(-1)  # [B, L_ag]
        w_ag = F.softmax(surf_logit.masked_fill(~ag_mask, -1e4), dim=-1)

        f_ha, a_from_h, max_h, ban_h, w_h = self.ban_ha(h, vh_mask, a, ag_mask, ab_cdr_mask=vh_cdr, ag_sal_bias=torch.tanh(surf_logit))
        f_la, a_from_l, max_l, ban_l, w_l = self.ban_la(l, vl_mask, a, ag_mask, ab_cdr_mask=vl_cdr, ag_sal_bias=torch.tanh(surf_logit))

        gate = F.softmax(self.chain_gate(torch.cat([f_ha, f_la], dim=-1)), dim=-1)
        f_weighted = gate[:, 0:1] * f_ha + gate[:, 1:2] * f_la

        h_sal = (h * w_h.unsqueeze(-1)).sum(dim=1)
        l_sal = (l * w_l.unsqueeze(-1)).sum(dim=1)
        a_sal = (a * w_ag.unsqueeze(-1)).sum(dim=1)
        z_ab = F.normalize(self.ab_dual_proj(torch.cat([self._masked_mean(h, vh_mask), h_sal, self._masked_mean(l, vl_mask), l_sal], dim=-1)), dim=-1)
        z_ag = F.normalize(self.ag_dual_proj(torch.cat([self._masked_mean(a, ag_mask), a_sal], dim=-1)), dim=-1)
        dual_cos = (z_ab * z_ag).sum(dim=-1, keepdim=True)  # [-1, 1]

        pair_feat = torch.cat([f_ha, f_la, f_weighted, f_ha * f_la, dual_cos], dim=-1)
        logit = self.cls_head(pair_feat).squeeze(-1) + self.cos_weight * (dual_cos.squeeze(-1) * 6.0)

        ep_logits = None
        if self.use_epitope_head:
            ep_in = torch.cat([
                a, a_from_h, a_from_l,
                max_h.unsqueeze(-1), max_l.unsqueeze(-1),
                ban_h.unsqueeze(-1).clamp(max=10.0), ban_l.unsqueeze(-1).clamp(max=10.0),
                surf_logit.unsqueeze(-1).clamp(-8.0, 8.0),
            ], dim=-1)
            ep_logits = self.ep_head(ep_in).squeeze(-1)

        return logit, ep_logits, z_ab, z_ag, gate, surf_logit


class PooledBaseline(nn.Module):
    """Mean-pooled baselines: mode in {'ab_only', 'ag_only', 'concat_mlp', 'dual_cosine'}."""
    def __init__(self, d_ab: int, d_ag: int, mode: str = "concat_mlp", hidden: int = 256, dropout: float = 0.35):
        super().__init__()
        self.mode = mode
        if mode == "ab_only":
            self.net = nn.Sequential(nn.LayerNorm(d_ab * 2), nn.Dropout(dropout), nn.Linear(d_ab * 2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        elif mode == "ag_only":
            self.net = nn.Sequential(nn.LayerNorm(d_ag), nn.Dropout(dropout), nn.Linear(d_ag, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        elif mode == "concat_mlp":
            self.net = nn.Sequential(
                nn.LayerNorm(d_ab * 2 + d_ag), nn.Dropout(dropout),
                nn.Linear(d_ab * 2 + d_ag, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1),
            )
        elif mode == "dual_cosine":
            self.ab_enc = nn.Sequential(nn.LayerNorm(d_ab * 2), nn.Dropout(dropout), nn.Linear(d_ab * 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
            self.ag_enc = nn.Sequential(nn.LayerNorm(d_ag), nn.Dropout(dropout), nn.Linear(d_ag, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
            self.scale = nn.Parameter(torch.tensor(math.log(10.0)))
            self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, vh_m, vl_m, ag_m):
        if self.mode == "ab_only":
            return self.net(torch.cat([vh_m, vl_m], dim=-1)).squeeze(-1), None, None
        if self.mode == "ag_only":
            return self.net(ag_m).squeeze(-1), None, None
        if self.mode == "concat_mlp":
            return self.net(torch.cat([vh_m, vl_m, ag_m], dim=-1)).squeeze(-1), None, None
        zab = F.normalize(self.ab_enc(torch.cat([vh_m, vl_m], dim=-1)), dim=-1)
        zag = F.normalize(self.ag_enc(ag_m), dim=-1)
        logit = (zab * zag).sum(dim=-1) * self.scale.exp().clamp(1.0, 40.0) + self.bias
        return logit, zab, zag
