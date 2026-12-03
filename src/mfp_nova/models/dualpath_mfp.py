"""DualPath-MFP: gradient-decoupled local precision and global/heterogeneous bottleneck paths without O(L^3) triangles."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..bio_taxonomy import discover_label_hierarchy
from ..consistency import bernoulli_rdrop
from ..pharmafield_probe import BioGranularityAdapter, BioGranularityResidualHead, fine39_bio_supervision_loss
from ..research_layers import (
    Attention, FeedForward, TransformerBlock, masked_mean,
    observed_label_loss, symmetric_pu_ranking_loss, training_views, unknown_unmeasured_mask,
)
from .helixset import LatentFusionBlock, MotifPyramid, SetDecoderBlock
from .hier_tree import HybridTreeHead
from .theraset import MotifCNN, TheraSet, dual_terminal_features, motif_classifier, residue_encoding


CORE_PHYS_GROUPS = (
    list(range(0, 17)),     # HELM / modification / chirality summary
    list(range(17, 37)),    # global amino-acid composition (AAC)
    list(range(437, 457)),  # L-configuration AAC
    list(range(457, 477)),  # D-configuration AAC
    list(range(477, 502)),  # whole-peptide biophysics (MW, GRAVY, pI, propensity)
    list(range(502, 515)),  # RDKit molecular descriptors (LogP, TPSA, HBD/HBA, rings)
)
DPC_SLICES = (list(range(37, 237)), list(range(237, 437)))
# Eisenberg consensus hydrophobicity scale in project ACDEFGHIKLMNPQRSTVWY order (0 = pad/X).
EISENBERG_HYDRO = (
    0.0, 0.62, 0.29, -0.90, -0.74, 1.19, 0.48, -0.40, 1.38, -1.50, 1.06,
    0.64, -0.78, 0.12, -0.85, -2.53, -0.18, -0.05, 1.08, 0.81, 0.26,
)
# Radzicka-Wolfenden Boman protein-binding solubility scale (-dG transfer, kcal/mol; 0 = pad/X).
BOMAN_SCALE = (
    0.0, -1.81, -1.28, 8.72, 6.81, -2.98, -0.94, 4.66, -4.92, 5.55, -4.92,
    -2.35, 6.64, 0.0, 5.54, 14.92, 3.40, 2.57, -4.04, -2.33, 0.14,
)


def _residue_ph_charges(ph):
    """Henderson-Hasselbalch residue side-chain charges in ACDEFGHIKLMNPQRSTVWY order (0=pad)."""
    # Indices: C=2(8.3), D=3(3.9), E=4(4.1), H=7(6.0), K=9(10.5), R=15(12.5), Y=20(10.1)
    q = [0.0] * 21
    for idx, pka in ((3, 3.9), (4, 4.1), (2, 8.3), (20, 10.1)):
        q[idx] = -1.0 / (1.0 + 10.0 ** (pka - ph))
    for idx, pka in ((7, 6.0), (9, 10.5), (15, 12.5)):
        q[idx] = 1.0 / (1.0 + 10.0 ** (ph - pka))
    return torch.tensor(q, dtype=torch.float32)


class InvariantPropertyEncoder(nn.Module):
    """1 always-available intrinsic sequence biophysics token + 8 high-purity external property tokens (+optional amphipathic/v2)."""

    def __init__(self, dim, heads, dropout, depth=2, biophysics_v2=False, amphipathic_token=False,
                 intrinsic_biophysics=False):
        super().__init__()
        self.biophysics_v2 = biophysics_v2
        self.amphipathic_token = amphipathic_token and not biophysics_v2 and not intrinsic_biophysics
        self.intrinsic_biophysics = intrinsic_biophysics
        self.register_buffer("aa_props", residue_encoding())
        self.intrinsic = nn.Sequential(nn.Linear(70, dim), nn.GELU(), nn.LayerNorm(dim))
        self.core_proj = nn.ModuleList([nn.Linear(2 * len(g), dim) for g in CORE_PHYS_GROUPS])
        self.dpc_proj = nn.ModuleList([nn.Linear(2 * len(g), dim) for g in DPC_SLICES])
        self.group_embed = nn.Parameter(torch.randn(1 + len(CORE_PHYS_GROUPS) + len(DPC_SLICES), dim) * 0.02)
        if biophysics_v2 or intrinsic_biophysics:
            self.register_buffer("q_74", _residue_ph_charges(7.4))
            self.register_buffer("q_55", _residue_ph_charges(5.5))
            self.register_buffer("eisenberg", torch.tensor(EISENBERG_HYDRO, dtype=torch.float32))
        elif self.amphipathic_token:
            self.register_buffer("eisenberg", torch.tensor(EISENBERG_HYDRO, dtype=torch.float32))
        if biophysics_v2:
            self.ph_cap_proj = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.LayerNorm(dim))
            self.amphipathic_proj = nn.Sequential(nn.Linear(18, dim), nn.GELU(), nn.LayerNorm(dim))
            self.v2_group_embed = nn.Parameter(torch.randn(2, dim) * 0.02)
        elif self.amphipathic_token:
            self.amphipathic_proj = nn.Sequential(nn.Linear(18, dim), nn.GELU(), nn.LayerNorm(dim))
            self.amphi_group_embed = nn.Parameter(torch.randn(1, dim) * 0.02)
        if intrinsic_biophysics:
            self.register_buffer("boman", torch.tensor(BOMAN_SCALE, dtype=torch.float32))
            self.intrin_profile_proj = nn.Sequential(nn.Linear(26, dim), nn.GELU(), nn.LayerNorm(dim))
            self.intrin_period_proj = nn.Sequential(nn.Linear(28, dim), nn.GELU(), nn.LayerNorm(dim))
            self.intrin_group_embed = nn.Parameter(torch.randn(2, dim) * 0.02)
        self.layers = nn.ModuleList([TransformerBlock(dim, heads, dropout) for _ in range(depth)])

    def _intrinsic_token(self, aa, mask):
        valid = mask.unsqueeze(-1).float()
        length = valid.sum(dim=1).clamp_min(1.0)
        enc = self.aa_props[aa] * valid
        mean = enc.sum(dim=1) / length
        var = ((enc - mean.unsqueeze(1)) * valid).square().sum(dim=1) / length
        std = (var + 1e-6).sqrt()
        net_charge = enc[:, :, 20].sum(dim=1, keepdim=True) / 10.0
        log_len = (length + 1.0).log() / math.log(75.0)
        return self.intrinsic(torch.cat([mean, std, net_charge, log_len], dim=-1))

    def _amphipathic_moments(self, aa, mask):
        valid = mask.float()
        length = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_seq = (self.eisenberg[aa] * valid).unsqueeze(1)  # [B, 1, L]
        m_seq = valid.unsqueeze(1)
        moments = []
        for win in (7, 11, 15):
            ones = torch.ones((1, 1, win), device=aa.device, dtype=torch.float32)
            denom = F.conv1d(m_seq, ones, padding=win // 2).clamp_min(1.0)
            rel = torch.arange(win, device=aa.device, dtype=torch.float32) - (win // 2)
            for deg in (100.0, 120.0, 180.0):
                omega = math.radians(deg)
                k_cos = torch.cos(omega * rel).view(1, 1, win)
                k_sin = torch.sin(omega * rel).view(1, 1, win)
                re = F.conv1d(h_seq, k_cos, padding=win // 2)
                im = F.conv1d(h_seq, k_sin, padding=win // 2)
                mu = torch.sqrt(re.square() + im.square() + 1e-8) / denom
                mu = mu.squeeze(1)
                mu_mean = (mu * valid).sum(dim=1, keepdim=True) / length
                mu_max = mu.masked_fill(~mask, 0.0).amax(dim=1, keepdim=True)
                moments.extend([mu_max, mu_mean])
        return torch.cat(moments, dim=-1)

    def _amphipathic_token(self, aa, mask):
        return self.amphipathic_proj(self._amphipathic_moments(aa, mask))

    def _intrinsic_biophysics_tokens(self, aa, mask):
        """Pure-sequence padding-invariant peptide biophysics: profile (26D) + periodicity/moments (28D)."""
        with torch.autocast(device_type=aa.device.type, enabled=False):
            valid = mask.float()
            bsz, width = mask.shape
            length = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
            pos = torch.arange(width, device=aa.device, dtype=torch.float32).unsqueeze(0)  # [1, W]

            boman_mean = (self.boman[aa] * valid).sum(dim=1, keepdim=True) / (5.0 * length)
            q74_seq = self.q_74[aa] * valid
            q55_seq = self.q_55[aa] * valid
            h_seq = self.eisenberg[aa] * valid
            q74_mean = q74_seq.sum(dim=1, keepdim=True) / length
            q55_mean = q55_seq.sum(dim=1, keepdim=True) / length
            dq_ph = q55_mean - q74_mean

            is_k = ((aa == 9) & mask).float()
            is_r = ((aa == 15) & mask).float()
            is_d = ((aa == 3) & mask).float()
            is_e = ((aa == 4) & mask).float()
            is_c = ((aa == 2) & mask).float()
            is_h = ((aa == 7) & mask).float()
            is_p = ((aa == 13) & mask).float()
            is_w = ((aa == 19) & mask).float()
            is_arom_pro = (((aa == 5) | (aa == 13) | (aa == 19) | (aa == 20)) & mask).float()
            is_antiox = (((aa == 2) | (aa == 7) | (aa == 11) | (aa == 19) | (aa == 20)) & mask).float()

            q_int = (is_k + is_r) - (is_d + is_e)
            fcr = (is_k + is_r + is_d + is_e).sum(dim=1, keepdim=True) / length
            ncpr = q_int.sum(dim=1, keepdim=True) / length

            # Sawle-Ghosh Sequence Charge Decoration (SCD), padding-invariant and asinh-compressed for long peptides.
            diff = (pos.transpose(0, 1) - pos).clamp_min(0.0)  # [W, W], positive for m > n
            upper = torch.triu(torch.ones((width, width), device=aa.device, dtype=torch.float32), diagonal=1)
            sqrt_d = torch.sqrt(diff) * upper
            scd_raw = torch.einsum("bm,mn,bn->b", q_int, sqrt_d, q_int).unsqueeze(1) / length
            scd = torch.asinh(scd_raw)

            r_cnt = is_r.sum(dim=1, keepdim=True)
            rk_cnt = r_cnt + is_k.sum(dim=1, keepdim=True)
            rk_ratio = torch.where(rk_cnt > 0.5, r_cnt / rk_cnt.clamp_min(1.0), torch.zeros_like(r_cnt))
            w_frac = is_w.sum(dim=1, keepdim=True) / length
            h_frac = is_h.sum(dim=1, keepdim=True) / length
            antiox_frac = is_antiox.sum(dim=1, keepdim=True) / length

            cys_cnt = is_c.sum(dim=1, keepdim=True)
            cys_frac = cys_cnt / length
            cys_even = ((cys_cnt >= 1.5) & ((cys_cnt.round().long() % 2) == 0)).float()
            c_bool = (aa == 2) & mask
            c_max = pos.expand(bsz, -1).masked_fill(~c_bool, -1.0).amax(dim=1, keepdim=True)
            c_min = pos.expand(bsz, -1).masked_fill(~c_bool, float(width + 1)).amin(dim=1, keepdim=True)
            cys_span = torch.where(cys_cnt >= 1.5, (c_max - c_min).clamp_min(0.0) / length, torch.zeros_like(cys_cnt))

            is_mid = ((pos >= 2.0) & (pos < (length - 2.0)) & mask).float()
            central_pro = (is_p * is_mid).sum(dim=1, keepdim=True) / is_mid.sum(dim=1, keepdim=True).clamp_min(1.0)
            central_pro = torch.where(is_mid.sum(dim=1, keepdim=True) > 0.5, central_pro, torch.zeros_like(central_pro))

            # Normalized Shannon entropy over 20 canonical residues.
            aa_oh = F.one_hot(aa.clamp(0, 20), num_classes=21)[:, :, 1:].float() * valid.unsqueeze(-1)
            aa_freq = aa_oh.sum(dim=1) / length
            shannon = -(aa_freq * aa_freq.clamp_min(1e-8).log()).sum(dim=1, keepdim=True) / math.log(20.0)

            # Terminal N3 / C3 & N-half vs C-half polarity contrast.
            n3_m = ((pos < 3.0) & mask).float()
            c3_m = ((pos >= (length - 3.0).clamp_min(0.0)) & mask).float()
            n3_den = n3_m.sum(dim=1, keepdim=True).clamp_min(1.0)
            c3_den = c3_m.sum(dim=1, keepdim=True).clamp_min(1.0)
            n3_q = (q74_seq * n3_m).sum(dim=1, keepdim=True) / n3_den
            n3_h = (h_seq * n3_m).sum(dim=1, keepdim=True) / n3_den
            n3_ap = (is_arom_pro * n3_m).sum(dim=1, keepdim=True) / n3_den
            n_yg = ((aa[:, 0:1] == 20) & mask[:, 0:1]).float()
            if width >= 2:
                n_xp = (((aa[:, 1:2] == 13) | (aa[:, 1:2] == 1)) & mask[:, 1:2]).float()
            else:
                n_xp = torch.zeros_like(n_yg)
            c3_q = (q74_seq * c3_m).sum(dim=1, keepdim=True) / c3_den
            c3_h = (h_seq * c3_m).sum(dim=1, keepdim=True) / c3_den
            c3_ap = (is_arom_pro * c3_m).sum(dim=1, keepdim=True) / c3_den

            half = length * 0.5
            nh_m = ((pos < half) & mask).float()
            ch_m = ((pos >= half) & mask).float()
            nh_den = nh_m.sum(dim=1, keepdim=True).clamp_min(1.0)
            ch_den = ch_m.sum(dim=1, keepdim=True).clamp_min(1.0)
            nc_q_diff = (q74_seq * nh_m).sum(dim=1, keepdim=True) / nh_den - (q74_seq * ch_m).sum(dim=1, keepdim=True) / ch_den
            nc_h_diff = (h_seq * nh_m).sum(dim=1, keepdim=True) / nh_den - (h_seq * ch_m).sum(dim=1, keepdim=True) / ch_den

            profile_feats = torch.cat([
                boman_mean, q74_mean, q55_mean, dq_ph, fcr, ncpr, scd,
                rk_ratio, w_frac, h_frac, antiox_frac,
                cys_frac, cys_even, cys_span, central_pro, shannon,
                n3_q, n3_h, n3_ap, n_xp, n_yg, c3_q, c3_h, c3_ap, nc_q_diff, nc_h_diff,
            ], dim=-1)

            # Lag-d autocorrelation (d in 1, 2, 3, 4, 7) on hydrophobicity & pH 7.4 charge.
            h_mean = h_seq.sum(dim=1, keepdim=True) / length
            h_std = (((h_seq - h_mean) * valid).square().sum(dim=1, keepdim=True) / length + 1e-4).sqrt()
            h_norm = ((h_seq - h_mean) / h_std) * valid
            q_std = (((q74_seq - q74_mean) * valid).square().sum(dim=1, keepdim=True) / length + 1e-4).sqrt()
            q_norm = ((q74_seq - q74_mean) / q_std) * valid

            ac_list = []
            for d in (1, 2, 3, 4, 7):
                if width > d:
                    pm = (mask[:, :-d] & mask[:, d:]).float()
                    cnt = pm.sum(dim=1, keepdim=True)
                    has_p = cnt > 0.5
                    den = cnt.clamp_min(1.0)
                    h_ac = torch.where(has_p, (h_norm[:, :-d] * h_norm[:, d:] * pm).sum(dim=1, keepdim=True) / den,
                                       torch.zeros_like(cnt))
                    q_ac = torch.where(has_p, (q_norm[:, :-d] * q_norm[:, d:] * pm).sum(dim=1, keepdim=True) / den,
                                       torch.zeros_like(cnt))
                else:
                    h_ac = q_ac = torch.zeros((bsz, 1), device=aa.device, dtype=torch.float32)
                ac_list.extend([h_ac, q_ac])
            period_feats = torch.cat([*ac_list, self._amphipathic_moments(aa, mask)], dim=-1)

        return self.intrin_profile_proj(profile_feats), self.intrin_period_proj(period_feats)

    def _biophysics_v2_tokens(self, aa, batch):
        mask = batch["mask"]
        valid = mask.float()
        length = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        caps = batch["terminal_caps"].float() if "terminal_caps" in batch else aa.new_zeros((aa.shape[0], 2), dtype=torch.float32)
        n_free = 1.0 - caps[:, 0:1]
        c_free = 1.0 - caps[:, 1:2]

        q74_res = (self.q_74[aa] * valid).sum(dim=1, keepdim=True)
        q55_res = (self.q_55[aa] * valid).sum(dim=1, keepdim=True)
        q74 = q74_res + n_free / (1.0 + 10.0 ** (7.4 - 8.0)) - c_free / (1.0 + 10.0 ** (3.6 - 7.4))
        q55 = q55_res + n_free / (1.0 + 10.0 ** (5.5 - 8.0)) - c_free / (1.0 + 10.0 ** (3.6 - 5.5))
        dq = q55 - q74
        d_tok = batch["d"].float() if "d" in batch else valid.new_zeros(aa.shape)
        frac_d = (d_tok * valid).sum(dim=1, keepdim=True) / length
        ph_feats = torch.cat([
            q74 / 10.0, q55 / 10.0, dq / 5.0, frac_d, caps[:, 0:1], caps[:, 1:2],
            q74 / length, q55 / length,
        ], dim=-1)
        ph_tok = self.ph_cap_proj(ph_feats)
        return ph_tok, self._amphipathic_token(aa, mask)

    def forward(self, batch, clean_aa):
        mask = batch["mask"]
        bsz = mask.shape[0]
        tokens = [self._intrinsic_token(clean_aa, mask)]
        token_masks = [mask.any(dim=1)]

        if "phys" in batch and "phys_mask" in batch:
            values = batch["phys"].masked_fill(~batch["phys_mask"], 0.0)
            observed = batch["phys_mask"]
            for g, proj in zip((*CORE_PHYS_GROUPS, *DPC_SLICES), (*self.core_proj, *self.dpc_proj)):
                inp = torch.cat([values[:, g], observed[:, g].float()], dim=-1)
                tokens.append(proj(inp))
                token_masks.append(observed[:, g].any(dim=1))
        else:
            zero = tokens[0].new_zeros(bsz, tokens[0].shape[-1])
            false_m = torch.zeros(bsz, dtype=torch.bool, device=mask.device)
            for _ in range(len(CORE_PHYS_GROUPS) + len(DPC_SLICES)):
                tokens.append(zero)
                token_masks.append(false_m)

        x = torch.stack(tokens, dim=1)
        m = torch.stack(token_masks, dim=1)
        x = (x + self.group_embed.unsqueeze(0)) * m.unsqueeze(-1)
        if self.biophysics_v2:
            ph_tok, amphi_tok = self._biophysics_v2_tokens(clean_aa, batch)
            v2_x = torch.stack([ph_tok, amphi_tok], dim=1) + self.v2_group_embed.unsqueeze(0)
            v2_m = mask.any(dim=1, keepdim=True).expand(-1, 2)
            x = torch.cat([x, v2_x * v2_m.unsqueeze(-1)], dim=1)
            m = torch.cat([m, v2_m], dim=1)
        elif self.amphipathic_token:
            amphi_tok = self._amphipathic_token(clean_aa, mask).unsqueeze(1) + self.amphi_group_embed.unsqueeze(0)
            amphi_m = mask.any(dim=1, keepdim=True)
            x = torch.cat([x, amphi_tok * amphi_m.unsqueeze(-1)], dim=1)
            m = torch.cat([m, amphi_m], dim=1)
        if self.intrinsic_biophysics:
            prof_tok, per_tok = self._intrinsic_biophysics_tokens(clean_aa, mask)
            ib_x = torch.stack([prof_tok, per_tok], dim=1) + self.intrin_group_embed.unsqueeze(0)
            ib_m = mask.any(dim=1, keepdim=True).expand(-1, 2)
            x = torch.cat([x, ib_x * ib_m.unsqueeze(-1)], dim=1)
            m = torch.cat([m, ib_m], dim=1)
        for layer in self.layers:
            x = layer(x, m)
        return x, m


class PairBiasedSequenceBlock(nn.Module):
    """Depthwise multiscale local filtering + O(L^2) distance/separation-biased attention."""

    def __init__(self, dim, pair_dim, heads, dropout):
        super().__init__()
        self.norm_local = nn.LayerNorm(dim)
        self.convs = nn.ModuleList([nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim, bias=False)
                                    for k in (3, 7, 15)])
        self.mix_local = nn.Linear(3 * dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.res_norm = nn.LayerNorm(dim)
        self.left = nn.Linear(dim, pair_dim, bias=False)
        self.right = nn.Linear(dim, pair_dim, bias=False)
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.pair_bias = nn.Linear(pair_dim, heads, bias=False)
        self.geom_bias = nn.Linear(pair_dim, heads, bias=False)
        self.attn = Attention(dim, heads, dropout)
        self.ff = FeedForward(dim, 4, dropout)

    def forward(self, residues, mask, seq_pairs, geom_pairs, pair_quality):
        valid_res = mask.unsqueeze(-1)
        h = (self.norm_local(residues) * valid_res).transpose(1, 2)
        conv_outs = [F.gelu(conv(h)).transpose(1, 2) * valid_res for conv in self.convs]
        residues = (residues + self.dropout(self.mix_local(torch.cat(conv_outs, dim=-1)))) * valid_res

        valid_pair = mask[:, :, None] & mask[:, None, :]
        rn = self.res_norm(residues)
        pairs = (seq_pairs + self.left(rn)[:, :, None] * self.right(rn)[:, None, :]) * valid_pair.unsqueeze(-1)
        bias = (self.pair_bias(self.pair_norm(pairs))
                + self.geom_bias(geom_pairs.tanh()) * pair_quality.unsqueeze(-1))
        bias = bias.permute(0, 3, 1, 2)
        residues = self.ff(residues + self.attn(residues, residues, mask, mask, bias=bias), mask)
        return residues, pairs


def _sample_span_drop(mask, drop_prob, exact_rate=False):
    """Sample contiguous 1-3 residue span masks while guaranteeing >=1 surviving residue per peptide."""
    if drop_prob <= 0.0:
        return torch.zeros_like(mask)
    bsz, width = mask.shape
    seed_prob = (1.0 - (1.0 - min(drop_prob, 0.95)) ** (1.0 / 3.0)) if exact_rate else (drop_prob * 0.5)
    triggers = (torch.rand((bsz, width), device=mask.device) < seed_prob) & mask
    expanded = F.max_pool1d(triggers.float().unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) > 0
    drop = expanded & mask
    surviving = mask & ~drop
    all_dropped = mask.any(dim=1) & ~surviving.any(dim=1)
    if all_dropped.any():
        first_valid = mask.float().argmax(dim=1)
        drop[all_dropped, first_valid[all_dropped]] = False
    return drop


class GlobalBottleneckPath(nn.Module):
    """Global bottleneck + optional multi-resolution SetDecoder (zero O(L^3)) targeting low-homology transfer."""

    def __init__(self, input_dim, num_labels, vocab_size, statistics, peptide_input_dim=0,
                 dim=256, heads=8, pair_dim=32, seq_depth=2, prop_depth=2, latent_count=24,
                 latent_depth=4, decoder_depth=0, dropout=0.25, span_mask_prob=0.15,
                 clean_span_mask=False, biophysics_v2=False, use_bio_head=False, bio_statistics=None,
                 use_hier_tree=False, b_rich_readout=False, use_real_caps=False,
                 use_dual_queries=False, use_topo_bias=False, use_intrinsic_biophysics=False):
        super().__init__()
        if use_hier_tree and use_bio_head:
            raise ValueError("use_hier_tree and use_bio_head are mutually exclusive")
        self.span_mask_prob = span_mask_prob
        self.decoder_depth = decoder_depth
        self.use_bio_head = use_bio_head
        self.use_hier_tree = use_hier_tree
        self.b_rich_readout = b_rich_readout
        self.use_real_caps = use_real_caps
        self.use_dual_queries = use_dual_queries
        self.use_topo_bias = use_topo_bias
        self.plm_proj = nn.Linear(input_dim + peptide_input_dim, dim)
        self.aa_emb = nn.Embedding(21, dim, padding_idx=0)
        self.d_emb = nn.Embedding(2, dim)
        self.chem_emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.term_proj = nn.Linear(7, dim)
        self.input_gate = nn.Linear(2 * dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim)) if (decoder_depth > 0 or clean_span_mask) else None
        self.global_chem_layer = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.LayerNorm(dim))

        self.properties = InvariantPropertyEncoder(
            dim, heads, dropout, depth=prop_depth,
            biophysics_v2=biophysics_v2, amphipathic_token=(b_rich_readout and not biophysics_v2),
            intrinsic_biophysics=use_intrinsic_biophysics,
        )
        self.geom_node = nn.Sequential(nn.Linear(16, dim), nn.GELU(), nn.LayerNorm(dim))
        self.dssp_emb = nn.Embedding(10, dim)
        self.geom_global = nn.Sequential(nn.Linear(50, dim), nn.GELU(), nn.LayerNorm(dim))
        self.geom_mix = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.Tanh())

        self.pair_sep = nn.Linear(2, pair_dim)
        self.pair_geom = nn.Sequential(nn.Linear(22, pair_dim), nn.LayerNorm(pair_dim))
        if use_topo_bias:
            self.pair_topo = nn.Linear(3, pair_dim)
            nn.init.zeros_(self.pair_topo.weight)
            nn.init.zeros_(self.pair_topo.bias)
        else:
            self.pair_topo = None
        self.seq_blocks = nn.ModuleList([
            PairBiasedSequenceBlock(dim, pair_dim, heads, dropout) for _ in range(seq_depth)
        ])
        self.pyramid = MotifPyramid(dim, dropout)
        self.latents = nn.Parameter(torch.randn(latent_count, dim) * 0.02)
        self.latent_blocks = nn.ModuleList([
            LatentFusionBlock(dim, heads, dropout) for _ in range(latent_depth)
        ])

        self.label_queries = nn.Parameter(torch.randn(num_labels, dim) * 0.02)
        prior = torch.tensor(statistics["observed_prior"]).clamp(1e-4, 1.0 - 1e-4).logit()
        if decoder_depth > 0:
            self.decoder = nn.ModuleList([
                SetDecoderBlock(dim, heads, dropout, pair_dim) for _ in range(decoder_depth)
            ])
            self.latent_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_labels))
            with torch.no_grad():
                self.latent_head[-1].bias.copy_(prior)
        else:
            self.decoder = None
            self.read_latent = Attention(dim, heads, dropout)
            self.read_prop = Attention(dim, heads, dropout)
            if b_rich_readout:
                self.latent_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_labels))
                with torch.no_grad():
                    self.latent_head[-1].bias.copy_(prior)
                self.read_latent_norm = nn.LayerNorm(dim, elementwise_affine=False)
                self.read_prop_norm = nn.LayerNorm(dim, elementwise_affine=False)
                self.read_gate = nn.Linear(2 * dim, dim)
                self.read_ff = FeedForward(dim, 2, dropout)
            else:
                self.latent_head = None
        self.out_norm = nn.LayerNorm(dim)
        if use_bio_head:
            b_prior = torch.tensor((bio_statistics or statistics)["observed_prior"]).clamp(1e-4, 1.0 - 1e-4).logit()
            self.bio_head = BioGranularityResidualHead(dim, statistics["labels"], b_prior)
        else:
            self.bio_head = None
            self.label_weights = nn.Parameter(torch.randn(num_labels, dim) / math.sqrt(dim))
            self.label_bias = nn.Parameter(prior)
        if use_dual_queries:
            self.neg_label_queries = nn.Parameter(torch.randn(num_labels, dim) * 0.02)
            self.neg_label_weights = nn.Parameter(torch.randn(num_labels, dim) / math.sqrt(dim))
            self.neg_label_bias = nn.Parameter(torch.zeros(num_labels))
            self.neg_scale = nn.Parameter(torch.zeros(num_labels))
        else:
            self.neg_label_queries = None
            self.neg_label_weights = None
            self.neg_label_bias = None
            self.neg_scale = None
        self.hier_tree = None
        self.hier_info = None
        if use_hier_tree:
            hierarchy = discover_label_hierarchy(statistics["labels"], statistics)
            self.hier_info = {
                "schema": hierarchy["schema"],
                "families": len(hierarchy["families"]),
                "am_root": hierarchy["am_root"] is not None,
            }
            if hierarchy["families"]:
                self.hier_tree = HybridTreeHead(dim, hierarchy, dropout=dropout)

    def _pair_inputs(self, batch, structural, reliability):
        mask = batch["mask"]
        bsz, width = mask.shape
        pos = torch.arange(width, device=mask.device, dtype=torch.float32)
        sep = (pos[:, None] - pos[None, :]) / 74.0
        valid = mask[:, :, None] & mask[:, None, :]
        seq_pairs = self.pair_sep(torch.stack([sep, sep.abs()], dim=-1)).unsqueeze(0) * valid.unsqueeze(-1)
        if self.pair_topo is not None:
            aa = batch["aa"]
            eye = torch.eye(width, dtype=torch.bool, device=mask.device).unsqueeze(0)
            cyc = seq_pairs.new_zeros((bsz, width, width))
            mods = batch.get("real_mod_flags")
            if mods is not None:
                has_cyc = mods[:, 2].bool()
                last = (mask.sum(dim=1) - 1).clamp_min(0)
                ok = has_cyc & (last > 0)
                if ok.any():
                    idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
                    cyc[idx, 0, last[idx]] = 1.0
                    cyc[idx, last[idx], 0] = 1.0
            is_cys = (aa == 2) & mask
            cys_pair = (is_cys[:, :, None] & is_cys[:, None, :] & ((pos[:, None] - pos[None, :]).abs() >= 2.0).unsqueeze(0)).float()
            res_chem = batch.get("residue_chem")
            if res_chem is not None:
                has_rc = (res_chem > 0) & mask
                rc_pair = (has_rc[:, :, None] & has_rc[:, None, :] & ~eye).float()
            else:
                rc_pair = seq_pairs.new_zeros((bsz, width, width))
            topo = torch.stack([cyc, cys_pair, rc_pair], dim=-1)
            seq_pairs = seq_pairs + self.pair_topo(topo) * valid.unsqueeze(-1)

        observed = structural[:, :, None] & structural[:, None, :]
        observed = observed & ~torch.eye(width, dtype=torch.bool, device=mask.device).unsqueeze(0)
        if observed.any():
            coords = batch["coords"].float().masked_fill(~structural.unsqueeze(-1), 0.0)
            with torch.autocast(device_type=coords.device.type, enabled=False):
                distance = batch.get("_shared_distances")
                if distance is None:
                    distance = torch.cdist(coords, coords)
                centers = torch.linspace(0, 30, 16, device=coords.device)
                rbf = torch.exp(-((distance.unsqueeze(-1) - centers) / 2.0).square())
            kind = batch["edge_type"].masked_fill(~observed, 0)
            known = batch["confidence_known"] & structural
            conf = batch["geometry"][..., 9].masked_fill(~known, 0.0).clamp(0.0, 1.0)
            g_feat = torch.cat([
                rbf, F.one_hot(kind, 3).float(), observed.unsqueeze(-1).float(),
                (known[:, :, None] & known[:, None, :]).unsqueeze(-1).float(),
                (conf[:, :, None] * conf[:, None, :]).unsqueeze(-1),
            ], dim=-1)
            geom_pairs = self.pair_geom(g_feat) * observed.unsqueeze(-1)
            pair_quality = reliability[:, :, None] * reliability[:, None, :] * observed
        else:
            geom_pairs = seq_pairs.new_zeros((bsz, width, width, seq_pairs.shape[-1]))
            pair_quality = seq_pairs.new_zeros((bsz, width, width))
        return seq_pairs, geom_pairs, pair_quality

    def forward(self, batch):
        mask = batch["mask"]
        bsz, width = mask.shape
        clean_aa = batch["aa"]
        d_tok = batch.get("d", torch.zeros_like(clean_aa))
        res_chem = batch.get("residue_chem", torch.zeros_like(clean_aa))
        chem = batch.get("chemical", clean_aa.new_zeros((bsz, 1)))
        plm_source = batch.get("_path_b_plm", batch["_shared_dual_esm"])

        term_feats = batch.get("_shared_terminal_features")
        if term_feats is None or bool(batch.get("_shared_terminal_is_real", False)) != self.use_real_caps:
            term_feats = dual_terminal_features(batch, use_real_caps=self.use_real_caps)

        if self.mask_token is not None:
            # Stage 3: clean unscaled fusion followed by learnable [MASK] replacement (zero train/eval norm shift).
            plm = self.plm_proj(plm_source)
            annotated = (self.aa_emb(clean_aa) + self.d_emb(d_tok)
                         + self.chem_emb(res_chem) + self.term_proj(term_feats))
            residues = plm + torch.sigmoid(self.input_gate(torch.cat([plm, annotated], dim=-1))) * annotated
            if self.training and self.span_mask_prob > 0.0:
                drop = _sample_span_drop(mask, self.span_mask_prob, exact_rate=True)
                residues = torch.where(drop.unsqueeze(-1), self.mask_token.to(residues.dtype), residues)
            residues = residues * mask.unsqueeze(-1)
        else:
            # Legacy Stage 2/2b checkpoint compatibility path.
            aa = clean_aa
            dual_esm = plm_source
            if self.training and self.span_mask_prob > 0.0:
                drop = _sample_span_drop(mask, self.span_mask_prob, exact_rate=False)
                keep_scale = (~drop).unsqueeze(-1).float() / max(1.0 - self.span_mask_prob, 1e-4)
                aa = aa.masked_fill(drop, 0)
                d_tok = d_tok.masked_fill(drop, 0)
                res_chem = res_chem.masked_fill(drop, 0)
                dual_esm = dual_esm * keep_scale * mask.unsqueeze(-1).float()
            plm = self.plm_proj(dual_esm)
            annotated = (self.aa_emb(aa) + self.d_emb(d_tok)
                         + self.chem_emb(res_chem) + self.term_proj(term_feats))
            residues = (plm + torch.sigmoid(self.input_gate(torch.cat([plm, annotated], dim=-1))) * annotated) * mask.unsqueeze(-1)

        global_chem = masked_mean(self.chem_emb(chem), chem != 0)
        seq_global = self.global_chem_layer(torch.cat([masked_mean(residues, mask), global_chem], dim=-1))

        prop_tokens, prop_mask = self.properties(batch, clean_aa)

        has_struct = "struct_mask" in batch and "geometry" in batch and "coords" in batch
        if has_struct:
            structural = batch["struct_mask"] & mask
            known = batch["confidence_known"] & structural
            reliability = torch.where(known, 0.3 + 0.7 * batch["geometry"][..., 9].clamp(0.0, 1.0), 1.0) * structural
            geometry = (self.geom_node(batch["geometry"].masked_fill(~structural.unsqueeze(-1), 0.0))
                        + self.dssp_emb(batch["dssp"].masked_fill(~structural, 9))) * structural.unsqueeze(-1)
        else:
            structural = torch.zeros_like(mask)
            reliability = mask.new_zeros((bsz, width), dtype=residues.dtype)
            geometry = residues.new_zeros((bsz, width, residues.shape[-1]))

        residues = residues + self.geom_mix(torch.cat([residues, geometry], dim=-1)) * geometry * reliability.unsqueeze(-1)
        seq_pairs, geom_pairs, pair_quality = self._pair_inputs(batch, structural, reliability)
        for block in self.seq_blocks:
            residues, seq_pairs = block(residues, mask, seq_pairs, geom_pairs, pair_quality)

        motifs, motif_mask, motif_weights = self.pyramid(residues, mask)
        present_seq = mask.any(dim=1, keepdim=True)
        motifs = torch.cat([motifs, seq_global.unsqueeze(1)], dim=1)
        motif_mask = torch.cat([motif_mask, present_seq], dim=1)
        motif_weights = torch.cat([motif_weights, present_seq.float()], dim=1)

        struct_present = structural.any(dim=1, keepdim=True)
        if has_struct and "struct_global" in batch and "struct_global_mask" in batch:
            g_mask = batch["struct_global_mask"] & struct_present
            g_struct = self.geom_global(torch.cat([batch["struct_global"].masked_fill(~g_mask, 0.0), g_mask.float()], dim=-1))
            g_struct = g_struct + (geometry * reliability.unsqueeze(-1)).sum(dim=1) / reliability.sum(dim=1, keepdim=True).clamp_min(1e-4)
        else:
            g_struct = residues.new_zeros((bsz, residues.shape[-1]))
        geom_mem = torch.cat([geometry, (g_struct.unsqueeze(1) * struct_present.unsqueeze(-1))], dim=1)
        geom_mask = torch.cat([structural, struct_present], dim=1)
        mean_rel = (reliability * structural).sum(dim=1, keepdim=True) / structural.sum(dim=1, keepdim=True).clamp_min(1.0)
        geom_rel = torch.cat([reliability, mean_rel], dim=1)

        memories = (motifs, prop_tokens, geom_mem)
        masks = (motif_mask, prop_mask, geom_mask)
        latent = self.latents.unsqueeze(0).expand(bsz, -1, -1)
        latent_mask = torch.ones((bsz, latent.shape[1]), dtype=torch.bool, device=mask.device)
        for block in self.latent_blocks:
            latent = block(latent, latent_mask, memories, masks, geom_rel, motif_weights)

        latent_vec = latent.mean(dim=1)
        queries = self.label_queries.unsqueeze(0).expand(bsz, -1, -1)
        q_mask = torch.ones((bsz, queries.shape[1]), dtype=torch.bool, device=mask.device)
        if self.decoder is not None:
            for dec in self.decoder:
                queries, _ = dec(
                    queries, q_mask, latent, latent_mask, memories, masks, geom_rel,
                    residues, seq_pairs, mask, geom_pairs, pair_quality, motif_weights,
                    label_context=False, pair_readout=False, fine_evidence=True, pair_interactions=False,
                )
            pooled = self.out_norm(queries)
            if self.bio_head is not None:
                bio_out = self.bio_head(pooled)
                return {
                    "logits": bio_out["obs_logits"],
                    "bio_logits": bio_out["bio_logits"],
                    "latent_logits": self.latent_head(latent_vec),
                    "latent_vec": latent_vec,
                }
            logits = (pooled * self.label_weights.unsqueeze(0)).sum(dim=-1) + self.label_bias
            if self.neg_label_queries is not None:
                neg_q = self.neg_label_queries.unsqueeze(0).expand(bsz, -1, -1)
                for dec in self.decoder:
                    neg_q, _ = dec(
                        neg_q, q_mask, latent, latent_mask, memories, masks, geom_rel,
                        residues, seq_pairs, mask, geom_pairs, pair_quality, motif_weights,
                        label_context=False, pair_readout=False, fine_evidence=True, pair_interactions=False,
                    )
                neg_pooled = self.out_norm(neg_q)
                neg_logits = (neg_pooled * self.neg_label_weights.unsqueeze(0)).sum(dim=-1) + self.neg_label_bias
                logits = logits - self.neg_scale.unsqueeze(0) * F.softplus(neg_logits)
            out = {"logits": logits, "latent_logits": self.latent_head(latent_vec), "latent_vec": latent_vec}
            if self.hier_tree is not None:
                logits, hier_outputs = self.hier_tree(pooled, latent_vec, logits)
                out["logits"] = logits
                out["hier_outputs"] = hier_outputs
            return out

        ev_lat = self.read_latent(queries, latent, q_mask, latent_mask)
        ev_prop = self.read_prop(queries, prop_tokens, q_mask, prop_mask)
        if self.b_rich_readout:
            ev_lat_n = self.read_latent_norm(ev_lat)
            ev_prop_n = self.read_prop_norm(ev_prop)
            gate = torch.sigmoid(self.read_gate(torch.cat([ev_lat_n, ev_prop_n], dim=-1)))
            pooled = self.out_norm(self.read_ff(queries + gate * ev_lat_n + (1.0 - gate) * ev_prop_n, q_mask))
        else:
            pooled = self.out_norm(queries + ev_lat + ev_prop)
        if self.bio_head is not None:
            bio_out = self.bio_head(pooled)
            out = {"logits": bio_out["obs_logits"], "bio_logits": bio_out["bio_logits"], "latent_vec": latent_vec}
            if self.latent_head is not None:
                out["latent_logits"] = self.latent_head(latent_vec)
            return out
        logits = (pooled * self.label_weights.unsqueeze(0)).sum(dim=-1) + self.label_bias
        if self.neg_label_queries is not None:
            neg_q = self.neg_label_queries.unsqueeze(0).expand(bsz, -1, -1)
            neg_lat = self.read_latent(neg_q, latent, q_mask, latent_mask)
            neg_prop = self.read_prop(neg_q, prop_tokens, q_mask, prop_mask)
            if self.b_rich_readout:
                nl_n = self.read_latent_norm(neg_lat)
                np_n = self.read_prop_norm(neg_prop)
                ng = torch.sigmoid(self.read_gate(torch.cat([nl_n, np_n], dim=-1)))
                neg_pooled = self.out_norm(self.read_ff(neg_q + ng * nl_n + (1.0 - ng) * np_n, q_mask))
            else:
                neg_pooled = self.out_norm(neg_q + neg_lat + neg_prop)
            neg_logits = (neg_pooled * self.neg_label_weights.unsqueeze(0)).sum(dim=-1) + self.neg_label_bias
            logits = logits - self.neg_scale.unsqueeze(0) * F.softplus(neg_logits)
        out = {"logits": logits, "latent_vec": latent_vec}
        if self.latent_head is not None:
            out["latent_logits"] = self.latent_head(latent_vec)
        if self.hier_tree is not None:
            logits, hier_outputs = self.hier_tree(pooled, latent_vec, logits)
            out["logits"] = logits
            out["hier_outputs"] = hier_outputs
        return out


class PureAA34Path(nn.Module):
    """Pure sequence AA34+terminal anchor (~2.0M, zero ESM, zero chemistry, zero structure)."""

    def __init__(self, num_labels, statistics, cnn_channels=128, dropout=0.2,
                 compact=False, chirality_only=False, use_real_caps=False):
        super().__init__()
        self.cnn = MotifCNN(
            1, cnn_channels, dropout, chemical_evidence=False, terminal_features=True,
            compact=compact, chirality_only=chirality_only, use_real_caps=use_real_caps,
        )
        self.classifier = motif_classifier(self.cnn.output_channels, num_labels, dropout)
        prior = torch.tensor(statistics["observed_prior"]).clamp(1e-4, 1.0 - 1e-4).logit()
        with torch.no_grad():
            self.classifier[-1].bias.copy_(prior)

    def forward(self, batch):
        _, pooled = self.cnn(batch)
        return {"logits": self.classifier(pooled)}


class StereoCapGate(nn.Module):
    """Zero-initialized explicit D-AA & experimental modification residual modulation on logits."""

    def __init__(self, num_labels, hidden=32, in_dim=6, context_dim=0):
        super().__init__()
        self.context_dim = context_dim
        if context_dim > 0:
            self.ctx_proj = nn.Sequential(nn.LayerNorm(context_dim), nn.Linear(context_dim, hidden))
            self.mod_gate = nn.Sequential(nn.Linear(in_dim, hidden), nn.Sigmoid())
            self.net = nn.Sequential(
                nn.Linear(in_dim + hidden, hidden * 2),
                nn.GELU(),
                nn.Linear(hidden * 2, num_labels),
            )
        else:
            self.ctx_proj = None
            self.mod_gate = None
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, num_labels),
            )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, context=None):
        if self.context_dim > 0:
            any_mod = (features.abs().sum(dim=-1, keepdim=True) > 0).float()
            ctx_mod = self.ctx_proj(context) * self.mod_gate(features)
            return self.net(torch.cat([features, ctx_mod], dim=-1)) * any_mod
        return self.net(features)


def extract_stereo_cap_features(batch, use_real_caps=False):
    """Extract deterministic stereochemical & terminal/PTM modification vector (6D legacy or 8D experimental)."""
    mask = batch["mask"]
    bsz = mask.shape[0]
    valid_len = mask.sum(dim=1).clamp_min(1).float()
    d = batch.get("d")
    if d is not None:
        d_valid = (d > 0) & mask
        has_d = d_valid.any(dim=1).float()
        d_frac = d_valid.sum(dim=1).float() / valid_len
        n_has_d = d_valid[:, 0].float()
        last_idx = (mask.sum(dim=1) - 1).clamp_min(0)
        c_has_d = d_valid.gather(1, last_idx.unsqueeze(1)).squeeze(1).float()
    else:
        zeros = mask.new_zeros((bsz,), dtype=torch.float32)
        has_d = d_frac = n_has_d = c_has_d = zeros
    if use_real_caps:
        mods = batch.get("real_mod_flags")
        if mods is not None:
            mods_f = mods.float()
            real_n_ac, real_c_am, has_cyclic, has_other = mods_f[:, 0], mods_f[:, 1], mods_f[:, 2], mods_f[:, 3]
        else:
            zeros = mask.new_zeros((bsz,), dtype=torch.float32)
            real_n_ac = real_c_am = has_cyclic = has_other = zeros
        return torch.stack([has_d, d_frac, n_has_d, c_has_d, real_n_ac, real_c_am, has_cyclic, has_other], dim=-1)
    caps = batch.get("terminal_caps")
    if caps is not None:
        n_ac = caps[:, 0].float()
        c_am = caps[:, 1].float()
    else:
        n_ac = c_am = mask.new_zeros((bsz,), dtype=torch.float32)
    return torch.stack([has_d, d_frac, n_has_d, c_has_d, n_ac, c_am], dim=-1)


def pu_safe_kd_loss(logits, targets, teacher_probs, max_unlabeled_soft=0.85, cell_weights=None):
    """Guide unlabeled positions (y == 0) using calibrated multi-teacher consensus without diluting y == 1."""
    unlabeled = (targets < 0.5).float()
    if cell_weights is not None:
        unlabeled = unlabeled * cell_weights.float()
    q_soft = teacher_probs.float().clamp(1e-4, float(max_unlabeled_soft))
    bce = F.binary_cross_entropy_with_logits(logits.float(), q_soft, reduction="none")
    return (bce * unlabeled).sum() / unlabeled.sum().clamp_min(1.0)


def cluster_masked_mulsupcon_loss(z, targets, cluster_ids=None, temp=0.15):
    """Cross-cluster Jaccard-weighted multi-label supervised contrastive loss on normalized embeddings."""
    z = F.normalize(z.float(), dim=-1)
    bsz = z.shape[0]
    if bsz < 2:
        return z.sum() * 0.0
    y = (targets.float() > 0.5).float()
    inter = y @ y.t()
    sums = y.sum(dim=1, keepdim=True)
    union = (sums + sums.t() - inter).clamp_min(1.0)
    w = inter / union
    eye = torch.eye(bsz, dtype=torch.bool, device=z.device)
    valid = ~eye
    if cluster_ids is not None:
        cid = cluster_ids.to(z.device)
        valid = valid & (cid[:, None] != cid[None, :])
    w = w * valid.float()
    row_has_pos = w.sum(dim=1) > 1e-6
    if not row_has_pos.any():
        return z.sum() * 0.0
    sim = (z @ z.t()) / float(temp)
    sim = sim.masked_fill(~valid, -1e4)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    loss_per_row = -(w * log_prob).sum(dim=1) / w.sum(dim=1).clamp_min(1e-6)
    return loss_per_row[row_has_pos].mean()


class DualPathMFP(nn.Module):
    """Gradient-decoupled local anchor (Path A) + global/heterogeneous bottleneck (Path B) + optional Path C."""

    def __init__(self, input_dim, num_labels, vocab_size, statistics, peptide_input_dim=0,
                 orth_input_dim=0, dim=256, heads=8, dropout=0.2, cnn_channels=128, pair_dim=32,
                 b_seq_depth=2, b_prop_depth=2, b_latent_count=24, b_latent_depth=4,
                 b_decoder_depth=0, b_dropout=0.25, span_mask_prob=0.15, use_aa34_path=False,
                 full_branch_rdrop=False, fusion_weights=(0.4, 0.4, 0.2),
                 clean_span_mask=False, b_use_peptide_esm=True,
                 biophysics_v2=False, use_bio_head=False, bio_statistics=None,
                 use_stereo_gate=False, use_lupi_distill=False,
                 lupi_prost_dim=256, lupi_prot_dim=256, esm_tail=None, use_hier_tree=False,
                 compact_branches=False, real_stereo_caps=False, b_rich_readout=False,
                 placeholder_chem_ids=None, stereo_caps_scope="all",
                 stereo_gate_context=True, drop_chem_placeholders=True,
                 use_dual_queries=False, use_topo_bias=False, use_mulsupcon=False,
                 use_intrinsic_biophysics=False):
        super().__init__()
        if stereo_caps_scope not in ("all", "ac"):
            raise ValueError(f"Unsupported stereo_caps_scope '{stereo_caps_scope}'; expected 'all' or 'ac'")
        self.statistics = statistics
        self.bio_statistics = bio_statistics
        self.input_dim = input_dim
        self.peptide_input_dim = peptide_input_dim
        self.orth_input_dim = orth_input_dim
        self.use_aa34_path = use_aa34_path
        self.full_branch_rdrop = full_branch_rdrop
        self.fusion_weights = tuple(fusion_weights)
        self.b_use_peptide_esm = b_use_peptide_esm
        self.use_bio_head = use_bio_head
        self.compact_branches = compact_branches
        self.real_stereo_caps = real_stereo_caps
        self.stereo_caps_scope = stereo_caps_scope
        self.stereo_gate_context = stereo_gate_context
        self.drop_chem_placeholders = drop_chem_placeholders
        real_b = bool(real_stereo_caps and stereo_caps_scope == "all")
        self.real_stereo_caps_b = real_b
        self.b_rich_readout = b_rich_readout
        self.placeholder_chem_ids = tuple(int(x) for x in (placeholder_chem_ids or ()))
        self.path_a = TheraSet(
            input_dim=input_dim, num_labels=num_labels, vocab_size=vocab_size, statistics=statistics,
            dim=dim, heads=heads, dropout=dropout, cnn_channels=cnn_channels,
            context_depth=1, property_depth=1, pair_dim=pair_dim, decoder_depth=2,
            peptide_input_dim=peptide_input_dim, label_context=False, prototype_readout=False,
            terminal_features=True, compact=compact_branches, use_real_caps=real_stereo_caps,
        )
        self.path_a_gran = BioGranularityAdapter(dim, statistics["labels"]) if use_bio_head else None
        b_in_dim = orth_input_dim if orth_input_dim > 0 else input_dim
        b_pep_dim = peptide_input_dim if (b_use_peptide_esm or orth_input_dim <= 0) else 0
        self.path_b = GlobalBottleneckPath(
            input_dim=b_in_dim, num_labels=num_labels, vocab_size=vocab_size, statistics=statistics,
            peptide_input_dim=b_pep_dim, dim=dim, heads=heads, pair_dim=pair_dim,
            seq_depth=b_seq_depth, prop_depth=b_prop_depth, latent_count=b_latent_count,
            latent_depth=b_latent_depth, decoder_depth=b_decoder_depth,
            dropout=b_dropout, span_mask_prob=span_mask_prob,
            clean_span_mask=clean_span_mask,
            biophysics_v2=biophysics_v2, use_bio_head=use_bio_head, bio_statistics=bio_statistics,
            use_hier_tree=use_hier_tree, b_rich_readout=b_rich_readout, use_real_caps=real_b,
            use_dual_queries=use_dual_queries, use_topo_bias=use_topo_bias,
            use_intrinsic_biophysics=use_intrinsic_biophysics,
        )
        self.path_c = (
            PureAA34Path(
                num_labels, statistics, cnn_channels=cnn_channels, dropout=dropout,
                compact=compact_branches, chirality_only=real_stereo_caps, use_real_caps=real_stereo_caps,
            )
            if use_aa34_path else None
        )
        stereo_in_a = 8 if real_stereo_caps else 6
        stereo_ctx_a = dim if (real_stereo_caps and stereo_gate_context) else 0
        stereo_in_b = 8 if real_b else 6
        stereo_ctx_b = dim if (real_b and stereo_gate_context) else 0
        self.stereo_gate_a = StereoCapGate(num_labels, in_dim=stereo_in_a, context_dim=stereo_ctx_a) if use_stereo_gate else None
        self.stereo_gate_b = StereoCapGate(num_labels, in_dim=stereo_in_b, context_dim=stereo_ctx_b) if use_stereo_gate else None
        self.use_lupi_distill = use_lupi_distill
        self.kd_prost_proj = nn.Linear(dim, lupi_prost_dim) if (use_lupi_distill and lupi_prost_dim > 0) else None
        self.kd_prot_proj = nn.Linear(dim, lupi_prot_dim) if (use_lupi_distill and lupi_prot_dim > 0) else None
        self.b_supcon_proj = (
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 128))
            if use_mulsupcon else None
        )
        self.esm_tail = None
        if esm_tail is not None:
            from ..esm_tail import DualAdapterESMTail
            self.esm_tail = DualAdapterESMTail(**esm_tail)

    def branch_parameter_groups(self):
        group_a = list(self.path_a.parameters())
        if self.path_a_gran is not None:
            group_a.extend(self.path_a_gran.parameters())
        if self.stereo_gate_a is not None:
            group_a.extend(self.stereo_gate_a.parameters())
        if self.esm_tail is not None:
            group_a.extend(self.esm_tail.adapter_parameters("a"))
        group_b = list(self.path_b.parameters())
        if self.stereo_gate_b is not None:
            group_b.extend(self.stereo_gate_b.parameters())
        if self.kd_prost_proj is not None:
            group_b.extend(self.kd_prost_proj.parameters())
        if self.kd_prot_proj is not None:
            group_b.extend(self.kd_prot_proj.parameters())
        if self.b_supcon_proj is not None:
            group_b.extend(self.b_supcon_proj.parameters())
        if self.esm_tail is not None:
            group_b.extend(self.esm_tail.adapter_parameters("b"))
        groups = [group_a, group_b]
        if self.path_c is not None:
            groups.append(list(self.path_c.parameters()))
        return groups

    def _prepare_shared(self, batch):
        shared = dict(batch)
        if self.real_stereo_caps and self.drop_chem_placeholders and self.placeholder_chem_ids and "chemical" in shared:
            chem = shared["chemical"]
            drop_ph = torch.zeros_like(chem, dtype=torch.bool)
            for pid in self.placeholder_chem_ids:
                drop_ph |= (chem == pid)
            if drop_ph.any():
                shared["chemical"] = chem.masked_fill(drop_ph, 0)
        shared["_shared_terminal_features"] = dual_terminal_features(shared, use_real_caps=self.real_stereo_caps)
        shared["_shared_terminal_is_real"] = self.real_stereo_caps
        mask = batch["mask"].unsqueeze(-1)
        esm = F.layer_norm(batch["esm"].masked_fill(~mask, 0.0), (self.input_dim,))
        pep = None
        if self.peptide_input_dim and "esm_peptide" in batch:
            pep = F.layer_norm(batch["esm_peptide"].masked_fill(~mask, 0.0), (self.peptide_input_dim,))
            dual = torch.cat([esm, pep], dim=-1)
        else:
            dual = esm
        shared["_shared_dual_esm"] = dual.masked_fill(~mask, 0.0)
        if self.orth_input_dim > 0:
            if "esm_orth" not in batch:
                raise ValueError("DualPathMFP configured with orth_input_dim requires 'esm_orth' in batch")
            orth = F.layer_norm(batch["esm_orth"].masked_fill(~mask, 0.0), (self.orth_input_dim,))
            b_plm = torch.cat([orth, pep], dim=-1) if (pep is not None and self.b_use_peptide_esm) else orth
            shared["_path_b_plm"] = b_plm.masked_fill(~mask, 0.0)
        else:
            shared["_path_b_plm"] = shared["_shared_dual_esm"]
        if "struct_mask" in batch and "coords" in batch:
            structural = batch["struct_mask"] & batch["mask"]
            if structural.any():
                coords = batch["coords"].float().masked_fill(~structural.unsqueeze(-1), 0.0)
                with torch.autocast(device_type=coords.device.type, enabled=False):
                    shared["_shared_distances"] = torch.cdist(coords, coords)
        return shared

    def forward(self, batch, loss_settings=None):
        if loss_settings is not None:
            return self.compute_loss(batch, loss_settings, return_output=True)
        if self.esm_tail is not None:
            shared_a = self._prepare_shared({**batch, "esm": self.esm_tail.forward_branch(batch, "a")})
            shared_b = self._prepare_shared({**batch, "esm": self.esm_tail.forward_branch(batch, "b")})
            shared = shared_a
        else:
            shared = self._prepare_shared(batch)
            shared_a = shared_b = shared
        need_a_states = self.use_bio_head or (
            self.stereo_gate_a is not None and self.real_stereo_caps and self.stereo_gate_context
        )
        out_a = self.path_a(shared_a, return_states=need_a_states)
        out_b = self.path_b(shared_b)
        if self.path_a_gran is not None:
            logits_a = self.path_a_gran(out_a["evidence_state"], out_a["global_state"], out_a["logits"])
        else:
            logits_a = out_a["logits"]
        logits_b = out_b["logits"]
        if self.stereo_gate_a is not None:
            feat_a = extract_stereo_cap_features(shared, use_real_caps=self.real_stereo_caps)
            if self.real_stereo_caps and self.stereo_gate_context:
                logits_a = logits_a + self.stereo_gate_a(feat_a, out_a["global_state"])
            else:
                logits_a = logits_a + self.stereo_gate_a(feat_a)
            feat_b = (
                feat_a if self.real_stereo_caps_b == self.real_stereo_caps
                else extract_stereo_cap_features(shared, use_real_caps=self.real_stereo_caps_b)
            )
            if self.real_stereo_caps_b and self.stereo_gate_context:
                logits_b = logits_b + self.stereo_gate_b(feat_b, out_b["latent_vec"])
            else:
                logits_b = logits_b + self.stereo_gate_b(feat_b)
        out = {
            "path_a_logits": logits_a,
            "path_b_logits": logits_b,
            "path_a_direct": out_a["direct"],
            "path_a_evidence": out_a["evidence_logits"],
            "path_b_latent_vec": out_b["latent_vec"],
        }
        if self.use_bio_head:
            out["path_a_bio_logits"] = out_a["logits"]
            out["path_b_bio_logits"] = out_b["bio_logits"]
        if "latent_logits" in out_b:
            out["path_b_latent"] = out_b["latent_logits"]
        if "hier_outputs" in out_b:
            out["path_b_hier"] = out_b["hier_outputs"]
        if self.path_c is not None:
            logits_c = self.path_c(shared)["logits"]
            wa, wb, wc = self.fusion_weights
            # Detach fused output so any external loss on output["logits"] cannot leak across branches.
            fused = wa * logits_a.detach() + wb * logits_b.detach() + wc * logits_c.detach()
            out["path_c_logits"] = logits_c
        else:
            fused = 0.5 * (logits_a.detach() + logits_b.detach())
        out["logits"] = fused
        return out

    def _branch_terms(self, output, targets, settings, batch=None):
        weak_a = settings.get("unlabeled_weight", 0.3)
        weak_b = settings.get("b_unlabeled_weight", weak_a)
        unknown_aware = bool(settings.get("unknown_aware_pu", False))
        unknown_scale = float(settings.get("unknown_child_scale", 0.25))
        pos_mult = batch.get("positive_multiplier") if (batch is not None and self.training) else None
        has_bio = (
            self.use_bio_head
            and batch is not None
            and "y_bio" in batch
            and "m_obs" in batch
        )
        bio_stats = self.bio_statistics or self.statistics
        bio_target = batch["y_bio"] if has_bio else targets
        bio_mask = batch["m_obs"] if has_bio else None

        terms = {
            "path_a_cls": observed_label_loss(output["path_a_logits"], targets, self.statistics, weak_a,
                                              positive_multiplier=pos_mult,
                                              unknown_aware=unknown_aware, unknown_child_scale=unknown_scale),
            "direct": observed_label_loss(output["path_a_direct"], bio_target,
                                          bio_stats if has_bio else self.statistics, weak_a,
                                          mask=bio_mask, positive_multiplier=pos_mult,
                                          unknown_aware=unknown_aware and not has_bio,
                                          unknown_child_scale=unknown_scale),
            "evidence": observed_label_loss(output["path_a_evidence"], bio_target,
                                            bio_stats if has_bio else self.statistics, weak_a,
                                            mask=bio_mask, positive_multiplier=pos_mult,
                                            unknown_aware=unknown_aware and not has_bio,
                                            unknown_child_scale=unknown_scale),
            "path_b_cls": observed_label_loss(output["path_b_logits"], targets, self.statistics, weak_b,
                                              positive_multiplier=pos_mult,
                                              unknown_aware=unknown_aware, unknown_child_scale=unknown_scale),
        }
        if has_bio:
            terms["path_a_bio"] = fine39_bio_supervision_loss(
                output["path_a_bio_logits"], bio_target, bio_mask, bio_stats, weak_a, positive_multiplier=pos_mult,
            )
            terms["path_b_bio"] = fine39_bio_supervision_loss(
                output["path_b_bio_logits"], bio_target, bio_mask, bio_stats, weak_b, positive_multiplier=pos_mult,
            )
        if "path_b_latent" in output:
            terms["b_latent"] = observed_label_loss(
                output["path_b_latent"], bio_target, bio_stats if has_bio else self.statistics,
                weak_b, mask=bio_mask, positive_multiplier=pos_mult,
                unknown_aware=unknown_aware and not has_bio, unknown_child_scale=unknown_scale,
            )
        if "path_c_logits" in output:
            terms["path_c_cls"] = observed_label_loss(output["path_c_logits"], targets, self.statistics, weak_a,
                                                      positive_multiplier=pos_mult,
                                                      unknown_aware=unknown_aware, unknown_child_scale=unknown_scale)
        if settings.get("sym_rank", 0.0) > 0.0:
            terms["sym_rank"] = symmetric_pu_ranking_loss(
                output["path_b_logits"], targets, self.statistics,
                top_k=settings.get("sym_rank_topk", 3),
                pos_margin=settings.get("sym_rank_pos_margin", 0.5),
                neg_margin=settings.get("sym_rank_neg_margin", -0.5),
                gamma=settings.get("sym_rank_gamma", 2.0),
                cooccur_beta=settings.get("sym_rank_beta", 1.0),
                unknown_aware=unknown_aware,
            )
        if self.training and self.use_lupi_distill and batch is not None:
            feat_terms = []
            if "teacher_latent_prost" in batch and self.kd_prost_proj is not None:
                zs = F.normalize(self.kd_prost_proj(output["path_b_latent_vec"].float()), dim=-1)
                zt = F.normalize(batch["teacher_latent_prost"].float(), dim=-1)
                feat_terms.append((1.0 - (zs * zt).sum(dim=-1)).mean())
            if "teacher_latent_prot" in batch and self.kd_prot_proj is not None:
                zs = F.normalize(self.kd_prot_proj(output["path_b_latent_vec"].float()), dim=-1)
                zt = F.normalize(batch["teacher_latent_prot"].float(), dim=-1)
                feat_terms.append((1.0 - (zs * zt).sum(dim=-1)).mean())
            if feat_terms:
                terms["lupi_feat"] = sum(feat_terms) / len(feat_terms)
            if "teacher_probs" in batch:
                max_soft = settings.get("lupi_max_unlabeled_soft", 0.85)
                kd_weights = (
                    torch.where(unknown_unmeasured_mask(targets, self.statistics), unknown_scale, 1.0)
                    if unknown_aware else None
                )
                terms["lupi_kd_a"] = pu_safe_kd_loss(
                    output["path_a_logits"], targets, batch["teacher_probs"], max_soft, cell_weights=kd_weights,
                )
                terms["lupi_kd_b"] = pu_safe_kd_loss(
                    output["path_b_logits"], targets, batch["teacher_probs"], max_soft, cell_weights=kd_weights,
                )
        if self.path_b.hier_tree is not None and "path_b_hier" in output:
            terms["hier_tree"] = self.path_b.hier_tree.compute_loss(output["path_b_hier"], targets)
        if self.training and self.b_supcon_proj is not None and settings.get("mulsupcon", 0.0) > 0.0:
            z_b = self.b_supcon_proj(output["path_b_latent_vec"])
            cids = batch.get("cluster_id") if batch is not None else None
            terms["mulsupcon"] = cluster_masked_mulsupcon_loss(
                z_b, targets, cluster_ids=cids, temp=settings.get("mulsupcon_temp", 0.15),
            )
        return terms

    def compute_loss(self, batch, settings, return_output=False):
        has_modalities = "struct_mask" in batch and "phys_mask" in batch
        view_a = training_views(batch, settings.get("modality_dropout", 0.1), 0.0)[0] if (self.training and has_modalities) else batch
        output = self(view_a)
        terms = self._branch_terms(output, batch["y"], settings, batch=batch)
        rdrop_weight = settings.get("rdrop", 0.0)
        agreement_mean = output["path_a_logits"].new_zeros(())
        agreement_loss = agreement_mean
        if self.training and rdrop_weight > 0.0:
            second = self(view_a)
            other = self._branch_terms(second, batch["y"], settings, batch=batch)
            terms = {k: 0.5 * (v + other[k]) for k, v in terms.items()}
            kls = [
                bernoulli_rdrop(output["path_a_logits"], second["path_a_logits"]),
                bernoulli_rdrop(output["path_b_logits"], second["path_b_logits"]),
            ]
            if "path_c_logits" in output:
                kls.append(bernoulli_rdrop(output["path_c_logits"], second["path_c_logits"]))
            kl_sum = sum(kls)
            agreement_mean = kl_sum / len(kls)
            agreement_loss = kl_sum if self.full_branch_rdrop else agreement_mean
        bio_w = settings.get("bio_weight", 0.5)
        lupi_feat_w = settings.get("lupi_feat", 0.25)
        lupi_kd_w = settings.get("lupi_kd", 0.20)
        loss_a = (terms["path_a_cls"]
                  + bio_w * terms.get("path_a_bio", 0.0)
                  + settings.get("direct", 0.2) * terms["direct"]
                  + settings.get("evidence", 0.1) * terms["evidence"]
                  + lupi_kd_w * terms.get("lupi_kd_a", 0.0))
        loss_b = (terms["path_b_cls"]
                  + bio_w * terms.get("path_b_bio", 0.0)
                  + settings.get("b_latent", 0.15) * terms.get("b_latent", 0.0)
                  + settings.get("sym_rank", 0.0) * terms.get("sym_rank", 0.0)
                  + settings.get("hier_tree", 0.30) * terms.get("hier_tree", 0.0)
                  + settings.get("mulsupcon", 0.0) * terms.get("mulsupcon", 0.0)
                  + lupi_feat_w * terms.get("lupi_feat", 0.0)
                  + lupi_kd_w * terms.get("lupi_kd_b", 0.0))
        loss_c = terms.get("path_c_cls", 0.0)
        terms["classification"] = 0.5 * (terms["path_a_cls"].detach() + terms["path_b_cls"].detach())
        terms["rdrop"] = agreement_mean.detach() if self.full_branch_rdrop else agreement_mean
        total = loss_a + loss_b + loss_c + rdrop_weight * agreement_loss
        return (total, terms, output) if return_output else (total, terms)
