"""Direction 2B: Generic hierarchical conditional-granularity head for DualPath-MFP."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _log_prob_to_logit(log_p, eps=1e-6):
    """Convert log probability (<= 0) to numerically stable clamped logits."""
    p = log_p.exp().clamp(eps, 1.0 - eps)
    return (log_p.clamp_min(math.log(eps)) - torch.log1p(-p)).clamp(-15.0, 15.0)


class HybridTreeHead(nn.Module):
    """3-level conditional factorization head (Axis -> Granularity -> Subtype) with gated residual fusion.

    Auto-discovers branched '<parent>__unknown' + '<parent>__<subtype>' families from label names
    and Train co-occurrence statistics. Leaves flat/pure-leaf labels untouched.
    """

    def __init__(self, dim, hierarchy, dropout=0.2):
        super().__init__()
        self.families = hierarchy["families"]
        self.am_root = hierarchy.get("am_root")
        self.axis_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim * 2, dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim // 2, 1),
            )
            for _ in self.families
        ])
        self.gran_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim * 2, dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim // 2, 1),
            )
            for _ in self.families
        ])
        self.sub_weights = nn.ParameterDict()
        self.sub_biases = nn.ParameterDict()
        for f_idx, fam in enumerate(self.families):
            m = len(fam["subtype_indices"])
            if m >= 2:
                self.sub_weights[str(f_idx)] = nn.Parameter(torch.randn(m, dim) * (dim ** -0.5))
                self.sub_biases[str(f_idx)] = nn.Parameter(torch.zeros(m))
        # Initialize gate at sigmoid(-1.4) ~ 0.20 for zero cold-start shock.
        self.gate_logits = nn.Parameter(torch.full((len(self.families),), -1.4))
        self.am_head = nn.Linear(dim, 1) if self.am_root is not None else None

    def forward(self, pooled, latent_vec, flat_logits):
        """Return (fused_logits [B, C], hier_outputs dict)."""
        p_fp32 = pooled.float()
        lat_fp32 = latent_vec.float()
        out_logits = flat_logits.float().clone()

        axis_logits, unk_logits, sub_logits = [], [], []
        for f_idx, fam in enumerate(self.families):
            fam_pooled = p_fp32[:, fam["members"], :].mean(dim=1)
            h_f = torch.cat([fam_pooled, lat_fp32], dim=-1)
            ax_lg = self.axis_heads[f_idx](h_f).squeeze(-1)
            unk_lg = self.gran_heads[f_idx](h_f).squeeze(-1)
            axis_logits.append(ax_lg)
            unk_logits.append(unk_lg)

            log_p_ax = F.logsigmoid(ax_lg)
            log_q_unk = F.logsigmoid(unk_lg)
            log_q_spec = F.logsigmoid(-unk_lg)

            u_idx = fam["unknown_idx"]
            tree_u = _log_prob_to_logit(log_p_ax + log_q_unk)

            subs = fam["subtype_indices"]
            if len(subs) == 1:
                sub_logits.append(None)
                tree_s = _log_prob_to_logit(log_p_ax + log_q_spec).unsqueeze(-1)
            else:
                w = self.sub_weights[str(f_idx)]
                b = self.sub_biases[str(f_idx)]
                s_lg = (p_fp32[:, subs, :] * w.unsqueeze(0)).sum(dim=-1) + b
                sub_logits.append(s_lg)
                tree_s = _log_prob_to_logit((log_p_ax + log_q_spec).unsqueeze(-1) + F.logsigmoid(s_lg))

            alpha = torch.sigmoid(self.gate_logits[f_idx])
            out_logits[:, u_idx] = out_logits[:, u_idx] + alpha * (tree_u - out_logits[:, u_idx])
            out_logits[:, subs] = out_logits[:, subs] + alpha * (tree_s - out_logits[:, subs])

        am_logit = self.am_head(lat_fp32).squeeze(-1) if self.am_head is not None else None
        return out_logits.to(flat_logits.dtype), {
            "axis_logits": axis_logits,
            "unk_logits": unk_logits,
            "sub_logits": sub_logits,
            "am_logit": am_logit,
        }

    def compute_loss(self, hier_outputs, targets):
        """Clean masked conditional supervision: Level-1 union, Level-2 active-only, Level-3 specific-only."""
        t_fp32 = targets.float()
        losses = []
        for f_idx, fam in enumerate(self.families):
            y_fam = (t_fp32[:, fam["members"]] > 0.5).any(dim=1).float()
            ax_lg = hier_outputs["axis_logits"][f_idx]
            loss_ax = F.binary_cross_entropy_with_logits(ax_lg, y_fam)

            mask_act = y_fam > 0.5
            y_unk = t_fp32[:, fam["unknown_idx"]]
            unk_lg = hier_outputs["unk_logits"][f_idx]
            if mask_act.any():
                loss_gran = F.binary_cross_entropy_with_logits(unk_lg[mask_act], y_unk[mask_act])
            else:
                loss_gran = unk_lg.sum() * 0.0

            s_lg = hier_outputs["sub_logits"][f_idx]
            if s_lg is not None:
                mask_spec = mask_act & (y_unk < 0.5)
                if mask_spec.any():
                    y_sub = t_fp32[mask_spec][:, fam["subtype_indices"]]
                    loss_sub = F.binary_cross_entropy_with_logits(s_lg[mask_spec], y_sub)
                    if fam["competitive"]:
                        single = y_sub.sum(dim=-1) == 1.0
                        if single.any():
                            ce_target = y_sub[single].argmax(dim=-1)
                            loss_sub = loss_sub + 0.25 * F.cross_entropy(s_lg[mask_spec][single], ce_target)
                else:
                    loss_sub = s_lg.sum() * 0.0
            else:
                loss_sub = 0.0

            losses.append(loss_ax + loss_gran + loss_sub)

        total = sum(losses) / max(len(losses), 1)
        if self.am_root is not None and hier_outputs["am_logit"] is not None:
            y_am = (t_fp32[:, self.am_root["all_indices"]] > 0.5).any(dim=1).float()
            total = total + 0.25 * F.binary_cross_entropy_with_logits(hier_outputs["am_logit"], y_am)
        return total
