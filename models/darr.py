"""DARR: Arithmetic Regression Reasoning Framework.

Official PyTorch implementation for:
"DARR: A Dual-Branch Arithmetic Regression Reasoning Framework for Solving
Machine Number Reasoning" (AAAI 2025 Oral).
"""

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_act(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    groups: int = 1,
    activate: bool = True,
) -> nn.Sequential:
    layers = [
        nn.Conv2d(
            in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False
        ),
        nn.BatchNorm2d(out_ch),
    ]
    if activate:
        layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers)


class ResidualStage(nn.Module):
    """Compact residual convolution block for shared panel perception."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.main = nn.Sequential(
            conv_bn_act(in_ch, out_ch, stride=stride, padding=1),
            conv_bn_act(out_ch, out_ch, stride=1, padding=1, activate=False),
        )
        self.skip = (
            nn.Identity()
            if in_ch == out_ch and stride == 1
            else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.main(x) + self.skip(x), inplace=True)


class PanelDropout(nn.Dropout):
    """Shared feature dropout mask across all candidate choices for a problem."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or not self.p:
            return x
        return x * F.dropout(torch.ones_like(x[:, :1]), self.p)


class SpatialSelectionGate(nn.Module):
    """Context-only multi-region spatial selection gate over regression residual maps.

    Computes ``num_masks`` soft spatial confidence masks in (0, 1) strictly from
    context support statistics (mean and consistency spread), guaranteeing zero
    cross-candidate leakage while specializing verification across nested or
    multi-region structures (e.g., outer/inner panels or analytical sub-groups).
    """

    def __init__(self, in_ch: int, hidden_ch: int = 32, num_masks: int = 4) -> None:
        super().__init__()
        self.num_masks = num_masks
        self.net = nn.Sequential(
            conv_bn_act(in_ch, hidden_ch, kernel_size=1, padding=0),
            conv_bn_act(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.Conv2d(hidden_ch, num_masks, kernel_size=1),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.zero_()

    def forward(self, ctx_summary: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(ctx_summary))


class LayoutPool(nn.Module):
    """Learn context-conditioned spatial groupings on a 20x20 grid for fine digit/object slots."""

    def __init__(
        self, side: int, channels: int, hidden: int, groups: int = 16, group_dim: int = 96
    ) -> None:
        super().__init__()
        self.groups = groups
        self.group_dim = group_dim
        axis = torch.linspace(-1, 1, side)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        grid = torch.stack(
            (x, y, x.abs(), y.abs(), x * y, x.square(), y.square(), x.square() + y.square()), -1
        )
        self.register_buffer("grid", grid.reshape(1, side * side, 8), persistent=False)
        self.layout = nn.Sequential(
            nn.Linear(2 * channels + 8, channels),
            nn.GELU(),
            nn.Linear(channels, groups, bias=False),
        )
        self.group_proj = nn.Sequential(
            nn.Linear(channels + 8, group_dim),
            nn.LayerNorm(group_dim),
        )
        self.embed = nn.Sequential(nn.Linear((groups + 1) * channels, hidden), nn.LayerNorm(hidden))

    def forward(
        self, x: torch.Tensor, mean: torch.Tensor, spread: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        coords = self.grid.to(x.dtype).expand(x.size(0), -1, -1)  # [B, HW, 8]
        layout = torch.cat((mean, spread, coords), -1)
        weights = self.layout(layout).transpose(1, 2).softmax(-1)  # [B, G, HW]
        raw_groups = weights.unsqueeze(1) @ x  # [B, P, G, C]
        g_coords = (weights @ coords).unsqueeze(1).expand(-1, x.size(1), -1, -1)  # [B, P, G, 8]
        group_tokens = self.group_proj(torch.cat((raw_groups, g_coords), dim=-1))
        panel_emb = self.embed(torch.cat((raw_groups.flatten(2), x.mean(2)), -1))
        return group_tokens, panel_emb


class IntraGroupBlock(nn.Module):
    """Intra-panel QK-normalized relational attention + arithmetic interaction MLP over groups."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.full((1, num_heads, 1, 1), 4.0))
        self.norm2 = nn.LayerNorm(dim)
        self.norm_m = nn.LayerNorm(dim)
        self.interact = nn.Sequential(
            nn.LayerNorm(4 * dim),
            nn.Linear(4 * dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )
        with torch.no_grad():
            self.out_proj.weight.mul_(0.5)
            self.interact[-1].weight.mul_(0.5)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        bs, g, d = z.shape
        u = self.norm1(z)
        q, k, v = self.qkv(u).reshape(bs, g, 3, self.num_heads, self.head_dim).unbind(2)
        q = F.normalize(q.transpose(1, 2), dim=-1)
        k = F.normalize(k.transpose(1, 2), dim=-1)
        v = v.transpose(1, 2)
        scale = self.logit_scale.clamp(1.0, 12.0).to(q.dtype)
        attn = (q @ k.transpose(-2, -1) * scale).softmax(dim=-1)
        m = self.out_proj((attn @ v).transpose(1, 2).reshape(bs, g, d))
        z = z + self.drop(m)
        u2 = self.norm2(z)
        m2 = self.norm_m(m)
        prod = (u2 * m2).clamp(-10.0, 10.0)
        z = z + self.drop(self.interact(torch.cat((u2, m2, u2 - m2, prod), dim=-1)))
        return z


def _leave_one_out_max(x: torch.Tensor) -> torch.Tensor:
    """Exact permutation-equivariant max over all other candidates along dim=1."""
    top2_vals, top2_idx = x.topk(2, dim=1)
    idx = torch.arange(x.size(1), device=x.device).view(1, -1, 1)
    is_top1 = idx == top2_idx[:, :1]
    return torch.where(is_top1, top2_vals[:, 1:2].expand_as(x), top2_vals[:, :1].expand_as(x))


class PerceptionEncoder(nn.Module):
    """Full-resolution stride-1 stem + multi-scale residual encoder (20x20 and 10x10 grids)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_filters: int = 40,
        reasoning_planes: int = 128,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.fine_channels = 2 * num_filters
        self.coarse_channels = reasoning_planes

        # Two-layer full-resolution stride-1 stem over [panel, panel - ctx_mean, ctx_spread]
        stem_mid = max(20, num_filters // 2)
        self.stem = nn.Sequential(
            conv_bn_act(3 * in_channels, stem_mid, kernel_size=3, stride=1, padding=1),
            conv_bn_act(stem_mid, num_filters, kernel_size=3, stride=1, padding=1),
        )
        self.fine_net = nn.Sequential(
            ResidualStage(num_filters, num_filters, stride=2),
            ResidualStage(num_filters, self.fine_channels, stride=2),
            ResidualStage(self.fine_channels, self.fine_channels, stride=1),
        )

        coarse_layers = [ResidualStage(self.fine_channels, reasoning_planes, stride=2)]
        for _ in range(max(0, num_blocks)):
            coarse_layers.append(ResidualStage(reasoning_planes, reasoning_planes, stride=1))
        self.coarse_net = nn.Sequential(*coarse_layers)
        self.fine_skip = conv_bn_act(
            self.fine_channels, reasoning_planes, kernel_size=1, padding=0, activate=False
        )

    def forward(self, panels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(panels)
        if x.shape[-1] > 80:
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
        f20 = self.fine_net(x)
        f10 = F.silu(self.coarse_net(f20) + self.fine_skip(F.avg_pool2d(f20, 2)), inplace=True)
        return f20, f10


def _task_triplets(
    num_contexts: int,
) -> List[Tuple[Tuple[Tuple[int, int, int], ...], Tuple[Tuple[int, int], ...]]]:
    """Unified dual-axis (support_triplets, query_pairs) schedule for MNR, RAVEN, and Analogy."""
    if num_contexts == 3:
        # MNR: forward & reverse cyclic orientations covering all 3! = 6 permutations
        return [
            (((0, 1, 2), (1, 2, 0), (2, 0, 1)), ((0, 1), (1, 2), (2, 0))),
            (((0, 2, 1), (2, 1, 0), (1, 0, 2)), ((1, 0), (2, 1), (0, 2))),
        ]
    if num_contexts == 8:
        # RAVEN 3x3: forward row + swapped-prefix row (both strictly row-consistent)
        return [
            (((0, 1, 2), (3, 4, 5)), ((6, 7),)),
            (((1, 0, 2), (4, 3, 5)), ((7, 6),)),
        ]
    if num_contexts == 5:
        # Visual Analogy 2x3: forward + swapped-prefix order
        return [
            (((0, 1, 2),), ((3, 4),)),
            (((1, 0, 2),), ((4, 3),)),
        ]
    raise ValueError(f"Unsupported num_contexts={num_contexts}; expected 3, 5, or 8")


class GatedTripletScaleVerifier(nn.Module):
    """Depth-2 nonlinear factored spatial triplet verifier with multi-region SpatialSelectionGate."""

    def __init__(
        self,
        in_ch: int,
        proj_ch: int = 28,
        hid_ch: int = 48,
        num_masks: int = 4,
        light: bool = False,
    ) -> None:
        super().__init__()
        self.hid_ch = hid_ch
        self.num_masks = num_masks
        self.pool_dim = (num_masks + 1) * hid_ch
        self.proj = conv_bn_act(in_ch, proj_ch, kernel_size=1, padding=0)
        self.triplet_conv = nn.Conv2d(3 * proj_ch, hid_ch, kernel_size=3, padding=1, bias=False)
        self.triplet_bn = nn.BatchNorm2d(hid_ch)
        self.rule_res = (
            conv_bn_act(hid_ch, hid_ch, kernel_size=3, padding=1, groups=hid_ch, activate=False)
            if light
            else nn.Sequential(
                conv_bn_act(hid_ch, hid_ch, kernel_size=3, padding=1, groups=hid_ch),
                conv_bn_act(hid_ch, hid_ch, kernel_size=1, padding=0),
                conv_bn_act(hid_ch, hid_ch, kernel_size=1, padding=0, activate=False),
            )
        )
        self.ctx_mix = nn.Sequential(
            nn.Conv2d(2 * hid_ch, hid_ch, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid_ch, hid_ch, kernel_size=1),
        )
        self.rule_out_bn = nn.BatchNorm2d(hid_ch)
        self.gate = SpatialSelectionGate(2 * hid_ch, hidden_ch=hid_ch, num_masks=num_masks)
        self.verify_conv = (
            conv_bn_act(4 * hid_ch, hid_ch, kernel_size=3, padding=1)
            if light
            else nn.Sequential(
                conv_bn_act(4 * hid_ch, hid_ch, kernel_size=3, padding=1),
                conv_bn_act(hid_ch, hid_ch, kernel_size=3, padding=1, groups=hid_ch),
                conv_bn_act(hid_ch, hid_ch, kernel_size=1, padding=0),
            )
        )
        self.spatial_head = nn.Conv2d(hid_ch, num_masks, kernel_size=1, bias=False)
        self.pool_norm = nn.LayerNorm(self.pool_dim)
        self.pool_head = nn.Sequential(
            nn.Linear(self.pool_dim, hid_ch),
            nn.SiLU(inplace=True),
            nn.Linear(hid_ch, 1, bias=False),
        )
        with torch.no_grad():
            self.spatial_head.weight.mul_(0.1)
            self.pool_head[-1].weight.mul_(0.1)
        self.axis_logits = nn.Parameter(torch.zeros(2))

    def _refine_rule(self, r: torch.Tensor) -> torch.Tensor:
        g = torch.cat((r.mean(dim=(-2, -1), keepdim=True), r.amax(dim=(-2, -1), keepdim=True)), dim=1)
        return F.silu(self.rule_out_bn(r + self.rule_res(r) + self.ctx_mix(g)), inplace=True)

    def _encode_triplet(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        r = F.silu(self.triplet_bn(self.triplet_conv(torch.cat((a, b, c), dim=1))), inplace=True)
        return self._refine_rule(r)

    def _score_axis(
        self,
        ctx: torch.Tensor,
        cand: torch.Tensor,
        support_triplets: Tuple[Tuple[int, int, int], ...],
        query_pairs: Tuple[Tuple[int, int], ...],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bs, _, c, _, _ = ctx.shape
        k = cand.size(1)

        sup = torch.stack(
            [self._encode_triplet(ctx[:, i], ctx[:, j], ctx[:, m]) for i, j, m in support_triplets],
            dim=1,
        )
        mean = sup.mean(dim=1)
        spread = (sup - mean.unsqueeze(1)).abs().mean(dim=1)

        w = self.triplet_conv.weight
        rq_cnd = F.conv2d(cand.flatten(0, 1), w[:, 2 * c :], padding=1).unflatten(0, (bs, k))
        rq_sum = None
        for qa, qb in query_pairs:
            rq_ctx = F.conv2d(torch.cat((ctx[:, qa], ctx[:, qb]), dim=1), w[:, : 2 * c], padding=1)
            rq_i = F.silu(
                self.triplet_bn((rq_ctx.unsqueeze(1) + rq_cnd).flatten(0, 1)), inplace=True
            )
            rq_i = self._refine_rule(rq_i).unflatten(0, (bs, k))
            rq_sum = rq_i if rq_sum is None else rq_sum + rq_i
        rq = rq_sum * (1.0 / len(query_pairs))

        gate = self.gate(torch.cat((mean, spread), dim=1)).unsqueeze(1)  # [B, 1, M, H, W]
        m_e = mean.unsqueeze(1).expand_as(rq)
        d_e = spread.unsqueeze(1).expand_as(rq)
        err = rq - m_e
        prod = (rq * m_e).clamp(-10.0, 10.0)
        v_in = torch.cat((err, err.abs(), prod, d_e), dim=2).flatten(0, 1)
        v_feat = self.verify_conv(v_in).unflatten(0, (bs, k))  # [B, K, Hc, H, W]

        score_map = self.spatial_head(v_feat.flatten(0, 1)).unflatten(0, (bs, k))  # [B, K, M, H, W]
        s_spatial = (score_map * gate).mean(dim=(-3, -2, -1))

        g_flat = gate.flatten(3)  # [B, 1, M, HW]
        g_norm = g_flat / (g_flat.sum(dim=-1, keepdim=True) + 1e-4)  # [B, 1, M, HW]
        v_flat = v_feat.flatten(3)  # [B, K, Hc, HW]
        reg_pool = torch.einsum("bmw,bkcw->bkmc", g_norm.squeeze(1), v_flat).flatten(2)
        g_peak = gate.mean(dim=2, keepdim=True)
        v_max = (v_feat * g_peak).amax(dim=(-2, -1))
        v_pool = self.pool_norm(torch.cat((reg_pool, v_max), dim=-1))
        s_pool = self.pool_head(v_pool).squeeze(-1)
        return s_spatial + s_pool, v_pool

    def forward(
        self,
        feat: torch.Tensor,
        bs: int,
        npan: int,
        num_contexts: int,
        axes: List[Tuple[Tuple[Tuple[int, int, int], ...], Tuple[Tuple[int, int], ...]]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p = self.proj(feat).unflatten(0, (bs, npan))
        ctx, cand = p[:, :num_contexts], p[:, num_contexts:]
        outs = [self._score_axis(ctx, cand, sup, qry) for sup, qry in axes]
        if len(outs) == 1:
            return outs[0]
        w = 2.0 * F.softmax(self.axis_logits.float(), dim=0)
        score = w[0] * outs[0][0] + w[1] * outs[1][0]
        pool = 0.5 * (w[0] * outs[0][1] + w[1] * outs[1][1])
        return score, pool


class SlotRelationalBranch(nn.Module):
    """High-res 20x20 LayoutPool + IntraGroupBlock with triplet and set-aligned heads."""

    def __init__(
        self,
        fine_channels: int,
        coarse_channels: int,
        hidden: int = 256,
        groups: int = 16,
        group_dim: int = 96,
        depth: int = 2,
        dropout: float = 0.05,
        classifier_drop: float = 0.1,
        comparison: bool = True,
    ) -> None:
        super().__init__()
        self.comparison = comparison
        self.groups = groups
        self.group_dim = group_dim
        self.trip_out_dim = hidden + 2 * group_dim

        # Fuse coarse f10 semantic context back onto the crisp 20x20 grid
        self.f10_to_f20 = conv_bn_act(coarse_channels, fine_channels, kernel_size=1, padding=0)
        self.local_gate = SpatialSelectionGate(
            2 * coarse_channels, hidden_ch=max(32, coarse_channels // 2), num_masks=1
        )
        self.local_mlp = nn.Sequential(
            nn.Linear(4 * coarse_channels, coarse_channels),
            nn.GELU(),
            nn.Linear(coarse_channels, coarse_channels),
        )
        self.layout = LayoutPool(20, fine_channels, hidden, groups=groups, group_dim=group_dim)
        self.coarse_proj = nn.Sequential(
            nn.Linear(2 * coarse_channels + fine_channels, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.panel_norm = nn.LayerNorm(hidden)

        # Intra-panel relational attention over G=16 high-res spatial slots
        self.intra_blocks = nn.ModuleList(
            [IntraGroupBlock(group_dim, num_heads=4, dropout=dropout) for _ in range(max(1, depth))]
        )
        self.group_norm = nn.LayerNorm(group_dim)

        # Head A: Group-aligned + global directional triplet regression
        self.group_trip = nn.Sequential(
            nn.LayerNorm(6 * group_dim),
            nn.Linear(6 * group_dim, group_dim),
            nn.LayerNorm(group_dim),
            nn.GELU(),
            nn.Linear(group_dim, group_dim),
            nn.LayerNorm(group_dim),
        )
        self.group_trip_gate = nn.Sequential(
            nn.Linear(2 * group_dim, group_dim),
            nn.GELU(),
            nn.Linear(group_dim, group_dim),
        )
        self.group_trip_verify = nn.Sequential(
            nn.Linear(4 * group_dim, group_dim),
            nn.LayerNorm(group_dim),
            nn.GELU(),
        )
        self.group_trip_attn = nn.Linear(group_dim, 1, bias=False)
        self.group_axis_logits = nn.Parameter(torch.zeros(2))

        self.reg_fwd = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.reg_bwd = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.triplet_mlp = nn.Sequential(
            nn.LayerNorm(3 * hidden),
            nn.Linear(3 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.rule_gate = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.triplet_fuse = nn.Sequential(
            nn.Linear(4 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.axis_logits = nn.Parameter(torch.zeros(2))
        self.trip_norm = nn.LayerNorm(self.trip_out_dim)
        self.trip_score = nn.Sequential(
            nn.Linear(3 * self.trip_out_dim, hidden),
            nn.GELU(),
            PanelDropout(classifier_drop),
            nn.Linear(hidden, 1, bias=False),
        )
        with torch.no_grad():
            self.trip_score[-1].weight.mul_(0.3)

        # Head B: Set-aligned group pairwise + local cell + global pair verification
        self.group_pair = nn.Sequential(
            nn.LayerNorm(3 * group_dim), nn.Linear(3 * group_dim, group_dim), nn.GELU()
        )
        self.group_pair_attn = nn.Linear(2 * group_dim, 1, bias=False)
        self.pair = nn.Sequential(
            nn.LayerNorm(3 * hidden), nn.Linear(3 * hidden, hidden), nn.GELU()
        )
        self.refine = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                PanelDropout(dropout),
            )
            for _ in range(max(1, depth))
        )
        self.set_fuse = nn.Sequential(
            nn.Linear(2 * hidden + 2 * coarse_channels + 4 * group_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            PanelDropout(dropout),
        )
        self.set_norm = nn.LayerNorm(hidden)
        self.set_score = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.GELU(),
            PanelDropout(classifier_drop),
            nn.Linear(hidden, 1, bias=False),
        )
        with torch.no_grad():
            self.set_score[-1].weight.mul_(0.3)

    def _group_trip_feat(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        d1 = b - a
        d2 = c - b
        return self.group_trip(
            torch.cat((d1, d2, a + b - c, d1.abs(), d2.abs(), (a * c).clamp(-10.0, 10.0)), dim=-1)
        )

    def _group_trip_axis(
        self,
        ctx_g: torch.Tensor,
        cand_g: torch.Tensor,
        support_triplets: Tuple[Tuple[int, int, int], ...],
        query_pairs: Tuple[Tuple[int, int], ...],
    ) -> torch.Tensor:
        k = cand_g.size(1)
        sup = torch.stack(
            [self._group_trip_feat(ctx_g[:, i], ctx_g[:, j], ctx_g[:, m]) for i, j, m in support_triplets],
            dim=1,
        )
        mean = sup.mean(dim=1)
        spread = (sup - mean.unsqueeze(1)).abs().mean(dim=1)

        rq_sum = None
        for qa, qb in query_pairs:
            rq_i = self._group_trip_feat(
                ctx_g[:, qa : qa + 1].expand(-1, k, -1, -1),
                ctx_g[:, qb : qb + 1].expand(-1, k, -1, -1),
                cand_g,
            )
            rq_sum = rq_i if rq_sum is None else rq_sum + rq_i
        rq = rq_sum * (1.0 / len(query_pairs))

        gate = torch.sigmoid(self.group_trip_gate(torch.cat((mean, spread), dim=-1))).unsqueeze(1)
        m_e = mean.unsqueeze(1).expand_as(rq)
        d_e = spread.unsqueeze(1).expand_as(rq)
        err = (rq - m_e) * gate
        prod = (rq * m_e).clamp(-10.0, 10.0) * gate
        v = self.group_trip_verify(torch.cat((err, err.abs(), prod, d_e), dim=-1))
        w_g = self.group_trip_attn(v).softmax(dim=2)
        return torch.cat(((v * w_g).sum(dim=2), v.amax(dim=2)), dim=-1)

    def _triplet_feat(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        e_fwd = c - self.reg_fwd(torch.cat((a, b), dim=-1))
        e_bwd = a - self.reg_bwd(torch.cat((c, b), dim=-1))
        return self.triplet_mlp(torch.cat((e_fwd, e_bwd, b - 0.5 * (a + c)), dim=-1))

    def _triplet_axis(
        self,
        ctx: torch.Tensor,
        cand: torch.Tensor,
        support_triplets: Tuple[Tuple[int, int, int], ...],
        query_pairs: Tuple[Tuple[int, int], ...],
    ) -> torch.Tensor:
        k = cand.size(1)
        sup = torch.stack(
            [self._triplet_feat(ctx[:, i], ctx[:, j], ctx[:, m]) for i, j, m in support_triplets],
            dim=1,
        )
        mean = sup.mean(dim=1)
        spread = (sup - mean.unsqueeze(1)).abs().mean(dim=1)

        rq_sum = None
        for qa, qb in query_pairs:
            rq_i = self._triplet_feat(
                ctx[:, qa : qa + 1].expand(-1, k, -1),
                ctx[:, qb : qb + 1].expand(-1, k, -1),
                cand,
            )
            rq_sum = rq_i if rq_sum is None else rq_sum + rq_i
        rq = rq_sum * (1.0 / len(query_pairs))

        gate = torch.sigmoid(self.rule_gate(torch.cat((mean, spread), dim=-1))).unsqueeze(1)
        m_e = mean.unsqueeze(1).expand_as(rq)
        d_e = spread.unsqueeze(1).expand_as(rq)
        err = (rq - m_e) * gate
        prod = (rq * m_e).clamp(-10.0, 10.0) * gate
        return self.triplet_fuse(torch.cat((err, err.abs(), prod, d_e), dim=-1))

    def forward(
        self,
        f20: torch.Tensor,
        f10: torch.Tensor,
        num_contexts: int,
        axes: List[Tuple[Tuple[Tuple[int, int, int], ...], Tuple[Tuple[int, int], ...]]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, npan = f20.shape[:2]
        up10 = F.interpolate(
            self.f10_to_f20(f10.flatten(0, 1)), size=f20.shape[-2:], mode="bilinear", align_corners=False
        ).unflatten(0, (bs, npan))
        h20 = f20 + up10

        # 1. Context-gated local aligned verification on 10x10 grid
        ctx10 = f10[:, :num_contexts]
        mean10_map = ctx10.mean(dim=1)
        spread10_map = (ctx10 - mean10_map.unsqueeze(1)).abs().mean(dim=1)
        local_gate = self.local_gate(torch.cat((mean10_map, spread10_map), dim=1))  # [B, 1, 10, 10]

        x10_tok = f10.flatten(3).transpose(2, 3)  # [B, P, 100, C10]
        ctx10_tok, cand10_tok = x10_tok[:, :num_contexts], x10_tok[:, num_contexts:]
        mean10_tok = ctx10_tok.mean(1)
        spread10_tok = (ctx10_tok - mean10_tok[:, None]).abs().mean(1)
        delta = cand10_tok - mean10_tok[:, None]
        local = self.local_mlp(
            torch.cat((cand10_tok, delta, delta.abs(), spread10_tok[:, None].expand_as(delta)), dim=-1)
        )
        g_flat = local_gate.flatten(2).transpose(1, 2).unsqueeze(1)  # [B, 1, 100, 1]
        g_norm = g_flat / (g_flat.sum(dim=2, keepdim=True) + 1e-4)
        local_mean = (local * g_norm).sum(dim=2)
        local_max = local.amax(dim=2)

        # 2. High-res 20x20 LayoutPool -> G=16 slot tokens + global panel embedding
        x_tok = h20.flatten(3).transpose(2, 3)  # [B, P, 400, C20]
        ctx_tok = x_tok[:, :num_contexts]
        mean_tok = ctx_tok.mean(1)
        spread_tok = (ctx_tok - mean_tok[:, None]).abs().mean(1)
        group_tokens, layout_emb = self.layout(x_tok, mean_tok, spread_tok)
        coarse_desc = torch.cat(
            (f10.mean(dim=(-2, -1)), f10.amax(dim=(-2, -1)), h20.amax(dim=(-2, -1))), dim=-1
        )
        panels = self.panel_norm(layout_emb + self.coarse_proj(coarse_desc))
        ctx_p, cand_p = panels[:, :num_contexts], panels[:, num_contexts:]

        # 3. Intra-panel relational attention over G=16 high-res slots
        z = group_tokens.flatten(0, 1)
        for blk in self.intra_blocks:
            z = blk(z)
        z = self.group_norm(z).unflatten(0, (bs, npan))
        ctx_g, cand_g = z[:, :num_contexts], z[:, num_contexts:]

        # 4. Head A: Group-aligned + global directional triplet regression
        gt_outs = [self._group_trip_axis(ctx_g, cand_g, sup, qry) for sup, qry in axes]
        if len(gt_outs) == 1:
            group_trip_feat = gt_outs[0]
        else:
            gw = 2.0 * F.softmax(self.group_axis_logits.float(), dim=0)
            group_trip_feat = 0.5 * (gw[0] * gt_outs[0] + gw[1] * gt_outs[1])

        trip_feats = [self._triplet_axis(ctx_p, cand_p, sup, qry) for sup, qry in axes]
        if len(trip_feats) == 1:
            trip_feat = trip_feats[0]
        else:
            w = 2.0 * F.softmax(self.axis_logits.float(), dim=0)
            trip_feat = 0.5 * (w[0] * trip_feats[0] + w[1] * trip_feats[1])

        trip_vec = self.trip_norm(torch.cat((trip_feat, group_trip_feat), dim=-1))
        if self.comparison:
            t_others_mean = (trip_vec.sum(dim=1, keepdim=True) - trip_vec) / (trip_vec.size(1) - 1)
            t_others_max = _leave_one_out_max(trip_vec)
            t_rel_mean = trip_vec - t_others_mean
            t_rel_max = trip_vec - t_others_max
        else:
            t_rel_mean = torch.zeros_like(trip_vec)
            t_rel_max = torch.zeros_like(trip_vec)
        s_trip = self.trip_score(torch.cat((trip_vec, t_rel_mean, t_rel_max), dim=-1)).squeeze(-1)

        # 5. Head B: Set-aligned pairwise & local cell verification
        ag, cg = cand_g[:, :, None], ctx_g[:, None, :]
        dg = ag - cg
        eg = self.group_pair(
            torch.cat((dg, dg.square().clamp(max=10.0), (ag * cg).clamp(-10.0, 10.0)), dim=-1)
        )
        eg_ctx = torch.cat((eg.mean(dim=2), eg.amax(dim=2)), dim=-1)
        wg = self.group_pair_attn(eg_ctx).softmax(dim=2)
        group_pair_feat = torch.cat(((eg_ctx * wg).sum(dim=2), eg_ctx.amax(dim=2)), dim=-1)

        a, c = cand_p[:, :, None], ctx_p[:, None, :]
        err_p = a - c
        pairs = self.pair(
            torch.cat((err_p, err_p.square().clamp(max=10.0), (a * c).clamp(-10.0, 10.0)), dim=-1)
        )
        for layer in self.refine:
            pairs = pairs + layer(pairs.flatten(1, 2)).view_as(pairs)
        pair_feat = pairs.mean(dim=2)

        set_feat = self.set_norm(
            self.set_fuse(
                torch.cat((pair_feat, cand_p, local_mean, local_max, group_pair_feat), dim=-1)
            )
        )
        if self.comparison:
            others_mean = (set_feat.sum(dim=1, keepdim=True) - set_feat) / (set_feat.size(1) - 1)
            others_max = _leave_one_out_max(set_feat)
            rel_mean = set_feat - others_mean
            rel_max = set_feat - others_max
        else:
            rel_mean = torch.zeros_like(set_feat)
            rel_max = torch.zeros_like(set_feat)
        s_set = self.set_score(torch.cat((set_feat, rel_mean, rel_max), dim=-1)).squeeze(-1)
        return s_trip, s_set, trip_vec, set_feat


class UnifiedRegressionHead(nn.Module):
    """Unified multi-scale gated triplet & slot-relational head with joint evidence comparison."""

    def __init__(
        self,
        fine_channels: int,
        coarse_channels: int,
        hidden: int = 256,
        depth: int = 2,
        block_drop: float = 0.05,
        classifier_drop: float = 0.1,
        comparison: bool = True,
    ) -> None:
        super().__init__()
        self.comparison = comparison
        self.v20 = GatedTripletScaleVerifier(fine_channels, proj_ch=24, hid_ch=36, num_masks=4, light=False)
        self.v10 = GatedTripletScaleVerifier(coarse_channels, proj_ch=32, hid_ch=56, num_masks=4)
        self.v5 = GatedTripletScaleVerifier(coarse_channels, proj_ch=32, hid_ch=56, num_masks=4)
        self.v3 = GatedTripletScaleVerifier(coarse_channels, proj_ch=32, hid_ch=56, num_masks=4)
        self.slot = SlotRelationalBranch(
            fine_channels=fine_channels,
            coarse_channels=coarse_channels,
            hidden=hidden,
            groups=16,
            group_dim=96,
            depth=depth,
            dropout=block_drop,
            classifier_drop=classifier_drop,
            comparison=comparison,
        )
        joint_in = (
            self.v20.pool_dim
            + self.v10.pool_dim
            + self.v5.pool_dim
            + self.v3.pool_dim
            + self.slot.trip_out_dim
            + hidden
        )
        self.joint_proj = nn.Sequential(
            nn.Linear(joint_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            PanelDropout(block_drop),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.joint_score = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.GELU(),
            PanelDropout(classifier_drop),
            nn.Linear(hidden, 1, bias=False),
        )
        with torch.no_grad():
            self.joint_score[-1].weight.mul_(0.3)
        self.branch_logits = nn.Parameter(torch.zeros(7))
        self.last_aux: Optional[Tuple[torch.Tensor, ...]] = None

    def forward(self, f20: torch.Tensor, f10: torch.Tensor, num_contexts: int) -> torch.Tensor:
        bs, npan = f10.shape[:2]
        axes = _task_triplets(num_contexts)
        f20_flat = f20.flatten(0, 1)
        f10_flat = f10.flatten(0, 1)
        f5_flat = F.avg_pool2d(f10_flat, 2)
        f3_flat = F.adaptive_avg_pool2d(f10_flat, 3)

        s20, p20 = self.v20(f20_flat, bs, npan, num_contexts, axes)
        s10, p10 = self.v10(f10_flat, bs, npan, num_contexts, axes)
        s5, p5 = self.v5(f5_flat, bs, npan, num_contexts, axes)
        s3, p3 = self.v3(f3_flat, bs, npan, num_contexts, axes)
        s_trip, s_set, trip_vec, set_vec = self.slot(f20, f10, num_contexts, axes)

        # Joint cross-scale + slot evidence fusion (with optional leave-one-out relative contrast)
        joint = self.joint_proj(torch.cat((p20, p10, p5, p3, trip_vec, set_vec), dim=-1))
        if self.comparison:
            others_mean = (joint.sum(dim=1, keepdim=True) - joint) / (joint.size(1) - 1)
            others_max = _leave_one_out_max(joint)
            rel_mean = joint - others_mean
            rel_max = joint - others_max
        else:
            rel_mean = torch.zeros_like(joint)
            rel_max = torch.zeros_like(joint)
        s_joint = self.joint_score(torch.cat((joint, rel_mean, rel_max), dim=-1)).squeeze(-1)

        if self.training:
            self.last_aux = (
                (s20 + s10 + s5 + s3).float(),
                (s_trip + s_set).float(),
                s_joint.float(),
            )
        else:
            self.last_aux = None

        w = 7.0 * F.softmax(self.branch_logits.float(), dim=0)
        return (
            w[0] * s20
            + w[1] * s10
            + w[2] * s5
            + w[3] * s3
            + w[4] * s_trip
            + w[5] * s_set
            + w[6] * s_joint
        ).float()


class DARR(nn.Module):
    """DARR Network for Machine Number Reasoning, RAVEN, and Visual Analogy."""

    def __init__(
        self,
        num_filters: int = 40,
        reasoning_planes: int = 128,
        encoder_blocks: int = 2,
        slot_depth: int = 3,
        hidden_dim: int = 256,
        block_drop: float = 0.05,
        classifier_drop: float = 0.1,
        in_channels: int = 1,
        num_contexts: int = 3,
        num_classes: int = 8,
        comparison: bool = True,
    ) -> None:
        super().__init__()
        if num_contexts not in (3, 5, 8):
            raise ValueError(
                f"Unsupported num_contexts={num_contexts}; expected 3 (MNR), 8 (RAVEN), or 5 (Analogy)"
            )
        self.in_channels = in_channels
        self.num_contexts = num_contexts
        self.num_classes = num_classes
        self.comparison = comparison

        self.encoder = PerceptionEncoder(
            in_channels=in_channels,
            num_filters=num_filters,
            reasoning_planes=reasoning_planes,
            num_blocks=encoder_blocks,
        )
        self.verifier = UnifiedRegressionHead(
            fine_channels=self.encoder.fine_channels,
            coarse_channels=self.encoder.coarse_channels,
            hidden=hidden_dim,
            depth=slot_depth,
            block_drop=block_drop,
            classifier_drop=classifier_drop,
            comparison=comparison,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score candidate answers for a batch of panels [B, P, H, W]."""
        batch, panels = x.shape[:2]
        if panels != self.num_contexts + self.num_classes:
            raise ValueError(
                f"Expected {self.num_contexts + self.num_classes} panels, got {panels}"
            )
        # Context-only foreground isolation: [panel, panel - ctx_mean, ctx_spread]
        ctx = x[:, : self.num_contexts]
        ctx_mean = ctx.mean(dim=1, keepdim=True)
        ctx_spread = (ctx - ctx_mean).abs().mean(dim=1, keepdim=True).expand_as(x)
        x3 = torch.stack((x, x - ctx_mean, ctx_spread), dim=2)
        flat = x3.reshape(batch * panels, 3 * self.in_channels, *x.shape[-2:])
        f20, f10 = self.encoder(flat)
        f20 = f20.unflatten(0, (batch, panels))
        f10 = f10.unflatten(0, (batch, panels))
        return self.verifier(f20, f10, self.num_contexts)


def darr_mnr(**kwargs) -> DARR:
    return DARR(num_contexts=3, num_classes=8, **kwargs)


def darr_raven(**kwargs) -> DARR:
    return DARR(num_contexts=8, num_classes=8, **kwargs)


def darr_analogy(**kwargs) -> DARR:
    return DARR(num_contexts=5, num_classes=4, **kwargs)


MODEL_REGISTRY: Dict[str, Callable[..., DARR]] = {
    "darr_mnr": darr_mnr,
    "darr_raven": darr_raven,
    "darr_analogy": darr_analogy,
}


def create_model(arch: str, **kwargs) -> DARR:
    key = arch.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key](**kwargs)
