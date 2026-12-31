"""Algebraic Relational Transformer (ART) for Japanese Riichi Mahjong.

Key architectural guarantees:
1. Exact S3 Suit-Permutation Equivariance across {Man, Pin, Sou}:
   - Pointwise per-tile input stem (zero cross-suit 1D-Conv leakage)
   - NO absolute suit ID embedding (only shared 1..9 rank embedding + fixed honor embeddings)
   - Static 34x34 algebraic relation index matrix `rel_idx` + `sym5_idx` -> per-head learnable
     attention bias `B_alg` added to MHSA logits
   - Optional lightweight Algebraic Graph Conv branch with shared per-relation weights
   - Decomposed Policy Head:
       * actions 0..33: shared per-tile projection on tile tokens (strictly S3-equivariant)
       * actions 34..36 (5mr/5pr/5sr): shared per-suit projection on 5-tile + suit pool (S3-equivariant)
       * actions 37..45: S3-invariant pooled global representation
2. Optional Dual-Axis Event-Stream -> Tile-Stream Algebraic Cross-Attention:
   - Zero-invasion fallback when `event_feats is None` (100% compatible with (B, C, 34))
   - When events are provided, cross-attention logits receive algebraic bias B_evt[tile_q, event_tile]
3. Decomposed Calibration & Distributional Value Heads:
   - C51 Distributional Rank-Utility Critic + 4-class Final Rank head
   - Per-tile Immediate Deal-in Risk & Point-Loss probe (S3-equivariant)
   - Opponent Tenpai Rate & Concealed Hand Belief probe (S3-equivariant)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .algebraic_rel import (
    NUM_ALGEBRAIC_RELS,
    NUM_GRAPH_RELS,
    NUM_SYM5_CLASSES,
    NUM_TILES,
    build_algebraic_relation_matrix,
    build_graph_adjacencies,
    build_tile_type_indices,
)


@dataclass
class ModelOutput:
    policy_logits: torch.Tensor
    raw_policy_logits: torch.Tensor
    value: torch.Tensor
    dist_value_logits: torch.Tensor
    rank_logits: torch.Tensor
    risk_logits: torch.Tensor | None = None
    risk_pts: torch.Tensor | None = None
    belief_tenpai_logits: torch.Tensor | None = None
    belief_hand_logits: torch.Tensor | None = None
    latent: torch.Tensor | None = None


@dataclass
class ARTConfig:
    in_channels: int = 128
    d_model: int = 192
    num_layers: int = 8
    num_heads: int = 6
    ffn_mult: float = 2.5
    dropout: float = 0.0
    action_dim: int = 46
    num_atoms: int = 51
    use_graph_branch: bool = True
    use_event_stream: bool = False
    event_feat_dim: int = 16
    event_layers: int = 2
    edge_channels: int = 0  # >0 enables (B, edge_channels, 34, 34) Dynamic SP Edge Bias + Graph
    use_aux_probes: bool = True
    endgame_global_dim: int = 0  # V5 exact endgame & rank-flip global features (48)
    endgame_tile_dim: int = 0    # V5 exact per-discard yaku/tier features (8)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class AlgebraicRelationalMHSA(nn.Module):
    """Multi-Head Self-Attention with static 34x34 Algebraic Bias B_alg + optional Dynamic SP Edge Bias."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, edge_channels: int = 0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.edge_channels = edge_channels

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Per-head learnable algebraic relation biases (15 rel classes + 5 sym5 classes)
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, NUM_ALGEBRAIC_RELS))
        self.sym5_bias = nn.Parameter(torch.zeros(num_heads, NUM_SYM5_CLASSES))
        nn.init.normal_(self.rel_bias, std=0.05)

        if edge_channels > 0:
            # Project both forward edge (i->j) and transpose edge (j->i) into per-head attention bias
            self.edge_proj = nn.Conv2d(2 * edge_channels, num_heads, kernel_size=1, bias=False)
            nn.init.normal_(self.edge_proj.weight, std=0.05)

    def forward(
        self,
        x: torch.Tensor,
        rel_idx: torch.Tensor,
        sym5_idx: torch.Tensor,
        sp_edges: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, 34, d_h)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        # B_alg: (1, H, 34, 34) — strictly S3-invariant static relational bias
        b_alg = (self.rel_bias[:, rel_idx] + self.sym5_bias[:, sym5_idx]).unsqueeze(0).to(q.dtype)
        if self.edge_channels > 0 and sp_edges is not None:
            e_bi = torch.cat([sp_edges, sp_edges.transpose(-1, -2)], dim=1).to(q.dtype)
            b_alg = b_alg + self.edge_proj(e_bi)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=b_alg,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class AlgebraicGraphConv(nn.Module):
    """Lightweight S3-equivariant relation-typed graph message passing over static + dynamic SP edges."""

    def __init__(self, d_model: int, bottleneck_ratio: int = 4, edge_channels: int = 0):
        super().__init__()
        r_dim = max(16, d_model // bottleneck_ratio)
        self.edge_channels = edge_channels
        self.in_proj = nn.Linear(d_model, r_dim, bias=False)
        # Static algebraic relation weights: (NUM_GRAPH_RELS, r_dim, r_dim)
        self.rel_weights = nn.Parameter(torch.empty(NUM_GRAPH_RELS, r_dim, r_dim))
        nn.init.kaiming_uniform_(self.rel_weights, a=math.sqrt(5))
        if edge_channels > 0:
            # 3 dynamic SP graph channels: req_keep (i->j), req_keep_unseen (i->j), req_keep^T (j->i)
            self.dyn_weights = nn.Parameter(torch.empty(3, r_dim, r_dim))
            nn.init.kaiming_uniform_(self.dyn_weights, a=math.sqrt(5))
        self.out_proj = nn.Linear(r_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(
        self, x: torch.Tensor, adj_rel: torch.Tensor, sp_edges: torch.Tensor | None = None
    ) -> torch.Tensor:
        # x: (B, 34, D), adj_rel: (R, 34, 34)
        z = self.in_proj(x)  # (B, 34, r)
        agg = torch.einsum("rij,bjd->brid", adj_rel.to(z.dtype), z)
        msg = torch.einsum("brid,rde->bie", agg, self.rel_weights.to(z.dtype))
        if self.edge_channels > 0 and sp_edges is not None:
            e0 = sp_edges[:, 0]  # (B, 34, 34) req_keep
            e1 = sp_edges[:, 1]  # (B, 34, 34) req_keep_unseen
            e2 = e0.transpose(-1, -2)  # reverse: discard candidates waiting on tile i
            dyn_adj = torch.stack([e0, e1, e2], dim=1).to(z.dtype)  # (B, 3, 34, 34)
            dyn_adj = dyn_adj / dyn_adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
            dyn_agg = torch.einsum("bkij,bjd->bkid", dyn_adj, z)
            msg = msg + torch.einsum("bkid,kde->bie", dyn_agg, self.dyn_weights.to(z.dtype))
        msg = F.silu(msg)
        return self.out_proj(msg) * self.gate


class ARTBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: float = 2.5,
        dropout: float = 0.0,
        use_graph_branch: bool = True,
        edge_channels: int = 0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = AlgebraicRelationalMHSA(d_model, num_heads, dropout=dropout, edge_channels=edge_channels)
        self.use_graph_branch = use_graph_branch
        if use_graph_branch:
            self.graph_conv = AlgebraicGraphConv(d_model, edge_channels=edge_channels)
        self.norm2 = RMSNorm(d_model)
        hidden_ffn = int((d_model * ffn_mult + 15) // 16 * 16)
        self.ffn = SwiGLU(d_model, hidden_ffn, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        rel_idx: torch.Tensor,
        sym5_idx: torch.Tensor,
        adj_rel: torch.Tensor,
        sp_edges: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        delta = self.attn(h, rel_idx, sym5_idx, sp_edges=sp_edges)
        if self.use_graph_branch:
            delta = delta + self.graph_conv(h, adj_rel, sp_edges=sp_edges)
        x = x + delta
        x = x + self.ffn(self.norm2(x))
        return x


class EventToTileCrossAttention(nn.Module):
    """Dual-axis Event Stream (B, T, D) -> Tile Stream (B, 34, D) Algebraic Cross-Attention.

    Query tile `i` attends to game event `t` (tile `tile_t`) with learnable algebraic
    cross-attention bias `cross_rel_bias[h, rel_idx[i, tile_t]]` — strictly S3-equivariant!
    """

    def __init__(self, d_model: int, num_heads: int, event_feat_dim: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.evt_proj = nn.Sequential(
            nn.Linear(event_feat_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # S3-equivariant tile-type embedding for event tile (digits 1..9 shared, honors 1..7, pad=0)
        self.evt_rank_emb = nn.Embedding(11, d_model)   # 0..8=1..9, 9=honor, 10=no-tile/pad
        self.evt_honor_emb = nn.Embedding(9, d_model)   # 0=num, 1..7=honors, 8=pad
        self.evt_norm = RMSNorm(d_model)

        self.q_norm_in = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

        # 15 algebraic relations + 1 class (idx 15) for non-tile events (e.g. reach/pad)
        self.cross_rel_bias = nn.Parameter(torch.zeros(num_heads, NUM_ALGEBRAIC_RELS + 1))

    def forward(
        self,
        tile_x: torch.Tensor,
        event_feats: torch.Tensor,
        event_tiles: torch.Tensor,
        event_mask: torch.Tensor,
        rel_idx_padded: torch.Tensor,
        rank_idx_padded: torch.Tensor,
        honor_idx_padded: torch.Tensor,
    ) -> torch.Tensor:
        B, N, D = tile_x.shape
        T = event_feats.shape[1]

        # Build S3-equivariant event tokens
        et = event_tiles.clamp(0, 34)
        evt_tok = (
            self.evt_proj(event_feats)
            + self.evt_rank_emb(rank_idx_padded[et])
            + self.evt_honor_emb(honor_idx_padded[et])
        )
        evt_tok = self.evt_norm(evt_tok)

        q = self.q_proj(self.q_norm_in(tile_x)).view(B, N, self.num_heads, self.head_dim)
        kv = self.kv_proj(evt_tok).view(B, T, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)

        q = self.q_norm(q).transpose(1, 2)  # (B, H, 34, d_h)
        k = self.k_norm(k).transpose(1, 2)  # (B, H, T, d_h)
        v = v.transpose(1, 2)

        # Algebraic relation between each query tile (0..33) and each event's tile (0..34)
        # rel_idx_padded: (34, 35) -> gather along dim 1 using et: (B, 34, T)
        rel_qt = rel_idx_padded[:, et].permute(1, 0, 2)  # (B, 34, T)
        # bias: (B, H, 34, T)
        bias = self.cross_rel_bias[:, rel_qt].permute(1, 0, 2, 3).to(q.dtype)

        # Mask out padded events; guard all-empty event sequences safely
        has_any = event_mask.any(dim=-1, keepdim=True)  # (B, 1)
        safe_mask = event_mask | (~has_any & (torch.arange(T, device=event_mask.device).unsqueeze(0) == 0))
        mask_bias = torch.where(
            safe_mask[:, None, None, :],
            torch.zeros(1, device=tile_x.device, dtype=q.dtype),
            torch.tensor(-1e4, device=tile_x.device, dtype=q.dtype),
        )
        attn_bias = bias + mask_bias

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out) * self.gate
        # Zero out contribution for batches with truly zero events
        out = out * has_any.unsqueeze(-1).to(out.dtype)
        return tile_x + out


class ARTBackbone(nn.Module):
    """Pure S3-equivariant Algebraic Relational Transformer Encoder (returns (B, 34, D))."""

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        ffn_mult: float = 2.5,
        dropout: float = 0.0,
        use_graph_branch: bool = True,
        use_event_stream: bool = False,
        event_feat_dim: int = 16,
        edge_channels: int = 0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model

        # Pointwise per-tile stem (strictly S3-equivariant!)
        self.stem = nn.Sequential(
            nn.Linear(in_channels, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Strictly S3-equivariant positional embeddings (NO suit ID embedding!)
        self.rank_emb = nn.Embedding(10, d_model)   # 0..8 shared across Man/Pin/Sou, 9=honor
        self.honor_emb = nn.Embedding(8, d_model)   # 0=number tile, 1..7=E,S,W,N,P,F,C

        # Static precomputed buffers
        rel_idx, sym5_idx = build_algebraic_relation_matrix()
        adj_rel = build_graph_adjacencies()
        rank_idx, honor_idx = build_tile_type_indices()
        self.register_buffer("rel_idx", rel_idx)
        self.register_buffer("sym5_idx", sym5_idx)
        self.register_buffer("adj_rel", adj_rel)
        self.register_buffer("rank_idx", rank_idx)
        self.register_buffer("honor_idx", honor_idx)

        # Padded indices for event stream (index 34 -> non-tile / pad)
        rel_pad = torch.full((NUM_TILES, NUM_TILES + 1), NUM_ALGEBRAIC_RELS, dtype=torch.long)
        rel_pad[:, :NUM_TILES] = rel_idx
        self.register_buffer("rel_idx_padded", rel_pad)
        self.register_buffer("rank_idx_padded", torch.cat([rank_idx, torch.tensor([10], dtype=torch.long)]))
        self.register_buffer("honor_idx_padded", torch.cat([honor_idx, torch.tensor([8], dtype=torch.long)]))

        self.blocks = nn.ModuleList(
            [
                ARTBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    use_graph_branch=use_graph_branch,
                    edge_channels=edge_channels,
                )
                for _ in range(num_layers)
            ]
        )

        self.use_event_stream = use_event_stream
        if use_event_stream:
            # Place dual-axis cross-attention at midpoint and final layer
            self.event_cross_mid = EventToTileCrossAttention(d_model, num_heads, event_feat_dim, dropout)
            self.event_cross_end = EventToTileCrossAttention(d_model, num_heads, event_feat_dim, dropout)
            self.mid_idx = max(0, num_layers // 2 - 1)

        self.final_norm = RMSNorm(d_model)

    def forward(
        self,
        obs: torch.Tensor,
        event_feats: torch.Tensor | None = None,
        event_tiles: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
        sp_edges: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # obs: (B, C, 34) -> (B, 34, C)
        x = obs.transpose(1, 2)
        x = self.stem(x) + self.rank_emb(self.rank_idx) + self.honor_emb(self.honor_idx)

        has_events = (
            self.use_event_stream
            and event_feats is not None
            and event_tiles is not None
            and event_mask is not None
        )
        for idx, blk in enumerate(self.blocks):
            x = blk(x, self.rel_idx, self.sym5_idx, self.adj_rel, sp_edges=sp_edges)
            if has_events and idx == self.mid_idx:
                x = self.event_cross_mid(
                    x,
                    event_feats,
                    event_tiles,
                    event_mask,
                    self.rel_idx_padded,
                    self.rank_idx_padded,
                    self.honor_idx_padded,
                )

        if has_events:
            x = self.event_cross_end(
                x,
                event_feats,
                event_tiles,
                event_mask,
                self.rel_idx_padded,
                self.rank_idx_padded,
                self.honor_idx_padded,
            )
        return self.final_norm(x)


class S3InvariantPool(nn.Module):
    """Strictly S3-invariant global pooling of (B, 34, D) -> (B, out_dim)."""

    def __init__(self, d_model: int, out_dim: int):
        super().__init__()
        # Features: [suit_mean_of_mean, suit_max_of_mean, suit_mean_of_max, honor_mean, honor_max] = 5*D
        self.proj = nn.Sequential(
            nn.Linear(5 * d_model, out_dim),
            RMSNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.SiLU(),
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h: (B, 34, D)
        suits = h[:, :27, :].view(h.shape[0], 3, 9, h.shape[2])  # (B, 3, 9, D)
        suit_mean = suits.mean(dim=2)  # (B, 3, D) — equivariant across 3 suits
        suit_max = suits.amax(dim=2)   # (B, 3, D)

        # Symmetric aggregations over the 3 suits (strictly S3-invariant!)
        s_mm = suit_mean.mean(dim=1)
        s_mx = suit_mean.amax(dim=1)
        s_xm = suit_max.mean(dim=1)

        honors = h[:, 27:, :]          # (B, 7, D) — fixed under S3
        h_mean = honors.mean(dim=1)
        h_max = honors.amax(dim=1)

        g = self.proj(torch.cat([s_mm, s_mx, s_xm, h_mean, h_max], dim=-1))
        return g, suit_mean


class AlgebraicRelationalTransformer(nn.Module):
    """Full Algebraic Relational Transformer (ART) with decomposed heads & calibration probes."""

    def __init__(self, cfg: ARTConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        self.backbone = ARTBackbone(
            in_channels=cfg.in_channels,
            d_model=D,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            ffn_mult=cfg.ffn_mult,
            dropout=cfg.dropout,
            use_graph_branch=cfg.use_graph_branch,
            use_event_stream=cfg.use_event_stream,
            event_feat_dim=cfg.event_feat_dim,
            edge_channels=cfg.edge_channels,
        )

        self.global_pool = S3InvariantPool(D, D)

        # 1. Strictly S3-equivariant Decomposed Policy Head (46 actions)
        #    0..33: per-tile shared projection on [tile_tok_i, global_latent]
        self.discard_head = nn.Sequential(
            nn.Linear(2 * D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        #    34..36 (5mr, 5pr, 5sr): shared across suits on [tok_5s, suit_mean_s, global_latent]
        self.aka_discard_head = nn.Sequential(
            nn.Linear(3 * D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        #    37..45: global actions from S3-invariant global_latent
        self.global_action_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, cfg.action_dim - 37),
        )

        # 2. Distributional Rank-Utility Critic (C51 over [-1, 1]) + 4-Class Final Rank Head
        self.register_buffer("value_support", torch.linspace(-1.0, 1.0, cfg.num_atoms))
        self.dist_value_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, cfg.num_atoms),
        )
        self.rank_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 4),
        )

        # 3. Auxiliary Calibration Probes (all strictly S3-equivariant / invariant!)
        self.use_aux_probes = cfg.use_aux_probes
        if cfg.use_aux_probes:
            # Per-tile immediate deal-in risk & expected point loss
            self.risk_head = nn.Sequential(
                nn.Linear(2 * D, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 2),  # [risk_logit, pts_raw]
            )
            # Opponent tenpai rate (3 opponents, S3-invariant)
            self.belief_tenpai_head = nn.Sequential(
                nn.Linear(D, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 3),
            )
            # Opponent concealed hand distribution (3 opponents x 34 tiles, S3-equivariant)
            self.belief_hand_head = nn.Sequential(
                nn.Linear(2 * D, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 3),
            )

        # 4. V5 Zero-Initialized Residual Exact Endgame & Rank-Flip Injection
        #    At step 0 after loading v4_dagger.pt (strict=False), output is BIT-FOR-BIT identical!
        self.endgame_global_dim = cfg.endgame_global_dim
        self.endgame_tile_dim = cfg.endgame_tile_dim
        if cfg.endgame_global_dim > 0:
            self.eg_global_res = nn.Sequential(
                nn.Linear(cfg.endgame_global_dim, D),
                nn.SiLU(),
                nn.Linear(D, D),
            )
            nn.init.zeros_(self.eg_global_res[-1].weight)
            nn.init.zeros_(self.eg_global_res[-1].bias)

            self.eg_action_res = nn.Sequential(
                nn.Linear(cfg.endgame_global_dim + D, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, cfg.action_dim - 37),
            )
            nn.init.zeros_(self.eg_action_res[-1].weight)
            nn.init.zeros_(self.eg_action_res[-1].bias)

        if cfg.endgame_tile_dim > 0:
            self.eg_tile_res = nn.Sequential(
                nn.Linear(cfg.endgame_tile_dim + cfg.endgame_global_dim, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 1),
            )
            nn.init.zeros_(self.eg_tile_res[-1].weight)
            nn.init.zeros_(self.eg_tile_res[-1].bias)

            self.eg_aka_res = nn.Sequential(
                nn.Linear(cfg.endgame_tile_dim + cfg.endgame_global_dim, D // 2),
                nn.SiLU(),
                nn.Linear(D // 2, 1),
            )
            nn.init.zeros_(self.eg_aka_res[-1].weight)
            nn.init.zeros_(self.eg_aka_res[-1].bias)

    def forward(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        event_feats: torch.Tensor | None = None,
        event_tiles: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
        sp_edges: torch.Tensor | None = None,
        eg_global: torch.Tensor | None = None,
        eg_tile: torch.Tensor | None = None,
        mask_value: float = -1e9,
    ) -> ModelOutput:
        h = self.backbone(
            obs,
            event_feats=event_feats,
            event_tiles=event_tiles,
            event_mask=event_mask,
            sp_edges=sp_edges,
        )  # (B, 34, D)
        g, suit_mean = self.global_pool(h)  # g: (B, D), suit_mean: (B, 3, D)
        if self.endgame_global_dim > 0 and eg_global is not None:
            g = g + self.eg_global_res(eg_global.to(g.dtype))

        B, N, D = h.shape
        g_exp = g.unsqueeze(1).expand(B, N, D)
        hg = torch.cat([h, g_exp], dim=-1)  # (B, 34, 2D)

        # Policy logits (46)
        discard_logits = self.discard_head(hg).squeeze(-1)  # (B, 34)
        five_tokens = h[:, [4, 13, 22], :]  # (B, 3, D) — 5m, 5p, 5s
        aka_in = torch.cat([five_tokens, suit_mean, g.unsqueeze(1).expand(B, 3, D)], dim=-1)
        aka_logits = self.aka_discard_head(aka_in).squeeze(-1)  # (B, 3)
        global_logits = self.global_action_head(g)  # (B, 9)

        if self.endgame_global_dim > 0 and eg_global is not None:
            eg_g = eg_global.to(g.dtype)
            global_logits = global_logits + self.eg_action_res(torch.cat([eg_g, g], dim=-1))
            if self.endgame_tile_dim > 0 and eg_tile is not None:
                eg_t = eg_tile.transpose(1, 2).to(g.dtype)  # (B, 34, K_t)
                eg_g_exp = eg_g.unsqueeze(1).expand(B, N, self.endgame_global_dim)
                eg_tg = torch.cat([eg_t, eg_g_exp], dim=-1)
                discard_logits = discard_logits + self.eg_tile_res(eg_tg).squeeze(-1)
                aka_logits = aka_logits + self.eg_aka_res(eg_tg[:, [4, 13, 22], :]).squeeze(-1)

        raw_logits = torch.cat([discard_logits, aka_logits, global_logits], dim=-1)
        if legal_mask is not None:
            policy_logits = raw_logits.masked_fill(~legal_mask, mask_value)
        else:
            policy_logits = raw_logits

        # Distributional C51 value & 4-rank head
        dist_logits = self.dist_value_head(g)
        dist_probs = F.softmax(dist_logits, dim=-1)
        value = (dist_probs * self.value_support).sum(dim=-1)
        rank_logits = self.rank_head(g)

        risk_logits = None
        risk_pts = None
        belief_tenpai = None
        belief_hand = None
        if self.use_aux_probes:
            r_out = self.risk_head(hg)  # (B, 34, 2)
            risk_logits = r_out[..., 0]
            risk_pts = F.softplus(r_out[..., 1])
            belief_tenpai = self.belief_tenpai_head(g)  # (B, 3)
            belief_hand = self.belief_hand_head(hg).transpose(1, 2)  # (B, 3, 34)

        return ModelOutput(
            policy_logits=policy_logits,
            raw_policy_logits=raw_logits,
            value=value,
            dist_value_logits=dist_logits,
            rank_logits=rank_logits,
            risk_logits=risk_logits,
            risk_pts=risk_pts,
            belief_tenpai_logits=belief_tenpai,
            belief_hand_logits=belief_hand,
            latent=g,
        )
