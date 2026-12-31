"""Asymmetric Full-Information Oracle Distributional Critic for low-variance RL.

During RL training, the Critic receives BOTH:
  - obs (B, C_OBS, 34): legal player observation
  - oracle_obs (B, C_ORACLE, 34): opponents' concealed hands, exact waits, remaining & top wall
while the Actor strictly sees only legal observations.
Uses the exact same S3-equivariant ART backbone and C51 Distributional Rank-Utility output head.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .art_net import ARTBackbone, S3InvariantPool


@dataclass
class OracleCriticConfig:
    obs_channels: int = 128
    oracle_channels: int = 24
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    ffn_mult: float = 2.0
    num_atoms: int = 51
    use_graph_branch: bool = True
    endgame_global_dim: int = 0
    dropout: float = 0.0


class AsymmetricOracleCritic(nn.Module):
    """Privileged-info Oracle Critic predicting:
      - Structured 4-rank probability distribution p = (p1, p2, p3, p4)
      - Normalized final score expectation s_hat = (final_score - 25000) / 10000
      - C51 distributional value (kept for backward compatibility)
    Modular utility for ANY rule set weights w = (w1, w2, w3, w4) and score alpha:
      U(p, s_hat; w, alpha) = sum_k w_k * p_k + alpha * s_hat
    """

    def __init__(self, cfg: OracleCriticConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = ARTBackbone(
            in_channels=cfg.obs_channels + cfg.oracle_channels,
            d_model=cfg.d_model,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            ffn_mult=cfg.ffn_mult,
            dropout=cfg.dropout,
            use_graph_branch=cfg.use_graph_branch,
            use_event_stream=False,
        )
        self.pool = S3InvariantPool(cfg.d_model, cfg.d_model)
        self.endgame_global_dim = cfg.endgame_global_dim
        if cfg.endgame_global_dim > 0:
            self.eg_proj = nn.Sequential(
                nn.Linear(cfg.endgame_global_dim, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
        self.head_drop = nn.Dropout(cfg.dropout)
        self.register_buffer("value_support", torch.linspace(-1.0, 1.0, cfg.num_atoms))
        self.dist_value_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, cfg.num_atoms),
        )
        self.rank_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 4),
        )
        self.score_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
        )

    def _encode_global(self, obs: torch.Tensor, oracle_obs: torch.Tensor, eg_global: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.cat([obs, oracle_obs], dim=1)
        h = self.backbone(x)
        g, _ = self.pool(h)
        if self.endgame_global_dim > 0 and eg_global is not None:
            g = g + self.eg_proj(eg_global.to(g.dtype))
        return self.head_drop(g)

    def forward(
        self, obs: torch.Tensor, oracle_obs: torch.Tensor, eg_global: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backward-compatible forward returning (c51_val (B,), dist_logits (B, 51), rank_logits (B, 4))."""
        g = self._encode_global(obs, oracle_obs, eg_global)
        dist_logits = self.dist_value_head(g)
        probs = F.softmax(dist_logits, dim=-1)
        val = (probs * self.value_support).sum(dim=-1)
        rank_logits = self.rank_head(g)
        return val, dist_logits, rank_logits

    def forward_structured(
        self, obs: torch.Tensor, oracle_obs: torch.Tensor, eg_global: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Structured V4/V5 forward returning (rank_logits (B, 4), rank_probs (B, 4), score_norm_pred (B,))."""
        g = self._encode_global(obs, oracle_obs, eg_global)
        rank_logits = self.rank_head(g)
        rank_probs = F.softmax(rank_logits, dim=-1)
        score_pred = self.score_head(g).squeeze(-1)
        return rank_logits, rank_probs, score_pred

    @staticmethod
    def compute_utility(
        rank_probs: torch.Tensor,
        score_norm: torch.Tensor,
        utility_weights: torch.Tensor,
        score_alpha: float = 0.10,
    ) -> torch.Tensor:
        """Compute modular rule-set utility U(p, s_hat; w) = sum_k w_k p_k + alpha * s_hat."""
        w = utility_weights.to(device=rank_probs.device, dtype=rank_probs.dtype)
        return (rank_probs * w.unsqueeze(0)).sum(dim=-1) + score_alpha * score_norm


def c51_project_targets(
    returns: torch.Tensor, support: torch.Tensor
) -> torch.Tensor:
    """Project scalar returns in [-1, 1] onto discrete C51 support atoms (two-hot linear projection)."""
    v_min = support[0]
    v_max = support[-1]
    n_atoms = support.numel()
    delta_z = (v_max - v_min) / (n_atoms - 1)

    tz = returns.clamp(v_min, v_max)
    b = (tz - v_min) / delta_z
    lo = b.floor().long()
    hi = b.ceil().long()
    lo = lo.clamp(0, n_atoms - 1)
    hi = hi.clamp(0, n_atoms - 1)

    target = torch.zeros((returns.shape[0], n_atoms), device=returns.device, dtype=returns.dtype)
    eq = lo == hi
    # When exact atom hit, assign full mass 1.0
    w_hi = torch.where(eq, torch.ones_like(b), b - lo.to(b.dtype))
    w_lo = torch.where(eq, torch.zeros_like(b), hi.to(b.dtype) - b)
    target.scatter_add_(1, lo.unsqueeze(1), w_lo.unsqueeze(1))
    target.scatter_add_(1, hi.unsqueeze(1), w_hi.unsqueeze(1))
    return target
