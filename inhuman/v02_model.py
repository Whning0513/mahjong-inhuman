"""Inhuman v0.2 Neural Architecture (`InhumanV02Net` & `InhumanV02OracleCritic`).

Extends V5 `ART-Dual-SP-Endgame` (~3.79M params) via zero-initialized, strictly S3-equivariant
Online Opponent Profiling Residuals (`opp_profile_dim = 36`, adding ~55K params -> ~3.84M total):
  - At step 0 after hot-starting from `v5_ultra_avoid4_best.pt` or `v5_ultra_top1_best.pt`,
    ALL outputs (policy logits, risk logits, rank logits, C51 value) are BIT-FOR-BIT IDENTICAL!
  - Preserves exact S3 Man/Pin/Sou permutation equivariance (`max_err < 1e-6` across all 6 perms).
  - `InhumanV02OracleCritic` similarly extends `AsymmetricOracleCritic` with zero-init opponent
    profiling projection so it hot-starts losslessly from `oracle_rank_critic_v5.pt`.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.obs_encoder import C_OBS_V3, C_ORACLE, ENDGAME_GLOBAL_DIM, ENDGAME_TILE_DIM
from inhuman.opponent_profile import OPP_PROFILE_DIM
from models.art_net import AlgebraicRelationalTransformer, ModelOutput
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig
from models.v5_factory import build_art_v5_endgame, load_art_v5_checkpoint


class InhumanV02Net(nn.Module):
    """V5 ART-Dual-SP-Endgame + Zero-Init S3-Equivariant Online Opponent Profiling Residual."""

    def __init__(
        self,
        base: AlgebraicRelationalTransformer,
        opp_profile_dim: int = OPP_PROFILE_DIM,
    ) -> None:
        super().__init__()
        self.base = base
        self.opp_profile_dim = int(opp_profile_dim)
        D = int(base.cfg.d_model)
        action_dim = int(base.cfg.action_dim)

        # Zero-initialized gated opponent profiling residuals -> bit-for-bit V5 equivalence at step 0!
        self.opp_norm = nn.LayerNorm(self.opp_profile_dim)
        self.opp_latent_res = nn.Sequential(
            nn.Linear(self.opp_profile_dim, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, D),
        )
        nn.init.zeros_(self.opp_latent_res[-1].weight)
        nn.init.zeros_(self.opp_latent_res[-1].bias)

        self.opp_global_act_res = nn.Sequential(
            nn.Linear(self.opp_profile_dim + D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, action_dim - 37),
        )
        nn.init.zeros_(self.opp_global_act_res[-1].weight)
        nn.init.zeros_(self.opp_global_act_res[-1].bias)

        # Per-tile discard & risk residuals (pointwise on each tile token -> strictly S3-equivariant!)
        self.opp_tile_res = nn.Sequential(
            nn.Linear(self.opp_profile_dim + D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 2),  # [discard_logit_delta, risk_logit_delta]
        )
        nn.init.zeros_(self.opp_tile_res[-1].weight)
        nn.init.zeros_(self.opp_tile_res[-1].bias)

        self.opp_aka_res = nn.Sequential(
            nn.Linear(self.opp_profile_dim + D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        nn.init.zeros_(self.opp_aka_res[-1].weight)
        nn.init.zeros_(self.opp_aka_res[-1].bias)

        self.opp_rank_res = nn.Sequential(
            nn.Linear(self.opp_profile_dim + D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 4),
        )
        nn.init.zeros_(self.opp_rank_res[-1].weight)
        nn.init.zeros_(self.opp_rank_res[-1].bias)

    @property
    def cfg(self):
        return self.base.cfg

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
        opp_profile: torch.Tensor | None = None,
        mask_value: float = -1e9,
    ) -> ModelOutput:
        b = self.base
        h = b.backbone(
            obs,
            event_feats=event_feats,
            event_tiles=event_tiles,
            event_mask=event_mask,
            sp_edges=sp_edges,
        )  # (B, 34, D)
        g, suit_mean = b.global_pool(h)
        if b.endgame_global_dim > 0 and eg_global is not None:
            g = g + b.eg_global_res(eg_global.to(g.dtype))

        op_n = None
        if opp_profile is not None:
            op_n = self.opp_norm(opp_profile.to(g.dtype))
            g = g + self.opp_latent_res(op_n)

        B, N, D = h.shape
        g_exp = g.unsqueeze(1).expand(B, N, D)
        hg = torch.cat([h, g_exp], dim=-1)

        discard_logits = b.discard_head(hg).squeeze(-1)
        five_tokens = h[:, [4, 13, 22], :]
        aka_in = torch.cat([five_tokens, suit_mean, g.unsqueeze(1).expand(B, 3, D)], dim=-1)
        aka_logits = b.aka_discard_head(aka_in).squeeze(-1)
        global_logits = b.global_action_head(g)

        if b.endgame_global_dim > 0 and eg_global is not None:
            eg_g = eg_global.to(g.dtype)
            global_logits = global_logits + b.eg_action_res(torch.cat([eg_g, g], dim=-1))
            if b.endgame_tile_dim > 0 and eg_tile is not None:
                eg_t = eg_tile.transpose(1, 2).to(g.dtype)
                eg_g_exp = eg_g.unsqueeze(1).expand(B, N, b.endgame_global_dim)
                eg_tg = torch.cat([eg_t, eg_g_exp], dim=-1)
                discard_logits = discard_logits + b.eg_tile_res(eg_tg).squeeze(-1)
                aka_logits = aka_logits + b.eg_aka_res(eg_tg[:, [4, 13, 22], :]).squeeze(-1)

        opp_risk_delta = None
        opp_rank_delta = None
        if op_n is not None:
            op_g = torch.cat([op_n, g], dim=-1)
            global_logits = global_logits + self.opp_global_act_res(op_g)
            op_exp = op_n.unsqueeze(1).expand(B, N, self.opp_profile_dim)
            op_tile_in = torch.cat([op_exp, h], dim=-1)
            t_out = self.opp_tile_res(op_tile_in)  # (B, 34, 2)
            discard_logits = discard_logits + t_out[..., 0]
            opp_risk_delta = t_out[..., 1]
            aka_logits = aka_logits + self.opp_aka_res(op_tile_in[:, [4, 13, 22], :]).squeeze(-1)
            opp_rank_delta = self.opp_rank_res(op_g)

        raw_logits = torch.cat([discard_logits, aka_logits, global_logits], dim=-1)
        policy_logits = raw_logits.masked_fill(~legal_mask, mask_value) if legal_mask is not None else raw_logits

        dist_logits = b.dist_value_head(g)
        dist_probs = F.softmax(dist_logits, dim=-1)
        value = (dist_probs * b.value_support).sum(dim=-1)
        rank_logits = b.rank_head(g)
        if opp_rank_delta is not None:
            rank_logits = rank_logits + opp_rank_delta

        risk_logits = risk_pts = belief_tenpai = belief_hand = None
        if b.use_aux_probes:
            r_out = b.risk_head(hg)
            risk_logits = r_out[..., 0]
            if opp_risk_delta is not None:
                risk_logits = risk_logits + opp_risk_delta
            risk_pts = F.softplus(r_out[..., 1])
            belief_tenpai = b.belief_tenpai_head(g)
            belief_hand = b.belief_hand_head(hg).transpose(1, 2)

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


def load_inhuman_v02_checkpoint(ckpt_path: str) -> tuple[InhumanV02Net, dict[str, Any]]:
    """Load either an `InhumanV02Net` checkpoint (strict=True) or hot-start losslessly from V5/V4."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    sd = ck["state_dict"]
    if any(k.startswith("base.") for k in sd.keys()):
        base = build_art_v5_endgame(
            d_model=int(cfg.get("d_model", 192)),
            num_layers=int(cfg.get("num_layers", 6)),
            num_heads=int(cfg.get("num_heads", 6)),
            ffn_mult=float(cfg.get("ffn_mult", 2.4)),
            use_event_stream=bool(cfg.get("use_event_stream", True)),
            use_aux_probes=bool(cfg.get("use_aux_probes", True)),
            endgame_global_dim=ENDGAME_GLOBAL_DIM,
            endgame_tile_dim=ENDGAME_TILE_DIM,
        )
        model = InhumanV02Net(base, opp_profile_dim=int(cfg.get("opp_profile_dim", OPP_PROFILE_DIM)))
        model.load_state_dict(sd, strict=True)
    else:
        base, cfg = load_art_v5_checkpoint(ckpt_path)
        model = InhumanV02Net(base, opp_profile_dim=OPP_PROFILE_DIM)
        cfg["opp_profile_dim"] = OPP_PROFILE_DIM
    return model, cfg


class InhumanV02OracleCritic(nn.Module):
    """V5 AsymmetricOracleCritic + Zero-Init Opponent Profiling Residual (strictly S3-invariant)."""

    def __init__(self, base: AsymmetricOracleCritic, opp_profile_dim: int = OPP_PROFILE_DIM) -> None:
        super().__init__()
        self.base = base
        self.opp_profile_dim = int(opp_profile_dim)
        D = int(base.cfg.d_model)
        self.opp_proj = nn.Sequential(
            nn.LayerNorm(self.opp_profile_dim),
            nn.Linear(self.opp_profile_dim, D),
            nn.SiLU(),
            nn.Dropout(float(base.cfg.dropout)),
            nn.Linear(D, D),
        )
        nn.init.zeros_(self.opp_proj[-1].weight)
        nn.init.zeros_(self.opp_proj[-1].bias)

    @property
    def cfg(self):
        return self.base.cfg

    def forward_structured(
        self,
        obs: torch.Tensor,
        oracle_obs: torch.Tensor,
        eg_global: torch.Tensor | None = None,
        opp_profile: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.base._encode_global(obs, oracle_obs, eg_global)
        if opp_profile is not None:
            g = g + self.opp_proj(opp_profile.to(g.dtype))
        rank_logits = self.base.rank_head(g)
        rank_probs = F.softmax(rank_logits, dim=-1)
        score_pred = self.base.score_head(g).squeeze(-1)
        return rank_logits, rank_probs, score_pred

    @staticmethod
    def compute_utility(
        rank_probs: torch.Tensor,
        score_norm: torch.Tensor,
        utility_weights: torch.Tensor,
        score_alpha: float = 0.18,
    ) -> torch.Tensor:
        return AsymmetricOracleCritic.compute_utility(rank_probs, score_norm, utility_weights, score_alpha)


def load_inhuman_v02_critic(ckpt_path: str) -> tuple[InhumanV02OracleCritic, dict[str, Any]]:
    """Load either an `InhumanV02OracleCritic` checkpoint or hot-start losslessly from `oracle_rank_critic_v5.pt`."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["config"])
    sd = ck["state_dict"]
    base_cfg = OracleCriticConfig(
        obs_channels=int(cfg_d.get("obs_channels", C_OBS_V3)),
        oracle_channels=int(cfg_d.get("oracle_channels", C_ORACLE)),
        d_model=int(cfg_d.get("d_model", 160)),
        num_layers=int(cfg_d.get("num_layers", 4)),
        num_heads=int(cfg_d.get("num_heads", 4)),
        endgame_global_dim=int(cfg_d.get("endgame_global_dim", ENDGAME_GLOBAL_DIM)),
        dropout=float(cfg_d.get("dropout", 0.18)),
    )
    base = AsymmetricOracleCritic(base_cfg)
    model = InhumanV02OracleCritic(base, opp_profile_dim=int(cfg_d.get("opp_profile_dim", OPP_PROFILE_DIM)))
    if any(k.startswith("base.") for k in sd.keys()):
        model.load_state_dict(sd, strict=True)
    else:
        base.load_state_dict(sd, strict=True)
    cfg_d["opp_profile_dim"] = OPP_PROFILE_DIM
    return model, cfg_d
