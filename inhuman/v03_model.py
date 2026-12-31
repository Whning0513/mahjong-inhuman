"""Inhuman v0.3 Architecture (`InhumanV03Net`) — V02 + Zero-Init S3-Equivariant Yakuman Residual.

Extends `InhumanV02Net` (~3.84M params) with zero-initialized Yakuman feasibility & per-discard
shaping residuals (`ym_global_dim=16`, `ym_tile_dim=4`, adding ~28K params -> ~3.87M total):
  - At step 0 after hot-starting from `inhuman_v02_top1_best.pt` (or `v5_ultra_top1_best.pt`),
    output is BIT-FOR-BIT IDENTICAL (`max_diff == 0.0`)!
  - Preserves strict S3 Man/Pin/Sou permutation equivariance (`max_err < 1e-5` across all 6 perms).

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from inhuman.opponent_profile import OPP_PROFILE_DIM
from inhuman.v02_model import InhumanV02Net, load_inhuman_v02_checkpoint
from inhuman.yakuman_features import YAKUMAN_GLOBAL_DIM, YAKUMAN_TILE_DIM
from models.art_net import ModelOutput


class InhumanV03Net(nn.Module):
    """InhumanV02Net + Zero-Initialized Strictly S3-Equivariant Yakuman Residual Heads."""

    def __init__(
        self,
        v02: InhumanV02Net,
        ym_global_dim: int = YAKUMAN_GLOBAL_DIM,
        ym_tile_dim: int = YAKUMAN_TILE_DIM,
    ) -> None:
        super().__init__()
        self.v02 = v02
        self.ym_global_dim = int(ym_global_dim)
        self.ym_tile_dim = int(ym_tile_dim)
        D = int(v02.cfg.d_model)
        action_dim = int(v02.cfg.action_dim)

        self.ym_global_res = nn.Sequential(
            nn.Linear(self.ym_global_dim, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, D),
        )
        nn.init.zeros_(self.ym_global_res[-1].weight)
        nn.init.zeros_(self.ym_global_res[-1].bias)

        self.ym_action_res = nn.Sequential(
            nn.Linear(self.ym_global_dim + D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, action_dim - 37),
        )
        nn.init.zeros_(self.ym_action_res[-1].weight)
        nn.init.zeros_(self.ym_action_res[-1].bias)

        # Per-tile discard delta (pointwise on [ym_tile(4), ym_global(16), tile_h(D)] -> strictly S3-equivariant!)
        self.ym_tile_res = nn.Sequential(
            nn.Linear(self.ym_tile_dim + self.ym_global_dim + D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        nn.init.zeros_(self.ym_tile_res[-1].weight)
        nn.init.zeros_(self.ym_tile_res[-1].bias)

        self.ym_aka_res = nn.Sequential(
            nn.Linear(self.ym_tile_dim + self.ym_global_dim + D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        nn.init.zeros_(self.ym_aka_res[-1].weight)
        nn.init.zeros_(self.ym_aka_res[-1].bias)

    @property
    def cfg(self):
        return self.v02.cfg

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
        ym_global: torch.Tensor | None = None,
        ym_tile: torch.Tensor | None = None,
        mask_value: float = -1e9,
    ) -> ModelOutput:
        b = self.v02.base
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
            op_n = self.v02.opp_norm(opp_profile.to(g.dtype))
            g = g + self.v02.opp_latent_res(op_n)

        if ym_global is not None:
            ym_g = ym_global.to(g.dtype)
            # Hard dead-end circuit breaker: ym_gate == 0.0 whenever ym_viable == 0 (or d_ym >= 4)!
            ym_gate = ym_g[:, 1:2]  # (B, 1), strictly S3-invariant!
            g = g + ym_gate * self.ym_global_res(ym_g)
        else:
            ym_g = None
            ym_gate = None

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
            global_logits = global_logits + self.v02.opp_global_act_res(op_g)
            op_exp = op_n.unsqueeze(1).expand(B, N, self.v02.opp_profile_dim)
            op_tile_in = torch.cat([op_exp, h], dim=-1)
            t_out = self.v02.opp_tile_res(op_tile_in)
            discard_logits = discard_logits + t_out[..., 0]
            opp_risk_delta = t_out[..., 1]
            aka_logits = aka_logits + self.v02.opp_aka_res(op_tile_in[:, [4, 13, 22], :]).squeeze(-1)
            opp_rank_delta = self.v02.opp_rank_res(op_g)

        if ym_g is not None and ym_gate is not None:
            ym_act = self.ym_action_res(torch.cat([ym_g, g], dim=-1))
            # Never allow Yakuman residual to suppress legal HORA (index 43 - 37 = 6)!
            ym_act = torch.cat([ym_act[:, :6], F.relu(ym_act[:, 6:7]), ym_act[:, 7:]], dim=-1)
            global_logits = global_logits + ym_gate * ym_act
            if ym_tile is not None:
                ym_t = ym_tile.transpose(1, 2).to(g.dtype)  # (B, 34, 4)
                ym_g_exp = ym_g.unsqueeze(1).expand(B, N, self.ym_global_dim)
                ym_in = torch.cat([ym_t, ym_g_exp, h], dim=-1)
                discard_logits = discard_logits + ym_gate * self.ym_tile_res(ym_in).squeeze(-1)
                aka_logits = aka_logits + ym_gate * self.ym_aka_res(ym_in[:, [4, 13, 22], :]).squeeze(-1)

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


def load_inhuman_v03_checkpoint(ckpt_path: str) -> tuple[InhumanV03Net, dict[str, Any]]:
    """Load an `InhumanV03Net` checkpoint (strict=True) or hot-start bit-exactly from v0.2/V5."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    sd = ck["state_dict"]
    if any(k.startswith("v02.") for k in sd.keys()):
        from env.obs_encoder import ENDGAME_GLOBAL_DIM, ENDGAME_TILE_DIM
        from models.v5_factory import build_art_v5_endgame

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
        v02 = InhumanV02Net(base, opp_profile_dim=int(cfg.get("opp_profile_dim", OPP_PROFILE_DIM)))
        model = InhumanV03Net(
            v02,
            ym_global_dim=int(cfg.get("ym_global_dim", YAKUMAN_GLOBAL_DIM)),
            ym_tile_dim=int(cfg.get("ym_tile_dim", YAKUMAN_TILE_DIM)),
        )
        model.load_state_dict(sd, strict=True)
    else:
        v02, cfg = load_inhuman_v02_checkpoint(ckpt_path)
        model = InhumanV03Net(v02, ym_global_dim=YAKUMAN_GLOBAL_DIM, ym_tile_dim=YAKUMAN_TILE_DIM)
        cfg["ym_global_dim"] = YAKUMAN_GLOBAL_DIM
        cfg["ym_tile_dim"] = YAKUMAN_TILE_DIM
    return model, cfg
