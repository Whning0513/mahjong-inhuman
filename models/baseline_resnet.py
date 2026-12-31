"""Faithful Mortal v4 1D-ResNet + CBAM ChannelAttention Baseline.

Architecture matches `/data3/whn/Project-mjhPR/04_共用资源/模型/待确认归属/mortal_582500.pth`
down to exact layer names and tensor shapes:
  - Input: (B, in_channels, 34)  [in_channels=1012 for Mortal v4, 128 for self-contained benchmark]
  - Stem: Conv1d(in_channels, conv_channels, kernel_size=3, padding=1, bias=False)
  - Body: num_blocks x ResBlock(BN-Mish-Conv3-BN-Mish-Conv3 + CBAM ChannelAttention)
  - Head: BN-Mish-Conv1d(conv_channels, 32, k=3, p=1)-Mish-Flatten(1088)-Linear(1088, latent_dim)
  - Dueling DQN head (Linear(latent_dim, 47)) + Rank Aux head (Linear(latent_dim, 4, bias=False))
  - Plus optional distributional value / risk / belief heads for fair A/B ablations against ART.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from .art_net import ModelOutput


@dataclass
class ResNetConfig:
    in_channels: int = 128
    conv_channels: int = 192
    num_blocks: int = 12
    latent_dim: int = 512
    action_dim: int = 46
    num_atoms: int = 51
    ca_reduction: int = 16
    use_aux_probes: bool = True
    mortal_v4_exact: bool = False  # True -> 1012 in, 192 ch, 40 blocks, 1024 latent


class ChannelAttention(nn.Module):
    """CBAM-style 1D Channel Attention matching Mortal v4 `ca.shared_mlp`."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.Mish(inplace=True),
            nn.Linear(hidden, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = x.mean(dim=-1)
        max_pool = x.amax(dim=-1)
        scale = torch.sigmoid(self.shared_mlp(avg_pool) + self.shared_mlp(max_pool)).unsqueeze(-1)
        return x * scale


class ResBlock1D(nn.Module):
    """Pre-activation 1D Residual Block + Channel Attention matching Mortal v4."""

    def __init__(self, channels: int, ca_reduction: int = 16, bn_eps: float = 1e-3):
        super().__init__()
        self.res_unit = nn.Sequential(
            nn.BatchNorm1d(channels, momentum=0.01, eps=bn_eps),
            nn.Mish(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels, momentum=0.01, eps=bn_eps),
            nn.Mish(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
        )
        self.ca = ChannelAttention(channels, reduction=ca_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.res_unit(x)
        out = self.ca(out)
        return x + out


class MortalEncoder(nn.Module):
    """Exact Mortal v4 encoder structure (`encoder.net.*`)."""

    def __init__(
        self,
        in_channels: int,
        conv_channels: int,
        num_blocks: int,
        latent_dim: int,
        ca_reduction: int = 16,
        bn_eps: float = 1e-3,
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv1d(in_channels, conv_channels, kernel_size=3, padding=1, bias=False)
        ]
        for _ in range(num_blocks):
            layers.append(ResBlock1D(conv_channels, ca_reduction=ca_reduction, bn_eps=bn_eps))
        layers.extend(
            [
                nn.BatchNorm1d(conv_channels, momentum=0.01, eps=bn_eps),
                nn.Mish(inplace=True),
                nn.Conv1d(conv_channels, 32, kernel_size=3, padding=1, bias=True),
                nn.Mish(inplace=True),
                nn.Flatten(start_dim=1),
                nn.Linear(32 * 34, latent_dim),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MortalBrainWrapper(nn.Module):
    """Exact Mortal v4 Brain (`encoder.*` followed by Mish activation on phi)."""

    def __init__(
        self,
        in_channels: int,
        conv_channels: int,
        num_blocks: int,
        latent_dim: int,
        ca_reduction: int = 16,
        bn_eps: float = 1e-3,
    ):
        super().__init__()
        self.encoder = MortalEncoder(
            in_channels, conv_channels, num_blocks, latent_dim, ca_reduction, bn_eps=bn_eps
        )
        self.actv = nn.Mish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.actv(self.encoder(x))


class DuelingDQNHead(nn.Module):
    """Exact Mortal v4 DQN head (`net`: [V (1), Advantage (46)] = 47 dims!)."""

    def __init__(self, latent_dim: int, action_dim: int = 46):
        super().__init__()
        self.action_dim = action_dim
        self.net = nn.Linear(latent_dim, 1 + action_dim)

    def forward(self, h: torch.Tensor, legal_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        v, adv = self.net(h).split((1, self.action_dim), dim=-1)
        val = v.squeeze(-1)
        if legal_mask is not None:
            mask_f = legal_mask.to(adv.dtype)
            denom = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mean_adv = (adv * mask_f).sum(dim=-1, keepdim=True) / denom
            q = v + (adv - mean_adv)
        else:
            q = v + (adv - adv.mean(dim=-1, keepdim=True))
        return q, val


class AuxRankHead(nn.Module):
    """Exact key wrapper (`net.weight`) to strictly load `ckpt['aux_net']`."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Linear(latent_dim, 4, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class MortalResNetBaseline(nn.Module):
    """1D-ResNet + CBAM Baseline with full Mortal v4 checkpoint compatibility and unified ModelOutput."""

    def __init__(self, cfg: ResNetConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.mortal_v4_exact:
            in_ch, conv_ch, n_blk, lat_dim = 1012, 192, 40, 1024
        else:
            in_ch, conv_ch, n_blk, lat_dim = cfg.in_channels, cfg.conv_channels, cfg.num_blocks, cfg.latent_dim

        self.mortal = MortalBrainWrapper(in_ch, conv_ch, n_blk, lat_dim, cfg.ca_reduction)
        self.current_dqn = DuelingDQNHead(lat_dim, cfg.action_dim)
        self.aux_net = AuxRankHead(lat_dim)

        # Distributional C51 value head aligned with Hanchan rank utility [-1, 1]
        self.register_buffer("value_support", torch.linspace(-1.0, 1.0, cfg.num_atoms))
        self.dist_value_head = nn.Linear(lat_dim, cfg.num_atoms)

        self.use_aux_probes = cfg.use_aux_probes
        if cfg.use_aux_probes:
            self.risk_head = nn.Linear(lat_dim, 34)
            self.risk_pts_head = nn.Linear(lat_dim, 34)
            self.belief_tenpai_head = nn.Linear(lat_dim, 3)
            self.belief_hand_head = nn.Linear(lat_dim, 3 * 34)

    def forward(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        event_feats: torch.Tensor | None = None,
        event_tiles: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
        mask_value: float = -1e9,
    ) -> ModelOutput:
        h = self.mortal(obs)
        raw_logits, dqn_v = self.current_dqn(h, legal_mask=legal_mask)
        if legal_mask is not None:
            policy_logits = raw_logits.masked_fill(~legal_mask, mask_value)
        else:
            policy_logits = raw_logits

        dist_logits = self.dist_value_head(h)
        dist_probs = F.softmax(dist_logits, dim=-1)
        value = (dist_probs * self.value_support).sum(dim=-1)
        rank_logits = self.aux_net(h)

        risk_logits = None
        risk_pts = None
        belief_tenpai = None
        belief_hand = None
        if self.use_aux_probes:
            risk_logits = self.risk_head(h)
            risk_pts = F.softplus(self.risk_pts_head(h))
            belief_tenpai = self.belief_tenpai_head(h)
            belief_hand = self.belief_hand_head(h).view(h.shape[0], 3, 34)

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
            latent=h,
        )


def load_mortal_v4_checkpoint(ckpt_path: str, map_location: str = "cpu") -> tuple[MortalResNetBaseline, dict[str, Any]]:
    """Strictly load a real Mortal v4 checkpoint (e.g., mortal_582500.pth) into MortalResNetBaseline."""
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    model = MortalResNetBaseline(ResNetConfig(mortal_v4_exact=True, use_aux_probes=False))
    model.mortal.load_state_dict(ckpt["mortal"], strict=True)
    model.current_dqn.load_state_dict(ckpt["current_dqn"], strict=True)
    model.aux_net.load_state_dict(ckpt["aux_net"], strict=True)
    return model, ckpt
