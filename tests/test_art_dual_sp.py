"""Strict 6-permutation S3 equivariance & real-env feature tests for ART-Dual-SP.

Verifies:
  1. ART-Dual-SP (C=216, d=192, 6L, 6H, AlgebraicGraphConv, Dual-Axis Event Stream,
     6-channel 34x34 Dynamic SP Edge Tensor) is strictly S3-equivariant across all 6
     suit permutations (error < 1e-5) for policy, risk, hand belief, and invariant
     for value, dist_value, rank, and tenpai belief.
  2. `encode_observation_v3_and_edges` produces finite, rich defense & dynamic SP edge
     features in real mid-game / opponent-riichi states.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import C_OBS_V3, K_SP_EDGES, encode_events, encode_observation_v3_and_edges
from env.riichi_env import RiichiMahjongEnv, RuleShantenBot
from models.algebraic_rel import (
    ALL_S3_PERMS,
    permute_actions_s3,
    permute_edges_s3,
    permute_event_tiles_s3,
    permute_obs_s3,
)
from models.art_net import AlgebraicRelationalTransformer, ARTConfig


def build_art_dual_sp(
    d_model: int = 192, num_layers: int = 6, num_heads: int = 6, use_event_stream: bool = True
) -> AlgebraicRelationalTransformer:
    return AlgebraicRelationalTransformer(
        ARTConfig(
            in_channels=C_OBS_V3,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_mult=2.4,
            dropout=0.0,
            action_dim=46,
            num_atoms=51,
            use_graph_branch=True,
            use_event_stream=use_event_stream,
            event_feat_dim=16,
            edge_channels=K_SP_EDGES,
            use_aux_probes=True,
        )
    )


def test_art_dual_sp_strict_s3_equivariance_all_6_perms():
    torch.manual_seed(42)
    model = build_art_dual_sp(d_model=192, num_layers=6, num_heads=6, use_event_stream=True).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 3.0e6 <= n_params <= 4.3e6, f"Expected 3.0M..4.3M params, got {n_params/1e6:.2f}M"

    B, T = 4, 128
    obs = torch.randn(B, C_OBS_V3, 34)
    edges = torch.rand(B, K_SP_EDGES, 34, 34)
    mask = torch.rand(B, 46) > 0.3
    mask[:, 45] = True
    ef = torch.randn(B, T, 16)
    et = torch.randint(0, 35, (B, T))
    em = torch.arange(T).unsqueeze(0) < torch.tensor([[12], [95], [0], [128]])

    with torch.inference_mode():
        base = model(obs, legal_mask=mask, event_feats=ef, event_tiles=et, event_mask=em, sp_edges=edges)
        max_pol_err = 0.0
        max_val_err = 0.0
        for perm in ALL_S3_PERMS:
            out_p = model(
                permute_obs_s3(obs, perm),
                legal_mask=permute_actions_s3(mask, perm),
                event_feats=ef,
                event_tiles=permute_event_tiles_s3(et, perm),
                event_mask=em,
                sp_edges=permute_edges_s3(edges, perm),
            )
            pol_err = (out_p.raw_policy_logits - permute_actions_s3(base.raw_policy_logits, perm)).abs().max().item()
            val_err = (out_p.value - base.value).abs().max().item()
            max_pol_err = max(max_pol_err, pol_err)
            max_val_err = max(max_val_err, val_err)

            assert pol_err < 1e-6, f"Policy S3 error too large for {perm}: {pol_err}"
            assert val_err < 1e-6, f"Value S3 error too large for {perm}: {val_err}"
            assert torch.allclose(out_p.dist_value_logits, base.dist_value_logits, atol=1e-6)
            assert torch.allclose(out_p.rank_logits, base.rank_logits, atol=1e-6)
            assert torch.allclose(out_p.belief_tenpai_logits, base.belief_tenpai_logits, atol=1e-6)
            assert torch.allclose(out_p.risk_logits, permute_obs_s3(base.risk_logits, perm), atol=1e-6)
            assert torch.allclose(out_p.risk_pts, permute_obs_s3(base.risk_pts, perm), atol=1e-6)
            assert torch.allclose(out_p.belief_hand_logits, permute_obs_s3(base.belief_hand_logits, perm), atol=1e-6)

    print(
        f"ART-Dual-SP T=128 ({n_params/1e6:.3f}M params) 6-perm S3 test PASSED! "
        f"max_pol_err={max_pol_err:.2e}, max_val_err={max_val_err:.2e}"
    )


def test_structured_rank_score_oracle_critic_s3_invariance():
    from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig
    torch.manual_seed(7)
    critic = AsymmetricOracleCritic(OracleCriticConfig(obs_channels=C_OBS_V3, oracle_channels=24, d_model=160)).eval()
    obs = torch.randn(4, C_OBS_V3, 34)
    ora = torch.randn(4, 24, 34)
    w_avoid4 = torch.tensor([1.40, 0.60, 0.00, -2.20])
    with torch.inference_mode():
        rl0, rp0, sc0 = critic.forward_structured(obs, ora)
        u0 = critic.compute_utility(rp0, sc0, w_avoid4, score_alpha=0.10)
        for perm in ALL_S3_PERMS:
            rl1, rp1, sc1 = critic.forward_structured(permute_obs_s3(obs, perm), permute_obs_s3(ora, perm))
            u1 = critic.compute_utility(rp1, sc1, w_avoid4, score_alpha=0.10)
            assert (rl1 - rl0).abs().max().item() < 1e-6
            assert (sc1 - sc0).abs().max().item() < 1e-6
            assert (u1 - u0).abs().max().item() < 1e-6


def test_real_env_v3_obs_and_sp_edges_equivariance():
    env = RiichiMahjongEnv(max_kyoku=8, seed=123)
    bots = [RuleShantenBot(defense=True, seed=i) for i in range(4)]
    actor, mask = env.reset(seed=123)
    # Step 60 moves into a rich mid-game state with rivers, tedashi, maybe riichi
    for _ in range(60):
        if env.done:
            break
        a = bots[actor].act(env, actor, mask)
        actor, mask, _, _ = env.step(a)

    obs, edges = encode_observation_v3_and_edges(env, actor, mask)
    ef, et, em = encode_events(env, actor)
    assert obs.shape == (C_OBS_V3, 34)
    assert edges.shape == (K_SP_EDGES, 34, 34)
    assert np.all(np.isfinite(obs)) and np.all(np.isfinite(edges))
    # Verify non-trivial SP edges and unseen one-hot channels
    assert edges[0].sum() > 0, "Expected non-empty req_keep SP edges in mid-game!"
    assert np.allclose(obs[186:191].sum(axis=0), 1.0), "Unseen count one-hot must sum to 1 per tile!"

    model = build_art_dual_sp().eval()
    obs_t = torch.from_numpy(obs).unsqueeze(0)
    edg_t = torch.from_numpy(edges).unsqueeze(0)
    mk_t = torch.from_numpy(mask).unsqueeze(0)
    ef_t, et_t, em_t = torch.from_numpy(ef).unsqueeze(0), torch.from_numpy(et).unsqueeze(0), torch.from_numpy(em).unsqueeze(0)
    with torch.inference_mode():
        o0 = model(obs_t, legal_mask=mk_t, event_feats=ef_t, event_tiles=et_t, event_mask=em_t, sp_edges=edg_t)
        for perm in ALL_S3_PERMS:
            o1 = model(
                permute_obs_s3(obs_t, perm),
                legal_mask=permute_actions_s3(mk_t, perm),
                event_feats=ef_t,
                event_tiles=permute_event_tiles_s3(et_t, perm),
                event_mask=em_t,
                sp_edges=permute_edges_s3(edg_t, perm),
            )
            err = (o1.raw_policy_logits - permute_actions_s3(o0.raw_policy_logits, perm)).abs().max().item()
            assert err < 1e-5, f"Real-env S3 equivariance error={err}"
