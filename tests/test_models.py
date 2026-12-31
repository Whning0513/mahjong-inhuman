"""Unit tests for ART S3 equivariance, Mortal v4 checkpoint loading, and C51 projection."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.algebraic_rel import (
    ALL_S3_PERMS,
    build_algebraic_relation_matrix,
    build_graph_adjacencies,
    permute_actions_s3,
    permute_event_tiles_s3,
    permute_obs_s3,
    suit_perm_tile_indices,
)
from models.art_net import AlgebraicRelationalTransformer, ARTConfig
from models.baseline_resnet import MortalResNetBaseline, ResNetConfig, load_mortal_v4_checkpoint
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig, c51_project_targets

MORTAL_CKPT = "/data3/whn/Project-mjhPR/04_共用资源/模型/待确认归属/mortal_582500.pth"


def test_algebraic_relation_matrix_s3_invariance():
    rel_idx, sym5_idx = build_algebraic_relation_matrix()
    adj = build_graph_adjacencies()
    # All 15 classes must be populated
    assert set(rel_idx.unique().tolist()) == set(range(15))
    assert set(sym5_idx.unique().tolist()) == set(range(5))
    for perm in ALL_S3_PERMS:
        p = suit_perm_tile_indices(perm)
        assert torch.equal(rel_idx[p][:, p], rel_idx)
        assert torch.equal(sym5_idx[p][:, p], sym5_idx)
        assert torch.allclose(adj[:, p][:, :, p], adj, atol=1e-6)


@pytest.mark.parametrize("use_graph_branch", [False, True])
def test_art_strict_s3_equivariance_obs_only(use_graph_branch: bool):
    torch.manual_seed(0)
    model = AlgebraicRelationalTransformer(
        ARTConfig(
            in_channels=128,
            d_model=128,
            num_layers=4,
            num_heads=4,
            use_graph_branch=use_graph_branch,
            use_event_stream=False,
            use_aux_probes=True,
        )
    ).eval()

    obs = torch.randn(4, 128, 34)
    mask = torch.rand(4, 46) > 0.3
    mask[:, 45] = True

    with torch.no_grad():
        base_out = model(obs, legal_mask=mask)
        for perm in ALL_S3_PERMS:
            obs_p = permute_obs_s3(obs, perm)
            mask_p = permute_actions_s3(mask, perm)
            out_p = model(obs_p, legal_mask=mask_p)

            expected_policy = permute_actions_s3(base_out.policy_logits, perm)
            expected_raw = permute_actions_s3(base_out.raw_policy_logits, perm)
            assert torch.allclose(out_p.raw_policy_logits, expected_raw, atol=1e-4), (
                f"raw_policy mismatch for {perm}: max_err={(out_p.raw_policy_logits - expected_raw).abs().max().item()}"
            )
            assert torch.allclose(out_p.policy_logits, expected_policy, atol=1e-4)

            # Invariant outputs
            assert torch.allclose(out_p.value, base_out.value, atol=1e-5)
            assert torch.allclose(out_p.dist_value_logits, base_out.dist_value_logits, atol=1e-4)
            assert torch.allclose(out_p.rank_logits, base_out.rank_logits, atol=1e-4)
            assert torch.allclose(out_p.belief_tenpai_logits, base_out.belief_tenpai_logits, atol=1e-4)

            # Tile-equivariant auxiliary probes
            assert torch.allclose(out_p.risk_logits, permute_obs_s3(base_out.risk_logits, perm), atol=1e-4)
            assert torch.allclose(out_p.risk_pts, permute_obs_s3(base_out.risk_pts, perm), atol=1e-4)
            assert torch.allclose(out_p.belief_hand_logits, permute_obs_s3(base_out.belief_hand_logits, perm), atol=1e-4)


def test_art_strict_s3_equivariance_with_event_stream():
    torch.manual_seed(1)
    model = AlgebraicRelationalTransformer(
        ARTConfig(
            in_channels=128,
            d_model=128,
            num_layers=4,
            num_heads=4,
            use_graph_branch=True,
            use_event_stream=True,
            use_aux_probes=True,
        )
    ).eval()

    B, T = 4, 32
    obs = torch.randn(B, 128, 34)
    mask = torch.rand(B, 46) > 0.3
    mask[:, 45] = True
    evt_feats = torch.randn(B, T, 16)
    evt_tiles = torch.randint(0, 35, (B, T))
    evt_mask = torch.arange(T).unsqueeze(0) < torch.tensor([[10], [25], [0], [32]])

    with torch.no_grad():
        base_out = model(obs, legal_mask=mask, event_feats=evt_feats, event_tiles=evt_tiles, event_mask=evt_mask)
        for perm in ALL_S3_PERMS:
            obs_p = permute_obs_s3(obs, perm)
            mask_p = permute_actions_s3(mask, perm)
            evt_tiles_p = permute_event_tiles_s3(evt_tiles, perm)
            out_p = model(obs_p, legal_mask=mask_p, event_feats=evt_feats, event_tiles=evt_tiles_p, event_mask=evt_mask)
            expected_raw = permute_actions_s3(base_out.raw_policy_logits, perm)
            assert torch.allclose(out_p.raw_policy_logits, expected_raw, atol=1e-4)
            assert torch.allclose(out_p.value, base_out.value, atol=1e-5)


def test_oracle_critic_strict_s3_invariance():
    torch.manual_seed(2)
    critic = AsymmetricOracleCritic(OracleCriticConfig()).eval()
    obs = torch.randn(4, 128, 34)
    oracle = torch.randn(4, 24, 34)
    with torch.no_grad():
        v0, d0, r0 = critic(obs, oracle)
        for perm in ALL_S3_PERMS:
            v1, d1, r1 = critic(permute_obs_s3(obs, perm), permute_obs_s3(oracle, perm))
            assert torch.allclose(v1, v0, atol=1e-5)
            assert torch.allclose(d1, d0, atol=1e-4)
            assert torch.allclose(r1, r0, atol=1e-4)


def test_baseline_resnet_breaks_s3_equivariance():
    """Confirm 1D-ResNet does NOT preserve S3 suit equivariance (architectural negative control)."""
    torch.manual_seed(3)
    baseline = MortalResNetBaseline(ResNetConfig(in_channels=128, conv_channels=64, num_blocks=2, latent_dim=128)).eval()
    obs = torch.randn(2, 128, 34)
    with torch.no_grad():
        out0 = baseline(obs)
        perm = (1, 2, 0)
        out1 = baseline(permute_obs_s3(obs, perm))
        err = (out1.raw_policy_logits - permute_actions_s3(out0.raw_policy_logits, perm)).abs().max().item()
        assert err > 1e-2, f"Expected 1D-ResNet to break S3 equivariance, got err={err}"


def test_c51_projection_preserves_expectation():
    support = torch.linspace(-1.0, 1.0, 51)
    returns = torch.tensor([-1.0, -0.35, 0.0, 0.35, 1.0, 0.1234])
    probs = c51_project_targets(returns, support)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(returns), atol=1e-6)
    recon = (probs * support).sum(dim=-1)
    assert torch.allclose(recon, returns, atol=1e-5)


@pytest.mark.skipif(not os.path.exists(MORTAL_CKPT), reason="Mortal v4 checkpoint not present")
def test_mortal_v4_checkpoint_strict_load():
    model, ckpt = load_mortal_v4_checkpoint(MORTAL_CKPT, map_location="cpu")
    model.eval()
    assert ckpt["steps"] == 582500
    obs = torch.randn(2, 1012, 34)
    mask = torch.ones(2, 46, dtype=torch.bool)
    with torch.no_grad():
        out = model(obs, legal_mask=mask)
    assert out.policy_logits.shape == (2, 46)
    assert out.rank_logits.shape == (2, 4)
    assert torch.isfinite(out.policy_logits).all()
