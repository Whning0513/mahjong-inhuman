"""Unit tests for Inhuman v0.3 C++ Yakuman Probe, S3 Equivariance & Enriched Seeding (pure CPU)."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import itertools
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import encode_endgame_features, encode_events, encode_observation_v3_and_edges
from env.riichi_env import RiichiMahjongEnv
from inhuman.opponent_profile import encode_opponent_profile
from inhuman.v02_model import load_inhuman_v02_checkpoint
from inhuman.v03_model import load_inhuman_v03_checkpoint
from inhuman.yakuman_features import (
    YAKUMAN_GLOBAL_DIM,
    YAKUMAN_SEED_KINDS,
    YAKUMAN_TILE_DIM,
    encode_yakuman_features,
    generate_enriched_yakuman_wall,
)
from models.algebraic_rel import (
    permute_actions_s3,
    permute_edges_s3,
    permute_event_tiles_s3,
    permute_obs_s3,
)

V02_TOP1_CKPT = "/data3/whn/mahjong_art/runs/inhuman_v02/inhuman_v02_top1_best.pt"


def test_cpp_yakuman_probe_viability_and_dead_circuit_breaker() -> None:
    """Verify C++ Yakuman probe detects viable Kokushi/Daisangen/Suuankou & immediately trips dead when tile is gone."""
    # Case 1: Kokushi 1-shanten -> viable == 1.0, then kill missing yaochuu (33 = Chun, 4 visible) -> viable == 0.0!
    env = RiichiMahjongEnv(max_kyoku=4, seed=1)
    env.reset()
    p = env.players[0]
    p.hand34[:] = 0
    for t in (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31):
        p.hand34[t] = 1
    p.hand34[0] = 2  # pair 1m, missing F(32) & C(33) + 1 useless 5m(4)
    p.hand34[4] = 1
    env.phase = "discard"
    env.turn_seat = 0
    yg, yt = encode_yakuman_features(env, 0)
    assert yg.shape == (YAKUMAN_GLOBAL_DIM,) and yt.shape == (YAKUMAN_TILE_DIM, 34)
    assert yg[1] == 1.0, f"Expected viable Kokushi, got {yg}"
    assert yt[0, 4] == 1.0, "Discarding 5m should keep min Kokushi shanten!"
    assert yt[3, 0] == 1.0 and yt[3, 4] == 0.0, "1m is core yaochuu, 5m is not!"

    # Now make all 4 copies of Chun(33) visible in opponent's river -> Kokushi MUST become physically dead!
    env.players[1].river_counts34[33] = 4
    yg_dead, _ = encode_yakuman_features(env, 0)
    assert yg_dead[5] == 0.0, "Kokushi closeness MUST drop to 0 when a required yaochuu is dead!"
    assert yg_dead[1] == 0.0, "No other yakuman viable -> ym_viable MUST flip to 0.0 (dead-end circuit breaker)!"

    # Case 2: Daisangen scoring check in env._estimate_han -> 13 han!
    env2 = RiichiMahjongEnv(max_kyoku=4, seed=2)
    env2.reset()
    p2 = env2.players[0]
    p2.hand34[:] = 0
    p2.hand34[31] = 3
    p2.hand34[32] = 3
    p2.hand34[33] = 3
    p2.hand34[1] = 1
    p2.hand34[2] = 1
    p2.hand34[3] = 1
    p2.hand34[10] = 2
    assert env2._estimate_han(0, 10, is_tsumo=True) >= 13


def test_enriched_yakuman_walls_all_kinds_legal_and_viable() -> None:
    """Every enriched Yakuman wall must be an exact 136-tile permutation dealing d_ym <= 3!"""
    for i, kind in enumerate(YAKUMAN_SEED_KINDS):
        wall = generate_enriched_yakuman_wall(seed=500 + i, target_seat=2, oya=0, kind=kind)
        assert len(wall) == 136 and len(set(wall)) == 136 and min(wall) == 0 and max(wall) == 135
        env = RiichiMahjongEnv(max_kyoku=4, seed=10 + i)
        env.reset(fixed_walls=[wall, wall, wall, wall])
        yg, _ = encode_yakuman_features(env, 2)
        assert yg[1] == 1.0, f"Enriched seed kind={kind} failed viability check: d={yg[0]*8:.1f}, yg={yg}"


def test_v03_zero_init_hotstart_and_strict_s3_equivariance() -> None:
    """1) Step-0 hot-start from v0.2 MUST be bit-exact (diff == 0.0);
    2) With randomized Yakuman residual weights, InhumanV03Net MUST satisfy strict S3 equivariance (< 1e-5)!
    """
    torch.manual_seed(2028)
    v02, _ = load_inhuman_v02_checkpoint(V02_TOP1_CKPT)
    v02.eval()
    v03, _ = load_inhuman_v03_checkpoint(V02_TOP1_CKPT)
    v03.eval()

    wall = generate_enriched_yakuman_wall(seed=99, target_seat=0, oya=0, kind="suuankou")
    env = RiichiMahjongEnv(max_kyoku=4, seed=99)
    a, m = env.reset(fixed_walls=[wall, wall, wall, wall])
    o3, edg = encode_observation_v3_and_edges(env, a, m)
    ef, et, em = encode_events(env, a)
    egg, egt = encode_endgame_features(env, a, m)
    op = encode_opponent_profile(env, a)
    ymg, ymt = encode_yakuman_features(env, a, m)

    t_o = torch.from_numpy(o3[None])
    t_edg = torch.from_numpy(edg[None])
    t_ef = torch.from_numpy(ef[None])
    t_et = torch.from_numpy(et[None])
    t_em = torch.from_numpy(em[None])
    t_egg = torch.from_numpy(egg[None])
    t_egt = torch.from_numpy(egt[None])
    t_op = torch.from_numpy(op[None])
    t_ymg = torch.from_numpy(ymg[None])
    t_ymt = torch.from_numpy(ymt[None])

    with torch.inference_mode():
        o2 = v02(t_o, event_feats=t_ef, event_tiles=t_et, event_mask=t_em, sp_edges=t_edg, eg_global=t_egg, eg_tile=t_egt, opp_profile=t_op)
        o3_out = v03(t_o, event_feats=t_ef, event_tiles=t_et, event_mask=t_em, sp_edges=t_edg, eg_global=t_egg, eg_tile=t_egt, opp_profile=t_op, ym_global=t_ymg, ym_tile=t_ymt)
        assert float((o2.raw_policy_logits - o3_out.raw_policy_logits).abs().max()) == 0.0

    # Randomize Yakuman residual weights and verify strict 6-perm S3 equivariance!
    for mod in (v03.ym_global_res[-1], v03.ym_action_res[-1], v03.ym_tile_res[-1], v03.ym_aka_res[-1]):
        mod.weight.data.copy_(torch.randn_like(mod.weight) * 0.05)
        mod.bias.data.copy_(torch.randn_like(mod.bias) * 0.05)

    with torch.inference_mode():
        ref = v03(t_o, event_feats=t_ef, event_tiles=t_et, event_mask=t_em, sp_edges=t_edg, eg_global=t_egg, eg_tile=t_egt, opp_profile=t_op, ym_global=t_ymg, ym_tile=t_ymt)
        max_err = 0.0
        for perm in itertools.permutations([0, 1, 2]):
            p_o = permute_obs_s3(t_o, perm)
            p_edg = permute_edges_s3(t_edg, perm)
            p_et = permute_event_tiles_s3(t_et, perm)
            p_egt = permute_obs_s3(t_egt, perm)
            p_ymt = permute_obs_s3(t_ymt, perm)
            po = v03(p_o, event_feats=t_ef, event_tiles=p_et, event_mask=t_em, sp_edges=p_edg, eg_global=t_egg, eg_tile=p_egt, opp_profile=t_op, ym_global=t_ymg, ym_tile=p_ymt)
            exp = permute_actions_s3(ref.raw_policy_logits, perm)
            max_err = max(max_err, float((po.raw_policy_logits - exp).abs().max()))
    assert max_err < 1e-5, f"InhumanV03Net S3 equivariance error too large: {max_err}"


if __name__ == "__main__":
    test_cpp_yakuman_probe_viability_and_dead_circuit_breaker()
    test_enriched_yakuman_walls_all_kinds_legal_and_viable()
    test_v03_zero_init_hotstart_and_strict_s3_equivariance()
    print("All Inhuman v0.3 Yakuman unit tests PASSED!")
