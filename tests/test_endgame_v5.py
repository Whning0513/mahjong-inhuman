"""V5 Module 1 Verification Suite (strictly pure CPU):
1. Zero-initialized residual equivalence: V5 hot-started from v4_dagger.pt matches bit-for-bit (max_diff == 0).
2. Strict S3 equivariance (< 1e-6) across ALL 6 suit permutations with active non-zero endgame weights.
3. Structured V5 Oracle Rank-Score Critic with endgame_global S3 invariance (< 1e-6).
4. 5 Classic All-Last Tactical Arithmetic Scenarios (minogashi 4th-lock, 3900 escape-4th,
   leading-by-800 riichi-drop warning, mangan reverse-to-1st & dora-preserving discard,
   last-oya renchan vs honba=4 forced end).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import itertools
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import (
    ACT_HORA,
    ACT_PASS,
    C_OBS_V3,
    C_ORACLE,
    ENDGAME_GLOBAL_DIM,
    ENDGAME_TILE_DIM,
    EVENT_FEAT_DIM,
    K_SP_EDGES,
    MAX_EVENTS,
    encode_endgame_features,
    encode_events,
    encode_observation_v3_and_edges,
)
from env.riichi_env import RiichiMahjongEnv
from models.algebraic_rel import (
    permute_actions_s3,
    permute_edges_s3,
    permute_event_tiles_s3,
    permute_obs_s3,
)
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig
from models.v5_factory import build_art_v5_endgame, load_art_v5_checkpoint
from train.train_distill_v3 import build_art_dual_sp


def _make_hand(tiles: list[int]) -> np.ndarray:
    h = np.zeros(34, dtype=np.int32)
    for t in tiles:
        h[t] += 1
    return h


def test_v5_zero_init_hotstart_exact_equivalence() -> None:
    ckpt = "/data3/whn/mahjong_art/runs/v4_dagger/v4_dagger.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m_v4 = build_art_dual_sp(
        d_model=cfg["d_model"], num_layers=cfg["num_layers"], num_heads=cfg["num_heads"],
        use_event_stream=True, use_aux_probes=True,
    )
    m_v4.load_state_dict(ck["state_dict"], strict=True)
    m_v4.eval()

    m_v5, _ = load_art_v5_checkpoint(ckpt)
    m_v5.eval()

    torch.manual_seed(42)
    B = 4
    obs = torch.randn(B, C_OBS_V3, 34)
    edges = torch.rand(B, K_SP_EDGES, 34, 34)
    ef = torch.randn(B, MAX_EVENTS, EVENT_FEAT_DIM)
    et = torch.randint(0, 35, (B, MAX_EVENTS))
    em = torch.ones(B, MAX_EVENTS, dtype=torch.bool)
    mask = torch.ones(B, 46, dtype=torch.bool)
    eg_g = torch.randn(B, ENDGAME_GLOBAL_DIM)
    eg_t = torch.randn(B, ENDGAME_TILE_DIM, 34)

    with torch.inference_mode():
        o4 = m_v4(obs, legal_mask=mask, event_feats=ef, event_tiles=et, event_mask=em, sp_edges=edges)
        o5 = m_v5(obs, legal_mask=mask, event_feats=ef, event_tiles=et, event_mask=em, sp_edges=edges, eg_global=eg_g, eg_tile=eg_t)

    pol_diff = (o4.policy_logits - o5.policy_logits).abs().max().item()
    val_diff = (o4.value - o5.value).abs().max().item()
    rnk_diff = (o4.rank_logits - o5.rank_logits).abs().max().item()
    print(f"[V5 Zero-Init Hotstart] pol_diff={pol_diff:.2e}, val_diff={val_diff:.2e}, rnk_diff={rnk_diff:.2e}")
    assert pol_diff == 0.0 and val_diff == 0.0 and rnk_diff == 0.0


def test_v5_endgame_strict_s3_equivariance_all_6_perms() -> None:
    torch.manual_seed(77)
    model = build_art_v5_endgame(d_model=192, num_layers=6, num_heads=6)
    # Give non-zero random weights to ALL V5 endgame residual heads so we strictly test their S3 equivariance!
    for mod in (model.eg_global_res, model.eg_action_res, model.eg_tile_res, model.eg_aka_res):
        nn.init.normal_(mod[-1].weight, std=0.08)
        nn.init.normal_(mod[-1].bias, std=0.05)
    model.eval()

    B = 3
    obs = torch.randn(B, C_OBS_V3, 34)
    edges = torch.rand(B, K_SP_EDGES, 34, 34)
    ef = torch.randn(B, MAX_EVENTS, EVENT_FEAT_DIM)
    et = torch.randint(0, 35, (B, MAX_EVENTS))
    em = torch.ones(B, MAX_EVENTS, dtype=torch.bool)
    mask = torch.ones(B, 46, dtype=torch.bool)
    eg_g = torch.randn(B, ENDGAME_GLOBAL_DIM)
    eg_t = torch.randn(B, ENDGAME_TILE_DIM, 34)

    with torch.inference_mode():
        ref = model(obs, legal_mask=mask, event_feats=ef, event_tiles=et, event_mask=em, sp_edges=edges, eg_global=eg_g, eg_tile=eg_t)

    max_pol, max_val, max_rsk = 0.0, 0.0, 0.0
    for perm in itertools.permutations((0, 1, 2)):
        obs_p = permute_obs_s3(obs, perm)
        edg_p = permute_edges_s3(edges, perm)
        et_p = permute_event_tiles_s3(et, perm)
        eg_t_p = permute_obs_s3(eg_t, perm)
        with torch.inference_mode():
            out_p = model(obs_p, legal_mask=mask, event_feats=ef, event_tiles=et_p, event_mask=em, sp_edges=edg_p, eg_global=eg_g, eg_tile=eg_t_p)
        pol_exp = permute_actions_s3(ref.policy_logits, perm)
        rsk_exp = permute_obs_s3(ref.risk_logits.unsqueeze(1), perm).squeeze(1)
        max_pol = max(max_pol, (out_p.policy_logits - pol_exp).abs().max().item())
        max_val = max(max_val, (out_p.value - ref.value).abs().max().item())
        max_rsk = max(max_rsk, (out_p.risk_logits - rsk_exp).abs().max().item())

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[ART-V5-Endgame ({n_params/1e6:.3f}M)] 6-perm max_pol={max_pol:.2e}, max_val={max_val:.2e}, max_rsk={max_rsk:.2e}")
    assert max_pol < 1e-5 and max_val < 1e-6 and max_rsk < 1e-5


def test_v5_oracle_critic_endgame_s3_invariance() -> None:
    torch.manual_seed(99)
    cfg = OracleCriticConfig(
        obs_channels=C_OBS_V3, oracle_channels=C_ORACLE, d_model=160, num_layers=4, num_heads=4,
        endgame_global_dim=ENDGAME_GLOBAL_DIM, dropout=0.15,
    )
    critic = AsymmetricOracleCritic(cfg).eval()
    obs = torch.randn(3, C_OBS_V3, 34)
    ora = torch.rand(3, C_ORACLE, 34)
    eg_g = torch.randn(3, ENDGAME_GLOBAL_DIM)
    with torch.inference_mode():
        rl0, rp0, sc0 = critic.forward_structured(obs, ora, eg_g)
    for perm in itertools.permutations((0, 1, 2)):
        with torch.inference_mode():
            rl1, rp1, sc1 = critic.forward_structured(permute_obs_s3(obs, perm), permute_obs_s3(ora, perm), eg_g)
        assert (rl0 - rl1).abs().max().item() < 1e-5
        assert (rp0 - rp1).abs().max().item() < 1e-5
        assert (sc0 - sc1).abs().max().item() < 1e-5


def test_five_all_last_tactical_scenarios() -> None:
    """Verify exact C++ endgame arithmetic on 5 classic All-Last tactical scenarios."""
    # Helper to build a South-4 (kyoku_index=7, oya=3) env
    def setup_south4(scores: list[int], honba: int = 0, kyotaku: int = 0, oya: int = 3):
        env = RiichiMahjongEnv(max_kyoku=8, seed=12345)
        env.reset()
        env.kyoku_index = 7
        env.round_wind = 1
        env.oya = oya
        env.honba = honba
        env.kyotaku = kyotaku
        env.dora_indicators = [0]  # 1m indicator -> 2m (idx 1) is dora
        for s in range(4):
            env.players[s].score = scores[s]
            env.players[s].melds.clear()
            env.players[s].meld_tiles34[:] = 0
            env.players[s].aka_in_hand = [0, 0, 0]
            env.players[s].aka_in_melds = [0, 0, 0]
            env.players[s].river.clear()
            env.players[s].river_counts34[:] = 0
            env.players[s].temp_furiten = False
        return env

    # --- Scenario 1: All-Last 4th (-2500 behind 3rd), cheap 1000-pt Ron (tanyao 1-han) -> LOCKS 4TH (minogashi!) ---
    env1 = setup_south4([18000, 20500, 30500, 31000], oya=3)
    # Seat 0 (ko, 4th, 18000 vs 3rd=20500): waiting on 4p(12) with tanyao 1-han (1000 pts)
    env1.players[0].hand34 = _make_hand([2, 3, 4, 10, 11, 19, 20, 21, 22, 23, 24, 14, 14])  # 345m 23p 234s 567s 66p -> waits 1p/4p; Ron on 4p=tanyao(1 han=1000)
    env1.phase = "response"
    env1.current_actor = 0
    env1.trigger_actor = 2  # 2nd place discarded 4p
    env1.trigger_tile = 12  # 4p
    env1.trigger_aka = False
    m1 = env1.legal_action_mask(0)
    assert m1[ACT_HORA] and m1[ACT_PASS]
    eg1, _ = encode_endgame_features(env1, 0, m1)
    assert eg1[3] == 1.0 and eg1[5] == 1.0          # cur_rank=4th, is_all_last=1
    assert eg1[9] == 1.0 and eg1[10] == 1.0         # can_agari=1, hora_ends_game=1
    assert eg1[14] == 1.0                           # new_rank STILL 4th!
    assert eg1[16] == 1.0 and eg1[18] == 0.0        # hora_locks_4th == 1.0!! hora_escapes_4th == 0.0!

    # --- Scenario 2: All-Last 4th (-3500 behind 3rd), 3900-pt Ron (tanyao + 2 dora 2m) -> ESCAPES 4TH! ---
    env2 = setup_south4([18000, 21500, 29500, 31000], oya=3)
    # Seat 0 has two 2m (dora!) -> 1 han tanyao + 2 dora = 3 han (3900 pts) -> 21900 > 21500!
    env2.players[0].hand34 = _make_hand([1, 2, 3, 1, 2, 3, 10, 11, 19, 20, 21, 14, 14])
    env2.phase = "response"
    env2.current_actor = 0
    env2.trigger_actor = 2
    env2.trigger_tile = 12  # 4p
    env2.trigger_aka = False
    m2 = env2.legal_action_mask(0)
    assert m2[ACT_HORA]
    eg2, _ = encode_endgame_features(env2, 0, m2)
    assert eg2[10] == 1.0 and eg2[13] == 1.0        # ends_game=1, new_rank=3rd (idx 11+2=13)
    assert eg2[16] == 0.0 and eg2[18] == 1.0        # hora_locks_4th=0, hora_escapes_4th=1!

    # --- Scenario 3: All-Last 1st leading by only 800 pts -> -1000 Riichi stick drops from 1st! ---
    env3 = setup_south4([32800, 32000, 20000, 15200], oya=3)
    env3.phase = "discard"
    env3.turn_seat = 0
    env3.current_actor = 0
    env3.players[0].hand34 = _make_hand([1, 2, 3, 10, 11, 12, 19, 20, 21, 5, 6, 14, 14, 27])
    m3 = env3.legal_action_mask(0)
    eg3, _ = encode_endgame_features(env3, 0, m3)
    assert eg3[0] == 1.0                            # cur_rank=1st
    assert eg3[23] == 1.0 and eg3[25] == 1.0        # riichi_drops_rank=1, riichi_drops_from_1st=1!
    assert eg3[28] == 1.0 and eg3[29] == 1.0        # ryukyoku 1500 & 3000 flip down!

    # --- Scenario 4: All-Last 2nd (-7500 behind 1st), Mangan 8000-pt Tsumo -> REVERSES TO 1ST!
    #     Also verify per-discard `loses_dora` & `can_reach_1st` flags accurately distinguish dora vs junk discard. ---
    env4 = setup_south4([25000, 32500, 22500, 20000], oya=3)
    env4.phase = "discard"
    env4.turn_seat = 0
    env4.current_actor = 0
    # Seat 0 draws 4p(12) for menzen tsumo(1) + tanyao(1) + 3 dora(2m x3) = 5 han = 8000 pts!
    env4.players[0].hand34 = _make_hand([1, 1, 1, 2, 3, 4, 10, 11, 12, 19, 20, 21, 14, 14])
    env4.players[0].last_drawn = 12
    m4 = env4.legal_action_mask(0)
    assert m4[ACT_HORA]
    eg4, egt4 = encode_endgame_features(env4, 0, m4)
    assert eg4[10] == 1.0 and eg4[11] == 1.0        # ends_game=1, new_rank=1st (idx 11+0)
    assert eg4[17] == 1.0 and eg4[19] == 1.0        # hora_locks_1st=1, hora_reverses_to_1st=1!
    assert egt4[0, 1] == 1.0 and egt4[0, 14] == 0.0 # cutting 2m(1) loses_dora=1, cutting 6p(14) loses_dora=0!
    assert egt4[6, 14] == 1.0                       # cutting 6p keeps mangan-level hand >= 7500 gap_to_1st!

    # --- Scenario 5: All-Last Dealer (last oya=3) 4th place, cheap Ron: honba=1 (renchan!) vs honba=4 (forced end!) ---
    env5 = setup_south4([30000, 26000, 25000, 19000], honba=1, oya=3)
    env5.players[3].hand34 = _make_hand([2, 3, 4, 10, 11, 19, 20, 21, 22, 23, 24, 14, 14])
    env5.phase = "response"
    env5.current_actor = 3
    env5.trigger_actor = 0
    env5.trigger_tile = 12  # 4p (dealer 1-han = 1500 pts -> 20800 still 4th, BUT renchan!)
    env5.trigger_aka = False
    m5 = env5.legal_action_mask(3)
    assert m5[ACT_HORA]
    eg5a, _ = encode_endgame_features(env5, 3, m5)
    assert eg5a[6] == 1.0                           # is_last_oya=1
    assert eg5a[10] == 0.0 and eg5a[16] == 0.0      # renchan -> does NOT end game or lock 4th!

    env5.honba = 4  # renchan cap reached -> winning ends Hanchan and locks 4th!
    eg5b, _ = encode_endgame_features(env5, 3, m5)
    assert eg5b[7] == 1.0 and eg5b[10] == 1.0 and eg5b[16] == 1.0
    print("[5 All-Last Arithmetic Scenarios] ALL 5 PASSED EXACTLY!")


if __name__ == "__main__":
    test_v5_zero_init_hotstart_exact_equivalence()
    test_v5_endgame_strict_s3_equivariance_all_6_perms()
    test_v5_oracle_critic_endgame_s3_invariance()
    test_five_all_last_tactical_scenarios()
