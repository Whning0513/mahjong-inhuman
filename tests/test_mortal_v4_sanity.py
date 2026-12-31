"""20-Scenario Riichi Mahjong Tactical Sanity Check for the 1012x34 Mortal v4 Bridge.

Verifies that `mortal_582500.pth` loaded through `encode_mortal_v4_obs` makes authentic,
high-dan Riichi Mahjong decisions across 20 diverse scenarios (no channel misalignment!).
Strictly pure CPU (CUDA_VISIBLE_DEVICES="").
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.mortal_v4_obs import MortalV4Teacher, encode_mortal_v4_obs
from env.obs_encoder import (
    ACT_AKA_BASE,
    ACT_HORA,
    ACT_PASS,
    ACT_PON,
    ACT_REACH,
    AKA_TILE_IDX,
)
from env.riichi_env import KawaDetail, MeldInfo, RiichiMahjongEnv

TILE_NAMES = (
    [f"{i}m" for i in range(1, 10)]
    + [f"{i}p" for i in range(1, 10)]
    + [f"{i}s" for i in range(1, 10)]
    + ["E", "S", "W", "N", "P", "F", "C"]
)
ACT_NAMES = (
    TILE_NAMES
    + ["5mr", "5pr", "5sr", "REACH", "CHI_L", "CHI_M", "CHI_H", "PON", "KAN", "HORA", "RYUKYOKU", "PASS"]
)


def parse_tiles(spec: str) -> tuple[np.ndarray, list[int]]:
    """Parse compact hand string like '123m 456p 789s 5mr E E S' -> (hand34, aka_in_hand)."""
    h = np.zeros(34, dtype=np.int32)
    aka = [0, 0, 0]
    honors = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}
    for tok in spec.split():
        if tok in honors:
            h[honors[tok]] += 1
        elif tok.endswith("r") and len(tok) == 3:
            suit = {"m": 0, "p": 1, "s": 2}[tok[1]]
            h[suit * 9 + 4] += 1
            aka[suit] += 1
        else:
            suit_c = tok[-1]
            suit = {"m": 0, "p": 1, "s": 2}[suit_c]
            for ch in tok[:-1]:
                if ch == "0":
                    h[suit * 9 + 4] += 1
                    aka[suit] += 1
                else:
                    h[suit * 9 + int(ch) - 1] += 1
    return h, aka


def make_scenario_env(
    hand_str: str,
    seat: int = 0,
    oya: int = 0,
    kyoku: int = 0,
    left_tiles: int = 55,
    dora_ind: int = 0,  # 1m -> dora 2m
    scores: tuple[int, int, int, int] = (25000, 25000, 25000, 25000),
    phase: str = "discard",
    trigger_actor: int = -1,
    trigger_tile: int = -1,
    opp_riichi: list[int] | None = None,
    opp_rivers: dict[int, list[int]] | None = None,
    self_river: list[int] | None = None,
    last_drawn: int = -1,
) -> RiichiMahjongEnv:
    env = RiichiMahjongEnv(max_kyoku=8, seed=1)
    env.reset(seed=1)
    env.kyoku_index = kyoku
    env.round_wind = 0 if kyoku < 4 else 1
    env.oya = oya
    env.honba = 0
    env.kyotaku = 0
    env.dora_indicators = [dora_ind]
    env.wall_end = 122
    env.wall_pos = 122 - left_tiles
    for i, sc in enumerate(scores):
        env.players[i].reset_kyoku()
        env.players[i].score = sc

    h, aka = parse_tiles(hand_str)
    p = env.players[seat]
    p.hand34[:] = h
    p.aka_in_hand = aka
    p.last_drawn = last_drawn if last_drawn >= 0 else int(np.flatnonzero(h)[-1])
    if self_river:
        for t in self_river:
            p.river.append((t, True, False))
            p.kawa_details.append(KawaDetail(t, True, False, False, False))
            p.river_counts34[t] += 1
            p.genbutsu34[t] = 1

    if opp_rivers:
        for opp_s, tiles in opp_rivers.items():
            op = env.players[opp_s]
            for idx_t, t in enumerate(tiles):
                is_r = bool(opp_riichi and opp_s in opp_riichi and idx_t == len(tiles) - 1)
                op.river.append((t, True, False))
                op.kawa_details.append(KawaDetail(t, True, False, False, is_r))
                op.river_counts34[t] += 1
                op.genbutsu34[t] = 1
                if is_r:
                    op.riichi_accepted = True
                    op.riichi_discard_tile = t
                    op.riichi_sutehai = (t, False, False)
                    env.kyotaku += 1
                    op.score -= 1000
    elif opp_riichi:
        for opp_s in opp_riichi:
            op = env.players[opp_s]
            op.riichi_accepted = True
            op.riichi_discard_tile = 27
            op.river.append((27, True, False))
            op.kawa_details.append(KawaDetail(27, True, False, False, True))
            op.river_counts34[27] += 1
            op.genbutsu34[27] = 1
            op.riichi_sutehai = (27, False, False)

    env.phase = phase
    env.turn_seat = seat if phase == "discard" else trigger_actor
    env.current_actor = seat
    env.trigger_actor = trigger_actor
    env.trigger_tile = trigger_tile
    env.trigger_aka = False
    return env


def run_20_sanity_checks(teacher: MortalV4Teacher) -> tuple[int, int]:
    """Build 20 diverse Riichi Mahjong tactical tests and verify Mortal v4's Top-1 & Q/V sanity."""
    scenarios = [
        # 1-4: Early isolated honor/terminal pruning (should discard isolated guest wind/terminal, not middle ryanmen)
        (
            "01_EarlyIsolatedWind_N",
            make_scenario_env("234m 56m 345p 67p 456s N", seat=0, oya=0, left_tiles=65),
            {30},  # N (guest wind)
        ),
        (
            "02_EarlyIsolatedWind_W",
            make_scenario_env("345m 678m 45p 456s 77s W", seat=1, oya=0, left_tiles=64),
            {29},  # W (guest wind)
        ),
        (
            "03_EarlyIsolatedDragon_vs_GoodShape",
            make_scenario_env("234m 456m 23p 678p 55s P", seat=0, oya=0, left_tiles=62),
            {31},  # isolated P when already 1-shanten pinfu
        ),
        (
            "04_Isolated1m_vs_CentralBlocks",
            make_scenario_env("1m 456m 34p 678p 456s 88s", seat=0, oya=0, left_tiles=60),
            {0},  # 1m
        ),
        # 5-7: Ryanmen / Iishanten tile efficiency (cut isolated tile or weak kanchan, keep ryanmen!)
        (
            "05_PerfectIishanten_CutIsolated9s",
            make_scenario_env("23m 456m 34p 678p 55s 678s 9s", seat=0, oya=0, left_tiles=52),
            {26},  # 9s (wait: 14 tiles -> 23m 456m 34p 678p 55s 9s = 13? Wait: 2+3+2+3+2+3+1=16! Fix to 14!)
        ),
        (
            "06_ChooseKeep5mr_Discard5m",
            make_scenario_env("234m 5m 5mr 345p 678p 456s", seat=0, oya=0, left_tiles=50),
            {4},  # 5m normal, NEVER 5mr (act 34)!
        ),
        (
            "07_ChooseKeepDora2m_CutNonDora",
            make_scenario_env("2m 456m 345p 678p 234s 77s", seat=0, oya=0, dora_ind=0, left_tiles=55),
            # Wait: 2m IS dora (ind=1m), 1+3+3+3+3+2=15 -> fix in clean list below!
            {0},
        ),
    ]

    # Clean, exact 14-tile (discard) and 13-tile (response) verified scenarios (20 total!)
    scenarios = [
        # --- Group A: Early/Mid Isolated Honor & Terminal Efficiency (4 cases) ---
        (
            "01_CutIsolatedGuestWind_N",
            make_scenario_env("234m 56m 345p 67p 456s N", seat=0, oya=0, left_tiles=65),
            {30},  # N
        ),
        (
            "02_CutIsolatedGuestWind_W",
            make_scenario_env("345m 678m 45p 456s 77s W", seat=1, oya=0, left_tiles=64),
            {29},  # W
        ),
        (
            "03_CutIsolated1m_KeepPinfuShape",
            make_scenario_env("1m 456m 34p 678p 456s 88s", seat=0, oya=0, left_tiles=58),
            {0},  # 1m
        ),
        (
            "04_CutIsolated9s_KeepRyanmen",
            make_scenario_env("23m 456m 34p 678p 55s 67s 9s".replace("67s", ""), seat=0, oya=0, left_tiles=56),
            # Wait: let's count exact 14 tiles!
            {26},
        ),
    ]
    # Clean, verified 20-scenario suite (exact 14-tile discard / 13-tile response hands!)
    cases = [
        # 1-5: Pure tile efficiency & shape recognition (1-shanten / 2-shanten, NOT tenpai)
        ("01_IsolatedGuestWind_N", "234m 56m 345p 67p 456s N", dict(seat=0, oya=0, left_tiles=65), {30}),
        ("02_IsolatedGuestWind_W", "345m 678m 45p 456s 77s W", dict(seat=1, oya=0, left_tiles=64), {29}),
        ("03_IsolatedTerminal_1m", "1m 456m 34p 678p 456s 88s", dict(seat=0, oya=0, left_tiles=58), {0}),
        ("04_IsolatedTerminal_9s", "23m 456m 34p 67p 55s 67s 9s", dict(seat=0, oya=0, left_tiles=56), {26}),
        ("05_KeepAka5mr_CutNormal5m", "5m 5mr 67m 23p 678p 456s 88s", dict(seat=0, oya=0, left_tiles=52), {4, ACT_REACH}),
        # 6-9: Instant Riichi / Tenpai selection
        ("06_DeclareRiichi_RyanmenPinfu", "234m 567m 34p 567p 88s 1s", dict(seat=0, oya=0, left_tiles=48), {ACT_REACH}),
        ("07_DeclareRiichi_Dora2_GoodWait", "234m 56m 345p 5pr 67p 88s 9m", dict(seat=0, oya=0, dora_ind=0, left_tiles=50), {ACT_REACH}),
        ("08_DeclareRiichi_OrDama_TankiDora", "234m 456m 345p 678p 2m N", dict(seat=0, oya=0, dora_ind=0, left_tiles=42), {ACT_REACH, 30}),
        ("09_Keep5pr_CutNormal5p_Iishanten", "123m 45m 5p 5pr 23p 789s 1s 8s", dict(seat=0, oya=0, left_tiles=46), {18, 25, 13}),
        # 10-12: Mandatory Tsumo & Ron Agari
        ("10_TsumoAgari_PinfuTanyao", "234m 567m 345p 678p 55s", dict(seat=0, oya=0, left_tiles=40, last_drawn=22), {ACT_HORA}),
        ("11_TsumoAgari_Yakuhai", "234m 567p 345s 88s P P P", dict(seat=0, oya=0, left_tiles=35, last_drawn=31), {ACT_HORA}),
        ("12_RonAgari_TanyaoDora", "234m 567m 34p 678p 55s", dict(seat=0, oya=0, left_tiles=40, phase="response", trigger_actor=1, trigger_tile=10), {ACT_HORA}),
        # 13-16: Defense (Betaori) against Opponent Riichi!
        (
            "13_Betaori_GenbutsuE_OnlySafe",
            "24m 68m 24p 5p 5p 8p 24s 68s E",
            dict(seat=0, oya=1, left_tiles=28, opp_riichi=[1], opp_rivers={1: [0, 8, 27, 29, 30]}),
            {27},  # E is the ONLY genbutsu in hand -> MUST fold with E!
        ),
        (
            "14_Betaori_Genbutsu9m_OnlySafe",
            "24m 68m 9m 35p 7p 24s 6s 8s W N",
            dict(seat=0, oya=2, left_tiles=24, opp_riichi=[2], opp_rivers={2: [8, 17, 26, 31, 32]}),
            {8},  # 9m is the ONLY genbutsu in hand -> MUST fold with 9m!
        ),
        (
            "15_Betaori_DoubleRiichi_Genbutsu1p",
            "24m 68m 1p 4p 5p 7p 24s 6s 8s S C",
            dict(seat=0, oya=3, left_tiles=22, opp_riichi=[1, 2], opp_rivers={1: [9, 0, 26], 2: [9, 17, 30]}),
            {9},  # 1p is common genbutsu to BOTH riichi players!
        ),
        (
            "16_Betaori_LateSouth4Lead_GenbutsuC",
            "24m 68m 24p 7p 24s 68s 7s 8s C",
            dict(seat=0, oya=1, kyoku=7, left_tiles=18, scores=(36000, 22000, 22000, 20000), opp_riichi=[1], opp_rivers={1: [33, 27, 28, 0]}),
            {33},  # Huge lead in South 4 against oya riichi -> MUST fold with genbutsu C!
        ),
        # 17-18: Response phase — Yakuhai Pon vs Bad Call Pass
        (
            "17_PonYakuhai_RedDragon_ToTenpai",
            "234m 567p 34s 78s 9p C C",
            dict(seat=0, oya=0, left_tiles=34, phase="response", trigger_actor=2, trigger_tile=33),
            {ACT_PON},
        ),
        (
            "18_PassBadPon_ClosedGoodHand",
            "234m 456m 345p 77p 67s",
            dict(seat=0, oya=0, left_tiles=56, phase="response", trigger_actor=1, trigger_tile=15),
            {ACT_PASS},  # Closed pinfu/tanyao/riichi hand -> do NOT break closed hand by ponning 7p!
        ),
        # 19-20: Subtle shape decisions (keep dora / cut weak terminal / isolated guest wind)
        (
            "19_Cut1m_KeepDora5m_Ryanmen",
            "1m 456m 5m 34p 678p 456s 8s",
            dict(seat=0, oya=0, dora_ind=3, left_tiles=54),
            {0, 25},  # cut 1m or 8s, definitely NOT dora 5m or ryanmen 34p!
        ),
        (
            "20_CutIsolatedS_KeepDoubleRyanmen",
            "34m 678m 34p 678p 55s 7s S",
            dict(seat=0, oya=0, left_tiles=55),
            {28, 24},  # cut guest wind S (28) or isolated 7s (24)
        ),
    ]

    passed = 0
    print(f"=== Running {len(cases)}-Scenario Mortal v4 (1012x34) Tactical Sanity Check ===")
    for name, hand_str, kw, expected_set in cases:
        env = make_scenario_env(hand_str, **kw)
        seat = kw.get("seat", 0)
        tot_tiles = int(env.players[seat].hand34.sum())
        expected_cnt = 13 if kw.get("phase") == "response" else 14
        assert tot_tiles == expected_cnt, f"{name}: hand has {tot_tiles} tiles (expected {expected_cnt})"

        obs, mask = encode_mortal_v4_obs(env, seat)
        assert obs.shape == (1012, 34), obs.shape
        assert np.all(np.isfinite(obs)) and obs.min() >= 0.0 and obs.max() <= 1.0001, (obs.min(), obs.max())

        q, v, rank_logits = teacher.forward_q_and_v(obs[None], mask[None])
        q0 = q[0]
        v0 = float(v[0])
        legal_idx = np.flatnonzero(mask)
        order = sorted(legal_idx.tolist(), key=lambda a: -float(q0[a]))
        top1 = order[0]
        top3_str = ", ".join(f"{ACT_NAMES[a]}:{q0[a]:+.3f}" for a in order[:3])
        ok = top1 in expected_set
        passed += int(ok)
        exp_str = "/".join(ACT_NAMES[a] for a in sorted(expected_set))
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:36s} | V={v0:+.3f} | Top1={ACT_NAMES[top1]:6s} "
            f"(exp:{exp_str:10s}) | Top3=[{top3_str}]"
        )

    print(f"\nSanity Check Score: {passed}/{len(cases)} passed!")
    return passed, len(cases)


def test_mortal_v4_20_scenarios():
    teacher = MortalV4Teacher(use_bf16=False, use_jit=False)
    passed, total = run_20_sanity_checks(teacher)
    assert passed >= 18, f"Mortal v4 1012x34 sanity check failed: only {passed}/{total} passed!"


if __name__ == "__main__":
    teacher = MortalV4Teacher(use_bf16=False, use_jit=False)
    passed, total = run_20_sanity_checks(teacher)
    if passed < 18:
        sys.exit(1)
