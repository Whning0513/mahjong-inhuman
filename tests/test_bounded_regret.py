"""Unit tests for Bounded-Regret Stochastic Policy & Diverse Non-Equilibrium Heuristic Pool (pure CPU)."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.riichi_env import RiichiMahjongEnv
from models.bounded_regret_policy import (
    HEURISTIC_STYLES,
    BoundedRegretConfig,
    BoundedRegretPolicy,
    StyledHeuristicBot,
)


def test_bounded_regret_hard_cap_on_subspace_c() -> None:
    """On high-gradient Subspace-C states (gap > delta_cap) or high-risk alternatives (> risk_cap),
    BoundedRegretPolicy MUST NEVER violate Q(a*)-Q(a) <= delta_cap or Risk(a)-Risk(a*) <= risk_cap!
    """
    cfg = BoundedRegretConfig(delta_tie=0.5, delta_cap=0.8, risk_cap=0.010, alpha_min=1.0, alpha_max=1.0)
    pol = BoundedRegretPolicy(cfg)
    mask = np.zeros(46, dtype=bool)
    mask[:5] = True

    # Case 1: Strong Q gradient (best=0 has Q=5.0, next=1 has Q=3.5 -> gap=1.5 > delta_cap=0.8) -> 100% deterministic!
    logits = np.full(46, -1e9, dtype=np.float32)
    logits[0] = 5.0
    logits[1:5] = [3.5, 2.0, 1.0, 0.0]
    risks = np.full(34, 0.02, dtype=np.float32)
    tie_prior = np.array([0.0, 0.3, 0.3, 0.3, 0.3] + [0.0] * 41, dtype=np.float32)
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, info = pol.select_action_from_scores(logits, risks, mask, own_shanten=1, is_defensive=False, tie_prior=tie_prior, rng=rng)
        assert a == 0 and info["mode"] == "subspace_c_det"

    # Case 2: Close Q (gap=0.2 <= delta_cap), BUT tile 1 has Risk=0.05 vs tile 0 Risk=0.01 (diff=0.04 > risk_cap=0.01) -> MUST NEVER pick tile 1!
    logits2 = np.full(46, -1e9, dtype=np.float32)
    logits2[0] = 5.0
    logits2[1] = 4.85
    logits2[2] = 4.70  # safe tile within delta_cap & risk_cap!
    logits2[3:5] = 0.0
    risks2 = np.full(34, 0.01, dtype=np.float32)
    risks2[1] = 0.05  # dangerous!
    picks = set()
    for _ in range(300):
        a, info = pol.select_action_from_scores(logits2, risks2, mask, own_shanten=1, is_defensive=False, tie_prior=tie_prior, rng=rng)
        assert a != 1, "Hard risk_cap violated!"
        assert info["self_regret"] <= cfg.delta_cap + 1e-6
        assert info["risk_diff"] <= cfg.risk_cap + 1e-6
        picks.add(a)
    assert picks == {0, 2}


def test_subspace_a_tie_break_and_subspace_b_safe_set_sampling() -> None:
    cfg = BoundedRegretConfig(delta_tie=0.45, delta_cap=0.70, safe_risk_abs=0.008, safe_risk_margin=0.003, delta_safe=1.5, alpha_min=1.0, alpha_max=1.0)
    pol = BoundedRegretPolicy(cfg)
    mask = np.zeros(46, dtype=bool)
    mask[27:31] = True  # 4 equivalent guest winds E/S/W/N!
    logits = np.full(46, -1e9, dtype=np.float32)
    logits[27:31] = [1.00, 0.96, 0.92, 0.90]  # all within delta_tie=0.45
    risks = np.full(34, 0.015, dtype=np.float32)

    # Subspace-A: across episodes with distinct tie priors, produces genuine multi-choice diversity inside tie set!
    picks_a = set()
    for ep in range(40):
        rng = np.random.default_rng(100 + ep)
        _, tp = pol._get_episode_state(1000 + ep)
        a, info = pol.select_action_from_scores(logits, risks, mask, own_shanten=3, is_defensive=False, tie_prior=tp, rng=rng)
        assert info["mode"] == "subspace_a_tie"
        assert info["self_regret"] <= cfg.delta_tie + 1e-6
        picks_a.add(a)
    assert len(picks_a) >= 3, f"Expected multi-choice Subspace-A diversity, got {picks_a}"

    # Subspace-B: defensive folding (shanten>=2, defensive=True), tiles 0 & 1 ultra-safe (Risk=0.2%, 0.3%), tile 2 risky (5%)
    mask_b = np.zeros(46, dtype=bool)
    mask_b[:3] = True
    logits_b = np.full(46, -1e9, dtype=np.float32)
    logits_b[:3] = [2.0, 1.2, 1.8]  # tile 1 is 0.8 behind tile 0 (<= delta_safe=1.5), tile 2 is dangerous!
    risks_b = np.full(34, 0.05, dtype=np.float32)
    risks_b[0] = 0.002
    risks_b[1] = 0.003
    picks_b = set()
    rng_b = np.random.default_rng(55)
    for _ in range(100):
        a, info = pol.select_action_from_scores(logits_b, risks_b, mask_b, own_shanten=3, is_defensive=True, tie_prior=np.zeros(46), rng=rng_b)
        assert info["mode"] == "subspace_b_safe"
        assert a in (0, 1), f"Subspace-B sampled unsafe tile {a}!"
        picks_b.add(a)
    assert picks_b == {0, 1}


def test_four_diverse_heuristic_styles_play_full_games() -> None:
    bots = [StyledHeuristicBot(st, seed=i + 1) for i, st in enumerate(HEURISTIC_STYLES)]
    env = RiichiMahjongEnv(max_kyoku=4, seed=42)
    a, m = env.reset()
    steps = 0
    while not env.done:
        act = bots[a].act(env, a, m)
        assert m[act]
        a, m, _, _ = env.step(act)
        steps += 1
        assert steps < 2500
    assert abs(sum(p.score for p in env.players) - 100000) < 10000  # valid scores (minus uncollected riichi sticks)


if __name__ == "__main__":
    test_bounded_regret_hard_cap_on_subspace_c()
    test_subspace_a_tie_break_and_subspace_b_safe_set_sampling()
    test_four_diverse_heuristic_styles_play_full_games()
    print("All Bounded-Regret & Diverse Heuristic unit tests PASSED!")
