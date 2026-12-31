"""Unit tests for Inhuman v0.1 Policy & NeuralArchetypeBot Suite (100% pure CPU)."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import ACT_PON
from env.riichi_env import RiichiMahjongEnv
from inhuman.neural_archetypes import (
    NEURAL_ARCHETYPES,
    NeuralArchetypePool,
    modulate_archetype_logits,
)
from inhuman.v01_policy import (
    InhumanV01Config,
    InhumanV01Policy,
    _compute_protected_discards,
    is_desperate_defense_state,
)


def test_subspace_a_strict_gating_and_structural_protection() -> None:
    """Subspace-A MUST strictly enforce ΔQ <= delta_tie, ΔRisk <= 0.2%, and protect yakuhai pairs/dora/shanten."""
    cfg = InhumanV01Config(
        delta_tie=0.020,
        tie_risk_margin=0.002,
        tie_prior_scale=0.05,
        tau_tie=0.02,
        delta_cap=0.10,
        risk_cap=0.010,
        sample_inside_cap=False,
        alpha_min=1.0,
        alpha_max=1.0,
    )
    pol = InhumanV01Policy(cfg)
    mask = np.zeros(46, dtype=bool)
    mask[27:31] = True  # E/S/W/N

    # Case 1: Action 27 & 28 are strictly equivalent (ΔQ=0.010 <= 0.020, ΔRisk=0.001 <= 0.002),
    #         Action 29 has ΔQ=0.010 BUT ΔRisk=0.005 > 0.002 (excluded!), Action 30 is structurally protected!
    q_norm = np.full(46, -10.0, dtype=np.float64)
    q_norm[27:31] = [0.0, -0.010, -0.010, -0.005]
    risks = np.full(34, 0.010, dtype=np.float32)
    risks[28] = 0.011   # +0.1% OK
    risks[29] = 0.015   # +0.5% > 0.2% EXCLUDED from Subspace-A!
    risks[30] = 0.010   # protected!

    picks = set()
    rng = np.random.default_rng(7)
    for ep in range(80):
        _, tp = pol._get_episode_state(5000 + ep)
        a, meta = pol.select_action_from_scores(
            q_norm=q_norm,
            risk_probs34=risks,
            legal_mask=mask,
            turn=2,
            own_shanten=3,
            urgent_threat=False,
            is_discard_phase=True,
            tie_prior=tp,
            protected_subspace_a={30},
            rng=rng,
            return_meta=True,
        )
        assert meta["active_subspace"] == "subspace_a_tie"
        assert a in (27, 28), f"Leaked protected/risky action {a} into Subspace-A!"
        assert meta["self_regret"] <= cfg.delta_tie + 1e-6
        assert meta["risk_diff"] <= cfg.tie_risk_margin + 1e-6
        picks.add(a)
    assert picks == {27, 28}

    # Case 2: Verify `_compute_protected_discards` protects yakuhai pair (Haku=31 pair) & dora on real env!
    env = RiichiMahjongEnv(max_kyoku=4, seed=11)
    env.reset()
    p = env.players[0]
    p.hand34[:] = 0
    # Hand: 31x2 (Haku pair!), 28x1 (guest S), 30x1 (guest N), + 10 filler tiles = 14 tiles
    p.hand34[31] = 2
    p.hand34[28] = 1
    p.hand34[30] = 1
    p.hand34[0] = 1
    p.hand34[1] = 1
    p.hand34[2] = 1
    p.hand34[9] = 1
    p.hand34[10] = 1
    p.hand34[11] = 1
    p.hand34[18] = 1
    p.hand34[19] = 1
    p.hand34[20] = 1
    p.hand34[4] = 1
    env.dora_indicators = [3]  # 4m indicator -> 5m (tid=4) is Dora!
    env.phase = "discard"
    env.turn_seat = 0
    lm = np.zeros(46, dtype=bool)
    for t in (28, 30, 31, 4):
        lm[t] = True
    prot = _compute_protected_discards(env, 0, lm, a_star=28)
    assert 31 in prot, "Yakuhai pair (Haku) MUST be protected from Subspace-A!"
    assert 4 in prot, "Dora tile (5m) MUST be protected from Subspace-A!"
    assert 30 not in prot, "Equivalent guest wind North should remain eligible!"


def test_subspace_b_desperate_defense_gating_and_q_bound() -> None:
    """Subspace-B MUST NOT trigger in midgame (turn<12, shanten=2) and MUST enforce ΔQ <= delta_safe_q!"""
    assert not is_desperate_defense_state(turn=7, own_shanten=2, urgent_threat=True)
    assert not is_desperate_defense_state(turn=11, own_shanten=2, urgent_threat=True)
    assert is_desperate_defense_state(turn=12, own_shanten=2, urgent_threat=False)
    assert is_desperate_defense_state(turn=6, own_shanten=3, urgent_threat=True)
    assert not is_desperate_defense_state(turn=6, own_shanten=3, urgent_threat=False)

    cfg = InhumanV01Config(
        safe_risk_abs=0.008,
        safe_risk_margin=0.0025,
        delta_safe_q=0.08,
        tau_safe=0.06,
        delta_tie=0.015,
        delta_cap=0.05,
        sample_inside_cap=False,
        alpha_min=1.0,
        alpha_max=1.0,
    )
    pol = InhumanV01Policy(cfg)
    mask = np.zeros(46, dtype=bool)
    mask[:3] = True
    # Tile 0: best (q=0.0, risk=0.2%), Tile 1: safe & close (q=-0.06 <= 0.08, risk=0.35%),
    # Tile 2: safe BUT destroys good ryanmen shape (q=-0.35 > delta_safe_q=0.08, risk=0.2%)!
    q_norm = np.full(46, -10.0, dtype=np.float64)
    q_norm[:3] = [0.0, -0.06, -0.35]
    risks = np.full(34, 0.05, dtype=np.float32)
    risks[0] = 0.002
    risks[1] = 0.0035
    risks[2] = 0.002
    rng = np.random.default_rng(42)

    # Midgame (turn=8, shanten=2, threat=True): MUST NOT trigger Subspace-B!
    a_mid, m_mid = pol.select_action_from_scores(
        q_norm=q_norm, risk_probs34=risks, legal_mask=mask,
        turn=8, own_shanten=2, urgent_threat=True, is_discard_phase=True,
        tie_prior=np.zeros(46), rng=rng, return_meta=True,
    )
    assert m_mid["active_subspace"] == "subspace_c_det" and a_mid == 0

    # Desperate defense (turn=13, shanten=2): triggers Subspace-B, picks ONLY {0, 1}, NEVER tile 2!
    picks = set()
    for _ in range(120):
        a_d, m_d = pol.select_action_from_scores(
            q_norm=q_norm, risk_probs34=risks, legal_mask=mask,
            turn=13, own_shanten=2, urgent_threat=False, is_discard_phase=True,
            tie_prior=np.zeros(46), rng=rng, return_meta=True,
        )
        assert m_d["active_subspace"] == "subspace_b_safe"
        assert a_d in (0, 1), f"Subspace-B destroyed shape by picking tile {a_d} with ΔQ > delta_safe_q!"
        assert m_d["self_regret"] <= cfg.delta_safe_q + 1e-6
        picks.add(a_d)
    assert picks == {0, 1}


def test_inhuman_v01_metadata_schema_and_live_inference() -> None:
    """Verify standardized pure-math metadata schema on live V5-Avoid4 + V5-Top1 inference."""
    pol = InhumanV01Policy(InhumanV01Config(alpha_min=0.45, alpha_max=0.95, seed=99))
    env = RiichiMahjongEnv(max_kyoku=4, seed=101)
    a, m = env.reset()
    checked = 0
    for _ in range(40):
        if env.done:
            break
        act, meta = pol.select_action(env, a, m, return_meta=True)
        assert m[act], "Chosen action is illegal!"
        required_keys = {
            "chosen_action", "legal_q_gaps", "policy_entropy", "candidate_risks",
            "rank_probs", "active_subspace", "alpha_style", "candidate_set_size",
            "self_regret", "risk_diff",
        }
        assert required_keys.issubset(meta.keys())
        assert meta["chosen_action"] == act
        assert meta["policy_entropy"] >= 0.0
        assert len(meta["rank_probs"]) == 4 and abs(sum(meta["rank_probs"]) - 1.0) < 1e-3
        assert min(meta["legal_q_gaps"].values()) == 0.0
        assert meta["active_subspace"] in ("forced", "subspace_a_tie", "subspace_b_safe", "bounded_cap", "subspace_c_det")
        assert meta["self_regret"] <= pol.cfg.delta_cap + 1e-5 or meta["active_subspace"] == "subspace_b_safe"
        checked += 1
        a, m, _, _ = env.step(act)
    assert checked >= 15


def test_neural_archetype_pool_legality_and_style_divergence() -> None:
    """Verify all 4 NeuralArchetypeBots play legal games and exhibit intended stylistic biases."""
    pool = NeuralArchetypePool(strength=1.0, temperature=0.0, seed=7)
    env = RiichiMahjongEnv(max_kyoku=2, seed=55)
    a, m = env.reset()
    steps = 0
    while not env.done and steps < 400:
        st = NEURAL_ARCHETYPES[a]
        act = pool.act_mixed_batch([st], [env], [a], [m])[0]
        assert m[act]
        a, m, _, _ = env.step(act)
        steps += 1
    assert steps > 50

    # Verify explicit directional modulation: FastFuro boosts ACT_PON vs TightFolder under threat
    env2 = RiichiMahjongEnv(max_kyoku=4, seed=88)
    env2.reset()
    env2.phase = "response"
    env2.players[1].riichi_accepted = True
    lm = np.zeros(46, dtype=bool)
    lm[ACT_PON] = True
    lm[45] = True  # ACT_PASS
    base = np.full(46, -10.0, dtype=np.float32)
    base[ACT_PON] = 0.0
    base[45] = 0.0
    r34 = np.full(34, 0.05, dtype=np.float32)
    ff = modulate_archetype_logits("Neural-FastFuro", base, r34, env2, 0, lm)
    tf = modulate_archetype_logits("Neural-TightFolder", base, r34, env2, 0, lm)
    assert ff[ACT_PON] > ff[45] and tf[ACT_PON] < tf[45], "FastFuro/TightFolder modulation direction mismatch!"


if __name__ == "__main__":
    test_subspace_a_strict_gating_and_structural_protection()
    test_subspace_b_desperate_defense_gating_and_q_bound()
    test_inhuman_v01_metadata_schema_and_live_inference()
    test_neural_archetype_pool_legality_and_style_divergence()
    print("All Inhuman v0.1 unit tests PASSED!")
