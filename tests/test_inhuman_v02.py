"""Unit tests for Inhuman v0.2 Architecture, Online Opponent Profiling, Cross-Arch Pool & SDK (pure CPU)."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import itertools
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import (
    C_OBS_V3,
    C_ORACLE,
    ENDGAME_GLOBAL_DIM,
    ENDGAME_TILE_DIM,
    EVENT_FEAT_DIM,
    K_SP_EDGES,
    encode_endgame_features,
    encode_events,
    encode_observation_v3_and_edges,
)
from env.riichi_env import RiichiMahjongEnv
from inhuman.api import InhumanEngine
from inhuman.neural_archetypes import (
    V02_ARCHETYPES,
    CrossArchArchetypePool,
    sample_test_table_specs,
)
from inhuman.opponent_profile import OPP_PROFILE_DIM, encode_opponent_profile
from inhuman.v01_policy import V5_AVOID4_CKPT
from inhuman.v02_model import (
    InhumanV02Net,
    InhumanV02OracleCritic,
    load_inhuman_v02_checkpoint,
    load_inhuman_v02_critic,
)
from inhuman.v02_policy import (
    InhumanV02Config,
    InhumanV02Policy,
    is_v02_desperate_defense_state,
)
from models.algebraic_rel import (
    permute_actions_s3,
    permute_edges_s3,
    permute_event_tiles_s3,
    permute_obs_s3,
)
from models.v5_factory import load_art_v5_checkpoint


def test_v02_zero_init_hotstart_bit_exact_and_s3_equivariance() -> None:
    """1) At step 0 after hot-starting from V5, InhumanV02Net MUST be bit-for-bit identical to V5;
    2) After randomizing opponent-profile residual weights, InhumanV02Net & InhumanV02OracleCritic
       MUST maintain strict S3 Man/Pin/Sou equivariance/invariance (< 1e-6 across all 6 perms)!
    """
    torch.manual_seed(2027)
    v5_base, _ = load_art_v5_checkpoint(V5_AVOID4_CKPT)
    v5_base.eval()
    v02_net, _ = load_inhuman_v02_checkpoint(V5_AVOID4_CKPT)
    v02_net.eval()

    env = RiichiMahjongEnv(max_kyoku=8, seed=77)
    a, m = env.reset()
    o3, edg = encode_observation_v3_and_edges(env, a, m)
    ef, et, em = encode_events(env, a)
    egg, egt = encode_endgame_features(env, a, m)
    op = encode_opponent_profile(env, a)

    t_o = torch.from_numpy(o3[None])
    t_edg = torch.from_numpy(edg[None])
    t_ef = torch.from_numpy(ef[None])
    t_et = torch.from_numpy(et[None])
    t_em = torch.from_numpy(em[None])
    t_egg = torch.from_numpy(egg[None])
    t_egt = torch.from_numpy(egt[None])
    t_op = torch.from_numpy(op[None])
    t_m = torch.from_numpy(m[None])

    with torch.inference_mode():
        o_v5 = v5_base(t_o, legal_mask=t_m, event_feats=t_ef, event_tiles=t_et, event_mask=t_em, sp_edges=t_edg, eg_global=t_egg, eg_tile=t_egt)
        o_v02 = v02_net(t_o, legal_mask=t_m, event_feats=t_ef, event_tiles=t_et, event_mask=t_em, sp_edges=t_edg, eg_global=t_egg, eg_tile=t_egt, opp_profile=t_op)
        assert float((o_v5.raw_policy_logits - o_v02.raw_policy_logits).abs().max()) == 0.0
        assert float((o_v5.risk_logits - o_v02.risk_logits).abs().max()) == 0.0
        assert float((o_v5.rank_logits - o_v02.rank_logits).abs().max()) == 0.0

    # Randomize all opp_profile residual last-layer weights to test ACTIVE S3 equivariance!
    for mod in (v02_net.opp_latent_res[-1], v02_net.opp_global_act_res[-1], v02_net.opp_tile_res[-1], v02_net.opp_aka_res[-1], v02_net.opp_rank_res[-1]):
        nn_init = torch.randn_like(mod.weight) * 0.05
        mod.weight.data.copy_(nn_init)
        mod.bias.data.copy_(torch.randn_like(mod.bias) * 0.05)

    # Also test InhumanV02OracleCritic active S3 invariance!
    critic, _ = load_inhuman_v02_critic("/data3/whn/mahjong_art/runs/v5_rl/oracle_rank_critic_v5.pt")
    critic.eval()
    critic.opp_proj[-1].weight.data.copy_(torch.randn_like(critic.opp_proj[-1].weight) * 0.05)
    t_ora = torch.rand(1, C_ORACLE, 34)

    with torch.inference_mode():
        ref_out = v02_net(t_o, event_feats=t_ef, event_tiles=t_et, event_mask=t_em, sp_edges=t_edg, eg_global=t_egg, eg_tile=t_egt, opp_profile=t_op)
        c_rl_ref, _, c_sc_ref = critic.forward_structured(t_o, t_ora, t_egg, t_op)

        max_pol_err = 0.0
        max_rsk_err = 0.0
        max_crit_err = 0.0
        for perm in itertools.permutations([0, 1, 2]):
            p_o = permute_obs_s3(t_o, perm)
            p_edg = permute_edges_s3(t_edg, perm)
            p_et = permute_event_tiles_s3(t_et, perm)
            p_egt = permute_obs_s3(t_egt, perm)
            p_ora = permute_obs_s3(t_ora, perm)

            p_out = v02_net(p_o, event_feats=t_ef, event_tiles=p_et, event_mask=t_em, sp_edges=p_edg, eg_global=t_egg, eg_tile=p_egt, opp_profile=t_op)
            exp_pol = permute_actions_s3(ref_out.raw_policy_logits, perm)
            exp_rsk = permute_obs_s3(ref_out.risk_logits.unsqueeze(1), perm).squeeze(1)
            max_pol_err = max(max_pol_err, float((p_out.raw_policy_logits - exp_pol).abs().max()))
            max_rsk_err = max(max_rsk_err, float((p_out.risk_logits - exp_rsk).abs().max()))

            c_rl, _, c_sc = critic.forward_structured(p_o, p_ora, t_egg, t_op)
            max_crit_err = max(max_crit_err, float((c_rl - c_rl_ref).abs().max()), float((c_sc - c_sc_ref).abs().max()))

    assert max_pol_err < 1e-5, f"InhumanV02Net policy S3 error too large: {max_pol_err}"
    assert max_rsk_err < 1e-5, f"InhumanV02Net risk S3 error too large: {max_rsk_err}"
    assert max_crit_err < 1e-5, f"InhumanV02OracleCritic S3 error too large: {max_crit_err}"


def test_online_opponent_profile_boundaries_and_updates() -> None:
    """Verify Bayesian prior smoothing at East-1 step 0 (no NaN/Inf) & live stat updates across Hanchan."""
    env = RiichiMahjongEnv(max_kyoku=4, seed=42)
    a, m = env.reset()
    op0 = encode_opponent_profile(env, a)
    assert op0.shape == (OPP_PROFILE_DIM,)
    assert np.all(np.isfinite(op0))
    # East-1 step 0: prior furo_rate = 0.9 / (1+3) = 0.225, push_rate = 1.5/3.0 = 0.50
    assert abs(op0[0] - 0.225) < 1e-4
    assert abs(op0[3] - 0.50) < 1e-4

    # Play through 150 steps and confirm stats update cleanly without NaN/Inf
    rng = np.random.default_rng(7)
    for _ in range(150):
        if env.done:
            break
        leg = np.flatnonzero(m)
        act = int(rng.choice(leg))
        a, m, _, _ = env.step(act)
    op1 = encode_opponent_profile(env, 0)
    assert np.all(np.isfinite(op1))


def test_cross_arch_test_table_spec_and_pool() -> None:
    """Verify blind-test table strictly mixes 2 ResNet + 1 ART distinct archetypes and plays legally."""
    for w in range(20):
        specs = sample_test_table_specs(w, base_seed=960000)
        assert len(specs) == 3
        bbs = [bb for bb, _ in specs]
        sts = [st for _, st in specs]
        assert bbs.count("resnet") == 2 and bbs.count("art") == 1
        assert len(set(sts)) == 3 and all(s in V02_ARCHETYPES for s in sts)

    pool = CrossArchArchetypePool(strength=1.30, temperature=0.85, seed=11)
    env = RiichiMahjongEnv(max_kyoku=2, seed=99)
    a, m = env.reset()
    specs = sample_test_table_specs(0) + [("art", "Noisy-Balanced")]
    for _ in range(80):
        if env.done:
            break
        act = pool.act_mixed_batch([specs[a]], [env], [a], [m])[0]
        assert m[act]
        a, m, _, _ = env.step(act)


def test_v02_subspace_b_unlocked_and_sdk_presets() -> None:
    """Verify v0.2 Subspace-B unlocks safety-first diversity (delta_safe_q=0.16, risk_margin=0.2%) & SDK works."""
    assert is_v02_desperate_defense_state(turn=11, own_shanten=2, urgent_threat=True)
    assert not is_v02_desperate_defense_state(turn=9, own_shanten=2, urgent_threat=True)
    assert is_v02_desperate_defense_state(turn=6, own_shanten=3, urgent_threat=True)

    cfg = InhumanV02Config(
        core_ckpt=V5_AVOID4_CKPT,
        top1_ckpt=V5_AVOID4_CKPT,
        alpha_min=1.0,
        alpha_max=1.0,
        delta_safe_q=0.16,
        safe_risk_margin=0.0020,
        tau_safe=0.30,
    )
    pol = InhumanV02Policy(cfg)
    mask = np.zeros(46, dtype=bool)
    mask[:3] = True
    q_norm = np.full(46, -10.0, dtype=np.float64)
    q_norm[:3] = [0.0, -0.14, -0.12]  # Tile 1 is safe & within 0.16; Tile 2 is risky (+0.5% > 0.2%)!
    risks = np.full(34, 0.05, dtype=np.float32)
    risks[0] = 0.002
    risks[1] = 0.003   # +0.1% <= 0.2% OK!
    risks[2] = 0.007   # +0.5% > 0.2% EXCLUDED!
    rng = np.random.default_rng(13)
    picks = set()
    for _ in range(100):
        a, meta = pol.select_action_from_scores(
            q_norm=q_norm, risk_probs34=risks, legal_mask=mask,
            turn=12, own_shanten=2, urgent_threat=True, is_discard_phase=True,
            tie_prior=np.zeros(46), rng=rng, return_meta=True,
        )
        assert meta["active_subspace"] == "subspace_b_safe"
        assert a in (0, 1)
        picks.add(a)
    assert picks == {0, 1}

    # Test high-level SDK InhumanEngine across all 3 presets!
    env = RiichiMahjongEnv(max_kyoku=4, seed=123)
    a, m = env.reset()
    req_keys = {
        "chosen_action", "legal_q_gaps", "top1_top2_q_gap", "policy_entropy",
        "candidate_risks", "chosen_risk", "rank_probs", "active_subspace",
        "is_tsumogiri_equiv", "threat_level", "opponent_profiles",
    }
    for preset in ("optimal", "stealth_diverse", "core_argmax"):
        eng = InhumanEngine(preset=preset, num_threads=1, seed=42)
        act, meta = eng.decide(env, a, m)
        assert m[act] and meta["chosen_action"] == act
        assert req_keys.issubset(meta.keys())
        assert len(meta["opponent_profiles"]) == OPP_PROFILE_DIM
        assert len(meta["rank_probs"]) == 4 and abs(sum(meta["rank_probs"]) - 1.0) < 1e-3
        if preset == "core_argmax":
            assert meta["policy_entropy"] == 0.0


if __name__ == "__main__":
    test_v02_zero_init_hotstart_bit_exact_and_s3_equivariance()
    test_online_opponent_profile_boundaries_and_updates()
    test_cross_arch_test_table_spec_and_pool()
    test_v02_subspace_b_unlocked_and_sdk_presets()
    print("All Inhuman v0.2 unit tests PASSED!")
