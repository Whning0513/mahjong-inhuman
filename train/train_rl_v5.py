"""V5 Modules 2 & 3: Adaptive Anchor-Release RL for `ART-Dual-SP-Endgame` (Avoid-4 & Top-1 Chaser).

Strictly pure CPU (CUDA_VISIBLE_DEVICES="").
Key V5 breakthroughs over V4:
  1. Hot-starts bit-for-bit from `v4_dagger.pt` via zero-initialized V5 Endgame Residual Heads.
  2. Differential Learning Rates: calm pretrained backbone (1.0e-5) + fast 20x endgame heads (2.0e-4).
  3. High-Res Regularized V5 Oracle Rank-Score Critic (`oracle_rank_critic_v5.pt`, 3,520 games + eg_global).
  4. State-Adaptive Teacher Anchor Release:
       - Normal East-1..South-2 frames: gentle KL + DAgger Q-Anchor protects 93% Mortal mid-game polish.
       - Critical Endgame / Rank-Flip frames (South-3, All-Last, HORA rank-flip, -1000 riichi drop,
         <=3000 noten-bappu boundary): RELEASE KL by 5x + 2.0x PPO weight so ART surpasses Mortal v4!
  5. Exact Counterfactual HORA/Minogashi Supervision:
       - On All-Last `hora_ends_game` frames where passing is legal, compares exact deterministic
         terminal utility `U(HORA; w, alpha)` against High-Res Oracle continuation `V_oracle`,
         directly teaching surgical minogashi (skipping 4th-locking cheap Ron) & rank-flip wins!
  6. Modular `--utility-weights`, `--score-alpha`, `--risk-guard-coef`, `--select-metric` supports
     both `V5-Ultra-Avoid4` (`1.4,0.6,0.0,-2.2`, alpha=0.10) and `V5-Ultra-Top1` (`1.8,0.3,-0.5,-1.6`, alpha=0.30).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import ACT_HORA, ACT_PASS, ENDGAME_GLOBAL_DIM, ENDGAME_TILE_DIM
from eval.arena_mp import MLEAGUE_UMA, run_mp_arena
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig
from models.v5_factory import load_art_v5_checkpoint
from train.train_dagger_v4 import MixedDAggerStore, compute_dagger_weighted_loss


def _rollout_v5_worker(
    args: tuple[int, int, int, int, float, float, list[float], float, float, str, str]
) -> dict[str, np.ndarray]:
    wid, num_games, max_kyoku, seed, temp, gamma, u_weights, score_alpha, dealin_pen, actor_path, ref_path = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher
    from env.obs_encoder import (
        encode_endgame_features,
        encode_events,
        encode_observation_v3_and_edges,
        encode_oracle_and_labels,
    )
    from env.riichi_env import RiichiMahjongEnv, RuleShantenBot

    rng = np.random.default_rng(seed + wid * 6311)
    uw = np.asarray(u_weights, dtype=np.float32)

    actor, _ = load_art_v5_checkpoint(actor_path)
    actor.eval()
    ref_model = actor if ref_path == actor_path else load_art_v5_checkpoint(ref_path)[0].eval()

    mortal_v4 = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.05)
    mortal_human = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=False, temperature=0.35)
    mortal_human.mortal = mortal_v4.mortal
    mortal_human.current_dqn = mortal_v4.current_dqn
    mortal_human.aux_net = mortal_v4.aux_net
    greedy_bot = RuleShantenBot(defense=False, noise_std=0.06, seed=seed + wid * 11)

    obs_l, edg_l, ora_l, mask_l, act_l, oldlp_l = [], [], [], [], [], []
    ef_l, et_l, em_l = [], [], []
    egg_l, egt_l = [], []
    risk_l, rpts_l, oten_l, ohand_l = [], [], [], []
    rank_l, score_l, cur_score_l, ret_l = [], [], [], []
    game_ranks, game_ms_pts, game_ml_pts = [], [], []

    @torch.inference_mode()
    def act_v5_batch(model: nn.Module, envs, seats, masks, sample_temp: float):
        obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b = [], [], [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            egg, egt = encode_endgame_features(e, s, m)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
            egg_b.append(egg)
            egt_b.append(egt)
        out = model(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
            eg_global=torch.from_numpy(np.stack(egg_b, axis=0)),
            eg_tile=torch.from_numpy(np.stack(egt_b, axis=0)),
        )
        logits = out.policy_logits
        true_lp = F.log_softmax(logits, dim=-1)
        if sample_temp <= 1e-6:
            acts = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / sample_temp, dim=-1)
            acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
        act_lp = true_lp.gather(1, acts.unsqueeze(1)).squeeze(1)
        return acts.tolist(), act_lp.tolist(), obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b

    vec_n = min(num_games, 8)
    started = 0
    while started < num_games:
        cur_b = min(vec_n, num_games - started)
        envs, l_seats, seat_kinds, active_a, active_m = [], [], [], [], []
        ep_recs: list[list[dict[str, Any]]] = [[] for _ in range(cur_b)]
        ep_k_start = [0] * cur_b

        for i in range(cur_b):
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=seed + wid * 1000 + started + i)
            a0, m0 = env.reset()
            envs.append(env)
            ls = int(rng.integers(4))
            l_seats.append(ls)
            # Heavy True Mortal v4 sparring (58%) + self (20%) + ref (12%) + human/greedy (10%)
            sk = [""] * 4
            sk[ls] = "learner"
            for s in range(4):
                if s == ls:
                    continue
                u = float(rng.random())
                if u < 0.58:
                    sk[s] = "mortal"
                elif u < 0.78:
                    sk[s] = "self_opp"
                elif u < 0.90:
                    sk[s] = "ref"
                elif u < 0.96:
                    sk[s] = "human"
                else:
                    sk[s] = "greedy"
            seat_kinds.append(sk)
            active_a.append(a0)
            active_m.append(m0)
        started += cur_b

        alive = [True] * cur_b
        while any(alive):
            groups: dict[str, list[int]] = {}
            for i in range(cur_b):
                if alive[i]:
                    groups.setdefault(seat_kinds[i][active_a[i]], []).append(i)

            chosen: dict[int, int] = {}
            for k, e_idxs in groups.items():
                e_sub = [envs[i] for i in e_idxs]
                s_sub = [active_a[i] for i in e_idxs]
                m_sub = [active_m[i] for i in e_idxs]
                if k == "learner":
                    acts, lps, obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b = act_v5_batch(actor, e_sub, s_sub, m_sub, temp)
                    for loc, i in enumerate(e_idxs):
                        chosen[i] = acts[loc]
                        if int(np.sum(m_sub[loc])) > 1:
                            ora = encode_oracle_and_labels(envs[i], s_sub[loc])
                            ep_recs[i].append(
                                {
                                    "obs": obs_b[loc].astype(np.float16),
                                    "sp_edges": np.clip(np.rint(edg_b[loc] * 255.0), 0, 255).astype(np.uint8),
                                    "oracle_obs": np.clip(np.rint(ora["oracle_obs"] * 255.0), 0, 255).astype(np.uint8),
                                    "legal_mask": m_sub[loc].astype(bool),
                                    "action": int(acts[loc]),
                                    "old_logp": float(lps[loc]),
                                    "event_feats": ef_b[loc].astype(np.float16),
                                    "event_tiles": et_b[loc].astype(np.uint8),
                                    "event_mask": em_b[loc].astype(bool),
                                    "eg_global": egg_b[loc].astype(np.float16),
                                    "eg_tile": egt_b[loc].astype(np.float16),
                                    "deal_in_risk": (ora["deal_in_risk"] > 0.5).astype(np.uint8),
                                    "deal_in_pts": ora["deal_in_pts"].astype(np.float16),
                                    "opp_tenpai": (ora["opp_tenpai"] > 0.5).astype(np.uint8),
                                    "opp_hand": np.clip(np.rint(ora["opp_hand"] * 255.0), 0, 255).astype(np.uint8),
                                    "cur_score": float(envs[i].players[s_sub[loc]].score),
                                    "dealt_in_kyoku": 0.0,
                                }
                            )
                elif k == "self_opp":
                    acts, *_ = act_v5_batch(actor, e_sub, s_sub, m_sub, 0.12)
                    for i, a in zip(e_idxs, acts):
                        chosen[i] = a
                elif k == "ref":
                    acts, *_ = act_v5_batch(ref_model, e_sub, s_sub, m_sub, 0.08)
                    for i, a in zip(e_idxs, acts):
                        chosen[i] = a
                elif k == "mortal":
                    acts = mortal_v4.act_batch(e_sub, s_sub, m_sub)
                    for i, a in zip(e_idxs, acts):
                        chosen[i] = a
                elif k == "human":
                    acts = mortal_human.act_batch(e_sub, s_sub, m_sub)
                    for i, a in zip(e_idxs, acts):
                        chosen[i] = a
                else:
                    for i, e, s, m in zip(e_idxs, e_sub, s_sub, m_sub):
                        chosen[i] = greedy_bot.act(e, s, m)

            for i, a in chosen.items():
                nxt_a, nxt_m, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    out_k = info.get("outcome", {})
                    if out_k.get("loser", -1) == l_seats[i]:
                        if len(ep_recs[i]) > ep_k_start[i]:
                            ep_recs[i][-1]["dealt_in_kyoku"] = 1.0
                    ep_k_start[i] = len(ep_recs[i])

                if done:
                    alive[i] = False
                    ranks = envs[i].final_ranks()
                    lr = int(ranks[l_seats[i]])
                    l_score = float(envs[i].players[l_seats[i]].score)
                    sc_norm = (l_score - 25000.0) / 10000.0
                    term_u = float(uw[lr]) + score_alpha * sc_norm
                    game_ranks.append(lr)
                    game_ms_pts.append(float([140.0, 60.0, 0.0, -220.0][lr]) + (l_score - 25000.0) / 1000.0)
                    game_ml_pts.append(float(MLEAGUE_UMA[lr]) + (l_score - 25000.0) / 1000.0)

                    nr = len(ep_recs[i])
                    for t_idx, rec in enumerate(ep_recs[i]):
                        disc = gamma ** (nr - 1 - t_idx)
                        ret = term_u * disc - dealin_pen * rec["dealt_in_kyoku"]
                        obs_l.append(rec["obs"])
                        edg_l.append(rec["sp_edges"])
                        ora_l.append(rec["oracle_obs"])
                        mask_l.append(rec["legal_mask"])
                        act_l.append(rec["action"])
                        oldlp_l.append(rec["old_logp"])
                        ef_l.append(rec["event_feats"])
                        et_l.append(rec["event_tiles"])
                        em_l.append(rec["event_mask"])
                        egg_l.append(rec["eg_global"])
                        egt_l.append(rec["eg_tile"])
                        risk_l.append(rec["deal_in_risk"])
                        rpts_l.append(rec["deal_in_pts"])
                        oten_l.append(rec["opp_tenpai"])
                        ohand_l.append(rec["opp_hand"])
                        rank_l.append(lr)
                        score_l.append(l_score)
                        cur_score_l.append(rec["cur_score"])
                        ret_l.append(float(ret))
                else:
                    active_a[i] = nxt_a
                    active_m[i] = nxt_m

    return {
        "obs": np.stack(obs_l, axis=0),
        "sp_edges": np.stack(edg_l, axis=0),
        "oracle_obs": np.stack(ora_l, axis=0),
        "legal_mask": np.stack(mask_l, axis=0),
        "action": np.asarray(act_l, dtype=np.int64),
        "old_logp": np.asarray(oldlp_l, dtype=np.float32),
        "event_feats": np.stack(ef_l, axis=0),
        "event_tiles": np.stack(et_l, axis=0),
        "event_mask": np.stack(em_l, axis=0),
        "eg_global": np.stack(egg_l, axis=0),
        "eg_tile": np.stack(egt_l, axis=0),
        "deal_in_risk": np.stack(risk_l, axis=0),
        "deal_in_pts": np.stack(rpts_l, axis=0),
        "opp_tenpai": np.stack(oten_l, axis=0),
        "opp_hand": np.stack(ohand_l, axis=0),
        "final_rank": np.asarray(rank_l, dtype=np.int64),
        "final_score": np.asarray(score_l, dtype=np.float32),
        "cur_score": np.asarray(cur_score_l, dtype=np.float32),
        "return_target": np.asarray(ret_l, dtype=np.float32),
        "game_ranks": np.asarray(game_ranks, dtype=np.int64),
        "game_ms_pts": np.asarray(game_ms_pts, dtype=np.float32),
        "game_ml_pts": np.asarray(game_ml_pts, dtype=np.float32),
    }


def v5_adaptive_rl_update(
    actor: nn.Module,
    ref_actor: nn.Module,
    oracle_critic: AsymmetricOracleCritic,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    batch_np: dict[str, np.ndarray],
    anchor_store: MixedDAggerStore,
    utility_weights: torch.Tensor,
    score_alpha: float,
    rng: np.random.Generator,
    batch_size: int = 256,
    ppo_epochs: int = 2,
    clip_eps: float = 0.14,
    kl_coef: float = 0.28,
    endgame_kl_scale: float = 0.18,
    max_kl_stop: float = 0.025,
    anchor_weight: float = 0.25,
    risk_guard_coef: float = 0.12,
    learner_threads: int = 32,
) -> dict[str, float]:
    torch.set_num_threads(learner_threads)
    N = len(batch_np["action"])
    obs_all = torch.from_numpy(batch_np["obs"].astype(np.float32))
    edg_all = torch.from_numpy(batch_np["sp_edges"].astype(np.float32) * (1.0 / 255.0))
    ora_all = torch.from_numpy(batch_np["oracle_obs"].astype(np.float32) * (1.0 / 255.0))
    mask_all = torch.from_numpy(batch_np["legal_mask"])
    act_all = torch.from_numpy(batch_np["action"])
    olp_all = torch.from_numpy(batch_np["old_logp"])
    ef_all = torch.from_numpy(batch_np["event_feats"].astype(np.float32))
    et_all = torch.from_numpy(batch_np["event_tiles"].astype(np.int64))
    em_all = torch.from_numpy(batch_np["event_mask"])
    egg_all = torch.from_numpy(batch_np["eg_global"].astype(np.float32))
    egt_all = torch.from_numpy(batch_np["eg_tile"].astype(np.float32))
    ret_all = torch.from_numpy(batch_np["return_target"])
    rnk_all = torch.from_numpy(batch_np["final_rank"])
    sc_all = torch.from_numpy((batch_np["final_score"] - 25000.0) / 10000.0).clamp(-3.5, 4.5)
    cur_sc_all = torch.from_numpy(batch_np["cur_score"])
    rsk_all = torch.from_numpy(batch_np["deal_in_risk"].astype(np.float32))
    rpts_all = torch.from_numpy(batch_np["deal_in_pts"].astype(np.float32))
    oten_all = torch.from_numpy(batch_np["opp_tenpai"].astype(np.float32))
    ohand_all = torch.from_numpy(batch_np["opp_hand"].astype(np.float32) * (1.0 / 255.0))

    # Precompute High-Res V5 Structured Oracle Baseline U(p, s_hat; w, alpha) & Ref policy
    oracle_critic.eval()
    ref_actor.eval()
    ora_util = torch.empty(N, dtype=torch.float32)
    ora_p4 = torch.empty(N, dtype=torch.float32)
    ref_lps, ref_exp_risk = [], []
    with torch.inference_mode():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            _, rp, sc_p = oracle_critic.forward_structured(obs_all[s:e], ora_all[s:e], egg_all[s:e])
            ora_util[s:e] = AsymmetricOracleCritic.compute_utility(rp, sc_p, utility_weights, score_alpha)
            ora_p4[s:e] = rp[:, 3]
            ro = ref_actor(
                obs_all[s:e],
                legal_mask=mask_all[s:e],
                event_feats=ef_all[s:e],
                event_tiles=et_all[s:e],
                event_mask=em_all[s:e],
                sp_edges=edg_all[s:e],
                eg_global=egg_all[s:e],
                eg_tile=egt_all[s:e],
            )
            rlp = F.log_softmax(ro.policy_logits, dim=-1)
            ref_lps.append(rlp)
            dm = mask_all[s:e, :34].float()
            rp_d = rlp.exp()[:, :34] * dm
            rp_d = rp_d / rp_d.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            ref_exp_risk.append((rp_d * rsk_all[s:e]).sum(dim=-1))
    ref_lp_all = torch.cat(ref_lps, dim=0)
    ref_risk_all = torch.cat(ref_exp_risk, dim=0)

    adv_raw = ret_all - ora_util
    adv_norm = ((adv_raw - adv_raw.mean()) / adv_raw.std().clamp_min(1e-5)).clamp(-2.8, 2.8)

    # Identify critical Endgame / Rank-Flip states for State-Adaptive Anchor Release!
    is_crit_eg = (
        (egg_all[:, 4] > 0.5)   # South-3
        | (egg_all[:, 5] > 0.5) # South-4 / All-Last
        | (egg_all[:, 16] > 0.5) # hora_locks_4th
        | (egg_all[:, 18] > 0.5) # hora_escapes_4th
        | (egg_all[:, 19] > 0.5) # hora_reverses_to_1st
        | (egg_all[:, 23] > 0.5) # riichi_drops_rank
    )
    avoid4_strength = float(max(0.0, (-utility_weights[3].item() - utility_weights[0].item()) / max(abs(utility_weights[3].item()), 1.0)))

    actor.train()
    oracle_critic.train()
    logs = {"pi_loss": 0.0, "kl_mid": 0.0, "kl_eg": 0.0, "eg_cf": 0.0, "rg": 0.0, "anc": 0.0, "ora_nll": 0.0, "ent": 0.0, "n": 0, "early_stop": 0}
    stop_early = False

    for _ep in range(ppo_epochs):
        if stop_early:
            break
        perm = torch.randperm(N)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 32:
                continue

            # Gentle critic adaptation (prevent overwriting 3,520-game pretraining!)
            opt_critic.zero_grad(set_to_none=True)
            rl_o, _rp_o, sc_o = oracle_critic.forward_structured(obs_all[idx], ora_all[idx], egg_all[idx])
            ora_nll = F.cross_entropy(rl_o, rnk_all[idx], label_smoothing=0.02)
            (ora_nll + 0.30 * F.smooth_l1_loss(sc_o, sc_all[idx])).backward()
            torch.nn.utils.clip_grad_norm_(oracle_critic.parameters(), 1.0)
            opt_critic.step()

            opt_actor.zero_grad(set_to_none=True)
            out = actor(
                obs_all[idx],
                legal_mask=mask_all[idx],
                event_feats=ef_all[idx],
                event_tiles=et_all[idx],
                event_mask=em_all[idx],
                sp_edges=edg_all[idx],
                eg_global=egg_all[idx],
                eg_tile=egt_all[idx],
            )
            lp_all = F.log_softmax(out.policy_logits, dim=-1)
            p_all = lp_all.exp()
            new_lp = lp_all.gather(1, act_all[idx].unsqueeze(1)).squeeze(1)

            ratio = torch.exp((new_lp - olp_all[idx]).clamp(-3.0, 3.0))
            adv = adv_norm[idx]
            eg_f = is_crit_eg[idx].float()
            # 2.0x PPO emphasis on South-3 / All-Last / Rank-Flip decisions!
            ppo_w = 1.0 + 1.0 * eg_f
            ppo_surr = torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
            pi_loss = -(ppo_w * ppo_surr).mean()

            # State-Adaptive Teacher KL Anchor Release:
            # 1.0 * kl_coef on normal East-1..South-2; `endgame_kl_scale` (0.18x) on Endgame / Rank-Flip frames!
            kl_per = (p_all * (lp_all - ref_lp_all[idx]).clamp(-20.0, 20.0)).sum(dim=-1)
            kl_w = torch.where(is_crit_eg[idx], torch.full_like(kl_per, endgame_kl_scale), torch.ones_like(kl_per))
            kl_loss = (kl_w * kl_per).mean()
            kl_mid = float((kl_per * (1.0 - eg_f)).sum().item() / (1.0 - eg_f).sum().clamp_min(1.0).item())
            kl_eg = float((kl_per * eg_f).sum().item() / eg_f.sum().clamp_min(1.0).item())
            ent = -(p_all * lp_all.clamp(-20.0, 0.0)).sum(dim=-1).mean()

            # Exact Counterfactual All-Last HORA vs PASS Supervision!
            # When HORA ends the Hanchan AND PASS is legal, compare deterministic U(HORA) vs Oracle V(current):
            eg_b = egg_all[idx]
            cf_mask = (eg_b[:, 9] > 0.5) & (eg_b[:, 10] > 0.5) & mask_all[idx, ACT_HORA] & mask_all[idx, ACT_PASS]
            eg_cf_loss = torch.tensor(0.0)
            if cf_mask.any():
                new_rnk_oh = eg_b[cf_mask, 11:15]
                delta_pts = eg_b[cf_mask, 20] * 12000.0
                new_sc_n = (cur_sc_all[idx][cf_mask] + delta_pts - 25000.0) / 10000.0
                u_hora = (new_rnk_oh * utility_weights.unsqueeze(0)).sum(dim=-1) + score_alpha * new_sc_n
                u_cont = ora_util[idx][cf_mask]
                # Target action: PASS if taking HORA locks a strictly worse terminal utility than continuing!
                should_pass = u_hora < (u_cont - 0.08)
                should_hora = u_hora > (u_cont + 0.05)
                if should_pass.any() or should_hora.any():
                    cf_logits = out.policy_logits[cf_mask]
                    loss_parts = []
                    if should_pass.any():
                        loss_parts.append(F.cross_entropy(cf_logits[should_pass], torch.full((int(should_pass.sum()),), ACT_PASS, dtype=torch.long)))
                    if should_hora.any():
                        loss_parts.append(F.cross_entropy(cf_logits[should_hora], torch.full((int(should_hora.sum()),), ACT_HORA, dtype=torch.long)))
                    eg_cf_loss = sum(loss_parts) / len(loss_parts)

            # Conditional-discard Asymmetric Deal-in Risk Guard (never distorts riichi/ankan/tsumo!)
            disc_mask_i = mask_all[idx, :34].float()
            p_disc_raw = p_all[:, :34] * disc_mask_i
            p_disc_sum = p_disc_raw.sum(dim=-1, keepdim=True)
            p_disc = p_disc_raw / p_disc_sum.clamp_min(1e-6)
            rsk_i = rsk_all[idx] * disc_mask_i
            has_danger = (rsk_i.sum(dim=-1) > 0.5).float()
            has_safe = (((1.0 - rsk_all[idx]) * disc_mask_i).sum(dim=-1) > 0.5).float()
            active_guard = (p_disc_sum.squeeze(-1) > 0.05).float() * has_danger * has_safe

            pi_exp_risk = (p_disc * rsk_all[idx]).sum(dim=-1)
            p4_b = ora_p4[idx]
            defend_w = torch.where(p4_b < 0.55, torch.full_like(p4_b, 1.5), torch.full_like(p4_b, 0.45))
            excess_risk = F.relu(pi_exp_risk - ref_risk_all[idx])
            rg_per = active_guard * defend_w * (0.65 * pi_exp_risk + 1.15 * excess_risk)
            risk_guard = (rg_per.sum() / active_guard.sum().clamp_min(1.0)) * (1.0 + avoid4_strength)

            pos_w = torch.tensor(6.0)
            aux_rl = (
                F.binary_cross_entropy_with_logits(out.risk_logits, rsk_all[idx], pos_weight=pos_w)
                + 0.5 * F.smooth_l1_loss(out.risk_pts, rpts_all[idx])
                + F.binary_cross_entropy_with_logits(out.belief_tenpai_logits, oten_all[idx])
                + F.binary_cross_entropy_with_logits(out.belief_hand_logits, ohand_all[idx])
                + 0.15 * F.cross_entropy(out.rank_logits, rnk_all[idx])
            )

            # Offline V4-DAgger Q-Anchor on non-endgame general fundamentals (passes zero eg_global/eg_tile so backbone stays sharp!)
            anc_loss = torch.tensor(0.0)
            if anchor_weight > 0.0:
                ab = anchor_store.sample_mixed_batch(rng, batch_size=96, dagger_ratio=0.60)
                a_out = actor(
                    ab["obs"],
                    legal_mask=ab["legal_mask"],
                    event_feats=ab["event_feats"],
                    event_tiles=ab["event_tiles"],
                    event_mask=ab["event_mask"],
                    sp_edges=ab["sp_edges"],
                )
                anc_loss, _ = compute_dagger_weighted_loss(a_out, ab, actor.value_support, temp_kl=0.11)

            total_loss = (
                0.65 * pi_loss
                + kl_coef * kl_loss
                + 0.35 * eg_cf_loss
                + risk_guard_coef * risk_guard
                + 0.12 * aux_rl
                + anchor_weight * anc_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.6)
            opt_actor.step()

            logs["pi_loss"] += float(pi_loss.item())
            logs["kl_mid"] += kl_mid
            logs["kl_eg"] += kl_eg
            logs["eg_cf"] += float(eg_cf_loss.item())
            logs["rg"] += float(risk_guard.item())
            logs["anc"] += float(anc_loss.item())
            logs["ora_nll"] += float(ora_nll.item())
            logs["ent"] += float(ent.item())
            logs["n"] += 1

            if kl_mid > max_kl_stop:
                logs["early_stop"] = 1
                stop_early = True
                break

    n = max(1, logs.pop("n"))
    for k in ("pi_loss", "kl_mid", "kl_eg", "eg_cf", "rg", "anc", "ora_nll", "ent"):
        logs[k] = round(logs[k] / n, 4)
    return logs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="v5_ultra_avoid4")
    parser.add_argument("--init-ckpt", type=str, default="/data3/whn/mahjong_art/runs/v4_dagger/v4_dagger.pt")
    parser.add_argument("--oracle-ckpt", type=str, default="/data3/whn/mahjong_art/runs/v5_rl/oracle_rank_critic_v5.pt")
    parser.add_argument("--v3-dir", type=str, default="/data3/whn/mahjong_art/runs/mortal_distill_v3_1p6m")
    parser.add_argument("--dagger-dir", type=str, default="/data3/whn/mahjong_art/runs/v4_dagger_data")
    parser.add_argument("--utility-weights", type=str, default="1.4,0.6,0.0,-2.2")
    parser.add_argument("--score-alpha", type=float, default=0.10)
    parser.add_argument("--dealin-penalty", type=float, default=0.30)
    parser.add_argument("--select-metric", type=str, default="majsoul_pt", choices=["majsoul_pt", "mleague_pt", "avg_rank"])
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--rollout-games", type=int, default=256)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--learner-threads", type=int, default=32)
    parser.add_argument("--val-seeds", type=int, default=50)
    parser.add_argument("--lr-backbone", type=float, default=1.0e-5)
    parser.add_argument("--lr-endgame", type=float, default=2.0e-4)
    parser.add_argument("--lr-critic", type=float, default=2.0e-5)
    parser.add_argument("--kl-coef", type=float, default=0.28)
    parser.add_argument("--endgame-kl-scale", type=float, default=0.18)
    parser.add_argument("--anchor-weight", type=float, default=0.25)
    parser.add_argument("--risk-guard-coef", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=20270510)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/v5_rl_avoid4")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    u_weights_list = [float(x) for x in args.utility_weights.split(",")]
    assert len(u_weights_list) == 4
    u_weights_t = torch.tensor(u_weights_list, dtype=torch.float32)

    actor, cfg = load_art_v5_checkpoint(args.init_ckpt)
    ref_actor = copy.deepcopy(actor).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    ora_ck = torch.load(args.oracle_ckpt, map_location="cpu", weights_only=False)
    ora_cfg = OracleCriticConfig(**ora_ck["config"])
    oracle_critic = AsymmetricOracleCritic(ora_cfg)
    oracle_critic.load_state_dict(ora_ck["state_dict"], strict=True)

    # Differential LR parameter groups: fast Endgame Residual Heads (20x) + calm pretrained Backbone
    eg_params, base_params = [], []
    for n, p in actor.named_parameters():
        if n.startswith(("eg_global_res.", "eg_action_res.", "eg_tile_res.", "eg_aka_res.")):
            eg_params.append(p)
        else:
            base_params.append(p)
    opt_actor = torch.optim.AdamW(
        [
            {"params": base_params, "lr": args.lr_backbone, "weight_decay": 1e-2},
            {"params": eg_params, "lr": args.lr_endgame, "weight_decay": 1e-2},
        ]
    )
    opt_critic = torch.optim.AdamW(oracle_critic.parameters(), lr=args.lr_critic, weight_decay=3e-2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "ref_v5_init.pt"
    cur_path = out_dir / "actor_current.pt"
    torch.save({"arch": "art_v5_endgame", "config": cfg, "state_dict": ref_actor.state_dict()}, ref_path)
    torch.save({"arch": "art_v5_endgame", "config": cfg, "state_dict": actor.state_dict()}, cur_path)

    anchor_store = MixedDAggerStore(args.v3_dir, args.dagger_dir, rank=0, world_size=7)

    def get_score(ev: dict) -> float:
        if args.select_metric == "majsoul_pt":
            return float(ev["avg_majsoul_pt"]["mean"])
        if args.select_metric == "mleague_pt":
            return float(ev["avg_mleague_pt"]["mean"])
        return -float(ev["avg_rank"]["mean"])

    ev0 = run_mp_arena(
        agent_specs=[
            {"kind": "art_v5_endgame", "ckpt": str(ref_path), "name": f"{args.name}-Val0", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-0", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-1", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-2", "temperature": 0.0},
        ],
        num_seeds=args.val_seeds,
        max_kyoku=args.max_kyoku,
        base_seed=700000,
        workers=min(args.workers, args.val_seeds),
        label=f"Val0_{args.name}",
    )
    best_sel = get_score(ev0)
    print(
        f"=== V5 Adaptive RL [{args.name}] | w={u_weights_list} | alpha={args.score_alpha} | select={args.select_metric} ===\n"
        f"[Val0] 200g vs 3x Mortal: avg_rank={ev0['avg_rank']['mean']:.3f} ± {ev0['avg_rank']['se']:.3f} | "
        f"ms_pt={ev0['avg_majsoul_pt']['mean']:+.2f} | ml_pt={ev0['avg_mleague_pt']['mean']:+.2f} | "
        f"1st={ev0['rank_rates'][0]*100:.1f}% | 4th={ev0['rank_rates'][3]*100:.1f}% | "
        f"win={ev0['win_rate']*100:.1f}% ({ev0['avg_win_pts']:.0f}) | dealin={ev0['deal_in_rate']*100:.1f}%",
        flush=True,
    )
    torch.save({"arch": "art_v5_endgame", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)}, out_dir / f"{args.name}_best.pt")

    ctx = mp.get_context("spawn")
    history: list[dict[str, Any]] = [{"iter": 0, "val": ev0}]

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        nw = max(1, min(args.workers, args.rollout_games))
        per, rem = args.rollout_games // nw, args.rollout_games % nw
        tasks = [
            (
                w, per + (1 if w < rem else 0), args.max_kyoku, args.seed + it * 10000,
                0.70, 0.995, u_weights_list, args.score_alpha, args.dealin_penalty, str(cur_path), str(ref_path),
            )
            for w in range(nw)
        ]
        with ctx.Pool(processes=nw) as pool:
            parts = pool.map(_rollout_v5_worker, tasks)
        t_roll = time.perf_counter() - t0
        merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
        n_steps = len(merged["action"])
        r_rank = float(merged["game_ranks"].mean() + 1.0)
        r_ms = float(merged["game_ms_pts"].mean())
        r_ml = float(merged["game_ml_pts"].mean())

        t1 = time.perf_counter()
        u_st = v5_adaptive_rl_update(
            actor=actor,
            ref_actor=ref_actor,
            oracle_critic=oracle_critic,
            opt_actor=opt_actor,
            opt_critic=opt_critic,
            batch_np=merged,
            anchor_store=anchor_store,
            utility_weights=u_weights_t,
            score_alpha=args.score_alpha,
            rng=rng,
            kl_coef=args.kl_coef,
            endgame_kl_scale=args.endgame_kl_scale,
            anchor_weight=args.anchor_weight,
            risk_guard_coef=args.risk_guard_coef,
            learner_threads=args.learner_threads,
        )
        t_upd = time.perf_counter() - t1
        torch.save({"arch": "art_v5_endgame", "config": cfg, "state_dict": actor.state_dict()}, cur_path)

        print(
            f"[{args.name} Iter {it:02d}/{args.iters}] steps={n_steps:,} ({t_roll:.1f}s roll / {t_upd:.1f}s upd) | "
            f"league_r={r_rank:.3f} (ms={r_ms:+.1f}, ml={r_ml:+.1f}) | kl_mid={u_st['kl_mid']:.4f} kl_eg={u_st['kl_eg']:.4f} | "
            f"cf={u_st['eg_cf']:.3f} | rg={u_st['rg']:.4f} | ent={u_st['ent']:.3f} | ora={u_st['ora_nll']:.3f}",
            flush=True,
        )

        ev_dict = None
        if it in (2, 4, args.iters):
            ev = run_mp_arena(
                agent_specs=[
                    {"kind": "art_v5_endgame", "ckpt": str(cur_path), "name": f"{args.name}-it{it}", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-0", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-1", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-2", "temperature": 0.0},
                ],
                num_seeds=args.val_seeds,
                max_kyoku=args.max_kyoku,
                base_seed=700000,
                workers=min(args.workers, args.val_seeds),
                label=f"Val_{args.name}_it{it}",
            )
            ev_dict = {
                k: ev[k]
                for k in (
                    "avg_rank", "avg_majsoul_pt", "avg_mleague_pt", "avg_tenhou9_pt", "avg_houou_pt",
                    "rank_rates", "top2_rate", "win_rate", "avg_win_pts", "deal_in_rate",
                    "riichi_rate", "call_rate", "all_last_minogashi", "all_last_reversal_rate", "elapsed_sec",
                )
            }
            print(
                f"  -> Val 200g vs 3x Mortal ({ev['elapsed_sec']}s): "
                f"avg_rank={ev['avg_rank']['mean']:.3f} ± {ev['avg_rank']['se']:.3f} | "
                f"ms_pt={ev['avg_majsoul_pt']['mean']:+.2f} | ml_pt={ev['avg_mleague_pt']['mean']:+.2f} | "
                f"1st={ev['rank_rates'][0]*100:.1f}% | 4th={ev['rank_rates'][3]*100:.1f}% | "
                f"win={ev['win_rate']*100:.1f}% ({ev['avg_win_pts']:.0f}) | dealin={ev['deal_in_rate']*100:.1f}% | "
                f"mino={ev['all_last_minogashi']} rev={ev['all_last_reversal_rate']*100:.1f}%",
                flush=True,
            )
            sc_val = get_score(ev)
            if sc_val >= best_sel:
                best_sel = sc_val
                torch.save(
                    {"arch": "art_v5_endgame", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)},
                    out_dir / f"{args.name}_best.pt",
                )
                print(f"  *** New best {args.name} saved ({args.select_metric}={best_sel:+.3f}) ***", flush=True)

        history.append({"iter": it, "steps": n_steps, "league_rank": round(r_rank, 4), "update": u_st, "val": ev_dict})
        (out_dir / f"{args.name}_history.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"arch": "art_v5_endgame", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)},
        out_dir / f"{args.name}_final.pt",
    )
    print(f"V5 RL [{args.name}] complete! Best {args.select_metric}={best_sel:+.3f}. Saved in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
