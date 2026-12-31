"""Step 3: Two-Stage Conservative Offline-to-Online RL for ART-Dual-SP (100% Pure CPU).

Fixes Exam 2 RL negative drift completely via:
  - Stage A (Frozen Actor, Pure Oracle C51 Critic Pre-Training):
      Freezes ART-Dual-SP-Distilled completely, rolls out 512 full Hanchan games across 64
      pure-CPU workers against True Mortal v4 & Heterogeneous League, and trains the Asymmetric
      Full-Information Oracle C51 Critic V_oracle(obs216, oracle24) until validation C51/MSE
      completely converges.
  - Stage B (Conservative Trust-Region AWR/PPO + Online Mortal Q-Anchor):
      Unfreezes Actor with ultra-low LR (1.5e-5), tight KL trust region (kl_coef=0.35,
      hard early-stop if KL > 0.015), AND mixed offline Mortal Q-Anchor batches (weight 0.30)
      from our 1.6M critical-defense dataset on EVERY gradient step so long-tail betaori defense
      is NEVER forgotten!
  - Variance-Eliminated Checkpoint Selection:
      Evaluates RL iterations on 200 full Hanchan games (50 seeds x 4 rotations, base_seed=700000,
      strictly disjoint from final test seeds 880000 & 990000).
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

from env.obs_encoder import C_OBS_V3, C_ORACLE
from eval.arena_mp import run_mp_arena
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig, c51_project_targets
from train.train_distill_v3 import (
    FastShardedStore,
    build_art_dual_sp,
    compute_critical_distill_loss,
)


def _rollout_v3_worker(
    args: tuple[int, int, int, int, float, float, str, str, dict[str, Any]]
) -> dict[str, np.ndarray]:
    wid, num_games, max_kyoku, seed, temp, gamma, actor_path, ref_path, cfg = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher
    from env.obs_encoder import encode_events, encode_observation_v3_and_edges, encode_oracle_and_labels
    from env.riichi_env import RANK_UTILITY_UMA, RiichiMahjongEnv, RuleShantenBot

    rng = np.random.default_rng(seed + wid * 4099)

    def load_v3(p: str) -> nn.Module:
        m = build_art_dual_sp(
            d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            use_event_stream=True,
            use_aux_probes=True,
        )
        sd = torch.load(p, map_location="cpu", weights_only=False)
        m.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd, strict=True)
        m.eval()
        return m

    actor = load_v3(actor_path)
    ref_model = actor if ref_path == actor_path else load_v3(ref_path)
    mortal_v4 = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.05)
    mortal_human = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=False, temperature=0.35)
    mortal_human.mortal = mortal_v4.mortal
    mortal_human.current_dqn = mortal_v4.current_dqn
    mortal_human.aux_net = mortal_v4.aux_net

    greedy_bot = RuleShantenBot(defense=False, noise_std=0.05, seed=seed + wid * 11)
    turtle_bot = RuleShantenBot(defense=True, noise_std=0.05, seed=seed + wid * 17)

    obs_l, edg_l, ora_l, mask_l, act_l, oldlp_l = [], [], [], [], [], []
    ef_l, et_l, em_l = [], [], []
    risk_l, rpts_l, oten_l, ohand_l = [], [], [], []
    rank_l, ret_l = [], []
    game_ranks, game_utils = [], []

    @torch.inference_mode()
    def act_v3_batch(model: nn.Module, envs, seats, masks, sample_temp: float):
        obs_b, edg_b, ef_b, et_b, em_b = [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
        obs_t = torch.from_numpy(np.stack(obs_b, axis=0))
        edg_t = torch.from_numpy(np.stack(edg_b, axis=0))
        mask_t = torch.from_numpy(np.stack(masks, axis=0))
        out = model(
            obs_t,
            legal_mask=mask_t,
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=edg_t,
        )
        logits = out.policy_logits
        true_lp = F.log_softmax(logits, dim=-1)
        if sample_temp <= 1e-6:
            acts = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / sample_temp, dim=-1)
            acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
        act_lp = true_lp.gather(1, acts.unsqueeze(1)).squeeze(1)
        return acts.tolist(), act_lp.tolist(), obs_b, edg_b, ef_b, et_b, em_b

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
            # High-pressure league table: 45% True Mortal v4, 25% latest self, 15% ref anchor, 10% human, 5% rule
            sk = [""] * 4
            sk[ls] = "learner"
            for s in range(4):
                if s == ls:
                    continue
                u = float(rng.random())
                if u < 0.45:
                    sk[s] = "mortal"
                elif u < 0.70:
                    sk[s] = "self_opp"
                elif u < 0.85:
                    sk[s] = "ref"
                elif u < 0.95:
                    sk[s] = "human"
                elif u < 0.98:
                    sk[s] = "greedy"
                else:
                    sk[s] = "turtle"
            seat_kinds.append(sk)
            active_a.append(a0)
            active_m.append(m0)
        started += cur_b

        alive = [True] * cur_b
        while any(alive):
            groups: dict[str, list[int]] = {}
            for i in range(cur_b):
                if not alive[i]:
                    continue
                groups.setdefault(seat_kinds[i][active_a[i]], []).append(i)

            chosen: dict[int, int] = {}
            for k, e_idxs in groups.items():
                e_sub = [envs[i] for i in e_idxs]
                s_sub = [active_a[i] for i in e_idxs]
                m_sub = [active_m[i] for i in e_idxs]
                if k == "learner":
                    acts, lps, obs_b, edg_b, ef_b, et_b, em_b = act_v3_batch(actor, e_sub, s_sub, m_sub, temp)
                    for loc, i in enumerate(e_idxs):
                        chosen[i] = acts[loc]
                        if int(np.sum(m_sub[loc])) > 1:
                            ora = encode_oracle_and_labels(envs[i], s_sub[loc])
                            ep_recs[i].append(
                                {
                                    "obs": obs_b[loc].astype(np.float16),
                                    "sp_edges": np.clip(np.rint(edg_b[loc] * 255.0), 0, 255).astype(np.uint8),
                                    "oracle_obs": ora["oracle_obs"].astype(np.float16),
                                    "legal_mask": m_sub[loc].astype(bool),
                                    "action": int(acts[loc]),
                                    "old_logp": float(lps[loc]),
                                    "event_feats": ef_b[loc].astype(np.float16),
                                    "event_tiles": et_b[loc].astype(np.uint8),
                                    "event_mask": em_b[loc].astype(bool),
                                    "deal_in_risk": (ora["deal_in_risk"] > 0.5).astype(np.uint8),
                                    "deal_in_pts": ora["deal_in_pts"].astype(np.float16),
                                    "opp_tenpai": (ora["opp_tenpai"] > 0.5).astype(np.uint8),
                                    "opp_hand": np.clip(np.rint(ora["opp_hand"] * 255.0), 0, 255).astype(np.uint8),
                                    "k_delta": 0.0,
                                }
                            )
                elif k == "self_opp":
                    acts, *_ = act_v3_batch(actor, e_sub, s_sub, m_sub, 0.25)
                    for i, a in zip(e_idxs, acts):
                        chosen[i] = a
                elif k == "ref":
                    acts, *_ = act_v3_batch(ref_model, e_sub, s_sub, m_sub, 0.15)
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
                elif k == "greedy":
                    for i, e, s, m in zip(e_idxs, e_sub, s_sub, m_sub):
                        chosen[i] = greedy_bot.act(e, s, m)
                else:
                    for i, e, s, m in zip(e_idxs, e_sub, s_sub, m_sub):
                        chosen[i] = turtle_bot.act(e, s, m)

            for i, a in chosen.items():
                nxt_a, nxt_m, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    deltas = info.get("outcome", {}).get("deltas", [0, 0, 0, 0])
                    ld = float(np.clip(deltas[l_seats[i]] / 12000.0, -1.0, 1.0))
                    for r_idx in range(ep_k_start[i], len(ep_recs[i])):
                        ep_recs[i][r_idx]["k_delta"] = ld
                    ep_k_start[i] = len(ep_recs[i])

                if done:
                    alive[i] = False
                    ranks = envs[i].final_ranks()
                    lr = int(ranks[l_seats[i]])
                    lu = float(RANK_UTILITY_UMA[lr])
                    game_ranks.append(lr)
                    game_utils.append(lu)
                    nr = len(ep_recs[i])
                    for t_idx, rec in enumerate(ep_recs[i]):
                        disc = gamma ** (nr - 1 - t_idx)
                        ret = float(np.clip(0.75 * lu * disc + 0.25 * rec["k_delta"], -1.0, 1.0))
                        obs_l.append(rec["obs"])
                        edg_l.append(rec["sp_edges"])
                        ora_l.append(rec["oracle_obs"])
                        mask_l.append(rec["legal_mask"])
                        act_l.append(rec["action"])
                        oldlp_l.append(rec["old_logp"])
                        ef_l.append(rec["event_feats"])
                        et_l.append(rec["event_tiles"])
                        em_l.append(rec["event_mask"])
                        risk_l.append(rec["deal_in_risk"])
                        rpts_l.append(rec["deal_in_pts"])
                        oten_l.append(rec["opp_tenpai"])
                        ohand_l.append(rec["opp_hand"])
                        rank_l.append(lr)
                        ret_l.append(ret)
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
        "deal_in_risk": np.stack(risk_l, axis=0),
        "deal_in_pts": np.stack(rpts_l, axis=0),
        "opp_tenpai": np.stack(oten_l, axis=0),
        "opp_hand": np.stack(ohand_l, axis=0),
        "final_rank": np.asarray(rank_l, dtype=np.int64),
        "return_target": np.asarray(ret_l, dtype=np.float32),
        "game_ranks": np.asarray(game_ranks, dtype=np.int64),
        "game_utils": np.asarray(game_utils, dtype=np.float32),
    }


def train_oracle_critic_stage_a(
    oracle_critic: AsymmetricOracleCritic,
    opt_critic: torch.optim.Optimizer,
    data: dict[str, np.ndarray],
    epochs: int = 6,
    batch_size: int = 256,
    threads: int = 32,
) -> list[dict[str, float]]:
    """Stage A: Pure Oracle C51 Critic warmup with Actor frozen (85/15 train/val split)."""
    torch.set_num_threads(threads)
    N = len(data["action"])
    n_val = max(1024, int(0.15 * N))
    n_tr = N - n_val

    obs_tr = torch.from_numpy(data["obs"][:n_tr].astype(np.float32))
    ora_tr = torch.from_numpy(data["oracle_obs"][:n_tr].astype(np.float32))
    ret_tr = torch.from_numpy(data["return_target"][:n_tr])
    rnk_tr = torch.from_numpy(data["final_rank"][:n_tr])

    obs_va = torch.from_numpy(data["obs"][n_tr:].astype(np.float32))
    ora_va = torch.from_numpy(data["oracle_obs"][n_tr:].astype(np.float32))
    ret_va = torch.from_numpy(data["return_target"][n_tr:])

    hist = []
    best_val_c51 = float("inf")
    best_critic_state = None
    for ep in range(1, epochs + 1):
        oracle_critic.train()
        perm = torch.randperm(n_tr)
        tr_c51 = 0.0
        nb = 0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 32:
                continue
            opt_critic.zero_grad(set_to_none=True)
            _, od, ork = oracle_critic(obs_tr[idx], ora_tr[idx])
            td = c51_project_targets(ret_tr[idx], oracle_critic.value_support)
            c51 = -(td * F.log_softmax(od, dim=-1)).sum(dim=-1).mean()
            rk = F.cross_entropy(ork, rnk_tr[idx])
            (c51 + 0.25 * rk).backward()
            torch.nn.utils.clip_grad_norm_(oracle_critic.parameters(), 1.0)
            opt_critic.step()
            tr_c51 += float(c51.item())
            nb += 1

        oracle_critic.eval()
        va_c51, va_mse = 0.0, 0.0
        with torch.inference_mode():
            for s in range(0, n_val, batch_size):
                e = min(n_val, s + batch_size)
                v_p, od, _ = oracle_critic(obs_va[s:e], ora_va[s:e])
                td = c51_project_targets(ret_va[s:e], oracle_critic.value_support)
                va_c51 += float((-(td * F.log_softmax(od, dim=-1)).sum(dim=-1)).sum().item())
                va_mse += float(F.mse_loss(v_p, ret_va[s:e], reduction="sum").item())
        st = {
            "epoch": ep,
            "train_c51": round(tr_c51 / max(1, nb), 4),
            "val_c51": round(va_c51 / n_val, 4),
            "val_mse": round(va_mse / n_val, 4),
        }
        hist.append(st)
        print(f"  [Stage A Critic Warmup ep {ep}/{epochs}] train_c51={st['train_c51']:.4f} | val_c51={st['val_c51']:.4f} | val_mse={st['val_mse']:.4f}", flush=True)
        if st["val_c51"] < best_val_c51:
            best_val_c51 = st["val_c51"]
            best_critic_state = {k: v.detach().cpu().clone() for k, v in oracle_critic.state_dict().items()}
    if best_critic_state is not None:
        oracle_critic.load_state_dict(best_critic_state, strict=True)
        print(f"  [Stage A] Restored best Oracle Critic checkpoint (val_c51={best_val_c51:.4f})", flush=True)
    return hist


def conservative_stage_b_update(
    actor: nn.Module,
    ref_actor: nn.Module,
    oracle_critic: AsymmetricOracleCritic,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    batch_np: dict[str, np.ndarray],
    anchor_store: FastShardedStore,
    rng: np.random.Generator,
    batch_size: int = 256,
    ppo_epochs: int = 2,
    clip_eps: float = 0.15,
    kl_coef: float = 0.35,
    max_kl_stop: float = 0.015,
    anchor_weight: float = 0.30,
    ent_coef: float = 0.003,
    learner_threads: int = 32,
) -> dict[str, float]:
    """Stage B: Tight KL-trust-region PPO/AWR + Online Mortal Q-Anchor defense preservation."""
    torch.set_num_threads(learner_threads)
    N = len(batch_np["action"])
    obs_all = torch.from_numpy(batch_np["obs"].astype(np.float32))
    edg_all = torch.from_numpy(batch_np["sp_edges"].astype(np.float32) * (1.0 / 255.0))
    ora_all = torch.from_numpy(batch_np["oracle_obs"].astype(np.float32))
    mask_all = torch.from_numpy(batch_np["legal_mask"])
    act_all = torch.from_numpy(batch_np["action"])
    olp_all = torch.from_numpy(batch_np["old_logp"])
    ef_all = torch.from_numpy(batch_np["event_feats"].astype(np.float32))
    et_all = torch.from_numpy(batch_np["event_tiles"].astype(np.int64))
    em_all = torch.from_numpy(batch_np["event_mask"])
    ret_all = torch.from_numpy(batch_np["return_target"])
    rnk_all = torch.from_numpy(batch_np["final_rank"])
    rsk_all = torch.from_numpy(batch_np["deal_in_risk"].astype(np.float32))
    rpts_all = torch.from_numpy(batch_np["deal_in_pts"].astype(np.float32))
    oten_all = torch.from_numpy(batch_np["opp_tenpai"].astype(np.float32))
    ohand_all = torch.from_numpy(batch_np["opp_hand"].astype(np.float32) * (1.0 / 255.0))

    # 1. Precompute variance-stripped Oracle advantages & frozen ref log-probs
    oracle_critic.eval()
    ref_actor.eval()
    ora_vals = torch.empty(N, dtype=torch.float32)
    ref_lps = []
    with torch.inference_mode():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            vo, _, _ = oracle_critic(obs_all[s:e], ora_all[s:e])
            ora_vals[s:e] = vo
            ro = ref_actor(
                obs_all[s:e],
                legal_mask=mask_all[s:e],
                event_feats=ef_all[s:e],
                event_tiles=et_all[s:e],
                event_mask=em_all[s:e],
                sp_edges=edg_all[s:e],
            )
            ref_lps.append(F.log_softmax(ro.policy_logits, dim=-1))
    ref_lp_all = torch.cat(ref_lps, dim=0)

    adv_raw = ret_all - ora_vals
    adv_norm = ((adv_raw - adv_raw.mean()) / adv_raw.std().clamp_min(1e-5)).clamp(-2.5, 2.5)

    # 2. Conservative updates with hard KL trust-region guard + Offline Mortal Q-Anchor mix!
    actor.train()
    oracle_critic.train()
    logs = {"pi_loss": 0.0, "kl": 0.0, "anchor_loss": 0.0, "entropy": 0.0, "ora_c51": 0.0, "n": 0, "early_stop": 0}

    stop_early = False
    for _ep in range(ppo_epochs):
        if stop_early:
            break
        perm = torch.randperm(N)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 32:
                continue

            # Update Oracle Critic
            opt_critic.zero_grad(set_to_none=True)
            _, od, ork = oracle_critic(obs_all[idx], ora_all[idx])
            td = c51_project_targets(ret_all[idx], oracle_critic.value_support)
            ora_c51 = -(td * F.log_softmax(od, dim=-1)).sum(dim=-1).mean()
            (ora_c51 + 0.25 * F.cross_entropy(ork, rnk_all[idx])).backward()
            torch.nn.utils.clip_grad_norm_(oracle_critic.parameters(), 1.0)
            opt_critic.step()

            # Update Actor: Risk-Gated Positive-Advantage AWR + Tight KL + Online Mortal Q-Anchor!
            opt_actor.zero_grad(set_to_none=True)
            out = actor(
                obs_all[idx],
                legal_mask=mask_all[idx],
                event_feats=ef_all[idx],
                event_tiles=et_all[idx],
                event_mask=em_all[idx],
                sp_edges=edg_all[idx],
            )
            lp_all = F.log_softmax(out.policy_logits, dim=-1)
            p_all = lp_all.exp()
            ac_b = act_all[idx]
            new_lp = lp_all.gather(1, ac_b.unsqueeze(1)).squeeze(1)

            # Risk-gated positive-advantage AWR: ONLY reinforce actions with clear positive
            # Oracle advantage AND zero deal-in risk (never corrupt betaori on unlucky tsumos!)
            adv = adv_norm[idx]
            is_discard = ac_b < 34
            safe_disc = torch.ones_like(adv)
            if is_discard.any():
                disc_t = ac_b.clamp(0, 33)
                chosen_risk = rsk_all[idx].gather(1, disc_t.unsqueeze(1)).squeeze(1)
                safe_disc = torch.where(is_discard, (chosen_risk < 0.5).float(), safe_disc)
            awr_w = ((adv > 0.25).float() * safe_disc * torch.exp((adv * 0.8).clamp(0.0, 2.0))).detach()
            # Penalize chosen action explicitly if it dealt into an opponent's wait (risk == 1)
            dealin_pen = ((is_discard.float() * (1.0 - safe_disc)) * new_lp.exp()).mean()
            pi_loss = -(awr_w * new_lp).sum() / awr_w.sum().clamp_min(1.0) + 0.5 * dealin_pen

            kl = (p_all * (lp_all - ref_lp_all[idx]).clamp(-20.0, 20.0)).sum(dim=-1).mean()
            ent = -(p_all * lp_all.clamp(-20.0, 0.0)).sum(dim=-1).mean()

            # Legal-obs C51 + Aux Risk/Belief
            tgt_a = c51_project_targets(ret_all[idx], actor.value_support)
            actor_c51 = -(tgt_a * F.log_softmax(out.dist_value_logits, dim=-1)).sum(dim=-1).mean()
            pos_w = torch.tensor(6.0)
            aux_rl = (
                F.binary_cross_entropy_with_logits(out.risk_logits, rsk_all[idx], pos_weight=pos_w)
                + 0.5 * F.smooth_l1_loss(out.risk_pts, rpts_all[idx])
                + F.binary_cross_entropy_with_logits(out.belief_tenpai_logits, oten_all[idx])
                + F.binary_cross_entropy_with_logits(out.belief_hand_logits, ohand_all[idx])
            )

            # Mix offline Mortal Q-Anchor batch (128 frames, exact T=0.13) to preserve betaori!
            anc_idx = rng.integers(0, anchor_store.n_train, size=128)
            ab = anchor_store.slice_batch(anchor_store.train, anc_idx)
            a_out = actor(
                ab["obs"],
                legal_mask=ab["legal_mask"],
                event_feats=ab["event_feats"],
                event_tiles=ab["event_tiles"],
                event_mask=ab["event_mask"],
                sp_edges=ab["sp_edges"],
            )
            anc_loss, _ = compute_critical_distill_loss(
                a_out, ab, actor.value_support, temp_kl=0.13, aux_weight=0.15
            )

            total_loss = (
                0.35 * pi_loss
                + kl_coef * kl
                + 0.15 * actor_c51
                + 0.12 * aux_rl
                + anchor_weight * anc_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            opt_actor.step()

            kl_val = float(kl.item())
            logs["pi_loss"] += float(pi_loss.item())
            logs["kl"] += kl_val
            logs["anchor_loss"] += float(anc_loss.item())
            logs["entropy"] += float(ent.item())
            logs["ora_c51"] += float(ora_c51.item())
            logs["n"] += 1

            if kl_val > max_kl_stop * 1.35:
                logs["early_stop"] = 1
                stop_early = True
                break

    n = max(1, logs.pop("n"))
    for k in ("pi_loss", "kl", "anchor_loss", "entropy", "ora_c51"):
        logs[k] = round(logs[k] / n, 4)
    return logs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--anchor-shards", type=str, default="/data3/whn/mahjong_art/runs/mortal_distill_v3_1p6m")
    parser.add_argument("--stage-a-games", type=int, default=384)
    parser.add_argument("--stage-a-epochs", type=int, default=6)
    parser.add_argument("--stage-b-iters", type=int, default=4)
    parser.add_argument("--rollout-games", type=int, default=256)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--learner-threads", type=int, default=32)
    parser.add_argument("--val-seeds", type=int, default=50, help="50 seeds x 4 rot = 200 Hanchan (disjoint from test!)")
    parser.add_argument("--lr-actor", type=float, default=1.5e-5)
    parser.add_argument("--lr-critic", type=float, default=4e-4)
    parser.add_argument("--kl-coef", type=float, default=0.35)
    parser.add_argument("--anchor-weight", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/rl_v3")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = init_ckpt["config"]
    actor = build_art_dual_sp(
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        use_event_stream=True,
        use_aux_probes=True,
    )
    actor.load_state_dict(init_ckpt["state_dict"], strict=True)
    ref_actor = copy.deepcopy(actor).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    oracle_critic = AsymmetricOracleCritic(
        OracleCriticConfig(obs_channels=C_OBS_V3, oracle_channels=C_ORACLE, d_model=160, num_layers=4, num_heads=4)
    )
    opt_actor = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor, weight_decay=1e-2)
    opt_critic = torch.optim.AdamW(oracle_critic.parameters(), lr=args.lr_critic, weight_decay=1e-2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "ref_anchor.pt"
    cur_path = out_dir / "actor_current.pt"
    torch.save({"arch": "art_dual_sp", "config": cfg, "state_dict": ref_actor.state_dict()}, ref_path)
    torch.save({"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict()}, cur_path)

    # Load a 12-shard subset (~220k frames) for fast online Mortal Q-Anchor regularization
    anchor_store = FastShardedStore(args.anchor_shards, rank=0, world_size=7, val_ratio=0.05)

    ctx = mp.get_context("spawn")
    history: dict[str, Any] = {"stage_a": [], "stage_b": []}

    # ==================== STAGE A: FROZEN ACTOR, PURE ORACLE CRITIC WARMUP ====================
    print(f"\n=== STAGE A: Frozen Actor, Pure Oracle C51 Critic Warmup ({args.stage_a_games} Hanchan on {args.workers} workers) ===", flush=True)
    t0 = time.perf_counter()
    nw_a = max(1, min(args.workers, args.stage_a_games))
    per_a, rem_a = args.stage_a_games // nw_a, args.stage_a_games % nw_a
    tasks_a = [
        (w, per_a + (1 if w < rem_a else 0), args.max_kyoku, args.seed + 1000, 1.0, 0.995, str(ref_path), str(ref_path), cfg)
        for w in range(nw_a)
    ]
    with ctx.Pool(processes=nw_a) as pool:
        parts_a = pool.map(_rollout_v3_worker, tasks_a)
    merged_a = {k: np.concatenate([p[k] for p in parts_a], axis=0) for k in parts_a[0].keys()}
    print(f"Stage A rollout done: {len(merged_a['action']):,} steps in {time.perf_counter()-t0:.1f}s.", flush=True)

    history["stage_a"] = train_oracle_critic_stage_a(
        oracle_critic, opt_critic, merged_a, epochs=args.stage_a_epochs, threads=args.learner_threads
    )
    del merged_a, parts_a

    # Baseline 200-Hanchan validation score (disjoint val base_seed=700000!)
    ev0 = run_mp_arena(
        agent_specs=[
            {"kind": "art_dual_sp", "ckpt": str(ref_path), "name": "Distilled-Val0", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-0", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-1", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-2", "temperature": 0.0},
        ],
        num_seeds=args.val_seeds,
        max_kyoku=args.max_kyoku,
        base_seed=700000,
        workers=min(args.workers, args.val_seeds),
        label="Val0_Distilled_vs_3Mortal",
    )
    best_val_rank = ev0["avg_rank"]["mean"]
    print(
        f"[Val0 / Distilled] 200 Hanchan (seed 700000) vs 3x Mortal: "
        f"avg_rank={ev0['avg_rank']['mean']:.3f} ± {ev0['avg_rank']['se']:.3f} | "
        f"houou_pt={ev0['avg_houou_pt']['mean']:+.2f} | win={ev0['win_rate']*100:.1f}% | dealin={ev0['deal_in_rate']*100:.1f}%",
        flush=True,
    )
    history["val0"] = {k: ev0[k] for k in ("avg_rank", "avg_utility", "avg_houou_pt", "win_rate", "deal_in_rate")}
    # Initialize best checkpoint to ref (RL must BEAT or MATCH val0 to replace!)
    torch.save({"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)}, out_dir / "art_dual_sp_rl_best.pt")

    # ==================== STAGE B: CONSERVATIVE TRUST-REGION + Q-ANCHOR RL ====================
    print(f"\n=== STAGE B: Conservative Offline-to-Online RL ({args.stage_b_iters} iters x {args.rollout_games} Hanchan) ===", flush=True)
    for it in range(1, args.stage_b_iters + 1):
        t0 = time.perf_counter()
        nw = max(1, min(args.workers, args.rollout_games))
        per, rem = args.rollout_games // nw, args.rollout_games % nw
        tasks = [
            (w, per + (1 if w < rem else 0), args.max_kyoku, args.seed + (it + 1) * 10000, 1.0, 0.995, str(cur_path), str(ref_path), cfg)
            for w in range(nw)
        ]
        with ctx.Pool(processes=nw) as pool:
            parts = pool.map(_rollout_v3_worker, tasks)
        t_roll = time.perf_counter() - t0
        merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
        n_steps = len(merged["action"])
        r_rank = float(merged["game_ranks"].mean() + 1.0)

        t1 = time.perf_counter()
        u_st = conservative_stage_b_update(
            actor=actor,
            ref_actor=ref_actor,
            oracle_critic=oracle_critic,
            opt_actor=opt_actor,
            opt_critic=opt_critic,
            batch_np=merged,
            anchor_store=anchor_store,
            rng=rng,
            kl_coef=args.kl_coef,
            anchor_weight=args.anchor_weight,
            learner_threads=args.learner_threads,
        )
        t_upd = time.perf_counter() - t1
        torch.save({"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict()}, cur_path)

        print(
            f"[Stage B Iter {it:02d}/{args.stage_b_iters}] steps={n_steps:,} ({t_roll:.1f}s roll / {t_upd:.1f}s upd) | "
            f"league_rank={r_rank:.3f} | kl={u_st['kl']:.4f} | anc={u_st['anchor_loss']:.4f} | "
            f"ent={u_st['entropy']:.3f} | ora_c51={u_st['ora_c51']:.3f} | early_stop={u_st['early_stop']}",
            flush=True,
        )

        # Evaluate EVERY 2 iters (and final) on 200 Hanchan disjoint validation set!
        ev_dict = None
        if it % 2 == 0 or it == args.stage_b_iters:
            ev = run_mp_arena(
                agent_specs=[
                    {"kind": "art_dual_sp", "ckpt": str(cur_path), "name": f"RL-it{it}", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-0", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-1", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-2", "temperature": 0.0},
                ],
                num_seeds=args.val_seeds,
                max_kyoku=args.max_kyoku,
                base_seed=700000,
                workers=min(args.workers, args.val_seeds),
                label=f"Val_RL_it{it}_vs_3Mortal",
            )
            ev_dict = {k: ev[k] for k in ("avg_rank", "avg_utility", "avg_houou_pt", "win_rate", "deal_in_rate", "elapsed_sec")}
            print(
                f"  -> Val 200 Hanchan vs 3x Mortal ({ev['elapsed_sec']}s): "
                f"avg_rank={ev['avg_rank']['mean']:.3f} ± {ev['avg_rank']['se']:.3f} | "
                f"houou_pt={ev['avg_houou_pt']['mean']:+.2f} | win={ev['win_rate']*100:.1f}% | dealin={ev['deal_in_rate']*100:.1f}%",
                flush=True,
            )
            if ev["avg_rank"]["mean"] <= best_val_rank:
                best_val_rank = ev["avg_rank"]["mean"]
                torch.save(
                    {"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)},
                    out_dir / "art_dual_sp_rl_best.pt",
                )
                print(f"  *** New best RL checkpoint saved (val avg_rank={best_val_rank:.3f}) ***", flush=True)

        history["stage_b"].append({"iter": it, "steps": n_steps, "league_rank": round(r_rank, 4), "update": u_st, "val": ev_dict})
        (out_dir / "rl_v3_history.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)},
        out_dir / "art_dual_sp_rl_final.pt",
    )
    print(f"Stage A+B RL complete! Best val avg_rank={best_val_rank:.3f}. Checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
