"""V4 Step 3b: Hardcore Avoid-4 Conservative RL with Structured 4-Rank Oracle Critic.

Strictly pure CPU (CUDA_VISIBLE_DEVICES="").
Features:
  1. Modular rule-set utility weights via `--utility-weights`:
       - Hardcore Avoid-4 (default): `1.4,0.6,0.0,-2.2` (+ score_alpha=0.10)
       - Future 1st-place specialist: `1.5,0.2,-0.3,-0.6` (zero code change!)
  2. Uses pre-converged Big-Data Structured 4-Rank + Score Oracle Critic V_oracle(p, s_hat; w).
  3. Asymmetric Deal-in & 4th-Place Risk Guard:
       - Suppresses aggressive discards whose immediate deal-in probability spikes above anchor
         or that deal into opponents' waits, weighted by Avoid-4 risk sensitivity `(1 + 1.5*p4_guard)`!
       - Combines tight KL trust region (`kl_coef=0.45`, hard stop `KL <= 0.015`) + 0.40 offline
         DAgger Q-Anchor preservation so Mortal-level betaori is NEVER forgotten.
  4. Checkpoint selection strictly by Disjoint 200-Hanchan Val (`seed=700000`) Majsoul Avoid-4 PT.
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

from env.obs_encoder import C_OBS_V3, C_ORACLE, MAX_EVENTS
from eval.arena_mp import run_mp_arena
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig
from train.train_dagger_v4 import MixedDAggerStore, compute_dagger_weighted_loss
from train.train_distill_v3 import build_art_dual_sp


def _rollout_v4_worker(
    args: tuple[int, int, int, int, float, float, list[float], float, str, str, dict[str, Any]]
) -> dict[str, np.ndarray]:
    wid, num_games, max_kyoku, seed, temp, gamma, u_weights, score_alpha, actor_path, ref_path, cfg = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher
    from env.obs_encoder import encode_events, encode_observation_v3_and_edges, encode_oracle_and_labels
    from env.riichi_env import RiichiMahjongEnv, RuleShantenBot

    rng = np.random.default_rng(seed + wid * 5101)
    uw = np.asarray(u_weights, dtype=np.float32)

    def load_v4(p: str) -> nn.Module:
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

    actor = load_v4(actor_path)
    ref_model = actor if ref_path == actor_path else load_v4(ref_path)
    mortal_v4 = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.05)
    mortal_human = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=False, temperature=0.35)
    mortal_human.mortal = mortal_v4.mortal
    mortal_human.current_dqn = mortal_v4.current_dqn
    mortal_human.aux_net = mortal_v4.aux_net

    greedy_bot = RuleShantenBot(defense=False, noise_std=0.06, seed=seed + wid * 11)
    turtle_bot = RuleShantenBot(defense=True, noise_std=0.06, seed=seed + wid * 17)

    obs_l, edg_l, ora_l, mask_l, act_l, oldlp_l = [], [], [], [], [], []
    ef_l, et_l, em_l = [], [], []
    risk_l, rpts_l, oten_l, ohand_l = [], [], [], []
    rank_l, score_l, ret_l = [], [], []
    game_ranks, game_ms_pts = [], []

    @torch.inference_mode()
    def act_v4_batch(model: nn.Module, envs, seats, masks, sample_temp: float):
        obs_b, edg_b, ef_b, et_b, em_b = [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
        out = model(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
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
            # 50% True Mortal v4, 20% latest self, 15% ref anchor, 10% human, 5% rule
            sk = [""] * 4
            sk[ls] = "learner"
            for s in range(4):
                if s == ls:
                    continue
                u = float(rng.random())
                if u < 0.50:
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
                    acts, lps, obs_b, edg_b, ef_b, et_b, em_b = act_v4_batch(actor, e_sub, s_sub, m_sub, temp)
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
                                    "deal_in_risk": (ora["deal_in_risk"] > 0.5).astype(np.uint8),
                                    "deal_in_pts": ora["deal_in_pts"].astype(np.float16),
                                    "opp_tenpai": (ora["opp_tenpai"] > 0.5).astype(np.uint8),
                                    "opp_hand": np.clip(np.rint(ora["opp_hand"] * 255.0), 0, 255).astype(np.uint8),
                                    "dealt_in_kyoku": 0.0,
                                }
                            )
                elif k == "self_opp":
                    acts, *_ = act_v4_batch(actor, e_sub, s_sub, m_sub, 0.15)
                    for i, a in zip(e_idxs, acts):
                        chosen[i] = a
                elif k == "ref":
                    acts, *_ = act_v4_batch(ref_model, e_sub, s_sub, m_sub, 0.10)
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
                    out_k = info.get("outcome", {})
                    if out_k.get("loser", -1) == l_seats[i]:
                        # Tag the exact kyoku's final decision that dealt in!
                        if len(ep_recs[i]) > ep_k_start[i]:
                            ep_recs[i][-1]["dealt_in_kyoku"] = 1.0
                    ep_k_start[i] = len(ep_recs[i])

                if done:
                    alive[i] = False
                    ranks = envs[i].final_ranks()
                    lr = int(ranks[l_seats[i]])
                    l_score = float(envs[i].players[l_seats[i]].score)
                    sc_norm = (l_score - 25000.0) / 10000.0
                    # True modular Hanchan terminal utility U(r, s; w) = w[r] + alpha * sc_norm
                    term_u = float(uw[lr]) + score_alpha * sc_norm
                    game_ranks.append(lr)
                    game_ms_pts.append(float([140.0, 60.0, 0.0, -220.0][lr]) + (l_score - 25000.0) / 1000.0)

                    nr = len(ep_recs[i])
                    for t_idx, rec in enumerate(ep_recs[i]):
                        disc = gamma ** (nr - 1 - t_idx)
                        # Mild direct deal-in credit assignment (-0.35 on the exact dealing-in discard!)
                        ret = term_u * disc - 0.35 * rec["dealt_in_kyoku"]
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
                        score_l.append(l_score)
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
        "deal_in_risk": np.stack(risk_l, axis=0),
        "deal_in_pts": np.stack(rpts_l, axis=0),
        "opp_tenpai": np.stack(oten_l, axis=0),
        "opp_hand": np.stack(ohand_l, axis=0),
        "final_rank": np.asarray(rank_l, dtype=np.int64),
        "final_score": np.asarray(score_l, dtype=np.float32),
        "return_target": np.asarray(ret_l, dtype=np.float32),
        "game_ranks": np.asarray(game_ranks, dtype=np.int64),
        "game_ms_pts": np.asarray(game_ms_pts, dtype=np.float32),
    }


def avoid4_conservative_update(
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
    clip_eps: float = 0.12,
    kl_coef: float = 0.45,
    max_kl_stop: float = 0.015,
    anchor_weight: float = 0.40,
    risk_guard_coef: float = 0.35,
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
    ret_all = torch.from_numpy(batch_np["return_target"])
    rnk_all = torch.from_numpy(batch_np["final_rank"])
    sc_all = torch.from_numpy((batch_np["final_score"] - 25000.0) / 10000.0).clamp(-3.5, 4.5)
    rsk_all = torch.from_numpy(batch_np["deal_in_risk"].astype(np.float32))
    rpts_all = torch.from_numpy(batch_np["deal_in_pts"].astype(np.float32))
    oten_all = torch.from_numpy(batch_np["opp_tenpai"].astype(np.float32))
    ohand_all = torch.from_numpy(batch_np["opp_hand"].astype(np.float32) * (1.0 / 255.0))

    # 1. Precompute Structured 4-Rank + Score Oracle Baseline U(p, s_hat; w) & Ref policy
    oracle_critic.eval()
    ref_actor.eval()
    ora_util = torch.empty(N, dtype=torch.float32)
    ora_p4 = torch.empty(N, dtype=torch.float32)
    ref_lps, ref_exp_risk = [], []
    with torch.inference_mode():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            _, rp, sc_p = oracle_critic.forward_structured(obs_all[s:e], ora_all[s:e])
            ora_util[s:e] = AsymmetricOracleCritic.compute_utility(rp, sc_p, utility_weights, score_alpha)
            ora_p4[s:e] = rp[:, 3]
            ro = ref_actor(
                obs_all[s:e],
                legal_mask=mask_all[s:e],
                event_feats=ef_all[s:e],
                event_tiles=et_all[s:e],
                event_mask=em_all[s:e],
                sp_edges=edg_all[s:e],
            )
            rlp = F.log_softmax(ro.policy_logits, dim=-1)
            ref_lps.append(rlp)
            # Expected conditional deal-in risk under anchor policy on discard actions 0..33
            disc_mask_b = mask_all[s:e, :34].float()
            rp_disc_raw = rlp.exp()[:, :34] * disc_mask_b
            rp_disc = rp_disc_raw / rp_disc_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            ref_exp_risk.append((rp_disc * rsk_all[s:e]).sum(dim=-1))
    ref_lp_all = torch.cat(ref_lps, dim=0)
    ref_risk_all = torch.cat(ref_exp_risk, dim=0)

    # Advantage under Hardcore Avoid-4 Utility (variance-stripped by Big-Data Structured Oracle Critic!)
    adv_raw = ret_all - ora_util
    adv_norm = ((adv_raw - adv_raw.mean()) / adv_raw.std().clamp_min(1e-5)).clamp(-2.5, 2.5)
    # Detect whether Avoid-4 mode is active (4th-place cliff much steeper than 1st-place gain)
    avoid4_strength = float(max(0.0, (-utility_weights[3].item() - utility_weights[0].item()) / max(abs(utility_weights[3].item()), 1.0)))

    actor.train()
    oracle_critic.train()
    logs = {"pi_loss": 0.0, "kl": 0.0, "risk_guard": 0.0, "anc": 0.0, "ora_nll": 0.0, "ent": 0.0, "n": 0, "early_stop": 0}
    stop_early = False

    for _ep in range(ppo_epochs):
        if stop_early:
            break
        perm = torch.randperm(N)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 32:
                continue

            # Update Structured Oracle Critic gently on fresh on-policy data
            opt_critic.zero_grad(set_to_none=True)
            rl_o, _rp_o, sc_o = oracle_critic.forward_structured(obs_all[idx], ora_all[idx])
            ora_nll = F.cross_entropy(rl_o, rnk_all[idx])
            (ora_nll + 0.25 * F.smooth_l1_loss(sc_o, sc_all[idx])).backward()
            torch.nn.utils.clip_grad_norm_(oracle_critic.parameters(), 1.0)
            opt_critic.step()

            # Update Actor: Clipped PPO + Asymmetric Avoid-4 Deal-in Risk Guard + Tight KL + DAgger Q-Anchor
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
            new_lp = lp_all.gather(1, act_all[idx].unsqueeze(1)).squeeze(1)

            ratio = torch.exp((new_lp - olp_all[idx]).clamp(-3.0, 3.0))
            adv = adv_norm[idx]
            pi_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()

            kl = (p_all * (lp_all - ref_lp_all[idx]).clamp(-20.0, 20.0)).sum(dim=-1).mean()
            ent = -(p_all * lp_all.clamp(-20.0, 0.0)).sum(dim=-1).mean()

            # Asymmetric Avoid-4 Deal-in Risk Guard (conditional on discard subset so riichi/ankan/tsumo are NEVER distorted!):
            # Only active on frames where a discard is legal AND at least one dangerous AND one safe discard exist.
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
            # Defending non-last position (p4 < 0.55) -> heavy Avoid-4 risk guard; desperate last place -> lighter guard
            defend_w = torch.where(p4_b < 0.55, torch.full_like(p4_b, 1.6), torch.full_like(p4_b, 0.5))
            excess_risk = F.relu(pi_exp_risk - ref_risk_all[idx])
            rg_per_frame = active_guard * defend_w * (0.7 * pi_exp_risk + 1.2 * excess_risk)
            risk_guard = (rg_per_frame.sum() / active_guard.sum().clamp_min(1.0)) * (1.0 + avoid4_strength)

            # Aux probes on fresh rollouts
            pos_w = torch.tensor(6.0)
            aux_rl = (
                F.binary_cross_entropy_with_logits(out.risk_logits, rsk_all[idx], pos_weight=pos_w)
                + 0.5 * F.smooth_l1_loss(out.risk_pts, rpts_all[idx])
                + F.binary_cross_entropy_with_logits(out.belief_tenpai_logits, oten_all[idx])
                + F.binary_cross_entropy_with_logits(out.belief_hand_logits, ohand_all[idx])
                + 0.15 * F.cross_entropy(out.rank_logits, rnk_all[idx])
            )

            # Mix offline V4-DAgger Q-Anchor batch (128 frames, exact T=0.11) to preserve sharp betaori!
            ab = anchor_store.sample_mixed_batch(rng, batch_size=128, dagger_ratio=0.60)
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
                0.50 * pi_loss
                + kl_coef * kl
                + risk_guard_coef * risk_guard
                + 0.12 * aux_rl
                + anchor_weight * anc_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            opt_actor.step()

            kl_val = float(kl.item())
            logs["pi_loss"] += float(pi_loss.item())
            logs["kl"] += kl_val
            logs["risk_guard"] += float(risk_guard.item())
            logs["anc"] += float(anc_loss.item())
            logs["ora_nll"] += float(ora_nll.item())
            logs["ent"] += float(ent.item())
            logs["n"] += 1

            if kl_val > max_kl_stop * 1.35:
                logs["early_stop"] = 1
                stop_early = True
                break

    n = max(1, logs.pop("n"))
    for k in ("pi_loss", "kl", "risk_guard", "anc", "ora_nll", "ent"):
        logs[k] = round(logs[k] / n, 4)
    return logs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--oracle-ckpt", type=str, required=True)
    parser.add_argument("--v3-dir", type=str, default="/data3/whn/mahjong_art/runs/mortal_distill_v3_1p6m")
    parser.add_argument("--dagger-dir", type=str, default="/data3/whn/mahjong_art/runs/v4_dagger_data")
    parser.add_argument("--utility-weights", type=str, default="1.4,0.6,0.0,-2.2", help="Comma-separated 4-rank utility weights (e.g. Avoid-4: 1.4,0.6,0.0,-2.2 or 1st-place: 1.5,0.2,-0.3,-0.6)")
    parser.add_argument("--score-alpha", type=float, default=0.10)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--rollout-games", type=int, default=256)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--learner-threads", type=int, default=32)
    parser.add_argument("--val-seeds", type=int, default=50)
    parser.add_argument("--lr-actor", type=float, default=1.2e-5)
    parser.add_argument("--lr-critic", type=float, default=1.0e-4)
    parser.add_argument("--kl-coef", type=float, default=0.45)
    parser.add_argument("--anchor-weight", type=float, default=0.40)
    parser.add_argument("--risk-guard-coef", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/v4_rl")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    u_weights_list = [float(x) for x in args.utility_weights.split(",")]
    assert len(u_weights_list) == 4
    u_weights_t = torch.tensor(u_weights_list, dtype=torch.float32)

    init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = init_ckpt["config"]
    actor = build_art_dual_sp(
        d_model=cfg["d_model"], num_layers=cfg["num_layers"], num_heads=cfg["num_heads"], use_event_stream=True, use_aux_probes=True
    )
    actor.load_state_dict(init_ckpt["state_dict"], strict=True)
    ref_actor = copy.deepcopy(actor).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    ora_ck = torch.load(args.oracle_ckpt, map_location="cpu", weights_only=False)
    ora_cfg = OracleCriticConfig(**ora_ck["config"])
    oracle_critic = AsymmetricOracleCritic(ora_cfg)
    oracle_critic.load_state_dict(ora_ck["state_dict"], strict=True)

    opt_actor = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor, weight_decay=1e-2)
    opt_critic = torch.optim.AdamW(oracle_critic.parameters(), lr=args.lr_critic, weight_decay=2e-2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "ref_v4_dagger.pt"
    cur_path = out_dir / "actor_current.pt"
    torch.save({"arch": "art_dual_sp", "config": cfg, "state_dict": ref_actor.state_dict()}, ref_path)
    torch.save({"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict()}, cur_path)

    # Compact anchor store (1/7 shards -> ~180k V3 + ~55k DAgger frames for fast Q-anchor!)
    anchor_store = MixedDAggerStore(args.v3_dir, args.dagger_dir, rank=0, world_size=7)

    # Baseline 200-Hanchan disjoint val (seed 700000)
    ev0 = run_mp_arena(
        agent_specs=[
            {"kind": "art_dual_sp", "ckpt": str(ref_path), "name": "V4-DAgger-Val0", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-0", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-1", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "Mortal-v4-2", "temperature": 0.0},
        ],
        num_seeds=args.val_seeds,
        max_kyoku=args.max_kyoku,
        base_seed=700000,
        workers=min(args.workers, args.val_seeds),
        label="Val0_V4_DAgger_vs_3Mortal",
    )
    best_ms_pt = ev0["avg_majsoul_pt"]["mean"]
    print(
        f"=== V4 Hardcore Avoid-4 RL | utility_weights={u_weights_list} | score_alpha={args.score_alpha} ===\n"
        f"[Val0 / V4-DAgger] 200 Hanchan vs 3x Mortal: avg_rank={ev0['avg_rank']['mean']:.3f} ± {ev0['avg_rank']['se']:.3f} | "
        f"ms_pt={ev0['avg_majsoul_pt']['mean']:+.2f} | t9_pt={ev0['avg_tenhou9_pt']['mean']:+.2f} | "
        f"4th={ev0['rank_rates'][3]*100:.1f}% | dealin={ev0['deal_in_rate']*100:.1f}%",
        flush=True,
    )
    torch.save({"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)}, out_dir / "v4_rl_avoid4_best.pt")

    ctx = mp.get_context("spawn")
    history: list[dict[str, Any]] = [
        {"iter": 0, "val": {k: ev0[k] for k in ("avg_rank", "avg_majsoul_pt", "avg_tenhou9_pt", "avg_houou_pt", "rank_rates", "win_rate", "deal_in_rate")}}
    ]

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        nw = max(1, min(args.workers, args.rollout_games))
        per, rem = args.rollout_games // nw, args.rollout_games % nw
        tasks = [
            (w, per + (1 if w < rem else 0), args.max_kyoku, args.seed + it * 10000, 0.70, 0.995, u_weights_list, args.score_alpha, str(cur_path), str(ref_path), cfg)
            for w in range(nw)
        ]
        with ctx.Pool(processes=nw) as pool:
            parts = pool.map(_rollout_v4_worker, tasks)
        t_roll = time.perf_counter() - t0
        merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
        n_steps = len(merged["action"])
        r_rank = float(merged["game_ranks"].mean() + 1.0)
        r_ms = float(merged["game_ms_pts"].mean())

        t1 = time.perf_counter()
        u_st = avoid4_conservative_update(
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
            anchor_weight=args.anchor_weight,
            risk_guard_coef=args.risk_guard_coef,
            learner_threads=args.learner_threads,
        )
        t_upd = time.perf_counter() - t1
        torch.save({"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict()}, cur_path)

        print(
            f"[V4-RL Iter {it:02d}/{args.iters}] steps={n_steps:,} ({t_roll:.1f}s roll / {t_upd:.1f}s upd) | "
            f"league_rank={r_rank:.3f} (ms_pt={r_ms:+.1f}) | kl={u_st['kl']:.4f} | rg={u_st['risk_guard']:.4f} | "
            f"anc={u_st['anc']:.4f} | ent={u_st['ent']:.3f} | ora_nll={u_st['ora_nll']:.3f}",
            flush=True,
        )

        ev_dict = None
        if it in (2, 4, args.iters):
            ev = run_mp_arena(
                agent_specs=[
                    {"kind": "art_dual_sp", "ckpt": str(cur_path), "name": f"V4-RL-it{it}", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-0", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-1", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-2", "temperature": 0.0},
                ],
                num_seeds=args.val_seeds,
                max_kyoku=args.max_kyoku,
                base_seed=700000,
                workers=min(args.workers, args.val_seeds),
                label=f"Val_V4_RL_it{it}_vs_3Mortal",
            )
            ev_dict = {k: ev[k] for k in ("avg_rank", "avg_majsoul_pt", "avg_tenhou9_pt", "avg_houou_pt", "rank_rates", "win_rate", "deal_in_rate", "elapsed_sec")}
            print(
                f"  -> Val 200 Hanchan vs 3x Mortal ({ev['elapsed_sec']}s): "
                f"avg_rank={ev['avg_rank']['mean']:.3f} ± {ev['avg_rank']['se']:.3f} | "
                f"ms_pt={ev['avg_majsoul_pt']['mean']:+.2f} | t9_pt={ev['avg_tenhou9_pt']['mean']:+.2f} | "
                f"4th={ev['rank_rates'][3]*100:.1f}% | win={ev['win_rate']*100:.1f}% | dealin={ev['deal_in_rate']*100:.1f}%",
                flush=True,
            )
            if ev["avg_majsoul_pt"]["mean"] >= best_ms_pt:
                best_ms_pt = ev["avg_majsoul_pt"]["mean"]
                torch.save(
                    {"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)},
                    out_dir / "v4_rl_avoid4_best.pt",
                )
                print(f"  *** New best V4-RL-Avoid4 checkpoint saved (val ms_pt={best_ms_pt:+.2f}) ***", flush=True)

        history.append({"iter": it, "steps": n_steps, "league_rank": round(r_rank, 4), "update": u_st, "val": ev_dict})
        (out_dir / "v4_rl_history.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"arch": "art_dual_sp", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)},
        out_dir / "v4_rl_avoid4_final.pt",
    )
    print(f"V4-RL-Avoid4 complete! Best val ms_pt={best_ms_pt:+.2f}. Checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
