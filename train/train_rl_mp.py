"""Module 4: 100-Core Pure-CPU Multi-Process League RL with Asymmetric Oracle C51 Critic.

Strictly pure CPU: forces CUDA_VISIBLE_DEVICES="" everywhere.
Architecture:
  - Sampling phase: N_workers (48..64) independent single-threaded CPU processes
    (OMP_NUM_THREADS=1, torch.set_num_threads(1)) play full unbiased Hanchan games
    against the Heterogeneous League:
      * 35% Latest ART-Mid (self-play)
      * 25% True Mortal v4 (mortal_582500.pth, FP32 JIT)
      * 15% Frozen ART-Distilled anchor pi_ref
      * 15% Temp-varied human-style / historical RL snapshots
      * 10% Extreme fast-attack greedy & iron-defense rule bots
  - Learning phase: Centralized 32-thread NUMA-local Learner updates:
      * Asymmetric Full-Info Oracle C51 Critic V_oracle(obs144, oracle24)
      * Regularized KL-anchored PPO Actor (anchored to frozen ART-Distilled pi_ref)
      * Legal-obs C51 Rank-Utility head + Deal-in Risk / Opponent Belief probes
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

from env.obs_encoder import C_OBS_V2, C_ORACLE
from eval.arena_mp import run_mp_arena
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig, c51_project_targets
from train.train_distill import build_art_mid


def _rollout_worker(args: tuple[int, int, int, int, float, float, str, str, list[str], dict[str, Any]]) -> dict[str, Any]:
    """Single-threaded pure-CPU worker collecting unbiased Hanchan rollouts vs Heterogeneous League."""
    wid, num_games, max_kyoku, seed, temp, gamma, actor_path, ref_path, snap_paths, cfg = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher
    from env.obs_encoder import encode_events, encode_observation_v2, encode_oracle_and_labels
    from env.riichi_env import RANK_UTILITY_UMA, RiichiMahjongEnv, RuleShantenBot

    rng = np.random.default_rng(seed + wid * 4099)
    use_events = bool(cfg["use_event_stream"])

    def load_art(p: str) -> nn.Module:
        m = build_art_mid(
            use_event_stream=cfg["use_event_stream"],
            in_channels=cfg["in_channels"],
            d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
        )
        sd = torch.load(p, map_location="cpu", weights_only=False)
        m.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd, strict=True)
        m.eval()
        return m

    actor = load_art(actor_path)
    ref_model = load_art(ref_path)
    mortal_v4 = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.05)
    mortal_human = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.35)
    # Reuse the already-JIT'd weights for mortal_human so we don't duplicate RAM/trace time!
    mortal_human.mortal = mortal_v4.mortal
    mortal_human.current_dqn = mortal_v4.current_dqn
    mortal_human.aux_net = mortal_v4.aux_net

    snaps = [load_art(sp) for sp in snap_paths[-2:]]
    greedy_bot = RuleShantenBot(defense=False, noise_std=0.05, seed=seed + wid * 11)
    turtle_bot = RuleShantenBot(defense=True, noise_std=0.05, seed=seed + wid * 17)

    # Storage buffers
    obs_l, ora_l, mask_l, act_l, oldlp_l = [], [], [], [], []
    ef_l, et_l, em_l = [], [], []
    risk_l, rpts_l, oten_l, ohand_l = [], [], [], []
    rank_l, ret_l = [], []
    game_ranks, game_utils = [], []

    @torch.inference_mode()
    def act_art_batch(model: nn.Module, envs, seats, masks, sample_temp: float):
        obs_b, ef_b, et_b, em_b = [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            obs_b.append(encode_observation_v2(e, s, m))
            if use_events:
                ef, et, em = encode_events(e, s)
                ef_b.append(ef)
                et_b.append(et)
                em_b.append(em)
        obs_t = torch.from_numpy(np.stack(obs_b, axis=0))
        mask_t = torch.from_numpy(np.stack(masks, axis=0))
        kw = {}
        if use_events:
            kw["event_feats"] = torch.from_numpy(np.stack(ef_b, axis=0))
            kw["event_tiles"] = torch.from_numpy(np.stack(et_b, axis=0))
            kw["event_mask"] = torch.from_numpy(np.stack(em_b, axis=0))
        out = model(obs_t, legal_mask=mask_t, **kw)
        logits = out.policy_logits
        true_lp = F.log_softmax(logits, dim=-1)
        if sample_temp <= 1e-6:
            acts = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / sample_temp, dim=-1)
            acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
        act_lp = true_lp.gather(1, acts.unsqueeze(1)).squeeze(1)
        return acts.tolist(), act_lp.tolist(), obs_b, ef_b, et_b, em_b

    vec_n = min(num_games, 8)
    started = 0
    while started < num_games:
        cur_b = min(vec_n, num_games - started)
        envs = []
        l_seats = []
        # seat_kind: "learner", "self_opp", "mortal", "ref", "human", "snap", "greedy", "turtle"
        seat_kinds: list[list[str]] = []
        active_a, active_m = [], []
        ep_recs: list[list[dict[str, Any]]] = [[] for _ in range(cur_b)]
        ep_k_start = [0] * cur_b

        for i in range(cur_b):
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=seed + wid * 1000 + started + i)
            a0, m0 = env.reset()
            envs.append(env)
            ls = int(rng.integers(4))
            l_seats.append(ls)
            sk = [""] * 4
            sk[ls] = "learner"
            for s in range(4):
                if s == ls:
                    continue
                u = float(rng.random())
                if u < 0.35:
                    sk[s] = "self_opp"
                elif u < 0.60:
                    sk[s] = "mortal"
                elif u < 0.75:
                    sk[s] = "ref"
                elif u < 0.90:
                    sk[s] = "snap" if (snaps and u < 0.83) else "human"
                elif u < 0.95:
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
                k = seat_kinds[i][active_a[i]]
                groups.setdefault(k, []).append(i)

            chosen: dict[int, int] = {}
            for k, e_idxs in groups.items():
                e_sub = [envs[i] for i in e_idxs]
                s_sub = [active_a[i] for i in e_idxs]
                m_sub = [active_m[i] for i in e_idxs]
                if k == "learner":
                    acts, lps, obs_b, ef_b, et_b, em_b = act_art_batch(actor, e_sub, s_sub, m_sub, sample_temp=temp)
                    for loc, i in enumerate(e_idxs):
                        chosen[i] = acts[loc]
                        if int(np.sum(m_sub[loc])) > 1:
                            ora = encode_oracle_and_labels(envs[i], s_sub[loc])
                            rec = {
                                "obs": obs_b[loc].astype(np.float16),
                                "oracle_obs": ora["oracle_obs"].astype(np.float16),
                                "legal_mask": m_sub[loc].astype(bool),
                                "action": int(acts[loc]),
                                "old_logp": float(lps[loc]),
                                "deal_in_risk": ora["deal_in_risk"].astype(np.float16),
                                "deal_in_pts": ora["deal_in_pts"].astype(np.float16),
                                "opp_tenpai": ora["opp_tenpai"].astype(np.float16),
                                "opp_hand": ora["opp_hand"].astype(np.float16),
                                "k_delta": 0.0,
                            }
                            if use_events:
                                rec["event_feats"] = ef_b[loc].astype(np.float16)
                                rec["event_tiles"] = et_b[loc].astype(np.uint8)
                                rec["event_mask"] = em_b[loc].astype(bool)
                            ep_recs[i].append(rec)
                elif k == "self_opp":
                    acts, *_ = act_art_batch(actor, e_sub, s_sub, m_sub, sample_temp=0.35)
                    for i, a in zip(e_idxs, acts):
                        chosen[i] = a
                elif k == "ref":
                    acts, *_ = act_art_batch(ref_model, e_sub, s_sub, m_sub, sample_temp=0.20)
                    for i, a in zip(e_idxs, acts):
                        chosen[i] = a
                elif k == "snap":
                    acts, *_ = act_art_batch(snaps[int(rng.integers(len(snaps)))], e_sub, s_sub, m_sub, sample_temp=0.50)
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
                        ora_l.append(rec["oracle_obs"])
                        mask_l.append(rec["legal_mask"])
                        act_l.append(rec["action"])
                        oldlp_l.append(rec["old_logp"])
                        risk_l.append(rec["deal_in_risk"])
                        rpts_l.append(rec["deal_in_pts"])
                        oten_l.append(rec["opp_tenpai"])
                        ohand_l.append(rec["opp_hand"])
                        rank_l.append(lr)
                        ret_l.append(ret)
                        if use_events:
                            ef_l.append(rec["event_feats"])
                            et_l.append(rec["event_tiles"])
                            em_l.append(rec["event_mask"])
                else:
                    active_a[i] = nxt_a
                    active_m[i] = nxt_m

    out = {
        "obs": np.stack(obs_l, axis=0),
        "oracle_obs": np.stack(ora_l, axis=0),
        "legal_mask": np.stack(mask_l, axis=0),
        "action": np.asarray(act_l, dtype=np.int64),
        "old_logp": np.asarray(oldlp_l, dtype=np.float32),
        "deal_in_risk": np.stack(risk_l, axis=0),
        "deal_in_pts": np.stack(rpts_l, axis=0),
        "opp_tenpai": np.stack(oten_l, axis=0),
        "opp_hand": np.stack(ohand_l, axis=0),
        "final_rank": np.asarray(rank_l, dtype=np.int64),
        "return_target": np.asarray(ret_l, dtype=np.float32),
        "game_ranks": np.asarray(game_ranks, dtype=np.int64),
        "game_utils": np.asarray(game_utils, dtype=np.float32),
    }
    if use_events:
        out["event_feats"] = np.stack(ef_l, axis=0)
        out["event_tiles"] = np.stack(et_l, axis=0)
        out["event_mask"] = np.stack(em_l, axis=0)
    return out


def ppo_oracle_step(
    actor: nn.Module,
    ref_actor: nn.Module,
    oracle_critic: AsymmetricOracleCritic,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    batch_np: dict[str, np.ndarray],
    use_events: bool,
    batch_size: int = 256,
    ppo_epochs: int = 2,
    critic_warmup_epochs: int = 0,
    clip_eps: float = 0.2,
    kl_coef: float = 0.08,
    ent_coef: float = 0.005,
    aux_coef: float = 0.15,
    learner_threads: int = 32,
) -> dict[str, float]:
    torch.set_num_threads(learner_threads)
    N = len(batch_np["action"])
    obs_all = torch.from_numpy(batch_np["obs"].astype(np.float32))
    ora_all = torch.from_numpy(batch_np["oracle_obs"].astype(np.float32))
    mask_all = torch.from_numpy(batch_np["legal_mask"])
    act_all = torch.from_numpy(batch_np["action"])
    olp_all = torch.from_numpy(batch_np["old_logp"])
    ret_all = torch.from_numpy(batch_np["return_target"])
    rnk_all = torch.from_numpy(batch_np["final_rank"])
    rsk_all = torch.from_numpy(batch_np["deal_in_risk"].astype(np.float32))
    rpts_all = torch.from_numpy(batch_np["deal_in_pts"].astype(np.float32))
    oten_all = torch.from_numpy(batch_np["opp_tenpai"].astype(np.float32))
    ohand_all = torch.from_numpy(batch_np["opp_hand"].astype(np.float32))
    if use_events:
        ef_all = torch.from_numpy(batch_np["event_feats"].astype(np.float32))
        et_all = torch.from_numpy(batch_np["event_tiles"].astype(np.int64))
        em_all = torch.from_numpy(batch_np["event_mask"])

    # Optional Oracle Critic pre-warmup on Iter 1 so advantages are variance-reduced from step 1!
    if critic_warmup_epochs > 0:
        oracle_critic.train()
        for _ in range(critic_warmup_epochs):
            perm_w = torch.randperm(N)
            for s in range(0, N, batch_size):
                idx = perm_w[s : s + batch_size]
                if len(idx) < 32:
                    continue
                opt_critic.zero_grad(set_to_none=True)
                _, od_logits, or_logits = oracle_critic(obs_all[idx], ora_all[idx])
                tgt_d = c51_project_targets(ret_all[idx], oracle_critic.value_support)
                ora_c51 = -(tgt_d * F.log_softmax(od_logits, dim=-1)).sum(dim=-1).mean()
                ora_rnk = F.cross_entropy(or_logits, rnk_all[idx])
                (ora_c51 + 0.25 * ora_rnk).backward()
                torch.nn.utils.clip_grad_norm_(oracle_critic.parameters(), 1.0)
                opt_critic.step()

    oracle_critic.eval()
    ref_actor.eval()
    ora_vals = torch.empty(N, dtype=torch.float32)
    ref_lp_parts = []
    with torch.inference_mode():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            v_o, _, _ = oracle_critic(obs_all[s:e], ora_all[s:e])
            ora_vals[s:e] = v_o
            kw = {}
            if use_events:
                kw = {"event_feats": ef_all[s:e], "event_tiles": et_all[s:e], "event_mask": em_all[s:e]}
            r_out = ref_actor(obs_all[s:e], legal_mask=mask_all[s:e], **kw)
            ref_lp_parts.append(F.log_softmax(r_out.policy_logits, dim=-1))
    ref_lp_all = torch.cat(ref_lp_parts, dim=0)

    # Low-variance advantage from Asymmetric Full-Information Oracle Critic
    adv_all = ret_all - ora_vals
    adv_norm = (adv_all - adv_all.mean()) / adv_all.std().clamp_min(1e-5)

    actor.train()
    oracle_critic.train()
    logs = {"pi_loss": 0.0, "kl": 0.0, "entropy": 0.0, "ora_c51": 0.0, "actor_c51": 0.0, "n": 0}

    for _ep in range(ppo_epochs):
        perm = torch.randperm(N)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 32:
                continue
            ob, orab, mk = obs_all[idx], ora_all[idx], mask_all[idx]
            ac, olp, adv, ret, rnk = act_all[idx], olp_all[idx], adv_norm[idx], ret_all[idx], rnk_all[idx]
            ref_lp = ref_lp_all[idx]

            # 1. Update Asymmetric Oracle C51 Critic
            opt_critic.zero_grad(set_to_none=True)
            _, od_logits, or_logits = oracle_critic(ob, orab)
            tgt_d = c51_project_targets(ret, oracle_critic.value_support)
            ora_c51 = -(tgt_d * F.log_softmax(od_logits, dim=-1)).sum(dim=-1).mean()
            ora_rnk = F.cross_entropy(or_logits, rnk)
            (ora_c51 + 0.25 * ora_rnk).backward()
            torch.nn.utils.clip_grad_norm_(oracle_critic.parameters(), 1.0)
            opt_critic.step()

            # 2. Update Actor (KL-Anchored Clipped PPO + C51 + Aux Probes)
            opt_actor.zero_grad(set_to_none=True)
            kw = {}
            if use_events:
                kw = {"event_feats": ef_all[idx], "event_tiles": et_all[idx], "event_mask": em_all[idx]}
            out = actor(ob, legal_mask=mk, **kw)
            lp_all = F.log_softmax(out.policy_logits, dim=-1)
            p_all = lp_all.exp()
            new_lp = lp_all.gather(1, ac.unsqueeze(1)).squeeze(1)

            ratio = torch.exp((new_lp - olp).clamp(-4.0, 4.0))
            pi_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()

            kl = (p_all * (lp_all - ref_lp).clamp(-20.0, 20.0)).sum(dim=-1).mean()
            ent = -(p_all * lp_all.clamp(-20.0, 0.0)).sum(dim=-1).mean()
            tgt_a = c51_project_targets(ret, actor.value_support)
            actor_c51 = -(tgt_a * F.log_softmax(out.dist_value_logits, dim=-1)).sum(dim=-1).mean()
            actor_rnk = F.cross_entropy(out.rank_logits, rnk)

            loss = pi_loss + kl_coef * kl - ent_coef * ent + 0.20 * actor_c51 + 0.15 * actor_rnk
            if aux_coef > 0 and out.risk_logits is not None:
                pos_w = torch.tensor(6.0)
                r_bce = F.binary_cross_entropy_with_logits(out.risk_logits, rsk_all[idx], pos_weight=pos_w)
                r_pts = F.smooth_l1_loss(out.risk_pts, rpts_all[idx])
                t_bce = F.binary_cross_entropy_with_logits(out.belief_tenpai_logits, oten_all[idx])
                h_bce = F.binary_cross_entropy_with_logits(out.belief_hand_logits, ohand_all[idx])
                loss = loss + aux_coef * (r_bce + 0.5 * r_pts + t_bce + h_bce)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt_actor.step()

            logs["pi_loss"] += float(pi_loss.item())
            logs["kl"] += float(kl.item())
            logs["entropy"] += float(ent.item())
            logs["ora_c51"] += float(ora_c51.item())
            logs["actor_c51"] += float(actor_c51.item())
            logs["n"] += 1

    n = max(1, logs.pop("n"))
    return {k: round(v / n, 4) for k, v in logs.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--rollout-games", type=int, default=192)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--learner-threads", type=int, default=32)
    parser.add_argument("--eval-seeds", type=int, default=32)
    parser.add_argument("--lr-actor", type=float, default=6e-5)
    parser.add_argument("--lr-critic", type=float, default=4e-4)
    parser.add_argument("--kl-coef", type=float, default=0.16)
    parser.add_argument("--ent-coef", type=float, default=0.008)
    parser.add_argument("--temp", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=202699)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/rl_mp")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = init_ckpt["config"]
    use_events = bool(cfg["use_event_stream"])

    actor = build_art_mid(
        use_event_stream=use_events,
        in_channels=cfg["in_channels"],
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
    )
    actor.load_state_dict(init_ckpt["state_dict"], strict=True)

    ref_actor = copy.deepcopy(actor).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    oracle_critic = AsymmetricOracleCritic(
        OracleCriticConfig(obs_channels=cfg["in_channels"], oracle_channels=C_ORACLE, d_model=144, num_layers=4, num_heads=4)
    )
    opt_actor = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor, weight_decay=1e-2)
    opt_critic = torch.optim.AdamW(oracle_critic.parameters(), lr=args.lr_critic, weight_decay=1e-2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "ref_anchor.pt"
    cur_path = out_dir / "actor_current.pt"
    torch.save({"arch": "art_mid", "config": cfg, "state_dict": ref_actor.state_dict()}, ref_path)
    torch.save({"arch": "art_mid", "config": cfg, "state_dict": actor.state_dict()}, cur_path)

    snap_paths: list[str] = []
    history = []
    best_rank = 4.0

    print(
        f"=== 100-Core Pure-CPU League RL (Oracle C51 + KL Anchor) | "
        f"events={use_events} | workers={args.workers} | games/iter={args.rollout_games} (max_kyoku={args.max_kyoku}) ==="
    )

    ctx = mp.get_context("spawn")
    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        nw = max(1, min(args.workers, args.rollout_games))
        per = args.rollout_games // nw
        rem = args.rollout_games % nw
        tasks = [
            (w, per + (1 if w < rem else 0), args.max_kyoku, args.seed + it * 10000, args.temp, 0.995, str(cur_path), str(ref_path), list(snap_paths), cfg)
            for w in range(nw)
        ]
        with ctx.Pool(processes=nw) as pool:
            parts = pool.map(_rollout_worker, tasks)
        t_roll = time.perf_counter() - t0

        merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
        n_steps = len(merged["action"])
        roll_rank = float(merged["game_ranks"].mean() + 1.0)
        roll_util = float(merged["game_utils"].mean())

        t1 = time.perf_counter()
        u_stats = ppo_oracle_step(
            actor=actor,
            ref_actor=ref_actor,
            oracle_critic=oracle_critic,
            opt_actor=opt_actor,
            opt_critic=opt_critic,
            batch_np=merged,
            use_events=use_events,
            critic_warmup_epochs=(2 if it == 1 else 0),
            kl_coef=args.kl_coef,
            ent_coef=args.ent_coef,
            learner_threads=args.learner_threads,
        )
        t_upd = time.perf_counter() - t1

        torch.save({"arch": "art_mid", "config": cfg, "state_dict": actor.state_dict()}, cur_path)
        if it % 2 == 0:
            sp = out_dir / f"snap_it{it:02d}.pt"
            torch.save({"arch": "art_mid", "config": cfg, "state_dict": actor.state_dict()}, sp)
            snap_paths.append(str(sp))

        entry: dict[str, Any] = {
            "iter": it,
            "steps": n_steps,
            "roll_sec": round(t_roll, 1),
            "upd_sec": round(t_upd, 1),
            "roll_avg_rank": round(roll_rank, 4),
            "roll_avg_util": round(roll_util, 4),
            "update": u_stats,
        }
        print(
            f"[RL Iter {it:02d}/{args.iters}] steps={n_steps:,} ({t_roll:.1f}s roll / {t_upd:.1f}s upd) | "
            f"league_rank={roll_rank:.3f} | kl={u_stats['kl']:.4f} | ent={u_stats['entropy']:.3f} | "
            f"ora_c51={u_stats['ora_c51']:.3f}"
        )

        if it % 2 == 0 or it == args.iters:
            ev = run_mp_arena(
                agent_specs=[
                    {"kind": "art_mid", "ckpt": str(cur_path), "name": f"ART-RL-it{it}", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-0", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-1", "temperature": 0.0},
                    {"kind": "mortal_v4", "name": "Mortal-v4-2", "temperature": 0.0},
                ],
                num_seeds=args.eval_seeds,
                max_kyoku=args.max_kyoku,
                base_seed=910000,
                workers=min(args.workers, args.eval_seeds),
                label=f"ART-RL-it{it}_vs_3Mortal",
            )
            entry["eval_vs_3mortal"] = {
                "avg_rank": ev["avg_rank"],
                "avg_utility": ev["avg_utility"],
                "avg_houou_pt": ev["avg_houou_pt"],
                "win_rate": ev["win_rate"],
                "deal_in_rate": ev["deal_in_rate"],
                "elapsed_sec": ev["elapsed_sec"],
            }
            print(
                f"  -> Quick Arena vs 3x True Mortal v4 ({ev['total_games']} Hanchan, {ev['elapsed_sec']}s): "
                f"avg_rank={ev['avg_rank']['mean']:.3f} ± {ev['avg_rank']['se']:.3f} | "
                f"houou_pt={ev['avg_houou_pt']['mean']:+.2f} ± {ev['avg_houou_pt']['se']:.2f} | "
                f"win={ev['win_rate']*100:.1f}% | dealin={ev['deal_in_rate']*100:.1f}%"
            )
            if ev["avg_rank"]["mean"] <= best_rank:
                best_rank = ev["avg_rank"]["mean"]
                torch.save(
                    {"arch": "art_mid", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)},
                    out_dir / "art_mid_rl_best.pt",
                )
        history.append(entry)
        (out_dir / "rl_mp_history.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"arch": "art_mid", "config": cfg, "state_dict": actor.state_dict(), "args": vars(args)},
        out_dir / "art_mid_rl_final.pt",
    )
    print(f"Saved RL checkpoints & history -> {out_dir}")


if __name__ == "__main__":
    main()
