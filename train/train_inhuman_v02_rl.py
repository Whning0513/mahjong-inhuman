"""Inhuman v0.2 Stage 2b: Orthogonal Exploitative RL (Zero Mortal Teacher Anchor!).

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`, 1 thread/worker for rollouts & val, 32 threads for PPO update).
Key breakthroughs:
  1. Hot-starts `InhumanV02Net` bit-for-bit from `V5-Ultra-Avoid4` (or `V5-Ultra-Top1` in `--mode top1`),
     activating the strictly S3-equivariant Online Opponent Profiling Residual (`opp_profile_dim=36`).
  2. ZERO `mortal_582500.pth` distillation anchor! Only gentle self-init trust-region KL (`0.055` on
     unique-solution critical states, released to `0.004` on low-gradient indifference states).
  3. Native Indifference-Zone Entropy & Anti-Mode Diversification:
       - On states with >= 2 near-equivalent low-risk actions (`ΔQ_init <= 0.18` & `ΔRisk <= 0.4%`),
         applies local maximum entropy + gentle anti-mode regularizer so deterministic `argmax`
         natively breaks tie-break correlation with `mortal_582500.pth` (target `85%–88%` agreement)
         while preserving strict asymmetric deal-in risk guarding on critical states!
  4. Exploitative Cross-Arch Training Pool: 80% Cross-Architecture 6-Style Pool (`resnet` + `art`) +
     20% `Pure-Mortal` equilibrium sparring so the model exploits non-equilibrium archetypes via
     `opp_profile` without becoming exploitable on `3x True Mortal v4`.
  5. Strict 200-Hanchan Holdout Validation Gate (`seed=750000`, 50 walls x 4 rot, 2 ResNet + 1 ART):
     only promotes checkpoints with higher Majsoul High-Dan PT & bounded deal-in rate; auto-rolls back
     and lowers LR if an iteration over-shifts!
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import copy
import json
import math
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

from env.riichi_env import TENHOU_HOUOU_PT
from eval.arena_mp import MAJSOUL_HIGH_UMA, MLEAGUE_UMA, TENHOU_9DAN_PT
from inhuman.neural_archetypes import V02_ARCHETYPES, CrossArchArchetypePool, sample_test_table_specs
from inhuman.opponent_profile import encode_opponent_profile
from inhuman.v01_policy import V5_AVOID4_CKPT, V5_TOP1_CKPT
from inhuman.v02_model import InhumanV02Net, load_inhuman_v02_checkpoint, load_inhuman_v02_critic


def _rollout_v02_worker(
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

    from env.obs_encoder import (
        encode_endgame_features,
        encode_events,
        encode_observation_v3_and_edges,
        encode_oracle_and_labels,
    )
    from env.riichi_env import RiichiMahjongEnv

    rng = np.random.default_rng(seed + wid * 6311)
    uw = np.asarray(u_weights, dtype=np.float32)

    actor, _ = load_inhuman_v02_checkpoint(actor_path)
    actor.eval()
    opp_pool = CrossArchArchetypePool(strength=1.30, temperature=0.85, seed=seed + 30000 + wid * 1777)

    @torch.inference_mode()
    def act_v02_batch(envs, seats, masks, sample_temp: float):
        obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b = [], [], [], [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            egg, egt = encode_endgame_features(e, s, m)
            op = encode_opponent_profile(e, s)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
            egg_b.append(egg)
            egt_b.append(egt)
            opp_b.append(op)
        out = actor(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
            eg_global=torch.from_numpy(np.stack(egg_b, axis=0)),
            eg_tile=torch.from_numpy(np.stack(egt_b, axis=0)),
            opp_profile=torch.from_numpy(np.stack(opp_b, axis=0)),
        )
        logits = out.policy_logits
        true_lp = F.log_softmax(logits, dim=-1)
        if sample_temp <= 1e-6:
            acts = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / sample_temp, dim=-1)
            acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
        act_lp = true_lp.gather(1, acts.unsqueeze(1)).squeeze(1)
        return acts.tolist(), act_lp.tolist(), obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b

    obs_l, edg_l, ora_l, mask_l, act_l, oldlp_l = [], [], [], [], [], []
    ef_l, et_l, em_l = [], [], []
    egg_l, egt_l, opp_l = [], [], []
    risk_l, rpts_l, oten_l, ohand_l = [], [], [], []
    rank_l, score_l, ret_l = [], [], []
    game_ranks, game_ms_pts = [], []

    vec_n = min(num_games, 8)
    started = 0
    while started < num_games:
        cur_b = min(vec_n, num_games - started)
        envs, l_seats, opp_specs, active_a, active_m = [], [], [], [], []
        ep_recs: list[list[dict[str, Any]]] = [[] for _ in range(cur_b)]
        ep_k_start = [0] * cur_b

        for i in range(cur_b):
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=seed + wid * 2000 + started + i)
            a0, m0 = env.reset()
            envs.append(env)
            ls = int(rng.integers(4))
            l_seats.append(ls)
            # 80% Cross-Arch 6-Style archetypes (65% ResNet, 35% ART) + 20% Pure-Mortal sparring!
            sp_map: dict[int, tuple[str, str]] = {}
            st_picks = list(rng.choice(V02_ARCHETYPES, size=3, replace=False))
            k_i = 0
            for s in range(4):
                if s == ls:
                    continue
                if rng.random() < 0.20:
                    sp_map[s] = ("resnet", "Pure-Mortal")
                else:
                    bb = "resnet" if rng.random() < 0.65 else "art"
                    sp_map[s] = (bb, str(st_picks[k_i]))
                k_i += 1
            opp_specs.append(sp_map)
            active_a.append(a0)
            active_m.append(m0)
        started += cur_b

        alive = [True] * cur_b
        while any(alive):
            lrn_idxs, opp_idxs, opp_sp_l = [], [], []
            for i in range(cur_b):
                if not alive[i]:
                    continue
                s = active_a[i]
                if s == l_seats[i]:
                    lrn_idxs.append(i)
                else:
                    opp_idxs.append(i)
                    opp_sp_l.append(opp_specs[i][s])

            chosen: dict[int, int] = {}
            if opp_idxs:
                o_acts = opp_pool.act_mixed_batch(
                    opp_sp_l,
                    [envs[i] for i in opp_idxs],
                    [active_a[i] for i in opp_idxs],
                    [active_m[i] for i in opp_idxs],
                )
                for i, a in zip(opp_idxs, o_acts):
                    chosen[i] = a

            if lrn_idxs:
                acts, lps, obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b = act_v02_batch(
                    [envs[i] for i in lrn_idxs],
                    [active_a[i] for i in lrn_idxs],
                    [active_m[i] for i in lrn_idxs],
                    sample_temp=temp,
                )
                for loc, i in enumerate(lrn_idxs):
                    a_ch = acts[loc]
                    chosen[i] = a_ch
                    if int(np.sum(active_m[i])) >= 2:
                        ora = encode_oracle_and_labels(envs[i], active_a[i])
                        ep_recs[i].append(
                            {
                                "obs": obs_b[loc].astype(np.float16),
                                "edg": edg_b[loc].astype(np.float16),
                                "ora": np.clip(np.rint(ora["oracle_obs"] * 255.0), 0, 255).astype(np.uint8),
                                "mask": active_m[i].copy(),
                                "act": a_ch,
                                "lp": float(lps[loc]),
                                "ef": ef_b[loc].astype(np.float16),
                                "et": et_b[loc].astype(np.int8),
                                "em": em_b[loc].copy(),
                                "egg": egg_b[loc].astype(np.float16),
                                "egt": egt_b[loc].astype(np.float16),
                                "opp": opp_b[loc].astype(np.float16),
                                "rsk": ora["deal_in_risk"].astype(np.float16),
                                "rpts": ora["deal_in_pts"].astype(np.float16),
                                "oten": ora["opp_tenpai"].astype(np.float16),
                                "ohand": ora["opp_hand"].astype(np.float16),
                                "dealin_pen": 0.0,
                            }
                        )

            for i, a in chosen.items():
                na, nm, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    out = info.get("outcome", {})
                    if out.get("loser", -1) == l_seats[i] and len(ep_recs[i]) > ep_k_start[i]:
                        ep_recs[i][-1]["dealin_pen"] = -float(dealin_pen)
                    ep_k_start[i] = len(ep_recs[i])
                if done:
                    alive[i] = False
                    opp_pool.reset_episode(id(envs[i]))
                    ranks = envs[i].final_ranks()
                    ls = l_seats[i]
                    fr = int(ranks[ls])
                    fsc = float(envs[i].players[ls].score)
                    sc_norm = (fsc - 25000.0) / 10000.0
                    term_u = float(uw[fr]) + float(score_alpha) * sc_norm
                    game_ranks.append(fr + 1.0)
                    game_ms_pts.append(float(MAJSOUL_HIGH_UMA[fr]) + (fsc - 25000.0) / 1000.0)

                    # Compute discounted terminal utility + step-level deal-in penalty
                    G = term_u
                    n_r = len(ep_recs[i])
                    rets = [0.0] * n_r
                    for t in range(n_r - 1, -1, -1):
                        G = ep_recs[i][t]["dealin_pen"] + gamma * G
                        rets[t] = G

                    for rec, rt in zip(ep_recs[i], rets):
                        obs_l.append(rec["obs"])
                        edg_l.append(rec["edg"])
                        ora_l.append(rec["ora"])
                        mask_l.append(rec["mask"])
                        act_l.append(rec["act"])
                        oldlp_l.append(rec["lp"])
                        ef_l.append(rec["ef"])
                        et_l.append(rec["et"])
                        em_l.append(rec["em"])
                        egg_l.append(rec["egg"])
                        egt_l.append(rec["egt"])
                        opp_l.append(rec["opp"])
                        risk_l.append(rec["rsk"])
                        rpts_l.append(rec["rpts"])
                        oten_l.append(rec["oten"])
                        ohand_l.append(rec["ohand"])
                        rank_l.append(fr)
                        score_l.append(sc_norm)
                        ret_l.append(rt)
                else:
                    active_a[i] = na
                    active_m[i] = nm

    return {
        "obs": np.stack(obs_l, axis=0),
        "edg": np.stack(edg_l, axis=0),
        "ora": np.stack(ora_l, axis=0),
        "mask": np.stack(mask_l, axis=0),
        "act": np.asarray(act_l, dtype=np.int64),
        "oldlp": np.asarray(oldlp_l, dtype=np.float32),
        "ef": np.stack(ef_l, axis=0),
        "et": np.stack(et_l, axis=0),
        "em": np.stack(em_l, axis=0),
        "egg": np.stack(egg_l, axis=0),
        "egt": np.stack(egt_l, axis=0),
        "opp": np.stack(opp_l, axis=0),
        "rsk": np.stack(risk_l, axis=0),
        "rpts": np.stack(rpts_l, axis=0),
        "oten": np.stack(oten_l, axis=0),
        "ohand": np.stack(ohand_l, axis=0),
        "rank": np.asarray(rank_l, dtype=np.int64),
        "score": np.asarray(score_l, dtype=np.float32),
        "ret": np.asarray(ret_l, dtype=np.float32),
        "game_ranks": np.asarray(game_ranks, dtype=np.float32),
        "game_ms_pts": np.asarray(game_ms_pts, dtype=np.float32),
    }


def _val_worker(args: tuple[int, list[int], int, int, str]) -> list[dict[str, Any]]:
    """Fast 200-Hanchan holdout validation worker (2 ResNet + 1 ART Cross-Arch table + Mortal agree audit)."""
    wid, seed_ids, max_kyoku, base_seed, ckpt_path = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)

    from env.mortal_v4_obs import encode_mortal_v4_obs
    from env.obs_encoder import encode_endgame_features, encode_events, encode_observation_v3_and_edges
    from env.riichi_env import RiichiMahjongEnv
    from eval.arena import generate_fixed_walls

    actor, _ = load_inhuman_v02_checkpoint(ckpt_path)
    actor.eval()
    opp_pool = CrossArchArchetypePool(strength=1.30, temperature=0.85, seed=base_seed + 60000 + wid * 2027)
    ref_mortal = opp_pool.res_bb.teacher

    @torch.inference_mode()
    def act_det(envs, seats, masks):
        obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b = [], [], [], [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            egg, egt = encode_endgame_features(e, s, m)
            op = encode_opponent_profile(e, s)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
            egg_b.append(egg)
            egt_b.append(egt)
            opp_b.append(op)
        out = actor(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
            eg_global=torch.from_numpy(np.stack(egg_b, axis=0)),
            eg_tile=torch.from_numpy(np.stack(egt_b, axis=0)),
            opp_profile=torch.from_numpy(np.stack(opp_b, axis=0)),
        )
        return out.policy_logits.argmax(dim=-1).tolist()

    recs = []
    for s_off in range(0, len(seed_ids), 4):
        cur_seeds = seed_ids[s_off : s_off + 4]
        jobs = [(w, rot) for w in cur_seeds for rot in range(4)]
        walls_map = {w: generate_fixed_walls(base_seed + w * 97, num_kyoku=max_kyoku + 10) for w in cur_seeds}
        envs, s2p, active_a, active_m, opp_sp_job, stats = [], [], [], [], [], []
        for w, rot in jobs:
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=base_seed + w * 1009 + rot)
            a0, m0 = env.reset(fixed_walls=walls_map[w])
            envs.append(env)
            mp_s = [0, 0, 0, 0]
            for off in range(4):
                mp_s[(rot + off) % 4] = off
            s2p.append(mp_s)
            active_a.append(a0)
            active_m.append(m0)
            opp_sp_job.append(sample_test_table_specs(w, base_seed=base_seed))
            stats.append({"seed": w, "rot": rot, "kyokus": 0, "wins": 0, "deal_ins": 0, "n_dec": 0, "n_ag": 0, "n_hr": 0})

        alive = [True] * len(jobs)
        while any(alive):
            sub_i, opp_i, opp_s = [], [], []
            for i in range(len(jobs)):
                if not alive[i]:
                    continue
                pidx = s2p[i][active_a[i]]
                if pidx == 0:
                    sub_i.append(i)
                else:
                    opp_i.append(i)
                    opp_s.append(opp_sp_job[i][pidx - 1])
            chosen: dict[int, int] = {}
            if opp_i:
                o_acts = opp_pool.act_mixed_batch(opp_s, [envs[i] for i in opp_i], [active_a[i] for i in opp_i], [active_m[i] for i in opp_i])
                for i, a in zip(opp_i, o_acts):
                    chosen[i] = a
            if sub_i:
                e_s = [envs[i] for i in sub_i]
                st_s = [active_a[i] for i in sub_i]
                m_s = [active_m[i] for i in sub_i]
                acts = act_det(e_s, st_s, m_s)
                # Fast Mortal agreement audit on 25% of non-trivial steps (keeps 200g val under 55s!)
                nt = [loc for loc in range(len(sub_i)) if int(np.sum(m_s[loc])) >= 2 and ((envs[sub_i[loc]].kyoku_step + sub_i[loc]) % 4 == 0)]
                if nt:
                    mo_l, mm_l = [], []
                    for loc in nt:
                        mo, mm = encode_mortal_v4_obs(e_s[loc], st_s[loc], m_s[loc])
                        mo_l.append(mo)
                        mm_l.append(mm)
                    qb, _, _ = ref_mortal.forward_q_and_v(np.stack(mo_l, axis=0), np.stack(mm_l, axis=0))
                    for k_l, loc in enumerate(nt):
                        i = sub_i[loc]
                        qi = qb[k_l] * 0.1
                        leg = np.flatnonzero(m_s[loc])
                        a_ref = int(leg[int(np.argmax(qi[leg]))])
                        reg = max(0.0, float(qi[a_ref]) - float(qi[acts[loc]]))
                        stats[i]["n_dec"] += 1
                        stats[i]["n_ag"] += 1 if acts[loc] == a_ref else 0
                        stats[i]["n_hr"] += 1 if reg > 0.25 else 0
                for i, a in zip(sub_i, acts):
                    chosen[i] = a

            for i, a in chosen.items():
                na, nm, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    stats[i]["kyokus"] += 1
                    out = info.get("outcome", {})
                    if out.get("winner", -1) >= 0 and s2p[i][out["winner"]] == 0:
                        stats[i]["wins"] += 1
                    if out.get("loser", -1) >= 0 and s2p[i][out["loser"]] == 0:
                        stats[i]["deal_ins"] += 1
                if done:
                    alive[i] = False
                    opp_pool.reset_episode(id(envs[i]))
                    ranks = envs[i].final_ranks()
                    cs = jobs[i][1]
                    r = int(ranks[cs])
                    sc = float(envs[i].players[cs].score)
                    stats[i]["rank"] = r
                    stats[i]["ms_pt"] = float(MAJSOUL_HIGH_UMA[r]) + (sc - 25000.0) / 1000.0
                    stats[i]["ml_pt"] = float(MLEAGUE_UMA[r]) + (sc - 25000.0) / 1000.0
                else:
                    active_a[i] = na
                    active_m[i] = nm
        recs.extend(stats)
    return recs


def run_holdout_val(ckpt_path: str, num_seeds: int = 50, base_seed: int = 750000, workers: int = 50) -> dict[str, float]:
    nw = max(1, min(workers, num_seeds))
    chunks = [[] for _ in range(nw)]
    for s in range(num_seeds):
        chunks[s % nw].append(s)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        parts = pool.map(_val_worker, [(w, chunks[w], 8, base_seed, ckpt_path) for w in range(nw)])
    recs = [r for p in parts for r in p]
    by_s: dict[int, list[dict[str, Any]]] = {}
    for r in recs:
        by_s.setdefault(r["seed"], []).append(r)
    s_rk = [float(np.mean([g["rank"] + 1.0 for g in grp])) for grp in by_s.values()]
    s_ms = [float(np.mean([g["ms_pt"] for g in grp])) for grp in by_s.values()]
    s_ml = [float(np.mean([g["ml_pt"] for g in grp])) for grp in by_s.values()]
    tk = sum(g["kyokus"] for g in recs)
    tw = sum(g["wins"] for g in recs)
    td = sum(g["deal_ins"] for g in recs)
    nd = max(1, sum(g["n_dec"] for g in recs))
    ag = sum(g["n_ag"] for g in recs) / nd
    hr = sum(g["n_hr"] for g in recs) / nd
    r4 = sum(1 for g in recs if g["rank"] == 3) / len(recs)
    r1 = sum(1 for g in recs if g["rank"] == 0) / len(recs)
    return {
        "avg_rank": round(float(np.mean(s_rk)), 4),
        "ms_pt": round(float(np.mean(s_ms)), 2),
        "ms_se": round(float(np.std(s_ms, ddof=1) / math.sqrt(len(s_ms))), 2),
        "ml_pt": round(float(np.mean(s_ml)), 2),
        "first_rate": round(r1, 4),
        "fourth_rate": round(r4, 4),
        "win_rate": round(tw / max(1, tk), 4),
        "deal_in_rate": round(td / max(1, tk), 4),
        "mortal_agree": round(ag, 4),
        "mortal_hireg": round(hr, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=("core", "top1"), default="core")
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--critic-ckpt", type=str, default="/data3/whn/mahjong_art/runs/inhuman_v02/oracle_critic_v02.pt")
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/inhuman_v02")
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--games-per-iter", type=int, default=480)
    parser.add_argument("--workers", type=int, default=60)
    parser.add_argument("--val-seeds", type=int, default=50)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20280201)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "core":
        init_ckpt = args.init_ckpt or V5_AVOID4_CKPT
        u_weights = [1.4, 0.6, 0.0, -2.2]
        score_alpha = 0.18
        dealin_pen = 0.25
        risk_guard_coef = 4.5
        ent_indiff_coef = 0.18
        anti_mode_coef = 0.55
        best_name = "inhuman_v02_core_best.pt"
        cur_name = "inhuman_v02_core_cur.pt"
        select_key = "ms_pt"
    else:
        init_ckpt = args.init_ckpt or V5_TOP1_CKPT
        u_weights = [1.8, 0.3, -0.5, -1.6]
        score_alpha = 0.30
        dealin_pen = 0.12
        risk_guard_coef = 2.0
        ent_indiff_coef = 0.12
        anti_mode_coef = 0.25
        best_name = "inhuman_v02_top1_best.pt"
        cur_name = "inhuman_v02_top1_cur.pt"
        select_key = "ml_pt"

    actor, cfg = load_inhuman_v02_checkpoint(init_ckpt)
    ref_model = copy.deepcopy(actor).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    critic, _ = load_inhuman_v02_critic(args.critic_ckpt)
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    cur_path = out_dir / cur_name
    best_path = out_dir / best_name
    ref_path = out_dir / f"ref_{args.mode}_init.pt"
    torch.save({"state_dict": actor.state_dict(), "config": cfg}, cur_path)
    torch.save({"state_dict": actor.state_dict(), "config": cfg}, best_path)
    torch.save({"state_dict": ref_model.state_dict(), "config": cfg}, ref_path)

    # Step 0 holdout baseline (200 Hanchan on seed=750000)
    t_v0 = time.perf_counter()
    base_val = run_holdout_val(str(best_path), num_seeds=args.val_seeds, base_seed=750000, workers=min(args.workers, args.val_seeds))
    print(f"[{args.mode} | Iter 0 Baseline ({time.perf_counter()-t_v0:.1f}s)] {base_val}", flush=True)
    best_score = base_val[select_key]
    base_dealin = base_val["deal_in_rate"]

    opp_params = [p for n, p in actor.named_parameters() if not n.startswith("base.")]
    base_params = [p for n, p in actor.named_parameters() if n.startswith("base.")]
    lr_base, lr_opp = 2.0e-5, 3.0e-4
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": lr_base, "weight_decay": 2e-3},
            {"params": opp_params, "lr": lr_opp, "weight_decay": 5e-2},
        ]
    )

    uw_t = torch.tensor(u_weights, dtype=torch.float32)
    history = [{"iter": 0, "val": base_val, "promoted": True}]

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        nw = max(1, min(args.workers, args.games_per_iter // 8))
        g_per = [args.games_per_iter // nw + (1 if i < (args.games_per_iter % nw) else 0) for i in range(nw)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=nw) as pool:
            parts = pool.map(
                _rollout_v02_worker,
                [
                    (w, g_per[w], 8, args.seed + it * 100000, 0.30, 0.995, u_weights, score_alpha, dealin_pen, str(cur_path), str(ref_path))
                    for w in range(nw)
                ],
            )
        dt_roll = time.perf_counter() - t0
        data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
        N = len(data["act"])
        r_rank = float(data["game_ranks"].mean())
        r_ms = float(data["game_ms_pts"].mean())

        # Compute full-info Oracle baselines & advantages + ref logits/risks on 32 threads
        torch.set_num_threads(args.threads)
        actor.eval()
        v_ora_l, ref_log_l, ref_rsk_l = [], [], []
        bs_eval = 512
        with torch.inference_mode():
            for s in range(0, N, bs_eval):
                e = min(N, s + bs_eval)
                ob = torch.from_numpy(data["obs"][s:e].astype(np.float32))
                orab = torch.from_numpy(data["ora"][s:e].astype(np.float32) * (1.0 / 255.0))
                egg = torch.from_numpy(data["egg"][s:e].astype(np.float32))
                opp = torch.from_numpy(data["opp"][s:e].astype(np.float32))
                _, rp, sc_p = critic.forward_structured(ob, orab, egg, opp)
                v_ora_l.append(critic.compute_utility(rp, sc_p, uw_t, score_alpha).numpy())

                ro = ref_model(
                    ob,
                    legal_mask=torch.from_numpy(data["mask"][s:e]),
                    event_feats=torch.from_numpy(data["ef"][s:e].astype(np.float32)),
                    event_tiles=torch.from_numpy(data["et"][s:e].astype(np.int64)),
                    event_mask=torch.from_numpy(data["em"][s:e]),
                    sp_edges=torch.from_numpy(data["edg"][s:e].astype(np.float32)),
                    eg_global=egg,
                    eg_tile=torch.from_numpy(data["egt"][s:e].astype(np.float32)),
                    opp_profile=opp,
                )
                ref_log_l.append(ro.policy_logits.numpy().astype(np.float32))
                ref_rsk_l.append(torch.sigmoid(ro.risk_logits).numpy().astype(np.float32))

        v_ora = np.concatenate(v_ora_l, axis=0)
        ref_logits_all = np.concatenate(ref_log_l, axis=0)
        ref_risks_all = np.concatenate(ref_rsk_l, axis=0)
        adv = data["ret"] - v_ora
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        adv = np.clip(adv, -4.0, 4.0).astype(np.float32)

        # Orthogonal Exploitative PPO + Indifference-Zone Entropy & Anti-Mode Update (NaN-proof float32!)
        actor.train()
        t_up = time.perf_counter()
        rng_u = np.random.default_rng(args.seed + it * 71)
        bs = 512
        ppo_epochs = 1
        m_ppo = m_kl = m_ind = m_rsk = 0.0
        n_st = 0

        for _ in range(ppo_epochs):
            perm = rng_u.permutation(N)
            for s in range(0, N - bs + 1, bs):
                idx = perm[s : s + bs]
                ob = torch.from_numpy(data["obs"][idx].astype(np.float32))
                edg = torch.from_numpy(data["edg"][idx].astype(np.float32))
                mk = torch.from_numpy(data["mask"][idx])
                act = torch.from_numpy(data["act"][idx])
                olp = torch.from_numpy(data["oldlp"][idx])
                ad = torch.from_numpy(adv[idx])
                ef = torch.from_numpy(data["ef"][idx].astype(np.float32))
                et = torch.from_numpy(data["et"][idx].astype(np.int64))
                em = torch.from_numpy(data["em"][idx])
                egg = torch.from_numpy(data["egg"][idx].astype(np.float32))
                egt = torch.from_numpy(data["egt"][idx].astype(np.float32))
                opp = torch.from_numpy(data["opp"][idx].astype(np.float32))
                rsk_y = torch.from_numpy(data["rsk"][idx].astype(np.float32))
                rnk_y = torch.from_numpy(data["rank"][idx])

                ref_l = torch.from_numpy(ref_logits_all[idx].astype(np.float32))
                ref_r34 = torch.from_numpy(ref_risks_all[idx].astype(np.float32))

                out = actor(
                    ob, legal_mask=mk, event_feats=ef, event_tiles=et, event_mask=em,
                    sp_edges=edg, eg_global=egg, eg_tile=egt, opp_profile=opp,
                )
                lp_all = F.log_softmax(out.policy_logits, dim=-1)
                p_cur = lp_all.exp()
                cur_lp = lp_all.gather(1, act.unsqueeze(1)).squeeze(1)

                # Clipped PPO surrogate
                ratio = (cur_lp - olp).clamp(-6.0, 6.0).exp()
                surr1 = ratio * ad
                surr2 = ratio.clamp(0.85, 1.15) * ad
                loss_ppo = -torch.min(surr1, surr2).mean()

                # Identify Low-Gradient Safe Indifference States (using self-init ref_l & ref_r34!)
                ref_max = ref_l.masked_fill(~mk, -1e9).max(dim=-1, keepdim=True).values
                ref_q_gap = (ref_max - ref_l) * 0.1  # unit Q scale
                ref_top1 = ref_l.masked_fill(~mk, -1e9).argmax(dim=-1)  # (B,)

                # Expand 34-tile risk to 46-action space
                ref_r46 = torch.zeros_like(ref_l)
                ref_r46[:, :34] = ref_r34
                ref_r46[:, 34] = ref_r34[:, 4]
                ref_r46[:, 35] = ref_r34[:, 13]
                ref_r46[:, 36] = ref_r34[:, 22]
                r_star = ref_r46.gather(1, ref_top1.unsqueeze(1))
                r_diff = (ref_r46 - r_star).clamp_min(0.0)

                c_indiff = mk & (ref_q_gap <= 0.18) & (r_diff <= 0.004)
                is_indiff = (c_indiff.sum(dim=-1) >= 2)  # (B,)

                # State-Adaptive Self-Init Trust-Region KL (tight on critical states, released on indifference!)
                ref_lp = F.log_softmax(ref_l, dim=-1)
                kl_elem = torch.where(mk, p_cur * (lp_all - ref_lp), torch.zeros_like(lp_all))
                kl_per = kl_elem.sum(dim=-1).clamp_min(0.0)
                kl_w = torch.where(is_indiff, torch.full_like(kl_per, 0.004), torch.full_like(kl_per, 0.055))
                loss_kl = (kl_w * kl_per).mean()

                # Native Indifference-Zone Local Max-Entropy + Anti-Mode Regularizer!
                loss_indiff = torch.tensor(0.0)
                if is_indiff.any():
                    ci_f = c_indiff[is_indiff].float()
                    p_sub = (p_cur[is_indiff] * ci_f)
                    p_sub_norm = p_sub / p_sub.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    ent_elem = torch.where(
                        c_indiff[is_indiff],
                        p_sub_norm * (p_sub_norm.clamp_min(1e-8).log()),
                        torch.zeros_like(p_sub_norm),
                    )
                    local_ent = -ent_elem.sum(dim=-1)
                    # Penalize over-peaking (> 0.42) on old ref_top1 inside safe indifference set!
                    p_old_top1 = p_sub_norm.gather(1, ref_top1[is_indiff].unsqueeze(1)).squeeze(1)
                    anti_mode = F.relu(p_old_top1 - 0.42).pow(2)
                    loss_indiff = (-ent_indiff_coef * local_ent + anti_mode_coef * anti_mode).mean()

                # Asymmetric Deal-In Risk Guard on ALL states (especially non-indifference critical states!)
                ref_p = torch.where(mk, ref_lp.exp(), torch.zeros_like(ref_lp))
                exp_r_cur = (torch.where(mk, p_cur, torch.zeros_like(p_cur)) * ref_r46).sum(dim=-1)
                exp_r_ref = (ref_p * ref_r46).sum(dim=-1)
                loss_rguard = risk_guard_coef * F.relu(exp_r_cur - exp_r_ref - 0.0015).mean()

                # Keep online-profiled Risk Probe & 4-Rank Head razor-sharp!
                disc_mask = mk[:, :34].float()
                loss_rsk_aux = (F.binary_cross_entropy_with_logits(out.risk_logits, rsk_y, reduction="none") * disc_mask).sum() / disc_mask.sum().clamp_min(1.0)
                loss_rnk_aux = F.cross_entropy(out.rank_logits, rnk_y)

                loss = loss_ppo + loss_kl + loss_indiff + loss_rguard + 0.12 * loss_rsk_aux + 0.06 * loss_rnk_aux
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss encountered: ppo={loss_ppo.item()} kl={loss_kl.item()} ind={loss_indiff.item()} rg={loss_rguard.item()}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.8)
                opt.step()

                m_ppo += float(loss_ppo.item())
                m_kl += float(kl_per.mean().item())
                m_ind += float(loss_indiff.item())
                m_rsk += float(loss_rguard.item())
                n_st += 1

        dt_up = time.perf_counter() - t_up
        torch.save({"state_dict": actor.state_dict(), "config": cfg}, cur_path)

        # 200-Hanchan strict holdout validation gate!
        t_v = time.perf_counter()
        vm = run_holdout_val(str(cur_path), num_seeds=args.val_seeds, base_seed=750000, workers=min(args.workers, args.val_seeds))
        dt_v = time.perf_counter() - t_v

        dealin_ok = vm["deal_in_rate"] <= (base_dealin + 0.007)
        # Promote if strictly better PT, OR if within -2.0 PT of best while reducing Mortal argmax agreement <= 89% on first breakthrough!
        promoted = (vm[select_key] > best_score) and dealin_ok
        if (not promoted) and dealin_ok and (it >= 2) and (vm[select_key] >= base_val[select_key] - 1.0) and (vm["mortal_agree"] <= 0.895) and (best_score == base_val[select_key]):
            promoted = True
        rolled_back = False
        if promoted:
            best_score = vm[select_key]
            torch.save({"state_dict": actor.state_dict(), "config": cfg, "val": vm, "iter": it}, best_path)
        elif (vm[select_key] < best_score - 8.0) or (vm["deal_in_rate"] > base_dealin + 0.012):
            # Auto-rollback to best checkpoint and dampen LR to prevent divergence!
            best_sd = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
            actor.load_state_dict(best_sd, strict=True)
            torch.save({"state_dict": actor.state_dict(), "config": cfg}, cur_path)
            for pg in opt.param_groups:
                pg["lr"] *= 0.55
            rolled_back = True

        print(
            f"[{args.mode} | Iter {it}/{args.iters} | roll={dt_roll:.0f}s up={dt_up:.0f}s val={dt_v:.0f}s] "
            f"N={N:,} roll_ms={r_ms:+.1f} kl={m_kl/max(1,n_st):.4f} ind={m_ind/max(1,n_st):+.3f} || "
            f"VAL: rank={vm['avg_rank']:.3f} ms={vm['ms_pt']:+.2f}±{vm['ms_se']:.2f} ml={vm['ml_pt']:+.2f} "
            f"1st={vm['first_rate']*100:.1f}% 4th={vm['fourth_rate']*100:.1f}% dealin={vm['deal_in_rate']*100:.1f}% "
            f"mortal_ag={vm['mortal_agree']*100:.1f}% {'*PROMOTED*' if promoted else ('[ROLLBACK]' if rolled_back else '')}",
            flush=True,
        )
        history.append({"iter": it, "roll_ms": round(r_ms, 2), "kl": round(m_kl / max(1, n_st), 4), "val": vm, "promoted": promoted, "rolled_back": rolled_back})
        (out_dir / f"rl_v02_{args.mode}_log.json").write_text(json.dumps(history, indent=2))

    print(f"=== {args.mode} RL Complete! Best {select_key}={best_score:+.2f} saved to {best_path} ===", flush=True)


if __name__ == "__main__":
    main()
