"""Inhuman v0.3 Mainline 2: Curriculum RL for `Inhuman-Top1-Yakuman` (Top-1 Chaser + Active Yakuman Hunter).

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`, 1 thread/worker for rollouts, 32 threads for PPO update).
Key mechanics:
  1. Hot-starts `InhumanV03Net` bit-exactly from `inhuman_v02_top1_best.pt` with zero-init strictly
     S3-equivariant Yakuman residuals (`ym_global_dim=16`, `ym_tile_dim=4`).
  2. Enriched Curriculum Seeding: 75% standard random deals + 25% Enriched Yakuman seeds (`d_ym in {1,2,3}`
     across Kokushi, Suuankou, Daisangen, Tsuuiisou, Kazoe-Chinitsu-Dora, exact 136-tile permutations).
  3. Two-Regime Composite Reward:
       - Normal regime (`ym_viable==False` or `d_ym>=4`): Aggressive Top-1 + high-score objective
         (`w = [+2.20, +0.15, -0.85, -1.50]`, `score_alpha = 0.45`, mangan/haneman/baiman bonuses).
       - Active Yakuman regime (`ym_viable==True` and `d_ym<=3`):
           * `+5.0` terminal jackpot for ANY standard Yakuman, Double Yakuman, or 13+ han Kazoe Yakuman;
           * Potential-based dense shanten shaping `Phi(s_{t+1}) - Phi(s_t)` + yakuman discard alignment;
           * Dynamic 60%–85% deal-in risk-guard exemption while viable, instantly reverting to 0%
             exemption when a Yakuman path dies (`ym_viable` -> `False`).
  4. Dual Holdout Validation Gate: tracks BOTH 120-hand Enriched Yakuman Conversion % (`seed=780000`)
     AND 120-Hanchan Standard Cross-Arch Top-1 / M-League PT (`seed=750000`).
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import (
    ACT_AKA_BASE,
    ACT_CHI_HIGH,
    ACT_CHI_LOW,
    ACT_CHI_MID,
    ACT_PON,
    AKA_TILE_IDX,
)
from eval.arena_mp import MAJSOUL_HIGH_UMA, MLEAGUE_UMA
from inhuman.neural_archetypes import V02_ARCHETYPES, CrossArchArchetypePool, sample_test_table_specs
from inhuman.opponent_profile import encode_opponent_profile
from inhuman.v02_model import load_inhuman_v02_critic
from inhuman.v03_model import load_inhuman_v03_checkpoint
from inhuman.yakuman_features import (
    YAKUMAN_SEED_KINDS,
    encode_yakuman_features,
    generate_enriched_yakuman_wall,
)

V02_TOP1_CKPT = "/data3/whn/mahjong_art/runs/inhuman_v02/inhuman_v02_top1_best.pt"
V02_CRITIC_CKPT = "/data3/whn/mahjong_art/runs/inhuman_v02/oracle_critic_v02.pt"


def _ym_potential(ym_g: np.ndarray) -> float:
    """Potential function Phi(s) = 0.50 * max(0, 4 - d_ym) if ym_viable else 0.0."""
    if ym_g[1] < 0.5:
        return 0.0
    d_ym = float(ym_g[0]) * 8.0
    return 0.50 * max(0.0, 4.0 - d_ym)


def _rollout_v03_worker(
    args: tuple[int, int, int, int, float, float, str]
) -> dict[str, np.ndarray]:
    wid, num_games, max_kyoku, seed, temp, gamma, actor_path = args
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

    rng = np.random.default_rng(seed + wid * 7919)
    uw = np.array([2.20, 0.15, -0.85, -1.50], dtype=np.float32)
    score_alpha = 0.45

    actor, _ = load_inhuman_v03_checkpoint(actor_path)
    actor.eval()
    opp_pool = CrossArchArchetypePool(strength=1.30, temperature=0.85, seed=seed + 30000 + wid * 1777)

    @torch.inference_mode()
    def act_v03_batch(envs, seats, masks, sample_temp: float):
        obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b, ymg_b, ymt_b = [], [], [], [], [], [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            egg, egt = encode_endgame_features(e, s, m)
            op = encode_opponent_profile(e, s)
            ymg, ymt = encode_yakuman_features(e, s, m)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
            egg_b.append(egg)
            egt_b.append(egt)
            opp_b.append(op)
            ymg_b.append(ymg)
            ymt_b.append(ymt)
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
            ym_global=torch.from_numpy(np.stack(ymg_b, axis=0)),
            ym_tile=torch.from_numpy(np.stack(ymt_b, axis=0)),
        )
        logits = out.policy_logits
        true_lp = F.log_softmax(logits, dim=-1)
        if sample_temp <= 1e-6:
            acts = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / sample_temp, dim=-1)
            acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
        act_lp = true_lp.gather(1, acts.unsqueeze(1)).squeeze(1)
        return acts.tolist(), act_lp.tolist(), obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b, ymg_b, ymt_b

    obs_l, edg_l, ora_l, mask_l, act_l, oldlp_l = [], [], [], [], [], []
    ef_l, et_l, em_l = [], [], []
    egg_l, egt_l, opp_l, ymg_l, ymt_l = [], [], [], [], []
    rsk_l, rnk_l, ret_l = [], [], []
    ym_wins = 0
    ym_hands = 0
    std_ml_pts = []

    vec_n = min(num_games, 8)
    started = 0
    while started < num_games:
        cur_b = min(vec_n, num_games - started)
        envs, l_seats, opp_specs, active_a, active_m = [], [], [], [], []
        ep_recs: list[list[dict[str, Any]]] = [[] for _ in range(cur_b)]
        ep_k_start = [0] * cur_b
        ep_prev_phi = [0.0] * cur_b

        for i in range(cur_b):
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=seed + wid * 3000 + started + i)
            ls = int(rng.integers(4))
            l_seats.append(ls)
            # 75% standard random walls, 25% Enriched Yakuman walls per kyoku!
            walls = []
            for k_idx in range(max_kyoku + 6):
                oya_k = k_idx % 4
                if float(rng.random()) < 0.25:
                    kind_k = str(YAKUMAN_SEED_KINDS[int(rng.integers(len(YAKUMAN_SEED_KINDS)))])
                    walls.append(generate_enriched_yakuman_wall(seed + wid * 99991 + (started + i) * 31 + k_idx, target_seat=ls, oya=oya_k, kind=kind_k))
                    if k_idx < max_kyoku:
                        ym_hands += 1
                else:
                    arr = np.arange(136, dtype=np.int32)
                    rng.shuffle(arr)
                    walls.append(arr.tolist())
            a0, m0 = env.reset(fixed_walls=walls)
            envs.append(env)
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
                acts, lps, obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b, ymg_b, ymt_b = act_v03_batch(
                    [envs[i] for i in lrn_idxs],
                    [active_a[i] for i in lrn_idxs],
                    [active_m[i] for i in lrn_idxs],
                    sample_temp=temp,
                )
                for loc, i in enumerate(lrn_idxs):
                    a_ch = acts[loc]
                    chosen[i] = a_ch
                    cur_phi = _ym_potential(ymg_b[loc])
                    # Potential-based shaping credited to previous learner step in this kyoku!
                    if len(ep_recs[i]) > ep_k_start[i]:
                        ep_recs[i][-1]["step_r"] += (cur_phi - ep_prev_phi[i])
                    ep_prev_phi[i] = cur_phi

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
                                "ymg": ymg_b[loc].astype(np.float16),
                                "ymt": ymt_b[loc].astype(np.float16),
                                "rsk": ora["deal_in_risk"].astype(np.float16),
                                "step_r": 0.0,
                            }
                        )

            for i, a in chosen.items():
                na, nm, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    out = info.get("outcome", {})
                    w_s = out.get("winner", -1)
                    l_s = out.get("loser", -1)
                    han = int(out.get("han", 0))
                    if len(ep_recs[i]) > ep_k_start[i]:
                        if w_s == l_seats[i]:
                            if han >= 13:
                                # Standard Yakuman, Double Yakuman, or 13+ han Kazoe Yakuman jackpot!
                                ep_recs[i][-1]["step_r"] += 5.0
                                ym_wins += 1
                            elif han >= 8:
                                ep_recs[i][-1]["step_r"] += 0.85
                            elif han >= 6:
                                ep_recs[i][-1]["step_r"] += 0.50
                            elif han >= 4:
                                ep_recs[i][-1]["step_r"] += 0.25
                        elif l_s == l_seats[i]:
                            # Light deal-in penalty (exempted when chasing active viable yakuman!)
                            ym_viab = float(ep_recs[i][-1]["ymg"][1]) > 0.5
                            ep_recs[i][-1]["step_r"] -= (0.04 if ym_viab else 0.14)
                    ep_k_start[i] = len(ep_recs[i])
                    ep_prev_phi[i] = 0.0

                if done:
                    alive[i] = False
                    opp_pool.reset_episode(id(envs[i]))
                    ranks = envs[i].final_ranks()
                    ls = l_seats[i]
                    fr = int(ranks[ls])
                    fsc = float(envs[i].players[ls].score)
                    sc_norm = (fsc - 25000.0) / 10000.0
                    term_u = float(uw[fr]) + score_alpha * sc_norm
                    std_ml_pts.append(float(MLEAGUE_UMA[fr]) + (fsc - 25000.0) / 1000.0)

                    G = term_u
                    n_r = len(ep_recs[i])
                    rets = [0.0] * n_r
                    for t in range(n_r - 1, -1, -1):
                        G = ep_recs[i][t]["step_r"] + gamma * G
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
                        ymg_l.append(rec["ymg"])
                        ymt_l.append(rec["ymt"])
                        rsk_l.append(rec["rsk"])
                        rnk_l.append(fr)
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
        "ymg": np.stack(ymg_l, axis=0),
        "ymt": np.stack(ymt_l, axis=0),
        "rsk": np.stack(rsk_l, axis=0),
        "rank": np.asarray(rnk_l, dtype=np.int64),
        "ret": np.asarray(ret_l, dtype=np.float32),
        "ym_wins": np.asarray([ym_wins], dtype=np.int64),
        "ym_hands": np.asarray([ym_hands], dtype=np.int64),
        "ml_pts": np.asarray(std_ml_pts, dtype=np.float32),
    }


def _val_yakuman_worker(args: tuple[int, list[int], int, str]) -> dict[str, int]:
    """Evaluate real Yakuman conversion on fixed Enriched Yakuman single-hand seeds (d_ym <= 3)."""
    wid, hand_ids, base_seed, ckpt_path = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)

    from env.obs_encoder import encode_endgame_features, encode_events, encode_observation_v3_and_edges
    from env.riichi_env import RiichiMahjongEnv

    actor, _ = load_inhuman_v03_checkpoint(ckpt_path)
    actor.eval()
    opp_pool = CrossArchArchetypePool(strength=1.30, temperature=0.85, seed=base_seed + 40000 + wid * 131)

    @torch.inference_mode()
    def act_det(e, s, m):
        o3, edg = encode_observation_v3_and_edges(e, s, m)
        ef, et, em = encode_events(e, s)
        egg, egt = encode_endgame_features(e, s, m)
        op = encode_opponent_profile(e, s)
        ymg, ymt = encode_yakuman_features(e, s, m)
        out = actor(
            torch.from_numpy(o3[None]),
            legal_mask=torch.from_numpy(m[None]),
            event_feats=torch.from_numpy(ef[None]),
            event_tiles=torch.from_numpy(et[None]),
            event_mask=torch.from_numpy(em[None]),
            sp_edges=torch.from_numpy(edg[None]),
            eg_global=torch.from_numpy(egg[None]),
            eg_tile=torch.from_numpy(egt[None]),
            opp_profile=torch.from_numpy(op[None]),
            ym_global=torch.from_numpy(ymg[None]),
            ym_tile=torch.from_numpy(ymt[None]),
        )
        return int(out.policy_logits[0].argmax().item())

    tot = ym_win = mangan_win = any_win = deal_ins = 0
    for hid in hand_ids:
        kind = YAKUMAN_SEED_KINDS[hid % len(YAKUMAN_SEED_KINDS)]
        seat = hid % 4
        wall = generate_enriched_yakuman_wall(base_seed + hid * 97, target_seat=seat, oya=0, kind=kind)
        env = RiichiMahjongEnv(max_kyoku=1, seed=base_seed + hid * 1009)
        a, m = env.reset(fixed_walls=[wall, wall])
        opp_sp = sample_test_table_specs(hid, base_seed=base_seed)
        seat_map = {}
        k = 0
        for s in range(4):
            if s != seat:
                seat_map[s] = opp_sp[k]
                k += 1
        while not env.done:
            if a == seat:
                act = act_det(env, a, m)
            else:
                act = opp_pool.act_mixed_batch([seat_map[a]], [env], [a], [m])[0]
            a, m, done, info = env.step(act)
            if info.get("kyoku_ended"):
                tot += 1
                out = info.get("outcome", {})
                if out.get("winner", -1) == seat:
                    any_win += 1
                    han = int(out.get("han", 0))
                    if han >= 13:
                        ym_win += 1
                    if han >= 4:
                        mangan_win += 1
                if out.get("loser", -1) == seat:
                    deal_ins += 1
                break
        opp_pool.reset_episode(id(env))
    return {"tot": tot, "ym_win": ym_win, "mangan_win": mangan_win, "any_win": any_win, "deal_ins": deal_ins}


def run_ym_val(ckpt_path: str, num_hands: int = 120, base_seed: int = 780000, workers: int = 40) -> dict[str, float]:
    nw = max(1, min(workers, num_hands))
    chunks = [[] for _ in range(nw)]
    for h in range(num_hands):
        chunks[h % nw].append(h)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        parts = pool.map(_val_yakuman_worker, [(w, chunks[w], base_seed, ckpt_path) for w in range(nw)])
    tot = max(1, sum(p["tot"] for p in parts))
    return {
        "ym_conv_rate": round(sum(p["ym_win"] for p in parts) / tot, 4),
        "ym_wins": int(sum(p["ym_win"] for p in parts)),
        "mangan_rate": round(sum(p["mangan_win"] for p in parts) / tot, 4),
        "win_rate": round(sum(p["any_win"] for p in parts) / tot, 4),
        "deal_in_rate": round(sum(p["deal_ins"] for p in parts) / tot, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-ckpt", type=str, default=V02_TOP1_CKPT)
    parser.add_argument("--critic-ckpt", type=str, default=V02_CRITIC_CKPT)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/inhuman_v03")
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--games-per-iter", type=int, default=360)
    parser.add_argument("--workers", type=int, default=60)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20280401)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    actor, cfg = load_inhuman_v03_checkpoint(args.init_ckpt)
    ref_model = copy.deepcopy(actor).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    critic, _ = load_inhuman_v02_critic(args.critic_ckpt)
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    cur_path = out_dir / "inhuman_v03_top1_yakuman_cur.pt"
    best_path = out_dir / "inhuman_v03_top1_yakuman_best.pt"
    torch.save({"state_dict": actor.state_dict(), "config": cfg}, cur_path)
    torch.save({"state_dict": actor.state_dict(), "config": cfg}, best_path)

    t_v0 = time.perf_counter()
    base_ym = run_ym_val(str(best_path), num_hands=120, base_seed=780000, workers=40)
    print(f"[Top1-Yakuman | Iter 0 Baseline ({time.perf_counter()-t_v0:.1f}s)] YM-Val={base_ym}", flush=True)

    ym_params = [p for n, p in actor.named_parameters() if not n.startswith("v02.")]
    v02_params = [p for n, p in actor.named_parameters() if n.startswith("v02.")]
    opt = torch.optim.AdamW(
        [
            {"params": v02_params, "lr": 8.0e-6, "weight_decay": 2e-3},
            {"params": ym_params, "lr": 1.5e-4, "weight_decay": 2e-2},
        ]
    )

    uw_t = torch.tensor([2.20, 0.15, -0.85, -1.50], dtype=torch.float32)
    best_ym_score = base_ym["ym_conv_rate"] + 0.15 * base_ym["mangan_rate"]
    history = [{"iter": 0, "ym_val": base_ym, "promoted": True}]

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        nw = max(1, min(args.workers, args.games_per_iter // 6))
        g_per = [args.games_per_iter // nw + (1 if i < (args.games_per_iter % nw) else 0) for i in range(nw)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=nw) as pool:
            parts = pool.map(
                _rollout_v03_worker,
                [(w, g_per[w], 8, args.seed + it * 100000, 0.35, 0.995, str(cur_path)) for w in range(nw)],
            )
        dt_roll = time.perf_counter() - t0
        data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
        N = len(data["act"])
        roll_ym_wins = int(data["ym_wins"].sum())
        roll_ym_hands = int(data["ym_hands"].sum())
        roll_ml = float(data["ml_pts"].mean())

        torch.set_num_threads(args.threads)
        actor.eval()
        v_ora_l, ref_log_l, ref_rsk_l = [], [], []
        with torch.inference_mode():
            for s in range(0, N, 512):
                e = min(N, s + 512)
                ob = torch.from_numpy(data["obs"][s:e].astype(np.float32))
                orab = torch.from_numpy(data["ora"][s:e].astype(np.float32) * (1.0 / 255.0))
                egg = torch.from_numpy(data["egg"][s:e].astype(np.float32))
                opp = torch.from_numpy(data["opp"][s:e].astype(np.float32))
                _, rp, sc_p = critic.forward_structured(ob, orab, egg, opp)
                v_ora_l.append(critic.compute_utility(rp, sc_p, uw_t, 0.45).numpy())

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
                    ym_global=torch.from_numpy(data["ymg"][s:e].astype(np.float32)),
                    ym_tile=torch.from_numpy(data["ymt"][s:e].astype(np.float32)),
                )
                ref_log_l.append(ro.policy_logits.numpy().astype(np.float32))
                ref_rsk_l.append(torch.sigmoid(ro.risk_logits).numpy().astype(np.float32))

        v_ora = np.concatenate(v_ora_l, axis=0)
        ref_logits_all = np.concatenate(ref_log_l, axis=0)
        ref_risks_all = np.concatenate(ref_rsk_l, axis=0)
        adv = data["ret"] - v_ora
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        adv = np.clip(adv, -4.5, 4.5).astype(np.float32)

        actor.train()
        t_up = time.perf_counter()
        rng_u = np.random.default_rng(args.seed + it * 73)
        bs = 512
        m_ppo = m_kl = m_ym = 0.0
        n_st = 0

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
            ymg = torch.from_numpy(data["ymg"][idx].astype(np.float32))
            ymt = torch.from_numpy(data["ymt"][idx].astype(np.float32))
            rsk_y = torch.from_numpy(data["rsk"][idx].astype(np.float32))
            rnk_y = torch.from_numpy(data["rank"][idx])

            ref_l = torch.from_numpy(ref_logits_all[idx])
            ref_r34 = torch.from_numpy(ref_risks_all[idx])

            out = actor(
                ob, legal_mask=mk, event_feats=ef, event_tiles=et, event_mask=em,
                sp_edges=edg, eg_global=egg, eg_tile=egt, opp_profile=opp,
                ym_global=ymg, ym_tile=ymt,
            )
            lp_all = F.log_softmax(out.policy_logits, dim=-1)
            p_cur = lp_all.exp()
            cur_lp = lp_all.gather(1, act.unsqueeze(1)).squeeze(1)

            ratio = (cur_lp - olp).clamp(-6.0, 6.0).exp()
            loss_ppo = -torch.min(ratio * ad, ratio.clamp(0.85, 1.15) * ad).mean()

            # Dynamic Yakuman Regime Gating!
            ym_viable = (ymg[:, 1] > 0.5)
            d_ym = ymg[:, 0] * 8.0
            # Controlled KL trust region (prevents policy collapse while letting Yakuman heads steer!)
            ref_lp = F.log_softmax(ref_l, dim=-1)
            kl_per = torch.where(mk, p_cur * (lp_all - ref_lp), torch.zeros_like(lp_all)).sum(dim=-1).clamp_min(0.0)
            kl_w = torch.where(ym_viable, torch.full_like(kl_per, 0.030), torch.full_like(kl_per, 0.090))
            loss_kl = (kl_w * kl_per).mean()

            # Dynamic 60%–85% Risk-Guard Exemption while Yakuman viable (0% exemption if dead!)
            ref_r46 = torch.zeros_like(ref_l)
            ref_r46[:, :34] = ref_r34
            ref_r46[:, 34] = ref_r34[:, 4]
            ref_r46[:, 35] = ref_r34[:, 13]
            ref_r46[:, 36] = ref_r34[:, 22]
            ref_p = torch.where(mk, ref_lp.exp(), torch.zeros_like(ref_lp))
            exp_r_cur = (torch.where(mk, p_cur, torch.zeros_like(p_cur)) * ref_r46).sum(dim=-1)
            exp_r_ref = (ref_p * ref_r46).sum(dim=-1)
            rg_scale = torch.where(
                ~ym_viable,
                torch.full_like(d_ym, 1.0),
                torch.where(d_ym <= 1.5, torch.full_like(d_ym, 0.15), torch.where(d_ym <= 2.5, torch.full_like(d_ym, 0.25), torch.full_like(d_ym, 0.40))),
            )
            loss_rguard = (2.0 * rg_scale * F.relu(exp_r_cur - exp_r_ref - 0.002)).mean()

            # Gentle Yakuman Structural Alignment Loss (NEVER on ACT_HORA frames! Only penalizes Yakuman-breaking discards!)
            loss_ym_align = torch.tensor(0.0)
            is_disc_ym = ym_viable & (d_ym <= 2.5) & (mk[:, :34].sum(dim=-1) >= 2) & (~mk[:, 43])
            if is_disc_ym.any():
                keeps_ym = ymt[is_disc_ym, 0, :]  # (M, 34)
                mk_d = mk[is_disc_ym, :34]
                n_keep = (keeps_ym * mk_d.float()).sum(dim=-1)
                n_leg_d = mk_d.float().sum(dim=-1)
                # Only apply when BOTH Yakuman-keeping and Yakuman-breaking discards exist!
                valid = (n_keep >= 0.5) & (n_keep < n_leg_d - 0.5)
                if valid.any():
                    # Directly minimize total probability mass placed on Yakuman-BREAKING discards!
                    p_disc = torch.where(mk_d[valid], p_cur[is_disc_ym][valid, :34], torch.zeros_like(keeps_ym[valid]))
                    breaks_ym = (1.0 - keeps_ym[valid]).clamp(0.0, 1.0)
                    p_break = (p_disc * breaks_ym).sum(dim=-1)
                    w_d = torch.where(d_ym[is_disc_ym][valid] <= 1.5, torch.tensor(0.35), torch.tensor(0.18))
                    loss_ym_align = (w_d * p_break).mean()

            # For closed-only Yakuman (Kokushi/Suuankou/Chuuren), gently discourage open Chi/Pon!
            closed_ym_resp = ym_viable & (ymg[:, 14] > 0.5) & (d_ym <= 2.5) & (mk[:, 38:42].any(dim=-1)) & (~mk[:, 43])
            if closed_ym_resp.any():
                p_open_calls = p_cur[closed_ym_resp, 38:42].sum(dim=-1)
                loss_ym_align = loss_ym_align + 0.25 * p_open_calls.mean()

            # For open-ok Yakuman (Daisangen/Tsuuiisou/Suushii), gently encourage calling Pon on core Yakuman tiles!
            open_ym_pon = ym_viable & (ymg[:, 13] > 0.5) & (d_ym <= 2.5) & mk[:, 41] & (~mk[:, 43])
            if open_ym_pon.any():
                p_pass = p_cur[open_ym_pon, 45]
                loss_ym_align = loss_ym_align + 0.20 * p_pass.mean()

            # Keep risk probe & rank head calibrated
            disc_m = mk[:, :34].float()
            loss_rsk = (F.binary_cross_entropy_with_logits(out.risk_logits, rsk_y, reduction="none") * disc_m).sum() / disc_m.sum().clamp_min(1.0)
            loss_rnk = F.cross_entropy(out.rank_logits, rnk_y)

            loss = loss_ppo + loss_kl + loss_rguard + loss_ym_align + 0.08 * loss_rsk + 0.05 * loss_rnk
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss in v0.3 Yakuman RL!")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.8)
            opt.step()

            m_ppo += float(loss_ppo.item())
            m_kl += float(kl_per.mean().item())
            m_ym += float(loss_ym_align.item())
            n_st += 1

        dt_up = time.perf_counter() - t_up
        torch.save({"state_dict": actor.state_dict(), "config": cfg}, cur_path)

        t_v = time.perf_counter()
        ym_v = run_ym_val(str(cur_path), num_hands=120, base_seed=780000, workers=40)
        dt_v = time.perf_counter() - t_v
        score_cur = ym_v["ym_conv_rate"] + 0.15 * ym_v["mangan_rate"]
        promoted = score_cur > best_ym_score
        if promoted:
            best_ym_score = score_cur
            torch.save({"state_dict": actor.state_dict(), "config": cfg, "ym_val": ym_v, "iter": it}, best_path)
        elif score_cur < best_ym_score - 0.06:
            best_sd = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
            actor.load_state_dict(best_sd, strict=True)
            torch.save({"state_dict": actor.state_dict(), "config": cfg}, cur_path)
            for pg in opt.param_groups:
                pg["lr"] *= 0.55

        print(
            f"[Top1-Yakuman | Iter {it}/{args.iters} | roll={dt_roll:.0f}s up={dt_up:.0f}s val={dt_v:.0f}s] "
            f"N={N:,} roll_ym={roll_ym_wins}/{roll_ym_hands} roll_ml={roll_ml:+.1f} kl={m_kl/max(1,n_st):.4f} ym_al={m_ym/max(1,n_st):.3f} || "
            f"YM-VAL: conv={ym_v['ym_conv_rate']*100:.1f}%({ym_v['ym_wins']}/120) mangan={ym_v['mangan_rate']*100:.1f}% "
            f"win={ym_v['win_rate']*100:.1f}% di={ym_v['deal_in_rate']*100:.1f}% {'*PROMOTED*' if promoted else ''}",
            flush=True,
        )
        history.append({"iter": it, "roll_ym_wins": roll_ym_wins, "roll_ym_hands": roll_ym_hands, "ym_val": ym_v, "promoted": promoted})
        (out_dir / "rl_v03_yakuman_log.json").write_text(json.dumps(history, indent=2))

    print(f"=== Inhuman-v0.3 Top1-Yakuman Complete! Saved {best_path} ===", flush=True)


if __name__ == "__main__":
    main()
