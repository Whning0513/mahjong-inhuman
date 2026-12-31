"""Multi-process Pure-CPU Offline Q-Distillation Trajectory Producer from true Mortal v4.

Strictly pure CPU: forces CUDA_VISIBLE_DEVICES="" and single-thread per worker
(OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, torch.set_num_threads(1))
so N=64..96 workers scale linearly with zero OpenMP/MKL thread contention.

Each worker runs M vectorized RiichiMahjongEnv tables in parallel, batching all true
Mortal v4 (1012x34) forward passes to collect high-level 46-dim Q-vectors + auxiliary
Oracle risk/tenpai/hand labels + dual-axis event streams + compact S3-equivariant obs144.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _distill_worker(args: tuple[int, int, int, int, int, str]) -> str:
    wid, start_gid, num_games, max_kyoku, base_seed, out_dir_str = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    import torch
    torch.set_num_threads(1)

    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher, encode_mortal_v4_obs
    from env.obs_encoder import encode_events, encode_observation_v2, encode_oracle_and_labels
    from env.riichi_env import RANK_UTILITY_UMA, RiichiMahjongEnv, RuleShantenBot

    teacher = MortalV4Teacher(
        ckpt_path=MORTAL_V4_CKPT_DEFAULT,
        use_bf16=False,
        use_jit=True,
        temperature=0.0,
    )
    rng = np.random.default_rng(base_seed + wid * 7919)

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    v_list: list[float] = []
    rlog_list: list[np.ndarray] = []
    top1_list: list[int] = []
    ef_list: list[np.ndarray] = []
    et_list: list[np.ndarray] = []
    em_list: list[np.ndarray] = []
    risk_list: list[np.ndarray] = []
    rpts_list: list[np.ndarray] = []
    oten_list: list[np.ndarray] = []
    ohand_list: list[np.ndarray] = []
    rank_list: list[int] = []
    util_list: list[float] = []
    gid_list: list[int] = []

    vec_n = min(16, num_games)
    games_started = 0

    while games_started < num_games:
        cur_b = min(vec_n, num_games - games_started)
        envs = []
        gids = []
        # Seat types per table: 0=Mortal(T=0.05), 1=Mortal(T=0.22 explore), 2=RuleBot(perturbation)
        seat_types: list[list[int]] = []
        rule_bots: list[RuleShantenBot] = []
        active_actors = []
        active_masks = []
        ep_recs: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(cur_b)]

        for i in range(cur_b):
            gid = start_gid + games_started + i
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=base_seed + gid * 37)
            a0, m0 = env.reset()
            envs.append(env)
            gids.append(gid)
            # Diverse table: 3x Mortal v4 + 1x exploration/rule perturbation (random seat)
            st = [0, 0, 0, 0]
            pert_seat = int(rng.integers(4))
            st[pert_seat] = 2 if (gid % 2 == 0) else 1
            seat_types.append(st)
            rule_bots.append(RuleShantenBot(defense=(gid % 4 != 0), noise_std=0.18, seed=base_seed + gid * 13))
            active_actors.append(a0)
            active_masks.append(m0)
        games_started += cur_b

        alive = [True] * cur_b
        while any(alive):
            mortal_idxs = []
            rule_idxs = []
            for i in range(cur_b):
                if not alive[i]:
                    continue
                s = active_actors[i]
                if seat_types[i][s] == 2:
                    rule_idxs.append(i)
                else:
                    mortal_idxs.append(i)

            chosen: dict[int, int] = {}
            # 1. Rule perturbation seats
            for i in rule_idxs:
                chosen[i] = rule_bots[i].act(envs[i], active_actors[i], active_masks[i])

            # 2. Batched true Mortal v4 forward pass
            if mortal_idxs:
                m_obs_b = []
                m_mask_b = []
                for i in mortal_idxs:
                    o1012, mk = encode_mortal_v4_obs(envs[i], active_actors[i], active_masks[i])
                    m_obs_b.append(o1012)
                    m_mask_b.append(mk)
                q_b, v_b, rlog_b = teacher.forward_q_and_v(
                    np.stack(m_obs_b, axis=0), np.stack(m_mask_b, axis=0)
                )

                for loc, i in enumerate(mortal_idxs):
                    s = active_actors[i]
                    mk = m_mask_b[loc]
                    qv = q_b[loc]
                    stype = seat_types[i][s]
                    # Sample action from Mortal Q with small temperature (T=0.05 main, T=0.22 explore)
                    temp = 0.05 if stype == 0 else 0.22
                    legal_ids = np.flatnonzero(mk)
                    top1 = int(legal_ids[np.argmax(qv[legal_ids])])
                    if len(legal_ids) == 1:
                        act = top1
                    else:
                        sub_q = qv[legal_ids] / temp
                        sub_q = sub_q - np.max(sub_q)
                        probs = np.exp(sub_q)
                        probs = probs / max(probs.sum(), 1e-12)
                        act = int(rng.choice(legal_ids, p=probs))
                    chosen[i] = act

                    # Record non-trivial Mortal v4 decisions for Group-Equivariant Q-Distillation!
                    if len(legal_ids) > 1:
                        obs144 = encode_observation_v2(envs[i], s, mk)
                        ef, et, em = encode_events(envs[i], s)
                        ora = encode_oracle_and_labels(envs[i], s)
                        # Store clean finite Q (0.0 on illegal actions; legal Q exact)
                        q_clean = np.where(mk, np.clip(qv, -30.0, 30.0), 0.0).astype(np.float16)
                        ep_recs[i].append(
                            (
                                s,
                                {
                                    "obs": obs144.astype(np.float16),
                                    "legal_mask": mk.astype(bool),
                                    "mortal_q": q_clean,
                                    "mortal_v": float(v_b[loc]),
                                    "mortal_rank_logits": np.clip(rlog_b[loc], -20.0, 20.0).astype(np.float16),
                                    "mortal_top1": top1,
                                    "event_feats": ef.astype(np.float16),
                                    "event_tiles": et.astype(np.uint8),
                                    "event_mask": em.astype(bool),
                                    "deal_in_risk": ora["deal_in_risk"].astype(np.float16),
                                    "deal_in_pts": ora["deal_in_pts"].astype(np.float16),
                                    "opp_tenpai": ora["opp_tenpai"].astype(np.float16),
                                    "opp_hand": ora["opp_hand"].astype(np.float16),
                                },
                            )
                        )

            for i, act in chosen.items():
                nxt_a, nxt_m, done, _info = envs[i].step(act)
                if done:
                    alive[i] = False
                    ranks = envs[i].final_ranks()
                    utils = RANK_UTILITY_UMA[ranks]
                    gid = gids[i]
                    for s, rec in ep_recs[i]:
                        obs_list.append(rec["obs"])
                        mask_list.append(rec["legal_mask"])
                        q_list.append(rec["mortal_q"])
                        v_list.append(rec["mortal_v"])
                        rlog_list.append(rec["mortal_rank_logits"])
                        top1_list.append(rec["mortal_top1"])
                        ef_list.append(rec["event_feats"])
                        et_list.append(rec["event_tiles"])
                        em_list.append(rec["event_mask"])
                        risk_list.append(rec["deal_in_risk"])
                        rpts_list.append(rec["deal_in_pts"])
                        oten_list.append(rec["opp_tenpai"])
                        ohand_list.append(rec["opp_hand"])
                        rank_list.append(int(ranks[s]))
                        util_list.append(float(utils[s]))
                        gid_list.append(gid)
                else:
                    active_actors[i] = nxt_a
                    active_masks[i] = nxt_m

    shard_path = Path(out_dir_str) / f"shard_{wid:03d}.npz"
    np.savez(
        shard_path,
        obs=np.stack(obs_list, axis=0),
        legal_mask=np.stack(mask_list, axis=0),
        mortal_q=np.stack(q_list, axis=0),
        mortal_v=np.asarray(v_list, dtype=np.float32),
        mortal_rank_logits=np.stack(rlog_list, axis=0),
        mortal_top1=np.asarray(top1_list, dtype=np.int64),
        event_feats=np.stack(ef_list, axis=0),
        event_tiles=np.stack(et_list, axis=0),
        event_mask=np.stack(em_list, axis=0),
        deal_in_risk=np.stack(risk_list, axis=0),
        deal_in_pts=np.stack(rpts_list, axis=0),
        opp_tenpai=np.stack(oten_list, axis=0),
        opp_hand=np.stack(ohand_list, axis=0),
        final_rank=np.asarray(rank_list, dtype=np.int64),
        rank_utility=np.asarray(util_list, dtype=np.float32),
        game_id=np.asarray(gid_list, dtype=np.int64),
    )
    return f"{shard_path}:{len(top1_list)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-games", type=int, default=320)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/mortal_distill_data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nw = max(1, min(args.workers, args.num_games))

    per = args.num_games // nw
    rem = args.num_games % nw
    tasks = []
    cur = 0
    for w in range(nw):
        cnt = per + (1 if w < rem else 0)
        tasks.append((w, cur, cnt, args.max_kyoku, args.seed, str(out_dir)))
        cur += cnt

    print(f"Launching {nw} pure-CPU workers (1 thread/worker) to produce {args.num_games} Hanchan games from true Mortal v4...")
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        results = pool.map(_distill_worker, tasks)
    dt = time.perf_counter() - t0
    total_frames = sum(int(r.split(":")[-1]) for r in results)
    print(f"Done! Produced {total_frames:,} Mortal v4 Q-distillation frames across {len(results)} shards in {dt:.1f}s ({total_frames/dt:.0f} frames/s).")


if __name__ == "__main__":
    main()
