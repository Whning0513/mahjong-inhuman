"""88-Worker Pure-CPU Producer for 1.5M-2.0M True Mortal v4 Q-Distillation Frames (v3).

Strictly pure CPU: forces CUDA_VISIBLE_DEVICES="" and 1 thread/worker.
Table mix:
  - 70% pure peak-strength 4x True Mortal v4 (T=0.05) -> maximum defense/betaori density
  - 30% stress-mix 3x True Mortal v4 (T=0.05) + 1x RuleGreedy / Mortal(T=0.30) perturbation

Saves compact shards containing:
  - obs (216, 34) float16  [lossless strictly S3-equivariant v3 observation]
  - sp_edges (6, 34, 34) uint8  [quantized 0..255 -> /255.0, exact 34x34 dynamic SP edges]
  - event_feats (64, 16) float16, event_tiles (64,) uint8, event_mask (64,) bool
  - legal_mask (46,) bool, mortal_q (46,) float16, mortal_v float32, mortal_rank_logits (4,) float16
  - mortal_top1 int64, q_spread float32 (max_q - 2nd_best_q & Q-range for decision-critical weighting!)
  - deal_in_risk (34,) uint8, deal_in_pts (34,) float16, opp_tenpai (3,) uint8, opp_hand (3, 34) uint8
  - final_rank int64, rank_utility float32, game_id int64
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


def _v3_worker(args: tuple[int, int, int, int, int, str]) -> str:
    wid, start_gid, num_games, max_kyoku, base_seed, out_dir_str = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher, encode_mortal_v4_obs
    from env.obs_encoder import encode_events, encode_observation_v3_and_edges, encode_oracle_and_labels
    from env.riichi_env import RANK_UTILITY_UMA, RiichiMahjongEnv, RuleShantenBot

    teacher = MortalV4Teacher(
        ckpt_path=MORTAL_V4_CKPT_DEFAULT,
        use_bf16=False,
        use_jit=True,
        temperature=0.0,
    )
    rng = np.random.default_rng(base_seed + wid * 7919)

    obs_l: list[np.ndarray] = []
    edg_l: list[np.ndarray] = []
    mask_l: list[np.ndarray] = []
    q_l: list[np.ndarray] = []
    v_l: list[float] = []
    rlog_l: list[np.ndarray] = []
    top1_l: list[int] = []
    qsp_l: list[float] = []
    ef_l: list[np.ndarray] = []
    et_l: list[np.ndarray] = []
    em_l: list[np.ndarray] = []
    risk_l: list[np.ndarray] = []
    rpts_l: list[np.ndarray] = []
    oten_l: list[np.ndarray] = []
    ohand_l: list[np.ndarray] = []
    rank_l: list[int] = []
    util_l: list[float] = []
    gid_l: list[int] = []

    vec_n = min(16, num_games)
    games_started = 0

    while games_started < num_games:
        cur_b = min(vec_n, num_games - games_started)
        envs = []
        gids = []
        # seat_types: 0=Mortal(T=0.05), 1=Mortal(T=0.30 explore), 2=RuleGreedy
        seat_types: list[list[int]] = []
        rule_bots: list[RuleShantenBot] = []
        active_a, active_m = [], []
        ep_recs: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(cur_b)]

        for i in range(cur_b):
            gid = start_gid + games_started + i
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=base_seed + gid * 41)
            a0, m0 = env.reset()
            envs.append(env)
            gids.append(gid)
            # 70% pure 4x True Mortal v4, 30% 3x Mortal + 1x perturbation
            if (gid % 10) < 7:
                st = [0, 0, 0, 0]
            else:
                st = [0, 0, 0, 0]
                pert = int(rng.integers(4))
                st[pert] = 2 if (gid % 2 == 0) else 1
            seat_types.append(st)
            rule_bots.append(RuleShantenBot(defense=False, noise_std=0.12, seed=base_seed + gid * 13))
            active_a.append(a0)
            active_m.append(m0)
        games_started += cur_b

        alive = [True] * cur_b
        while any(alive):
            mortal_idxs = []
            rule_idxs = []
            for i in range(cur_b):
                if not alive[i]:
                    continue
                if seat_types[i][active_a[i]] == 2:
                    rule_idxs.append(i)
                else:
                    mortal_idxs.append(i)

            chosen: dict[int, int] = {}
            for i in rule_idxs:
                chosen[i] = rule_bots[i].act(envs[i], active_a[i], active_m[i])

            if mortal_idxs:
                m_obs_b, m_mk_b = [], []
                for i in mortal_idxs:
                    o1012, mk = encode_mortal_v4_obs(envs[i], active_a[i], active_m[i])
                    m_obs_b.append(o1012)
                    m_mk_b.append(mk)
                q_b, v_b, rlog_b = teacher.forward_q_and_v(
                    np.stack(m_obs_b, axis=0), np.stack(m_mk_b, axis=0)
                )

                for loc, i in enumerate(mortal_idxs):
                    s = active_a[i]
                    mk = m_mk_b[loc]
                    qv = q_b[loc]
                    stype = seat_types[i][s]
                    temp = 0.05 if stype == 0 else 0.30
                    legal_ids = np.flatnonzero(mk)
                    sub_q_raw = qv[legal_ids]
                    top1_local = int(np.argmax(sub_q_raw))
                    top1 = int(legal_ids[top1_local])

                    if len(legal_ids) == 1:
                        act = top1
                    else:
                        sq = sub_q_raw / temp
                        sq = sq - np.max(sq)
                        probs = np.exp(sq)
                        probs = probs / max(probs.sum(), 1e-12)
                        act = int(rng.choice(legal_ids, p=probs))
                    chosen[i] = act

                    # Record every non-trivial Mortal v4 decision (even on explore seats: teacher Q is still true Mortal!)
                    if len(legal_ids) > 1:
                        obs216, sp_edges = encode_observation_v3_and_edges(envs[i], s, mk)
                        ef, et, em = encode_events(envs[i], s)
                        ora = encode_oracle_and_labels(envs[i], s)
                        q_clean = np.where(mk, np.clip(qv, -30.0, 30.0), 0.0).astype(np.float16)
                        q_spread = float(np.max(sub_q_raw) - np.min(sub_q_raw))
                        ep_recs[i].append(
                            (
                                s,
                                {
                                    "obs": obs216.astype(np.float16),
                                    "sp_edges": np.clip(np.rint(sp_edges * 255.0), 0, 255).astype(np.uint8),
                                    "legal_mask": mk.astype(bool),
                                    "mortal_q": q_clean,
                                    "mortal_v": float(v_b[loc]),
                                    "mortal_rank_logits": np.clip(rlog_b[loc], -20.0, 20.0).astype(np.float16),
                                    "mortal_top1": top1,
                                    "q_spread": min(q_spread, 15.0),
                                    "event_feats": ef.astype(np.float16),
                                    "event_tiles": et.astype(np.uint8),
                                    "event_mask": em.astype(bool),
                                    "deal_in_risk": (ora["deal_in_risk"] > 0.5).astype(np.uint8),
                                    "deal_in_pts": ora["deal_in_pts"].astype(np.float16),
                                    "opp_tenpai": (ora["opp_tenpai"] > 0.5).astype(np.uint8),
                                    "opp_hand": np.clip(np.rint(ora["opp_hand"] * 255.0), 0, 255).astype(np.uint8),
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
                        obs_l.append(rec["obs"])
                        edg_l.append(rec["sp_edges"])
                        mask_l.append(rec["legal_mask"])
                        q_l.append(rec["mortal_q"])
                        v_l.append(rec["mortal_v"])
                        rlog_l.append(rec["mortal_rank_logits"])
                        top1_l.append(rec["mortal_top1"])
                        qsp_l.append(rec["q_spread"])
                        ef_l.append(rec["event_feats"])
                        et_l.append(rec["event_tiles"])
                        em_l.append(rec["event_mask"])
                        risk_l.append(rec["deal_in_risk"])
                        rpts_l.append(rec["deal_in_pts"])
                        oten_l.append(rec["opp_tenpai"])
                        ohand_l.append(rec["opp_hand"])
                        rank_l.append(int(ranks[s]))
                        util_l.append(float(utils[s]))
                        gid_l.append(gid)
                else:
                    active_a[i] = nxt_a
                    active_m[i] = nxt_m

    shard_path = Path(out_dir_str) / f"shard_{wid:03d}.npz"
    np.savez_compressed(
        shard_path,
        obs=np.stack(obs_l, axis=0),
        sp_edges=np.stack(edg_l, axis=0),
        legal_mask=np.stack(mask_l, axis=0),
        mortal_q=np.stack(q_l, axis=0),
        mortal_v=np.asarray(v_l, dtype=np.float32),
        mortal_rank_logits=np.stack(rlog_l, axis=0),
        mortal_top1=np.asarray(top1_l, dtype=np.int64),
        q_spread=np.asarray(qsp_l, dtype=np.float32),
        event_feats=np.stack(ef_l, axis=0),
        event_tiles=np.stack(et_l, axis=0),
        event_mask=np.stack(em_l, axis=0),
        deal_in_risk=np.stack(risk_l, axis=0),
        deal_in_pts=np.stack(rpts_l, axis=0),
        opp_tenpai=np.stack(oten_l, axis=0),
        opp_hand=np.stack(ohand_l, axis=0),
        final_rank=np.asarray(rank_l, dtype=np.int64),
        rank_utility=np.asarray(util_l, dtype=np.float32),
        game_id=np.asarray(gid_l, dtype=np.int64),
    )
    return f"{shard_path}:{len(top1_l)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-games", type=int, default=2200)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--workers", type=int, default=88)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/mortal_distill_v3_1p6m")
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

    print(
        f"Launching {nw} pure-CPU single-thread workers to produce {args.num_games} Hanchan games "
        f"(70% 4x True Mortal v4, 30% stress mix) -> {out_dir}"
    )
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        results = pool.map(_v3_worker, tasks)
    dt = time.perf_counter() - t0
    total_frames = sum(int(r.split(":")[-1]) for r in results)
    print(
        f"Done! Produced {total_frames:,} v3 Q-distillation frames across {len(results)} shards "
        f"in {dt:.1f}s ({total_frames/dt:.0f} frames/s)."
    )


if __name__ == "__main__":
    main()
