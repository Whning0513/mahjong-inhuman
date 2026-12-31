"""V5 Module 3: 400-Hanchan Simultaneous 4-Seat Pareto Clash Arena.

Table: [V5-Ultra-Avoid4, V5-Ultra-Top1, True Mortal v4, HumanStyle-T0.35]
Runs 100 independent wall seeds x 4 seat rotations (= 400 full Hanchan games, 100% pure CPU)
and records EVERY player's exact paired-seed Majsoul Avoid-4 PT, M-League Top-1 PT,
Tenhou High-Dan / Houou PT, and complete tactical fingerprint!
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.riichi_env import TENHOU_HOUOU_PT
from eval.arena_mp import MAJSOUL_HIGH_UMA, MLEAGUE_UMA, TENHOU_9DAN_PT, _build_agent_from_spec


def _pareto_worker(args: tuple[int, list[int], int, int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    wid, seed_ids, max_kyoku, base_seed, agent_specs = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from env.obs_encoder import ACT_CHI_HIGH, ACT_CHI_LOW, ACT_CHI_MID, ACT_HORA, ACT_KAN, ACT_PASS, ACT_PON, ACT_REACH
    from env.riichi_env import RiichiMahjongEnv
    from eval.arena import generate_fixed_walls

    policies = []
    for sp in agent_specs:
        sp_loc = dict(sp)
        if sp_loc.get("kind") == "art_v5_bounded_regret":
            cfg_loc = dict(sp_loc["cfg"])
            cfg_loc["seed"] = int(cfg_loc.get("seed", 100)) + wid * 7919
            sp_loc["cfg"] = cfg_loc
        policies.append(_build_agent_from_spec(sp_loc))
    out_recs = []
    chunk_seeds = 4
    for s_off in range(0, len(seed_ids), chunk_seeds):
        cur_seeds = seed_ids[s_off : s_off + chunk_seeds]
        jobs = [(w, rot) for w in cur_seeds for rot in range(4)]
        walls_map = {w: generate_fixed_walls(base_seed + w * 97, num_kyoku=max_kyoku + 10) for w in cur_seeds}

        envs, seat_to_pidx, active_a, active_m = [], [], [], []
        # Per-job stats for ALL 4 agents (pidx = 0..3)
        stats = [
            {
                "seed": w,
                "rot": rot,
                "kyokus": 0,
                "p": [
                    {
                        "wins": 0, "win_pts": 0.0, "deal_ins": 0, "riichis": 0, "calls": 0,
                        "al_mino": 0, "al_start_rank": -1, "al_rev": 0, "al_g": 0,
                    }
                    for _ in range(4)
                ],
            }
            for w, rot in jobs
        ]
        for w, rot in jobs:
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=base_seed + w * 1009 + rot)
            a0, m0 = env.reset(fixed_walls=walls_map[w])
            envs.append(env)
            mapping = [0, 0, 0, 0]
            for off in range(4):
                mapping[(rot + off) % 4] = off
            seat_to_pidx.append(mapping)
            active_a.append(a0)
            active_m.append(m0)

        alive = [True] * len(jobs)
        while any(alive):
            groups: dict[int, list[int]] = {}
            for i in range(len(jobs)):
                if alive[i]:
                    pidx = seat_to_pidx[i][active_a[i]]
                    groups.setdefault(pidx, []).append(i)

            chosen: dict[int, int] = {}
            for pidx, idxs in groups.items():
                acts = policies[pidx].act_batch([envs[i] for i in idxs], [active_a[i] for i in idxs], [active_m[i] for i in idxs])
                for i, a in zip(idxs, acts):
                    chosen[i] = a

            for i, a in chosen.items():
                seat = active_a[i]
                pidx = seat_to_pidx[i][seat]
                ps = stats[i]["p"][pidx]
                if envs[i].kyoku_index >= max_kyoku - 1 and ps["al_start_rank"] < 0:
                    ps["al_start_rank"] = int(envs[i].final_ranks()[seat])
                    ps["al_g"] = 1
                if a == ACT_REACH:
                    ps["riichis"] += 1
                elif a in (ACT_PON, ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH, ACT_KAN):
                    ps["calls"] += 1
                elif a == ACT_PASS and active_m[i][ACT_HORA] and envs[i].kyoku_index >= max_kyoku - 1:
                    ps["al_mino"] += 1

                na, nm, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    stats[i]["kyokus"] += 1
                    out = info.get("outcome", {})
                    w_s = out.get("winner", -1)
                    l_s = out.get("loser", -1)
                    if w_s >= 0:
                        wp = seat_to_pidx[i][w_s]
                        stats[i]["p"][wp]["wins"] += 1
                        stats[i]["p"][wp]["win_pts"] += float(out.get("deltas", [0, 0, 0, 0])[w_s])
                    if l_s >= 0:
                        lp = seat_to_pidx[i][l_s]
                        stats[i]["p"][lp]["deal_ins"] += 1

                if done:
                    alive[i] = False
                    for pol_k in policies:
                        if hasattr(pol_k, "reset_episode"):
                            pol_k.reset_episode(id(envs[i]))
                    ranks = envs[i].final_ranks()
                    for seat_k in range(4):
                        pk = seat_to_pidx[i][seat_k]
                        rk = int(ranks[seat_k])
                        sc = float(envs[i].players[seat_k].score)
                        psk = stats[i]["p"][pk]
                        if psk["al_start_rank"] > rk >= 0:
                            psk["al_rev"] = 1
                        psk["rank"] = rk
                        psk["score"] = sc
                        psk["ms_pt"] = float(MAJSOUL_HIGH_UMA[rk]) + (sc - 25000.0) / 1000.0
                        psk["ml_pt"] = float(MLEAGUE_UMA[rk]) + (sc - 25000.0) / 1000.0
                        psk["t9_pt"] = float(TENHOU_9DAN_PT[rk])
                        psk["houou_pt"] = float(TENHOU_HOUOU_PT[rk])
                else:
                    active_a[i] = na
                    active_m[i] = nm
        out_recs.extend(stats)
    return out_recs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--avoid4-ckpt", type=str, required=True)
    parser.add_argument("--top1-ckpt", type=str, required=True)
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=770000)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--bounded-regret-json", type=str, default="", help="Optional JSON dict of BoundedRegretConfig kwargs applied to both V5-Ultra-Avoid4 (pure A4) and V5-Ultra-Top1 (pure T1) for collision-alleviation re-test.")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    if args.bounded_regret_json:
        br_kw = json.loads(args.bounded_regret_json)
        cfg_a4 = dict(br_kw, name="V5-Ultra-Avoid4", avoid4_ckpt=args.avoid4_ckpt, top1_ckpt=args.top1_ckpt, alpha_min=1.0, alpha_max=1.0, seed=int(br_kw.get("seed", 77001)))
        cfg_t1 = dict(br_kw, name="V5-Ultra-Top1", avoid4_ckpt=args.top1_ckpt, top1_ckpt=args.top1_ckpt, alpha_min=1.0, alpha_max=1.0, seed=int(br_kw.get("seed", 77001)) + 99991)
        agent_specs = [
            {"kind": "art_v5_bounded_regret", "cfg": cfg_a4, "name": "V5-Ultra-Avoid4"},
            {"kind": "art_v5_bounded_regret", "cfg": cfg_t1, "name": "V5-Ultra-Top1"},
            {"kind": "mortal_v4", "name": "True-Mortal-v4", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "HumanStyle-T0.35", "temperature": 0.35},
        ]
    else:
        agent_specs = [
            {"kind": "art_v5_endgame", "ckpt": args.avoid4_ckpt, "name": "V5-Ultra-Avoid4", "temperature": 0.0},
            {"kind": "art_v5_endgame", "ckpt": args.top1_ckpt, "name": "V5-Ultra-Top1", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "True-Mortal-v4", "temperature": 0.0},
            {"kind": "mortal_v4", "name": "HumanStyle-T0.35", "temperature": 0.35},
        ]

    nw = max(1, min(args.workers, args.num_seeds))
    chunks = [[] for _ in range(nw)]
    for s in range(args.num_seeds):
        chunks[s % nw].append(s)

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        parts = pool.map(_pareto_worker, [(w, chunks[w], args.max_kyoku, args.base_seed, agent_specs) for w in range(nw)])
    recs = [r for part in parts for r in part]
    dt = time.perf_counter() - t0

    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in recs:
        by_seed.setdefault(r["seed"], []).append(r)

    def stat(arr):
        a = np.asarray(arr, dtype=np.float64)
        mu = float(a.mean())
        se = float(a.std(ddof=1) / math.sqrt(len(a)))
        return {"mean": round(mu, 4), "se": round(se, 4), "ci95": [round(mu - 1.96*se, 4), round(mu + 1.96*se, 4)]}

    players_out = {}
    raw_ms, raw_ml, raw_rk = {}, {}, {}
    for pidx, sp in enumerate(agent_specs):
        nm = sp["name"]
        s_rk, s_ms, s_ml, s_t9, s_ho = [], [], [], [], []
        rc = [0, 0, 0, 0]
        tk = tw = td = tr = tc = tm = trev = talg = 0
        twp = 0.0
        for w, grp in sorted(by_seed.items()):
            assert len(grp) == 4
            s_rk.append(float(np.mean([g["p"][pidx]["rank"] + 1.0 for g in grp])))
            s_ms.append(float(np.mean([g["p"][pidx]["ms_pt"] for g in grp])))
            s_ml.append(float(np.mean([g["p"][pidx]["ml_pt"] for g in grp])))
            s_t9.append(float(np.mean([g["p"][pidx]["t9_pt"] for g in grp])))
            s_ho.append(float(np.mean([g["p"][pidx]["houou_pt"] for g in grp])))
            for g in grp:
                pg = g["p"][pidx]
                rc[pg["rank"]] += 1
                tk += g["kyokus"]
                tw += pg["wins"]
                twp += pg["win_pts"]
                td += pg["deal_ins"]
                tr += pg["riichis"]
                tc += pg["calls"]
                tm += pg["al_mino"]
                trev += pg["al_rev"]
                talg += pg["al_g"]
        n_g = len(recs)
        rates = [round(c / n_g, 4) for c in rc]
        raw_ms[nm] = np.array(s_ms)
        raw_ml[nm] = np.array(s_ml)
        raw_rk[nm] = np.array(s_rk)
        players_out[nm] = {
            "avg_rank": stat(s_rk),
            "majsoul_pt": stat(s_ms),
            "mleague_pt": stat(s_ml),
            "tenhou9_pt": stat(s_t9),
            "houou_pt": stat(s_ho),
            "rank_rates": rates,
            "top2_rate": round(rates[0] + rates[1], 4),
            "win_rate": round(tw / max(1, tk), 4),
            "avg_win_pts": round(twp / max(1, tw), 1),
            "deal_in_rate": round(td / max(1, tk), 4),
            "riichi_rate": round(tr / max(1, tk), 4),
            "call_rate": round(tc / max(1, tk), 4),
            "all_last_minogashi": int(tm),
            "all_last_reversal_rate": round(trev / max(1, talg), 4),
        }

    # Exact paired diffs: Avoid4 vs Top1 on BOTH Majsoul Avoid-4 PT & M-League Top-1 PT!
    paired_a4_vs_t1 = {
        "majsoul_pt_avoid4_minus_top1": stat(raw_ms["V5-Ultra-Avoid4"] - raw_ms["V5-Ultra-Top1"]),
        "mleague_pt_top1_minus_avoid4": stat(raw_ml["V5-Ultra-Top1"] - raw_ml["V5-Ultra-Avoid4"]),
        "majsoul_pt_avoid4_minus_mortal": stat(raw_ms["V5-Ultra-Avoid4"] - raw_ms["True-Mortal-v4"]),
        "mleague_pt_top1_minus_mortal": stat(raw_ml["V5-Ultra-Top1"] - raw_ml["True-Mortal-v4"]),
    }

    res = {"total_games": len(recs), "elapsed_sec": round(dt, 1), "players": players_out, "paired_diffs": paired_a4_vs_t1}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"=== 400-Hanchan Pareto Clash Arena Complete ({dt:.1f}s) ===", flush=True)
    for nm, p in players_out.items():
        print(
            f"  {nm:18s} | rank={p['avg_rank']['mean']:.3f}±{p['avg_rank']['se']:.3f} | "
            f"1st={p['rank_rates'][0]*100:.1f}% 2nd+={p['top2_rate']*100:.1f}% 4th={p['rank_rates'][3]*100:.1f}% | "
            f"ms_pt={p['majsoul_pt']['mean']:+.2f} | ml_pt={p['mleague_pt']['mean']:+.2f} | "
            f"win={p['win_rate']*100:.1f}%({p['avg_win_pts']:.0f}) dealin={p['deal_in_rate']*100:.1f}% "
            f"riichi={p['riichi_rate']*100:.1f}% call={p['call_rate']*100:.1f}% mino={p['all_last_minogashi']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
