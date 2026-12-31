"""100-Core Pure-CPU Multi-Process Duplicate-Seat Arena with Paired-Seed SE & 95% CI.

Strictly pure CPU: forces CUDA_VISIBLE_DEVICES="" and 1 thread/worker.
Runs `num_seeds` independent wall seeds x 4 seat rotations (= 4 * num_seeds games)
across N_workers processes, and computes exact paired-seed statistics (eliminating wall-deal
variance from Standard Error & 95% CI).

Supports all 3 benchmark exam suites:
  - `vs_3mortal`: Candidate vs 3x True Mortal v4 (mortal_582500.pth)
  - `mixed_gen`:  Candidate vs [True Mortal v4, RuleGreedy Fast-Attack, Temp-Perturbed Human-Style]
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

from env.riichi_env import RANK_UTILITY_UMA, TENHOU_HOUOU_PT

# High-dan negative-sum Avoid-4 PT tables & M-League Top-1 Chaser PT table
MAJSOUL_HIGH_UMA = np.array([140.0, 60.0, 0.0, -220.0], dtype=np.float64)
TENHOU_9DAN_PT = np.array([90.0, 45.0, 0.0, -155.0], dtype=np.float64)
# M-League official: [+50, +10, -10, -30] + (score - 30000)/1000 == [+45, +5, -15, -35] + (score - 25000)/1000
MLEAGUE_UMA = np.array([45.0, 5.0, -15.0, -35.0], dtype=np.float64)


def _build_agent_from_spec(spec: dict[str, Any]):
    """Instantiate a pure-CPU agent inside a 1-thread worker."""
    import torch
    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher
    from env.obs_encoder import encode_events, encode_observation_v2
    from env.riichi_env import RuleShantenBot
    from train.train_distill import build_art_mid

    kind = spec["kind"]
    if kind == "mortal_v4":
        return MortalV4Teacher(
            ckpt_path=spec.get("ckpt", MORTAL_V4_CKPT_DEFAULT),
            use_bf16=False,
            use_jit=True,
            temperature=float(spec.get("temperature", 0.0)),
            name=spec.get("name", "Mortal-v4"),
        )
    if kind == "rule_greedy":
        bot = RuleShantenBot(defense=False, noise_std=float(spec.get("noise_std", 0.05)), seed=int(spec.get("seed", 1)))
        class _RuleWrap:
            name = spec.get("name", "RuleGreedy")
            def act_batch(self, envs, seats, masks):
                return [bot.act(e, s, m) for e, s, m in zip(envs, seats, masks)]
        return _RuleWrap()
    if kind == "rule_teacher":
        bot = RuleShantenBot(defense=True, noise_std=float(spec.get("noise_std", 0.08)), seed=int(spec.get("seed", 2)))
        class _RuleWrap2:
            name = spec.get("name", "RuleTeacher")
            def act_batch(self, envs, seats, masks):
                return [bot.act(e, s, m) for e, s, m in zip(envs, seats, masks)]
        return _RuleWrap2()
    if kind == "inhuman_v02_core":
        from inhuman.v02_policy import InhumanV02Config, InhumanV02Policy

        cfg = InhumanV02Config.core_argmax(seed=int(spec.get("seed", 101)))
        if "ckpt" in spec:
            cfg.core_ckpt = spec["ckpt"]
        return InhumanV02Policy(cfg)
    if kind == "inhuman_v02_optimal":
        from inhuman.v02_policy import InhumanV02Config, InhumanV02Policy

        cfg = InhumanV02Config.optimal(seed=int(spec.get("seed", 101)))
        return InhumanV02Policy(cfg)
    if kind == "art_v5_bounded_regret":
        from models.bounded_regret_policy import BoundedRegretConfig, BoundedRegretPolicy

        cfg_d = dict(spec["cfg"])
        return BoundedRegretPolicy(BoundedRegretConfig(**cfg_d))
    if kind == "art_v5_endgame":
        from env.obs_encoder import encode_endgame_features, encode_observation_v3_and_edges
        from models.v5_factory import load_art_v5_checkpoint

        model, cfg = load_art_v5_checkpoint(spec["ckpt"])
        model.eval()
        use_events = bool(cfg.get("use_event_stream", True))
        temp = float(spec.get("temperature", 0.0))

        class _ArtV5Wrap:
            name = spec.get("name", Path(spec["ckpt"]).stem)
            @torch.inference_mode()
            def act_batch(self, envs, seats, masks):
                obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b = [], [], [], [], [], [], []
                for e, s, m in zip(envs, seats, masks):
                    o3, edg = encode_observation_v3_and_edges(e, s, m)
                    egg, egt = encode_endgame_features(e, s, m)
                    obs_b.append(o3)
                    edg_b.append(edg)
                    egg_b.append(egg)
                    egt_b.append(egt)
                    if use_events:
                        ef, et, em = encode_events(e, s)
                        ef_b.append(ef)
                        et_b.append(et)
                        em_b.append(em)
                obs_t = torch.from_numpy(np.stack(obs_b, axis=0))
                edg_t = torch.from_numpy(np.stack(edg_b, axis=0))
                egg_t = torch.from_numpy(np.stack(egg_b, axis=0))
                egt_t = torch.from_numpy(np.stack(egt_b, axis=0))
                mask_t = torch.from_numpy(np.stack(masks, axis=0))
                kw = {"sp_edges": edg_t, "eg_global": egg_t, "eg_tile": egt_t}
                if use_events:
                    kw["event_feats"] = torch.from_numpy(np.stack(ef_b, axis=0))
                    kw["event_tiles"] = torch.from_numpy(np.stack(et_b, axis=0))
                    kw["event_mask"] = torch.from_numpy(np.stack(em_b, axis=0))
                out = model(obs_t, legal_mask=mask_t, **kw)
                logits = out.policy_logits
                if temp <= 1e-6:
                    return logits.argmax(dim=-1).tolist()
                probs = torch.softmax(logits / temp, dim=-1)
                return torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
        return _ArtV5Wrap()
    if kind == "art_dual_sp":
        from env.obs_encoder import encode_observation_v3_and_edges
        from train.train_distill_v3 import build_art_dual_sp

        ckpt = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = build_art_dual_sp(
            d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            use_event_stream=bool(cfg.get("use_event_stream", True)),
            use_aux_probes=bool(cfg.get("use_aux_probes", True)),
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        use_events = bool(cfg.get("use_event_stream", True))
        temp = float(spec.get("temperature", 0.0))

        class _ArtV3Wrap:
            name = spec.get("name", Path(spec["ckpt"]).stem)
            @torch.inference_mode()
            def act_batch(self, envs, seats, masks):
                obs_b, edg_b, ef_b, et_b, em_b = [], [], [], [], []
                for e, s, m in zip(envs, seats, masks):
                    o3, edg = encode_observation_v3_and_edges(e, s, m)
                    obs_b.append(o3)
                    edg_b.append(edg)
                    if use_events:
                        ef, et, em = encode_events(e, s)
                        ef_b.append(ef)
                        et_b.append(et)
                        em_b.append(em)
                obs_t = torch.from_numpy(np.stack(obs_b, axis=0))
                edg_t = torch.from_numpy(np.stack(edg_b, axis=0))
                mask_t = torch.from_numpy(np.stack(masks, axis=0))
                kw = {"sp_edges": edg_t}
                if use_events:
                    kw["event_feats"] = torch.from_numpy(np.stack(ef_b, axis=0))
                    kw["event_tiles"] = torch.from_numpy(np.stack(et_b, axis=0))
                    kw["event_mask"] = torch.from_numpy(np.stack(em_b, axis=0))
                out = model(obs_t, legal_mask=mask_t, **kw)
                logits = out.policy_logits
                if temp <= 1e-6:
                    return logits.argmax(dim=-1).tolist()
                probs = torch.softmax(logits / temp, dim=-1)
                return torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
        return _ArtV3Wrap()
    if kind == "art_mid":
        ckpt = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = build_art_mid(
            use_event_stream=cfg["use_event_stream"],
            in_channels=cfg["in_channels"],
            d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        use_events = bool(cfg["use_event_stream"])
        temp = float(spec.get("temperature", 0.0))

        class _ArtWrap:
            name = spec.get("name", Path(spec["ckpt"]).stem)
            @torch.inference_mode()
            def act_batch(self, envs, seats, masks):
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
                if temp <= 1e-6:
                    return logits.argmax(dim=-1).tolist()
                probs = torch.softmax(logits / temp, dim=-1)
                return torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
        return _ArtWrap()
    raise ValueError(f"Unknown agent spec kind: {kind}")


def _arena_worker(args: tuple[int, list[int], int, int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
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

    # Deduplicate identical read-only models inside the worker to save RAM & load time!
    cache: dict[str, Any] = {}
    policies = []
    for sp in agent_specs:
        key = json.dumps(sp, sort_keys=True)
        if key not in cache:
            cache[key] = _build_agent_from_spec(sp)
        policies.append(cache[key])

    seed_results = []
    # Run each seed's 4 seat rotations vectorized in a batch of 4 (or chunk of 4*K)
    chunk_seeds = 4  # 4 seeds x 4 rotations = 16 concurrent games per worker!
    for s_off in range(0, len(seed_ids), chunk_seeds):
        cur_seeds = seed_ids[s_off : s_off + chunk_seeds]
        jobs = [(w, rot) for w in cur_seeds for rot in range(4)]
        walls_map = {w: generate_fixed_walls(base_seed + w * 97, num_kyoku=max_kyoku + 10) for w in cur_seeds}

        envs = []
        seat_to_pidx = []
        active_actors = []
        active_masks = []
        per_job_stats = [
            {
                "seed": w,
                "rot": rot,
                "kyokus": 0,
                "wins": 0,
                "win_pts_sum": 0.0,
                "deal_ins": 0,
                "riichis": 0,
                "calls": 0,
                "al_minogashi": 0,
                "al_start_rank": -1,
                "al_reversals": 0,
                "al_games": 0,
            }
            for w, rot in jobs
        ]

        for w, rot in jobs:
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=base_seed + w * 1009 + rot)
            a0, m0 = env.reset(fixed_walls=walls_map[w])
            envs.append(env)
            mapping = [0, 0, 0, 0]
            for offset in range(4):
                mapping[(rot + offset) % 4] = offset
            seat_to_pidx.append(mapping)
            active_actors.append(a0)
            active_masks.append(m0)

        alive = [True] * len(jobs)
        while any(alive):
            # Group active decisions by unique policy instance (maximizes batch size!)
            groups: dict[int, tuple[Any, list[int]]] = {}
            for i in range(len(jobs)):
                if not alive[i]:
                    continue
                pidx = seat_to_pidx[i][active_actors[i]]
                pol = policies[pidx]
                gid_p = id(pol)
                if gid_p not in groups:
                    groups[gid_p] = (pol, [])
                groups[gid_p][1].append(i)

            chosen: dict[int, int] = {}
            for _gid_p, (pol, e_idxs) in groups.items():
                acts = pol.act_batch(
                    [envs[i] for i in e_idxs],
                    [active_actors[i] for i in e_idxs],
                    [active_masks[i] for i in e_idxs],
                )
                for i, a in zip(e_idxs, acts):
                    chosen[i] = a

            for i, a in chosen.items():
                seat = active_actors[i]
                pidx = seat_to_pidx[i][seat]
                if pidx == 0:
                    if envs[i].kyoku_index >= max_kyoku - 1 and per_job_stats[i]["al_start_rank"] < 0:
                        per_job_stats[i]["al_start_rank"] = int(envs[i].final_ranks()[seat])
                        per_job_stats[i]["al_games"] = 1
                    if a == ACT_REACH:
                        per_job_stats[i]["riichis"] += 1
                    elif a in (ACT_PON, ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH, ACT_KAN):
                        per_job_stats[i]["calls"] += 1
                    elif a == ACT_PASS and active_masks[i][ACT_HORA] and envs[i].kyoku_index >= max_kyoku - 1:
                        per_job_stats[i]["al_minogashi"] += 1

                nxt_a, nxt_m, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    per_job_stats[i]["kyokus"] += 1
                    out = info.get("outcome", {})
                    w_s = out.get("winner", -1)
                    l_s = out.get("loser", -1)
                    if w_s >= 0 and seat_to_pidx[i][w_s] == 0:
                        per_job_stats[i]["wins"] += 1
                        deltas = out.get("deltas", [0, 0, 0, 0])
                        per_job_stats[i]["win_pts_sum"] += float(deltas[w_s])
                    if l_s >= 0 and seat_to_pidx[i][l_s] == 0:
                        per_job_stats[i]["deal_ins"] += 1

                if done:
                    alive[i] = False
                    ranks = envs[i].final_ranks()
                    cand_seat = jobs[i][1]
                    r = int(ranks[cand_seat])
                    if per_job_stats[i]["al_start_rank"] > r >= 0:
                        per_job_stats[i]["al_reversals"] = 1
                    per_job_stats[i]["rank"] = r  # 0..3
                    per_job_stats[i]["utility"] = float(RANK_UTILITY_UMA[r])
                    per_job_stats[i]["houou_pt"] = float(TENHOU_HOUOU_PT[r])
                    per_job_stats[i]["tenhou9_pt"] = float(TENHOU_9DAN_PT[r])
                    sc = float(envs[i].players[cand_seat].score)
                    per_job_stats[i]["score"] = sc
                    # Majsoul high-dan Avoid-4 PT: [+140, +60, 0, -220] + (score - 25000)/1000
                    per_job_stats[i]["majsoul_pt"] = float(MAJSOUL_HIGH_UMA[r]) + (sc - 25000.0) / 1000.0
                    # M-League Top-1 Chaser PT: [+45, +5, -15, -35] + (score - 25000)/1000
                    per_job_stats[i]["mleague_pt"] = float(MLEAGUE_UMA[r]) + (sc - 25000.0) / 1000.0
                else:
                    active_actors[i] = nxt_a
                    active_masks[i] = nxt_m

        seed_results.extend(per_job_stats)
    return seed_results


def summarize_paired_arena(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Aggregate by wall seed (4-rotation paired average) for exact variance-reduced SE & 95% CI."""
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_seed.setdefault(r["seed"], []).append(r)

    seed_ranks = []
    seed_utils = []
    seed_pts = []
    seed_t9_pts = []
    seed_ms_pts = []
    seed_ml_pts = []
    seed_scores = []
    rank_counts = [0, 0, 0, 0]
    tot_k = tot_w = tot_d = tot_r = tot_c = 0
    tot_win_pts = 0.0
    tot_al_mino = tot_al_rev = tot_al_g = 0

    for w, grp in sorted(by_seed.items()):
        assert len(grp) == 4
        seed_ranks.append(float(np.mean([g["rank"] + 1.0 for g in grp])))
        seed_utils.append(float(np.mean([g["utility"] for g in grp])))
        seed_pts.append(float(np.mean([g["houou_pt"] for g in grp])))
        seed_t9_pts.append(float(np.mean([g["tenhou9_pt"] for g in grp])))
        seed_ms_pts.append(float(np.mean([g["majsoul_pt"] for g in grp])))
        seed_ml_pts.append(float(np.mean([g["mleague_pt"] for g in grp])))
        seed_scores.append(float(np.mean([g["score"] for g in grp])))
        for g in grp:
            rank_counts[g["rank"]] += 1
            tot_k += g["kyokus"]
            tot_w += g["wins"]
            tot_win_pts += g.get("win_pts_sum", 0.0)
            tot_d += g["deal_ins"]
            tot_r += g["riichis"]
            tot_c += g["calls"]
            tot_al_mino += g.get("al_minogashi", 0)
            tot_al_rev += g.get("al_reversals", 0)
            tot_al_g += g.get("al_games", 0)

    n_seeds = len(seed_ranks)
    n_games = len(records)

    def mean_se_ci(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        mu = float(a.mean())
        se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
        return {
            "mean": round(mu, 4),
            "se": round(se, 4),
            "ci95_lo": round(mu - 1.96 * se, 4),
            "ci95_hi": round(mu + 1.96 * se, 4),
        }

    rates = [c / n_games for c in rank_counts]
    r4 = max(rates[3], 1e-4)
    stable_dan = min(15.0, max(0.0, (90.0 * rates[0] + 45.0 * rates[1]) / (15.0 * r4) - 2.0))
    rank_stat = mean_se_ci(seed_ranks)
    util_stat = mean_se_ci(seed_utils)
    pt_stat = mean_se_ci(seed_pts)
    z_rank = (2.5 - rank_stat["mean"]) / max(rank_stat["se"], 1e-9)

    return {
        "label": label,
        "num_seeds": n_seeds,
        "total_games": n_games,
        "avg_rank": rank_stat,
        "avg_utility": util_stat,
        "avg_houou_pt": pt_stat,
        "avg_tenhou9_pt": mean_se_ci(seed_t9_pts),
        "avg_majsoul_pt": mean_se_ci(seed_ms_pts),
        "avg_mleague_pt": mean_se_ci(seed_ml_pts),
        "avg_score": mean_se_ci(seed_scores),
        "rank_rates": [round(x, 4) for x in rates],
        "top2_rate": round(rates[0] + rates[1], 4),
        "stable_dan_est": round(stable_dan, 2),
        "z_vs_breakeven": round(z_rank, 2),
        "win_rate": round(tot_w / max(1, tot_k), 4),
        "avg_win_pts": round(tot_win_pts / max(1, tot_w), 1),
        "deal_in_rate": round(tot_d / max(1, tot_k), 4),
        "riichi_rate": round(tot_r / max(1, tot_k), 4),
        "call_rate": round(tot_c / max(1, tot_k), 4),
        "all_last_minogashi": int(tot_al_mino),
        "all_last_reversal_rate": round(tot_al_rev / max(1, tot_al_g), 4),
        "paired_seed_utils": [round(x, 4) for x in seed_utils],
        "paired_seed_ranks": [round(x, 4) for x in seed_ranks],
        "paired_seed_majsoul_pts": [round(x, 4) for x in seed_ms_pts],
        "paired_seed_mleague_pts": [round(x, 4) for x in seed_ml_pts],
        "paired_seed_tenhou9_pts": [round(x, 4) for x in seed_t9_pts],
    }


def run_mp_arena(
    agent_specs: list[dict[str, Any]],
    num_seeds: int = 100,
    max_kyoku: int = 8,
    base_seed: int = 880000,
    workers: int = 50,
    label: str = "arena",
) -> dict[str, Any]:
    nw = max(1, min(workers, num_seeds))
    seed_chunks = [[] for _ in range(nw)]
    for s in range(num_seeds):
        seed_chunks[s % nw].append(s)

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        parts = pool.map(
            _arena_worker,
            [(w, seed_chunks[w], max_kyoku, base_seed, agent_specs) for w in range(nw)],
        )
    all_recs = [r for part in parts for r in part]
    res = summarize_paired_arena(all_recs, label=label)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    res["max_kyoku"] = max_kyoku
    res["agents"] = agent_specs
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["vs_3mortal", "mixed_gen"])
    parser.add_argument("--subject-kind", type=str, default="art_mid", choices=["art_mid", "art_dual_sp", "art_v5_endgame", "mortal_v4"])
    parser.add_argument("--subject-ckpt", type=str, default="")
    parser.add_argument("--label", type=str, default="eval")
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=880000)
    parser.add_argument("--workers", type=int, default=50)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    subj = {"kind": args.subject_kind, "name": args.label, "temperature": 0.0}
    if args.subject_ckpt:
        subj["ckpt"] = args.subject_ckpt

    if args.mode == "vs_3mortal":
        opps = [{"kind": "mortal_v4", "name": f"Mortal-v4-{i}", "temperature": 0.0} for i in range(3)]
    else:
        # Mixed heterogeneous table: [Subject, True Mortal v4, RuleGreedy Fast-Attack, Temp-Perturbed Human-Style]
        opps = [
            {"kind": "mortal_v4", "name": "Mortal-v4-Opp", "temperature": 0.0},
            {"kind": "rule_greedy", "name": "RuleGreedy-Fast", "noise_std": 0.05, "seed": 101},
            {"kind": "mortal_v4", "name": "HumanStyle-T0.35", "temperature": 0.35},
        ]

    res = run_mp_arena(
        [subj] + opps,
        num_seeds=args.num_seeds,
        max_kyoku=args.max_kyoku,
        base_seed=args.base_seed,
        workers=args.workers,
        label=args.label,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(
        f"[{args.label}] {res['total_games']} games ({res['num_seeds']} seeds x 4 rot, {res['elapsed_sec']}s) | "
        f"avg_rank={res['avg_rank']['mean']:.3f} ± {res['avg_rank']['se']:.3f} (95%CI [{res['avg_rank']['ci95_lo']:.3f}, {res['avg_rank']['ci95_hi']:.3f}]) | "
        f"ms_pt={res['avg_majsoul_pt']['mean']:+.2f} ± {res['avg_majsoul_pt']['se']:.2f} | "
        f"t9_pt={res['avg_tenhou9_pt']['mean']:+.2f} ± {res['avg_tenhou9_pt']['se']:.2f} | "
        f"houou={res['avg_houou_pt']['mean']:+.2f} | "
        f"rates={res['rank_rates']} | win={res['win_rate']*100:.1f}% | dealin={res['deal_in_rate']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
