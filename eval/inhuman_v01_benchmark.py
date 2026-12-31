"""Inhuman v0.1 Release Benchmark — 400-Hanchan High-Dan Heterogeneous Neural Table.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`, 1 thread/worker).
Evaluates candidate policies against 3 high-dan non-equilibrium `NeuralArchetypeBot` opponents
randomly sampled (deterministically per wall seed `w`) from:
  {Neural-YakuChaser, Neural-AggroPusher, Neural-FastFuro, Neural-TightFolder}
across 100 fixed wall seeds x 4 seat rotations (= 400 full Hanchan games), while auditing exact
decision divergence & regret relative to fixed Reference Coordinate System `mortal_582500.pth`
(normalized `q_ref = Q_cql * 0.1`):
  - Per-Hanchan Agreement Rate: Mean ± SD and [P10, P50, P90]
  - Global High-Regret Rate (ΔQ_norm > 0.25) & Mean Regret E[ΔQ_norm]
  - Repaired Subspace-A: Strict near-zero gradient equivalence (`Q_ref-Gap < 0.015`, OR early-turn
    isolated non-yakuhai/non-dora tie with `Q_ref-Gap < 0.06` & no shanten loss)
  - Repaired Subspace-B: Desperate-defense equivalence (`(turn>=12 & sh>=2) or (threat & sh>=3)`
    with >= 2 legal discards having `Risk < 0.8%`)
  - Subspace-C: High-sensitivity critical states (`Q_ref-Gap >= 0.20`)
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
from eval.arena_mp import MAJSOUL_HIGH_UMA, MLEAGUE_UMA, TENHOU_9DAN_PT
from inhuman.neural_archetypes import (
    DEFAULT_ARCHETYPE_CKPT,
    NEURAL_ARCHETYPES,
    NeuralArchetypePool,
)
from inhuman.v01_policy import (
    V5_AVOID4_CKPT,
    InhumanV01Config,
    InhumanV01Policy,
    has_urgent_opponent_threat,
    is_desperate_defense_state,
)
from models.bounded_regret_policy import NaiveBoltzmannPolicy


def _build_subject(spec: dict[str, Any], seed: int):
    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher

    kind = spec["kind"]
    if kind == "mortal_ref":
        return MortalV4Teacher(
            ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.0, name="Ref: Mortal-v4"
        )
    if kind == "v5_avoid4_det":
        return NaiveBoltzmannPolicy(
            temperature=0.0, ckpt=spec.get("ckpt", V5_AVOID4_CKPT), name=spec.get("name", "Inhuman-Core"), seed=seed
        )
    if kind == "v5_naive_boltzmann":
        return NaiveBoltzmannPolicy(
            temperature=float(spec["temperature"]),
            ckpt=spec.get("ckpt", V5_AVOID4_CKPT),
            name=spec.get("name", "V5-Naive-Boltz"),
            seed=seed,
        )
    if kind == "inhuman_v01":
        cfg_d = dict(spec["cfg"])
        cfg_d["seed"] = seed
        return InhumanV01Policy(InhumanV01Config(**cfg_d))
    raise ValueError(f"Unknown subject kind: {kind}")


def _benchmark_worker(
    args: tuple[int, list[int], int, int, dict[str, Any], dict[str, Any]]
) -> list[dict[str, Any]]:
    wid, seed_ids, max_kyoku, base_seed, subj_spec, opp_cfg = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)

    from env.fast_core import calc_shanten
    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher, encode_mortal_v4_obs
    from env.obs_encoder import (
        ACT_AKA_BASE,
        AKA_TILE_IDX,
        encode_endgame_features,
        encode_events,
        encode_observation_v3_and_edges,
    )
    from env.riichi_env import RiichiMahjongEnv
    from eval.arena import generate_fixed_walls
    from models.v5_factory import load_art_v5_checkpoint

    subj_pol = _build_subject(subj_spec, seed=base_seed + wid * 7919)
    opp_pool = NeuralArchetypePool(
        ckpt_path=opp_cfg.get("ckpt", DEFAULT_ARCHETYPE_CKPT),
        strength=float(opp_cfg.get("strength", 1.0)),
        temperature=float(opp_cfg.get("temperature", 0.25)),
        seed=base_seed + 50000 + wid * 3571,
    )
    ref_mortal = (
        subj_pol
        if subj_spec["kind"] == "mortal_ref"
        else MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.0)
    )
    if hasattr(subj_pol, "model_a4"):
        risk_probe_model = subj_pol.model_a4
    elif hasattr(subj_pol, "model"):
        risk_probe_model = subj_pol.model
    else:
        risk_probe_model, _ = load_art_v5_checkpoint(V5_AVOID4_CKPT)
        risk_probe_model.eval()

    @torch.inference_mode()
    def batch_risk_probs(envs, seats, masks) -> np.ndarray:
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
        out = risk_probe_model(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
            eg_global=torch.from_numpy(np.stack(egg_b, axis=0)),
            eg_tile=torch.from_numpy(np.stack(egt_b, axis=0)),
        )
        return torch.sigmoid(out.risk_logits).numpy()

    def is_pure_guest_isolated(env: RiichiMahjongEnv, seat: int, a_ref: int) -> bool:
        """True only for isolated non-yakuhai, non-dora honors/isolated tiles (excludes yakuhai pairs/dora!)."""
        if a_ref >= 34:
            return False
        p = env.players[seat]
        dc = env._dora_counts()
        if dc[a_ref] > 0 or int(p.hand34[a_ref]) != 1:
            return False
        if a_ref >= 27:
            round_w = 27 + (env.round_wind % 4)
            seat_w = 27 + ((seat - env.oya) % 4)
            # Only guest winds (never dragons or seat/round winds)
            return a_ref not in (31, 32, 33, round_w, seat_w)
        s, r = a_ref // 9, a_ref % 9
        base = s * 9
        for dr in (-2, -1, 1, 2):
            nr = r + dr
            if 0 <= nr < 9 and p.hand34[base + nr] > 0:
                return False
        return True

    results: list[dict[str, Any]] = []
    chunk_seeds = 4
    for s_off in range(0, len(seed_ids), chunk_seeds):
        cur_seeds = seed_ids[s_off : s_off + chunk_seeds]
        jobs = [(w, rot) for w in cur_seeds for rot in range(4)]
        walls_map = {w: generate_fixed_walls(base_seed + w * 97, num_kyoku=max_kyoku + 10) for w in cur_seeds}

        envs, seat_to_pidx, active_a, active_m, job_opp_styles, stats = [], [], [], [], [], []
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
            # Deterministically sample 3 random archetypes from the 4 neural archetypes per wall seed `w`
            # (same 3 opponent styles across all 4 seat rotations & across all 5 subject configs!)
            rng_w = np.random.default_rng(base_seed + w * 104729 + 17)
            picks = rng_w.choice(len(NEURAL_ARCHETYPES), size=3, replace=False)
            job_opp_styles.append([NEURAL_ARCHETYPES[int(idx)] for idx in picks])
            stats.append(
                {
                    "seed": w, "rot": rot, "kyokus": 0, "wins": 0, "win_pts": 0.0, "deal_ins": 0,
                    "n_dec": 0, "n_agree": 0, "n_high_reg": 0, "sum_reg": 0.0,
                    "sa_n": 0, "sa_agree": 0, "sa_high_reg": 0, "sa_reg": 0.0,
                    "sb_n": 0, "sb_agree": 0, "sb_high_reg": 0, "sb_reg": 0.0,
                    "sc_n": 0, "sc_agree": 0, "sc_high_reg": 0, "sc_reg": 0.0,
                    "sub_a_triggers": 0, "sub_b_triggers": 0, "cap_triggers": 0, "det_triggers": 0,
                }
            )

        alive = [True] * len(jobs)
        while any(alive):
            subj_idxs: list[int] = []
            opp_idxs: list[int] = []
            opp_styles: list[str] = []
            for i in range(len(jobs)):
                if not alive[i]:
                    continue
                pidx = seat_to_pidx[i][active_a[i]]
                if pidx == 0:
                    subj_idxs.append(i)
                else:
                    opp_idxs.append(i)
                    opp_styles.append(job_opp_styles[i][pidx - 1])

            chosen: dict[int, int] = {}

            # ONE batched forward pass for ALL active neural archetype opponents!
            if opp_idxs:
                opp_acts = opp_pool.act_mixed_batch(
                    opp_styles,
                    [envs[i] for i in opp_idxs],
                    [active_a[i] for i in opp_idxs],
                    [active_m[i] for i in opp_idxs],
                )
                for i, a in zip(opp_idxs, opp_acts):
                    chosen[i] = a

            if subj_idxs:
                e_sub = [envs[i] for i in subj_idxs]
                s_sub = [active_a[i] for i in subj_idxs]
                m_sub = [active_m[i] for i in subj_idxs]
                if isinstance(subj_pol, InhumanV01Policy):
                    acts_sub, metas_sub = subj_pol.select_batch(e_sub, s_sub, m_sub, return_meta=True)
                    for i, mt in zip(subj_idxs, metas_sub):
                        asub = mt["active_subspace"]
                        if asub == "subspace_a_tie":
                            stats[i]["sub_a_triggers"] += 1
                        elif asub == "subspace_b_safe":
                            stats[i]["sub_b_triggers"] += 1
                        elif asub == "bounded_cap":
                            stats[i]["cap_triggers"] += 1
                        elif asub == "subspace_c_det":
                            stats[i]["det_triggers"] += 1
                else:
                    acts_sub = subj_pol.act_batch(e_sub, s_sub, m_sub)

                # Reference coordinate audit on ALL non-trivial (>= 2 legal actions) decision steps
                nt_locs = [loc for loc in range(len(subj_idxs)) if int(np.sum(m_sub[loc])) >= 2]
                if nt_locs:
                    e_nt = [e_sub[loc] for loc in nt_locs]
                    s_nt = [s_sub[loc] for loc in nt_locs]
                    m_nt = [m_sub[loc] for loc in nt_locs]
                    mobs_l, mmask_l = [], []
                    for e_k, s_k, m_k in zip(e_nt, s_nt, m_nt):
                        mo, mm = encode_mortal_v4_obs(e_k, s_k, m_k)
                        mobs_l.append(mo)
                        mmask_l.append(mm)
                    q_ref_b, _, _ = ref_mortal.forward_q_and_v(np.stack(mobs_l, axis=0), np.stack(mmask_l, axis=0))
                    rsk_b = batch_risk_probs(e_nt, s_nt, m_nt)

                    for k_loc, loc in enumerate(nt_locs):
                        i = subj_idxs[loc]
                        a_ch = int(acts_sub[loc])
                        e_i = e_nt[k_loc]
                        s_i = s_nt[k_loc]
                        m_i = m_nt[k_loc]
                        q_i = q_ref_b[k_loc] * 0.1  # Exact normalized unit Q scale (CQL 10x rescale)
                        leg = np.flatnonzero(m_i)
                        q_leg = q_i[leg]
                        order = np.argsort(-q_leg)
                        a_ref = int(leg[order[0]])
                        q1 = float(q_leg[order[0]])
                        q2 = float(q_leg[order[1]])
                        q_gap = max(0.0, q1 - q2)
                        reg = max(0.0, q1 - float(q_i[a_ch]))
                        agreed = 1 if (a_ch == a_ref) else 0
                        hi_reg = 1 if (reg > 0.25) else 0

                        st = stats[i]
                        st["n_dec"] += 1
                        st["n_agree"] += agreed
                        st["n_high_reg"] += hi_reg
                        st["sum_reg"] += reg

                        # Repaired physical Subspaces A / B / C!
                        turn = (70 - e_i.left_tiles) // 4
                        in_sa = (q_gap < 0.015) or (
                            turn < 5 and e_i.phase == "discard" and q_gap < 0.06 and is_pure_guest_isolated(e_i, s_i, a_ref)
                        )
                        sh = calc_shanten(e_i.players[s_i].hand34, len(e_i.players[s_i].melds))
                        urg = has_urgent_opponent_threat(e_i, s_i)
                        n_safe = 0
                        if e_i.phase == "discard" and is_desperate_defense_state(turn, sh, urg):
                            for a_l in leg:
                                if a_l < 34:
                                    if rsk_b[k_loc, a_l] < 0.008:
                                        n_safe += 1
                                elif a_l < 37:
                                    if rsk_b[k_loc, AKA_TILE_IDX[a_l - ACT_AKA_BASE]] < 0.008:
                                        n_safe += 1
                        in_sb = (n_safe >= 2)
                        in_sc = (q_gap >= 0.20)

                        if in_sa:
                            st["sa_n"] += 1
                            st["sa_agree"] += agreed
                            st["sa_high_reg"] += hi_reg
                            st["sa_reg"] += reg
                        if in_sb:
                            st["sb_n"] += 1
                            st["sb_agree"] += agreed
                            st["sb_high_reg"] += hi_reg
                            st["sb_reg"] += reg
                        if in_sc:
                            st["sc_n"] += 1
                            st["sc_agree"] += agreed
                            st["sc_high_reg"] += hi_reg
                            st["sc_reg"] += reg

                for i, a in zip(subj_idxs, acts_sub):
                    chosen[i] = a

            for i, a in chosen.items():
                na, nm, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    stats[i]["kyokus"] += 1
                    out = info.get("outcome", {})
                    w_s = out.get("winner", -1)
                    l_s = out.get("loser", -1)
                    if w_s >= 0 and seat_to_pidx[i][w_s] == 0:
                        stats[i]["wins"] += 1
                        stats[i]["win_pts"] += float(out.get("deltas", [0, 0, 0, 0])[w_s])
                    if l_s >= 0 and seat_to_pidx[i][l_s] == 0:
                        stats[i]["deal_ins"] += 1
                if done:
                    alive[i] = False
                    if hasattr(subj_pol, "reset_episode"):
                        subj_pol.reset_episode(id(envs[i]))
                    ranks = envs[i].final_ranks()
                    c_seat = jobs[i][1]
                    r = int(ranks[c_seat])
                    sc = float(envs[i].players[c_seat].score)
                    stats[i]["rank"] = r
                    stats[i]["score"] = sc
                    stats[i]["ms_pt"] = float(MAJSOUL_HIGH_UMA[r]) + (sc - 25000.0) / 1000.0
                    stats[i]["t9_pt"] = float(TENHOU_9DAN_PT[r])
                    stats[i]["houou_pt"] = float(TENHOU_HOUOU_PT[r])
                    stats[i]["ml_pt"] = float(MLEAGUE_UMA[r]) + (sc - 25000.0) / 1000.0
                else:
                    active_a[i] = na
                    active_m[i] = nm

        results.extend(stats)
    return results


def summarize_benchmark(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_seed.setdefault(r["seed"], []).append(r)

    s_rk, s_ms, s_t9, s_ho, s_ml = [], [], [], [], []
    rc = [0, 0, 0, 0]
    for w, grp in sorted(by_seed.items()):
        assert len(grp) == 4
        s_rk.append(float(np.mean([g["rank"] + 1.0 for g in grp])))
        s_ms.append(float(np.mean([g["ms_pt"] for g in grp])))
        s_t9.append(float(np.mean([g["t9_pt"] for g in grp])))
        s_ho.append(float(np.mean([g["houou_pt"] for g in grp])))
        s_ml.append(float(np.mean([g["ml_pt"] for g in grp])))
        for g in grp:
            rc[g["rank"]] += 1

    def stat(arr):
        a = np.asarray(arr, dtype=np.float64)
        mu = float(a.mean())
        se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
        return {"mean": round(mu, 4), "se": round(se, 4), "ci95": [round(mu - 1.96 * se, 4), round(mu + 1.96 * se, 4)]}

    n_g = len(records)
    rates = [round(c / n_g, 4) for c in rc]
    tot_k = sum(g["kyokus"] for g in records)
    tot_w = sum(g["wins"] for g in records)
    tot_d = sum(g["deal_ins"] for g in records)
    tot_wp = sum(g["win_pts"] for g in records)

    per_game_agree = np.asarray([g["n_agree"] / max(1, g["n_dec"]) for g in records], dtype=np.float64)
    p10, p50, p90 = np.percentile(per_game_agree, [10, 50, 90])

    def sub_stat(p: str) -> dict[str, Any]:
        n = sum(g[f"{p}_n"] for g in records)
        ag = sum(g[f"{p}_agree"] for g in records)
        hr = sum(g[f"{p}_high_reg"] for g in records)
        rg = sum(g[f"{p}_reg"] for g in records)
        return {
            "steps": int(n),
            "agreement": round(ag / max(1, n), 4),
            "high_regret_rate": round(hr / max(1, n), 4),
            "mean_regret": round(rg / max(1, n), 4),
        }

    tot_dec = sum(g["n_dec"] for g in records)
    return {
        "label": label,
        "total_games": n_g,
        "num_seeds": len(s_rk),
        "avg_rank": stat(s_rk),
        "avg_majsoul_pt": stat(s_ms),
        "avg_tenhou9_pt": stat(s_t9),
        "avg_houou_pt": stat(s_ho),
        "avg_mleague_pt": stat(s_ml),
        "rank_rates": rates,
        "win_rate": round(tot_w / max(1, tot_k), 4),
        "avg_win_pts": round(tot_wp / max(1, tot_w), 1),
        "deal_in_rate": round(tot_d / max(1, tot_k), 4),
        "divergence": {
            "q_ref_scale": 0.1,
            "total_decisions": int(tot_dec),
            "global_agreement": round(sum(g["n_agree"] for g in records) / max(1, tot_dec), 4),
            "per_hanchan_agreement_mean": round(float(per_game_agree.mean()), 4),
            "per_hanchan_agreement_sd": round(float(per_game_agree.std(ddof=1)), 4),
            "per_hanchan_agreement_quantiles": [round(float(p10), 4), round(float(p50), 4), round(float(p90), 4)],
            "global_high_regret_rate": round(sum(g["n_high_reg"] for g in records) / max(1, tot_dec), 4),
            "global_mean_regret": round(sum(g["sum_reg"] for g in records) / max(1, tot_dec), 4),
            "subspace_A": sub_stat("sa"),
            "subspace_B": sub_stat("sb"),
            "subspace_C": sub_stat("sc"),
        },
        "policy_mode_counts": {
            "subspace_a_tie": int(sum(g["sub_a_triggers"] for g in records)),
            "subspace_b_safe": int(sum(g["sub_b_triggers"] for g in records)),
            "bounded_cap": int(sum(g["cap_triggers"] for g in records)),
            "subspace_c_det": int(sum(g["det_triggers"] for g in records)),
        },
        "paired_seed_ranks": [round(x, 4) for x in s_rk],
        "paired_seed_majsoul_pts": [round(x, 4) for x in s_ms],
        "paired_seed_tenhou9_pts": [round(x, 4) for x in s_t9],
        "paired_seed_houou_pts": [round(x, 4) for x in s_ho],
        "paired_seed_mleague_pts": [round(x, 4) for x in s_ml],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec-json", type=str, required=True)
    parser.add_argument("--opp-json", type=str, default="{}")
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=940000)
    parser.add_argument("--workers", type=int, default=38)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    spec = json.loads(args.spec_json)
    opp_cfg = json.loads(args.opp_json)

    nw = max(1, min(args.workers, args.num_seeds))
    chunks = [[] for _ in range(nw)]
    for s in range(args.num_seeds):
        chunks[s % nw].append(s)

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        parts = pool.map(
            _benchmark_worker,
            [(w, chunks[w], args.max_kyoku, args.base_seed, spec, opp_cfg) for w in range(nw)],
        )
    recs = [r for p in parts for r in p]
    res = summarize_benchmark(recs, label=args.label)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    res["opp_cfg"] = opp_cfg
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))

    dv = res["divergence"]
    q10, q50, q90 = dv["per_hanchan_agreement_quantiles"]
    print(
        f"[{args.label}] {res['total_games']}g ({res['elapsed_sec']}s) | "
        f"rank={res['avg_rank']['mean']:.3f}±{res['avg_rank']['se']:.3f} | "
        f"ms={res['avg_majsoul_pt']['mean']:+.2f}±{res['avg_majsoul_pt']['se']:.2f} | "
        f"t9={res['avg_tenhou9_pt']['mean']:+.2f} | ho={res['avg_houou_pt']['mean']:+.2f} | ml={res['avg_mleague_pt']['mean']:+.2f} | "
        f"1st={res['rank_rates'][0]*100:.1f}% 4th={res['rank_rates'][3]*100:.1f}% | "
        f"win={res['win_rate']*100:.1f}%({res['avg_win_pts']:.0f}) dealin={res['deal_in_rate']*100:.1f}% || "
        f"Agree={dv['per_hanchan_agreement_mean']*100:.1f}%±{dv['per_hanchan_agreement_sd']*100:.1f}% "
        f"[{q10*100:.1f},{q50*100:.1f},{q90*100:.1f}] | HiReg={dv['global_high_regret_rate']*100:.2f}% | "
        f"A={dv['subspace_A']['agreement']*100:.1f}%(HR={dv['subspace_A']['high_regret_rate']*100:.2f}%) "
        f"B={dv['subspace_B']['agreement']*100:.1f}%(HR={dv['subspace_B']['high_regret_rate']*100:.2f}%) "
        f"C={dv['subspace_C']['agreement']*100:.1f}%(HR={dv['subspace_C']['high_regret_rate']*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
