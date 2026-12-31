"""Inhuman v0.2 Cross-Architecture 400-Hanchan Blind Benchmark Evaluator.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`, 1 thread/worker).
Evaluates candidate policies against the strict Cross-Architecture High-Dan Opponent Pool
(`2 ResNet (mortal_582500.pth) + 1 ART (art_dual_sp_distilled.pt)` distinct archetypes per wall seed `w`
from `V02_ARCHETYPES`, fixed across all 4 seat rotations and all candidate policies!) while auditing
exact decision divergence & regret relative to fixed Reference Coordinate System `mortal_582500.pth`
(`q_ref = Q_cql * 0.1`):
  - Per-Hanchan Agreement Rate: Mean ± SD and [P10, P50, P90]
  - Global High-Regret Rate (ΔQ_norm > 0.25) & Mean Regret E[ΔQ_norm]
  - Subspace-A / Subspace-B (v0.2 desperate defense) / Subspace-C agreement & High-Regret Rate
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
from inhuman.neural_archetypes import CrossArchArchetypePool, sample_test_table_specs
from inhuman.v01_policy import (
    V5_AVOID4_CKPT,
    InhumanV01Config,
    InhumanV01Policy,
    has_urgent_opponent_threat,
)
from inhuman.v02_policy import (
    InhumanV02Config,
    InhumanV02Policy,
    is_v02_desperate_defense_state,
)
from models.bounded_regret_policy import NaiveBoltzmannPolicy


def _build_v02_subject(spec: dict[str, Any], seed: int, shared_mortal=None):
    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher

    kind = spec["kind"]
    if kind == "mortal_ref":
        if shared_mortal is not None:
            return shared_mortal
        return MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.0, name="Ref: Mortal-v4")
    if kind == "v5_naive_boltzmann":
        return NaiveBoltzmannPolicy(
            temperature=float(spec["temperature"]),
            ckpt=spec.get("ckpt", V5_AVOID4_CKPT),
            name=spec.get("name", "V5-Naive-Boltz"),
            seed=seed,
        )
    if kind == "inhuman_v01_divergent":
        return InhumanV01Policy(InhumanV01Config.divergent(seed=seed))
    if kind == "inhuman_v02_core":
        cfg = InhumanV02Config.core_argmax(seed=seed)
        if "core_ckpt" in spec:
            cfg.core_ckpt = spec["core_ckpt"]
        return InhumanV02Policy(cfg)
    if kind == "inhuman_v02_optimal":
        return InhumanV02Policy(InhumanV02Config.optimal(seed=seed))
    if kind == "inhuman_v02_stealth":
        return InhumanV02Policy(InhumanV02Config.qd_diverse(seed=seed))
    if kind == "inhuman_v03_yakuman":
        from inhuman.v03_policy import InhumanV03Config, InhumanV03YakumanPolicy

        return InhumanV03YakumanPolicy(InhumanV03Config(ckpt=spec.get("ckpt", ""), seed=seed))
    if kind == "inhuman_v02_custom":
        cfg_d = dict(spec["cfg"])
        cfg_d["seed"] = seed
        return InhumanV02Policy(InhumanV02Config(**cfg_d))
    raise ValueError(f"Unknown v0.2 benchmark subject kind: {kind}")


def _v02_bench_worker(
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
    from env.mortal_v4_obs import encode_mortal_v4_obs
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

    opp_pool = CrossArchArchetypePool(
        strength=float(opp_cfg.get("strength", 1.30)),
        temperature=float(opp_cfg.get("temperature", 0.85)),
        seed=base_seed + 55000 + wid * 3571,
    )
    # Reuse the SAME JIT-traced MortalV4Teacher inside opp_pool for zero extra RAM!
    ref_mortal = opp_pool.res_bb.teacher
    subj_pol = _build_v02_subject(subj_spec, seed=base_seed + wid * 7919, shared_mortal=ref_mortal)

    # Fixed risk probe for objective Subspace-B classification across all compared policies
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
        if a_ref >= 34:
            return False
        p = env.players[seat]
        dc = env._dora_counts()
        if dc[a_ref] > 0 or int(p.hand34[a_ref]) != 1:
            return False
        if a_ref >= 27:
            round_w = 27 + (env.round_wind % 4)
            seat_w = 27 + ((seat - env.oya) % 4)
            return a_ref not in (31, 32, 33, round_w, seat_w)
        s, r = a_ref // 9, a_ref % 9
        base = s * 9
        for dr in (-2, -1, 1, 2):
            nr = r + dr
            if 0 <= nr < 9 and p.hand34[base + nr] > 0:
                return False
        return True

    results: list[dict[str, Any]] = []
    for s_off in range(0, len(seed_ids), 4):
        cur_seeds = seed_ids[s_off : s_off + 4]
        jobs = [(w, rot) for w in cur_seeds for rot in range(4)]
        walls_map = {w: generate_fixed_walls(base_seed + w * 97, num_kyoku=max_kyoku + 10) for w in cur_seeds}

        envs, s2p, active_a, active_m, opp_specs_job, stats = [], [], [], [], [], []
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
            opp_specs_job.append(sample_test_table_specs(w, base_seed=base_seed))
            stats.append(
                {
                    "seed": w, "rot": rot, "kyokus": 0, "wins": 0, "win_pts": 0.0, "deal_ins": 0,
                    "mangan_wins": 0, "yakuman_wins": 0, "riichis": 0, "calls": 0,
                    "n_dec": 0, "n_agree": 0, "n_high_reg": 0, "sum_reg": 0.0,
                    "sa_n": 0, "sa_agree": 0, "sa_high_reg": 0, "sa_reg": 0.0,
                    "sb_n": 0, "sb_agree": 0, "sb_high_reg": 0, "sb_reg": 0.0,
                    "sc_n": 0, "sc_agree": 0, "sc_high_reg": 0, "sc_reg": 0.0,
                    "sub_a_triggers": 0, "sub_b_triggers": 0, "cap_triggers": 0, "det_triggers": 0,
                }
            )

        alive = [True] * len(jobs)
        while any(alive):
            sub_i, opp_i, opp_sp_l = [], [], []
            for i in range(len(jobs)):
                if not alive[i]:
                    continue
                pidx = s2p[i][active_a[i]]
                if pidx == 0:
                    sub_i.append(i)
                else:
                    opp_i.append(i)
                    opp_sp_l.append(opp_specs_job[i][pidx - 1])

            chosen: dict[int, int] = {}
            if opp_i:
                o_acts = opp_pool.act_mixed_batch(
                    opp_sp_l,
                    [envs[i] for i in opp_i],
                    [active_a[i] for i in opp_i],
                    [active_m[i] for i in opp_i],
                )
                for i, a in zip(opp_i, o_acts):
                    chosen[i] = a

            if sub_i:
                e_sub = [envs[i] for i in sub_i]
                s_sub = [active_a[i] for i in sub_i]
                m_sub = [active_m[i] for i in sub_i]
                if isinstance(subj_pol, (InhumanV01Policy, InhumanV02Policy)):
                    acts_sub, metas_sub = subj_pol.select_batch(e_sub, s_sub, m_sub, return_meta=True)
                    for i, mt in zip(sub_i, metas_sub):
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

                nt_locs = [loc for loc in range(len(sub_i)) if int(np.sum(m_sub[loc])) >= 2]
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
                        i = sub_i[loc]
                        a_ch = int(acts_sub[loc])
                        e_i, s_i, m_i = e_nt[k_loc], s_nt[k_loc], m_nt[k_loc]
                        q_i = q_ref_b[k_loc] * 0.1
                        leg = np.flatnonzero(m_i)
                        q_leg = q_i[leg]
                        order = np.argsort(-q_leg)
                        a_ref = int(leg[order[0]])
                        q1, q2 = float(q_leg[order[0]]), float(q_leg[order[1]])
                        q_gap = max(0.0, q1 - q2)
                        reg = max(0.0, q1 - float(q_i[a_ch]))
                        agreed = 1 if (a_ch == a_ref) else 0
                        hi_reg = 1 if (reg > 0.25) else 0

                        st = stats[i]
                        st["n_dec"] += 1
                        st["n_agree"] += agreed
                        st["n_high_reg"] += hi_reg
                        st["sum_reg"] += reg

                        turn = (70 - e_i.left_tiles) // 4
                        in_sa = (q_gap < 0.015) or (
                            turn < 5 and e_i.phase == "discard" and q_gap < 0.06 and is_pure_guest_isolated(e_i, s_i, a_ref)
                        )
                        sh = calc_shanten(e_i.players[s_i].hand34, len(e_i.players[s_i].melds))
                        urg = has_urgent_opponent_threat(e_i, s_i)
                        n_safe = 0
                        if e_i.phase == "discard" and is_v02_desperate_defense_state(turn, sh, urg):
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

                for i, a in zip(sub_i, acts_sub):
                    chosen[i] = a
                    if a == 37:  # ACT_REACH
                        stats[i]["riichis"] += 1
                    elif a in (38, 39, 40, 41, 42):  # CHI/PON/KAN
                        stats[i]["calls"] += 1

            for i, a in chosen.items():
                na, nm, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    stats[i]["kyokus"] += 1
                    out = info.get("outcome", {})
                    w_s, l_s = out.get("winner", -1), out.get("loser", -1)
                    if w_s >= 0 and s2p[i][w_s] == 0:
                        stats[i]["wins"] += 1
                        stats[i]["win_pts"] += float(out.get("deltas", [0, 0, 0, 0])[w_s])
                        han_w = int(out.get("han", 0))
                        if han_w >= 4:
                            stats[i]["mangan_wins"] += 1
                        if han_w >= 13:
                            stats[i]["yakuman_wins"] += 1
                    if l_s >= 0 and s2p[i][l_s] == 0:
                        stats[i]["deal_ins"] += 1
                if done:
                    alive[i] = False
                    opp_pool.reset_episode(id(envs[i]))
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


def run_v02_benchmark(
    subj_spec: dict[str, Any],
    label: str,
    num_seeds: int = 100,
    max_kyoku: int = 8,
    base_seed: int = 960000,
    workers: int = 38,
    opp_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from eval.inhuman_v01_benchmark import summarize_benchmark

    nw = max(1, min(workers, num_seeds))
    chunks = [[] for _ in range(nw)]
    for s in range(num_seeds):
        chunks[s % nw].append(s)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        parts = pool.map(
            _v02_bench_worker,
            [(w, chunks[w], max_kyoku, base_seed, subj_spec, opp_cfg or {}) for w in range(nw)],
        )
    recs = [r for p in parts for r in p]
    res = summarize_benchmark(recs, label=label)
    tot_k = max(1, sum(g["kyokus"] for g in recs))
    tot_w = max(1, sum(g["wins"] for g in recs))
    res["mangan_rate_of_hands"] = round(sum(g.get("mangan_wins", 0) for g in recs) / tot_k, 4)
    res["mangan_share_of_wins"] = round(sum(g.get("mangan_wins", 0) for g in recs) / tot_w, 4)
    res["yakuman_wins"] = int(sum(g.get("yakuman_wins", 0) for g in recs))
    res["riichi_rate"] = round(sum(g.get("riichis", 0) for g in recs) / tot_k, 4)
    res["call_rate"] = round(sum(g.get("calls", 0) for g in recs) / tot_k, 4)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    res["base_seed"] = base_seed
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec-json", type=str, required=True)
    parser.add_argument("--opp-json", type=str, default='{"strength":1.30,"temperature":0.85}')
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=960000)
    parser.add_argument("--workers", type=int, default=38)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    res = run_v02_benchmark(
        json.loads(args.spec_json),
        label=args.label,
        num_seeds=args.num_seeds,
        max_kyoku=args.max_kyoku,
        base_seed=args.base_seed,
        workers=args.workers,
        opp_cfg=json.loads(args.opp_json),
    )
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
