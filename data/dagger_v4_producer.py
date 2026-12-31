"""V4 Step 2: 88-Worker Pure-CPU On-Policy DAgger Mistake-Book + Oracle Pool Producer.

Strictly pure CPU (CUDA_VISIBLE_DEVICES="", 1 thread/worker).
Rolls out ART-Dual-SP-Distilled itself on:
  - 60% tables: 1x ART-Dual-SP + 3x True Mortal v4 (exact covariate-shift states!)
  - 40% tables: 2x ART-Dual-SP + 1x True Mortal v4 + 1x HumanStyle-T0.35 / RuleGreedy

For EVERY non-trivial state visited by ART:
  - Records ART's actual action `art_act` and grades it live with True Mortal v4 (`mortal_582500.pth`)
    to get full 46-dim `mortal_q`, `mortal_v`, `mortal_rank_logits`, and exact `art_regret = Q(best) - Q(art_act)`!
  - Saves full 128-step untruncated event stream, C=216 obs, 6x34x34 SP edges, Oracle 24x34 state,
    exact deal-in/tenpai/hand labels, `final_rank`, and `final_score` (for Structured 4-Rank + Score Critic!).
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


def _dagger_worker(args: tuple[int, int, int, int, int, str, str]) -> str:
    wid, start_gid, num_games, max_kyoku, base_seed, art_ckpt_path, out_dir_str = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)

    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher, encode_mortal_v4_obs
    from env.obs_encoder import encode_events, encode_observation_v3_and_edges, encode_oracle_and_labels
    from env.riichi_env import RANK_UTILITY_UMA, RiichiMahjongEnv, RuleShantenBot
    from train.train_distill_v3 import build_art_dual_sp

    # Load ART-Dual-SP student
    ck = torch.load(art_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    art_model = build_art_dual_sp(
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        use_event_stream=True,
        use_aux_probes=True,
    )
    art_model.load_state_dict(ck["state_dict"], strict=True)
    art_model.eval()

    # Load True Mortal v4 grader & opponent
    mortal_v4 = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.0)
    rng = np.random.default_rng(base_seed + wid * 9137)

    # Storage buffers
    obs_l, edg_l, ora_l, mask_l = [], [], [], []
    q_l, v_l, rlog_l, top1_l = [], [], [], []
    qsp_l, reg_l, is_art_l = [], [], []
    ef_l, et_l, em_l = [], [], []
    risk_l, rpts_l, oten_l, ohand_l = [], [], [], []
    rank_l, score_l, util_l, gid_l = [], [], [], []

    n_mistakes = 0
    n_art_frames = 0

    vec_n = min(8, num_games)
    started = 0
    while started < num_games:
        cur_b = min(vec_n, num_games - started)
        envs, gids, seat_kinds, art_temps, rule_bots = [], [], [], [], []
        active_a, active_m = [], []
        ep_recs: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(cur_b)]

        for i in range(cur_b):
            gid = start_gid + started + i
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=base_seed + gid * 53)
            a0, m0 = env.reset()
            envs.append(env)
            gids.append(gid)
            # 60%: 1x ART + 3x True Mortal; 40%: 2x ART + 1x Mortal + 1x Human/Greedy
            sk = ["mortal", "mortal", "mortal", "mortal"]
            perm_seats = rng.permutation(4).tolist()
            if (gid % 10) < 6:
                sk[perm_seats[0]] = "art"
            else:
                sk[perm_seats[0]] = "art"
                sk[perm_seats[1]] = "art"
                sk[perm_seats[2]] = "mortal"
                sk[perm_seats[3]] = "human" if (gid % 2 == 0) else "greedy"
            seat_kinds.append(sk)
            # 75% pure greedy ART (exact mistake book!), 25% tiny T=0.12 exploration
            art_temps.append(0.0 if (gid % 4 != 0) else 0.12)
            rule_bots.append(RuleShantenBot(defense=False, noise_std=0.08, seed=base_seed + gid * 19))
            active_a.append(a0)
            active_m.append(m0)
        started += cur_b

        alive = [True] * cur_b
        while any(alive):
            art_idxs, mortal_idxs, human_idxs, greedy_idxs = [], [], [], []
            for i in range(cur_b):
                if not alive[i]:
                    continue
                k = seat_kinds[i][active_a[i]]
                if k == "art":
                    art_idxs.append(i)
                elif k == "mortal":
                    mortal_idxs.append(i)
                elif k == "human":
                    human_idxs.append(i)
                else:
                    greedy_idxs.append(i)

            chosen: dict[int, int] = {}
            for i in greedy_idxs:
                chosen[i] = rule_bots[i].act(envs[i], active_a[i], active_m[i])

            # Step 1: ART-Dual-SP forward pass for all active ART seats
            art_obs_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = {}
            if art_idxs:
                ob_b, ed_b, ef_b, et_b, em_b, mk_b = [], [], [], [], [], []
                for i in art_idxs:
                    s = active_a[i]
                    mk = active_m[i]
                    o3, edg = encode_observation_v3_and_edges(envs[i], s, mk)
                    ef, et, em = encode_events(envs[i], s)
                    ob_b.append(o3)
                    ed_b.append(edg)
                    ef_b.append(ef)
                    et_b.append(et)
                    em_b.append(em)
                    mk_b.append(mk)
                with torch.inference_mode():
                    out = art_model(
                        torch.from_numpy(np.stack(ob_b, axis=0)),
                        legal_mask=torch.from_numpy(np.stack(mk_b, axis=0)),
                        event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
                        event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
                        event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
                        sp_edges=torch.from_numpy(np.stack(ed_b, axis=0)),
                    )
                logits_np = out.policy_logits.numpy()
                for loc, i in enumerate(art_idxs):
                    t_s = art_temps[i]
                    mk = mk_b[loc]
                    legal_ids = np.flatnonzero(mk)
                    if t_s <= 1e-6 or len(legal_ids) == 1:
                        a_int = int(legal_ids[np.argmax(logits_np[loc, legal_ids])])
                    else:
                        sub = logits_np[loc, legal_ids] / t_s
                        sub -= np.max(sub)
                        pr = np.exp(sub)
                        pr /= max(pr.sum(), 1e-12)
                        a_int = int(rng.choice(legal_ids, p=pr))
                    chosen[i] = a_int
                    if len(legal_ids) > 1:
                        art_obs_cache[i] = (ob_b[loc], ed_b[loc], ef_b[loc], et_b[loc], em_b[loc], a_int)

            # Step 2: Single combined batched True Mortal v4 forward pass for:
            #   - mortal_idxs (play)
            #   - human_idxs (play with T=0.35)
            #   - art_obs_cache keys (ON-POLICY DAGGER GRADING!)
            grade_idxs = list(art_obs_cache.keys())
            all_m_idxs = mortal_idxs + human_idxs + grade_idxs
            if all_m_idxs:
                m_ob_b, m_mk_b = [], []
                for i in all_m_idxs:
                    o1012, mk = encode_mortal_v4_obs(envs[i], active_a[i], active_m[i])
                    m_ob_b.append(o1012)
                    m_mk_b.append(mk)
                q_b, v_b, rlog_b = mortal_v4.forward_q_and_v(
                    np.stack(m_ob_b, axis=0), np.stack(m_mk_b, axis=0)
                )

                n_m = len(mortal_idxs)
                n_h = len(human_idxs)
                # 2a. Mortal opponents (greedy T=0.05)
                for loc, i in enumerate(mortal_idxs):
                    mk = m_mk_b[loc]
                    qv = q_b[loc]
                    legal_ids = np.flatnonzero(mk)
                    if len(legal_ids) == 1:
                        chosen[i] = int(legal_ids[0])
                    else:
                        sq = qv[legal_ids] / 0.05
                        sq -= np.max(sq)
                        pr = np.exp(sq)
                        pr /= max(pr.sum(), 1e-12)
                        chosen[i] = int(rng.choice(legal_ids, p=pr))

                # 2b. HumanStyle opponents (T=0.35)
                for off, i in enumerate(human_idxs):
                    loc = n_m + off
                    mk = m_mk_b[loc]
                    qv = q_b[loc]
                    legal_ids = np.flatnonzero(mk)
                    if len(legal_ids) == 1:
                        chosen[i] = int(legal_ids[0])
                    else:
                        sq = qv[legal_ids] / 0.35
                        sq -= np.max(sq)
                        pr = np.exp(sq)
                        pr /= max(pr.sum(), 1e-12)
                        chosen[i] = int(rng.choice(legal_ids, p=pr))

                # 2c. Grade EVERY non-trivial ART state with True Mortal v4!
                for off, i in enumerate(grade_idxs):
                    loc = n_m + n_h + off
                    s = active_a[i]
                    mk = m_mk_b[loc]
                    qv = q_b[loc]
                    legal_ids = np.flatnonzero(mk)
                    sub_q = qv[legal_ids]
                    top1 = int(legal_ids[int(np.argmax(sub_q))])
                    q_best = float(np.max(sub_q))
                    q_spread = float(min(15.0, q_best - float(np.min(sub_q))))

                    o3, edg, ef, et, em, art_act = art_obs_cache[i]
                    regret = float(max(0.0, q_best - float(qv[art_act])))
                    n_art_frames += 1
                    if regret > 0.05:
                        n_mistakes += 1

                    ora = encode_oracle_and_labels(envs[i], s)
                    q_clean = np.where(mk, np.clip(qv, -30.0, 30.0), 0.0).astype(np.float16)
                    ep_recs[i].append(
                        (
                            s,
                            {
                                "obs": o3.astype(np.float16),
                                "sp_edges": np.clip(np.rint(edg * 255.0), 0, 255).astype(np.uint8),
                                "oracle_obs": np.clip(np.rint(ora["oracle_obs"] * 255.0), 0, 255).astype(np.uint8),
                                "legal_mask": mk.astype(bool),
                                "mortal_q": q_clean,
                                "mortal_v": float(v_b[loc]),
                                "mortal_rank_logits": np.clip(rlog_b[loc], -20.0, 20.0).astype(np.float16),
                                "mortal_top1": top1,
                                "q_spread": q_spread,
                                "art_regret": min(regret, 15.0),
                                "is_art_seat": 1,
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
                        ora_l.append(rec["oracle_obs"])
                        mask_l.append(rec["legal_mask"])
                        q_l.append(rec["mortal_q"])
                        v_l.append(rec["mortal_v"])
                        rlog_l.append(rec["mortal_rank_logits"])
                        top1_l.append(rec["mortal_top1"])
                        qsp_l.append(rec["q_spread"])
                        reg_l.append(rec["art_regret"])
                        is_art_l.append(rec["is_art_seat"])
                        ef_l.append(rec["event_feats"])
                        et_l.append(rec["event_tiles"])
                        em_l.append(rec["event_mask"])
                        risk_l.append(rec["deal_in_risk"])
                        rpts_l.append(rec["deal_in_pts"])
                        oten_l.append(rec["opp_tenpai"])
                        ohand_l.append(rec["opp_hand"])
                        rank_l.append(int(ranks[s]))
                        score_l.append(float(envs[i].players[s].score))
                        util_l.append(float(utils[s]))
                        gid_l.append(gid)
                else:
                    active_a[i] = nxt_a
                    active_m[i] = nxt_m

    shard_path = Path(out_dir_str) / f"dagger_{wid:03d}.npz"
    np.savez_compressed(
        shard_path,
        obs=np.stack(obs_l, axis=0),
        sp_edges=np.stack(edg_l, axis=0),
        oracle_obs=np.stack(ora_l, axis=0),
        legal_mask=np.stack(mask_l, axis=0),
        mortal_q=np.stack(q_l, axis=0),
        mortal_v=np.asarray(v_l, dtype=np.float32),
        mortal_rank_logits=np.stack(rlog_l, axis=0),
        mortal_top1=np.asarray(top1_l, dtype=np.int64),
        q_spread=np.asarray(qsp_l, dtype=np.float32),
        art_regret=np.asarray(reg_l, dtype=np.float32),
        is_art_seat=np.asarray(is_art_l, dtype=np.uint8),
        event_feats=np.stack(ef_l, axis=0),
        event_tiles=np.stack(et_l, axis=0),
        event_mask=np.stack(em_l, axis=0),
        deal_in_risk=np.stack(risk_l, axis=0),
        deal_in_pts=np.stack(rpts_l, axis=0),
        opp_tenpai=np.stack(oten_l, axis=0),
        opp_hand=np.stack(ohand_l, axis=0),
        final_rank=np.asarray(rank_l, dtype=np.int64),
        final_score=np.asarray(score_l, dtype=np.float32),
        rank_utility=np.asarray(util_l, dtype=np.float32),
        game_id=np.asarray(gid_l, dtype=np.int64),
    )
    return f"{shard_path}:{n_art_frames}:{n_mistakes}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--art-ckpt", type=str, default="/data3/whn/mahjong_art/runs/distill_v3/art_dual_sp_distilled.pt")
    parser.add_argument("--num-games", type=int, default=1408)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--workers", type=int, default=88)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/v4_dagger_data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nw = max(1, min(args.workers, args.num_games))

    per, rem = args.num_games // nw, args.num_games % nw
    tasks = []
    cur = 0
    for w in range(nw):
        cnt = per + (1 if w < rem else 0)
        tasks.append((w, cur, cnt, args.max_kyoku, args.seed, args.art_ckpt, str(out_dir)))
        cur += cnt

    print(
        f"Launching {nw} pure-CPU single-thread workers for On-Policy DAgger Mistake-Book "
        f"({args.num_games} Hanchan games, T=128 events + Oracle 24x34 + Mortal grading) -> {out_dir}"
    )
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        results = pool.map(_dagger_worker, tasks)
    dt = time.perf_counter() - t0
    tot_f = sum(int(r.split(":")[1]) for r in results)
    tot_m = sum(int(r.split(":")[2]) for r in results)
    print(
        f"DAgger Done! Produced {tot_f:,} on-policy ART frames ({tot_m:,} mistakes with regret>0.05 = "
        f"{tot_m/max(1,tot_f)*100:.2f}%) across {len(results)} shards in {dt:.1f}s ({tot_f/dt:.0f} ART-frames/s)."
    )


if __name__ == "__main__":
    main()
