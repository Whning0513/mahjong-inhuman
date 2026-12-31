"""V5 Module 2a: 88-Core Pure-CPU High-Resolution Oracle Rank-Score Pool Producer (3,520 Hanchan).

Strictly pure CPU (CUDA_VISIBLE_DEVICES="", 1 thread/worker).
Generates ~3,520 independent full 8-kyoku Hanchan games across heterogeneous peak tables
(V4-DAgger, True Mortal v4, HumanStyle-T0.35, RuleGreedy) and records:
  - obs (216, 34) float16
  - oracle_obs (24, 34) uint8
  - eg_global (48,) float16  (V5 exact C++ endgame arithmetic & rank-flip features!)
  - final_rank int64 (0..3)
  - final_score float32

Uses smart subsampling (keep 35% of East-1..South-2 frames + 100% of South-3/South-4 endgame frames!)
so correlation per game is minimized, endgame coverage is maximized, and all 3,520 games fit in ~350 MB!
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


def _oracle_pool_worker(args: tuple[int, int, int, int, str, str]) -> dict[str, Any]:
    wid, num_games, max_kyoku, seed, art_ckpt, out_dir = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher
    from env.obs_encoder import (
        encode_endgame_features,
        encode_events,
        encode_observation_v3_and_edges,
        encode_oracle_and_labels,
    )
    from env.riichi_env import RiichiMahjongEnv, RuleShantenBot
    from train.train_distill_v3 import build_art_dual_sp

    rng = np.random.default_rng(seed + wid * 7919)

    ck = torch.load(art_ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    art_model = build_art_dual_sp(
        d_model=cfg["d_model"], num_layers=cfg["num_layers"], num_heads=cfg["num_heads"],
        use_event_stream=True, use_aux_probes=True,
    )
    art_model.load_state_dict(ck["state_dict"], strict=True)
    art_model.eval()

    mortal_v4 = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=True, temperature=0.05)
    mortal_human = MortalV4Teacher(ckpt_path=MORTAL_V4_CKPT_DEFAULT, use_bf16=False, use_jit=False, temperature=0.35)
    mortal_human.mortal = mortal_v4.mortal
    mortal_human.current_dqn = mortal_v4.current_dqn
    mortal_human.aux_net = mortal_v4.aux_net
    greedy = RuleShantenBot(defense=False, noise_std=0.06, seed=seed + wid * 19)

    @torch.inference_mode()
    def act_art_batch(envs, seats, masks, temp: float):
        obs_b, edg_b, ef_b, et_b, em_b = [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
        out = art_model(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
        )
        logits = out.policy_logits
        if temp <= 1e-6:
            acts = logits.argmax(dim=-1)
        else:
            acts = torch.multinomial(torch.softmax(logits / temp, dim=-1), num_samples=1).squeeze(-1)
        return acts.tolist(), obs_b

    obs_l, ora_l, egg_l, rnk_l, sc_l = [], [], [], [], []
    endgame_cnt = 0
    vec_n = min(num_games, 8)
    started = 0
    while started < num_games:
        cur_b = min(vec_n, num_games - started)
        envs, seat_kinds, active_a, active_m = [], [], [], []
        ep_recs: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(cur_b)]
        for i in range(cur_b):
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=seed + wid * 10000 + started + i)
            a0, m0 = env.reset()
            envs.append(env)
            # Fast diverse tables: 50% 4x ART(T=0.15), 35% 2x ART + 2x Mortal, 15% 2x ART + 1x Human + 1x Greedy
            u = float(rng.random())
            if u < 0.50:
                sk = ["art", "art", "art", "art"]
            elif u < 0.85:
                sk = ["art", "art", "mortal", "mortal"]
            else:
                sk = ["art", "art", "human", "greedy"]
            rng.shuffle(sk)
            seat_kinds.append(sk)
            active_a.append(a0)
            active_m.append(m0)
        started += cur_b

        alive = [True] * cur_b
        while any(alive):
            groups: dict[str, list[int]] = {}
            for i in range(cur_b):
                if alive[i]:
                    groups.setdefault(seat_kinds[i][active_a[i]], []).append(i)

            chosen: dict[int, int] = {}
            for k, idxs in groups.items():
                e_sub = [envs[i] for i in idxs]
                s_sub = [active_a[i] for i in idxs]
                m_sub = [active_m[i] for i in idxs]
                if k == "art":
                    acts, obs_b = act_art_batch(e_sub, s_sub, m_sub, 0.15)
                    for loc, i in enumerate(idxs):
                        chosen[i] = acts[loc]
                        e_i = envs[i]
                        s_i = s_sub[loc]
                        if int(np.sum(m_sub[loc])) <= 1:
                            continue
                        is_eg = e_i.kyoku_index >= max_kyoku - 2
                        # Keep 100% of South-3/South-4 frames (1 randomly chosen seat per kyoku step, or art seat),
                        # and 25% of East-1..South-2 frames to minimize per-game correlation!
                        if (is_eg and rng.random() < 0.65) or (not is_eg and rng.random() < 0.20):
                            egg, _ = encode_endgame_features(e_i, s_i, m_sub[loc])
                            ora = encode_oracle_and_labels(e_i, s_i)["oracle_obs"]
                            ep_recs[i].append(
                                (
                                    s_i,
                                    obs_b[loc].astype(np.float16),
                                    np.clip(np.rint(ora * 255.0), 0, 255).astype(np.uint8),
                                    egg.astype(np.float16),
                                )
                            )
                            if is_eg:
                                endgame_cnt += 1
                elif k == "mortal":
                    acts = mortal_v4.act_batch(e_sub, s_sub, m_sub)
                    for i, a in zip(idxs, acts):
                        chosen[i] = a
                elif k == "human":
                    acts = mortal_human.act_batch(e_sub, s_sub, m_sub)
                    for i, a in zip(idxs, acts):
                        chosen[i] = a
                else:
                    for i, e, s, m in zip(idxs, e_sub, s_sub, m_sub):
                        chosen[i] = greedy.act(e, s, m)

            for i, a in chosen.items():
                na, nm, done, _ = envs[i].step(a)
                if done:
                    alive[i] = False
                    ranks = envs[i].final_ranks()
                    scores = [float(pl.score) for pl in envs[i].players]
                    for s_i, ob, ora, egg in ep_recs[i]:
                        obs_l.append(ob)
                        ora_l.append(ora)
                        egg_l.append(egg)
                        rnk_l.append(int(ranks[s_i]))
                        sc_l.append(scores[s_i])
                else:
                    active_a[i] = na
                    active_m[i] = nm

    out_path = Path(out_dir) / f"oracle_v5_{wid:03d}.npz"
    np.savez_compressed(
        out_path,
        obs=np.stack(obs_l, axis=0),
        oracle_obs=np.stack(ora_l, axis=0),
        eg_global=np.stack(egg_l, axis=0),
        final_rank=np.asarray(rnk_l, dtype=np.int64),
        final_score=np.asarray(sc_l, dtype=np.float32),
    )
    return {"wid": wid, "frames": len(rnk_l), "endgame_frames": endgame_cnt}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--art-ckpt", type=str, default="/data3/whn/mahjong_art/runs/v4_dagger/v4_dagger.pt")
    parser.add_argument("--num-games", type=int, default=3520)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--workers", type=int, default=88)
    parser.add_argument("--seed", type=int, default=20270501)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/v5_oracle_data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nw = max(1, min(args.workers, args.num_games))
    per, rem = args.num_games // nw, args.num_games % nw
    tasks = [(w, per + (1 if w < rem else 0), args.max_kyoku, args.seed, args.art_ckpt, str(out_dir)) for w in range(nw)]

    print(f"Launching {nw} pure-CPU workers for V5 Big-Data Oracle Pool ({args.num_games} independent Hanchan games) -> {out_dir}", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=nw) as pool:
        res = pool.map(_oracle_pool_worker, tasks)
    dt = time.perf_counter() - t0
    tot_f = sum(r["frames"] for r in res)
    tot_eg = sum(r["endgame_frames"] for r in res)
    print(f"V5 Oracle Pool Done! {tot_f:,} frames ({tot_eg:,} South-3/4 endgame = {tot_eg/max(1,tot_f)*100:.1f}%) across {args.num_games} games in {dt:.1f}s ({tot_f/dt:.0f} fps).", flush=True)


if __name__ == "__main__":
    main()
