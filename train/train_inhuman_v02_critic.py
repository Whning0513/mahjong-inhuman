"""Inhuman v0.2 Stage 2a: Collect Cross-Architecture High-Dan Data & Train Opponent-Aware Oracle Critic.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`, 1 thread/worker for rollout, 32 threads for critic update).
1. Collects >= 2,048 full Hanchan games across Cross-Architecture 6-Style Pool (`resnet` + `art` + 15% Pure-Mortal)
   with online opponent profiling (`opp_profile`, 36-d strictly S3-invariant).
2. Hot-starts `InhumanV02OracleCritic` from `oracle_rank_critic_v5.pt` (zero-init `opp_proj`) and
   fine-tunes on game-disjoint train/val split (last 256 games holdout), saving best `val_brier` checkpoint
   to `/data3/whn/mahjong_art/runs/inhuman_v02/oracle_critic_v02.pt`.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from inhuman.neural_archetypes import V02_ARCHETYPES, CrossArchArchetypePool
from inhuman.opponent_profile import OPP_PROFILE_DIM, encode_opponent_profile
from inhuman.v01_policy import V5_AVOID4_CKPT, V5_TOP1_CKPT
from inhuman.v02_model import InhumanV02OracleCritic, load_inhuman_v02_critic
from train.train_bc import compute_auroc


def _collect_worker(args: tuple[int, int, int, int, str, str, str]) -> dict[str, Any]:
    wid, num_games, max_kyoku, base_seed, out_dir, avoid4_ckpt, top1_ckpt = args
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
    from models.v5_factory import load_art_v5_checkpoint

    rng = np.random.default_rng(base_seed + wid * 9973)
    m_a4, _ = load_art_v5_checkpoint(avoid4_ckpt)
    m_a4.eval()
    m_t1, _ = load_art_v5_checkpoint(top1_ckpt)
    m_t1.eval()
    opp_pool = CrossArchArchetypePool(strength=1.30, temperature=0.85, seed=base_seed + 40000 + wid * 1999)

    @torch.inference_mode()
    def act_v5_batch(model, envs, seats, masks, temp: float):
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
        out = model(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
            eg_global=torch.from_numpy(np.stack(egg_b, axis=0)),
            eg_tile=torch.from_numpy(np.stack(egt_b, axis=0)),
        )
        logits = out.policy_logits
        probs = F.softmax(logits / max(temp, 1e-4), dim=-1)
        acts = torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
        return acts, obs_b, egg_b

    obs_l, ora_l, egg_l, opp_l, rnk_l, sc_l = [], [], [], [], [], []
    vec_n = min(num_games, 8)
    started = 0
    while started < num_games:
        cur_b = min(vec_n, num_games - started)
        envs, l_seats, use_t1, opp_specs, active_a, active_m = [], [], [], [], [], []
        ep_buf: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(cur_b)]

        for i in range(cur_b):
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=base_seed + wid * 2000 + started + i)
            a0, m0 = env.reset()
            envs.append(env)
            ls = int(rng.integers(4))
            l_seats.append(ls)
            use_t1.append(bool(rng.random() < 0.35))
            # Diverse Cross-Arch training table: mix ResNet & ART across all 6 archetypes + 15% Pure-Mortal
            sp_map: dict[int, tuple[str, str]] = {}
            styles = list(rng.choice(V02_ARCHETYPES, size=3, replace=True))
            k_i = 0
            for s in range(4):
                if s == ls:
                    continue
                if rng.random() < 0.15:
                    sp_map[s] = ("resnet", "Pure-Mortal")
                else:
                    bb = "resnet" if rng.random() < 0.60 else "art"
                    sp_map[s] = (bb, str(styles[k_i]))
                k_i += 1
            opp_specs.append(sp_map)
            active_a.append(a0)
            active_m.append(m0)
        started += cur_b

        alive = [True] * cur_b
        while any(alive):
            a4_idxs, t1_idxs, opp_idxs, opp_sp_l = [], [], [], []
            for i in range(cur_b):
                if not alive[i]:
                    continue
                s = active_a[i]
                if s == l_seats[i]:
                    (t1_idxs if use_t1[i] else a4_idxs).append(i)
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

            for idxs, mdl in ((a4_idxs, m_a4), (t1_idxs, m_t1)):
                if not idxs:
                    continue
                acts, obs_b, egg_b = act_v5_batch(
                    mdl,
                    [envs[i] for i in idxs],
                    [active_a[i] for i in idxs],
                    [active_m[i] for i in idxs],
                    temp=0.45,
                )
                for loc, i in enumerate(idxs):
                    chosen[i] = acts[loc]
                    # Oversample mid/late-game and South-round states cleanly (keep ~65% of frames -> ~110 frames/game)
                    e_i = envs[i]
                    s_i = active_a[i]
                    turn = (70 - e_i.left_tiles) // 4
                    keep_p = 0.85 if (e_i.kyoku_index >= 4 or turn >= 7) else 0.45
                    if int(np.sum(active_m[i])) >= 2 and float(rng.random()) < keep_p:
                        ora = encode_oracle_and_labels(e_i, s_i)
                        op = encode_opponent_profile(e_i, s_i)
                        ep_buf[i].append(
                            (
                                obs_b[loc].astype(np.float16),
                                np.clip(np.rint(ora["oracle_obs"] * 255.0), 0, 255).astype(np.uint8),
                                egg_b[loc].astype(np.float16),
                                op.astype(np.float16),
                            )
                        )

            for i, a in chosen.items():
                na, nm, done, _ = envs[i].step(a)
                if done:
                    alive[i] = False
                    opp_pool.reset_episode(id(envs[i]))
                    ranks = envs[i].final_ranks()
                    ls = l_seats[i]
                    fr = int(ranks[ls])
                    fsc = float(envs[i].players[ls].score)
                    for o16, oru8, eg16, op16 in ep_buf[i]:
                        obs_l.append(o16)
                        ora_l.append(oru8)
                        egg_l.append(eg16)
                        opp_l.append(op16)
                        rnk_l.append(fr)
                        sc_l.append(fsc)
                else:
                    active_a[i] = na
                    active_m[i] = nm

    shard_p = Path(out_dir) / f"critic_v02_{wid:03d}.npz"
    np.savez(
        shard_p,
        obs=np.stack(obs_l, axis=0),
        oracle_obs=np.stack(ora_l, axis=0),
        eg_global=np.stack(egg_l, axis=0),
        opp_profile=np.stack(opp_l, axis=0),
        final_rank=np.asarray(rnk_l, dtype=np.int64),
        final_score=np.asarray(sc_l, dtype=np.float32),
    )
    return {"wid": wid, "games": num_games, "frames": len(rnk_l), "path": str(shard_p)}


def _load_shard(p: Path) -> dict[str, np.ndarray]:
    with np.load(p) as d:
        return {k: d[k] for k in ("obs", "oracle_obs", "eg_global", "opp_profile", "final_rank", "final_score")}


@torch.inference_mode()
def evaluate_v02_critic(model: InhumanV02OracleCritic, val_d: dict[str, np.ndarray], bs: int = 512) -> dict[str, float]:
    model.eval()
    N = len(val_d["final_rank"])
    tot_nll = tot_brier = tot_sc_mae = 0.0
    p1_l, y1_l, p4_l, y4_l = [], [], [], []
    for s in range(0, N, bs):
        e = min(N, s + bs)
        ob = torch.from_numpy(val_d["obs"][s:e].astype(np.float32))
        orab = torch.from_numpy(val_d["oracle_obs"][s:e].astype(np.float32) * (1.0 / 255.0))
        egg = torch.from_numpy(val_d["eg_global"][s:e].astype(np.float32))
        opp = torch.from_numpy(val_d["opp_profile"][s:e].astype(np.float32))
        rnk = torch.from_numpy(val_d["final_rank"][s:e])
        sc_norm = torch.from_numpy((val_d["final_score"][s:e] - 25000.0) / 10000.0)

        rl, rp, sc_p = model.forward_structured(ob, orab, egg, opp)
        ce = F.cross_entropy(rl, rnk, reduction="none")
        onehot = F.one_hot(rnk, num_classes=4).float()
        br = ((rp - onehot) ** 2).sum(dim=-1)
        tot_nll += float(ce.sum().item())
        tot_brier += float(br.sum().item())
        tot_sc_mae += float((sc_p - sc_norm).abs().sum().item())
        p1_l.append(rp[:, 0].numpy())
        y1_l.append((rnk == 0).numpy().astype(np.float32))
        p4_l.append(rp[:, 3].numpy())
        y4_l.append((rnk == 3).numpy().astype(np.float32))
    return {
        "val_nll": round(tot_nll / N, 4),
        "val_brier": round(tot_brier / N, 4),
        "val_p1_auroc": round(compute_auroc(np.concatenate(y1_l), np.concatenate(p1_l)), 4),
        "val_p4_auroc": round(compute_auroc(np.concatenate(y4_l), np.concatenate(p4_l)), 4),
        "val_score_mae_pts": round((tot_sc_mae / N) * 10000.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/data3/whn/mahjong_art/runs/inhuman_v02/critic_data")
    parser.add_argument("--base-critic", type=str, default="/data3/whn/mahjong_art/runs/v5_rl/oracle_rank_critic_v5.pt")
    parser.add_argument("--out", type=str, default="/data3/whn/mahjong_art/runs/inhuman_v02/oracle_critic_v02.pt")
    parser.add_argument("--games", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20280101)
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--freeze-base", action="store_true")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Phase A: Collect >= 2,048 full Hanchan games across Cross-Arch 6-Style Pool
    if not args.skip_collect:
        t0 = time.perf_counter()
        nw = max(1, min(args.workers, args.games // 8))
        g_per = [args.games // nw + (1 if i < (args.games % nw) else 0) for i in range(nw)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=nw) as pool:
            res = pool.map(
                _collect_worker,
                [(w, g_per[w], 8, args.seed, str(data_dir), V5_AVOID4_CKPT, V5_TOP1_CKPT) for w in range(nw)],
            )
        tot_g = sum(r["games"] for r in res)
        tot_f = sum(r["frames"] for r in res)
        print(f"Collected {tot_g} cross-arch Hanchan games ({tot_f:,} frames) in {time.perf_counter()-t0:.1f}s.", flush=True)

    # Phase B: Train opponent-aware Oracle Critic (hot-started from V5 critic)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    paths = sorted(data_dir.glob("critic_v02_*.npz"))
    assert len(paths) >= 8
    val_n = max(4, len(paths) // 8)
    val_p, tr_p = paths[-val_n:], paths[:-val_n]
    with ThreadPoolExecutor(max_workers=16) as ex:
        tr_parts = list(ex.map(_load_shard, tr_p))
        va_parts = list(ex.map(_load_shard, val_p))
    keys = list(tr_parts[0].keys())
    tr_d = {k: np.concatenate([p[k] for p in tr_parts], axis=0) for k in keys}
    va_d = {k: np.concatenate([p[k] for p in va_parts], axis=0) for k in keys}
    n_tr, n_va = len(tr_d["final_rank"]), len(va_d["final_rank"])
    print(f"Loaded v0.2 Critic dataset: train={n_tr:,} frames, val={n_va:,} frames (disjoint holdout).", flush=True)

    model, cfg_d = load_inhuman_v02_critic(args.base_critic)
    base_metrics = evaluate_v02_critic(model, va_d)
    print(f"  [Ep 0 / V5-HotStart] {base_metrics}", flush=True)

    if args.freeze_base:
        for p in model.base.parameters():
            p.requires_grad_(False)
        for p in model.base.rank_head.parameters():
            p.requires_grad_(True)
        for p in model.base.score_head.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(
            [
                {"params": list(model.opp_proj.parameters()), "lr": 4e-4, "weight_decay": 1e-1},
                {"params": list(model.base.rank_head.parameters()) + list(model.base.score_head.parameters()), "lr": 8e-5, "weight_decay": 5e-2},
            ]
        )
    else:
        opt = torch.optim.AdamW(
            [
                {"params": list(model.base.parameters()), "lr": 1.8e-4, "weight_decay": 4e-2},
                {"params": list(model.opp_proj.parameters()), "lr": 1.2e-3, "weight_decay": 2e-2},
            ]
        )
    steps_per_ep = max(1, n_tr // args.batch_size)
    total_steps = args.epochs * steps_per_ep
    warmup = max(20, int(0.10 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / warmup
        if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, total_steps - warmup))),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_brier = base_metrics["val_brier"]
    # Save baseline hot-start first so file always exists
    torch.save({"state_dict": model.state_dict(), "config": cfg_d, "metrics": base_metrics}, out_path)

    rng = np.random.default_rng(args.seed + 7)
    hist = [{"epoch": 0, **base_metrics}]
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        perm = rng.permutation(n_tr)
        tr_loss = 0.0
        n_st = 0
        for s in range(0, n_tr - args.batch_size + 1, args.batch_size):
            idx = perm[s : s + args.batch_size]
            ob = torch.from_numpy(tr_d["obs"][idx].astype(np.float32))
            orab = torch.from_numpy(tr_d["oracle_obs"][idx].astype(np.float32) * (1.0 / 255.0))
            egg = torch.from_numpy(tr_d["eg_global"][idx].astype(np.float32))
            opp = torch.from_numpy(tr_d["opp_profile"][idx].astype(np.float32))
            rnk = torch.from_numpy(tr_d["final_rank"][idx])
            sc_norm = torch.from_numpy((tr_d["final_score"][idx] - 25000.0) / 10000.0)

            rl, _, sc_p = model.forward_structured(ob, orab, egg, opp)
            loss_ce = F.cross_entropy(rl, rnk, label_smoothing=0.02)
            loss_sc = F.smooth_l1_loss(sc_p, sc_norm, beta=0.5)
            loss = loss_ce + 0.35 * loss_sc

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            n_st += 1

        vm = evaluate_v02_critic(model, va_d)
        dt = time.perf_counter() - t_ep
        improved = vm["val_brier"] < best_brier
        if improved:
            best_brier = vm["val_brier"]
            torch.save({"state_dict": model.state_dict(), "config": cfg_d, "metrics": vm}, out_path)
        hist.append({"epoch": ep, "train_loss": round(tr_loss / max(1, n_st), 4), **vm, "saved": improved})
        print(f"  [Ep {ep}/{args.epochs} | {dt:.1f}s] tr_loss={tr_loss/max(1,n_st):.4f} | {vm} {'*BEST*' if improved else ''}", flush=True)

    (out_path.parent / "oracle_critic_v02_log.json").write_text(json.dumps(hist, indent=2))
    print(f"Saved best v0.2 Oracle Critic (val_brier={best_brier:.4f}) to {out_path}", flush=True)


if __name__ == "__main__":
    main()
