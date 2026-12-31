"""Inhuman v0.3 Specialized 400-Hand Enriched Yakuman Conversion & Dead-End Pivot Arena.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`, 1 thread/worker).
Evaluates `Ref: Mortal-v4`, `Inhuman-v0.2 (Optimal)`, and `Inhuman-v0.3 (Top1-Yakuman)` on the
EXACT SAME 400 Enriched Yakuman hands (`d_ym <= 3`, across Kokushi, Suuankou, Daisangen, Tsuuiisou,
Kazoe-Chinitsu-Dora, against Cross-Arch 2 ResNet + 1 ART opponents), measuring:
  - Real Yakuman + Kazoe Yakuman (13+ han) win count & conversion rate % (overall & per category!)
  - Mangan+ (4+ han) win rate %, total win rate %, avg win points, deal-in rate %
  - Dead-End Pivot Rate: on hands where `ym_viable` flipped from True -> False mid-hand,
    measures avoid-dealin rate % and recovery win rate %!
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inhuman.neural_archetypes import CrossArchArchetypePool, sample_test_table_specs
from inhuman.v02_policy import InhumanV02Config, InhumanV02Policy
from inhuman.v03_policy import InhumanV03Config, InhumanV03YakumanPolicy
from inhuman.yakuman_features import (
    YAKUMAN_SEED_KINDS,
    encode_yakuman_features,
    generate_enriched_yakuman_wall,
)


def _ym_arena_worker(args: tuple[int, list[int], int, str, str]) -> list[dict[str, Any]]:
    wid, hand_ids, base_seed, kind_model, v03_ckpt = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)

    from env.riichi_env import RiichiMahjongEnv

    opp_pool = CrossArchArchetypePool(strength=1.30, temperature=0.85, seed=base_seed + 50000 + wid * 3571)
    if kind_model == "mortal_ref":
        pol = opp_pool.res_bb.teacher
    elif kind_model == "v02_optimal":
        pol = InhumanV02Policy(InhumanV02Config.optimal(seed=base_seed + wid * 7919))
    elif kind_model == "v03_yakuman":
        pol = InhumanV03YakumanPolicy(InhumanV03Config(ckpt=v03_ckpt, seed=base_seed + wid * 7919))
    else:
        raise ValueError(f"Unknown model kind: {kind_model}")

    recs = []
    for hid in hand_ids:
        ym_kind = YAKUMAN_SEED_KINDS[hid % len(YAKUMAN_SEED_KINDS)]
        seat = hid % 4
        wall = generate_enriched_yakuman_wall(base_seed + hid * 97, target_seat=seat, oya=0, kind=ym_kind)
        env = RiichiMahjongEnv(max_kyoku=1, seed=base_seed + hid * 1009)
        a, m = env.reset(fixed_walls=[wall, wall])
        opp_sp = sample_test_table_specs(hid, base_seed=base_seed)
        seat_map = {}
        k = 0
        for s in range(4):
            if s != seat:
                seat_map[s] = opp_sp[k]
                k += 1

        ever_viable = False
        turned_dead = False
        while not env.done:
            if a == seat:
                yg, _ = encode_yakuman_features(env, seat, m)
                if yg[1] > 0.5:
                    ever_viable = True
                elif ever_viable:
                    turned_dead = True
                act = pol.act_batch([env], [a], [m])[0]
            else:
                act = opp_pool.act_mixed_batch([seat_map[a]], [env], [a], [m])[0]
            a, m, done, info = env.step(act)
            if info.get("kyoku_ended"):
                out = info.get("outcome", {})
                won = int(out.get("winner", -1) == seat)
                han = int(out.get("han", 0)) if won else 0
                win_pts = float(out.get("deltas", [0, 0, 0, 0])[seat]) if won else 0.0
                dealt_in = int(out.get("loser", -1) == seat)
                recs.append(
                    {
                        "hid": hid,
                        "kind": ym_kind,
                        "won": won,
                        "han": han,
                        "ym_win": int(won and han >= 13),
                        "mangan_win": int(won and han >= 4),
                        "win_pts": win_pts,
                        "dealt_in": dealt_in,
                        "turned_dead": int(turned_dead),
                    }
                )
                break
        opp_pool.reset_episode(id(env))
        if hasattr(pol, "reset_episode"):
            pol.reset_episode(id(env))
    return recs


def summarize_ym_recs(recs: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = max(1, len(recs))
    ym_w = sum(r["ym_win"] for r in recs)
    mg_w = sum(r["mangan_win"] for r in recs)
    an_w = sum(r["won"] for r in recs)
    di = sum(r["dealt_in"] for r in recs)
    wpts = sum(r["win_pts"] for r in recs) / max(1, an_w)

    dead_recs = [r for r in recs if r["turned_dead"]]
    n_dead = len(dead_recs)
    dead_safe = sum(1 for r in dead_recs if not r["dealt_in"]) / max(1, n_dead)
    dead_win = sum(1 for r in dead_recs if r["won"]) / max(1, n_dead)

    by_kind = {}
    for k in YAKUMAN_SEED_KINDS:
        kr = [r for r in recs if r["kind"] == k]
        by_kind[k] = {
            "hands": len(kr),
            "ym_wins": sum(r["ym_win"] for r in kr),
            "ym_conv_rate": round(sum(r["ym_win"] for r in kr) / max(1, len(kr)), 4),
        }

    return {
        "label": label,
        "hands": len(recs),
        "ym_wins": ym_w,
        "ym_conv_rate": round(ym_w / n, 4),
        "mangan_rate": round(mg_w / n, 4),
        "win_rate": round(an_w / n, 4),
        "avg_win_pts": round(wpts, 1),
        "deal_in_rate": round(di / n, 4),
        "dead_end_hands": n_dead,
        "dead_end_avoid_dealin_rate": round(dead_safe, 4),
        "dead_end_recovery_win_rate": round(dead_win, 4),
        "by_kind": by_kind,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v03-ckpt", type=str, default="/data3/whn/mahjong_art/runs/inhuman_v03/inhuman_v03_top1_yakuman_best.pt")
    parser.add_argument("--num-hands", type=int, default=400)
    parser.add_argument("--base-seed", type=int, default=970000)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--out", type=str, default="/data3/whn/mahjong_art/runs/inhuman_v03/yakuman_conversion_400h.json")
    args = parser.parse_args()

    out_all = {}
    for mk, lbl in (
        ("mortal_ref", "Ref: Mortal-v4 (argmax)"),
        ("v02_optimal", "Inhuman-v0.2 (Optimal)"),
        ("v03_yakuman", "Inhuman-v0.3 (Top1-Yakuman)"),
    ):
        t0 = time.perf_counter()
        nw = max(1, min(args.workers, args.num_hands))
        chunks = [[] for _ in range(nw)]
        for h in range(args.num_hands):
            chunks[h % nw].append(h)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=nw) as pool:
            parts = pool.map(_ym_arena_worker, [(w, chunks[w], args.base_seed, mk, args.v03_ckpt) for w in range(nw)])
        recs = [r for p in parts for r in p]
        s = summarize_ym_recs(recs, lbl)
        s["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        out_all[mk] = s
        print(
            f"[{lbl}] {s['hands']}h ({s['elapsed_sec']}s) | "
            f"Yakuman={s['ym_wins']}/{s['hands']} ({s['ym_conv_rate']*100:.2f}%) | "
            f"Mangan+={s['mangan_rate']*100:.1f}% | Win={s['win_rate']*100:.1f}%({s['avg_win_pts']:.0f}) | "
            f"DealIn={s['deal_in_rate']*100:.1f}% | DeadEndSafe={s['dead_end_avoid_dealin_rate']*100:.1f}% (n={s['dead_end_hands']})",
            flush=True,
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_all, indent=2))
    print("Saved Yakuman conversion report:", args.out, flush=True)


if __name__ == "__main__":
    main()
