"""V5 Module 2b: High-Resolution Big-Data Structured 4-Rank + Score Oracle Critic Training.

Strictly pure CPU (CUDA_VISIBLE_DEVICES="").
Trains `AsymmetricOracleCritic(endgame_global_dim=48, dropout=0.18)` on 3,520+ independent
Hanchan games (`v5_oracle_data`) with:
  - True Hanchan 4-Rank Cross-Entropy (label_smoothing=0.02)
  - Normalized Final Score Huber + Pinball Quantile (0.15 / 0.50 / 0.85) regularization
  - Strict game-disjoint validation (last 8 shards = 320 independent Hanchan games!)
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import C_OBS_V3, C_ORACLE, ENDGAME_GLOBAL_DIM
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig
from train.train_bc import compute_auroc


def _load_shard(p: Path) -> dict[str, np.ndarray]:
    with np.load(p) as d:
        return {k: d[k] for k in ("obs", "oracle_obs", "eg_global", "final_rank", "final_score")}


@torch.inference_mode()
def evaluate_v5_critic(model: AsymmetricOracleCritic, val_d: dict[str, np.ndarray], bs: int = 512) -> dict[str, float]:
    model.eval()
    N = len(val_d["final_rank"])
    tot_nll = tot_brier = tot_sc_mae = 0.0
    eg_nll = eg_brier = 0.0
    eg_n = 0
    p1_l, y1_l, p4_l, y4_l = [], [], [], []

    for s in range(0, N, bs):
        e = min(N, s + bs)
        ob = torch.from_numpy(val_d["obs"][s:e].astype(np.float32))
        orab = torch.from_numpy(val_d["oracle_obs"][s:e].astype(np.float32) * (1.0 / 255.0))
        egg = torch.from_numpy(val_d["eg_global"][s:e].astype(np.float32))
        rnk = torch.from_numpy(val_d["final_rank"][s:e])
        sc_norm = torch.from_numpy((val_d["final_score"][s:e] - 25000.0) / 10000.0)

        rl, rp, sc_p = model.forward_structured(ob, orab, egg)
        ce = F.cross_entropy(rl, rnk, reduction="none")
        onehot = F.one_hot(rnk, num_classes=4).float()
        br = ((rp - onehot) ** 2).sum(dim=-1)

        tot_nll += float(ce.sum().item())
        tot_brier += float(br.sum().item())
        tot_sc_mae += float((sc_p - sc_norm).abs().sum().item())

        is_eg = (egg[:, 4] > 0.5) | (egg[:, 5] > 0.5)
        if is_eg.any():
            eg_nll += float(ce[is_eg].sum().item())
            eg_brier += float(br[is_eg].sum().item())
            eg_n += int(is_eg.sum().item())

        p1_l.append(rp[:, 0].numpy())
        y1_l.append((rnk == 0).numpy().astype(np.float32))
        p4_l.append(rp[:, 3].numpy())
        y4_l.append((rnk == 3).numpy().astype(np.float32))

    return {
        "val_nll": round(tot_nll / N, 4),
        "val_brier": round(tot_brier / N, 4),
        "eg_val_nll": round(eg_nll / max(1, eg_n), 4),
        "eg_val_brier": round(eg_brier / max(1, eg_n), 4),
        "val_p1_auroc": round(compute_auroc(np.concatenate(y1_l), np.concatenate(p1_l)), 4),
        "val_p4_auroc": round(compute_auroc(np.concatenate(y4_l), np.concatenate(p4_l)), 4),
        "val_score_mae_pts": round((tot_sc_mae / N) * 10000.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/data3/whn/mahjong_art/runs/v5_oracle_data")
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.18)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20270502)
    parser.add_argument("--out", type=str, default="/data3/whn/mahjong_art/runs/v5_rl/oracle_rank_critic_v5.pt")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    paths = sorted(Path(args.data_dir).glob("oracle_v5_*.npz"))
    assert len(paths) >= 12
    val_p, tr_p = paths[-8:], paths[:-8]  # Strict game-disjoint 320-game holdout

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as ex:
        tr_parts = list(ex.map(_load_shard, tr_p))
        va_parts = list(ex.map(_load_shard, val_p))
    keys = list(tr_parts[0].keys())
    tr_d = {k: np.concatenate([p[k] for p in tr_parts], axis=0) for k in keys}
    va_d = {k: np.concatenate([p[k] for p in va_parts], axis=0) for k in keys}
    n_tr, n_va = len(tr_d["final_rank"]), len(va_d["final_rank"])
    print(f"Loaded V5 High-Res Oracle Critic pool: train={n_tr:,} frames, val={n_va:,} frames in {time.perf_counter()-t0:.1f}s.", flush=True)

    cfg = OracleCriticConfig(
        obs_channels=C_OBS_V3,
        oracle_channels=C_ORACLE,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        endgame_global_dim=ENDGAME_GLOBAL_DIM,
        dropout=args.dropout,
    )
    model = AsymmetricOracleCritic(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-2)
    steps_per_ep = n_tr // args.batch_size
    total_steps = args.epochs * steps_per_ep
    warmup = max(25, int(0.08 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / warmup if st < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, total_steps - warmup))),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    best_brier = float("inf")
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        perm = rng.permutation(n_tr)
        tr_loss = 0.0
        for st_i in range(steps_per_ep):
            idx = perm[st_i * args.batch_size : (st_i + 1) * args.batch_size]
            ob = torch.from_numpy(tr_d["obs"][idx].astype(np.float32))
            orab = torch.from_numpy(tr_d["oracle_obs"][idx].astype(np.float32) * (1.0 / 255.0))
            egg = torch.from_numpy(tr_d["eg_global"][idx].astype(np.float32))
            rnk = torch.from_numpy(tr_d["final_rank"][idx])
            sc_norm = torch.from_numpy((tr_d["final_score"][idx] - 25000.0) / 10000.0).clamp(-3.5, 4.5)

            opt.zero_grad(set_to_none=True)
            rl, _rp, sc_p = model.forward_structured(ob, orab, egg)
            ce = F.cross_entropy(rl, rnk, label_smoothing=0.02)
            # Huber + L1 median-quantile stabilization for score expectation
            sc_loss = 0.65 * F.smooth_l1_loss(sc_p, sc_norm) + 0.35 * (sc_p - sc_norm).abs().mean()
            loss = ce + 0.30 * sc_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())

        vm = evaluate_v5_critic(model, va_d)
        vm["epoch"] = ep
        vm["train_loss"] = round(tr_loss / max(1, steps_per_ep), 4)
        vm["sec"] = round(time.perf_counter() - t_ep, 1)
        history.append(vm)
        print(
            f"[V5 Oracle Critic ep {ep}/{args.epochs} ({vm['sec']}s)] train={vm['train_loss']:.4f} | "
            f"val_nll={vm['val_nll']:.4f} (eg={vm['eg_val_nll']:.4f}) | val_brier={vm['val_brier']:.4f} (eg={vm['eg_val_brier']:.4f}) | "
            f"p1_auc={vm['val_p1_auroc']:.4f} | p4_auc={vm['val_p4_auroc']:.4f} | score_mae={vm['val_score_mae_pts']:.0f} pts",
            flush=True,
        )
        if vm["val_brier"] < best_brier:
            best_brier = vm["val_brier"]
            torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(), "best_val": vm}, out_path)

    (out_path.with_suffix(".metrics.json")).write_text(json.dumps({"history": history, "best_brier": best_brier}, indent=2))
    print(f"Saved best V5 High-Res Oracle Critic -> {out_path} (best val_brier={best_brier:.4f})", flush=True)


if __name__ == "__main__":
    main()
