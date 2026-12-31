"""V4 Step 3a: Big-Data Pretraining of Structured 4-Rank Distribution + Score Oracle Critic.

Strictly pure CPU (CUDA_VISIBLE_DEVICES="").
Trains `AsymmetricOracleCritic` on the entire V4 DAgger Oracle pool (1,408+ independent Hanchan
games, hundreds of thousands of real states -> ZERO small-sample overfitting!) using:
  - True Hanchan final rank Cross-Entropy (0.65)
  - Mortal `aux_net` soft 4-rank KL supervision (0.35)
  - Normalized final score SmoothL1 regression (0.25)

Tracks Val 4-Rank NLL, Val 4-Rank Brier Score, Val 4th-Place AUROC, and Val Score MAE,
saving the best checkpoint for modular V4 Avoid-4 / First-Place RL.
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

from env.obs_encoder import C_OBS_V3, C_ORACLE
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig
from train.train_bc import compute_auroc


def _load_oracle_shard(p: Path) -> dict[str, np.ndarray]:
    keys = ["obs", "oracle_obs", "final_rank", "final_score", "mortal_rank_logits"]
    with np.load(p) as d:
        return {k: d[k] for k in keys}


@torch.inference_mode()
def evaluate_oracle_critic(model: AsymmetricOracleCritic, val_d: dict[str, np.ndarray], bs: int = 512) -> dict[str, float]:
    model.eval()
    N = len(val_d["final_rank"])
    tot_nll = 0.0
    tot_brier = 0.0
    tot_sc_mae = 0.0
    p4_list, y4_list = [], []

    for s in range(0, N, bs):
        e = min(N, s + bs)
        ob = torch.from_numpy(val_d["obs"][s:e].astype(np.float32))
        orab = torch.from_numpy(val_d["oracle_obs"][s:e].astype(np.float32) * (1.0 / 255.0))
        rnk = torch.from_numpy(val_d["final_rank"][s:e])
        sc_norm = torch.from_numpy((val_d["final_score"][s:e] - 25000.0) / 10000.0)

        rl, rp, sc_p = model.forward_structured(ob, orab)
        tot_nll += float(F.cross_entropy(rl, rnk, reduction="sum").item())
        onehot = F.one_hot(rnk, num_classes=4).float()
        tot_brier += float(((rp - onehot) ** 2).sum(dim=-1).sum().item())
        tot_sc_mae += float((sc_p - sc_norm).abs().sum().item())
        p4_list.append(rp[:, 3].numpy())
        y4_list.append((rnk == 3).numpy().astype(np.float32))

    return {
        "val_nll": round(tot_nll / N, 4),
        "val_brier": round(tot_brier / N, 4),
        "val_p4_auroc": round(compute_auroc(np.concatenate(y4_list), np.concatenate(p4_list)), 4),
        "val_score_mae_pts": round((tot_sc_mae / N) * 10000.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dagger-dir", type=str, default="/data3/whn/mahjong_art/runs/v4_dagger_data")
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--out", type=str, default="/data3/whn/mahjong_art/runs/v4_rl/oracle_rank_critic_v4.pt")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    paths = sorted(Path(args.dagger_dir).glob("dagger_*.npz"))
    assert len(paths) >= 10
    val_p, tr_p = paths[-8:], paths[:-8]  # Strict game-disjoint ~91%/9% shard split

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as ex:
        tr_parts = list(ex.map(_load_oracle_shard, tr_p))
        va_parts = list(ex.map(_load_oracle_shard, val_p))
    keys = list(tr_parts[0].keys())
    tr_d = {k: np.concatenate([p[k] for p in tr_parts], axis=0) for k in keys}
    va_d = {k: np.concatenate([p[k] for p in va_parts], axis=0) for k in keys}
    n_tr, n_va = len(tr_d["final_rank"]), len(va_d["final_rank"])
    print(f"Loaded Structured Oracle Critic pool: train={n_tr:,} frames, val={n_va:,} frames in {time.perf_counter()-t0:.1f}s.", flush=True)

    cfg = OracleCriticConfig(
        obs_channels=C_OBS_V3, oracle_channels=C_ORACLE, d_model=args.d_model, num_layers=args.num_layers, num_heads=args.num_heads
    )
    model = AsymmetricOracleCritic(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    steps_per_ep = n_tr // args.batch_size
    total_steps = args.epochs * steps_per_ep
    warmup = max(20, int(0.08 * total_steps))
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
            rnk = torch.from_numpy(tr_d["final_rank"][idx])
            sc_norm = torch.from_numpy((tr_d["final_score"][idx] - 25000.0) / 10000.0).clamp(-3.5, 4.5)
            m_rlog = torch.from_numpy(tr_d["mortal_rank_logits"][idx].astype(np.float32))

            opt.zero_grad(set_to_none=True)
            rl, _rp, sc_p = model.forward_structured(ob, orab)
            ce_true = F.cross_entropy(rl, rnk)
            p_mortal_rank = F.softmax(m_rlog, dim=-1)
            kl_soft = -(p_mortal_rank * F.log_softmax(rl, dim=-1)).sum(dim=-1).mean()
            sc_loss = F.smooth_l1_loss(sc_p, sc_norm)
            loss = 0.65 * ce_true + 0.35 * kl_soft + 0.25 * sc_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())

        vm = evaluate_oracle_critic(model, va_d)
        vm["epoch"] = ep
        vm["train_loss"] = round(tr_loss / max(1, steps_per_ep), 4)
        vm["sec"] = round(time.perf_counter() - t_ep, 1)
        history.append(vm)
        print(
            f"[Oracle Rank Critic ep {ep}/{args.epochs} ({vm['sec']}s)] train={vm['train_loss']:.4f} | "
            f"val_nll={vm['val_nll']:.4f} | val_brier={vm['val_brier']:.4f} | "
            f"p4_auroc={vm['val_p4_auroc']:.4f} | score_mae={vm['val_score_mae_pts']:.0f} pts",
            flush=True,
        )
        if vm["val_brier"] < best_brier:
            best_brier = vm["val_brier"]
            torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(), "best_val": vm}, out_path)

    (out_path.with_suffix(".metrics.json")).write_text(json.dumps({"history": history, "best_brier": best_brier}, indent=2))
    print(f"Saved best Structured Oracle Rank Critic -> {out_path} (best val_brier={best_brier:.4f})")


if __name__ == "__main__":
    main()
