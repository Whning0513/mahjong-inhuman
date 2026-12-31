"""Step 1: Controlled Supervised Learning (BC) Ablation Suite.

Compares Baseline 1D-ResNet vs Algebraic Relational Transformer (ART) variants on identical
game-split train/val datasets, identical optimizer/scheduler/seed, and matched parameter counts.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataset import MahjongDecisionDataset, generate_expert_dataset
from models.algebraic_rel import ALL_S3_PERMS, permute_actions_s3, permute_event_tiles_s3, permute_obs_s3
from models.art_net import AlgebraicRelationalTransformer, ARTConfig
from models.baseline_resnet import MortalResNetBaseline, ResNetConfig
from models.oracle_critic import c51_project_targets


def build_model(arch: str, in_channels: int = 128, use_aux_probes: bool = True, scale: str = "base") -> nn.Module:
    if scale == "small":
        # Tightly parameter-matched ~0.78M-param configs for fast CPU ablations
        if arch == "resnet":
            return MortalResNetBaseline(
                ResNetConfig(
                    in_channels=in_channels,
                    conv_channels=112,
                    num_blocks=6,
                    latent_dim=192,
                    use_aux_probes=use_aux_probes,
                )
            )
        if arch == "resnet_matched":
            # Strictly matched to ART-Small (~1.03M params)
            return MortalResNetBaseline(
                ResNetConfig(
                    in_channels=in_channels,
                    conv_channels=128,
                    num_blocks=6,
                    latent_dim=224,
                    use_aux_probes=use_aux_probes,
                )
            )
        if arch == "art":
            return AlgebraicRelationalTransformer(
                ARTConfig(
                    in_channels=in_channels,
                    d_model=128,
                    num_layers=4,
                    num_heads=4,
                    ffn_mult=2.2,
                    use_graph_branch=True,
                    use_event_stream=False,
                    use_aux_probes=use_aux_probes,
                )
            )
        if arch == "art_no_graph":
            return AlgebraicRelationalTransformer(
                ARTConfig(
                    in_channels=in_channels,
                    d_model=128,
                    num_layers=4,
                    num_heads=4,
                    ffn_mult=2.2,
                    use_graph_branch=False,
                    use_event_stream=False,
                    use_aux_probes=use_aux_probes,
                )
            )
        if arch == "art_dual":
            return AlgebraicRelationalTransformer(
                ARTConfig(
                    in_channels=in_channels,
                    d_model=128,
                    num_layers=4,
                    num_heads=4,
                    ffn_mult=2.2,
                    use_graph_branch=True,
                    use_event_stream=True,
                    use_aux_probes=use_aux_probes,
                )
            )
        raise ValueError(f"Unknown arch: {arch}")

    if arch == "resnet":
        # Parameter-matched to ART (~2.26M params)
        return MortalResNetBaseline(
            ResNetConfig(
                in_channels=in_channels,
                conv_channels=192,
                num_blocks=8,
                latent_dim=256,
                use_aux_probes=use_aux_probes,
            )
        )
    if arch == "art":
        # Pure (B, C, 34) drop-in ART with Algebraic Graph Branch (~2.26M params, matched to ResNet)
        return AlgebraicRelationalTransformer(
            ARTConfig(
                in_channels=in_channels,
                d_model=160,
                num_layers=6,
                num_heads=5,
                ffn_mult=2.4,
                use_graph_branch=True,
                use_event_stream=False,
                use_aux_probes=use_aux_probes,
            )
        )
    if arch == "art_no_graph":
        # ART without Algebraic Graph Conv (ablation, ~2.12M params)
        return AlgebraicRelationalTransformer(
            ARTConfig(
                in_channels=in_channels,
                d_model=160,
                num_layers=6,
                num_heads=5,
                ffn_mult=2.4,
                use_graph_branch=False,
                use_event_stream=False,
                use_aux_probes=use_aux_probes,
            )
        )
    if arch == "art_dual":
        # Dual-Axis ART with Event Stream -> Tile Stream Algebraic Cross-Attention (~2.53M params)
        return AlgebraicRelationalTransformer(
            ARTConfig(
                in_channels=in_channels,
                d_model=160,
                num_layers=6,
                num_heads=5,
                ffn_mult=2.4,
                use_graph_branch=True,
                use_event_stream=True,
                use_aux_probes=use_aux_probes,
            )
        )
    raise ValueError(f"Unknown arch: {arch}")


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast exact rank-based AUROC without sklearn dependency."""
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_losses(
    out,
    batch: dict[str, torch.Tensor],
    value_support: torch.Tensor,
    aux_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    action = batch["action"]
    ce_loss = F.cross_entropy(out.policy_logits, action)

    # C51 Distributional Rank-Utility Critic loss
    target_dist = c51_project_targets(batch["rank_utility"], value_support)
    log_probs = F.log_softmax(out.dist_value_logits, dim=-1)
    c51_loss = -(target_dist * log_probs).sum(dim=-1).mean()
    rank_loss = F.cross_entropy(out.rank_logits, batch["final_rank"])

    total = ce_loss + 0.20 * c51_loss + 0.15 * rank_loss
    stats = {
        "ce": float(ce_loss.item()),
        "c51": float(c51_loss.item()),
        "rank_ce": float(rank_loss.item()),
    }

    if aux_weight > 0 and out.risk_logits is not None:
        # Weight positive deal-in risk higher because immediate ron events are sparse (~2-5%)
        pos_w = torch.tensor(6.0, device=action.device, dtype=out.risk_logits.dtype)
        risk_bce = F.binary_cross_entropy_with_logits(
            out.risk_logits, batch["deal_in_risk"], pos_weight=pos_w
        )
        risk_pts_loss = F.smooth_l1_loss(out.risk_pts, batch["deal_in_pts"])
        tenpai_bce = F.binary_cross_entropy_with_logits(
            out.belief_tenpai_logits, batch["opp_tenpai"]
        )
        hand_bce = F.binary_cross_entropy_with_logits(
            out.belief_hand_logits, batch["opp_hand"]
        )
        aux_total = risk_bce + 0.5 * risk_pts_loss + tenpai_bce + hand_bce
        total = total + aux_weight * aux_total
        stats["risk_bce"] = float(risk_bce.item())
        stats["tenpai_bce"] = float(tenpai_bce.item())

    return total, stats


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, dtype: torch.dtype, use_events: bool) -> dict[str, float]:
    model.eval()
    total_ce = 0.0
    total_top1 = 0
    total_top2 = 0
    total_n = 0
    total_val_mse = 0.0
    total_rank_ce = 0.0
    tenpai_correct = 0
    tenpai_total = 0

    risk_trues = []
    risk_probs = []
    t_infer = 0.0
    n_batches = 0

    for batch in loader:
        obs = batch["obs"].to(device, non_blocking=True)
        mask = batch["legal_mask"].to(device, non_blocking=True)
        action = batch["action"].to(device, non_blocking=True)
        rank = batch["final_rank"].to(device, non_blocking=True)
        util = batch["rank_utility"].to(device, non_blocking=True)

        kwargs = {}
        if use_events:
            kwargs["event_feats"] = batch["event_feats"].to(device, non_blocking=True)
            kwargs["event_tiles"] = batch["event_tiles"].to(device, non_blocking=True)
            kwargs["event_mask"] = batch["event_mask"].to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            out = model(obs, legal_mask=mask, **kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_infer += time.perf_counter() - t0
        n_batches += 1

        B = action.shape[0]
        total_ce += float(F.cross_entropy(out.policy_logits.float(), action, reduction="sum").item())
        top2 = out.policy_logits.float().topk(k=2, dim=-1).indices
        total_top1 += int((top2[:, 0] == action).sum().item())
        total_top2 += int(((top2[:, 0] == action) | (top2[:, 1] == action)).sum().item())
        total_val_mse += float(F.mse_loss(out.value.float(), util, reduction="sum").item())
        total_rank_ce += float(F.cross_entropy(out.rank_logits.float(), rank, reduction="sum").item())
        total_n += B

        if out.risk_logits is not None:
            # Evaluate deal-in risk strictly on tiles the player actually holds in hand (obs[:, 0, :] > 0.5)
            in_hand = (obs[:, 0, :] > 0.5).cpu().numpy()
            probs = torch.sigmoid(out.risk_logits.float()).cpu().numpy()
            trues = batch["deal_in_risk"].numpy()
            risk_trues.append(trues[in_hand])
            risk_probs.append(probs[in_hand])
            t_pred = (torch.sigmoid(out.belief_tenpai_logits.float()) > 0.5).cpu()
            t_true = batch["opp_tenpai"] > 0.5
            tenpai_correct += int((t_pred == t_true).sum().item())
            tenpai_total += int(t_true.numel())

    metrics = {
        "val_ce": total_ce / total_n,
        "val_top1": total_top1 / total_n,
        "val_top2": total_top2 / total_n,
        "val_value_mse": total_val_mse / total_n,
        "val_rank_ce": total_rank_ce / total_n,
        "infer_ms_per_batch": (t_infer / max(1, n_batches)) * 1000.0,
        "infer_samples_per_sec": total_n / max(1e-6, t_infer),
    }
    if risk_trues:
        yt = np.concatenate(risk_trues)
        yp = np.concatenate(risk_probs)
        metrics["val_risk_auroc"] = compute_auroc(yt, yp)
        metrics["val_risk_brier"] = float(np.mean((yp - yt) ** 2))
        metrics["val_tenpai_acc"] = tenpai_correct / max(1, tenpai_total)
    return metrics


def train_single(args: argparse.Namespace, arch: str, data_path: Path) -> dict:
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu" if args.cpu_only or not torch.cuda.is_available() else "cuda")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    train_ds = MahjongDecisionDataset(data_path, split="train", val_ratio=0.15)
    val_ds = MahjongDecisionDataset(data_path, split="val", val_ratio=0.15)
    if args.max_train_samples > 0 and len(train_ds) > args.max_train_samples:
        train_ds = torch.utils.data.Subset(train_ds, list(range(args.max_train_samples)))
    if args.max_val_samples > 0 and len(val_ds) > args.max_val_samples:
        val_ds = torch.utils.data.Subset(val_ds, list(range(args.max_val_samples)))

    pin = device.type == "cuda"
    n_workers = 0 if device.type == "cpu" else 2
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=n_workers, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=n_workers, pin_memory=pin)

    model = build_model(arch, in_channels=128, use_aux_probes=(args.aux_weight > 0), scale=args.scale).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    use_events = arch == "art_dual"

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(10, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))

    history = []
    best_val_ce = float("inf")
    best_state = None
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_ce = 0.0
        n_steps = 0
        for batch in train_loader:
            obs = batch["obs"].to(device, non_blocking=True)
            mask = batch["legal_mask"].to(device, non_blocking=True)
            action = batch["action"].to(device, non_blocking=True)
            # Optional S3 suit augmentation (only fair if toggled identically; off by default to expose native equivariance!)
            if args.s3_aug:
                perm = ALL_S3_PERMS[int(np.random.randint(6))]
                obs = permute_obs_s3(obs, perm)
                mask = permute_actions_s3(mask, perm)
                # Map target action index under gather perm
                inv_act = torch.empty(46, dtype=torch.long, device=device)
                from models.algebraic_rel import suit_perm_action_indices
                g_idx = suit_perm_action_indices(perm, 46).to(device)
                inv_act[g_idx] = torch.arange(46, device=device)
                action = inv_act[action]
                batch = dict(batch)
                batch["action"] = action
                batch["deal_in_risk"] = permute_obs_s3(batch["deal_in_risk"].to(device), perm)
                batch["deal_in_pts"] = permute_obs_s3(batch["deal_in_pts"].to(device), perm)
                batch["opp_hand"] = permute_obs_s3(batch["opp_hand"].to(device), perm)
                if use_events:
                    batch["event_tiles"] = permute_event_tiles_s3(batch["event_tiles"].to(device), perm)
            else:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                batch["action"] = action

            kwargs = {}
            if use_events:
                kwargs["event_feats"] = batch["event_feats"].to(device, non_blocking=True)
                kwargs["event_tiles"] = batch["event_tiles"].to(device, non_blocking=True)
                kwargs["event_mask"] = batch["event_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                out = model(obs, legal_mask=mask, **kwargs)
                loss, st = compute_losses(out, batch, model.value_support, aux_weight=args.aux_weight)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ep_ce += st["ce"]
            n_steps += 1

        val_m = evaluate(model, val_loader, device, dtype, use_events)
        val_m["epoch"] = epoch
        val_m["train_ce"] = ep_ce / max(1, n_steps)
        history.append(val_m)

        if val_m["val_ce"] < best_val_ce:
            best_val_ce = val_m["val_ce"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(
            f"[{arch:12s}] ep={epoch:02d}/{args.epochs} | train_ce={val_m['train_ce']:.4f} | "
            f"val_ce={val_m['val_ce']:.4f} | top1={val_m['val_top1']*100:5.2f}% | "
            f"top2={val_m['val_top2']*100:5.2f}% | risk_auroc={val_m.get('val_risk_auroc', float('nan')):.4f} | "
            f"tenpai_acc={val_m.get('val_tenpai_acc', 0)*100:5.2f}%"
        )

    elapsed = time.perf_counter() - t_start
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{arch}.pt"
    torch.save({"arch": arch, "state_dict": best_state, "args": vars(args)}, ckpt_path)

    best_ep = min(history, key=lambda x: x["val_ce"])
    summary = {
        "arch": arch,
        "params": n_params,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_time_sec": round(elapsed, 2),
        "best": best_ep,
        "history": history,
        "ckpt_path": str(ckpt_path),
    }
    (out_dir / f"{arch}_metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/data3/whn/mahjong_art/runs/expert_160games.npz")
    parser.add_argument("--gen-games", type=int, default=160)
    parser.add_argument("--max-kyoku", type=int, default=8)
    parser.add_argument("--archs", type=str, default="resnet,art,art_no_graph,art_dual")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--aux-weight", type=float, default=0.25)
    parser.add_argument("--scale", type=str, default="base", choices=["small", "base"])
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--s3-aug", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/bc")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Generating {args.gen_games} full Hanchan expert games -> {data_path} ...")
        t0 = time.perf_counter()
        generate_expert_dataset(data_path, num_games=args.gen_games, max_kyoku=args.max_kyoku, seed=args.seed, num_workers=8)
        d = np.load(data_path)
        print(f"Generated {len(d['action'])} non-trivial decisions in {time.perf_counter()-t0:.1f}s.")

    summaries = []
    for arch in [a.strip() for a in args.archs.split(",") if a.strip()]:
        print(f"\n================ Training BC: {arch} ================")
        summaries.append(train_single(args, arch, data_path))

    print("\n================ BC ABLATION SUMMARY ================")
    print(f"{'Model':14s} | {'Params':>7s} | {'Val CE':>7s} | {'Top-1':>7s} | {'Top-2':>7s} | {'Risk AUC':>8s} | {'Tenpai%':>7s} | {'ms/B256':>7s}")
    print("-" * 82)
    for s in summaries:
        b = s["best"]
        print(
            f"{s['arch']:14s} | {s['params']/1e6:6.2f}M | {b['val_ce']:7.4f} | "
            f"{b['val_top1']*100:6.2f}% | {b['val_top2']*100:6.2f}% | "
            f"{b.get('val_risk_auroc', float('nan')):8.4f} | {b.get('val_tenpai_acc', 0)*100:6.2f}% | "
            f"{b['infer_ms_per_batch']:7.2f}"
        )

    out_summary = Path(args.out_dir) / "bc_ablation_summary.json"
    out_summary.write_text(json.dumps(summaries, indent=2))
    print(f"\nSaved summary -> {out_summary}")


if __name__ == "__main__":
    main()
