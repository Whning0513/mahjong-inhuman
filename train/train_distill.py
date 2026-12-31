"""Module 3: Group-Equivariant Q-Distillation from True Mortal v4 into compact ART-Mid.

Strictly pure CPU (forces CUDA_VISIBLE_DEVICES="").
Trains strictly S3-equivariant `ART-Mid` (C=144, d=168, 6L, 6H, AlgebraicGraphConv, optional
Dual-Axis Event Stream) on true Mortal v4's full 46-dim legal Q/Advantage vectors, plus:
  - Soft-label KL distillation (T=0.5) + Advantage MSE + Top-1 CE
  - C51 Distributional Hanchan Rank-Utility Critic + Mortal aux_net rank KL
  - Immediate Deal-in Risk + Opponent Tenpai + Opponent Concealed Hand calibration probes
Because ART-Mid is strictly S3-equivariant while Mortal v4 is not, minimizing Q/KL loss
projects Mortal v4 onto the S3-symmetric orbit (Group-Equivariant Denoising Distillation).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import C_OBS_V2
from models.art_net import AlgebraicRelationalTransformer, ARTConfig
from models.oracle_critic import c51_project_targets
from train.train_bc import compute_auroc


def build_art_mid(use_event_stream: bool = False, in_channels: int = C_OBS_V2, d_model: int = 168, num_layers: int = 6, num_heads: int = 6) -> AlgebraicRelationalTransformer:
    return AlgebraicRelationalTransformer(
        ARTConfig(
            in_channels=in_channels,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_mult=2.4,
            dropout=0.0,
            action_dim=46,
            num_atoms=51,
            use_graph_branch=True,
            use_event_stream=use_event_stream,
            event_feat_dim=16,
            use_aux_probes=True,
        )
    )


class MortalDistillDataset(Dataset):
    """Loads sharded .npz files produced by data/distill_producer.py with strict game-ID split."""

    def __init__(self, shard_dir: str | Path, split: str = "train", val_ratio: float = 0.12, max_samples: int = 0):
        shard_paths = sorted(Path(shard_dir).glob("shard_*.npz"))
        assert shard_paths, f"No shard_*.npz found in {shard_dir}"
        keys = [
            "obs", "legal_mask", "mortal_q", "mortal_v", "mortal_rank_logits", "mortal_top1",
            "event_feats", "event_tiles", "event_mask",
            "deal_in_risk", "deal_in_pts", "opp_tenpai", "opp_hand",
            "final_rank", "rank_utility", "game_id",
        ]
        buffers: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        for sp in shard_paths:
            d = np.load(sp)
            for k in keys:
                buffers[k].append(d[k])

        merged = {k: np.concatenate(buffers[k], axis=0) for k in keys}
        gids = merged["game_id"]
        uniq = np.unique(gids)
        n_val = max(1, int(round(len(uniq) * val_ratio)))
        val_set = set(uniq[-n_val:].tolist())
        keep = np.isin(gids, list(val_set)) if split == "val" else ~np.isin(gids, list(val_set))
        idx = np.flatnonzero(keep)
        if max_samples > 0 and len(idx) > max_samples:
            idx = idx[:max_samples]

        for k in keys:
            setattr(self, k, merged[k][idx])

    def __len__(self) -> int:
        return len(self.mortal_top1)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "obs": torch.from_numpy(self.obs[i].astype(np.float32)),
            "legal_mask": torch.from_numpy(self.legal_mask[i]),
            "mortal_q": torch.from_numpy(self.mortal_q[i].astype(np.float32)),
            "mortal_v": torch.tensor(float(self.mortal_v[i]), dtype=torch.float32),
            "mortal_rank_logits": torch.from_numpy(self.mortal_rank_logits[i].astype(np.float32)),
            "mortal_top1": torch.tensor(int(self.mortal_top1[i]), dtype=torch.long),
            "event_feats": torch.from_numpy(self.event_feats[i].astype(np.float32)),
            "event_tiles": torch.from_numpy(self.event_tiles[i].astype(np.int64)),
            "event_mask": torch.from_numpy(self.event_mask[i]),
            "deal_in_risk": torch.from_numpy(self.deal_in_risk[i].astype(np.float32)),
            "deal_in_pts": torch.from_numpy(self.deal_in_pts[i].astype(np.float32)),
            "opp_tenpai": torch.from_numpy(self.opp_tenpai[i].astype(np.float32)),
            "opp_hand": torch.from_numpy(self.opp_hand[i].astype(np.float32)),
            "final_rank": torch.tensor(int(self.final_rank[i]), dtype=torch.long),
            "rank_utility": torch.tensor(float(self.rank_utility[i]), dtype=torch.float32),
        }


def compute_distill_loss(
    out,
    batch: dict[str, torch.Tensor],
    value_support: torch.Tensor,
    temp_kl: float = 0.5,
    adv_weight: float = 0.25,
    ce_weight: float = 0.25,
    aux_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    mask = batch["legal_mask"]
    mask_f = mask.float()
    denom = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)

    # 1. Mortal Q -> centered legal Advantage + temperature soft policy distribution
    mq = batch["mortal_q"]
    mq_masked = mq.masked_fill(~mask, -1e9)
    p_teacher = F.softmax(mq_masked / temp_kl, dim=-1)
    log_p_student = F.log_softmax(out.policy_logits / temp_kl, dim=-1)
    # KL(p_teacher || p_student) scaled by temp^2 (Hinton distillation scaling)
    p_t_safe = p_teacher.clamp_min(1e-9)
    kl_loss = (p_teacher * (p_t_safe.log() - log_p_student.clamp_min(-30.0))).sum(dim=-1).mean() * (temp_kl ** 2)

    # 2. Advantage MSE on legal actions (projects Mortal's full 46-dim Q onto S3-equivariant ART!)
    mq_mean = (mq * mask_f).sum(dim=-1, keepdim=True) / denom
    mq_adv = (mq - mq_mean) * mask_f
    s_raw = out.raw_policy_logits
    s_mean = (s_raw * mask_f).sum(dim=-1, keepdim=True) / denom
    s_adv = (s_raw - s_mean) * mask_f
    # Clamp extreme illegal/huge negative Q tails gently via SmoothL1 for stability
    adv_loss = (F.smooth_l1_loss(s_adv, mq_adv, reduction="none") * mask_f).sum(dim=-1).div(denom.squeeze(-1)).mean()

    # 3. Sharp Top-1 anchor CE
    ce_loss = F.cross_entropy(out.policy_logits, batch["mortal_top1"])

    # 4. Distributional C51 Hanchan Rank-Utility + Mortal aux_net rank KL + true final rank CE
    tgt_dist = c51_project_targets(batch["rank_utility"], value_support)
    c51_loss = -(tgt_dist * F.log_softmax(out.dist_value_logits, dim=-1)).sum(dim=-1).mean()
    m_rank_p = F.softmax(batch["mortal_rank_logits"], dim=-1)
    rank_kl = -(m_rank_p * F.log_softmax(out.rank_logits, dim=-1)).sum(dim=-1).mean()
    rank_ce = F.cross_entropy(out.rank_logits, batch["final_rank"])

    total = kl_loss + adv_weight * adv_loss + ce_weight * ce_loss + 0.15 * c51_loss + 0.10 * rank_kl + 0.10 * rank_ce
    stats = {
        "kl": float(kl_loss.item()),
        "adv": float(adv_loss.item()),
        "ce": float(ce_loss.item()),
        "c51": float(c51_loss.item()),
    }

    # 5. Auxiliary calibration probes (deal-in risk, opp tenpai, opp concealed hand)
    if aux_weight > 0 and out.risk_logits is not None:
        pos_w = torch.tensor(6.0, dtype=out.risk_logits.dtype)
        risk_bce = F.binary_cross_entropy_with_logits(out.risk_logits, batch["deal_in_risk"], pos_weight=pos_w)
        risk_pts = F.smooth_l1_loss(out.risk_pts, batch["deal_in_pts"])
        tenpai_bce = F.binary_cross_entropy_with_logits(out.belief_tenpai_logits, batch["opp_tenpai"])
        hand_bce = F.binary_cross_entropy_with_logits(out.belief_hand_logits, batch["opp_hand"])
        total = total + aux_weight * (risk_bce + 0.5 * risk_pts + tenpai_bce + hand_bce)
        stats["risk_bce"] = float(risk_bce.item())

    return total, stats


@torch.inference_mode()
def evaluate_distill(model: nn.Module, loader: DataLoader, use_events: bool, temp_kl: float = 0.5) -> dict[str, float]:
    model.eval()
    tot_n = 0
    tot_top1 = 0
    tot_top2 = 0
    tot_kl = 0.0
    tot_ce = 0.0
    tot_adv_mae = 0.0
    tot_q_regret = 0.0
    tenpai_ok = 0
    tenpai_tot = 0
    risk_y, risk_p = [], []

    for batch in loader:
        obs = batch["obs"]
        mask = batch["legal_mask"]
        mq = batch["mortal_q"]
        top1 = batch["mortal_top1"]
        kwargs = {}
        if use_events:
            kwargs["event_feats"] = batch["event_feats"]
            kwargs["event_tiles"] = batch["event_tiles"]
            kwargs["event_mask"] = batch["event_mask"]

        out = model(obs, legal_mask=mask, **kwargs)
        B = top1.shape[0]
        tot_n += B

        # Agreement with true Mortal v4
        top2_idx = out.policy_logits.topk(k=2, dim=-1).indices
        pred1 = top2_idx[:, 0]
        tot_top1 += int((pred1 == top1).sum().item())
        tot_top2 += int(((pred1 == top1) | (top2_idx[:, 1] == top1)).sum().item())

        # Mean Mortal Q-regret: Q_mortal(top1) - Q_mortal(student_pred1) (>= 0, 0 = perfect!)
        mq_best = mq.gather(1, top1.unsqueeze(1)).squeeze(1)
        mq_chosen = mq.gather(1, pred1.unsqueeze(1)).squeeze(1)
        tot_q_regret += float((mq_best - mq_chosen).clamp_min(0.0).sum().item())

        tot_ce += float(F.cross_entropy(out.policy_logits, top1, reduction="sum").item())
        mq_masked = mq.masked_fill(~mask, -1e9)
        pt = F.softmax(mq_masked / temp_kl, dim=-1)
        lps = F.log_softmax(out.policy_logits / temp_kl, dim=-1)
        tot_kl += float((pt * (pt.clamp_min(1e-9).log() - lps.clamp_min(-30.0))).sum(dim=-1).sum().item())

        mask_f = mask.float()
        denom = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mq_adv = (mq - (mq * mask_f).sum(dim=-1, keepdim=True) / denom) * mask_f
        s_adv = (out.raw_policy_logits - (out.raw_policy_logits * mask_f).sum(dim=-1, keepdim=True) / denom) * mask_f
        tot_adv_mae += float(((s_adv - mq_adv).abs() * mask_f).sum(dim=-1).div(denom.squeeze(-1)).sum().item())

        if out.risk_logits is not None:
            in_hand = (obs[:, 0, :] > 0.5).numpy()
            risk_y.append(batch["deal_in_risk"].numpy()[in_hand])
            risk_p.append(torch.sigmoid(out.risk_logits).numpy()[in_hand])
            tp = torch.sigmoid(out.belief_tenpai_logits) > 0.5
            tt = batch["opp_tenpai"] > 0.5
            tenpai_ok += int((tp == tt).sum().item())
            tenpai_tot += int(tt.numel())

    metrics = {
        "val_mortal_top1": tot_top1 / tot_n,
        "val_mortal_top2": tot_top2 / tot_n,
        "val_q_regret": tot_q_regret / tot_n,
        "val_kl": tot_kl / tot_n,
        "val_ce": tot_ce / tot_n,
        "val_adv_mae": tot_adv_mae / tot_n,
    }
    if risk_y:
        metrics["val_risk_auroc"] = compute_auroc(np.concatenate(risk_y), np.concatenate(risk_p))
        metrics["val_tenpai_acc"] = tenpai_ok / max(1, tenpai_tot)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", type=str, default="/data3/whn/mahjong_art/runs/mortal_distill_data")
    parser.add_argument("--name", type=str, default="art_mid_dual")
    parser.add_argument("--use-events", action="store_true")
    parser.add_argument("--d-model", type=int, default=168)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--temp-kl", type=float, default=0.5)
    parser.add_argument("--aux-weight", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/distill")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ds = MortalDistillDataset(args.shard_dir, split="train", val_ratio=0.12, max_samples=args.max_train_samples)
    val_ds = MortalDistillDataset(args.shard_dir, split="val", val_ratio=0.12)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_art_mid(
        use_event_stream=args.use_events,
        in_channels=C_OBS_V2,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
    )
    if args.resume:
        r_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(r_ckpt["state_dict"], strict=True)
        print(f"Resumed weights from {args.resume}")
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"=== Group-Equivariant Q-Distillation: {args.name} | params={n_params/1e6:.2f}M | "
        f"events={args.use_events} | train={len(train_ds):,} | val={len(val_ds):,} | threads={args.threads} ==="
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup = max(10, int(0.06 * total_steps))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_regret = float("inf")
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t = time.perf_counter()
        ep_kl = 0.0
        ep_adv = 0.0
        n_b = 0
        for batch in train_loader:
            kwargs = {}
            if args.use_events:
                kwargs["event_feats"] = batch["event_feats"]
                kwargs["event_tiles"] = batch["event_tiles"]
                kwargs["event_mask"] = batch["event_mask"]

            optimizer.zero_grad(set_to_none=True)
            out = model(batch["obs"], legal_mask=batch["legal_mask"], **kwargs)
            loss, st = compute_distill_loss(
                out, batch, model.value_support, temp_kl=args.temp_kl, aux_weight=args.aux_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_kl += st["kl"]
            ep_adv += st["adv"]
            n_b += 1

        vm = evaluate_distill(model, val_loader, args.use_events, temp_kl=args.temp_kl)
        vm["epoch"] = ep
        vm["train_kl"] = ep_kl / max(1, n_b)
        vm["train_adv"] = ep_adv / max(1, n_b)
        vm["epoch_sec"] = round(time.perf_counter() - ep_t, 1)
        history.append(vm)

        if vm["val_q_regret"] < best_regret:
            best_regret = vm["val_q_regret"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(
            f"[{args.name:14s}] ep={ep:02d}/{args.epochs} ({vm['epoch_sec']:4.1f}s) | "
            f"mortal_top1={vm['val_mortal_top1']*100:5.2f}% | top2={vm['val_mortal_top2']*100:5.2f}% | "
            f"q_regret={vm['val_q_regret']:.4f} | val_kl={vm['val_kl']:.4f} | "
            f"risk_auc={vm.get('val_risk_auroc', float('nan')):.4f} | tenpai={vm.get('val_tenpai_acc', 0)*100:5.2f}%"
        )

    ckpt_path = out_dir / f"{args.name}.pt"
    cfg_dict = {
        "in_channels": C_OBS_V2,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "use_event_stream": args.use_events,
        "use_aux_probes": args.aux_weight > 0,
    }
    torch.save({"arch": "art_mid", "config": cfg_dict, "state_dict": best_state, "args": vars(args)}, ckpt_path)
    best_ep = min(history, key=lambda x: x["val_q_regret"])
    summary = {
        "name": args.name,
        "params": n_params,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "total_sec": round(time.perf_counter() - t0, 1),
        "best": best_ep,
        "history": history,
        "ckpt_path": str(ckpt_path),
    }
    (out_dir / f"{args.name}_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved best checkpoint -> {ckpt_path} (best q_regret={best_regret:.4f})")


if __name__ == "__main__":
    main()
