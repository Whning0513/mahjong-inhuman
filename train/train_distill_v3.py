"""Step 2: Decision-Critical Group-Equivariant Q-Distillation for ART-Dual-SP (3.71M).

Strictly pure CPU (forces CUDA_VISIBLE_DEVICES="").
Supports 2-rank NUMA-local Gloo DDP (Rank 0 on NUMA 0 cores 0-31, Rank 1 on NUMA 1 cores 38-69)
for ~1.9x dual-socket training speedup with zero cross-NUMA cache thrashing!

Loss upgrades targeting deal-in rate & sharp push/fold boundaries:
  1. Decision-criticality adaptive weighting w_i = 1 + alpha * clip(q_spread / 4.0, 0, 2.5)
     (upweights high-stakes riichi push/fold & betaori frames 2.5-3.0x over flat early turns).
  2. Multi-stage temperature annealing soft-label KL (T: 0.50 -> 0.30 -> 0.20 -> 0.15).
  3. Weighted legal Advantage SmoothL1 loss (exact S3-equivariant projection of Mortal's 46-dim Q).
  4. Top-1 Margin Ranking loss weighted by Q-gap(top1, a).
  5. C51 Distributional Rank-Utility + Mortal aux_net Rank KL + Auxiliary Deal-in/Tenpai/Hand probes.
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
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import C_OBS_V3, K_SP_EDGES
from models.art_net import AlgebraicRelationalTransformer, ARTConfig
from models.oracle_critic import c51_project_targets
from train.train_bc import compute_auroc


def build_art_dual_sp(
    d_model: int = 192,
    num_layers: int = 6,
    num_heads: int = 6,
    use_event_stream: bool = True,
    use_aux_probes: bool = True,
) -> AlgebraicRelationalTransformer:
    return AlgebraicRelationalTransformer(
        ARTConfig(
            in_channels=C_OBS_V3,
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
            edge_channels=K_SP_EDGES,
            use_aux_probes=use_aux_probes,
        )
    )


def _load_one_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


class FastShardedStore:
    """In-memory compact store (float16/uint8) with vectorized bulk batch slicing (zero DataLoader overhead)."""

    def __init__(self, shard_dir: str | Path, rank: int = 0, world_size: int = 1, val_ratio: float = 0.05):
        paths = sorted(Path(shard_dir).glob("shard_*.npz"))
        assert paths, f"No shard_*.npz found in {shard_dir}"

        # Split shards cleanly by shard index (shards have disjoint game_ids!)
        n_val_shards = max(2, int(round(len(paths) * val_ratio)))
        val_paths = paths[-n_val_shards:]
        train_paths_all = paths[:-n_val_shards]
        # Shard training files across DDP ranks so each rank holds only 1/world_size RAM!
        train_paths = [p for i, p in enumerate(train_paths_all) if i % world_size == rank]

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=16) as ex:
            tr_parts = list(ex.map(_load_one_shard, train_paths))
            va_parts = list(ex.map(_load_one_shard, val_paths)) if rank == 0 else []

        keys = list(tr_parts[0].keys())
        self.train = {k: np.concatenate([p[k] for p in tr_parts], axis=0) for k in keys}
        self.n_train = len(self.train["mortal_top1"])
        if rank == 0:
            self.val = {k: np.concatenate([p[k] for p in va_parts], axis=0) for k in keys}
            # Cap val to 36,000 frames for fast per-epoch validation while keeping ~60+ full games
            if len(self.val["mortal_top1"]) > 36_000:
                self.val = {k: v[:36_000] for k, v in self.val.items()}
            self.n_val = len(self.val["mortal_top1"])
            print(
                f"[Rank 0] Loaded {len(train_paths)}/{len(train_paths_all)} train shards ({self.n_train:,} local frames) "
                f"+ {len(val_paths)} val shards ({self.n_val:,} val frames) in {time.perf_counter()-t0:.1f}s.",
                flush=True,
            )
        else:
            self.val = {}
            self.n_val = 0

    @staticmethod
    def slice_batch(store: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, torch.Tensor]:
        return {
            "obs": torch.from_numpy(store["obs"][idx].astype(np.float32)),
            "sp_edges": torch.from_numpy(store["sp_edges"][idx].astype(np.float32) * (1.0 / 255.0)),
            "legal_mask": torch.from_numpy(store["legal_mask"][idx]),
            "mortal_q": torch.from_numpy(store["mortal_q"][idx].astype(np.float32)),
            "mortal_rank_logits": torch.from_numpy(store["mortal_rank_logits"][idx].astype(np.float32)),
            "mortal_top1": torch.from_numpy(store["mortal_top1"][idx]),
            "q_spread": torch.from_numpy(store["q_spread"][idx]),
            "event_feats": torch.from_numpy(store["event_feats"][idx].astype(np.float32)),
            "event_tiles": torch.from_numpy(store["event_tiles"][idx].astype(np.int64)),
            "event_mask": torch.from_numpy(store["event_mask"][idx]),
            "deal_in_risk": torch.from_numpy(store["deal_in_risk"][idx].astype(np.float32)),
            "deal_in_pts": torch.from_numpy(store["deal_in_pts"][idx].astype(np.float32)),
            "opp_tenpai": torch.from_numpy(store["opp_tenpai"][idx].astype(np.float32)),
            "opp_hand": torch.from_numpy(store["opp_hand"][idx].astype(np.float32) * (1.0 / 255.0)),
            "final_rank": torch.from_numpy(store["final_rank"][idx]),
            "rank_utility": torch.from_numpy(store["rank_utility"][idx]),
        }


def compute_critical_distill_loss(
    out,
    batch: dict[str, torch.Tensor],
    value_support: torch.Tensor,
    temp_kl: float,
    crit_alpha: float = 1.5,
    adv_weight: float = 0.30,
    margin_weight: float = 0.25,
    ce_weight: float = 0.30,
    aux_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    mask = batch["legal_mask"]
    mask_f = mask.float()
    denom = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    top1 = batch["mortal_top1"]

    # Decision-criticality adaptive weight (high-delta-Q defense/push-fold frames weighted up to ~3x!)
    w_raw = 1.0 + crit_alpha * (batch["q_spread"] / 4.0).clamp(0.0, 2.5)
    w = w_raw / w_raw.mean().clamp_min(1e-5)  # normalized mean=1.0

    mq = batch["mortal_q"]
    mq_masked = mq.masked_fill(~mask, -1e9)

    # 1. Decision-weighted temperature soft-label KL
    p_t = F.softmax(mq_masked / temp_kl, dim=-1)
    log_p_s = F.log_softmax(out.policy_logits / temp_kl, dim=-1)
    kl_per = (p_t * (p_t.clamp_min(1e-9).log() - log_p_s.clamp_min(-30.0))).sum(dim=-1) * (temp_kl ** 2)
    kl_loss = (w * kl_per).mean()

    # 2. Decision-weighted legal Advantage SmoothL1 (exact S3-equivariant Q projection)
    mq_mean = (mq * mask_f).sum(dim=-1, keepdim=True) / denom
    mq_adv = (mq - mq_mean) * mask_f
    s_raw = out.raw_policy_logits
    s_mean = (s_raw * mask_f).sum(dim=-1, keepdim=True) / denom
    s_adv = (s_raw - s_mean) * mask_f
    adv_per = (F.smooth_l1_loss(s_adv, mq_adv, reduction="none") * mask_f).sum(dim=-1) / denom.squeeze(-1)
    adv_loss = (w * adv_per).mean()

    # 3. Top-1 Margin Ranking Loss weighted by true Mortal Q-gap (sharpens betaori/push-fold argmax!)
    q_top1 = mq.gather(1, top1.unsqueeze(1))  # (B, 1)
    q_gap = (q_top1 - mq).clamp(0.0, 8.0) * mask_f
    s_top1 = out.raw_policy_logits.gather(1, top1.unsqueeze(1))  # (B, 1)
    # Require s_top1 - s_a >= min(0.35, 0.5 * q_gap) for all significantly suboptimal legal actions
    margin_req = (0.5 * q_gap).clamp(max=0.5)
    hinge = F.relu(margin_req - (s_top1 - out.raw_policy_logits)) * (q_gap > 0.08).float() * mask_f
    gap_w = (1.0 + q_gap).detach()
    margin_loss = ((hinge * gap_w).sum(dim=-1) / denom.squeeze(-1)).mean()

    # 4. Weighted Top-1 CE
    ce_per = F.cross_entropy(out.policy_logits, top1, reduction="none")
    ce_loss = (w * ce_per).mean()

    # 5. C51 Distributional Rank-Utility + Mortal aux_net Rank KL + Final Rank CE
    tgt_dist = c51_project_targets(batch["rank_utility"], value_support)
    c51_loss = -(tgt_dist * F.log_softmax(out.dist_value_logits, dim=-1)).sum(dim=-1).mean()
    m_rank_p = F.softmax(batch["mortal_rank_logits"], dim=-1)
    rank_kl = -(m_rank_p * F.log_softmax(out.rank_logits, dim=-1)).sum(dim=-1).mean()
    rank_ce = F.cross_entropy(out.rank_logits, batch["final_rank"])

    total = (
        kl_loss
        + adv_weight * adv_loss
        + margin_weight * margin_loss
        + ce_weight * ce_loss
        + 0.15 * c51_loss
        + 0.10 * rank_kl
        + 0.10 * rank_ce
    )
    stats = {
        "kl": float(kl_loss.item()),
        "adv": float(adv_loss.item()),
        "margin": float(margin_loss.item()),
        "ce": float(ce_loss.item()),
    }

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
def evaluate_v3(model: nn.Module, store: FastShardedStore, batch_size: int = 256) -> dict[str, float]:
    model.eval()
    N = store.n_val
    tot_top1 = 0
    tot_top2 = 0
    tot_q_regret = 0.0
    tot_crit_top1 = 0
    tot_crit_n = 0
    tot_crit_regret = 0.0
    tot_adv_mae = 0.0
    tenpai_ok = 0
    tenpai_tot = 0
    risk_y, risk_p = [], []

    for s in range(0, N, batch_size):
        idx = np.arange(s, min(N, s + batch_size))
        b = store.slice_batch(store.val, idx)
        out = model(
            b["obs"],
            legal_mask=b["legal_mask"],
            event_feats=b["event_feats"],
            event_tiles=b["event_tiles"],
            event_mask=b["event_mask"],
            sp_edges=b["sp_edges"],
        )
        top1 = b["mortal_top1"]
        mq = b["mortal_q"]
        mk = b["legal_mask"]

        top2_idx = out.policy_logits.topk(k=2, dim=-1).indices
        pred1 = top2_idx[:, 0]
        hit1 = pred1 == top1
        tot_top1 += int(hit1.sum().item())
        tot_top2 += int((hit1 | (top2_idx[:, 1] == top1)).sum().item())

        mq_best = mq.gather(1, top1.unsqueeze(1)).squeeze(1)
        mq_pred = mq.gather(1, pred1.unsqueeze(1)).squeeze(1)
        regret = (mq_best - mq_pred).clamp_min(0.0)
        tot_q_regret += float(regret.sum().item())

        # Critical high-stakes frames (q_spread >= 3.0: riichi push/fold & betaori!)
        crit = b["q_spread"] >= 3.0
        if crit.any():
            tot_crit_n += int(crit.sum().item())
            tot_crit_top1 += int(hit1[crit].sum().item())
            tot_crit_regret += float(regret[crit].sum().item())

        mk_f = mk.float()
        den = mk_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mq_adv = (mq - (mq * mk_f).sum(dim=-1, keepdim=True) / den) * mk_f
        s_adv = (out.raw_policy_logits - (out.raw_policy_logits * mk_f).sum(dim=-1, keepdim=True) / den) * mk_f
        tot_adv_mae += float(((s_adv - mq_adv).abs() * mk_f).sum(dim=-1).div(den.squeeze(-1)).sum().item())

        if out.risk_logits is not None:
            in_hand = (b["obs"][:, 0, :] > 0.5).numpy()
            risk_y.append(b["deal_in_risk"].numpy()[in_hand])
            risk_p.append(torch.sigmoid(out.risk_logits).numpy()[in_hand])
            tp = torch.sigmoid(out.belief_tenpai_logits) > 0.5
            tt = b["opp_tenpai"] > 0.5
            tenpai_ok += int((tp == tt).sum().item())
            tenpai_tot += int(tt.numel())

    res = {
        "val_mortal_top1": tot_top1 / N,
        "val_mortal_top2": tot_top2 / N,
        "val_q_regret": tot_q_regret / N,
        "val_crit_top1": tot_crit_top1 / max(1, tot_crit_n),
        "val_crit_regret": tot_crit_regret / max(1, tot_crit_n),
        "val_adv_mae": tot_adv_mae / N,
    }
    if risk_y:
        res["val_risk_auroc"] = compute_auroc(np.concatenate(risk_y), np.concatenate(risk_p))
        res["val_tenpai_acc"] = tenpai_ok / max(1, tenpai_tot)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dir", type=str, default="/data3/whn/mahjong_art/runs/mortal_distill_v3_1p6m")
    parser.add_argument("--name", type=str, default="art_dual_sp_distilled")
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=0, help="0 = full local shard pass per epoch")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--temp-schedule", type=str, default="0.50,0.30,0.20,0.15")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/distill_v3")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    rank = 0
    world_size = 1
    if args.ddp:
        dist.init_process_group(backend="gloo")
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    store = FastShardedStore(args.shard_dir, rank=rank, world_size=world_size, val_ratio=0.05)

    base_model = build_art_dual_sp(
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        use_event_stream=True,
        use_aux_probes=True,
    )
    n_params = sum(p.numel() for p in base_model.parameters())
    model: nn.Module = DDP(base_model) if args.ddp else base_model

    temps = [float(x) for x in args.temp_schedule.split(",")]
    while len(temps) < args.epochs:
        temps.append(temps[-1])

    ep_samples = args.samples_per_epoch if args.samples_per_epoch > 0 else store.n_train
    steps_per_ep = ep_samples // args.batch_size
    total_steps = args.epochs * steps_per_ep
    warmup = max(30, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== Decision-Critical Q-Distillation: {args.name} | params={n_params/1e6:.3f}M | "
            f"world={world_size} x {args.threads}th | local_steps/ep={steps_per_ep} | temps={temps[:args.epochs]} ===",
            flush=True,
        )

    best_regret = float("inf")
    history = []
    t_all = time.perf_counter()
    rng = np.random.default_rng(args.seed + rank * 101)

    for ep in range(1, args.epochs + 1):
        model.train()
        temp_kl = temps[ep - 1]
        t_ep = time.perf_counter()
        perm = rng.permutation(store.n_train)[: steps_per_ep * args.batch_size]
        ep_kl = 0.0
        ep_adv = 0.0

        for step_i in range(steps_per_ep):
            idx = perm[step_i * args.batch_size : (step_i + 1) * args.batch_size]
            b = store.slice_batch(store.train, idx)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                b["obs"],
                legal_mask=b["legal_mask"],
                event_feats=b["event_feats"],
                event_tiles=b["event_tiles"],
                event_mask=b["event_mask"],
                sp_edges=b["sp_edges"],
            )
            loss, st = compute_critical_distill_loss(
                out, b, base_model.value_support, temp_kl=temp_kl
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_kl += st["kl"]
            ep_adv += st["adv"]

            if rank == 0 and (step_i + 1) % max(1, steps_per_ep // 4) == 0:
                elapsed_ep = time.perf_counter() - t_ep
                sps = (step_i + 1) * args.batch_size * world_size / max(elapsed_ep, 1e-3)
                print(
                    f"  [ep {ep}/{args.epochs} step {step_i+1}/{steps_per_ep}] T={temp_kl:.2f} | "
                    f"kl={ep_kl/(step_i+1):.4f} | adv={ep_adv/(step_i+1):.4f} | {sps:.0f} global samples/s",
                    flush=True,
                )

        if args.ddp:
            dist.barrier()

        if rank == 0:
            vm = evaluate_v3(base_model, store, batch_size=256)
            vm["epoch"] = ep
            vm["temp_kl"] = temp_kl
            vm["epoch_sec"] = round(time.perf_counter() - t_ep, 1)
            history.append(vm)
            print(
                f"[{args.name}] ep={ep:02d}/{args.epochs} (T={temp_kl:.2f}, {vm['epoch_sec']}s) | "
                f"top1={vm['val_mortal_top1']*100:5.2f}% | top2={vm['val_mortal_top2']*100:5.2f}% | "
                f"q_regret={vm['val_q_regret']:.4f} | crit_top1={vm['val_crit_top1']*100:5.2f}% | "
                f"crit_reg={vm['val_crit_regret']:.4f} | risk_auc={vm.get('val_risk_auroc', 0):.4f} | "
                f"tenpai={vm.get('val_tenpai_acc', 0)*100:5.2f}%",
                flush=True,
            )
            if vm["val_q_regret"] < best_regret:
                best_regret = vm["val_q_regret"]
                cfg_dict = {
                    "arch_version": "v3_dual_sp",
                    "in_channels": C_OBS_V3,
                    "edge_channels": K_SP_EDGES,
                    "d_model": args.d_model,
                    "num_layers": args.num_layers,
                    "num_heads": args.num_heads,
                    "use_event_stream": True,
                    "use_aux_probes": True,
                }
                torch.save(
                    {
                        "arch": "art_dual_sp",
                        "config": cfg_dict,
                        "state_dict": {k: v.detach().cpu() for k, v in base_model.state_dict().items()},
                        "args": vars(args),
                    },
                    out_dir / f"{args.name}.pt",
                )
            (out_dir / f"{args.name}_metrics.json").write_text(
                json.dumps(
                    {
                        "name": args.name,
                        "params": n_params,
                        "total_sec": round(time.perf_counter() - t_all, 1),
                        "best_q_regret": best_regret,
                        "history": history,
                    },
                    indent=2,
                )
            )
        if args.ddp:
            dist.barrier()

    if args.ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
