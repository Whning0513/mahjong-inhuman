"""V4 Step 2b: Mixed Mistake-Weighted On-Policy DAgger Distillation (4-Rank NUMA Gloo DDP).

Strictly pure CPU (CUDA_VISIBLE_DEVICES="").
Mixes 50% V4 On-Policy DAgger frames (T=128) + 50% V3 1.37M peak-Mortal frames (padded T=64->128),
upweighting on-policy mistakes (`art_regret > 0.05`) and active deal-in danger frames by 3x!
Warm-starts from `art_dual_sp_distilled.pt` and anneals T: 0.18 -> 0.14 -> 0.11.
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

from env.obs_encoder import C_OBS_V3, K_SP_EDGES, MAX_EVENTS
from train.train_bc import compute_auroc
from train.train_distill_v3 import build_art_dual_sp, compute_critical_distill_loss


def _load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def _pad_events(ef: np.ndarray, et: np.ndarray, em: np.ndarray, target_t: int = MAX_EVENTS):
    T = ef.shape[1]
    if T == target_t:
        return ef, et, em
    B = ef.shape[0]
    ef_out = np.zeros((B, target_t, ef.shape[2]), dtype=ef.dtype)
    et_out = np.full((B, target_t), 34, dtype=et.dtype)
    em_out = np.zeros((B, target_t), dtype=em.dtype)
    ef_out[:, :T] = ef
    et_out[:, :T] = et
    em_out[:, :T] = em
    return ef_out, et_out, em_out


class MixedDAggerStore:
    """Holds both V3 offline pool and V4 On-Policy DAgger pool in compact RAM per DDP rank."""

    KEEP_KEYS = [
        "obs", "sp_edges", "legal_mask", "mortal_q", "mortal_rank_logits", "mortal_top1",
        "q_spread", "event_feats", "event_tiles", "event_mask",
        "deal_in_risk", "deal_in_pts", "opp_tenpai", "opp_hand", "final_rank", "rank_utility",
    ]

    def __init__(self, v3_dir: str | Path, dagger_dir: str | Path, rank: int = 0, world_size: int = 1):
        v3_paths = sorted(Path(v3_dir).glob("shard_*.npz"))
        dg_paths = sorted(Path(dagger_dir).glob("dagger_*.npz"))
        assert v3_paths and dg_paths

        # Hold out last 4 shards of V3 + last 6 shards of DAgger for validation
        v3_val_p, v3_tr_all = v3_paths[-4:], v3_paths[:-4]
        dg_val_p, dg_tr_all = dg_paths[-6:], dg_paths[:-6]

        v3_tr_p = [p for i, p in enumerate(v3_tr_all) if i % world_size == rank]
        dg_tr_p = [p for i, p in enumerate(dg_tr_all) if i % world_size == rank]

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=16) as ex:
            v3_tr_parts = list(ex.map(_load_shard, v3_tr_p))
            dg_tr_parts = list(ex.map(_load_shard, dg_tr_p))
            v3_va_parts = list(ex.map(_load_shard, v3_val_p)) if rank == 0 else []
            dg_va_parts = list(ex.map(_load_shard, dg_val_p)) if rank == 0 else []

        self.v3_tr = {k: np.concatenate([p[k] for p in v3_tr_parts], axis=0) for k in self.KEEP_KEYS}
        dg_keys = self.KEEP_KEYS + ["art_regret"]
        self.dg_tr = {k: np.concatenate([p[k] for p in dg_tr_parts], axis=0) for k in dg_keys}
        self.n_v3 = len(self.v3_tr["mortal_top1"])
        self.n_dg = len(self.dg_tr["mortal_top1"])

        # Precompute mistake + danger boost multiplier for DAgger frames (3x on mistakes or active deal-in risk!)
        has_risk = self.dg_tr["deal_in_risk"].max(axis=1) > 0
        is_mistake = self.dg_tr["art_regret"] > 0.05
        self.dg_boost = np.where(is_mistake | has_risk, 3.0, 1.0).astype(np.float32)

        if rank == 0:
            self.v3_val = {k: np.concatenate([p[k] for p in v3_va_parts], axis=0)[:24_000] for k in self.KEEP_KEYS}
            self.dg_val = {k: np.concatenate([p[k] for p in dg_va_parts], axis=0)[:24_000] for k in dg_keys}
            print(
                f"[Rank 0] Loaded V3({self.n_v3:,} local) + DAgger({self.n_dg:,} local, "
                f"mistake_rate={is_mistake.mean()*100:.2f}%, boosted={(is_mistake|has_risk).mean()*100:.1f}%) "
                f"+ Val(V3={len(self.v3_val['mortal_top1']):,}, DAgger={len(self.dg_val['mortal_top1']):,}) in {time.perf_counter()-t0:.1f}s.",
                flush=True,
            )
        else:
            self.v3_val = {}
            self.dg_val = {}

    @staticmethod
    def slice_dict(store: dict[str, np.ndarray], idx: np.ndarray, boost: np.ndarray | None = None) -> dict[str, torch.Tensor]:
        ef, et, em = _pad_events(store["event_feats"][idx], store["event_tiles"][idx], store["event_mask"][idx], MAX_EVENTS)
        out = {
            "obs": torch.from_numpy(store["obs"][idx].astype(np.float32)),
            "sp_edges": torch.from_numpy(store["sp_edges"][idx].astype(np.float32) * (1.0 / 255.0)),
            "legal_mask": torch.from_numpy(store["legal_mask"][idx]),
            "mortal_q": torch.from_numpy(store["mortal_q"][idx].astype(np.float32)),
            "mortal_rank_logits": torch.from_numpy(store["mortal_rank_logits"][idx].astype(np.float32)),
            "mortal_top1": torch.from_numpy(store["mortal_top1"][idx]),
            "q_spread": torch.from_numpy(store["q_spread"][idx]),
            "event_feats": torch.from_numpy(ef.astype(np.float32)),
            "event_tiles": torch.from_numpy(et.astype(np.int64)),
            "event_mask": torch.from_numpy(em),
            "deal_in_risk": torch.from_numpy(store["deal_in_risk"][idx].astype(np.float32)),
            "deal_in_pts": torch.from_numpy(store["deal_in_pts"][idx].astype(np.float32)),
            "opp_tenpai": torch.from_numpy(store["opp_tenpai"][idx].astype(np.float32)),
            "opp_hand": torch.from_numpy(store["opp_hand"][idx].astype(np.float32) * (1.0 / 255.0)),
            "final_rank": torch.from_numpy(store["final_rank"][idx]),
            "rank_utility": torch.from_numpy(store["rank_utility"][idx]),
        }
        if boost is not None:
            out["sample_boost"] = torch.from_numpy(boost[idx])
        else:
            out["sample_boost"] = torch.ones(len(idx), dtype=torch.float32)
        return out

    def sample_mixed_batch(self, rng: np.random.Generator, batch_size: int, dagger_ratio: float = 0.55) -> dict[str, torch.Tensor]:
        n_dg = int(round(batch_size * dagger_ratio))
        n_v3 = batch_size - n_dg
        idx_dg = rng.integers(0, self.n_dg, size=n_dg)
        idx_v3 = rng.integers(0, self.n_v3, size=n_v3)
        b_dg = self.slice_dict(self.dg_tr, idx_dg, self.dg_boost)
        b_v3 = self.slice_dict(self.v3_tr, idx_v3, None)
        return {k: torch.cat([b_dg[k], b_v3[k]], dim=0) for k in b_dg.keys()}


def compute_dagger_weighted_loss(
    out, batch: dict[str, torch.Tensor], value_support: torch.Tensor, temp_kl: float
) -> tuple[torch.Tensor, dict[str, float]]:
    # Incorporate 3x mistake & deal-in danger boost directly into q_spread criticality weighting
    mask = batch["legal_mask"]
    mask_f = mask.float()
    denom = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    top1 = batch["mortal_top1"]

    w_raw = (1.0 + 1.5 * (batch["q_spread"] / 4.0).clamp(0.0, 2.5)) * batch["sample_boost"]
    w = w_raw / w_raw.mean().clamp_min(1e-5)

    mq = batch["mortal_q"]
    mq_masked = mq.masked_fill(~mask, -1e9)
    p_t = F.softmax(mq_masked / temp_kl, dim=-1)
    log_p_s = F.log_softmax(out.policy_logits / temp_kl, dim=-1)
    kl_loss = (w * (p_t * (p_t.clamp_min(1e-9).log() - log_p_s.clamp_min(-30.0))).sum(dim=-1) * (temp_kl ** 2)).mean()

    mq_mean = (mq * mask_f).sum(dim=-1, keepdim=True) / denom
    mq_adv = (mq - mq_mean) * mask_f
    s_raw = out.raw_policy_logits
    s_mean = (s_raw * mask_f).sum(dim=-1, keepdim=True) / denom
    s_adv = (s_raw - s_mean) * mask_f
    adv_loss = (w * ((F.smooth_l1_loss(s_adv, mq_adv, reduction="none") * mask_f).sum(dim=-1) / denom.squeeze(-1))).mean()

    q_top1 = mq.gather(1, top1.unsqueeze(1))
    q_gap = (q_top1 - mq).clamp(0.0, 8.0) * mask_f
    s_top1 = s_raw.gather(1, top1.unsqueeze(1))
    hinge = F.relu((0.5 * q_gap).clamp(max=0.5) - (s_top1 - s_raw)) * (q_gap > 0.08).float() * mask_f
    margin_loss = (w * ((hinge * (1.0 + q_gap).detach()).sum(dim=-1) / denom.squeeze(-1))).mean()

    ce_loss = (w * F.cross_entropy(out.policy_logits, top1, reduction="none")).mean()

    # Auxiliary heads & Mortal rank supervision
    tgt_dist = torch.zeros_like(out.dist_value_logits)
    from models.oracle_critic import c51_project_targets
    tgt_dist = c51_project_targets(batch["rank_utility"], value_support)
    c51_loss = -(tgt_dist * F.log_softmax(out.dist_value_logits, dim=-1)).sum(dim=-1).mean()
    m_rank_p = F.softmax(batch["mortal_rank_logits"], dim=-1)
    rank_kl = -(m_rank_p * F.log_softmax(out.rank_logits, dim=-1)).sum(dim=-1).mean()
    rank_ce = F.cross_entropy(out.rank_logits, batch["final_rank"])

    pos_w = torch.tensor(6.0, dtype=out.risk_logits.dtype)
    risk_bce = F.binary_cross_entropy_with_logits(out.risk_logits, batch["deal_in_risk"], pos_weight=pos_w)
    risk_pts = F.smooth_l1_loss(out.risk_pts, batch["deal_in_pts"])
    tenpai_bce = F.binary_cross_entropy_with_logits(out.belief_tenpai_logits, batch["opp_tenpai"])
    hand_bce = F.binary_cross_entropy_with_logits(out.belief_hand_logits, batch["opp_hand"])

    total = (
        kl_loss
        + 0.30 * adv_loss
        + 0.30 * margin_loss
        + 0.30 * ce_loss
        + 0.15 * c51_loss
        + 0.15 * rank_kl
        + 0.10 * rank_ce
        + 0.28 * (risk_bce + 0.5 * risk_pts + tenpai_bce + hand_bce)
    )
    return total, {"kl": float(kl_loss.item()), "adv": float(adv_loss.item()), "risk": float(risk_bce.item())}


@torch.inference_mode()
def eval_split(model: nn.Module, store_dict: dict[str, np.ndarray], batch_size: int = 256) -> dict[str, float]:
    model.eval()
    N = len(store_dict["mortal_top1"])
    tot_top1 = tot_top2 = tot_mistake = 0
    tot_regret = 0.0
    tenpai_ok = tenpai_tot = 0
    risk_y, risk_p = [], []

    for s in range(0, N, batch_size):
        idx = np.arange(s, min(N, s + batch_size))
        b = MixedDAggerStore.slice_dict(store_dict, idx)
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
        top2 = out.policy_logits.topk(k=2, dim=-1).indices
        p1 = top2[:, 0]
        tot_top1 += int((p1 == top1).sum().item())
        tot_top2 += int(((p1 == top1) | (top2[:, 1] == top1)).sum().item())
        reg = (mq.gather(1, top1.unsqueeze(1)).squeeze(1) - mq.gather(1, p1.unsqueeze(1)).squeeze(1)).clamp_min(0.0)
        tot_regret += float(reg.sum().item())
        tot_mistake += int((reg > 0.05).sum().item())

        in_hand = (b["obs"][:, 0, :] > 0.5).numpy()
        risk_y.append(b["deal_in_risk"].numpy()[in_hand])
        risk_p.append(torch.sigmoid(out.risk_logits).numpy()[in_hand])
        tp = torch.sigmoid(out.belief_tenpai_logits) > 0.5
        tt = b["opp_tenpai"] > 0.5
        tenpai_ok += int((tp == tt).sum().item())
        tenpai_tot += int(tt.numel())

    return {
        "top1": tot_top1 / N,
        "top2": tot_top2 / N,
        "q_regret": tot_regret / N,
        "mistake_rate": tot_mistake / N,
        "risk_auc": compute_auroc(np.concatenate(risk_y), np.concatenate(risk_p)),
        "tenpai_acc": tenpai_ok / max(1, tenpai_tot),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default="/data3/whn/mahjong_art/runs/distill_v3/art_dual_sp_distilled.pt")
    parser.add_argument("--v3-dir", type=str, default="/data3/whn/mahjong_art/runs/mortal_distill_v3_1p6m")
    parser.add_argument("--dagger-dir", type=str, default="/data3/whn/mahjong_art/runs/v4_dagger_data")
    parser.add_argument("--name", type=str, default="v4_dagger")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--temp-schedule", type=str, default="0.18,0.14,0.11")
    parser.add_argument("--threads", type=int, default=18)
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/v4_dagger")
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

    store = MixedDAggerStore(args.v3_dir, args.dagger_dir, rank=rank, world_size=world_size)
    ck = torch.load(args.resume, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    base_model = build_art_dual_sp(
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        use_event_stream=True,
        use_aux_probes=True,
    )
    base_model.load_state_dict(ck["state_dict"], strict=True)
    model: nn.Module = DDP(base_model) if args.ddp else base_model

    if rank == 0:
        m_dg0 = eval_split(base_model, store.dg_val)
        m_v30 = eval_split(base_model, store.v3_val)
        print(
            f"[Pre-DAgger V3 Baseline] DAgger-Val: top1={m_dg0['top1']*100:.2f}% | q_regret={m_dg0['q_regret']:.4f} | "
            f"mistake={m_dg0['mistake_rate']*100:.2f}% | risk_auc={m_dg0['risk_auc']:.4f} || "
            f"V3-Val: top1={m_v30['top1']*100:.2f}% | q_regret={m_v30['q_regret']:.4f}",
            flush=True,
        )

    temps = [float(x) for x in args.temp_schedule.split(",")]
    while len(temps) < args.epochs:
        temps.append(temps[-1])

    total_steps = args.epochs * args.steps_per_epoch
    warmup = max(25, int(0.06 * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed + rank * 331)
    best_dg_regret = float("inf")
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        temp_kl = temps[ep - 1]
        t_ep = time.perf_counter()
        ep_kl = ep_adv = 0.0
        for st_i in range(args.steps_per_epoch):
            b = store.sample_mixed_batch(rng, args.batch_size, dagger_ratio=0.55)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                b["obs"],
                legal_mask=b["legal_mask"],
                event_feats=b["event_feats"],
                event_tiles=b["event_tiles"],
                event_mask=b["event_mask"],
                sp_edges=b["sp_edges"],
            )
            loss, st = compute_dagger_weighted_loss(out, b, base_model.value_support, temp_kl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_kl += st["kl"]
            ep_adv += st["adv"]
            if rank == 0 and (st_i + 1) % max(1, args.steps_per_epoch // 3) == 0:
                dt = time.perf_counter() - t_ep
                sps = (st_i + 1) * args.batch_size * world_size / max(dt, 1e-3)
                print(
                    f"  [DAgger ep {ep}/{args.epochs} step {st_i+1}/{args.steps_per_epoch}] T={temp_kl:.2f} | "
                    f"kl={ep_kl/(st_i+1):.4f} | adv={ep_adv/(st_i+1):.4f} | {sps:.0f} global samples/s",
                    flush=True,
                )

        if args.ddp:
            dist.barrier()

        if rank == 0:
            m_dg = eval_split(base_model, store.dg_val)
            m_v3 = eval_split(base_model, store.v3_val)
            rec = {"epoch": ep, "temp_kl": temp_kl, "sec": round(time.perf_counter() - t_ep, 1), "dagger_val": m_dg, "v3_val": m_v3}
            history.append(rec)
            print(
                f"[{args.name}] ep={ep}/{args.epochs} (T={temp_kl:.2f}, {rec['sec']}s) | "
                f"DAgger-Val: top1={m_dg['top1']*100:.2f}% | q_regret={m_dg['q_regret']:.4f} | "
                f"mistake={m_dg['mistake_rate']*100:.2f}% | risk_auc={m_dg['risk_auc']:.4f} || "
                f"V3-Val: top1={m_v3['top1']*100:.2f}% | q_regret={m_v3['q_regret']:.4f}",
                flush=True,
            )
            if m_dg["q_regret"] < best_dg_regret:
                best_dg_regret = m_dg["q_regret"]
                cfg_save = dict(cfg)
                cfg_save["max_events"] = MAX_EVENTS
                torch.save(
                    {
                        "arch": "art_dual_sp",
                        "config": cfg_save,
                        "state_dict": {k: v.detach().cpu() for k, v in base_model.state_dict().items()},
                        "args": vars(args),
                    },
                    out_dir / f"{args.name}.pt",
                )
            (out_dir / f"{args.name}_metrics.json").write_text(json.dumps({"history": history, "best_dg_regret": best_dg_regret}, indent=2))
        if args.ddp:
            dist.barrier()

    if args.ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
