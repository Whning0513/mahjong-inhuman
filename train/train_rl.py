"""Step 2: Regularized Self-Play RL (KL-Anchored PPO / R-NaD + Asymmetric Oracle Critic + League).

Key anti-collapse & variance-reduction mechanisms:
1. Asymmetric Full-Information Oracle Critic:
   - Critic receives legal `obs (128, 34)` + privileged `oracle_obs (24, 34)` during training
     to strip out deal-luck variance from GAE/Monte-Carlo advantages.
   - Actor strictly receives ONLY legal `obs (128, 34)`.
   - All rollouts start from unbiased fresh walls (zero biased mid-hand branching).
2. Distributional Rank-Utility Target:
   - Optimizes Hanchan Rank-Utility Uma (`[+1.0, +0.35, -0.35, -1.0]`) via C51 categorical loss
     + 4-class final rank CE, combined with mild intermediate score-delta shaping.
3. R-NaD / Reference-Policy KL Anchor + Entropy Regularization:
   - Anchors policy updates to frozen BC reference `pi_ref` via `kl_coef * KL(pi || pi_ref)`
     plus entropy bonus to prevent deterministic exploitable collapse.
4. Heterogeneous Opponent Pressure Pool (League):
   - Rollout tables mix latest policy, frozen BC anchor, past temperature-varied snapshots,
     and rule-based Greedy/Defense bots.
5. Auxiliary Calibration Co-Training:
   - Continues supervising deal-in risk & opponent tenpai/hand belief probes on every RL step.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.riichi_env import RANK_UTILITY_UMA, RiichiMahjongEnv, RuleShantenBot
from eval.arena import PolicyWrapper, load_policy_from_ckpt, run_duplicate_arena
from models.oracle_critic import AsymmetricOracleCritic, OracleCriticConfig, c51_project_targets
from train.train_bc import build_model


@dataclass
class StepRecord:
    obs: np.ndarray
    oracle_obs: np.ndarray
    legal_mask: np.ndarray
    action: int
    old_logp: float
    deal_in_risk: np.ndarray
    deal_in_pts: np.ndarray
    opp_tenpai: np.ndarray
    opp_hand: np.ndarray
    kyoku_delta_reward: float = 0.0
    final_rank: int = 0
    return_target: float = 0.0


class HeterogeneousLeague:
    """Opponent pool mixing latest self, frozen BC anchor, historical snapshots, and rule bots."""

    def __init__(self, ref_policy: PolicyWrapper, device: torch.device):
        self.device = device
        self.ref_policy = ref_policy
        self.snapshots: list[PolicyWrapper] = []
        self.greedy_bot = PolicyWrapper("RuleGreedy", rule_bot=RuleShantenBot(defense=False, seed=777))
        self.teacher_bot = PolicyWrapper("RuleTeacher", rule_bot=RuleShantenBot(defense=True, seed=888))

    def add_snapshot(self, actor: nn.Module, arch: str, step_id: int, scale: str = "base") -> None:
        snap_model = build_model(arch, in_channels=128, use_aux_probes=True, scale=scale)
        snap_model.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()}, strict=True)
        temp = float(np.random.choice([0.4, 0.7, 1.0]))
        self.snapshots.append(
            PolicyWrapper(f"Snap-{step_id}(T={temp})", model=snap_model, device=self.device, temperature=temp)
        )
        if len(self.snapshots) > 4:
            self.snapshots.pop(0)

    def sample_table_opponents(self, learner_eval_pol: PolicyWrapper, rng: np.random.Generator) -> list[PolicyWrapper]:
        opps = []
        for _ in range(3):
            u = float(rng.random())
            if u < 0.40:
                opps.append(learner_eval_pol)
            elif u < 0.65:
                opps.append(self.ref_policy)
            elif u < 0.85 and self.snapshots:
                opps.append(self.snapshots[int(rng.integers(len(self.snapshots)))])
            elif u < 0.93:
                opps.append(self.teacher_bot)
            else:
                opps.append(self.greedy_bot)
        return opps


@torch.no_grad()
def collect_league_rollouts(
    actor: nn.Module,
    league: HeterogeneousLeague,
    num_games: int,
    max_kyoku: int,
    device: torch.device,
    temperature: float,
    gamma: float,
    seed: int,
) -> tuple[list[StepRecord], dict[str, float]]:
    """Collect full unbiased Hanchan rollouts against the heterogeneous league in vectorized batches."""
    actor.eval()
    rng = np.random.default_rng(seed)
    learner_pol = PolicyWrapper("Learner-Self", model=actor, device=device, temperature=temperature)

    batch_size = min(num_games, 24)
    all_records: list[StepRecord] = []
    learner_ranks: list[int] = []
    learner_utils: list[float] = []

    games_done = 0
    while games_done < num_games:
        cur_b = min(batch_size, num_games - games_done)
        envs = []
        learner_seats = []
        table_pols: list[list[PolicyWrapper]] = []
        active_actors = []
        active_masks = []
        ep_recs: list[list[StepRecord]] = [[] for _ in range(cur_b)]
        ep_kyoku_start_idx = [0] * cur_b

        for i in range(cur_b):
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=seed + (games_done + i) * 31)
            a0, m0 = env.reset()
            envs.append(env)
            l_seat = int(rng.integers(4))
            learner_seats.append(l_seat)
            opps = league.sample_table_opponents(learner_pol, rng)
            seats_pol = [None] * 4
            seats_pol[l_seat] = learner_pol
            oi = 0
            for s in range(4):
                if s != l_seat:
                    seats_pol[s] = opps[oi]
                    oi += 1
            table_pols.append(seats_pol)  # type: ignore
            active_actors.append(a0)
            active_masks.append(m0)

        alive = [True] * cur_b
        while any(alive):
            # Group by policy object id for fast batched inference
            by_pol: dict[int, tuple[PolicyWrapper, list[int]]] = {}
            learner_step_cache: dict[int, dict[str, Any]] = {}

            for i in range(cur_b):
                if not alive[i]:
                    continue
                seat = active_actors[i]
                pol = table_pols[i][seat]
                pid = id(pol)
                if pid not in by_pol:
                    by_pol[pid] = (pol, [])
                by_pol[pid][1].append(i)

            chosen: dict[int, int] = {}
            chosen_logp: dict[int, float] = {}

            for _pid, (pol, env_idxs) in by_pol.items():
                if pol is learner_pol:
                    obs_b, mask_b, rec_dicts = [], [], []
                    for i in env_idxs:
                        d = envs[i].get_obs(active_actors[i])
                        rec_dicts.append(d)
                        obs_b.append(d["obs"])
                        mask_b.append(d["legal_mask"])
                    obs_t = torch.from_numpy(np.stack(obs_b, axis=0)).to(device, non_blocking=True)
                    mask_t = torch.from_numpy(np.stack(mask_b, axis=0)).to(device, non_blocking=True)
                    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
                    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                        out = actor(obs_t, legal_mask=mask_t)
                    logits = out.policy_logits.float()
                    log_probs = F.log_softmax(logits / max(temperature, 1e-4), dim=-1)
                    probs = log_probs.exp()
                    acts = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    # Record true policy logp (untempered for exact PPO importance ratio)
                    true_log_probs = F.log_softmax(logits, dim=-1)
                    act_logps = true_log_probs.gather(1, acts.unsqueeze(1)).squeeze(1)

                    for idx_local, i in enumerate(env_idxs):
                        a_int = int(acts[idx_local].item())
                        chosen[i] = a_int
                        chosen_logp[i] = float(act_logps[idx_local].item())
                        if active_actors[i] == learner_seats[i] and int(np.sum(active_masks[i])) > 1:
                            learner_step_cache[i] = rec_dicts[idx_local]
                else:
                    acts = pol.act_batch(
                        [envs[i] for i in env_idxs],
                        [active_actors[i] for i in env_idxs],
                        [active_masks[i] for i in env_idxs],
                    )
                    for i, a_int in zip(env_idxs, acts):
                        chosen[i] = a_int

            for i, a in chosen.items():
                if i in learner_step_cache:
                    d = learner_step_cache[i]
                    ep_recs[i].append(
                        StepRecord(
                            obs=d["obs"].astype(np.float16),
                            oracle_obs=d["oracle_obs"].astype(np.float16),
                            legal_mask=d["legal_mask"].astype(bool),
                            action=a,
                            old_logp=chosen_logp[i],
                            deal_in_risk=d["deal_in_risk"].astype(np.float16),
                            deal_in_pts=d["deal_in_pts"].astype(np.float16),
                            opp_tenpai=d["opp_tenpai"].astype(np.float16),
                            opp_hand=d["opp_hand"].astype(np.float16),
                        )
                    )

                nxt_a, nxt_m, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    deltas = info.get("outcome", {}).get("deltas", [0, 0, 0, 0])
                    l_delta = float(np.clip(deltas[learner_seats[i]] / 12000.0, -1.0, 1.0))
                    # Attribute mild score-delta shaping to steps in this kyoku
                    for r_idx in range(ep_kyoku_start_idx[i], len(ep_recs[i])):
                        ep_recs[i][r_idx].kyoku_delta_reward = l_delta
                    ep_kyoku_start_idx[i] = len(ep_recs[i])

                if done:
                    alive[i] = False
                    ranks = envs[i].final_ranks()
                    l_rank = int(ranks[learner_seats[i]])
                    l_util = float(RANK_UTILITY_UMA[l_rank])
                    learner_ranks.append(l_rank)
                    learner_utils.append(l_util)

                    # Compute discounted Hanchan Rank-Utility return + mild kyoku shaping in [-1, 1]
                    n_r = len(ep_recs[i])
                    for t_idx, rec in enumerate(ep_recs[i]):
                        disc = gamma ** (n_r - 1 - t_idx)
                        ret = np.clip(0.85 * l_util * disc + 0.15 * rec.kyoku_delta_reward, -1.0, 1.0)
                        rec.final_rank = l_rank
                        rec.return_target = float(ret)
                    all_records.extend(ep_recs[i])
                else:
                    active_actors[i] = nxt_a
                    active_masks[i] = nxt_m

        games_done += cur_b

    stats = {
        "rollout_steps": len(all_records),
        "rollout_games": len(learner_ranks),
        "rollout_avg_rank": float(np.mean(learner_ranks) + 1.0) if learner_ranks else 2.5,
        "rollout_avg_util": float(np.mean(learner_utils)) if learner_utils else 0.0,
    }
    return all_records, stats


def ppo_oracle_update(
    actor: nn.Module,
    ref_actor: nn.Module,
    oracle_critic: AsymmetricOracleCritic,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    records: list[StepRecord],
    device: torch.device,
    batch_size: int = 256,
    ppo_epochs: int = 3,
    clip_eps: float = 0.2,
    kl_coef: float = 0.15,
    ent_coef: float = 0.015,
    aux_coef: float = 0.20,
) -> dict[str, float]:
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    N = len(records)

    obs_all = torch.from_numpy(np.stack([r.obs for r in records], axis=0).astype(np.float32))
    ora_all = torch.from_numpy(np.stack([r.oracle_obs for r in records], axis=0).astype(np.float32))
    mask_all = torch.from_numpy(np.stack([r.legal_mask for r in records], axis=0))
    act_all = torch.tensor([r.action for r in records], dtype=torch.long)
    old_lp_all = torch.tensor([r.old_logp for r in records], dtype=torch.float32)
    ret_all = torch.tensor([r.return_target for r in records], dtype=torch.float32)
    rank_all = torch.tensor([r.final_rank for r in records], dtype=torch.long)
    risk_all = torch.from_numpy(np.stack([r.deal_in_risk for r in records], axis=0).astype(np.float32))
    rpts_all = torch.from_numpy(np.stack([r.deal_in_pts for r in records], axis=0).astype(np.float32))
    oten_all = torch.from_numpy(np.stack([r.opp_tenpai for r in records], axis=0).astype(np.float32))
    ohand_all = torch.from_numpy(np.stack([r.opp_hand for r in records], axis=0).astype(np.float32))

    # 1. Compute low-variance Oracle Critic values & Reference policy log-probs
    oracle_critic.eval()
    ref_actor.eval()
    oracle_vals = torch.empty(N, dtype=torch.float32)
    ref_probs_list = []
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            ob = obs_all[s:e].to(device)
            orab = ora_all[s:e].to(device)
            mk = mask_all[s:e].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                v_ora, _, _ = oracle_critic(ob, orab)
                ref_out = ref_actor(ob, legal_mask=mk)
            oracle_vals[s:e] = v_ora.float().cpu()
            ref_probs_list.append(F.log_softmax(ref_out.policy_logits.float(), dim=-1).cpu())
    ref_logp_all = torch.cat(ref_probs_list, dim=0)

    # Advantage from Asymmetric Oracle Critic (variance-reduced!)
    adv_all = ret_all - oracle_vals
    adv_std = adv_all.std().clamp_min(1e-5)
    adv_norm_all = (adv_all - adv_all.mean()) / adv_std

    # 2. Train Actor + Oracle Critic for ppo_epochs
    actor.train()
    oracle_critic.train()
    logs = {"pi_loss": 0.0, "kl": 0.0, "entropy": 0.0, "ora_c51": 0.0, "actor_c51": 0.0, "n_mb": 0}

    for _ep in range(ppo_epochs):
        perm = torch.randperm(N)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 16:
                continue
            ob = obs_all[idx].to(device)
            orab = ora_all[idx].to(device)
            mk = mask_all[idx].to(device)
            ac = act_all[idx].to(device)
            olp = old_lp_all[idx].to(device)
            adv = adv_norm_all[idx].to(device)
            ret = ret_all[idx].to(device)
            rnk = rank_all[idx].to(device)
            ref_lp = ref_logp_all[idx].to(device)
            rsk = risk_all[idx].to(device)
            rpts = rpts_all[idx].to(device)
            oten = oten_all[idx].to(device)
            ohand = ohand_all[idx].to(device)

            # --- Update Asymmetric Oracle Critic ---
            opt_critic.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                _, ora_dist_logits, ora_rank_logits = oracle_critic(ob, orab)
                tgt_dist = c51_project_targets(ret, oracle_critic.value_support)
                ora_c51 = -(tgt_dist * F.log_softmax(ora_dist_logits, dim=-1)).sum(dim=-1).mean()
                ora_rank = F.cross_entropy(ora_rank_logits, rnk)
                critic_loss = ora_c51 + 0.25 * ora_rank
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(oracle_critic.parameters(), 1.0)
            opt_critic.step()

            # --- Update Actor (R-NaD / KL-anchored Clipped PPO + Distributional Value + Aux Probes) ---
            opt_actor.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                out = actor(ob, legal_mask=mk)
                logp_all = F.log_softmax(out.policy_logits.float(), dim=-1)
                probs_all = logp_all.exp()
                new_lp = logp_all.gather(1, ac.unsqueeze(1)).squeeze(1)

                ratio = torch.exp((new_lp - olp).clamp(-5.0, 5.0))
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pi_loss = -torch.min(surr1, surr2).mean()

                # Exact masked KL(pi_theta || pi_ref) and Entropy H(pi_theta)
                kl = (probs_all * (logp_all - ref_lp).clamp(-20.0, 20.0)).sum(dim=-1).mean()
                entropy = -(probs_all * logp_all.clamp(-20.0, 0.0)).sum(dim=-1).mean()

                # Legal-obs Distributional Critic distillation / alignment
                tgt_dist_a = c51_project_targets(ret, actor.value_support)
                actor_c51 = -(tgt_dist_a * F.log_softmax(out.dist_value_logits.float(), dim=-1)).sum(dim=-1).mean()
                actor_rank = F.cross_entropy(out.rank_logits.float(), rnk)

                loss = pi_loss + kl_coef * kl - ent_coef * entropy + 0.25 * actor_c51 + 0.15 * actor_rank

                if aux_coef > 0 and out.risk_logits is not None:
                    pos_w = torch.tensor(6.0, device=device)
                    r_bce = F.binary_cross_entropy_with_logits(out.risk_logits.float(), rsk, pos_weight=pos_w)
                    r_pts = F.smooth_l1_loss(out.risk_pts.float(), rpts)
                    t_bce = F.binary_cross_entropy_with_logits(out.belief_tenpai_logits.float(), oten)
                    h_bce = F.binary_cross_entropy_with_logits(out.belief_hand_logits.float(), ohand)
                    loss = loss + aux_coef * (r_bce + 0.5 * r_pts + t_bce + h_bce)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt_actor.step()

            logs["pi_loss"] += float(pi_loss.item())
            logs["kl"] += float(kl.item())
            logs["entropy"] += float(entropy.item())
            logs["ora_c51"] += float(ora_c51.item())
            logs["actor_c51"] += float(actor_c51.item())
            logs["n_mb"] += 1

    n_mb = max(1, logs.pop("n_mb"))
    return {k: round(v / n_mb, 4) for k, v in logs.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-ckpt", type=str, default="/data3/whn/mahjong_art/runs/bc/art.pt")
    parser.add_argument("--baseline-ckpt", type=str, default="/data3/whn/mahjong_art/runs/bc/resnet.pt")
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--rollout-games", type=int, default=48)
    parser.add_argument("--max-kyoku", type=int, default=4)
    parser.add_argument("--eval-seeds", type=int, default=20)
    parser.add_argument("--lr-actor", type=float, default=1.5e-4)
    parser.add_argument("--lr-critic", type=float, default=5e-4)
    parser.add_argument("--kl-coef", type=float, default=0.18)
    parser.add_argument("--ent-coef", type=float, default=0.012)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3030)
    parser.add_argument("--out-dir", type=str, default="/data3/whn/mahjong_art/runs/rl")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu" if args.cpu_only or not torch.cuda.is_available() else "cuda")

    init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    arch = init_ckpt["arch"]
    scale = init_ckpt.get("args", {}).get("scale", "base")
    actor = build_model(arch, in_channels=128, use_aux_probes=True, scale=scale).to(device)
    actor.load_state_dict(init_ckpt["state_dict"], strict=True)

    ref_actor = copy.deepcopy(actor).to(device).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)
    ref_policy = PolicyWrapper(f"{arch}-BC-Anchor", model=ref_actor, device=device, temperature=0.3)

    oracle_critic = AsymmetricOracleCritic(OracleCriticConfig()).to(device)
    opt_actor = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor, weight_decay=1e-2)
    opt_critic = torch.optim.AdamW(oracle_critic.parameters(), lr=args.lr_critic, weight_decay=1e-2)

    league = HeterogeneousLeague(ref_policy=ref_policy, device=device)

    # Prepare fixed duplicate-seat evaluation opponents: [ResNet-BC, ART-BC Anchor, RuleGreedy]
    opp_resnet = load_policy_from_ckpt(args.baseline_ckpt, device=device, name="ResNet-BC")
    opp_art_bc = load_policy_from_ckpt(args.init_ckpt, device=device, name="ART-BC")
    opp_greedy = PolicyWrapper("RuleGreedy", rule_bot=RuleShantenBot(defense=False, seed=404))
    eval_opps = [opp_resnet, opp_art_bc, opp_greedy]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    print(f"=== Starting Regularized Self-Play RL ({arch}, Oracle Critic + League) on {device} ===")
    # Iter 0 baseline arena evaluation
    eval0 = run_duplicate_arena(
        PolicyWrapper(f"{arch}-iter0", model=actor, device=device, temperature=0.0),
        eval_opps,
        num_seeds=args.eval_seeds,
        max_kyoku=args.max_kyoku,
        base_seed=77700,
    )
    print(f"[Iter 00 / BC-Init] Arena ({eval0['total_games']} games): {eval0['candidate']}")
    history.append({"iter": 0, "eval": eval0})
    best_rank = eval0["candidate"]["avg_rank"]

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        recs, r_stats = collect_league_rollouts(
            actor=actor,
            league=league,
            num_games=args.rollout_games,
            max_kyoku=args.max_kyoku,
            device=device,
            temperature=0.65,
            gamma=0.995,
            seed=args.seed + it * 1000,
        )
        u_stats = ppo_oracle_update(
            actor=actor,
            ref_actor=ref_actor,
            oracle_critic=oracle_critic,
            opt_actor=opt_actor,
            opt_critic=opt_critic,
            records=recs,
            device=device,
            kl_coef=args.kl_coef,
            ent_coef=args.ent_coef,
        )
        if it % 2 == 0:
            league.add_snapshot(actor, arch, it, scale=scale)

        dt = time.perf_counter() - t0
        rec_entry: dict[str, Any] = {"iter": it, "sec": round(dt, 1), "rollout": r_stats, "update": u_stats}
        print(
            f"[Iter {it:02d}/{args.iters}] steps={r_stats['rollout_steps']} | "
            f"roll_rank={r_stats['rollout_avg_rank']:.3f} | kl={u_stats['kl']:.4f} | "
            f"ent={u_stats['entropy']:.3f} | ora_c51={u_stats['ora_c51']:.3f} | {dt:.1f}s"
        )

        if it % 2 == 0 or it == args.iters:
            ev = run_duplicate_arena(
                PolicyWrapper(f"{arch}-RL-it{it}", model=actor, device=device, temperature=0.0),
                eval_opps,
                num_seeds=args.eval_seeds,
                max_kyoku=args.max_kyoku,
                base_seed=77700,
            )
            c = ev["candidate"]
            print(
                f"  -> Arena ({ev['total_games']} dup games vs ResNet-BC / ART-BC / Greedy): "
                f"avg_rank={c['avg_rank']:.3f} | util={c['avg_utility']:+.3f} | "
                f"win={c['win_rate']*100:.1f}% | dealin={c['deal_in_rate']*100:.1f}% | "
                f"stable_dan={c['stable_dan_est']:.2f}"
            )
            rec_entry["eval"] = ev
            if c["avg_rank"] <= best_rank:
                best_rank = c["avg_rank"]
                save_args = dict(vars(args))
                save_args["scale"] = scale
                torch.save(
                    {"arch": arch, "state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()}, "args": save_args},
                    out_dir / f"{arch}_rl_best.pt",
                )

        history.append(rec_entry)

    save_args = dict(vars(args))
    save_args["scale"] = scale
    torch.save(
        {"arch": arch, "state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()}, "args": save_args},
        out_dir / f"{arch}_rl_final.pt",
    )
    (out_dir / "rl_history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved RL checkpoints & history to {out_dir}")


if __name__ == "__main__":
    main()
