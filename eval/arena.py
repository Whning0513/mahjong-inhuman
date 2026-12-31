"""Vectorized Duplicate-Seat Fixed-Seed Arena for variance-reduced Mahjong evaluation.

For each wall seed `w`, generates the exact kyoku walls once and runs 4 seat-rotated Hanchan
matches where the candidate agent plays Seats 0, 1, 2, and 3 against the exact same 3 opponents.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import ACT_CHI_HIGH, ACT_CHI_LOW, ACT_CHI_MID, ACT_KAN, ACT_PON, ACT_REACH
from env.riichi_env import RANK_UTILITY_UMA, TENHOU_HOUOU_PT, RiichiMahjongEnv, RuleShantenBot
from train.train_bc import build_model


@dataclass
class AgentStats:
    name: str
    games: int = 0
    rank_counts: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    total_score: float = 0.0
    total_utility: float = 0.0
    kyokus_played: int = 0
    wins: int = 0
    deal_ins: int = 0
    riichis: int = 0
    calls: int = 0

    def summary(self) -> dict[str, Any]:
        g = max(1, self.games)
        k = max(1, self.kyokus_played)
        rates = [c / g for c in self.rank_counts]
        avg_rank = sum((i + 1) * rates[i] for i in range(4))
        avg_houou_pt = sum(rates[i] * float(TENHOU_HOUOU_PT[i]) for i in range(4))
        # Tenhou 7-dan Houou stable dan estimate: (90*r1 + 45*r2) / (15 * r4) - 2 (capped cleanly)
        r4 = max(rates[3], 1e-4)
        stable_dan = (90.0 * rates[0] + 45.0 * rates[1]) / (15.0 * r4) - 2.0
        return {
            "name": self.name,
            "games": self.games,
            "avg_rank": round(avg_rank, 4),
            "rank_rates": [round(r, 4) for r in rates],
            "avg_utility": round(self.total_utility / g, 4),
            "avg_houou_pt": round(avg_houou_pt, 2),
            "stable_dan_est": round(min(15.0, max(0.0, stable_dan)), 2),
            "avg_score": round(self.total_score / g, 1),
            "win_rate": round(self.wins / k, 4),
            "deal_in_rate": round(self.deal_ins / k, 4),
            "riichi_rate": round(self.riichis / k, 4),
            "call_rate": round(self.calls / k, 4),
        }


class PolicyWrapper:
    """Unified batched agent wrapper for NN checkpoints or rule-based bots."""

    def __init__(
        self,
        name: str,
        model: torch.nn.Module | None = None,
        rule_bot: RuleShantenBot | None = None,
        device: torch.device | None = None,
        temperature: float = 0.0,
        use_events: bool = False,
    ):
        self.name = name
        self.model = model
        self.rule_bot = rule_bot
        self.device = device or torch.device("cpu")
        self.temperature = temperature
        self.use_events = use_events
        if self.model is not None:
            self.model.to(self.device).eval()

    @torch.no_grad()
    def act_batch(
        self, envs: list[RiichiMahjongEnv], seats: list[int], masks: list[np.ndarray]
    ) -> list[int]:
        if self.rule_bot is not None:
            return [self.rule_bot.act(e, s, m) for e, s, m in zip(envs, seats, masks)]

        obs_list = []
        ef_list = []
        et_list = []
        em_list = []
        for e, s, m in zip(envs, seats, masks):
            d = e.get_obs(s)
            obs_list.append(d["obs"])
            if self.use_events:
                ef_list.append(d["event_feats"])
                et_list.append(d["event_tiles"])
                em_list.append(d["event_mask"])

        obs_t = torch.from_numpy(np.stack(obs_list, axis=0)).to(self.device, non_blocking=True)
        mask_t = torch.from_numpy(np.stack(masks, axis=0)).to(self.device, non_blocking=True)
        kwargs: dict[str, Any] = {}
        if self.use_events:
            kwargs["event_feats"] = torch.from_numpy(np.stack(ef_list, axis=0)).to(self.device, non_blocking=True)
            kwargs["event_tiles"] = torch.from_numpy(np.stack(et_list, axis=0)).to(self.device, non_blocking=True)
            kwargs["event_mask"] = torch.from_numpy(np.stack(em_list, axis=0)).to(self.device, non_blocking=True)

        dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        with torch.amp.autocast(device_type=self.device.type, dtype=dtype, enabled=(self.device.type == "cuda")):
            out = self.model(obs_t, legal_mask=mask_t, **kwargs)
        logits = out.policy_logits.float()

        if self.temperature <= 1e-6:
            actions = logits.argmax(dim=-1).cpu().tolist()
        else:
            probs = torch.softmax(logits / self.temperature, dim=-1)
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().tolist()
        return actions


def load_policy_from_ckpt(
    ckpt_path: str | Path,
    device: torch.device,
    name: str | None = None,
    temperature: float = 0.0,
) -> PolicyWrapper:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    ckpt_args = ckpt.get("args", {})
    aux_w = ckpt_args.get("aux_weight", 0.25)
    scale = ckpt_args.get("scale", "base")
    model = build_model(arch, in_channels=128, use_aux_probes=(aux_w > 0), scale=scale)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return PolicyWrapper(
        name=name or f"{arch}({Path(ckpt_path).stem})",
        model=model,
        device=device,
        temperature=temperature,
        use_events=(arch == "art_dual"),
    )


def generate_fixed_walls(seed: int, num_kyoku: int = 16) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    walls = []
    for _ in range(num_kyoku):
        arr = np.arange(136, dtype=np.int32)
        rng.shuffle(arr)
        walls.append(arr.tolist())
    return walls


def run_duplicate_arena(
    candidate: PolicyWrapper,
    opponents: list[PolicyWrapper],
    num_seeds: int = 25,
    max_kyoku: int = 8,
    base_seed: int = 90000,
    batch_envs: int = 32,
) -> dict[str, Any]:
    """Run `num_seeds * 4` duplicate-seat Hanchan matches (4 seat rotations per wall seed).

    `opponents` has length 3 (fixed table of [candidate, opp0, opp1, opp2] rotated over 4 seats).
    """
    assert len(opponents) == 3
    all_policies = [candidate] + opponents
    cand_stats = AgentStats(name=candidate.name)
    opp_stats = [AgentStats(name=op.name) for op in opponents]

    # Build list of (wall_seed_idx, cand_seat) match jobs
    jobs = [(w, rot) for w in range(num_seeds) for rot in range(4)]
    wall_cache = {w: generate_fixed_walls(base_seed + w * 97, num_kyoku=max_kyoku + 8) for w in range(num_seeds)}

    t0 = time.perf_counter()
    job_idx = 0
    while job_idx < len(jobs):
        chunk = jobs[job_idx : job_idx + batch_envs]
        job_idx += len(chunk)

        envs: list[RiichiMahjongEnv] = []
        seat_to_pidx: list[list[int]] = []  # for each env, seat -> 0(cand), 1(opp0), 2(opp1), 3(opp2)
        active_actors: list[int] = []
        active_masks: list[np.ndarray] = []

        for w, rot in chunk:
            env = RiichiMahjongEnv(max_kyoku=max_kyoku, seed=base_seed + w * 1009 + rot)
            actor, mask = env.reset(fixed_walls=wall_cache[w])
            envs.append(env)
            # Rotate seating so candidate sits at `rot`
            mapping = [0, 0, 0, 0]
            for offset in range(4):
                mapping[(rot + offset) % 4] = offset
            seat_to_pidx.append(mapping)
            active_actors.append(actor)
            active_masks.append(mask)

        alive = [True] * len(chunk)
        kyoku_counted = [0] * len(chunk)

        while any(alive):
            # Group active decisions by policy index (0..3) for batched GPU inference
            groups: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}
            for i, is_alive in enumerate(alive):
                if not is_alive:
                    continue
                seat = active_actors[i]
                pidx = seat_to_pidx[i][seat]
                groups[pidx].append(i)

            chosen_actions: dict[int, int] = {}
            for pidx, env_idxs in groups.items():
                if not env_idxs:
                    continue
                pol = all_policies[pidx]
                acts = pol.act_batch(
                    [envs[i] for i in env_idxs],
                    [active_actors[i] for i in env_idxs],
                    [active_masks[i] for i in env_idxs],
                )
                for i, a in zip(env_idxs, acts):
                    chosen_actions[i] = a

            for i, a in chosen_actions.items():
                seat = active_actors[i]
                pidx = seat_to_pidx[i][seat]
                st = cand_stats if pidx == 0 else opp_stats[pidx - 1]
                if a == ACT_REACH:
                    st.riichis += 1
                elif a in (ACT_PON, ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH, ACT_KAN):
                    st.calls += 1

                nxt_actor, nxt_mask, done, info = envs[i].step(a)
                if info.get("kyoku_ended"):
                    kyoku_counted[i] += 1
                    outcome = info.get("outcome", {})
                    for s in range(4):
                        sp = seat_to_pidx[i][s]
                        sst = cand_stats if sp == 0 else opp_stats[sp - 1]
                        sst.kyokus_played += 1
                    w_seat = outcome.get("winner", -1)
                    l_seat = outcome.get("loser", -1)
                    if w_seat >= 0:
                        wp = seat_to_pidx[i][w_seat]
                        (cand_stats if wp == 0 else opp_stats[wp - 1]).wins += 1
                    if l_seat >= 0:
                        lp = seat_to_pidx[i][l_seat]
                        (cand_stats if lp == 0 else opp_stats[lp - 1]).deal_ins += 1

                if done:
                    alive[i] = False
                    ranks = envs[i].final_ranks()
                    utils = RANK_UTILITY_UMA[ranks]
                    for s in range(4):
                        sp = seat_to_pidx[i][s]
                        sst = cand_stats if sp == 0 else opp_stats[sp - 1]
                        sst.games += 1
                        sst.rank_counts[int(ranks[s])] += 1
                        sst.total_score += float(envs[i].players[s].score)
                        sst.total_utility += float(utils[s])
                else:
                    active_actors[i] = nxt_actor
                    active_masks[i] = nxt_mask

    elapsed = time.perf_counter() - t0
    return {
        "total_games": len(jobs),
        "num_seeds": num_seeds,
        "max_kyoku": max_kyoku,
        "elapsed_sec": round(elapsed, 2),
        "candidate": cand_stats.summary(),
        "opponents": [o.summary() for o in opp_stats],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cand-ckpt", type=str, required=True)
    parser.add_argument("--opp-ckpt", type=str, default="")
    parser.add_argument("--opp-mode", type=str, default="mixed", choices=["mixed", "greedy", "teacher", "ckpt"])
    parser.add_argument("--num-seeds", type=int, default=25)
    parser.add_argument("--max-kyoku", type=int, default=4)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cand = load_policy_from_ckpt(args.cand_ckpt, device=device)

    if args.opp_mode == "greedy":
        opps = [PolicyWrapper(f"RuleGreedy-{i}", rule_bot=RuleShantenBot(defense=False, seed=i)) for i in range(3)]
    elif args.opp_mode == "teacher":
        opps = [PolicyWrapper(f"RuleTeacher-{i}", rule_bot=RuleShantenBot(defense=True, seed=i)) for i in range(3)]
    elif args.opp_mode == "ckpt" and args.opp_ckpt:
        base_opp = load_policy_from_ckpt(args.opp_ckpt, device=device)
        opps = [base_opp, base_opp, base_opp]
    else:
        # Mixed stress table: 1 ResNet-BC (or Teacher), 1 RuleTeacher, 1 RuleGreedy
        o0 = load_policy_from_ckpt(args.opp_ckpt, device=device) if args.opp_ckpt else PolicyWrapper("RuleTeacher-0", rule_bot=RuleShantenBot(defense=True, seed=11))
        o1 = PolicyWrapper("RuleTeacher-1", rule_bot=RuleShantenBot(defense=True, seed=22))
        o2 = PolicyWrapper("RuleGreedy-2", rule_bot=RuleShantenBot(defense=False, seed=33))
        opps = [o0, o1, o2]

    res = run_duplicate_arena(cand, opps, num_seeds=args.num_seeds, max_kyoku=args.max_kyoku)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
