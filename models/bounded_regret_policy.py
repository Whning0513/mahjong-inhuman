"""Structured Bounded-Regret Stochastic Policy (Quality-Diversity Pareto Frontier)
and Diverse Non-Equilibrium Heuristic Opponent Pool for Offline `mahjong_art` Experiments.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`). Zero changes to Akagi or mahjong_local.
Implements:
  1. `StyledHeuristicBot`: 4 diverse non-equilibrium opponent archetypes:
       - HighValue-Yaku: closed hand, heavy dora/aka & flush retention, chases high-han hands
       - Aggressive-Push: declares riichi on thin waits, pushes hard into opponent riichi
       - Fast-Furo: aggressive Pon/Chi speed racer
       - Conservative-Fold: hyper-defensive betaori against riichi / multi-meld threats
  2. `BoundedRegretPolicy`: epsilon-optimal satisficing policy on top of V5-Ultra-Avoid4 &
     V5-Ultra-Top1 with:
       - Subspace-A episode-level tie-break symmetry breaking inside delta_tie
       - Subspace-B defensive safe-set satisficing sampling (Risk <= Risk(best) + 0.3%)
       - Cross-style alpha ~ Uniform[alpha_min, alpha_max] mixing with HARD regret cap
         (Q(a*) - Q(a) <= delta_cap) and HARD risk cap (Risk(a) - Risk(a*) <= risk_cap),
         preserving strict deterministic optimality on high-gradient Subspace-C states!
  3. `NaiveBoltzmannPolicy`: unbounded global softmax temperature baseline (ablation control).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from dataclasses import dataclass
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F

from env.fast_core import calc_shanten, eval_discards
from env.obs_encoder import (
    ACT_AKA_BASE,
    ACT_CHI_HIGH,
    ACT_CHI_LOW,
    ACT_CHI_MID,
    ACT_HORA,
    ACT_PASS,
    ACT_PON,
    ACT_REACH,
    AKA_TILE_IDX,
    encode_endgame_features,
    encode_events,
    encode_observation_v3_and_edges,
)
from env.riichi_env import RiichiMahjongEnv, is_yaochuu34
from models.v5_factory import load_art_v5_checkpoint

V5_AVOID4_CKPT = "/data3/whn/mahjong_art/runs/v5_rl_avoid4/v5_ultra_avoid4_best.pt"
V5_TOP1_CKPT = "/data3/whn/mahjong_art/runs/v5_rl_top1/v5_ultra_top1_best.pt"

HEURISTIC_STYLES = ("HighValue-Yaku", "Aggressive-Push", "Fast-Furo", "Conservative-Fold")


class StyledHeuristicBot:
    """Diverse non-equilibrium heuristic opponent archetype for offline Pareto stress-testing."""

    def __init__(self, style: str, seed: int = 0) -> None:
        assert style in HEURISTIC_STYLES, f"Unknown heuristic style: {style}"
        self.style = style
        self.name = style
        self.rng = np.random.default_rng(seed)

    def act(self, env: RiichiMahjongEnv, seat: int, legal_mask: np.ndarray) -> int:
        p = env.players[seat]
        if legal_mask[ACT_HORA]:
            return ACT_HORA

        if env.phase == "discard":
            if p.riichi_accepted:
                return int(np.flatnonzero(legal_mask)[0])

            vis = env.visible_counts(seat)
            sh_arr, uke_arr = eval_discards(p.hand34, vis, len(p.melds))

            # Style-specific Riichi threshold
            if legal_mask[ACT_REACH] and not p.pending_riichi:
                best_tenpai_uke = max(
                    (int(uke_arr[d]) for d in range(34) if p.hand34[d] > 0 and sh_arr[d] == 0),
                    default=0,
                )
                if self.style == "Aggressive-Push":
                    if best_tenpai_uke >= 1:
                        return ACT_REACH
                elif self.style == "HighValue-Yaku":
                    if best_tenpai_uke >= 3 or env.left_tiles <= 28:
                        return ACT_REACH
                elif self.style == "Conservative-Fold":
                    any_opp_r = any(env.players[(seat + k) % 4].riichi_accepted for k in (1, 2, 3))
                    if (not any_opp_r and best_tenpai_uke >= 6) or best_tenpai_uke >= 8:
                        return ACT_REACH
                else:  # Fast-Furo
                    if best_tenpai_uke >= 4:
                        return ACT_REACH

            # Observable tile danger from opponent riichi & multi-meld threats
            opp_riichi = [env.players[(seat + k) % 4] for k in (1, 2, 3) if env.players[(seat + k) % 4].riichi_accepted]
            opp_melds = [env.players[(seat + k) % 4] for k in (1, 2, 3) if len(env.players[(seat + k) % 4].melds) >= 2]
            tile_danger = np.zeros(34, dtype=np.float32)

            threats = opp_riichi + (opp_melds if self.style == "Conservative-Fold" else [])
            for opp in threats:
                w_opp = 1.0 if opp.riichi_accepted else 0.55
                for t in range(34):
                    if opp.genbutsu34[t] > 0:
                        continue
                    if t >= 27:
                        tile_danger[t] += w_opp * (0.15 if vis[t] >= 2 else 0.45)
                    else:
                        r = t % 9
                        base = (t // 9) * 9
                        suji = (
                            (r in (0, 1, 2) and opp.genbutsu34[base + r + 3] > 0)
                            or (r in (6, 7, 8) and opp.genbutsu34[base + r - 3] > 0)
                            or (r in (3, 4, 5) and opp.genbutsu34[base + r - 3] > 0 and opp.genbutsu34[base + r + 3] > 0)
                        )
                        if suji:
                            tile_danger[t] += w_opp * 0.28
                        elif r in (0, 8):
                            tile_danger[t] += w_opp * 0.45
                        else:
                            tile_danger[t] += w_opp * 0.85

            dc = env._dora_counts()
            min_sh = min(int(sh_arr[d]) for d in range(34) if p.hand34[d] > 0)

            # Style-specific defense weight
            def_w = 0.0
            if threats and not p.pending_riichi:
                if self.style == "Aggressive-Push":
                    def_w = 0.8 if min_sh >= 3 else 0.15
                elif self.style == "Conservative-Fold":
                    def_w = 10.0 if min_sh >= 2 else (4.0 if min_sh == 1 else 0.9)
                elif self.style == "Fast-Furo":
                    def_w = 3.2 if min_sh >= 2 else 0.6
                else:  # HighValue-Yaku
                    def_w = 5.5 if min_sh >= 2 else (1.5 if min_sh == 1 else 0.3)

            # Dominant suit for HighValue-Yaku flush preference
            suit_cnts = [int(np.sum((p.hand34 + p.meld_tiles34)[s * 9 : (s + 1) * 9])) for s in range(3)]
            dom_suit = int(np.argmax(suit_cnts))
            chase_flush = (self.style == "HighValue-Yaku") and (suit_cnts[dom_suit] + int(np.sum(p.hand34[27:])) >= 10)

            best_act = -1
            best_score = -1e9
            for a in np.flatnonzero(legal_mask):
                if a >= 37:
                    continue
                is_aka = a >= 34
                t = AKA_TILE_IDX[a - 34] if is_aka else int(a)
                sh = int(sh_arr[t])
                uke = int(uke_arr[t])

                dora_mult = 1.10 if self.style == "HighValue-Yaku" else 0.45
                aka_pen = 1.50 if self.style == "HighValue-Yaku" else 0.75
                keep_pen = dora_mult * float(dc[t]) + (aka_pen if is_aka else 0.0)
                if t < 27:
                    r = t % 9
                    keep_pen += 0.05 * (4 - abs(r - 4))
                    if chase_flush and (t // 9) == dom_suit:
                        keep_pen += 0.90
                elif chase_flush:
                    keep_pen += 0.45

                sh_w = 2.6 if self.style == "HighValue-Yaku" else 3.3
                score = -sh_w * sh + 0.14 * uke - keep_pen - def_w * float(tile_danger[t])
                score += float(self.rng.normal(0.0, 0.04))
                if score > best_score:
                    best_score = score
                    best_act = int(a)
            return best_act if best_act >= 0 else int(np.flatnonzero(legal_mask)[0])

        # Response phase: style-specific calling propensity
        if self.style == "Conservative-Fold":
            # Only call yakuhai pon if it brings us to tenpai and nobody is riichi
            if any(env.players[(seat + k) % 4].riichi_accepted for k in (1, 2, 3)):
                return ACT_PASS
        if self.style == "HighValue-Yaku":
            # Stay closed unless already open or yakuhai pon with >= 2 dora
            tot_d = int(np.sum((p.hand34 + p.meld_tiles34) * env._dora_counts())) + sum(p.aka_in_hand)
            if p.is_closed and tot_d < 2:
                return ACT_PASS

        if legal_mask[ACT_PON] or legal_mask[ACT_CHI_LOW] or legal_mask[ACT_CHI_MID] or legal_mask[ACT_CHI_HIGH]:
            cur_sh = calc_shanten(p.hand34, len(p.melds))
            round_w = 27 + env.round_wind
            seat_w = 27 + ((seat - env.oya) % 4)
            t = env.trigger_tile
            is_yk = (t >= 31 or t == round_w or t == seat_w)
            allow_aggressive_call = (self.style == "Fast-Furo")

            if legal_mask[ACT_PON]:
                h = p.hand34.copy()
                h[t] -= 2
                best_post = min(
                    calc_shanten(h - np.eye(34, dtype=np.int32)[d], len(p.melds) + 1)
                    for d in range(34) if h[d] > 0
                )
                if best_post < cur_sh:
                    if allow_aggressive_call and (is_yk or not p.is_closed or not is_yaochuu34(t)):
                        return ACT_PON
                    if is_yk or (not p.is_closed) or (self.style == "Aggressive-Push" and best_post == 0):
                        return ACT_PON

            if allow_aggressive_call or (not p.is_closed) or (self.style == "Aggressive-Push" and cur_sh <= 1):
                for act_chi, offsets in (
                    (ACT_CHI_LOW, (1, 2)),
                    (ACT_CHI_MID, (-1, 1)),
                    (ACT_CHI_HIGH, (-2, -1)),
                ):
                    if not legal_mask[act_chi]:
                        continue
                    h = p.hand34.copy()
                    h[t + offsets[0]] -= 1
                    h[t + offsets[1]] -= 1
                    if p.is_closed and (is_yaochuu34(t) or is_yaochuu34(t + offsets[0]) or is_yaochuu34(t + offsets[1])):
                        continue
                    best_post = min(
                        calc_shanten(h - np.eye(34, dtype=np.int32)[d], len(p.melds) + 1)
                        for d in range(34) if h[d] > 0
                    )
                    if best_post < cur_sh:
                        return act_chi
        return ACT_PASS

    def act_batch(self, envs, seats, masks) -> list[int]:
        return [self.act(e, s, m) for e, s, m in zip(envs, seats, masks)]


def _extract_action_risks(risk_probs34: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    """Map per-tile deal-in risk (34,) onto the 46-action space (0..33 tiles, 34..36 aka5, 37..45 = 0.0)."""
    r46 = np.zeros(46, dtype=np.float32)
    r46[:34] = risk_probs34
    for s in range(3):
        r46[ACT_AKA_BASE + s] = risk_probs34[AKA_TILE_IDX[s]]
    return r46


def _is_defensive_posture(env: RiichiMahjongEnv, seat: int) -> bool:
    turn = (70 - env.left_tiles) // 4
    any_opp_r = any(env.players[(seat + k) % 4].riichi_accepted for k in (1, 2, 3))
    any_opp_2m = any(len(env.players[(seat + k) % 4].melds) >= 2 for k in (1, 2, 3))
    return bool(any_opp_r or any_opp_2m or turn >= 8)


@dataclass
class BoundedRegretConfig:
    """Configuration for Structured Epsilon-Optimal Bounded-Regret Stochastic Policy."""
    name: str = "V5-BoundedRegret"
    avoid4_ckpt: str = V5_AVOID4_CKPT
    top1_ckpt: str = V5_TOP1_CKPT
    # Cross-style mixing weight alpha ~ Uniform[alpha_min, alpha_max] (1.0 = pure Avoid4, 0.0 = pure Top1)
    alpha_min: float = 0.55
    alpha_max: float = 0.95
    # Subspace-A: Indifference-set symmetry breaking (in centered V5 logit units)
    delta_tie: float = 0.55
    tie_prior_scale: float = 0.35
    tau_tie: float = 0.40
    # Subspace-B: Defensive safe-set satisficing sampling
    safe_risk_abs: float = 0.008        # < 0.8% calibrated Risk
    safe_risk_margin: float = 0.003     # <= Risk(best) + 0.3%
    delta_safe: float = 1.60            # Ignore minor residual Q tail noise among safe tiles when folding
    # Hard Regret & Risk Cap protecting Subspace-C!
    delta_cap: float = 0.85             # NEVER pick any action with Q(a*) - Q(a) > delta_cap!
    risk_cap: float = 0.010             # NEVER pick any action with Risk(a) - Risk(a*) > 1.0%!
    tau_cap: float = 0.55               # Smooth sampling temperature strictly inside C_hard
    # Optional direct sampling inside C_hard even outside Subspace-A/B
    sample_inside_cap: bool = True
    seed: int = 20261230


class BoundedRegretPolicy:
    """Epsilon-Optimal Bounded-Regret Stochastic Policy wrapping V5-Ultra-Avoid4 & V5-Ultra-Top1."""

    def __init__(self, cfg: BoundedRegretConfig) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self.rng = np.random.default_rng(cfg.seed)

        self.model_a4, _ = load_art_v5_checkpoint(cfg.avoid4_ckpt)
        self.model_a4.eval()
        self.use_blend = (cfg.alpha_min < 0.9999)
        if self.use_blend:
            self.model_t1, _ = load_art_v5_checkpoint(cfg.top1_ckpt)
            self.model_t1.eval()
        else:
            self.model_t1 = None

        # Per-episode randomized tie-break state (keyed by env id so vectorized envs each have own episode prior!)
        self._ep_state: dict[int, tuple[float, np.ndarray]] = {}

    def _get_episode_state(self, env_id: int) -> tuple[float, np.ndarray]:
        if env_id not in self._ep_state:
            alpha = float(self.rng.uniform(self.cfg.alpha_min, self.cfg.alpha_max)) if self.use_blend else 1.0
            # Zero-mean random tie-break prior on honors (27..33) & suit/terminal preferences (0..26)
            prior = np.zeros(46, dtype=np.float32)
            # Random permutation order across the 3 suits + honors
            suit_bias = self.rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
            for s in range(3):
                prior[s * 9 : (s + 1) * 9] = 0.5 * suit_bias[s] + self.rng.uniform(-0.5, 0.5, size=9).astype(np.float32)
            prior[27:34] = self.rng.uniform(-1.0, 1.0, size=7).astype(np.float32)
            for s in range(3):
                prior[ACT_AKA_BASE + s] = prior[AKA_TILE_IDX[s]]
            prior *= float(self.cfg.tie_prior_scale)
            self._ep_state[env_id] = (alpha, prior)
        return self._ep_state[env_id]

    def reset_episode(self, env_id: int) -> None:
        self._ep_state.pop(env_id, None)

    def select_action_from_scores(
        self,
        logits: np.ndarray,
        risk_probs34: np.ndarray,
        legal_mask: np.ndarray,
        own_shanten: int,
        is_defensive: bool,
        tie_prior: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Pure functional bounded-regret action selector (easily unit-testable!)."""
        r_gen = rng if rng is not None else self.rng
        legal_idxs = np.flatnonzero(legal_mask)
        if len(legal_idxs) <= 1:
            return int(legal_idxs[0]), {"mode": "forced", "c_size": 1, "self_regret": 0.0, "risk_diff": 0.0}

        q_leg = logits[legal_idxs].astype(np.float64)
        best_loc = int(np.argmax(q_leg))
        a_star = int(legal_idxs[best_loc])
        q_star = float(q_leg[best_loc])
        regrets = q_star - q_leg  # >= 0.0

        r46 = _extract_action_risks(risk_probs34, legal_mask)
        r_star = float(r46[a_star])
        r_leg = r46[legal_idxs]
        # For discard actions vs discard actions, enforce hard risk cap; non-discard actions compare cleanly
        is_disc_star = (a_star < 37)
        risk_diffs = np.where(
            (legal_idxs < 37) & is_disc_star,
            r_leg - r_star,
            0.0,
        )

        # 1. Subspace-B: Defensive Safe-Set Satisficing Sampling
        if own_shanten >= 2 and is_defensive and is_disc_star:
            safe_locs = [
                loc for loc, a in enumerate(legal_idxs)
                if a < 37
                and r46[a] <= (r_star + self.cfg.safe_risk_margin)
                and r46[a] < max(self.cfg.safe_risk_abs, r_star + self.cfg.safe_risk_margin)
                and regrets[loc] <= self.cfg.delta_safe
            ]
            if len(safe_locs) >= 2:
                # Smooth satisficing uniform/near-uniform sampling across defensive safe-set!
                pick_loc = int(r_gen.choice(safe_locs))
                a_ch = int(legal_idxs[pick_loc])
                return a_ch, {
                    "mode": "subspace_b_safe",
                    "c_size": len(safe_locs),
                    "self_regret": float(regrets[pick_loc]),
                    "risk_diff": float(max(0.0, risk_diffs[pick_loc])),
                }

        # 2. Hard Regret & Risk Cap Candidate Set C_hard (strictly protects Subspace-C!)
        hard_locs = [
            loc for loc in range(len(legal_idxs))
            if regrets[loc] <= self.cfg.delta_cap and risk_diffs[loc] <= self.cfg.risk_cap
        ]
        if not hard_locs:
            hard_locs = [best_loc]
        if len(hard_locs) == 1:
            return a_star, {"mode": "subspace_c_det", "c_size": 1, "self_regret": 0.0, "risk_diff": 0.0}

        # 3. Subspace-A: Indifference-Set Symmetry Breaking (strictly inside C_tie subset of C_hard!)
        tie_locs = [loc for loc in hard_locs if regrets[loc] <= self.cfg.delta_tie]
        if len(tie_locs) >= 2:
            t_acts = legal_idxs[tie_locs]
            t_scores = q_leg[tie_locs] + tie_prior[t_acts]
            if self.cfg.tau_tie > 1e-6:
                s = (t_scores - np.max(t_scores)) / self.cfg.tau_tie
                p = np.exp(s)
                p /= p.sum()
                pick_idx = int(r_gen.choice(len(tie_locs), p=p))
            else:
                pick_idx = int(np.argmax(t_scores))
            pick_loc = tie_locs[pick_idx]
            return int(legal_idxs[pick_loc]), {
                "mode": "subspace_a_tie",
                "c_size": len(tie_locs),
                "self_regret": float(regrets[pick_loc]),
                "risk_diff": float(max(0.0, risk_diffs[pick_loc])),
            }

        # 4. General Bounded-Regret Sampling strictly inside C_hard
        if self.cfg.sample_inside_cap and self.cfg.tau_cap > 1e-6:
            h_acts = legal_idxs[hard_locs]
            h_scores = q_leg[hard_locs] + 0.5 * tie_prior[h_acts]
            s = (h_scores - np.max(h_scores)) / self.cfg.tau_cap
            p = np.exp(s)
            p /= p.sum()
            pick_idx = int(r_gen.choice(len(hard_locs), p=p))
            pick_loc = hard_locs[pick_idx]
            return int(legal_idxs[pick_loc]), {
                "mode": "bounded_cap",
                "c_size": len(hard_locs),
                "self_regret": float(regrets[pick_loc]),
                "risk_diff": float(max(0.0, risk_diffs[pick_loc])),
            }

        return a_star, {"mode": "det_fallback", "c_size": 1, "self_regret": 0.0, "risk_diff": 0.0}

    @torch.inference_mode()
    def act_batch(self, envs, seats, masks) -> list[int]:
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

        kw = {
            "legal_mask": torch.from_numpy(np.stack(masks, axis=0)),
            "event_feats": torch.from_numpy(np.stack(ef_b, axis=0)),
            "event_tiles": torch.from_numpy(np.stack(et_b, axis=0)),
            "event_mask": torch.from_numpy(np.stack(em_b, axis=0)),
            "sp_edges": torch.from_numpy(np.stack(edg_b, axis=0)),
            "eg_global": torch.from_numpy(np.stack(egg_b, axis=0)),
            "eg_tile": torch.from_numpy(np.stack(egt_b, axis=0)),
        }
        obs_t = torch.from_numpy(np.stack(obs_b, axis=0))
        o_a4 = self.model_a4(obs_t, **kw)
        l_a4 = o_a4.policy_logits.numpy()
        r_a4 = torch.sigmoid(o_a4.risk_logits).numpy()

        if self.use_blend and self.model_t1 is not None:
            o_t1 = self.model_t1(obs_t, **kw)
            l_t1 = o_t1.policy_logits.numpy()
            r_t1 = torch.sigmoid(o_t1.risk_logits).numpy()
        else:
            l_t1, r_t1 = l_a4, r_a4

        acts = []
        for i, (e, s, m) in enumerate(zip(envs, seats, masks)):
            alpha, tie_prior = self._get_episode_state(id(e))
            # Center legal logits before blending so Avoid4 and Top1 scales match cleanly
            leg = np.flatnonzero(m)
            la = l_a4[i].copy()
            lt = l_t1[i].copy()
            la[leg] -= float(np.max(la[leg]))
            lt[leg] -= float(np.max(lt[leg]))
            logits = alpha * la + (1.0 - alpha) * lt
            risk_p = alpha * r_a4[i] + (1.0 - alpha) * r_t1[i]
            sh = calc_shanten(e.players[s].hand34, len(e.players[s].melds))
            is_def = _is_defensive_posture(e, s)
            a, _ = self.select_action_from_scores(logits, risk_p, m, sh, is_def, tie_prior)
            acts.append(a)
        return acts


class NaiveBoltzmannPolicy:
    """Ablation Control: Unbounded global softmax temperature sampling over V5-Ultra-Avoid4."""

    def __init__(self, temperature: float, ckpt: str = V5_AVOID4_CKPT, name: str = "Naive-Boltzmann", seed: int = 123) -> None:
        self.temperature = float(temperature)
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.model, _ = load_art_v5_checkpoint(ckpt)
        self.model.eval()

    @torch.inference_mode()
    def act_batch(self, envs, seats, masks) -> list[int]:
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
        out = self.model(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
            eg_global=torch.from_numpy(np.stack(egg_b, axis=0)),
            eg_tile=torch.from_numpy(np.stack(egt_b, axis=0)),
        )
        logits = out.policy_logits.numpy()
        acts = []
        for i, m in enumerate(masks):
            leg = np.flatnonzero(m)
            if len(leg) <= 1 or self.temperature <= 1e-6:
                acts.append(int(leg[int(np.argmax(logits[i, leg]))]))
            else:
                z = (logits[i, leg] - np.max(logits[i, leg])) / self.temperature
                p = np.exp(z)
                p /= p.sum()
                acts.append(int(self.rng.choice(leg, p=p)))
        return acts
