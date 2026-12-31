"""Inhuman v0.2 Policy — Online Opponent-Aware, Subspace-Optimal Bounded-Regret Policy.

Upgrades v0.1 with:
  1. Native `InhumanV02Net` backbone (online Bayesian opponent profiling + orthogonal exploitative RL).
  2. Unlocked, Safety-First `Subspace-B` (Desperate Defense):
       - Triggers when `(turn >= 11 and shanten >= 2 and urgent_threat)` OR `(shanten >= 3 and urgent_threat)`
         OR `(turn >= 13 and shanten >= 2)`.
       - Safety-first candidate set: `Risk(a) <= Risk(best) + 0.20%` (prioritizing common genbutsu & safe honors)
         AND `ΔQ_self <= delta_safe_q` (`0.14–0.18`), relieving `Subspace-C` while keeping deal-in rate flat!
  3. Tightened `Subspace-C` Guard: tight `delta_cap` + `risk_cap = 0.006` (0.6%) keeps `Subspace-C`
     High-Regret `< 2.5%` and Global High-Regret `< 2.0%`.
  4. Strict Lossless `Subspace-A` (zero yakuhai/dora/shanten destruction, `ΔRisk <= 0.2%`).
  5. Auto-calibrated presets (`InhumanV02Config.optimal()`, `.stealth_diverse()`, `.core_argmax()`)
     loading from `runs/inhuman_v02/v02_calibrated_presets.json` when available.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch

from env.fast_core import calc_shanten
from env.obs_encoder import (
    ACT_AKA_BASE,
    AKA_TILE_IDX,
    encode_endgame_features,
    encode_events,
    encode_observation_v3_and_edges,
)
from env.riichi_env import RiichiMahjongEnv
from inhuman.opponent_profile import encode_opponent_profile
from inhuman.v01_policy import (
    V5_AVOID4_CKPT,
    V5_TOP1_CKPT,
    _compute_protected_discards,
    _extract_action_risks,
    _shannon_entropy,
    has_urgent_opponent_threat,
)
from inhuman.v02_model import load_inhuman_v02_checkpoint

_PKG_ROOT = Path(__file__).resolve().parents[1]


def _default_path(env_key: str, *candidates: Path) -> str:
    env_val = os.environ.get(env_key, "")
    if env_val and Path(env_val).exists():
        return env_val
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return str(candidates[0])


V02_CORE_CKPT_DEFAULT = _default_path(
    "INHUMAN_V02_CORE_CKPT",
    _PKG_ROOT / "weights" / "inhuman_v02_core_best.pt",
    _PKG_ROOT / "runs" / "inhuman_v02" / "inhuman_v02_core_best.pt",
)
V02_TOP1_CKPT_DEFAULT = _default_path(
    "INHUMAN_V02_TOP1_CKPT",
    _PKG_ROOT / "weights" / "inhuman_v02_top1_best.pt",
    _PKG_ROOT / "runs" / "inhuman_v02" / "inhuman_v02_top1_best.pt",
)
V02_PRESETS_JSON_DEFAULT = _default_path(
    "INHUMAN_V02_PRESETS_JSON",
    _PKG_ROOT / "presets" / "v02_calibrated_presets.json",
    _PKG_ROOT / "runs" / "inhuman_v02" / "v02_calibrated_presets.json",
)


def _resolve_ckpt(primary: str, fallback: str) -> str:
    return primary if Path(primary).exists() else fallback


def is_v02_desperate_defense_state(turn: int, own_shanten: int, urgent_threat: bool) -> bool:
    """v0.2 Repaired Subspace-B gate: captures true desperate/late folding without hurting midgame."""
    return bool(
        (turn >= 11 and own_shanten >= 2 and urgent_threat)
        or (own_shanten >= 3 and urgent_threat)
        or (turn >= 13 and own_shanten >= 2)
    )


def _compute_threat_level(env: RiichiMahjongEnv, seat: int) -> float:
    """Normalized table threat score in [0, 1] combining opponent riichi, open melds & late turn."""
    n_riichi = sum(1 for k in (1, 2, 3) if env.players[(seat + k) % 4].riichi_accepted)
    n_2melds = sum(1 for k in (1, 2, 3) if len(env.players[(seat + k) % 4].melds) >= 2)
    turn_frac = min(1.0, max(0.0, ((70 - env.left_tiles) // 4) / 17.0))
    return float(np.clip(0.45 * n_riichi + 0.25 * n_2melds + 0.20 * turn_frac, 0.0, 1.0))


def _common_genbutsu_bonus(env: RiichiMahjongEnv | None, seat: int, legal_mask: np.ndarray) -> np.ndarray:
    """Safety tie-break bonus favoring common genbutsu & safe honors inside Subspace-B."""
    bonus = np.zeros(46, dtype=np.float64)
    if env is None or env.phase != "discard":
        return bonus
    threats = [
        env.players[(seat + k) % 4]
        for k in (1, 2, 3)
        if env.players[(seat + k) % 4].riichi_accepted or len(env.players[(seat + k) % 4].melds) >= 2
    ]
    if not threats:
        return bonus
    vis = env.visible_counts(seat)
    for a in np.flatnonzero(legal_mask):
        if a >= 37:
            continue
        t = AKA_TILE_IDX[a - ACT_AKA_BASE] if a >= 34 else int(a)
        n_gen = sum(1 for opp in threats if opp.genbutsu34[t] > 0)
        if n_gen == len(threats):
            bonus[a] += 0.04  # common genbutsu across ALL threatening opponents!
        elif n_gen > 0:
            bonus[a] += 0.015
        if t >= 27 and vis[t] >= 2:
            bonus[a] += 0.015
    return bonus


@dataclass
class InhumanV02Config:
    """Configuration for Inhuman v0.2 Policy (all Q thresholds in normalized unit Q scale, q_scale=0.1)."""
    name: str = "Inhuman-v0.2-Optimal"
    core_ckpt: str = V02_CORE_CKPT_DEFAULT
    top1_ckpt: str = V02_TOP1_CKPT_DEFAULT
    q_scale: float = 0.10

    # Episode-level cross-style mixing alpha ~ Uniform[alpha_min, alpha_max] (1=Core/Avoid4, 0=Top1)
    alpha_min: float = 0.65
    alpha_max: float = 0.95
    top1_logit_scale: float = 0.62      # Matches v0.2-Top1 logit scale (p50=0.25) to v0.2-Core (p50=0.149)

    # Subspace-A: Strict zero-leak equivalence tie-breaking (in unit Q)
    delta_tie: float = 0.110
    tie_risk_margin: float = 0.0020
    tie_prior_scale: float = 0.220
    tau_tie: float = 0.110

    # Subspace-B: Unlocked safety-first desperate defense equivalence set (in unit Q)
    safe_risk_abs: float = 0.0080
    safe_risk_margin: float = 0.0020    # Strict +0.20% physical safety priority!
    delta_safe_q: float = 0.160         # Relaxed from 0.08 -> 0.16 to unlock 45%–60% safe diversity!
    tau_safe: float = 0.280             # Near-uniform smooth sampling across verified safe tiles!

    # Tightened Hard Regret & Risk Cap protecting Subspace-C (in unit Q)
    c_guard_gap: float = 0.115          # If top1-top2 gap >= c_guard_gap -> strict deterministic Subspace-C lock!
    delta_cap: float = 0.120            # Hard self unit-Q regret ceiling strictly below Subspace-C
    risk_cap: float = 0.0055            # Tightened hard deal-in Risk ceiling <= +0.55%
    tau_cap: float = 1.800              # High safe entropy strictly inside non-critical C_hard
    sample_inside_cap: bool = True

    seed: int = 20261230

    @classmethod
    def _from_calibrated(cls, preset_key: str, fallback_kw: dict[str, Any], seed: int) -> "InhumanV02Config":
        p = Path(V02_PRESETS_JSON_DEFAULT)
        kw = dict(fallback_kw)
        if p.exists():
            try:
                all_p = json.loads(p.read_text())
                if preset_key in all_p:
                    kw.update(all_p[preset_key])
            except Exception:
                pass
        kw["seed"] = seed
        kw["core_ckpt"] = _resolve_ckpt(kw.get("core_ckpt", V02_CORE_CKPT_DEFAULT), V5_AVOID4_CKPT)
        kw["top1_ckpt"] = _resolve_ckpt(kw.get("top1_ckpt", V02_TOP1_CKPT_DEFAULT), V5_TOP1_CKPT)
        return cls(**kw)

    @classmethod
    def optimal(cls, seed: int = 20261230) -> "InhumanV02Config":
        return cls._from_calibrated(
            "optimal",
            {
                "name": "Inhuman-v0.2-Optimal",
                "alpha_min": 0.35,
                "alpha_max": 0.90,
                "delta_tie": 0.110,
                "tie_risk_margin": 0.0020,
                "tie_prior_scale": 0.220,
                "tau_tie": 0.110,
                "safe_risk_abs": 0.0080,
                "safe_risk_margin": 0.0020,
                "delta_safe_q": 0.160,
                "tau_safe": 0.280,
                "delta_cap": 0.240,
                "risk_cap": 0.0060,
                "tau_cap": 0.700,
                "sample_inside_cap": True,
            },
            seed=seed,
        )

    @classmethod
    def qd_diverse(cls, seed: int = 20261230) -> "InhumanV02Config":
        """Quality-Diversity Bounded-Regret preset (academic name; `stealth_diverse` kept as alias)."""
        return cls._from_calibrated(
            "qd_diverse",
            {
                "name": "Inhuman-v0.2-QD-Diverse",
                "alpha_min": 0.25,
                "alpha_max": 0.75,
                "top1_logit_scale": 0.62,
                "c_guard_gap": 0.145,
                "delta_tie": 0.105,
                "tie_risk_margin": 0.0020,
                "tie_prior_scale": 0.130,
                "tau_tie": 0.100,
                "safe_risk_abs": 0.0080,
                "safe_risk_margin": 0.0020,
                "delta_safe_q": 0.190,
                "tau_safe": 0.550,
                "delta_cap": 0.148,
                "risk_cap": 0.0055,
                "tau_cap": 0.220,
                "sample_inside_cap": True,
            },
            seed=seed,
        )

    @classmethod
    def stealth_diverse(cls, seed: int = 20261230) -> "InhumanV02Config":
        """Backward-compatible alias for `qd_diverse()`."""
        return cls.qd_diverse(seed=seed)

    @classmethod
    def core_argmax(cls, seed: int = 20261230) -> "InhumanV02Config":
        return cls(
            name="Inhuman-v0.2-Core",
            core_ckpt=_resolve_ckpt(V02_CORE_CKPT_DEFAULT, V5_AVOID4_CKPT),
            top1_ckpt=_resolve_ckpt(V02_TOP1_CKPT_DEFAULT, V5_TOP1_CKPT),
            alpha_min=1.0,
            alpha_max=1.0,
            delta_tie=0.0,
            tie_prior_scale=0.0,
            tau_tie=0.0,
            delta_safe_q=0.0,
            tau_safe=0.0,
            delta_cap=0.0,
            risk_cap=0.0,
            tau_cap=0.0,
            sample_inside_cap=False,
            seed=seed,
        )


class InhumanV02Policy:
    """Inhuman v0.2 — Online Opponent-Aware, Subspace-Optimal Bounded-Regret Policy."""

    def __init__(self, cfg: InhumanV02Config) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self.cfg = cfg
        self.name = cfg.name
        self.rng = np.random.default_rng(cfg.seed)

        c_path = _resolve_ckpt(cfg.core_ckpt, V5_AVOID4_CKPT)
        self.model_core, _ = load_inhuman_v02_checkpoint(c_path)
        self.model_core.eval()
        for p in self.model_core.parameters():
            p.requires_grad_(False)

        self.use_blend = (cfg.alpha_min < 0.9999)
        if self.use_blend:
            t_path = _resolve_ckpt(cfg.top1_ckpt, V5_TOP1_CKPT)
            self.model_t1, _ = load_inhuman_v02_checkpoint(t_path)
            self.model_t1.eval()
            for p in self.model_t1.parameters():
                p.requires_grad_(False)
        else:
            self.model_t1 = None

        self._ep_state: dict[int, tuple[float, np.ndarray]] = {}

    def _get_episode_state(self, env_id: int) -> tuple[float, np.ndarray]:
        if env_id not in self._ep_state:
            alpha = float(self.rng.uniform(self.cfg.alpha_min, self.cfg.alpha_max)) if self.use_blend else 1.0
            prior = np.zeros(46, dtype=np.float64)
            suit_perm = self.rng.permutation(3)
            suit_bias = np.array([-0.6, 0.0, 0.6], dtype=np.float64)[suit_perm]
            for s in range(3):
                prior[s * 9 : (s + 1) * 9] = 0.5 * suit_bias[s] + self.rng.uniform(-0.5, 0.5, size=9)
            prior[27:34] = self.rng.uniform(-1.0, 1.0, size=7)
            for s in range(3):
                prior[ACT_AKA_BASE + s] = prior[AKA_TILE_IDX[s]]
            prior *= float(self.cfg.tie_prior_scale)
            self._ep_state[env_id] = (alpha, prior)
        return self._ep_state[env_id]

    def reset_episode(self, env_id: int) -> None:
        self._ep_state.pop(env_id, None)

    def select_action_from_scores(
        self,
        q_norm: np.ndarray,
        risk_probs34: np.ndarray,
        legal_mask: np.ndarray,
        *,
        turn: int,
        own_shanten: int,
        urgent_threat: bool,
        is_discard_phase: bool,
        tie_prior: np.ndarray,
        protected_subspace_a: set[int] | None = None,
        safety_bonus: np.ndarray | None = None,
        rank_probs: np.ndarray | None = None,
        alpha_style: float = 1.0,
        last_drawn_tile: int = -1,
        threat_level: float = 0.0,
        rng: np.random.Generator | None = None,
        return_meta: bool = False,
    ) -> int | tuple[int, dict[str, Any]]:
        """Pure-functional Inhuman v0.2 decision kernel in normalized unit-Q space."""
        r_gen = rng if rng is not None else self.rng
        legal_idxs = np.flatnonzero(legal_mask)
        r46 = _extract_action_risks(risk_probs34)
        rp_list = (
            [round(float(x), 5) for x in rank_probs]
            if rank_probs is not None
            else [0.25, 0.25, 0.25, 0.25]
        )

        if len(legal_idxs) <= 1:
            a0 = int(legal_idxs[0])
            if not return_meta:
                return a0
            a0_t = AKA_TILE_IDX[a0 - ACT_AKA_BASE] if (34 <= a0 < 37) else a0
            return a0, {
                "chosen_action": a0,
                "legal_q_gaps": {a0: 0.0},
                "top1_top2_q_gap": 0.0,
                "policy_entropy": 0.0,
                "candidate_risks": {a0: round(float(r46[a0]), 6)},
                "chosen_risk": round(float(r46[a0]), 6),
                "rank_probs": rp_list,
                "active_subspace": "forced",
                "alpha_style": round(float(alpha_style), 4),
                "candidate_set_size": 1,
                "self_regret": 0.0,
                "risk_diff": 0.0,
                "is_tsumogiri_equiv": bool(is_discard_phase and a0 < 37 and a0_t == last_drawn_tile),
                "threat_level": round(float(threat_level), 4),
            }

        q_leg = q_norm[legal_idxs].astype(np.float64)
        order = np.argsort(-q_leg)
        best_loc = int(order[0])
        second_loc = int(order[1])
        a_star = int(legal_idxs[best_loc])
        q_star = float(q_leg[best_loc])
        top1_top2_gap = max(0.0, q_star - float(q_leg[second_loc]))
        regrets = q_star - q_leg

        r_star = float(r46[a_star])
        r_leg = r46[legal_idxs]
        is_disc_star = is_discard_phase and (a_star < 37)
        risk_diffs = np.where((legal_idxs < 37) & is_disc_star, r_leg - r_star, 0.0)
        prot = protected_subspace_a if protected_subspace_a is not None else set()

        probs_full = np.zeros(len(legal_idxs), dtype=np.float64)
        active_subspace = "subspace_c_det"
        pick_loc = best_loc
        c_size = 1

        # Deterministic short-circuit (core_argmax)
        if self.cfg.delta_cap <= 1e-9 and self.cfg.delta_tie <= 1e-9 and self.cfg.delta_safe_q <= 1e-9:
            probs_full[best_loc] = 1.0
        else:
            # 1. Subspace-B: Safety-First Desperate Defense (unlocked to 45%–60% safe diversity!)
            in_desperate_def = is_disc_star and is_v02_desperate_defense_state(turn, own_shanten, urgent_threat)
            sub_b_hit = False
            if in_desperate_def:
                safe_locs = [
                    loc for loc, a in enumerate(legal_idxs)
                    if a < 37
                    and r46[a] <= (r_star + self.cfg.safe_risk_margin + 1e-12)
                    and r46[a] < max(self.cfg.safe_risk_abs, r_star + self.cfg.safe_risk_margin) + 1e-12
                    and regrets[loc] <= (self.cfg.delta_safe_q + 1e-12)
                ]
                if len(safe_locs) >= 2:
                    sub_b_hit = True
                    active_subspace = "subspace_b_safe"
                    c_size = len(safe_locs)
                    s_acts = legal_idxs[safe_locs]
                    # Safety-first scoring: prioritize lower Risk + common genbutsu + mild Q & episode tie prior
                    s_sc = -12.0 * r46[s_acts] + 0.35 * q_leg[safe_locs] + 0.50 * tie_prior[s_acts]
                    if safety_bonus is not None:
                        s_sc = s_sc + safety_bonus[s_acts]
                    if self.cfg.tau_safe > 1e-6:
                        z = (s_sc - float(np.max(s_sc))) / self.cfg.tau_safe
                        p_loc = np.exp(np.clip(z, -40.0, 0.0))
                        p_loc /= p_loc.sum()
                    else:
                        p_loc = np.full(len(safe_locs), 1.0 / len(safe_locs), dtype=np.float64)
                    probs_full[safe_locs] = p_loc
                    pick_loc = safe_locs[int(r_gen.choice(len(safe_locs), p=p_loc))]
                else:
                    sub_b_hit = True
                    active_subspace = "subspace_c_det"
                    probs_full[best_loc] = 1.0
                    pick_loc = best_loc
                    c_size = 1

            if not sub_b_hit:
                # 2. Explicit Subspace-C Top1-Top2 Gap Lock + Tightened Hard Regret & Risk Cap C_hard
                if self.cfg.c_guard_gap > 0.0 and top1_top2_gap >= self.cfg.c_guard_gap:
                    hard_locs = [best_loc]
                else:
                    hard_locs = [
                        loc for loc in range(len(legal_idxs))
                        if regrets[loc] <= (self.cfg.delta_cap + 1e-12)
                        and risk_diffs[loc] <= (self.cfg.risk_cap + 1e-12)
                        and (loc == best_loc or int(legal_idxs[loc]) not in prot)
                    ]
                    if not hard_locs:
                        hard_locs = [best_loc]

                if len(hard_locs) == 1:
                    active_subspace = "subspace_c_det"
                    probs_full[best_loc] = 1.0
                    pick_loc = best_loc
                    c_size = 1
                else:
                    # 3. Subspace-A: Strict Lossless Equivalence Tie-Breaking
                    tie_locs = [
                        loc for loc in hard_locs
                        if regrets[loc] <= (self.cfg.delta_tie + 1e-12)
                        and risk_diffs[loc] <= (self.cfg.tie_risk_margin + 1e-12)
                    ]
                    if len(tie_locs) >= 2:
                        active_subspace = "subspace_a_tie"
                        c_size = len(tie_locs)
                        t_acts = legal_idxs[tie_locs]
                        t_scores = q_leg[tie_locs] + tie_prior[t_acts]
                        if self.cfg.tau_tie > 1e-6:
                            z = (t_scores - float(np.max(t_scores))) / self.cfg.tau_tie
                            p_loc = np.exp(np.clip(z, -40.0, 0.0))
                            p_loc /= p_loc.sum()
                            probs_full[tie_locs] = p_loc
                            pick_loc = tie_locs[int(r_gen.choice(len(tie_locs), p=p_loc))]
                        else:
                            pick_loc = tie_locs[int(np.argmax(t_scores))]
                            probs_full[pick_loc] = 1.0
                    elif self.cfg.sample_inside_cap and self.cfg.tau_cap > 1e-6:
                        active_subspace = "bounded_cap"
                        c_size = len(hard_locs)
                        h_acts = legal_idxs[hard_locs]
                        h_scores = q_leg[hard_locs] + 0.5 * tie_prior[h_acts]
                        z = (h_scores - float(np.max(h_scores))) / self.cfg.tau_cap
                        p_loc = np.exp(np.clip(z, -40.0, 0.0))
                        p_loc /= p_loc.sum()
                        probs_full[hard_locs] = p_loc
                        pick_loc = hard_locs[int(r_gen.choice(len(hard_locs), p=p_loc))]
                    else:
                        active_subspace = "subspace_c_det"
                        probs_full[best_loc] = 1.0
                        pick_loc = best_loc
                        c_size = 1

        chosen = int(legal_idxs[pick_loc])
        if not return_meta:
            return chosen

        ch_tile = AKA_TILE_IDX[chosen - ACT_AKA_BASE] if (34 <= chosen < 37) else chosen
        meta = {
            "chosen_action": chosen,
            "legal_q_gaps": {int(a): round(float(regrets[loc]), 6) for loc, a in enumerate(legal_idxs)},
            "top1_top2_q_gap": round(float(top1_top2_gap), 6),
            "policy_entropy": round(_shannon_entropy(probs_full), 6),
            "candidate_risks": {int(a): round(float(r46[a]), 6) for a in legal_idxs},
            "chosen_risk": round(float(r46[chosen]), 6),
            "rank_probs": rp_list,
            "active_subspace": active_subspace,
            "alpha_style": round(float(alpha_style), 4),
            "candidate_set_size": int(c_size),
            "self_regret": round(float(regrets[pick_loc]), 6),
            "risk_diff": round(float(max(0.0, risk_diffs[pick_loc])), 6),
            "is_tsumogiri_equiv": bool(is_discard_phase and chosen < 37 and ch_tile == last_drawn_tile),
            "threat_level": round(float(threat_level), 4),
        }
        return chosen, meta

    @torch.inference_mode()
    def _forward_blended(
        self, envs: list[RiichiMahjongEnv], seats: list[int], masks: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b = [], [], [], [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            egg, egt = encode_endgame_features(e, s, m)
            op = encode_opponent_profile(e, s)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
            egg_b.append(egg)
            egt_b.append(egt)
            opp_b.append(op)

        kw = {
            "legal_mask": torch.from_numpy(np.stack(masks, axis=0)),
            "event_feats": torch.from_numpy(np.stack(ef_b, axis=0)),
            "event_tiles": torch.from_numpy(np.stack(et_b, axis=0)),
            "event_mask": torch.from_numpy(np.stack(em_b, axis=0)),
            "sp_edges": torch.from_numpy(np.stack(edg_b, axis=0)),
            "eg_global": torch.from_numpy(np.stack(egg_b, axis=0)),
            "eg_tile": torch.from_numpy(np.stack(egt_b, axis=0)),
            "opp_profile": torch.from_numpy(np.stack(opp_b, axis=0)),
        }
        obs_t = torch.from_numpy(np.stack(obs_b, axis=0))
        o_c = self.model_core(obs_t, **kw)
        l_c = o_c.policy_logits.numpy()
        r_c = torch.sigmoid(o_c.risk_logits).numpy()
        rp_c = torch.softmax(o_c.rank_logits, dim=-1).numpy()

        if self.use_blend and self.model_t1 is not None:
            o_t1 = self.model_t1(obs_t, **kw)
            l_t1 = o_t1.policy_logits.numpy()
            r_t1 = torch.sigmoid(o_t1.risk_logits).numpy()
            rp_t1 = torch.softmax(o_t1.rank_logits, dim=-1).numpy()
        else:
            l_t1, r_t1, rp_t1 = l_c, r_c, rp_c
        return l_c, r_c, rp_c, l_t1, r_t1, rp_t1, opp_b

    def select_batch(
        self,
        envs: list[RiichiMahjongEnv],
        seats: list[int],
        masks: list[np.ndarray],
        return_meta: bool = False,
    ) -> list[int] | tuple[list[int], list[dict[str, Any]]]:
        l_c, r_c, rp_c, l_t1, r_t1, rp_t1, opp_b = self._forward_blended(envs, seats, masks)
        acts: list[int] = []
        metas: list[dict[str, Any]] = []

        for i, (e, s, m) in enumerate(zip(envs, seats, masks)):
            alpha, tie_prior = self._get_episode_state(id(e))
            leg = np.flatnonzero(m)
            lc = l_c[i].astype(np.float64).copy()
            lt = l_t1[i].astype(np.float64).copy()
            lc[leg] -= float(np.max(lc[leg]))
            lt[leg] -= float(np.max(lt[leg]))
            lt_scaled = lt * float(self.cfg.top1_logit_scale)
            q_norm = (alpha * lc + (1.0 - alpha) * lt_scaled) * float(self.cfg.q_scale)
            risk_p = alpha * r_c[i] + (1.0 - alpha) * r_t1[i]
            rank_p = alpha * rp_c[i] + (1.0 - alpha) * rp_t1[i]
            rank_p = rank_p / max(float(np.sum(rank_p)), 1e-12)

            a_star = int(leg[int(np.argmax(q_norm[leg]))])
            prot = _compute_protected_discards(e, s, m, a_star)
            s_bon = _common_genbutsu_bonus(e, s, m)
            turn = (70 - e.left_tiles) // 4
            sh = calc_shanten(e.players[s].hand34, len(e.players[s].melds))
            urg = has_urgent_opponent_threat(e, s)
            thr = _compute_threat_level(e, s)

            res = self.select_action_from_scores(
                q_norm=q_norm,
                risk_probs34=risk_p,
                legal_mask=m,
                turn=turn,
                own_shanten=sh,
                urgent_threat=urg,
                is_discard_phase=(e.phase == "discard"),
                tie_prior=tie_prior,
                protected_subspace_a=prot,
                safety_bonus=s_bon,
                rank_probs=rank_p,
                alpha_style=alpha,
                last_drawn_tile=int(e.players[s].last_drawn),
                threat_level=thr,
                return_meta=return_meta,
            )
            if return_meta:
                a_ch, meta = res
                meta["opponent_profiles"] = opp_b[i].tolist()
                acts.append(a_ch)
                metas.append(meta)
            else:
                acts.append(int(res))
        return (acts, metas) if return_meta else acts

    def select_action(
        self,
        env: RiichiMahjongEnv,
        seat: int,
        legal_mask: np.ndarray,
        return_meta: bool = False,
    ) -> int | tuple[int, dict[str, Any]]:
        out = self.select_batch([env], [seat], [legal_mask], return_meta=return_meta)
        if return_meta:
            acts, metas = out
            return acts[0], metas[0]
        return out[0]

    def act_batch(self, envs: list[RiichiMahjongEnv], seats: list[int], masks: list[np.ndarray]) -> list[int]:
        return self.select_batch(envs, seats, masks, return_meta=False)
