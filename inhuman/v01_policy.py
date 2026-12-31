"""Inhuman v0.1 Policy — Lossless Subspace-Gated Bounded-Regret Stochastic Policy.

Integrates `V5-Ultra-Avoid4` and `V5-Ultra-Top1` with strict subspace-aware gating that fixes
both Subspace-A and Subspace-B high-regret leaks identified in the `qd_pareto` ablation:
  1. Strict Lossless Subspace-A (Symmetry Breaking):
       - NO unconditional "early-turn honor" heuristic!
       - Only activates when >= 2 legal actions satisfy BOTH:
           * normalized Q gap `q(a*) - q(a) <= delta_tie` (e.g., 0.015–0.05 unit Q), AND
           * immediate risk diff `Risk(a) - Risk(a*) <= tie_risk_margin` (0.2%), AND
           * structural protection: NEVER breaks yakuhai pairs (dragons / seat / round wind >= 2),
             NEVER discards dora/aka when `a*` is not dora/aka, NEVER increases shanten (`sh(a) > sh(a*)`).
  2. Desperate-Defense-Only Subspace-B (Safe-Set Satisficing):
       - ONLY activates on discard phase when truly folding:
           `(turn >= 12 and own_shanten >= 2) OR (has_urgent_threat and own_shanten >= 3)`
         (where `has_urgent_threat = any opp riichi_accepted OR any opp >= 2 open melds`).
       - Safe candidate set requires BOTH:
           * `Risk(a) <= Risk(a*) + safe_risk_margin` (0.25%) AND `Risk(a) < max(safe_risk_abs, Risk(a*)+0.25%)`, AND
           * `q(a*) - q(a) <= delta_safe_q` (e.g. 0.08 unit Q — preserves mawashi-uchi / keishiki-tenpai!).
  3. Episode-Level Cross-Style Mixing + Hard Subspace-C Guard:
       - Per-Hanchan style weight `alpha ~ Uniform[alpha_min, alpha_max]` blending `V5-Ultra-Avoid4`
         and `V5-Ultra-Top1` normalized values, calibrated risks, and 4-rank probabilities.
       - Hard cap `C_hard = {a | q(a*)-q(a) <= delta_cap and Risk(a)-Risk(a*) <= risk_cap}` protects
         high-gradient Subspace-C states from severe blunders.
  4. Standardized Pure-Math Diagnostic Metadata Interface (`return_meta=True`).

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from dataclasses import dataclass
from typing import Any
import numpy as np
import torch

from env.fast_core import calc_shanten, eval_discards
from env.obs_encoder import (
    ACT_AKA_BASE,
    AKA_TILE_IDX,
    encode_endgame_features,
    encode_events,
    encode_observation_v3_and_edges,
)
from env.riichi_env import RiichiMahjongEnv
from models.v5_factory import load_art_v5_checkpoint

V5_AVOID4_CKPT = "/data3/whn/mahjong_art/runs/v5_rl_avoid4/v5_ultra_avoid4_best.pt"
V5_TOP1_CKPT = "/data3/whn/mahjong_art/runs/v5_rl_top1/v5_ultra_top1_best.pt"


def _extract_action_risks(risk_probs34: np.ndarray) -> np.ndarray:
    r46 = np.zeros(46, dtype=np.float64)
    r46[:34] = risk_probs34.astype(np.float64)
    for s in range(3):
        r46[ACT_AKA_BASE + s] = float(risk_probs34[AKA_TILE_IDX[s]])
    return r46


def has_urgent_opponent_threat(env: RiichiMahjongEnv, seat: int) -> bool:
    """True if any opponent has declared riichi or has >= 2 open melds."""
    for k in (1, 2, 3):
        opp = env.players[(seat + k) % 4]
        if opp.riichi_accepted or len(opp.melds) >= 2:
            return True
    return False


def is_desperate_defense_state(turn: int, own_shanten: int, urgent_threat: bool) -> bool:
    """Repaired Subspace-B gate: ONLY activate in true late/desperate folding states!"""
    return bool((turn >= 12 and own_shanten >= 2) or (urgent_threat and own_shanten >= 3))


def _shannon_entropy(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    if len(p) <= 1:
        return 0.0
    return float(-np.sum(p * np.log(p)))


def _compute_protected_discards(
    env: RiichiMahjongEnv | None,
    seat: int,
    legal_mask: np.ndarray,
    a_star: int,
) -> set[int]:
    """Identify discard actions that MUST NOT enter Subspace-A equivalence set
    (yakuhai pairs/triplets, dora/aka when a* isn't dora/aka, or shanten-worsening discards).
    """
    protected: set[int] = set()
    if env is None or env.phase != "discard" or a_star >= 37:
        return protected
    p = env.players[seat]
    dc = env._dora_counts()
    vis = env.visible_counts(seat)
    sh_arr, _ = eval_discards(p.hand34, vis, len(p.melds))

    star_is_aka = a_star >= 34
    star_t = AKA_TILE_IDX[a_star - ACT_AKA_BASE] if star_is_aka else int(a_star)
    star_sh = int(sh_arr[star_t])
    star_dora = int(dc[star_t]) + (1 if star_is_aka else 0)

    round_w = 27 + (env.round_wind % 4)
    seat_w = 27 + ((seat - env.oya) % 4)
    yakuhai_set = {31, 32, 33, round_w, seat_w}

    for a in np.flatnonzero(legal_mask):
        if a >= 37 or a == a_star:
            continue
        is_aka = a >= 34
        t = AKA_TILE_IDX[a - ACT_AKA_BASE] if is_aka else int(a)
        cand_dora = int(dc[t]) + (1 if is_aka else 0)
        # Never sacrifice dora/aka compared to a* inside Subspace-A
        if cand_dora > star_dora:
            protected.add(int(a))
            continue
        # Never break yakuhai pair/triplet inside Subspace-A
        if t in yakuhai_set and int(p.hand34[t]) >= 2:
            protected.add(int(a))
            continue
        # Never increase shanten relative to a* inside Subspace-A
        if int(sh_arr[t]) > star_sh:
            protected.add(int(a))
            continue
    return protected


@dataclass
class InhumanV01Config:
    """Configuration for Inhuman v0.1 Policy (all Q thresholds in normalized unit Q scale, q_scale=0.1)."""
    name: str = "Inhuman-v0.1-Balanced"
    avoid4_ckpt: str = V5_AVOID4_CKPT
    top1_ckpt: str = V5_TOP1_CKPT
    q_scale: float = 0.10               # Converts V5 CQL-distilled logits (~10x) to unit Q scale

    # Episode-level cross-style mixing alpha ~ Uniform[alpha_min, alpha_max] (1=Avoid4, 0=Top1)
    alpha_min: float = 0.30
    alpha_max: float = 0.90

    # Subspace-A: Strict zero-leak equivalence tie-breaking (in unit Q!)
    delta_tie: float = 0.120            # Max unit-Q gap for strict tie-break set (~0.07 Mortal unit-Q)
    tie_risk_margin: float = 0.002      # Max Risk(a) - Risk(a*) <= 0.2%
    tie_prior_scale: float = 0.220      # Per-Hanchan random symmetry tie-break amplitude
    tau_tie: float = 0.100              # Sampling temperature inside strict Subspace-A tie set

    # Subspace-B: Desperate-defense-only safe equivalence set (in unit Q!)
    safe_risk_abs: float = 0.008        # < 0.8% calibrated immediate deal-in Risk
    safe_risk_margin: float = 0.0025    # <= Risk(best) + 0.25%
    delta_safe_q: float = 0.080         # Max unit-Q gap among safe discards (preserves mawashi/keiten!)
    tau_safe: float = 0.080             # Smooth temperature inside Subspace-B safe set

    # Hard Regret & Risk Cap protecting Subspace-C (in unit Q!)
    delta_cap: float = 0.300            # Hard self unit-Q regret ceiling (~0.18 Mortal unit-Q)
    risk_cap: float = 0.010             # Hard deal-in Risk ceiling <= +1.0%
    tau_cap: float = 0.800              # Sampling temperature strictly inside C_hard
    sample_inside_cap: bool = True

    seed: int = 20261230

    @classmethod
    def balanced(cls, seed: int = 20261230) -> "InhumanV01Config":
        return cls(name="Inhuman-v0.1-Balanced", seed=seed)

    @classmethod
    def divergent(cls, seed: int = 20261230) -> "InhumanV01Config":
        return cls(
            name="Inhuman-v0.1-Divergent",
            alpha_min=0.10,
            alpha_max=0.85,
            delta_tie=0.140,
            tie_risk_margin=0.002,
            tie_prior_scale=0.300,
            tau_tie=0.140,
            safe_risk_abs=0.008,
            safe_risk_margin=0.0025,
            delta_safe_q=0.090,
            tau_safe=0.090,
            delta_cap=0.350,
            risk_cap=0.010,
            tau_cap=1.150,
            sample_inside_cap=True,
            seed=seed,
        )


class InhumanV01Policy:
    """Inhuman v0.1 — Lossless Subspace-Gated Bounded-Regret Policy over V5-Ultra-Avoid4 & V5-Ultra-Top1."""

    def __init__(self, cfg: InhumanV01Config) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self.cfg = cfg
        self.name = cfg.name
        self.rng = np.random.default_rng(cfg.seed)

        self.model_a4, _ = load_art_v5_checkpoint(cfg.avoid4_ckpt)
        self.model_a4.eval()
        for p in self.model_a4.parameters():
            p.requires_grad_(False)

        self.use_blend = (cfg.alpha_min < 0.9999)
        if self.use_blend:
            self.model_t1, _ = load_art_v5_checkpoint(cfg.top1_ckpt)
            self.model_t1.eval()
            for p in self.model_t1.parameters():
                p.requires_grad_(False)
        else:
            self.model_t1 = None

        # Per-Hanchan randomized style weight & symmetry tie-break prior keyed by episode/env id
        self._ep_state: dict[int, tuple[float, np.ndarray]] = {}

    def _get_episode_state(self, env_id: int) -> tuple[float, np.ndarray]:
        if env_id not in self._ep_state:
            alpha = float(self.rng.uniform(self.cfg.alpha_min, self.cfg.alpha_max)) if self.use_blend else 1.0
            prior = np.zeros(46, dtype=np.float64)
            # Random per-Hanchan suit & honor permutation bias (zero-mean symmetry breaking)
            suit_perm = self.rng.permutation(3)
            suit_bias = np.array([-0.6, 0.0, 0.6], dtype=np.float64)[suit_perm]
            for s in range(3):
                prior[s * 9 : (s + 1) * 9] = 0.5 * suit_bias[s] + self.rng.uniform(-0.5, 0.5, size=9)
            # Guest winds & dragons random tie-break ordering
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
        rank_probs: np.ndarray | None = None,
        alpha_style: float = 1.0,
        rng: np.random.Generator | None = None,
        return_meta: bool = False,
    ) -> int | tuple[int, dict[str, Any]]:
        """Pure-functional, unit-testable Inhuman v0.1 decision kernel in normalized unit-Q space."""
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
            return a0, {
                "chosen_action": a0,
                "legal_q_gaps": {a0: 0.0},
                "policy_entropy": 0.0,
                "candidate_risks": {a0: round(float(r46[a0]), 6)},
                "rank_probs": rp_list,
                "active_subspace": "forced",
                "alpha_style": round(float(alpha_style), 4),
                "candidate_set_size": 1,
                "self_regret": 0.0,
                "risk_diff": 0.0,
            }

        q_leg = q_norm[legal_idxs].astype(np.float64)
        best_loc = int(np.argmax(q_leg))
        a_star = int(legal_idxs[best_loc])
        q_star = float(q_leg[best_loc])
        regrets = q_star - q_leg  # >= 0.0 in normalized unit Q

        r_star = float(r46[a_star])
        r_leg = r46[legal_idxs]
        is_disc_star = is_discard_phase and (a_star < 37)
        risk_diffs = np.where((legal_idxs < 37) & is_disc_star, r_leg - r_star, 0.0)

        prot = protected_subspace_a if protected_subspace_a is not None else set()

        # Sampling distribution over `legal_idxs` (for exact Shannon entropy reporting)
        probs_full = np.zeros(len(legal_idxs), dtype=np.float64)
        active_subspace = "subspace_c_det"
        pick_loc = best_loc
        c_size = 1

        # 1. Subspace-B: Desperate-Defense-Only Safe Equivalence Set
        #    ONLY activates when (turn >= 12 & shanten >= 2) OR (urgent_threat & shanten >= 3),
        #    AND candidate satisfies BOTH Risk <= Risk(best)+0.25% AND ΔQ <= delta_safe_q!
        #    If desperate defense is active but <2 candidates satisfy the strict bound, stay deterministic
        #    (NEVER fall through to wider bounded_cap and break folding shapes!).
        in_desperate_def = is_disc_star and is_desperate_defense_state(turn, own_shanten, urgent_threat)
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
                if self.cfg.tau_safe > 1e-6:
                    s_sc = q_leg[safe_locs]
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
            # 2. Hard Regret & Risk Cap Candidate Set C_hard (strictly protects Subspace-C!)
            #    Also exclude structurally protected discards (yakuhai pairs/dora/shanten-worsening)
            #    unless it is a_star itself, preventing Subspace-A/early-hand leakage!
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
                #    Requires ΔQ <= delta_tie AND ΔRisk <= 0.2% AND NOT structurally protected!
                tie_locs = [
                    loc for loc in hard_locs
                    if regrets[loc] <= (self.cfg.delta_tie + 1e-12)
                    and risk_diffs[loc] <= (self.cfg.tie_risk_margin + 1e-12)
                    and int(legal_idxs[loc]) not in prot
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
                        best_t = int(np.argmax(t_scores))
                        pick_loc = tie_locs[best_t]
                        probs_full[pick_loc] = 1.0
                elif self.cfg.sample_inside_cap and self.cfg.tau_cap > 1e-6:
                    # 4. General Bounded-Regret Sampling strictly inside C_hard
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

        meta = {
            "chosen_action": chosen,
            "legal_q_gaps": {int(a): round(float(regrets[loc]), 6) for loc, a in enumerate(legal_idxs)},
            "policy_entropy": round(_shannon_entropy(probs_full), 6),
            "candidate_risks": {int(a): round(float(r46[a]), 6) for a in legal_idxs},
            "rank_probs": rp_list,
            "active_subspace": active_subspace,
            "alpha_style": round(float(alpha_style), 4),
            "candidate_set_size": int(c_size),
            "self_regret": round(float(regrets[pick_loc]), 6),
            "risk_diff": round(float(max(0.0, risk_diffs[pick_loc])), 6),
        }
        return chosen, meta

    @torch.inference_mode()
    def _forward_blended(
        self, envs: list[RiichiMahjongEnv], seats: list[int], masks: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        rp_a4 = torch.softmax(o_a4.rank_logits, dim=-1).numpy()

        if self.use_blend and self.model_t1 is not None:
            o_t1 = self.model_t1(obs_t, **kw)
            l_t1 = o_t1.policy_logits.numpy()
            r_t1 = torch.sigmoid(o_t1.risk_logits).numpy()
            rp_t1 = torch.softmax(o_t1.rank_logits, dim=-1).numpy()
        else:
            l_t1, r_t1, rp_t1 = l_a4, r_a4, rp_a4
        return l_a4, r_a4, rp_a4, l_t1, r_t1, rp_t1

    def select_batch(
        self,
        envs: list[RiichiMahjongEnv],
        seats: list[int],
        masks: list[np.ndarray],
        return_meta: bool = False,
    ) -> list[int] | tuple[list[int], list[dict[str, Any]]]:
        l_a4, r_a4, rp_a4, l_t1, r_t1, rp_t1 = self._forward_blended(envs, seats, masks)
        acts: list[int] = []
        metas: list[dict[str, Any]] = []

        for i, (e, s, m) in enumerate(zip(envs, seats, masks)):
            alpha, tie_prior = self._get_episode_state(id(e))
            leg = np.flatnonzero(m)
            la = l_a4[i].astype(np.float64).copy()
            lt = l_t1[i].astype(np.float64).copy()
            la[leg] -= float(np.max(la[leg]))
            lt[leg] -= float(np.max(lt[leg]))
            q_norm = (alpha * la + (1.0 - alpha) * lt) * float(self.cfg.q_scale)
            risk_p = alpha * r_a4[i] + (1.0 - alpha) * r_t1[i]
            rank_p = alpha * rp_a4[i] + (1.0 - alpha) * rp_t1[i]
            rank_p = rank_p / max(float(np.sum(rank_p)), 1e-12)

            a_star = int(leg[int(np.argmax(q_norm[leg]))])
            prot = _compute_protected_discards(e, s, m, a_star)
            turn = (70 - e.left_tiles) // 4
            sh = calc_shanten(e.players[s].hand34, len(e.players[s].melds))
            urg = has_urgent_opponent_threat(e, s)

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
                rank_probs=rank_p,
                alpha_style=alpha,
                return_meta=return_meta,
            )
            if return_meta:
                a_ch, meta = res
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
