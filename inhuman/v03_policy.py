"""Inhuman v0.3 Policy (`InhumanV03YakumanPolicy`) — Top-1 Chaser + Active Yakuman Hunter.

Wraps `InhumanV03Net` (`inhuman_v03_top1_yakuman_best.pt`) with:
  - Normal hands (`ym_viable == False` or `d_ym >= 3`): aggressive Top-1 high-score play with
    optional mild Subspace-A/B bounded-regret tie breaking.
  - Active Yakuman hands (`ym_viable == True` and `d_ym <= 2`): locks strictly deterministic
    Yakuman pursuit (zero stochasticity) while exposing Yakuman feasibility & shanten in `meta`!
  - Dead-end automatic circuit breaker: if a Yakuman path dies mid-hand (`ym_viable -> False`),
    instantly resumes normal Top-1 play.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from dataclasses import dataclass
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
    _compute_protected_discards,
    _extract_action_risks,
    _shannon_entropy,
    has_urgent_opponent_threat,
)
from inhuman.v02_policy import _common_genbutsu_bonus, _compute_threat_level, is_v02_desperate_defense_state
from inhuman.v03_model import load_inhuman_v03_checkpoint
from inhuman.yakuman_features import encode_yakuman_features

_YM_NAMES = ("Kokushi", "Suuankou", "Chuuren", "Daisangen", "Tsuuiisou", "Suushii", "Chinroutou", "Kazoe")


def resolve_default_v03_ckpt() -> str:
    env_p = os.environ.get("INHUMAN_V03_CKPT", "")
    if env_p and Path(env_p).exists():
        return env_p
    pkg_root = Path(__file__).resolve().parents[1]
    for rel in (
        pkg_root / "weights" / "inhuman_v03_top1_yakuman_best.pt",
        pkg_root / "runs" / "inhuman_v03" / "inhuman_v03_top1_yakuman_best.pt",
        pkg_root / "weights" / "inhuman_v02_top1_best.pt",
        pkg_root / "runs" / "inhuman_v02" / "inhuman_v02_top1_best.pt",
    ):
        if rel.exists():
            return str(rel)
    raise FileNotFoundError("Could not locate Inhuman v0.3 Top1-Yakuman checkpoint.")


@dataclass
class InhumanV03Config:
    name: str = "Inhuman-v0.3-Top1-Yakuman"
    ckpt: str = ""
    q_scale: float = 0.10
    # Mild bounded-regret tie-breaking on non-Yakuman indifference states (disabled when d_ym <= 2!)
    delta_tie: float = 0.065
    tie_risk_margin: float = 0.0020
    tie_prior_scale: float = 0.070
    tau_tie: float = 0.055
    seed: int = 20261230


class InhumanV03YakumanPolicy:
    """Inhuman v0.3 Top-1 Chaser + Conditional Yakuman Hunter with standardized decision metadata."""

    def __init__(self, cfg: InhumanV03Config | None = None) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self.cfg = cfg if cfg is not None else InhumanV03Config()
        self.name = self.cfg.name
        self.rng = np.random.default_rng(self.cfg.seed)

        ckpt_p = self.cfg.ckpt if (self.cfg.ckpt and Path(self.cfg.ckpt).exists()) else resolve_default_v03_ckpt()
        self.model, _ = load_inhuman_v03_checkpoint(ckpt_p)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._ep_priors: dict[int, np.ndarray] = {}

    def _get_prior(self, env_id: int) -> np.ndarray:
        if env_id not in self._ep_priors:
            prior = np.zeros(46, dtype=np.float64)
            suit_perm = self.rng.permutation(3)
            suit_bias = np.array([-0.6, 0.0, 0.6], dtype=np.float64)[suit_perm]
            for s in range(3):
                prior[s * 9 : (s + 1) * 9] = 0.5 * suit_bias[s] + self.rng.uniform(-0.5, 0.5, size=9)
            prior[27:34] = self.rng.uniform(-1.0, 1.0, size=7)
            for s in range(3):
                prior[ACT_AKA_BASE + s] = prior[AKA_TILE_IDX[s]]
            prior *= float(self.cfg.tie_prior_scale)
            self._ep_priors[env_id] = prior
        return self._ep_priors[env_id]

    def reset_episode(self, env_id: int) -> None:
        self._ep_priors.pop(env_id, None)

    @torch.inference_mode()
    def select_batch(
        self,
        envs: list[RiichiMahjongEnv],
        seats: list[int],
        masks: list[np.ndarray],
        return_meta: bool = False,
    ) -> list[int] | tuple[list[int], list[dict[str, Any]]]:
        obs_b, edg_b, ef_b, et_b, em_b, egg_b, egt_b, opp_b, ymg_b, ymt_b = [], [], [], [], [], [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            ef, et, em = encode_events(e, s)
            egg, egt = encode_endgame_features(e, s, m)
            op = encode_opponent_profile(e, s)
            ymg, ymt = encode_yakuman_features(e, s, m)
            obs_b.append(o3)
            edg_b.append(edg)
            ef_b.append(ef)
            et_b.append(et)
            em_b.append(em)
            egg_b.append(egg)
            egt_b.append(egt)
            opp_b.append(op)
            ymg_b.append(ymg)
            ymt_b.append(ymt)

        out = self.model(
            torch.from_numpy(np.stack(obs_b, axis=0)),
            legal_mask=torch.from_numpy(np.stack(masks, axis=0)),
            event_feats=torch.from_numpy(np.stack(ef_b, axis=0)),
            event_tiles=torch.from_numpy(np.stack(et_b, axis=0)),
            event_mask=torch.from_numpy(np.stack(em_b, axis=0)),
            sp_edges=torch.from_numpy(np.stack(edg_b, axis=0)),
            eg_global=torch.from_numpy(np.stack(egg_b, axis=0)),
            eg_tile=torch.from_numpy(np.stack(egt_b, axis=0)),
            opp_profile=torch.from_numpy(np.stack(opp_b, axis=0)),
            ym_global=torch.from_numpy(np.stack(ymg_b, axis=0)),
            ym_tile=torch.from_numpy(np.stack(ymt_b, axis=0)),
        )
        logits_b = out.policy_logits.numpy()
        risks_b = torch.sigmoid(out.risk_logits).numpy()
        ranks_b = torch.softmax(out.rank_logits, dim=-1).numpy()

        acts: list[int] = []
        metas: list[dict[str, Any]] = []
        for i, (e, s, m) in enumerate(zip(envs, seats, masks)):
            leg = np.flatnonzero(m)
            r46 = _extract_action_risks(risks_b[i])
            ymg_i = ymg_b[i]
            ym_viable = bool(ymg_i[1] > 0.5)
            d_ym = int(round(float(ymg_i[0]) * 8.0))
            best_ym_idx = int(np.argmax(ymg_i[5:13]))
            best_ym_name = _YM_NAMES[best_ym_idx] if ym_viable else "None"

            if len(leg) <= 1:
                a0 = int(leg[0])
                acts.append(a0)
                if return_meta:
                    a0_t = AKA_TILE_IDX[a0 - ACT_AKA_BASE] if (34 <= a0 < 37) else a0
                    metas.append(
                        {
                            "chosen_action": a0,
                            "legal_q_gaps": {a0: 0.0},
                            "top1_top2_q_gap": 0.0,
                            "policy_entropy": 0.0,
                            "candidate_risks": {a0: round(float(r46[a0]), 6)},
                            "chosen_risk": round(float(r46[a0]), 6),
                            "rank_probs": [round(float(x), 5) for x in ranks_b[i]],
                            "active_subspace": "forced",
                            "alpha_style": 0.0,
                            "candidate_set_size": 1,
                            "self_regret": 0.0,
                            "risk_diff": 0.0,
                            "is_tsumogiri_equiv": bool(e.phase == "discard" and a0 < 37 and a0_t == int(e.players[s].last_drawn)),
                            "threat_level": round(_compute_threat_level(e, s), 4),
                            "opponent_profiles": opp_b[i].tolist(),
                            "yakuman_viable": ym_viable,
                            "yakuman_shanten": d_ym,
                            "yakuman_target": best_ym_name,
                        }
                    )
                continue

            q_leg = (logits_b[i, leg].astype(np.float64) - float(np.max(logits_b[i, leg]))) * float(self.cfg.q_scale)
            order = np.argsort(-q_leg)
            best_loc = int(order[0])
            second_loc = int(order[1])
            a_star = int(leg[best_loc])
            top1_top2_gap = max(0.0, float(q_leg[best_loc] - q_leg[second_loc]))
            regrets = float(q_leg[best_loc]) - q_leg
            r_star = float(r46[a_star])
            is_disc = (e.phase == "discard") and (a_star < 37)
            risk_diffs = np.where((leg < 37) & is_disc, r46[leg] - r_star, 0.0)

            probs_full = np.zeros(len(leg), dtype=np.float64)
            pick_loc = best_loc
            c_size = 1
            active_sub = "yakuman_chase" if (ym_viable and d_ym <= 2) else "subspace_c_det"

            if ym_viable and d_ym <= 2:
                probs_full[best_loc] = 1.0
            else:
                # Mild lossless Subspace-A tie-breaking on non-Yakuman indifference states
                prot = _compute_protected_discards(e, s, m, a_star)
                tie_locs = [
                    loc for loc in range(len(leg))
                    if regrets[loc] <= (self.cfg.delta_tie + 1e-12)
                    and risk_diffs[loc] <= (self.cfg.tie_risk_margin + 1e-12)
                    and (loc == best_loc or int(leg[loc]) not in prot)
                ]
                if len(tie_locs) >= 2 and self.cfg.tau_tie > 1e-6:
                    active_sub = "subspace_a_tie"
                    c_size = len(tie_locs)
                    prior = self._get_prior(id(e))
                    t_sc = q_leg[tie_locs] + prior[leg[tie_locs]]
                    z = (t_sc - float(np.max(t_sc))) / self.cfg.tau_tie
                    p_loc = np.exp(np.clip(z, -40.0, 0.0))
                    p_loc /= p_loc.sum()
                    probs_full[tie_locs] = p_loc
                    pick_loc = tie_locs[int(self.rng.choice(len(tie_locs), p=p_loc))]
                else:
                    probs_full[best_loc] = 1.0

            chosen = int(leg[pick_loc])
            acts.append(chosen)
            if return_meta:
                ch_t = AKA_TILE_IDX[chosen - ACT_AKA_BASE] if (34 <= chosen < 37) else chosen
                metas.append(
                    {
                        "chosen_action": chosen,
                        "legal_q_gaps": {int(a): round(float(regrets[loc]), 6) for loc, a in enumerate(leg)},
                        "top1_top2_q_gap": round(float(top1_top2_gap), 6),
                        "policy_entropy": round(_shannon_entropy(probs_full), 6),
                        "candidate_risks": {int(a): round(float(r46[a]), 6) for a in leg},
                        "chosen_risk": round(float(r46[chosen]), 6),
                        "rank_probs": [round(float(x), 5) for x in ranks_b[i]],
                        "active_subspace": active_sub,
                        "alpha_style": 0.0,
                        "candidate_set_size": int(c_size),
                        "self_regret": round(float(regrets[pick_loc]), 6),
                        "risk_diff": round(float(max(0.0, risk_diffs[pick_loc])), 6),
                        "is_tsumogiri_equiv": bool(e.phase == "discard" and chosen < 37 and ch_t == int(e.players[s].last_drawn)),
                        "threat_level": round(_compute_threat_level(e, s), 4),
                        "opponent_profiles": opp_b[i].tolist(),
                        "yakuman_viable": ym_viable,
                        "yakuman_shanten": d_ym,
                        "yakuman_target": best_ym_name,
                    }
                )
        return (acts, metas) if return_meta else acts

    def select_action(
        self, env: RiichiMahjongEnv, seat: int, legal_mask: np.ndarray, return_meta: bool = False
    ) -> int | tuple[int, dict[str, Any]]:
        out = self.select_batch([env], [seat], [legal_mask], return_meta=return_meta)
        if return_meta:
            acts, metas = out
            return acts[0], metas[0]
        return out[0]

    def act_batch(self, envs: list[RiichiMahjongEnv], seats: list[int], masks: list[np.ndarray]) -> list[int]:
        return self.select_batch(envs, seats, masks, return_meta=False)
