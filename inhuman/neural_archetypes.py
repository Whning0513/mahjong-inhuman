"""Cross-Architecture High-Dan Non-Equilibrium Neural Archetype Opponent Pool.

Supports TWO heterogeneous neural backbones (eliminating single-architecture homologous bias):
  - `resnet`: Mortal v4 1D-ResNet (`mortal_582500.pth`, pure-CPU JIT-traced batched inference)
  - `art`   : ART-Dual-SP (`art_dual_sp_distilled.pt`, pure-CPU batched inference)

Includes:
  - v0.1 4-style pool (`NEURAL_ARCHETYPES`, `NeuralArchetypePool`) kept 100% backward-compatible.
  - v0.2 Cross-Architecture 6-style high-dan pool (`V02_ARCHETYPES`, `CrossArchArchetypePool`):
      1. `Yaku-Heavy`     : Chases high-han yaku (Honitsu/Toitoi/Sanshoku/Dora), discounts cheap speed
      2. `Zenmen-Aggro`   : Strong push at <=1 shanten, discounts risk vs riichi/melds, chases riichi
      3. `Furo-Rush`      : High Pon/Chi call rate to speed-run & renchan, thin defensive reserve
      4. `Over-Tight`     : High risk aversion vs riichi/2-melds, early betaori & mawashi folding
      5. `Dama-Trapper`   : Prefers silent dama direct-hit traps & South-round comeback value building
      6. `Noisy-Balanced` : Strong conventional high-dan player with mild per-Hanchan habit & temp bias

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from typing import Any
import numpy as np
import torch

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
    encode_events,
    encode_observation_v3_and_edges,
)
from env.riichi_env import RiichiMahjongEnv
from train.train_distill_v3 import build_art_dual_sp

# Legacy v0.1 styles (kept for backward compatibility)
NEURAL_ARCHETYPES = (
    "Neural-YakuChaser",
    "Neural-AggroPusher",
    "Neural-FastFuro",
    "Neural-TightFolder",
)

# v0.2 Cross-Architecture 6 High-Dan Non-Equilibrium Archetypes
V02_ARCHETYPES = (
    "Yaku-Heavy",
    "Zenmen-Aggro",
    "Furo-Rush",
    "Over-Tight",
    "Dama-Trapper",
    "Noisy-Balanced",
)

DEFAULT_ARCHETYPE_CKPT = "/data3/whn/mahjong_art/runs/distill_v3/art_dual_sp_distilled.pt"
V4_DAGGER_CKPT = "/data3/whn/mahjong_art/runs/v4_dagger/v4_dagger.pt"


def estimate_heuristic_tile_risk(env: RiichiMahjongEnv, seat: int) -> np.ndarray:
    """Fast O(34) observable deal-in risk estimate in [0, ~0.25] for ResNet-backed modulation."""
    vis = env.visible_counts(seat)
    risk = np.zeros(34, dtype=np.float32)
    threats = [
        env.players[(seat + k) % 4]
        for k in (1, 2, 3)
        if env.players[(seat + k) % 4].riichi_accepted or len(env.players[(seat + k) % 4].melds) >= 2
    ]
    if not threats:
        return risk
    turn_scale = min(1.3, max(0.5, ((70 - env.left_tiles) // 4) / 10.0))
    for opp in threats:
        w_opp = (0.14 if opp.riichi_accepted else 0.085) * turn_scale
        for t in range(34):
            if opp.genbutsu34[t] > 0:
                continue
            if t >= 27:
                risk[t] += w_opp * (0.18 if vis[t] >= 2 else (0.45 if vis[t] == 1 else 0.72))
            else:
                r = t % 9
                base = (t // 9) * 9
                suji = (
                    (r in (0, 1, 2) and opp.genbutsu34[base + r + 3] > 0)
                    or (r in (6, 7, 8) and opp.genbutsu34[base + r - 3] > 0)
                    or (r in (3, 4, 5) and opp.genbutsu34[base + r - 3] > 0 and opp.genbutsu34[base + r + 3] > 0)
                )
                if suji:
                    risk[t] += w_opp * 0.35
                elif r in (0, 8):
                    risk[t] += w_opp * 0.55
                else:
                    risk[t] += w_opp * 1.00
    return np.clip(risk, 0.0, 0.35)


class NeuralArchetypeBackbone:
    """Shared pure-CPU ART-Dual-SP neural backbone for batched evaluation."""

    def __init__(self, ckpt_path: str = DEFAULT_ARCHETYPE_CKPT) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self.ckpt_path = ckpt_path
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.use_events = bool(cfg.get("use_event_stream", True))
        self.model = build_art_dual_sp(
            d_model=int(cfg.get("d_model", 192)),
            num_layers=int(cfg.get("num_layers", 6)),
            num_heads=int(cfg.get("num_heads", 6)),
            use_event_stream=self.use_events,
            use_aux_probes=bool(cfg.get("use_aux_probes", True)),
        )
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def forward_batch(
        self, envs: list[RiichiMahjongEnv], seats: list[int], masks: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(policy_logits (B, 46), risk_probs34 (B, 34))`."""
        obs_b, edg_b, ef_b, et_b, em_b = [], [], [], [], []
        for e, s, m in zip(envs, seats, masks):
            o3, edg = encode_observation_v3_and_edges(e, s, m)
            obs_b.append(o3)
            edg_b.append(edg)
            if self.use_events:
                ef, et, em = encode_events(e, s)
                ef_b.append(ef)
                et_b.append(et)
                em_b.append(em)
        kw: dict[str, Any] = {
            "legal_mask": torch.from_numpy(np.stack(masks, axis=0)),
            "sp_edges": torch.from_numpy(np.stack(edg_b, axis=0)),
        }
        if self.use_events:
            kw["event_feats"] = torch.from_numpy(np.stack(ef_b, axis=0))
            kw["event_tiles"] = torch.from_numpy(np.stack(et_b, axis=0))
            kw["event_mask"] = torch.from_numpy(np.stack(em_b, axis=0))
        out = self.model(torch.from_numpy(np.stack(obs_b, axis=0)), **kw)
        logits = out.policy_logits.numpy()
        risks = torch.sigmoid(out.risk_logits).numpy() if out.risk_logits is not None else np.zeros((len(envs), 34), dtype=np.float32)
        return logits, risks


class ResNetArchetypeBackbone:
    """Shared pure-CPU ResNet backbone wrapping real `mortal_582500.pth` (JIT-traced)."""

    def __init__(self, ckpt_path: str | None = None, teacher=None) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from env.mortal_v4_obs import MORTAL_V4_CKPT_DEFAULT, MortalV4Teacher

        if teacher is not None:
            self.teacher = teacher
        else:
            self.teacher = MortalV4Teacher(
                ckpt_path=ckpt_path or MORTAL_V4_CKPT_DEFAULT,
                use_bf16=False,
                use_jit=True,
                temperature=0.0,
                name="ResNet-Mortal-Base",
            )

    @torch.inference_mode()
    def forward_batch(
        self, envs: list[RiichiMahjongEnv], seats: list[int], masks: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        from env.mortal_v4_obs import encode_mortal_v4_obs

        mobs_l, mmask_l, risk_l = [], [], []
        for e, s, m in zip(envs, seats, masks):
            mo, mm = encode_mortal_v4_obs(e, s, m)
            mobs_l.append(mo)
            mmask_l.append(mm)
            risk_l.append(estimate_heuristic_tile_risk(e, s))
        q_b, _, _ = self.teacher.forward_q_and_v(np.stack(mobs_l, axis=0), np.stack(mmask_l, axis=0))
        # ResNet Mortal CQL Q-values are ~10x unit Q (same order as ART logits, slightly ~0.8x narrower)
        return q_b.astype(np.float32), np.stack(risk_l, axis=0)


# Canonical mapping so legacy v0.1 style names seamlessly work alongside v0.2 6-style names
_STYLE_ALIAS = {
    "Neural-YakuChaser": "Yaku-Heavy",
    "Neural-AggroPusher": "Zenmen-Aggro",
    "Neural-FastFuro": "Furo-Rush",
    "Neural-TightFolder": "Over-Tight",
}


def modulate_archetype_logits(
    style: str,
    base_logits: np.ndarray,
    risk_probs34: np.ndarray,
    env: RiichiMahjongEnv,
    seat: int,
    legal_mask: np.ndarray,
    strength: float = 1.0,
    habit_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Apply structured state-conditional value/risk modulation on top of high-dan neural logits."""
    canon = _STYLE_ALIAS.get(style, style)
    assert canon in V02_ARCHETYPES, f"Unknown archetype: {style}"
    leg = np.flatnonzero(legal_mask)
    if len(leg) <= 1:
        return base_logits.copy()

    logits = base_logits.astype(np.float64).copy()
    logits[leg] -= float(np.max(logits[leg]))

    p = env.players[seat]
    turn = (70 - env.left_tiles) // 4
    cur_sh = calc_shanten(p.hand34, len(p.melds))
    opp_riichi = any(env.players[(seat + k) % 4].riichi_accepted for k in (1, 2, 3))
    opp_2melds = any(len(env.players[(seat + k) % 4].melds) >= 2 for k in (1, 2, 3))
    opp_threat = opp_riichi or opp_2melds
    s_amp = float(strength)

    if canon == "Yaku-Heavy":
        dc = env._dora_counts()
        tot_tiles = p.hand34 + p.meld_tiles34
        suit_cnts = [int(np.sum(tot_tiles[s * 9 : (s + 1) * 9])) for s in range(3)]
        dom_suit = int(np.argmax(suit_cnts))
        honors_cnt = int(np.sum(tot_tiles[27:]))
        flush_potential = (suit_cnts[dom_suit] + honors_cnt) >= 9
        pair_cnt = int(np.sum(p.hand34 >= 2))
        toitoi_potential = pair_cnt >= 3

        if env.phase == "discard":
            rank_suits = np.zeros(9, dtype=np.int32)
            for r in range(9):
                rank_suits[r] = int(tot_tiles[r] > 0) + int(tot_tiles[9 + r] > 0) + int(tot_tiles[18 + r] > 0)
            for a in leg:
                if a < 37:
                    is_aka = a >= 34
                    t = AKA_TILE_IDX[a - ACT_AKA_BASE] if is_aka else int(a)
                    if dc[t] > 0:
                        logits[a] -= s_amp * 2.1 * float(dc[t])
                    if is_aka:
                        logits[a] -= s_amp * 2.4
                    if flush_potential and turn <= 12:
                        if t < 27 and (t // 9) == dom_suit:
                            logits[a] -= s_amp * 1.9
                        elif t >= 27:
                            logits[a] -= s_amp * 1.1
                        else:
                            logits[a] += s_amp * 1.4
                    if toitoi_potential and turn <= 11 and p.hand34[t] >= 2:
                        logits[a] -= s_amp * 1.2
                    if t < 27 and rank_suits[t % 9] >= 3 and turn <= 10:
                        logits[a] -= s_amp * 0.9
            dora_in_hand = int(np.sum(tot_tiles * dc)) + sum(p.aka_in_hand) + sum(p.aka_in_melds)
            if legal_mask[ACT_REACH] and (dora_in_hand >= 3 or (flush_potential and suit_cnts[dom_suit] + honors_cnt >= 13)):
                logits[ACT_REACH] -= s_amp * 2.2
        else:
            dora_in_hand = int(np.sum(tot_tiles * dc)) + sum(p.aka_in_hand) + sum(p.aka_in_melds)
            trig = env.trigger_tile
            fits_flush = flush_potential and (trig >= 27 or (trig // 9) == dom_suit)
            if p.is_closed and dora_in_hand < 2 and not fits_flush:
                for ca in (ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH, ACT_PON):
                    if legal_mask[ca]:
                        logits[ca] -= s_amp * 2.4

    elif canon == "Zenmen-Aggro":
        if env.phase == "discard":
            if cur_sh <= 1:
                vis = env.visible_counts(seat)
                sh_arr, uke_arr = eval_discards(p.hand34, vis, len(p.melds))
                min_sh = min((int(sh_arr[t]) for t in range(34) if p.hand34[t] > 0), default=cur_sh)
                for a in leg:
                    if a < 37:
                        t = AKA_TILE_IDX[a - ACT_AKA_BASE] if a >= 34 else int(a)
                        if sh_arr[t] == min_sh:
                            logits[a] += s_amp * (1.8 if opp_threat else 0.7) + s_amp * 0.08 * float(uke_arr[t])
                        else:
                            logits[a] -= s_amp * (1.4 if opp_threat else 0.5)
                        if opp_threat and risk_probs34[t] >= 0.025 and sh_arr[t] == min_sh:
                            logits[a] += s_amp * min(3.2, 22.0 * float(risk_probs34[t]))
            if legal_mask[ACT_REACH]:
                logits[ACT_REACH] += s_amp * (3.0 if opp_threat else 2.2)
        else:
            if cur_sh <= 1:
                for ca in (ACT_PON, ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH):
                    if legal_mask[ca]:
                        logits[ca] += s_amp * 1.6

    elif canon == "Furo-Rush":
        is_oya = (seat == env.oya)
        if env.phase != "discard":
            call_boost = s_amp * (3.4 if is_oya else 2.8)
            for ca in (ACT_PON, ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH):
                if legal_mask[ca]:
                    logits[ca] += call_boost
            if legal_mask[ACT_PASS] and any(legal_mask[c] for c in (ACT_PON, ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH)):
                logits[ACT_PASS] -= s_amp * 1.0
        else:
            if not p.riichi_accepted and not opp_riichi:
                vis = env.visible_counts(seat)
                sh_arr, uke_arr = eval_discards(p.hand34, vis, len(p.melds))
                min_sh = min((int(sh_arr[t]) for t in range(34) if p.hand34[t] > 0), default=cur_sh)
                for a in leg:
                    if a < 37:
                        t = AKA_TILE_IDX[a - ACT_AKA_BASE] if a >= 34 else int(a)
                        logits[a] += s_amp * (-1.1 * float(sh_arr[t] - min_sh) + 0.06 * float(uke_arr[t]))

    elif canon == "Over-Tight":
        if env.phase == "discard":
            if opp_threat or (turn >= 10 and cur_sh >= 2):
                risk_mult = 55.0 if (opp_riichi and cur_sh >= 2) else (36.0 if opp_threat else 22.0)
                for a in leg:
                    if a < 37:
                        t = AKA_TILE_IDX[a - ACT_AKA_BASE] if a >= 34 else int(a)
                        logits[a] -= s_amp * risk_mult * float(risk_probs34[t])
            if legal_mask[ACT_REACH] and opp_threat:
                logits[ACT_REACH] -= s_amp * 2.2
        else:
            if opp_threat and cur_sh >= 1:
                for ca in (ACT_PON, ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH):
                    if legal_mask[ca]:
                        logits[ca] -= s_amp * 2.6

    elif canon == "Dama-Trapper":
        # Silent dama direct-hit trap preference + late-game comeback value preservation
        dc = env._dora_counts()
        tot_tiles = p.hand34 + p.meld_tiles34
        dora_in_hand = int(np.sum(tot_tiles * dc)) + sum(p.aka_in_hand) + sum(p.aka_in_melds)
        is_south = env.kyoku_index >= 4
        my_rank = int(env.final_ranks()[seat])
        if env.phase == "discard":
            if legal_mask[ACT_REACH]:
                # Strong dama bias when holding >= 2 dora or already good wait, unless desperate 4th in South
                if dora_in_hand >= 2 or (not is_south and turn <= 10):
                    logits[ACT_REACH] -= s_amp * 3.4
                elif is_south and my_rank >= 2:
                    logits[ACT_REACH] += s_amp * 1.0  # South comeback push
            # Value retention in South when trailing (chase comeback han!)
            if is_south and my_rank >= 2:
                for a in leg:
                    if a < 37:
                        is_aka = a >= 34
                        t = AKA_TILE_IDX[a - ACT_AKA_BASE] if is_aka else int(a)
                        if dc[t] > 0 or is_aka:
                            logits[a] -= s_amp * 1.8
        else:
            # Stay closed for dama traps unless South comeback or already open
            if p.is_closed and dora_in_hand < 2:
                for ca in (ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH, ACT_PON):
                    if legal_mask[ca]:
                        logits[ca] -= s_amp * 1.8

    elif canon == "Noisy-Balanced":
        # Conventional strong high-dan player with mild per-Hanchan habit & slight risk/value quirks
        if habit_bias is not None:
            logits[leg] += s_amp * 0.45 * habit_bias[leg]

    if legal_mask[ACT_HORA]:
        logits[ACT_HORA] = max(float(logits[ACT_HORA]), float(np.max(logits[leg])) + 2.0)
    return logits


class NeuralArchetypeBot:
    """Single high-dan stylized neural opponent (supports either ART or ResNet backbone)."""

    def __init__(
        self,
        style: str,
        backbone: NeuralArchetypeBackbone | ResNetArchetypeBackbone | None = None,
        ckpt_path: str = DEFAULT_ARCHETYPE_CKPT,
        strength: float = 1.0,
        temperature: float = 0.25,
        seed: int = 0,
    ) -> None:
        canon = _STYLE_ALIAS.get(style, style)
        assert canon in V02_ARCHETYPES, f"Unknown neural archetype: {style}"
        self.style = style
        self.name = style
        self.backbone = backbone if backbone is not None else NeuralArchetypeBackbone(ckpt_path)
        self.strength = float(strength)
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self._habit: dict[int, np.ndarray] = {}

    def _get_habit(self, env_id: int) -> np.ndarray:
        if env_id not in self._habit:
            self._habit[env_id] = self.rng.normal(0.0, 1.0, size=46).astype(np.float64)
        return self._habit[env_id]

    def reset_episode(self, env_id: int) -> None:
        self._habit.pop(env_id, None)

    def select_from_raw(
        self,
        base_logits: np.ndarray,
        risk_probs34: np.ndarray,
        env: RiichiMahjongEnv,
        seat: int,
        legal_mask: np.ndarray,
    ) -> int:
        leg = np.flatnonzero(legal_mask)
        if len(leg) <= 1:
            return int(leg[0])
        hb = self._get_habit(id(env)) if self.style == "Noisy-Balanced" else None
        mod = modulate_archetype_logits(
            self.style, base_logits, risk_probs34, env, seat, legal_mask, strength=self.strength, habit_bias=hb
        )
        if self.temperature <= 1e-6:
            return int(leg[int(np.argmax(mod[leg]))])
        z = (mod[leg] - float(np.max(mod[leg]))) / self.temperature
        z = np.clip(z, -40.0, 0.0)
        p = np.exp(z)
        p /= p.sum()
        return int(self.rng.choice(leg, p=p))

    def act_batch(self, envs: list[RiichiMahjongEnv], seats: list[int], masks: list[np.ndarray]) -> list[int]:
        logits_b, risks_b = self.backbone.forward_batch(envs, seats, masks)
        return [
            self.select_from_raw(logits_b[i], risks_b[i], envs[i], seats[i], masks[i])
            for i in range(len(envs))
        ]

    def act(self, env: RiichiMahjongEnv, seat: int, legal_mask: np.ndarray) -> int:
        return self.act_batch([env], [seat], [legal_mask])[0]


class NeuralArchetypePool:
    """v0.1 Backward-compatible ART-only batched opponent pool."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_ARCHETYPE_CKPT,
        strength: float = 1.0,
        temperature: float = 0.25,
        seed: int = 0,
    ) -> None:
        self.backbone = NeuralArchetypeBackbone(ckpt_path)
        all_styles = tuple(dict.fromkeys(NEURAL_ARCHETYPES + V02_ARCHETYPES))
        self.bots = {
            st: NeuralArchetypeBot(st, backbone=self.backbone, strength=strength, temperature=temperature, seed=seed + 1009 * i)
            for i, st in enumerate(all_styles)
        }

    def act_mixed_batch(
        self,
        styles: list[str],
        envs: list[RiichiMahjongEnv],
        seats: list[int],
        masks: list[np.ndarray],
    ) -> list[int]:
        if not envs:
            return []
        logits_b, risks_b = self.backbone.forward_batch(envs, seats, masks)
        return [
            self.bots[styles[i]].select_from_raw(logits_b[i], risks_b[i], envs[i], seats[i], masks[i])
            for i in range(len(envs))
        ]


class CrossArchArchetypePool:
    """v0.2 Cross-Architecture High-Dan Pool combining ResNet (`mortal_582500.pth`) + ART (`art_dual_sp`).

    Each seat is specified by `(backbone_kind, style)` where `backbone_kind in ("resnet", "art")`
    and `style in V02_ARCHETYPES` (plus optional `"Pure-Mortal"` when `backbone_kind == "resnet"`).
    Batches all ResNet requests into ONE forward pass and all ART requests into ONE forward pass!
    """

    def __init__(
        self,
        art_ckpt: str = DEFAULT_ARCHETYPE_CKPT,
        resnet_teacher=None,
        strength: float = 1.30,
        temperature: float = 0.85,
        seed: int = 0,
    ) -> None:
        self.art_bb = NeuralArchetypeBackbone(art_ckpt)
        self.res_bb = ResNetArchetypeBackbone(teacher=resnet_teacher)
        self.art_bots = {
            st: NeuralArchetypeBot(st, backbone=self.art_bb, strength=strength, temperature=temperature, seed=seed + 1009 * i)
            for i, st in enumerate(V02_ARCHETYPES)
        }
        # ResNet Mortal CQL logits are ~0.82x the scale of ART logits, so match strength/temp cleanly!
        self.res_bots = {
            st: NeuralArchetypeBot(
                st,
                backbone=self.res_bb,
                strength=strength * 0.85,
                temperature=temperature * 0.85,
                seed=seed + 7001 + 1009 * i,
            )
            for i, st in enumerate(V02_ARCHETYPES)
        }
        self.rng = np.random.default_rng(seed + 99991)

    def reset_episode(self, env_id: int) -> None:
        for b in self.art_bots.values():
            b.reset_episode(env_id)
        for b in self.res_bots.values():
            b.reset_episode(env_id)

    def act_mixed_batch(
        self,
        specs: list[tuple[str, str]],
        envs: list[RiichiMahjongEnv],
        seats: list[int],
        masks: list[np.ndarray],
    ) -> list[int]:
        """`specs`: list of `(backbone_kind, style)` where `backbone_kind in ('resnet', 'art')`."""
        n = len(envs)
        if n == 0:
            return []
        acts = [0] * n
        res_idxs = [i for i, (bb, _) in enumerate(specs) if bb == "resnet"]
        art_idxs = [i for i, (bb, _) in enumerate(specs) if bb == "art"]

        if res_idxs:
            lb, rb = self.res_bb.forward_batch([envs[i] for i in res_idxs], [seats[i] for i in res_idxs], [masks[i] for i in res_idxs])
            for loc, i in enumerate(res_idxs):
                _, st = specs[i]
                if st == "Pure-Mortal":
                    leg = np.flatnonzero(masks[i])
                    acts[i] = int(leg[int(np.argmax(lb[loc, leg]))])
                else:
                    acts[i] = self.res_bots[st].select_from_raw(lb[loc], rb[loc], envs[i], seats[i], masks[i])

        if art_idxs:
            lb, rb = self.art_bb.forward_batch([envs[i] for i in art_idxs], [seats[i] for i in art_idxs], [masks[i] for i in art_idxs])
            for loc, i in enumerate(art_idxs):
                _, st = specs[i]
                acts[i] = self.art_bots[st].select_from_raw(lb[loc], rb[loc], envs[i], seats[i], masks[i])
        return acts


def sample_test_table_specs(wall_seed: int, base_seed: int = 960000) -> list[tuple[str, str]]:
    """Deterministic blind-test opponent table: strictly 2 ResNet + 1 ART distinct archetypes."""
    rng = np.random.default_rng(base_seed + wall_seed * 104729 + 31)
    chosen_styles = [V02_ARCHETYPES[int(k)] for k in rng.choice(len(V02_ARCHETYPES), size=3, replace=False)]
    backbones = ["resnet", "resnet", "art"]
    rng.shuffle(backbones)
    return list(zip(backbones, chosen_styles))
