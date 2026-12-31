"""Exact Mortal v4 (version=4) 1012x34 observation encoder and pure-CPU Teacher wrapper.

Faithfully reproduces `Equim-chan/Mortal/libriichi/src/state/obs_repr.rs` (version == 4)
channel-by-channel (asserting exact channel cursor == 1012 and all entries in [0, 1]).
Strictly pure CPU: forces CUDA_VISIBLE_DEVICES="" and never touches any GPU.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
from typing import Any
import numpy as np
import torch

from env.fast_core import calc_shanten, compute_mortal_sp_v4, get_waits
from env.obs_encoder import (
    ACT_AKA_BASE,
    ACT_CHI_HIGH,
    ACT_CHI_LOW,
    ACT_CHI_MID,
    ACT_HORA,
    ACT_KAN,
    ACT_PASS,
    ACT_PON,
    ACT_REACH,
    ACT_RYUKYOKU,
    AKA_TILE_IDX,
    dora_from_indicator,
)
from models.baseline_resnet import load_mortal_v4_checkpoint

MORTAL_V4_CHANNELS = 1012
MORTAL_V4_CKPT_DEFAULT = "/data3/whn/Project-mjhPR/04_共用资源/模型/待确认归属/mortal_582500.pth"


def _encode_tile_set(arr: np.ndarray, idx: int, tiles: list[tuple[int, bool]]) -> int:
    """Reproduce `ObsEncoderContext::encode_tile_set` (4 count planes + 3 aka planes = 7 ch)."""
    counts = np.zeros(34, dtype=np.int32)
    for tid, is_aka in tiles:
        c = int(counts[tid])
        if c < 4:
            arr[idx + c, tid] = 1.0
        counts[tid] = c + 1
        if is_aka and tid in AKA_TILE_IDX:
            suit = tid // 9
            arr[idx + 4 + suit, :] = 1.0
    return idx + 7


def _encode_self_kawa(arr: np.ndarray, idx: int, item) -> int:
    """Reproduce `encode_self_kawa` (4 channels: kan, tile, is_aka, is_dora)."""
    if item is not None:
        for k_tid in item.kan_tiles:
            arr[idx, k_tid] = 1.0
        arr[idx + 1, item.tile] = 1.0
        if item.is_aka:
            arr[idx + 2, :] = 1.0
        if item.is_dora:
            arr[idx + 3, :] = 1.0
    return idx + 4


def _encode_opp_kawa(arr: np.ndarray, idx: int, item) -> int:
    """Reproduce `encode_kawa` (8 channels: chi_pon_min, chi_pon_max, kan, tile, aka, dora, tedashi, riichi)."""
    if item is not None:
        if item.chi_pon is not None:
            a, b = item.chi_pon
            arr[idx, min(a, b)] = 1.0
            arr[idx + 1, max(a, b)] = 1.0
        for k_tid in item.kan_tiles:
            arr[idx + 2, k_tid] = 1.0
        arr[idx + 3, item.tile] = 1.0
        if item.is_aka:
            arr[idx + 4, :] = 1.0
        if item.is_dora:
            arr[idx + 5, :] = 1.0
        if item.is_tedashi:
            arr[idx + 6, :] = 1.0
        if item.is_riichi:
            arr[idx + 7, :] = 1.0
    return idx + 8


def encode_mortal_v4_obs(env, seat: int, legal_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Encode exact Mortal v4 `(1012, 34)` float32 tensor and `(46,)` bool mask for `seat`."""
    if legal_mask is None:
        legal_mask = env.legal_action_mask(seat)
    arr = np.zeros((MORTAL_V4_CHANNELS, 34), dtype=np.float32)
    idx = 0

    p = env.players[seat]
    rel_seats = [(seat + k) % 4 for k in range(4)]
    dora_factor = env._dora_counts()
    vis = env.visible_counts(seat)

    # 1. Self tehai: 4 count planes (idx 0..3)
    for tid in range(34):
        c = int(p.hand34[tid])
        if c > 0:
            arr[idx : idx + min(c, 4), tid] = 1.0
    idx += 4

    # 2. Akas in hand: 3 broadcast planes (idx 4..6)
    for s in range(3):
        if p.aka_in_hand[s] > 0:
            arr[idx + s, :] = 1.0
    idx += 3

    # 3. Relative scores: 4 x 2 = 8 planes (idx 7..14)
    for s_id in rel_seats:
        sc = env.players[s_id].score
        arr[idx, :] = float(np.clip(sc, 0, 100_000)) / 100_000.0
        arr[idx + 1, :] = float(np.clip(sc, 0, 30_000)) / 30_000.0
        idx += 2

    # 4. Self rank one-hot: 4 planes (idx 15..18)
    ranks = env.final_ranks()
    arr[idx + int(ranks[seat]), :] = 1.0
    idx += 4

    # 5. Kyoku within round (0..3) one-hot: 4 planes (idx 19..22)
    kyoku_in_round = int(env.kyoku_index % 4)
    arr[idx + kyoku_in_round, :] = 1.0
    idx += 4

    # 6. Honba (v4: rescale cap=10): 1 plane (idx 23)
    arr[idx, :] = min(env.honba, 10) / 10.0
    idx += 1

    # 7. Kyotaku (v4: rescale cap=10): 1 plane (idx 24)
    arr[idx, :] = min(env.kyotaku, 10) / 10.0
    idx += 1

    # 8. Bakaze & Jikaze tile-hot: 2 planes (idx 25..26)
    bakaze_tid = 27 + min(env.round_wind, 3)
    jikaze_tid = 27 + ((seat - env.oya) % 4)
    arr[idx, bakaze_tid] = 1.0
    arr[idx + 1, jikaze_tid] = 1.0
    idx += 2

    # 9. Grand kyoku rescale (cap=7): 1 plane (idx 27)
    grand_kyoku = min(env.round_wind, 1) * 4 + kyoku_in_round
    arr[idx, :] = min(grand_kyoku, 7) / 7.0
    idx += 1

    # 10. Dora indicators (encode_tile_set): 7 planes (idx 28..34)
    dora_ind_tiles = [(int(ind), False) for ind in env.dora_indicators]
    idx = _encode_tile_set(arr, idx, dora_ind_tiles)

    # 11. Self kawa (first 6 x 4 = 24, last 18 reversed x 4 = 72, recency = 1 -> 97 planes, idx 35..131)
    max_kawa_len = max((len(env.players[s_id].kawa_details) for s_id in rel_seats), default=0)
    self_kawa = p.kawa_details
    for item in self_kawa[:6]:
        idx = _encode_self_kawa(arr, idx, item)
    idx += (6 - min(len(self_kawa), 6)) * 4

    for item in reversed(self_kawa[-18:]):
        idx = _encode_self_kawa(arr, idx, item)
    idx += (18 - min(len(self_kawa), 18)) * 4

    if max_kawa_len > 0:
        for turn, item in enumerate(self_kawa):
            v = float(np.exp(-0.2 * (max_kawa_len - 1 - turn)))
            arr[idx, item.tile] = v
    idx += 1

    # 12. Opponents kawa (3 x (6*8 + 18*8 + 3) = 585 planes, idx 132..716)
    for s_id in rel_seats[1:]:
        okawa = env.players[s_id].kawa_details
        for item in okawa[:6]:
            idx = _encode_opp_kawa(arr, idx, item)
        idx += (6 - min(len(okawa), 6)) * 8

        for item in reversed(okawa[-18:]):
            idx = _encode_opp_kawa(arr, idx, item)
        idx += (18 - min(len(okawa), 18)) * 8

        if max_kawa_len > 0:
            for turn, item in enumerate(okawa):
                v = float(np.exp(-0.2 * (max_kawa_len - 1 - turn)))
                arr[idx, item.tile] = v
                if item.is_tedashi:
                    arr[idx + 1, item.tile] = v
                if item.is_riichi:
                    arr[idx + 2, item.tile] = v
        idx += 3

    # 13. Tiles left / 69.0: 1 plane (idx 717)
    arr[idx, :] = float(np.clip(env.left_tiles, 0, 69)) / 69.0
    idx += 1

    # 14. Doras owned per relative seat (v4: rescale cap=12): 4 planes (idx 718..721)
    for k, s_id in enumerate(rel_seats):
        pl = env.players[s_id]
        if k == 0:
            d_cnt = int(np.sum((pl.hand34 + pl.meld_tiles34) * dora_factor)) + sum(pl.aka_in_hand) + sum(pl.aka_in_melds)
        else:
            d_cnt = int(np.sum(pl.meld_tiles34 * dora_factor)) + sum(pl.aka_in_melds)
        arr[idx, :] = min(d_cnt, 12) / 12.0
        idx += 1

    # 15. Doras unseen (v4: rescale cap=23): 1 plane (idx 722)
    aka_seen = sum(p.aka_in_hand) + sum(sum(pl.aka_in_melds) for pl in env.players) + sum(
        1 for pl in env.players for item in pl.kawa_details if item.is_aka
    )
    doras_seen = int(np.sum(vis * dora_factor)) + aka_seen
    total_doras = len(env.dora_indicators) * 4 + 3
    doras_unseen = max(0, total_doras - doras_seen)
    arr[idx, :] = min(doras_unseen, 23) / 23.0
    idx += 1

    # 16. kawa_overview[0..3] (4 x 7 = 28 planes, idx 723..750)
    for s_id in rel_seats:
        k_tiles = [(item.tile, item.is_aka) for item in env.players[s_id].kawa_details]
        idx = _encode_tile_set(arr, idx, k_tiles)

    # 17. fuuro_overview[0..3] (4 x 4 x 5 = 80 planes, idx 751..830)
    for s_id in rel_seats:
        open_melds = [m for m in env.players[s_id].melds if m.is_open]
        for m in open_melds[:4]:
            cnts = np.zeros(34, dtype=np.int32)
            for tid in m.tiles34:
                c = int(cnts[tid])
                if c < 4:
                    arr[idx + c, tid] = 1.0
                cnts[tid] = c + 1
            if m.aka:
                arr[idx + 4, :] = 1.0
            idx += 5
        idx += (4 - min(len(open_melds), 4)) * 5

    # 18. ankan_overview[0..3] (4 x 1 = 4 planes, idx 831..834)
    for s_id in rel_seats:
        for m in env.players[s_id].melds:
            if not m.is_open and m.kind == "ankan":
                arr[idx, m.tiles34[0]] = 1.0
        idx += 1

    # 19. tiles_seen / 4.0: 1 plane (idx 835)
    arr[idx, :] = np.clip(vis.astype(np.float32) / 4.0, 0.0, 1.0)
    idx += 1

    # 20. last_tedashis[1..3] (3 x 3 = 9 planes, idx 836..844)
    for s_id in rel_seats[1:]:
        lt = env.players[s_id].last_tedashi
        if lt is not None:
            t_id, is_aka, is_dora = lt
            arr[idx, t_id] = 1.0
            if is_aka:
                arr[idx + 1, :] = 1.0
            if is_dora:
                arr[idx + 2, :] = 1.0
        idx += 3

    # 21. riichi_sutehais[1..3] (3 x 3 = 9 planes, idx 845..853)
    for s_id in rel_seats[1:]:
        rs = env.players[s_id].riichi_sutehai
        if rs is not None:
            t_id, is_aka, is_dora = rs
            arr[idx, t_id] = 1.0
            if is_aka:
                arr[idx + 1, :] = 1.0
            if is_dora:
                arr[idx + 2, :] = 1.0
        idx += 3

    # 22. riichi_declared[1..3] (3 planes, idx 854..856) & riichi_accepted[1..3] (3 planes, idx 857..859)
    for k, s_id in enumerate(rel_seats[1:]):
        pl = env.players[s_id]
        if pl.pending_riichi or pl.riichi_accepted:
            arr[idx + k, :] = 1.0
    idx += 3
    for k, s_id in enumerate(rel_seats[1:]):
        if env.players[s_id].riichi_accepted:
            arr[idx + k, :] = 1.0
    idx += 3

    # 23. Own waits (idx 860) & at_furiten (idx 861)
    can_discard = bool(env.phase == "discard" and seat == env.turn_seat)
    cur_sh = calc_shanten(p.hand34, len(p.melds))
    if not can_discard:
        waits = get_waits(p.hand34, len(p.melds))
    elif p.last_drawn >= 0 and p.hand34[p.last_drawn] > 0:
        # Libriichi keeps 13-tile waits (before the latest tsumo) populated during discard phase
        h13 = p.hand34.copy()
        h13[p.last_drawn] -= 1
        waits = get_waits(h13, len(p.melds))
    else:
        waits = np.zeros(34, dtype=np.int32)
    arr[idx] = waits.astype(np.float32)
    at_furiten = bool(np.any(waits > 0) and env._is_furiten(seat, waits))
    idx += 1
    if at_furiten:
        arr[idx, :] = 1.0
    idx += 1

    # 24. Shanten one-hot (cap=6 -> 0..6 = 7 planes, idx 862..868)
    sh_clamped = int(np.clip(cur_sh, 0, 6))
    arr[idx + sh_clamped, :] = 1.0
    idx += 7

    # 25. riichi_accepted[0] (idx 869) & at_kan_select (idx 870)
    if p.riichi_accepted:
        arr[idx, :] = 1.0
    idx += 1
    # at_kan_select is always 0 in standard step
    idx += 1

    # 26. can_pass / last_kawa_tile (3 planes, idx 871..873)
    if legal_mask[ACT_PASS] and env.trigger_tile >= 0:
        t_id = env.trigger_tile
        arr[idx, t_id] = 1.0
        if env.trigger_aka:
            arr[idx + 1, :] = 1.0
        if dora_factor[t_id] > 0:
            arr[idx + 2, :] = 1.0
    idx += 3

    # Precompute C++ SP v4 features (used for both can_discard block and v4 SP tables)
    base_aka = sum(p.aka_in_hand) + sum(p.aka_in_melds) + int(np.sum(p.meld_tiles34 * dora_factor))
    sp = compute_mortal_sp_v4(
        counts34=p.hand34,
        visible34=vis,
        dora_factor34=dora_factor,
        num_melds=len(p.melds),
        can_discard=can_discard,
        tiles_left=env.left_tiles,
        is_closed=p.is_closed,
        is_oya=(seat == env.oya),
        base_aka_dora=base_aka,
    )

    # 27. can_discard block (5 planes, idx 874..878)
    if can_discard:
        # +0: discard candidates (deaka'd)
        for t in range(34):
            if legal_mask[t]:
                arr[idx, t] = 1.0
        for s in range(3):
            if legal_mask[ACT_AKA_BASE + s]:
                arr[idx, AKA_TILE_IDX[s]] = 1.0
        # +1: keep_shanten_discards
        arr[idx + 1] = sp["keep_sh"].astype(np.float32)
        # +2: next_shanten_discards
        arr[idx + 2] = sp["next_sh"].astype(np.float32)
        # +3: unconditional tenpai discards (when shanten <= 1)
        if cur_sh <= 1:
            arr[idx + 3] = sp["uncond_tp"].astype(np.float32)
        # +4: riichi_declared[0]
        if p.pending_riichi or p.riichi_accepted:
            arr[idx + 4, :] = 1.0
    idx += 5

    # 28. Action legality channels (10 planes, idx 879..888)
    if legal_mask[ACT_REACH]:
        arr[idx, :] = 1.0
    idx += 1
    if legal_mask[ACT_CHI_LOW]:
        arr[idx, :] = 1.0
    if legal_mask[ACT_CHI_MID]:
        arr[idx + 1, :] = 1.0
    if legal_mask[ACT_CHI_HIGH]:
        arr[idx + 2, :] = 1.0
    idx += 3
    if legal_mask[ACT_PON]:
        arr[idx, :] = 1.0
    idx += 1
    # daiminkan (response phase kan)
    if not can_discard and legal_mask[ACT_KAN]:
        arr[idx, :] = 1.0
    idx += 1
    # ankan candidates
    if can_discard and legal_mask[ACT_KAN]:
        for t in range(34):
            if p.hand34[t] == 4:
                arr[idx, t] = 1.0
    idx += 1
    # kakan candidates
    if can_discard and legal_mask[ACT_KAN]:
        for m in p.melds:
            if m.kind == "pon" and p.hand34[m.tiles34[0]] > 0:
                arr[idx, m.tiles34[0]] = 1.0
    idx += 1
    # can_agari
    if legal_mask[ACT_HORA]:
        arr[idx, :] = 1.0
    idx += 1
    # can_ryukyoku
    if legal_mask[ACT_RYUKYOKU]:
        arr[idx, :] = 1.0
    idx += 1

    # 29. Version 4 Single-Player (SP) Table (123 planes, idx 889..1011)
    # In libriichi, `single_player_tables()` returns Err when can_agari or riichi_accepted[0],
    # falling into the else branch that encodes only minimal tsumo agari EV and zeros 891..1011.
    if legal_mask[ACT_HORA] or p.riichi_accepted or cur_sh < 0:
        win_tid = p.last_drawn if (can_discard and p.last_drawn >= 0) else max(0, env.trigger_tile)
        han = max(1, env._estimate_han(seat, win_tid, is_tsumo=can_discard))
        min_agari = float(env._han_to_points(han, seat == env.oya)) if legal_mask[ACT_HORA] else 0.0
        arr[idx, :] = min(max(min_agari, 0.0), 100_000.0) / 100_000.0
        arr[idx + 1, :] = min(max(min_agari, 0.0), 30_000.0) / 30_000.0
        idx += 2 + 2 * 34 + 2 + 3 * 17
    else:
        # 29a. encode_ev(max_ev): 2 planes (idx 889..890)
        max_ev = float(sp["max_ev"])
        arr[idx, :] = min(max(max_ev, 0.0), 100_000.0) / 100_000.0
        arr[idx + 1, :] = min(max(max_ev, 0.0), 30_000.0) / 30_000.0
        idx += 2

        # 29b. required_tiles (70 planes, idx 891..960)
        if can_discard:
            arr[idx : idx + 34] = sp["req_keep"]
            arr[idx + 34 : idx + 68] = sp["req_down"]
            idx += 68
            m_tid = int(sp["max_req_tid"])
            if 0 <= m_tid < 34:
                arr[idx, m_tid] = 1.0
            idx += 2
        else:
            idx += 69
            arr[idx] = sp["cur_req"]
            idx += 1

        # 29c. sp_table (3 * 17 = 51 planes, idx 961..1011)
        ev_scale = 0.0 if max_ev < 1.0 else (1.0 / max_ev)
        arr[idx : idx + 17] = np.clip(sp["sp_tenpai"], 0.0, 1.0)
        arr[idx + 17 : idx + 34] = np.clip(sp["sp_win"], 0.0, 1.0)
        arr[idx + 34 : idx + 51] = np.clip(sp["sp_ev"] * ev_scale, 0.0, 1.0)
        idx += 51

    assert idx == MORTAL_V4_CHANNELS, f"Channel cursor mismatch: {idx} != {MORTAL_V4_CHANNELS}"
    return arr, legal_mask.astype(bool)


class MortalV4Teacher:
    """Pure-CPU wrapper around the real Mortal v4 checkpoint (`mortal_582500.pth`)."""

    def __init__(
        self,
        ckpt_path: str | Path = MORTAL_V4_CKPT_DEFAULT,
        use_bf16: bool = False,
        use_jit: bool = False,
        temperature: float = 0.0,
        name: str = "Mortal-v4(582500)",
    ):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self.name = name
        self.temperature = temperature
        self.use_bf16 = use_bf16
        model, ckpt = load_mortal_v4_checkpoint(str(ckpt_path), map_location="cpu")
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.steps = int(ckpt.get("steps", 0))

        # Keep lightweight inference modules (mortal + current_dqn + aux_net)
        self.mortal = model.mortal
        self.current_dqn = model.current_dqn
        self.aux_net = model.aux_net

        if use_jit:
            dummy = torch.zeros(1, MORTAL_V4_CHANNELS, 34, dtype=torch.bfloat16 if use_bf16 else torch.float32)
            with torch.inference_mode():
                if use_bf16:
                    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                        self.mortal = torch.jit.trace(self.mortal, dummy)
                else:
                    self.mortal = torch.jit.trace(self.mortal, dummy)
            self.mortal = torch.jit.freeze(self.mortal)

    @torch.inference_mode()
    def forward_q_and_v(
        self, obs_batch: np.ndarray, mask_batch: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_values (B, 46), state_v (B,), rank_logits (B, 4)) on pure CPU."""
        obs_t = torch.from_numpy(obs_batch)
        mask_t = torch.from_numpy(mask_batch)
        if self.use_bf16:
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                phi = self.mortal(obs_t)
                q, v = self.current_dqn(phi, legal_mask=mask_t)
                rank_logits = self.aux_net(phi)
        else:
            phi = self.mortal(obs_t)
            q, v = self.current_dqn(phi, legal_mask=mask_t)
            rank_logits = self.aux_net(phi)
        q = q.float().masked_fill(~mask_t, -1e9)
        return q.numpy(), v.float().numpy(), rank_logits.float().numpy()

    def act_batch(self, envs: list[Any], seats: list[int], masks: list[np.ndarray]) -> list[int]:
        obs_list = []
        mask_list = []
        for e, s, m in zip(envs, seats, masks):
            o, mk = encode_mortal_v4_obs(e, s, m)
            obs_list.append(o)
            mask_list.append(mk)
        obs_b = np.stack(obs_list, axis=0)
        mask_b = np.stack(mask_list, axis=0)
        q_b, _, _ = self.forward_q_and_v(obs_b, mask_b)

        if self.temperature <= 1e-6:
            return [int(np.argmax(q_b[i])) for i in range(len(envs))]
        actions = []
        for i in range(len(envs)):
            logits = q_b[i] / self.temperature
            logits = logits - np.max(logits)
            probs = np.exp(logits) * mask_b[i]
            probs = probs / max(probs.sum(), 1e-12)
            actions.append(int(np.random.choice(46, p=probs)))
        return actions
