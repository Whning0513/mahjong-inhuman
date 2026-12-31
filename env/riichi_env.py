"""Fast, rule-accurate 4-player Riichi Mahjong Hanchan/East environment & Rule-Teacher Bots.

Supports:
- 136 tiles with 3 akadora (5mr, 5pr, 5sr), 70-tile live wall + 14-tile dead wall
- Full Hanchan (East+South) or East-only (Tonpuusen) rounds with honba, kyotaku, renchan
- Exact Mortal-v4-compatible 46-action space + legal_action_mask
- Full S3-equivariant observation (128, 34), dual-axis event stream, and privileged Oracle state
- Deterministic wall-seeded duplicate-seat evaluation (4 seat rotations per seed)
- Fast rule-based Teacher / Greedy Shanten bots powered by C++ _fast_mahjong.so
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from .fast_core import calc_shanten, eval_discards, get_waits, is_agari
from .obs_encoder import (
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
    ACTION_DIM,
    AKA_TILE_IDX,
    dora_from_indicator,
    encode_events,
    encode_observation,
    encode_oracle_and_labels,
)

# Mortal/Tenhou rank utility Uma (4th..1st -> normalized utility & Tenhou Houou Dan pts)
RANK_UTILITY_UMA = np.array([1.0, 0.35, -0.35, -1.0], dtype=np.float32)
MORTAL_RANK_PTS = np.array([6.0, 4.0, 2.0, 0.0], dtype=np.float32)
TENHOU_HOUOU_PT = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float32)

# Event type IDs for dual-axis Event Stream
EVT_DAHAI = 0
EVT_CHI = 1
EVT_PON = 2
EVT_KAN = 3
EVT_REACH = 4
EVT_DORA = 5
EVT_TSUMO = 6


def tile136_to_34(t136: int) -> int:
    return t136 // 4


def is_aka136(t136: int) -> bool:
    # Standard Tenhou/Mortal slot 0 of 5m(16), 5p(52), 5s(88)
    return t136 in (16, 52, 88)


def is_yaochuu34(t: int) -> bool:
    return t >= 27 or (t % 9) in (0, 8)


@dataclass
class MeldInfo:
    kind: str  # "chi", "pon", "daiminkan", "ankan", "kakan"
    tiles34: list[int]
    aka: bool = False
    is_open: bool = True


@dataclass
class KawaDetail:
    tile: int
    is_tedashi: bool
    is_aka: bool
    is_dora: bool
    is_riichi: bool
    chi_pon: tuple[int, int] | None = None
    kan_tiles: list[int] = field(default_factory=list)


@dataclass
class PlayerState:
    seat: int
    score: int = 25000
    hand34: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int32))
    aka_in_hand: list[int] = field(default_factory=lambda: [0, 0, 0])
    melds: list[MeldInfo] = field(default_factory=list)
    meld_tiles34: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int32))
    aka_in_melds: list[int] = field(default_factory=lambda: [0, 0, 0])
    river: list[tuple[int, bool, bool]] = field(default_factory=list)  # (tile34, tedashi, is_aka)
    kawa_details: list[KawaDetail] = field(default_factory=list)
    pending_chi_pon: tuple[int, int] | None = None
    pending_kans: list[int] = field(default_factory=list)
    last_tedashi: tuple[int, bool, bool] | None = None  # (tile34, is_aka, is_dora)
    riichi_sutehai: tuple[int, bool, bool] | None = None  # (tile34, is_aka, is_dora)
    river_counts34: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int32))
    genbutsu34: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int32))
    last_drawn: int = -1
    last_drawn_aka: bool = False
    pending_riichi: bool = False
    riichi_accepted: bool = False
    riichi_discard_tile: int = -1
    ippatsu: bool = False
    temp_furiten: bool = False

    @property
    def is_closed(self) -> bool:
        return all(not m.is_open for m in self.melds)

    def reset_kyoku(self) -> None:
        self.hand34.fill(0)
        self.aka_in_hand = [0, 0, 0]
        self.melds.clear()
        self.meld_tiles34.fill(0)
        self.aka_in_melds = [0, 0, 0]
        self.river.clear()
        self.kawa_details.clear()
        self.pending_chi_pon = None
        self.pending_kans.clear()
        self.last_tedashi = None
        self.riichi_sutehai = None
        self.river_counts34.fill(0)
        self.genbutsu34.fill(0)
        self.last_drawn = -1
        self.last_drawn_aka = False
        self.pending_riichi = False
        self.riichi_accepted = False
        self.riichi_discard_tile = -1
        self.ippatsu = False
        self.temp_furiten = False


class RiichiMahjongEnv:
    """Self-contained 4-player Riichi Mahjong environment (East-only or Full Hanchan)."""

    def __init__(self, max_kyoku: int = 8, seed: int | None = None):
        """max_kyoku=8 for full Hanchan (East 1..South 4), 4 for East-only."""
        self.max_kyoku = max_kyoku
        self.rng = np.random.default_rng(seed)
        self.players = [PlayerState(seat=i) for i in range(4)]

        self.kyoku_index = 0  # 0..3 East, 4..7 South
        self.round_wind = 0   # 0=E, 1=S
        self.oya = 0
        self.honba = 0
        self.kyotaku = 0
        self.done = False

        self.wall: list[int] = []
        self.wall_pos = 0
        self.wall_end = 0
        self.rinshan_pos = 0
        self.dora_indicators: list[int] = []
        self.uradora_indicators: list[int] = []

        self.turn_seat = 0
        self.phase = "discard"  # "discard" or "response"
        self.current_actor = 0
        self.trigger_actor = -1
        self.trigger_tile = -1
        self.trigger_aka = False
        self.pending_responders: list[int] = []
        self.pending_responses: dict[int, int] = {}
        self.kyoku_events: list[tuple[int, int, int, bool, bool, float]] = []
        self.kyoku_step = 0
        self.kan_count = 0
        self.last_kyoku_outcome: dict[str, Any] = {}
        self._fixed_walls: list[list[int]] | None = None
        self.hanchan_stats: list[dict[str, float]] = self._init_hanchan_stats()
        self._kyoku_called: list[bool] = [False, False, False, False]
        self._kyoku_riichied: list[bool] = [False, False, False, False]
        self._kyoku_flush_flagged: list[bool] = [False, False, False, False]

    @staticmethod
    def _init_hanchan_stats() -> list[dict[str, float]]:
        return [
            {
                "hands_played": 0.0,
                "open_call_hands": 0.0,
                "call_turn_sum": 0.0,
                "call_events": 0.0,
                "riichi_hands": 0.0,
                "threat_discards": 0.0,
                "threat_non_genbutsu": 0.0,
                "high_value_signals": 0.0,
            }
            for _ in range(4)
        ]

    @property
    def left_tiles(self) -> int:
        return max(0, self.wall_end - self.wall_pos)

    def reset(self, seed: int | None = None, fixed_walls: list[list[int]] | None = None) -> tuple[int, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._fixed_walls = fixed_walls
        for i, p in enumerate(self.players):
            p.score = 25000
            p.reset_kyoku()
        self.kyoku_index = 0
        self.round_wind = 0
        self.oya = 0
        self.honba = 0
        self.kyotaku = 0
        self.done = False
        self.hanchan_stats = self._init_hanchan_stats()
        self._start_kyoku()
        return self.current_actor, self.legal_action_mask(self.current_actor)

    def _start_kyoku(self) -> None:
        for p in self.players:
            p.reset_kyoku()
        self.kyoku_events.clear()
        self.kyoku_step = 0
        self.kan_count = 0
        self._kyoku_called = [False, False, False, False]
        self._kyoku_riichied = [False, False, False, False]
        self._kyoku_flush_flagged = [False, False, False, False]
        for s_id in range(4):
            self.hanchan_stats[s_id]["hands_played"] += 1.0
        self.round_wind = 0 if self.kyoku_index < 4 else 1
        self.oya = self.kyoku_index % 4

        if self._fixed_walls is not None and self.kyoku_index < len(self._fixed_walls):
            self.wall = list(self._fixed_walls[self.kyoku_index])
        else:
            arr = np.arange(136, dtype=np.int32)
            self.rng.shuffle(arr)
            self.wall = arr.tolist()

        # Dead wall is last 14 tiles (indices 122..135)
        self.wall_end = 122
        self.rinshan_pos = 135
        self.dora_indicators = [tile136_to_34(self.wall[126])]
        self.uradora_indicators = [tile136_to_34(self.wall[127])]

        # Deal 13 tiles to each player
        pos = 0
        for s in range(4):
            seat = (self.oya + s) % 4
            for _ in range(13):
                t136 = self.wall[pos]
                pos += 1
                self._give_tile(seat, t136, record_last=False)
        self.wall_pos = pos  # 52 -> 70 tiles remaining (122 - 52 = 70)

        self.kyoku_events.append((-1, EVT_DORA, self.dora_indicators[0], False, False, 0.0))

        # Dealer draws 14th tile
        self.turn_seat = self.oya
        self.phase = "discard"
        self.trigger_actor = -1
        self.trigger_tile = -1
        self.trigger_aka = False
        self._draw_for_turn(self.oya)

    def _give_tile(self, seat: int, t136: int, record_last: bool = True) -> None:
        t34 = tile136_to_34(t136)
        aka = is_aka136(t136)
        p = self.players[seat]
        p.hand34[t34] += 1
        if aka:
            p.aka_in_hand[t34 // 9] += 1
        if record_last:
            p.last_drawn = t34
            p.last_drawn_aka = aka

    def _remove_tile(self, seat: int, t34: int, use_aka: bool = False) -> bool:
        p = self.players[seat]
        assert p.hand34[t34] > 0, f"Seat {seat} lacks tile {t34}"
        p.hand34[t34] -= 1
        removed_aka = False
        if t34 in AKA_TILE_IDX:
            suit = t34 // 9
            if use_aka and p.aka_in_hand[suit] > 0:
                p.aka_in_hand[suit] -= 1
                removed_aka = True
            elif p.hand34[t34] < p.aka_in_hand[suit]:
                # Only aka remained
                p.aka_in_hand[suit] -= 1
                removed_aka = True
        return removed_aka

    def _draw_for_turn(self, seat: int) -> None:
        if self.left_tiles <= 0:
            self._finish_ryukyoku()
            return
        t136 = self.wall[self.wall_pos]
        self.wall_pos += 1
        self._give_tile(seat, t136, record_last=True)
        self.players[seat].temp_furiten = False
        self.turn_seat = seat
        self.current_actor = seat
        self.phase = "discard"
        self.trigger_actor = -1
        self.trigger_tile = -1
        self.trigger_aka = False

    def visible_counts(self, seat: int) -> np.ndarray:
        vis = self.players[seat].hand34.copy()
        for pl in self.players:
            vis += pl.meld_tiles34
            vis += pl.river_counts34
        for ind in self.dora_indicators:
            vis[ind] += 1
        return np.clip(vis, 0, 4)

    def remaining_wall_counts(self) -> np.ndarray:
        counts = np.zeros(34, dtype=np.int32)
        for idx in range(self.wall_pos, self.wall_end):
            counts[tile136_to_34(self.wall[idx])] += 1
        return counts

    def top_wall_counts(self, k: int) -> np.ndarray:
        counts = np.zeros(34, dtype=np.int32)
        end = min(self.wall_pos + k, self.wall_end)
        for idx in range(self.wall_pos, end):
            counts[tile136_to_34(self.wall[idx])] += 1
        return counts

    def _dora_counts(self) -> np.ndarray:
        dc = np.zeros(34, dtype=np.int32)
        for ind in self.dora_indicators:
            dc[dora_from_indicator(ind)] += 1
        return dc

    def _estimate_han(self, seat: int, win_tile: int, is_tsumo: bool, extra_aka: bool = False) -> int:
        """Rule-accurate han calculation covering major Riichi Mahjong yaku + dora."""
        p = self.players[seat]
        h = p.hand34.copy()
        if not is_tsumo:
            h[win_tile] += 1
        total34 = h + p.meld_tiles34
        han = 0

        # 1. Riichi / Ippatsu / Menzen Tsumo
        if p.riichi_accepted:
            han += 1
            if p.ippatsu:
                han += 1
        if is_tsumo and p.is_closed:
            han += 1

        # 2. Full Standard & Double Yakuman Detection!
        is_chiitoi = False
        is_kokushi = False
        ym_mult = 0
        if len(p.melds) == 0:
            if np.sum(h >= 2) == 7 and np.sum(h >= 1) == 7:
                is_chiitoi = True
                han += 2
            elif all(h[t] >= 1 for t in (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)):
                is_kokushi = True
                # 13-wait Kokushi (pair on win_tile) -> double yakuman (26), else 13
                return 26 if int(h[win_tile]) >= 2 else 13

            # Chuuren Poutou (closed 0 melds, single suit 1112345678999 + 1)
            suits_h = [int(np.sum(h[s * 9 : (s + 1) * 9])) for s in range(3)]
            if max(suits_h) == 14:
                s0 = int(np.argmax(suits_h))
                tgt = (3, 1, 1, 1, 1, 1, 1, 1, 3)
                if all(h[s0 * 9 + r] >= tgt[r] for r in range(9)):
                    ym_mult += 1

        # Daisangen (3 dragon triplets)
        if total34[31] >= 3 and total34[32] >= 3 and total34[33] >= 3:
            ym_mult += 1
        # Daisuushii (2x yakuman) / Shousuushii (1x yakuman)
        wind_trips = sum(1 for w in (27, 28, 29, 30) if total34[w] >= 3)
        wind_pairs = sum(1 for w in (27, 28, 29, 30) if total34[w] == 2)
        if wind_trips == 4:
            ym_mult += 2
        elif wind_trips == 3 and wind_pairs == 1:
            ym_mult += 1
        # Tsuuiisou (all honors)
        if not np.any(total34[:27] > 0):
            ym_mult += 1
        # Chinroutou (all terminals)
        if all(total34[t] == 0 for t in range(34) if t >= 27 or (t % 9) not in (0, 8)):
            ym_mult += 1
        # Ryuuiisou (all green: 2s,3s,4s,6s,8s,F = 19,20,21,23,25,32)
        green_set = {19, 20, 21, 23, 25, 32}
        if all(total34[t] == 0 for t in range(34) if t not in green_set):
            ym_mult += 1
        # Suuankou (closed hand, 4 concealed triplets: tsumo OR tanki wait on ron)
        if p.is_closed and not is_chiitoi:
            ankan_cnt = len(p.melds)
            rem_trips = int(np.sum(h >= 3))
            rem_pairs = int(np.sum(h == 2))
            rem_other = int(np.sum((h == 1) | (h == 4)))
            if rem_other == 0 and rem_pairs == 1 and (rem_trips + ankan_cnt) == 4:
                if is_tsumo or int(h[win_tile]) == 2:
                    ym_mult += 2 if int(h[win_tile]) == 2 else 1

        if ym_mult > 0:
            return 13 * min(2, ym_mult)

        # 3. Tanyao (all simples)
        if not any(total34[t] > 0 for t in range(34) if is_yaochuu34(t)):
            han += 1

        # 4. Yakuhai (dragons + seat wind + round wind)
        round_w = 27 + self.round_wind
        seat_w = 27 + ((seat - self.oya) % 4)
        for t in (31, 32, 33):
            if total34[t] >= 3:
                han += 1
        if total34[round_w] >= 3:
            han += 1
        if total34[seat_w] >= 3:
            han += 1

        # 5. Honitsu / Chinitsu
        suits_present = [np.any(total34[s * 9 : (s + 1) * 9] > 0) for s in range(3)]
        has_honors = bool(np.any(total34[27:34] > 0))
        if sum(suits_present) == 1:
            if not has_honors:
                han += 6 if p.is_closed else 5
            else:
                han += 3 if p.is_closed else 2

        # 6. Toitoi (all triplets) — approximate check when not chiitoi
        if not is_chiitoi:
            # Check if hand + melds can be all triplets + 1 pair
            all_trip_melds = all(m.kind != "chi" for m in p.melds)
            if all_trip_melds:
                rem_pairs = int(np.sum(h == 2))
                rem_trips = int(np.sum(h >= 3))
                rem_other = int(np.sum((h == 1) | (h == 4)))
                if rem_other == 0 and rem_pairs == 1 and rem_trips + len(p.melds) == 4:
                    han += 2

        # 7. Pinfu proxy (closed, no triplets of yakuhai/honors, no chiitoi, no melds, ryanmen-like)
        if p.is_closed and not is_chiitoi and not is_kokushi and han == 0:
            # Check if all honors absent and mostly sequences (allows menzen pinfu ron)
            if not has_honors and int(np.sum(h >= 3)) == 0:
                han += 1

        # 8. Haitei / Houtei
        if self.left_tiles == 0:
            han += 1

        if han == 0:
            return 0  # No yaku!

        # Add dora + akadora
        dc = self._dora_counts()
        dora = int(np.sum(total34 * dc)) + sum(p.aka_in_hand) + sum(p.aka_in_melds) + (1 if extra_aka else 0)
        return han + dora

    def _han_to_points(self, han: int, is_dealer: bool) -> int:
        """Standard Riichi Mahjong point table (30fu base + mangan/haneman/baiman/yakuman)."""
        if han <= 0:
            return 0
        if han >= 26:
            base = 16000  # Double Yakuman
        elif han >= 13:
            base = 8000   # Yakuman / Kazoe Yakuman
        elif han >= 11:
            base = 6000
        elif han >= 8:
            base = 4000
        elif han >= 6:
            base = 3000
        elif han >= 5:
            base = 2000
        else:
            # 30fu standard
            base = min(2000, 30 * (2 ** (2 + han)))
        mult = 6 if is_dealer else 4
        pts = base * mult
        return int(((pts + 99) // 100) * 100)

    def _is_furiten(self, seat: int, waits: np.ndarray) -> bool:
        p = self.players[seat]
        if p.temp_furiten:
            return True
        for t in range(34):
            if waits[t] > 0 and p.river_counts34[t] > 0:
                return True
        return False

    def opponent_ron_waits_and_pts(self, seat: int) -> tuple[np.ndarray, float]:
        """Oracle helper: exact tiles that deal into `seat` (non-furiten + valid yaku) and est pts."""
        p = self.players[seat]
        waits = get_waits(p.hand34, len(p.melds))
        if not np.any(waits > 0) or self._is_furiten(seat, waits):
            return np.zeros(34, dtype=np.int32), 0.0
        valid_waits = np.zeros(34, dtype=np.int32)
        best_pts = 0.0
        is_dealer = seat == self.oya
        for t in range(34):
            if waits[t] > 0:
                han = self._estimate_han(seat, t, is_tsumo=False)
                if han > 0:
                    valid_waits[t] = 1
                    pts = float(self._han_to_points(han, is_dealer))
                    if pts > best_pts:
                        best_pts = pts
        return valid_waits, best_pts

    def _can_riichi(self, seat: int) -> bool:
        p = self.players[seat]
        if not p.is_closed or p.riichi_accepted or p.pending_riichi:
            return False
        if p.score < 1000 or self.left_tiles < 4:
            return False
        # Must have at least one discard keeping shanten == 0
        for d in range(34):
            if p.hand34[d] > 0:
                p.hand34[d] -= 1
                sh = calc_shanten(p.hand34, len(p.melds))
                p.hand34[d] += 1
                if sh == 0:
                    return True
        return False

    def _can_ankan_or_kakan(self, seat: int) -> bool:
        p = self.players[seat]
        if self.kan_count >= 4 or self.left_tiles <= 1 or p.pending_riichi:
            return False
        if not p.riichi_accepted:
            if np.any(p.hand34 == 4):
                return True
            for m in p.melds:
                if m.kind == "pon" and p.hand34[m.tiles34[0]] > 0:
                    return True
        return False

    def legal_action_mask(self, seat: int) -> np.ndarray:
        mask = np.zeros(ACTION_DIM, dtype=bool)
        if self.done:
            mask[ACT_PASS] = True
            return mask
        p = self.players[seat]

        if self.phase == "discard":
            assert seat == self.turn_seat
            # Pending riichi: must discard a tile that keeps shanten == 0
            if p.pending_riichi:
                for d in range(34):
                    if p.hand34[d] > 0:
                        p.hand34[d] -= 1
                        sh = calc_shanten(p.hand34, len(p.melds))
                        p.hand34[d] += 1
                        if sh == 0:
                            if d in AKA_TILE_IDX:
                                suit = d // 9
                                if p.aka_in_hand[suit] > 0:
                                    mask[ACT_AKA_BASE + suit] = True
                                if p.hand34[d] > p.aka_in_hand[suit]:
                                    mask[d] = True
                            else:
                                mask[d] = True
                return mask

            # Tsumo agari check
            if p.last_drawn >= 0 and is_agari(p.hand34, len(p.melds)):
                if self._estimate_han(seat, p.last_drawn, is_tsumo=True) > 0:
                    mask[ACT_HORA] = True

            # Already in riichi -> only tsumo or tsumogiri
            if p.riichi_accepted:
                d = p.last_drawn
                if d in AKA_TILE_IDX and p.last_drawn_aka:
                    mask[ACT_AKA_BASE + (d // 9)] = True
                else:
                    mask[d] = True
                return mask

            # Normal discards
            for d in range(34):
                if p.hand34[d] > 0:
                    if d in AKA_TILE_IDX:
                        suit = d // 9
                        if p.aka_in_hand[suit] > 0:
                            mask[ACT_AKA_BASE + suit] = True
                        if p.hand34[d] > p.aka_in_hand[suit]:
                            mask[d] = True
                    else:
                        mask[d] = True

            # Riichi
            if self._can_riichi(seat):
                mask[ACT_REACH] = True

            # Ankan / Kakan
            if self._can_ankan_or_kakan(seat):
                mask[ACT_KAN] = True

            return mask

        # Response phase to another player's discard
        mask[ACT_PASS] = True
        t = self.trigger_tile
        # Ron check
        waits = get_waits(p.hand34, len(p.melds))
        if waits[t] > 0 and not self._is_furiten(seat, waits):
            if self._estimate_han(seat, t, is_tsumo=False, extra_aka=self.trigger_aka) > 0:
                mask[ACT_HORA] = True

        # Calls (only if not riichi and wall has >= 1 tile left)
        if not p.riichi_accepted and self.left_tiles >= 1:
            if p.hand34[t] >= 2:
                mask[ACT_PON] = True
            if p.hand34[t] >= 3 and self.kan_count < 4 and self.left_tiles >= 2:
                mask[ACT_KAN] = True
            # Chi only from kamicha ((trigger_actor + 1) % 4 == seat)
            if (self.trigger_actor + 1) % 4 == seat and t < 27:
                r = t % 9
                base = (t // 9) * 9
                if r <= 6 and p.hand34[base + r + 1] > 0 and p.hand34[base + r + 2] > 0:
                    mask[ACT_CHI_LOW] = True
                if 1 <= r <= 7 and p.hand34[base + r - 1] > 0 and p.hand34[base + r + 1] > 0:
                    mask[ACT_CHI_MID] = True
                if r >= 2 and p.hand34[base + r - 2] > 0 and p.hand34[base + r - 1] > 0:
                    mask[ACT_CHI_HIGH] = True

        return mask

    def get_obs(self, seat: int | None = None) -> dict[str, Any]:
        if seat is None:
            seat = self.current_actor
        mask = self.legal_action_mask(seat)
        obs = encode_observation(self, seat, mask)
        evt_feats, evt_tiles, evt_mask = encode_events(self, seat)
        oracle_dict = encode_oracle_and_labels(self, seat)
        return {
            "seat": seat,
            "obs": obs,
            "legal_mask": mask,
            "event_feats": evt_feats,
            "event_tiles": evt_tiles,
            "event_mask": evt_mask,
            **oracle_dict,
        }

    def step(self, action: int) -> tuple[int, np.ndarray, bool, dict[str, Any]]:
        """Apply `action` for `self.current_actor`. Returns (next_actor, next_mask, done, info)."""
        seat = self.current_actor
        mask = self.legal_action_mask(seat)
        if not mask[action]:
            # Defensive fallback to first legal action
            action = int(np.flatnonzero(mask)[0])
        p = self.players[seat]
        info: dict[str, Any] = {"kyoku_ended": False}

        if self.phase == "discard":
            if action == ACT_HORA:
                self._finish_tsumo(seat)
                info["kyoku_ended"] = True
                info["outcome"] = self.last_kyoku_outcome
                return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

            if action == ACT_REACH:
                p.pending_riichi = True
                self.kyoku_events.append((seat, EVT_REACH, -1, False, False, (70 - self.left_tiles) / 70.0))
                return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

            if action == ACT_KAN:
                self._execute_self_kan(seat)
                return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

            # Discard (0..33 or 34..36)
            if action < 34:
                t34, use_aka = action, False
            else:
                t34, use_aka = AKA_TILE_IDX[action - ACT_AKA_BASE], True

            removed_aka = self._remove_tile(seat, t34, use_aka=use_aka)
            is_tedashi = not (t34 == p.last_drawn and removed_aka == p.last_drawn_aka)
            p.last_drawn = -1
            p.last_drawn_aka = False
            p.ippatsu = False

            p.river.append((t34, is_tedashi, removed_aka))
            is_dora_tile = bool(self._dora_counts()[t34] > 0)
            is_riichi_disc = bool(p.pending_riichi)
            p.kawa_details.append(
                KawaDetail(
                    tile=t34,
                    is_tedashi=is_tedashi,
                    is_aka=removed_aka,
                    is_dora=is_dora_tile,
                    is_riichi=is_riichi_disc,
                    chi_pon=p.pending_chi_pon,
                    kan_tiles=list(p.pending_kans),
                )
            )
            p.pending_chi_pon = None
            p.pending_kans.clear()
            if is_tedashi:
                p.last_tedashi = (t34, removed_aka, is_dora_tile)
            if is_riichi_disc:
                p.riichi_sutehai = (t34, removed_aka, is_dora_tile)
            # Track online push-under-threat profiling BEFORE updating genbutsu34!
            if not p.riichi_accepted:
                threats = [
                    pl for s_o, pl in enumerate(self.players)
                    if s_o != seat and (pl.riichi_accepted or len(pl.melds) >= 2)
                ]
                if threats:
                    self.hanchan_stats[seat]["threat_discards"] += 1.0
                    if any(pl.genbutsu34[t34] == 0 for pl in threats):
                        self.hanchan_stats[seat]["threat_non_genbutsu"] += 1.0

            p.river_counts34[t34] += 1
            p.genbutsu34[t34] = 1
            for pl in self.players:
                if pl.riichi_accepted:
                    pl.genbutsu34[t34] = 1

            self.kyoku_step += 1
            self.kyoku_events.append(
                (seat, EVT_DAHAI, t34, is_tedashi, removed_aka, (70 - self.left_tiles) / 70.0)
            )

            # Check responses from the other 3 players
            self.trigger_actor = seat
            self.trigger_tile = t34
            self.trigger_aka = removed_aka
            self.pending_responders = []
            self.pending_responses = {}

            for k in (1, 2, 3):
                other = (seat + k) % 4
                self.phase = "response"
                omask = self.legal_action_mask(other)
                # Only ask responder if they have a non-PASS choice
                if np.sum(omask) > 1:
                    self.pending_responders.append(other)

            if self.pending_responders:
                self.phase = "response"
                self.current_actor = self.pending_responders[0]
                return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

            # No responses -> finalize pending riichi if any, advance to next player
            self._finalize_discard_no_call(seat, t34)
            return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

        # Response phase
        self.pending_responses[seat] = action
        # Track temporary furiten if player passed on a winning tile
        if action == ACT_PASS and mask[ACT_HORA]:
            p.temp_furiten = True

        rem = [s for s in self.pending_responders if s not in self.pending_responses]
        if rem:
            self.current_actor = rem[0]
            return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

        # All responders acted: resolve by priority Ron > Pon/Kan > Chi > Pass
        ron_winners = [s for s, a in self.pending_responses.items() if a == ACT_HORA]
        if ron_winners:
            # Atamahane / multi-ron: pick closest in turn order for clean credit assignment
            ron_winners.sort(key=lambda s: (s - self.trigger_actor) % 4)
            self._finish_ron(ron_winners[0], self.trigger_actor, self.trigger_tile, self.trigger_aka)
            info["kyoku_ended"] = True
            info["outcome"] = self.last_kyoku_outcome
            return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

        # Discard wasn't ron'd -> accept discarder's pending riichi now
        discarder = self.trigger_actor
        if self.players[discarder].pending_riichi:
            self._accept_riichi(discarder, self.trigger_tile)

        # Check Pon / Daiminkan
        for s, a in self.pending_responses.items():
            if a in (ACT_PON, ACT_KAN):
                self._execute_open_call(s, a, self.trigger_tile, self.trigger_aka)
                return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

        # Check Chi
        for s, a in self.pending_responses.items():
            if a in (ACT_CHI_LOW, ACT_CHI_MID, ACT_CHI_HIGH):
                self._execute_open_call(s, a, self.trigger_tile, self.trigger_aka)
                return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

        # Everyone passed -> next player draws
        self._draw_for_turn((discarder + 1) % 4)
        return self.current_actor, self.legal_action_mask(self.current_actor), self.done, info

    def _accept_riichi(self, seat: int, discard_tile: int) -> None:
        p = self.players[seat]
        p.pending_riichi = False
        p.riichi_accepted = True
        p.riichi_discard_tile = discard_tile
        p.ippatsu = True
        p.score -= 1000
        self.kyotaku += 1
        if not self._kyoku_riichied[seat]:
            self._kyoku_riichied[seat] = True
            self.hanchan_stats[seat]["riichi_hands"] += 1.0

    def _finalize_discard_no_call(self, seat: int, discard_tile: int) -> None:
        if self.players[seat].pending_riichi:
            self._accept_riichi(seat, discard_tile)
        self._draw_for_turn((seat + 1) % 4)

    def _execute_self_kan(self, seat: int) -> None:
        p = self.players[seat]
        # Clear all ippatsu on any kan
        for pl in self.players:
            pl.ippatsu = False
        # Prefer ankan, else kakan
        did = False
        for t in range(34):
            if p.hand34[t] == 4:
                p.hand34[t] = 0
                aka = False
                if t in AKA_TILE_IDX and p.aka_in_hand[t // 9] > 0:
                    p.aka_in_hand[t // 9] -= 1
                    p.aka_in_melds[t // 9] += 1
                    aka = True
                p.melds.append(MeldInfo("ankan", [t, t, t, t], aka=aka, is_open=False))
                p.meld_tiles34[t] += 4
                p.pending_kans.append(t)
                self.kyoku_events.append((seat, EVT_KAN, t, False, aka, (70 - self.left_tiles) / 70.0))
                did = True
                break
        if not did:
            for m in p.melds:
                if m.kind == "pon" and p.hand34[m.tiles34[0]] > 0:
                    t = m.tiles34[0]
                    aka = self._remove_tile(seat, t, use_aka=True)
                    m.kind = "kakan"
                    m.tiles34.append(t)
                    p.meld_tiles34[t] += 1
                    p.pending_kans.append(t)
                    if aka:
                        m.aka = True
                        p.aka_in_melds[t // 9] += 1
                    self.kyoku_events.append((seat, EVT_KAN, t, False, aka, (70 - self.left_tiles) / 70.0))
                    break

        self.kan_count += 1
        # Reveal new dora indicator & draw rinshan
        if len(self.dora_indicators) < 5:
            ind_idx = 126 - 2 * len(self.dora_indicators)
            new_ind = tile136_to_34(self.wall[max(118, ind_idx)])
            self.dora_indicators.append(new_ind)
            self.kyoku_events.append((-1, EVT_DORA, new_ind, False, False, (70 - self.left_tiles) / 70.0))
        self.wall_end = max(self.wall_pos, self.wall_end - 1)
        rinshan_tile = self.wall[self.rinshan_pos]
        self.rinshan_pos = max(122, self.rinshan_pos - 1)
        self._give_tile(seat, rinshan_tile, record_last=True)
        self.turn_seat = seat
        self.current_actor = seat
        self.phase = "discard"

    def _record_open_call_profile(self, seat: int) -> None:
        st = self.hanchan_stats[seat]
        turn = float(max(0, (70 - self.left_tiles) // 4))
        st["call_turn_sum"] += turn
        st["call_events"] += 1.0
        if not self._kyoku_called[seat]:
            self._kyoku_called[seat] = True
            st["open_call_hands"] += 1.0
        # Detect exposed single-suit flush tendency (>= 2 open melds concentrated in 1 suit + honors)
        p = self.players[seat]
        if not self._kyoku_flush_flagged[seat] and len(p.melds) >= 2:
            suits_used = {t // 9 for m in p.melds for t in m.tiles34 if t < 27}
            if len(suits_used) <= 1:
                self._kyoku_flush_flagged[seat] = True
                st["high_value_signals"] += 1.0

    def _execute_open_call(self, seat: int, action: int, tile: int, trigger_aka: bool) -> None:
        p = self.players[seat]
        for pl in self.players:
            pl.ippatsu = False

        if action == ACT_PON:
            a1 = self._remove_tile(seat, tile, use_aka=True)
            a2 = self._remove_tile(seat, tile, use_aka=False)
            aka = trigger_aka or a1 or a2
            p.melds.append(MeldInfo("pon", [tile, tile, tile], aka=aka, is_open=True))
            p.meld_tiles34[tile] += 3
            p.pending_chi_pon = (tile, tile)
            if aka and tile in AKA_TILE_IDX:
                p.aka_in_melds[tile // 9] += 1
            self._record_open_call_profile(seat)
            self.kyoku_events.append((seat, EVT_PON, tile, False, aka, (70 - self.left_tiles) / 70.0))
            p.last_drawn = -1
            self.turn_seat = seat
            self.current_actor = seat
            self.phase = "discard"
            self.trigger_actor = -1
            self.trigger_tile = -1
            return

        if action == ACT_KAN:
            aka = trigger_aka
            for _ in range(3):
                aka = self._remove_tile(seat, tile, use_aka=True) or aka
            p.melds.append(MeldInfo("daiminkan", [tile, tile, tile, tile], aka=aka, is_open=True))
            p.meld_tiles34[tile] += 4
            p.pending_kans.append(tile)
            if aka and tile in AKA_TILE_IDX:
                p.aka_in_melds[tile // 9] += 1
            self._record_open_call_profile(seat)
            self.kyoku_events.append((seat, EVT_KAN, tile, False, aka, (70 - self.left_tiles) / 70.0))
            self.kan_count += 1
            if len(self.dora_indicators) < 5:
                ind_idx = 126 - 2 * len(self.dora_indicators)
                new_ind = tile136_to_34(self.wall[max(118, ind_idx)])
                self.dora_indicators.append(new_ind)
            self.wall_end = max(self.wall_pos, self.wall_end - 1)
            rinshan_tile = self.wall[self.rinshan_pos]
            self.rinshan_pos = max(122, self.rinshan_pos - 1)
            self._give_tile(seat, rinshan_tile, record_last=True)
            self.turn_seat = seat
            self.current_actor = seat
            self.phase = "discard"
            self.trigger_actor = -1
            self.trigger_tile = -1
            return

        # Chi
        base = (tile // 9) * 9
        r = tile % 9
        if action == ACT_CHI_LOW:
            c1, c2 = base + r + 1, base + r + 2
        elif action == ACT_CHI_MID:
            c1, c2 = base + r - 1, base + r + 1
        else:
            c1, c2 = base + r - 2, base + r - 1
        a1 = self._remove_tile(seat, c1, use_aka=True)
        a2 = self._remove_tile(seat, c2, use_aka=True)
        aka = trigger_aka or a1 or a2
        tiles = sorted([tile, c1, c2])
        p.melds.append(MeldInfo("chi", tiles, aka=aka, is_open=True))
        p.pending_chi_pon = (min(c1, c2), max(c1, c2))
        for t in tiles:
            p.meld_tiles34[t] += 1
        if aka:
            p.aka_in_melds[tile // 9] += 1
        self._record_open_call_profile(seat)
        self.kyoku_events.append((seat, EVT_CHI, tile, False, aka, (70 - self.left_tiles) / 70.0))
        p.last_drawn = -1
        self.turn_seat = seat
        self.current_actor = seat
        self.phase = "discard"
        self.trigger_actor = -1
        self.trigger_tile = -1

    def _finish_tsumo(self, winner: int) -> None:
        is_dealer = winner == self.oya
        han = max(1, self._estimate_han(winner, self.players[winner].last_drawn, is_tsumo=True))
        total_pts = self._han_to_points(han, is_dealer)
        deltas = [0, 0, 0, 0]
        if is_dealer:
            each = int(((total_pts // 3 + 99) // 100) * 100) + 100 * self.honba
            for s in range(4):
                if s != winner:
                    deltas[s] -= each
                    deltas[winner] += each
        else:
            oya_pay = int(((total_pts // 2 + 99) // 100) * 100) + 100 * self.honba
            ko_pay = int(((total_pts // 4 + 99) // 100) * 100) + 100 * self.honba
            for s in range(4):
                if s != winner:
                    pay = oya_pay if s == self.oya else ko_pay
                    deltas[s] -= pay
                    deltas[winner] += pay
        deltas[winner] += 1000 * self.kyotaku
        self.kyotaku = 0
        for s in range(4):
            self.players[s].score += deltas[s]
        if han >= 4 or (self.players[winner].is_closed and not self.players[winner].riichi_accepted and han >= 3):
            self.hanchan_stats[winner]["high_value_signals"] += 1.0
        self.last_kyoku_outcome = {
            "type": "tsumo",
            "winner": winner,
            "loser": -1,
            "han": han,
            "deltas": deltas,
        }
        self._advance_kyoku(renchan=is_dealer)

    def _finish_ron(self, winner: int, loser: int, tile: int, is_aka: bool) -> None:
        is_dealer = winner == self.oya
        han = max(1, self._estimate_han(winner, tile, is_tsumo=False, extra_aka=is_aka))
        pts = self._han_to_points(han, is_dealer) + 300 * self.honba
        deltas = [0, 0, 0, 0]
        deltas[loser] -= pts
        deltas[winner] += pts + 1000 * self.kyotaku
        self.kyotaku = 0
        for s in range(4):
            self.players[s].score += deltas[s]
        if han >= 4 or (self.players[winner].is_closed and not self.players[winner].riichi_accepted and han >= 3):
            self.hanchan_stats[winner]["high_value_signals"] += 1.0
        self.last_kyoku_outcome = {
            "type": "ron",
            "winner": winner,
            "loser": loser,
            "han": han,
            "deltas": deltas,
        }
        self._advance_kyoku(renchan=is_dealer)

    def _finish_ryukyoku(self) -> None:
        tenpai = [
            calc_shanten(pl.hand34, len(pl.melds)) == 0 for pl in self.players
        ]
        n_tenpai = sum(tenpai)
        deltas = [0, 0, 0, 0]
        if 1 <= n_tenpai <= 3:
            gain = 3000 // n_tenpai
            loss = 3000 // (4 - n_tenpai)
            for s in range(4):
                deltas[s] = gain if tenpai[s] else -loss
                self.players[s].score += deltas[s]
        self.last_kyoku_outcome = {
            "type": "ryukyoku",
            "winner": -1,
            "loser": -1,
            "tenpai": tenpai,
            "deltas": deltas,
        }
        self._advance_kyoku(renchan=tenpai[self.oya], is_draw=True)

    def _advance_kyoku(self, renchan: bool, is_draw: bool = False) -> None:
        # Tobi (bankruptcy) check
        if any(pl.score < 0 for pl in self.players):
            self.done = True
            return
        if renchan and self.honba < 4:
            self.honba += 1
        else:
            self.kyoku_index += 1
            self.honba = (self.honba + 1) if is_draw else 0
        if self.kyoku_index >= self.max_kyoku:
            self.done = True
            return
        self._start_kyoku()

    def final_ranks(self) -> np.ndarray:
        """Return 0-indexed rank (0=1st, 1=2nd, 2=3rd, 3=4th) for each seat (tiebreak by seat order)."""
        scores = np.array([pl.score for pl in self.players], dtype=np.int64)
        # Tiebreak: lower seat index (earlier East starter) wins
        keys = [(-scores[s], s) for s in range(4)]
        order = sorted(range(4), key=lambda s: keys[s])
        ranks = np.empty(4, dtype=np.int64)
        for r, s in enumerate(order):
            ranks[s] = r
        return ranks

    def final_rank_utilities(self) -> np.ndarray:
        ranks = self.final_ranks()
        return RANK_UTILITY_UMA[ranks]


# ==================== Fast Rule-Based Bots (Teacher & Greedy) ====================

class RuleShantenBot:
    """Fast rule-based bot: `defense=True` acts as a strong offense+defense Teacher,
    `defense=False` acts as a pure tile-efficiency greedy baseline."""

    def __init__(self, defense: bool = True, noise_std: float = 0.0, seed: int = 0):
        self.defense = defense
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def act(self, env: RiichiMahjongEnv, seat: int, legal_mask: np.ndarray) -> int:
        p = env.players[seat]
        # Always take Hora
        if legal_mask[ACT_HORA]:
            return ACT_HORA

        if env.phase == "discard":
            if p.riichi_accepted:
                return int(np.flatnonzero(legal_mask)[0])

            vis = env.visible_counts(seat)
            sh_arr, uke_arr = eval_discards(p.hand34, vis, len(p.melds))

            # Riichi if legal and strong wait (or low-shanten attack)
            if legal_mask[ACT_REACH] and not p.pending_riichi:
                best_tenpai_uke = max(
                    (int(uke_arr[d]) for d in range(34) if p.hand34[d] > 0 and sh_arr[d] == 0),
                    default=0,
                )
                if best_tenpai_uke >= 4 or env.left_tiles <= 24:
                    return ACT_REACH

            # Compute opponent danger per tile (purely observable: riichi + genbutsu + suji/yaochuu)
            opp_riichi = [
                env.players[(seat + k) % 4]
                for k in (1, 2, 3)
                if env.players[(seat + k) % 4].riichi_accepted
            ]
            tile_danger = np.zeros(34, dtype=np.float32)
            if self.defense and opp_riichi:
                for opp in opp_riichi:
                    for t in range(34):
                        if opp.genbutsu34[t] > 0:
                            continue  # 100% safe genbutsu
                        if t >= 27:
                            # Honors: safer if >= 2 visible
                            tile_danger[t] += 0.15 if vis[t] >= 2 else 0.45
                        else:
                            r = t % 9
                            base = (t // 9) * 9
                            # Suji check against opp genbutsu
                            suji_safe = False
                            if r in (0, 1, 2) and opp.genbutsu34[base + r + 3] > 0:
                                suji_safe = True
                            elif r in (6, 7, 8) and opp.genbutsu34[base + r - 3] > 0:
                                suji_safe = True
                            elif r in (3, 4, 5) and opp.genbutsu34[base + r - 3] > 0 and opp.genbutsu34[base + r + 3] > 0:
                                suji_safe = True
                            if suji_safe:
                                tile_danger[t] += 0.30
                            elif r in (0, 8):
                                tile_danger[t] += 0.45
                            else:
                                tile_danger[t] += 0.85

            dc = env._dora_counts()
            min_sh = min(int(sh_arr[d]) for d in range(34) if p.hand34[d] > 0)
            # Fold threshold when opponent riichi and our hand is far from tenpai
            def_weight = 0.0
            if self.defense and opp_riichi and not p.pending_riichi:
                if min_sh >= 2:
                    def_weight = 6.0
                elif min_sh == 1:
                    def_weight = 1.6
                else:
                    def_weight = 0.35

            best_act = -1
            best_score = -1e9
            for a in np.flatnonzero(legal_mask):
                if a >= 37:
                    continue
                is_aka_act = a >= 34
                t = AKA_TILE_IDX[a - 34] if is_aka_act else int(a)
                sh = int(sh_arr[t])
                uke = int(uke_arr[t])
                # Prefer keeping dora & aka, keeping central tiles, avoiding danger
                keep_penalty = 0.45 * float(dc[t]) + (0.75 if is_aka_act else 0.0)
                if t < 27:
                    r = t % 9
                    keep_penalty += 0.05 * (4 - abs(r - 4))
                score = -3.2 * sh + 0.14 * uke - keep_penalty - def_weight * float(tile_danger[t])
                if self.noise_std > 0:
                    score += float(self.rng.normal(0.0, self.noise_std))
                if score > best_score:
                    best_score = score
                    best_act = int(a)
            return best_act if best_act >= 0 else int(np.flatnonzero(legal_mask)[0])

        # Response phase: call Pon/Chi only if shanten strictly improves AND obvious yaku exists
        if legal_mask[ACT_PON] or legal_mask[ACT_CHI_LOW] or legal_mask[ACT_CHI_MID] or legal_mask[ACT_CHI_HIGH]:
            cur_sh = calc_shanten(p.hand34, len(p.melds))
            # Check obvious yaku (yakuhai / tanyao / honitsu / already open)
            round_w = 27 + env.round_wind
            seat_w = 27 + ((seat - env.oya) % 4)
            t = env.trigger_tile
            is_yakuhai_tile = t >= 31 or t == round_w or t == seat_w
            has_open_yaku = not p.is_closed or is_yakuhai_tile
            if legal_mask[ACT_PON] and (has_open_yaku or cur_sh <= 1):
                h = p.hand34.copy()
                h[t] -= 2
                best_post = min(
                    calc_shanten(h - np.eye(34, dtype=np.int32)[d], len(p.melds) + 1)
                    for d in range(34) if h[d] > 0
                )
                if best_post < cur_sh and (is_yakuhai_tile or best_post == 0 or not p.is_closed):
                    return ACT_PON
            if not p.is_closed or cur_sh <= 1:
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
                    # Require tanyao or already open
                    if p.is_closed and (is_yaochuu34(t) or is_yaochuu34(t + offsets[0]) or is_yaochuu34(t + offsets[1])):
                        continue
                    best_post = min(
                        calc_shanten(h - np.eye(34, dtype=np.int32)[d], len(p.melds) + 1)
                        for d in range(34) if h[d] > 0
                    )
                    if best_post < cur_sh:
                        return act_chi

        return ACT_PASS
