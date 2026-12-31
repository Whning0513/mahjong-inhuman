"""Strictly S3-Equivariant Yakuman Feasibility Features & Enriched Yakuman Curriculum Seeding.

Covers the full Yakuman spectrum (standard Yakuman, Double Yakuman, and 13+ han Kazoe Yakuman):
  - `encode_yakuman_features(env, seat, legal_mask)` -> `(ym_global (16,), ym_tile (4, 34))`
    via microsecond C++ `compute_yakuman_probe`.
  - `generate_enriched_yakuman_wall(seed, target_seat, kind=None)` -> valid 136-tile wall (exact
    permutation of 0..135!) dealing `target_seat` a realistic `d_ym in {1, 2, 3}` Yakuman seed hand.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from env.fast_core import compute_yakuman_probe
from env.riichi_env import RiichiMahjongEnv, tile136_to_34

YAKUMAN_GLOBAL_DIM = 16
YAKUMAN_TILE_DIM = 4

YAKUMAN_SEED_KINDS = ("kokushi", "suuankou", "daisangen", "tsuuiisou", "kazoe_flush")


def encode_yakuman_features(
    env: RiichiMahjongEnv, seat: int, legal_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ym_global (16,), ym_tile (4, 34))` strictly S3-equivariant Yakuman features."""
    p = env.players[seat]
    vis = env.visible_counts(seat)
    dc = env._dora_counts()
    can_disc = bool(env.phase == "discard" and seat == env.turn_seat)
    base_aka = sum(p.aka_in_hand) + sum(p.aka_in_melds)
    return compute_yakuman_probe(
        hand34=p.hand34,
        meld34=p.meld_tiles34,
        visible34=vis,
        dora_factor34=dc,
        num_melds=len(p.melds),
        is_closed=p.is_closed,
        base_aka_dora=base_aka,
        can_discard=can_disc,
    )


def _pick_from_pool(pool: list[int], tid34: int, count: int, rng: np.random.Generator) -> list[int]:
    cands = [t for t in pool if tile136_to_34(t) == tid34]
    rng.shuffle(cands)
    chosen = cands[:count]
    for c in chosen:
        pool.remove(c)
    return chosen


def generate_enriched_yakuman_wall(
    seed: int,
    target_seat: int = 0,
    oya: int = 0,
    kind: str | None = None,
) -> list[int]:
    """Generate a 100% legal 136-tile permutation wall where `target_seat` receives a realistic
    Yakuman seed hand (`d_ym in {1, 2, 3}`), preserving exact 136-tile integrity!
    """
    rng = np.random.default_rng(seed)
    k = kind if kind is not None else str(rng.choice(YAKUMAN_SEED_KINDS))
    pool = list(range(136))
    hand_136: list[int] = []

    if k == "kokushi":
        # Deal 10 or 11 distinct yaochuu tiles + 1 pair (d_ym = 1..2!)
        yaochuu = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
        rng.shuffle(yaochuu)
        n_uniq = int(rng.choice([10, 11]))
        for t in yaochuu[:n_uniq]:
            hand_136.extend(_pick_from_pool(pool, t, 1, rng))
        hand_136.extend(_pick_from_pool(pool, yaochuu[0], 1, rng))

    elif k == "suuankou":
        # Deal 2 triplets + 2 pairs (or 3 triplets + 1 pair -> d_ym = 1..2!)
        tids = list(range(34))
        rng.shuffle(tids)
        n_trips = int(rng.choice([2, 3]))
        for t in tids[:n_trips]:
            hand_136.extend(_pick_from_pool(pool, t, 3, rng))
        for t in tids[n_trips : n_trips + (4 - n_trips) + 1]:
            if len(hand_136) + 2 <= 13:
                hand_136.extend(_pick_from_pool(pool, t, 2, rng))

    elif k == "daisangen":
        # Deal 2 dragon triplets + 1 dragon pair (or 2+2+2) + 1 meld/pair -> d_ym = 1..2!
        dragons = [31, 32, 33]
        rng.shuffle(dragons)
        hand_136.extend(_pick_from_pool(pool, dragons[0], 3, rng))
        hand_136.extend(_pick_from_pool(pool, dragons[1], 2, rng))
        hand_136.extend(_pick_from_pool(pool, dragons[2], 2, rng))
        # Plus a good suit sequence + pair
        s = int(rng.integers(3))
        r = int(rng.integers(1, 6))
        for dr in (0, 1, 2):
            hand_136.extend(_pick_from_pool(pool, s * 9 + r + dr, 1, rng))
        p_t = s * 9 + ((r + 4) % 9)
        hand_136.extend(_pick_from_pool(pool, p_t, 2, rng))

    elif k == "tsuuiisou":
        # Deal 10-11 honor tiles (2 triplets + 2 pairs -> d_ym = 1..2!)
        honors = [27, 28, 29, 30, 31, 32, 33]
        rng.shuffle(honors)
        hand_136.extend(_pick_from_pool(pool, honors[0], 3, rng))
        hand_136.extend(_pick_from_pool(pool, honors[1], 3, rng))
        hand_136.extend(_pick_from_pool(pool, honors[2], 2, rng))
        hand_136.extend(_pick_from_pool(pool, honors[3], 2, rng))
        hand_136.extend(_pick_from_pool(pool, honors[4], 1, rng))

    else:  # kazoe_flush (Chinitsu + 4-5 Dora/Aka -> 13+ han Kazoe Yakuman!)
        s = int(rng.integers(3))
        # Pick 11 tiles in suit `s` including the red 5 and 3 copies of dora tile `s*9 + 3` (indicator = `s*9 + 2`)!
        dora_ind_tid = s * 9 + 2
        dora_tid = s * 9 + 3
        aka_136 = (s * 9 + 4) * 4  # 16 (5mr), 52 (5pr), 88 (5sr)
        dora_ind_136 = _pick_from_pool(pool, dora_ind_tid, 1, rng)[0]
        if aka_136 in pool:
            pool.remove(aka_136)
            hand_136.append(aka_136)
        hand_136.extend(_pick_from_pool(pool, dora_tid, 3, rng))
        for r in (0, 1, 2, 4, 5, 6, 7):
            if len(hand_136) < 11:
                hand_136.extend(_pick_from_pool(pool, s * 9 + r, 1, rng))
        # Fill remaining 2 tiles randomly from pool, place dora_ind_136 at wall[126]!
        rng.shuffle(pool)
        while len(hand_136) < 13:
            hand_136.append(pool.pop())

        wall = [-1] * 136
        wall[126] = dora_ind_136
        rel = (target_seat - oya) % 4
        start_pos = rel * 13
        for idx_h, t136 in enumerate(hand_136):
            wall[start_pos + idx_h] = t136
        rng.shuffle(pool)
        p_i = 0
        for pos in range(136):
            if wall[pos] == -1:
                wall[pos] = pool[p_i]
                p_i += 1
        assert len(set(wall)) == 136
        return wall

    # Fill to 13 tiles and place at target_seat's deal slice
    rng.shuffle(pool)
    while len(hand_136) < 13:
        hand_136.append(pool.pop())

    wall = [-1] * 136
    rel = (target_seat - oya) % 4
    start_pos = rel * 13
    for idx_h, t136 in enumerate(hand_136):
        wall[start_pos + idx_h] = t136
    rng.shuffle(pool)
    p_i = 0
    for pos in range(136):
        if wall[pos] == -1:
            wall[pos] = pool[p_i]
            p_i += 1
    assert len(set(wall)) == 136
    return wall
