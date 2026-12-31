"""S3-equivariant observation, event-stream, and Oracle encoders for Riichi Mahjong."""
from __future__ import annotations

import numpy as np

from env.fast_core import calc_shanten, compute_endgame_and_discard_feats, compute_mortal_sp_v4, eval_discards, get_waits

ACTION_DIM = 46
NUM_TILES = 34
C_OBS = 128
C_OBS_V2 = 144
C_OBS_V3 = 216
K_SP_EDGES = 6
C_ORACLE = 24
ENDGAME_GLOBAL_DIM = 48
ENDGAME_TILE_DIM = 8
MAX_EVENTS = 128
EVENT_FEAT_DIM = 16

# Mortal v4 / libriichi 46-action layout:
# 0..33 : discard tile 0..33 (0..8=1m..9m, 9..17=1p..9p, 18..26=1s..9s, 27..30=ESWN, 31..33=PFC)
# 34..36: discard akadora (5mr, 5pr, 5sr)
# 37    : reach (riichi)
# 38..40: chi_low, chi_mid, chi_high
# 41    : pon
# 42    : kan (daiminkan / ankan / kakan)
# 43    : hora (tsumo / ron)
# 44    : ryukyoku
# 45    : pass / none
ACT_AKA_BASE = 34
ACT_REACH = 37
ACT_CHI_LOW = 38
ACT_CHI_MID = 39
ACT_CHI_HIGH = 40
ACT_PON = 41
ACT_KAN = 42
ACT_HORA = 43
ACT_RYUKYOKU = 44
ACT_PASS = 45

AKA_TILE_IDX = (4, 13, 22)  # 5m, 5p, 5s


def dora_from_indicator(ind: int) -> int:
    """Convert dora indicator tile34 to actual dora tile34."""
    if ind < 27:
        suit = ind // 9
        r = ind % 9
        return suit * 9 + ((r + 1) % 9)
    if ind < 31:  # E->S->W->N->E
        return 27 + ((ind - 27 + 1) % 4)
    # P(31)->F(32)->C(33)->P(31)
    return 31 + ((ind - 31 + 1) % 3)


def encode_count_planes(counts34: np.ndarray, out: np.ndarray, offset: int) -> None:
    """Write 4 binary threshold planes (>=1, >=2, >=3, >=4) into out[offset:offset+4]."""
    out[offset] = (counts34 >= 1).astype(np.float32)
    out[offset + 1] = (counts34 >= 2).astype(np.float32)
    out[offset + 2] = (counts34 >= 3).astype(np.float32)
    out[offset + 3] = (counts34 >= 4).astype(np.float32)


def encode_observation(env, seat: int, legal_mask: np.ndarray) -> np.ndarray:
    """Encode strictly S3-equivariant (C_OBS=128, 34) float32 observation for `seat`."""
    obs = np.zeros((C_OBS, NUM_TILES), dtype=np.float32)
    p = env.players[seat]
    rel_seats = [(seat + k) % 4 for k in range(4)]

    # 0..3: own concealed hand counts
    encode_count_planes(p.hand34, obs, 0)
    # 4: own akadora in hand
    for s in range(3):
        if p.aka_in_hand[s] > 0:
            obs[4, AKA_TILE_IDX[s]] = 1.0
    # 5: last self-drawn tile
    if p.last_drawn >= 0:
        obs[5, p.last_drawn] = 1.0
    # 6: current trigger tile (in response phase)
    if env.trigger_tile >= 0:
        obs[6, env.trigger_tile] = 1.0

    # 7..10: dora indicators; 11..14: actual dora tiles
    ind_counts = np.zeros(34, dtype=np.int32)
    dora_counts = np.zeros(34, dtype=np.int32)
    for ind in env.dora_indicators:
        ind_counts[ind] += 1
        dora_counts[dora_from_indicator(ind)] += 1
    encode_count_planes(ind_counts, obs, 7)
    encode_count_planes(dora_counts, obs, 11)

    # 15..30: 4 rel-seats open meld counts; 31..34: open aka in melds
    for k, s_id in enumerate(rel_seats):
        pl = env.players[s_id]
        encode_count_planes(pl.meld_tiles34, obs, 15 + 4 * k)
        for suit in range(3):
            if pl.aka_in_melds[suit] > 0:
                obs[31 + k, AKA_TILE_IDX[suit]] = 1.0

    # 35..50: 4 rel-seats river counts
    # 51..54: tedashi flags; 55..58: recency; 59..62: tedashi recency
    # 63..66: genbutsu; 67..70: riichi declaration tile
    for k, s_id in enumerate(rel_seats):
        pl = env.players[s_id]
        encode_count_planes(pl.river_counts34, obs, 35 + 4 * k)
        rv = pl.river
        n_rv = len(rv)
        for idx_rv, (tile, is_tedashi, _is_aka) in enumerate(rv):
            age = n_rv - 1 - idx_rv
            w = float(np.exp(-age / 6.0))
            if w > obs[55 + k, tile]:
                obs[55 + k, tile] = w
            if is_tedashi:
                obs[51 + k, tile] = 1.0
                if w > obs[59 + k, tile]:
                    obs[59 + k, tile] = w
        obs[63 + k] = pl.genbutsu34.astype(np.float32)
        if pl.riichi_discard_tile >= 0:
            obs[67 + k, pl.riichi_discard_tile] = 1.0

    # 71..74: global visible tile counts (from seat's viewpoint)
    vis = env.visible_counts(seat)
    encode_count_planes(vis, obs, 71)

    # 75..76: legal discard masks (normal & aka)
    obs[75] = legal_mask[:34].astype(np.float32)
    for suit in range(3):
        if legal_mask[ACT_AKA_BASE + suit]:
            obs[76, AKA_TILE_IDX[suit]] = 1.0

    # 77..79: fixed honor yakuhai / round wind / own seat wind
    round_wind_idx = 27 + env.round_wind  # 27=E, 28=S
    seat_wind_idx = 27 + ((seat - env.oya) % 4)
    obs[77, 31:34] = 1.0
    obs[77, round_wind_idx] = 1.0
    obs[77, seat_wind_idx] = 1.0
    obs[78, round_wind_idx] = 1.0
    obs[79, seat_wind_idx] = 1.0

    # 80..95: broadcast per-seat scores, ranks, riichi, meld counts
    scores = np.array([pl.score for pl in env.players], dtype=np.float32)
    order = np.argsort(-scores)
    ranks = np.empty(4, dtype=np.float32)
    for r, s_idx in enumerate(order):
        ranks[s_idx] = r / 3.0
    for k, s_id in enumerate(rel_seats):
        pl = env.players[s_id]
        obs[80 + k] = np.clip((pl.score - 25000.0) / 25000.0, -2.0, 2.0)
        obs[84 + k] = ranks[s_id]
        obs[88 + k] = 1.0 if pl.riichi_accepted else 0.0
        obs[92 + k] = len(pl.melds) / 4.0

    # 96..103: broadcast game context
    obs[96] = min(env.kyoku_index, 7) / 7.0
    obs[97] = min(env.honba, 8) / 8.0
    obs[98] = min(env.kyotaku, 8) / 8.0
    obs[99] = env.left_tiles / 70.0
    obs[100] = 1.0 if seat == env.oya else 0.0
    obs[101] = 1.0 if p.is_closed else 0.0
    obs[102] = 1.0 if p.pending_riichi else 0.0
    obs[103] = 1.0 if env.phase == "response" else 0.0

    # 104..112: legal mask for global actions 37..45
    for i in range(9):
        if legal_mask[ACT_REACH + i]:
            obs[104 + i] = 1.0

    # 113..115: trigger actor relative seat (1=shimo, 2=toimen, 3=kami)
    if env.trigger_actor >= 0 and env.trigger_actor != seat:
        rel = (env.trigger_actor - seat) % 4
        if 1 <= rel <= 3:
            obs[113 + (rel - 1)] = 1.0

    # 116..118: score diffs self - opp_k
    for k in range(3):
        opp_s = rel_seats[k + 1]
        obs[116 + k] = np.clip((p.score - env.players[opp_s].score) / 25000.0, -2.0, 2.0)

    # 119..122: turn bucket 1-hot (early / mid / late / final)
    turn = 70 - env.left_tiles
    bucket = 0 if turn < 18 else (1 if turn < 36 else (2 if turn < 54 else 3))
    obs[119 + bucket] = 1.0

    # 123: own total dora count (normalized)
    own_dora = int(np.sum((p.hand34 + p.meld_tiles34) * dora_counts)) + int(
        sum(p.aka_in_hand) + sum(p.aka_in_melds)
    )
    obs[123] = min(own_dora, 8) / 8.0

    # 124..127: ippatsu flags for 4 rel seats
    for k, s_id in enumerate(rel_seats):
        obs[124 + k] = 1.0 if env.players[s_id].ippatsu else 0.0

    return obs


def encode_observation_v2(env, seat: int, legal_mask: np.ndarray) -> np.ndarray:
    """Strictly S3-equivariant compact high-density (C_OBS_V2=144, 34) observation.

    Channels 0..127: standard `encode_observation` (hand, melds, rivers, tedashi, dora, scores, masks).
    Channels 128..143: 16 exact C++ shanten / ukeire / SP-EV single-step invariants, ALL strictly
    S3 suit-permutation equivariant:
      128: keep_shanten_discards
      129: next_shanten_discards
      130: uncond_tenpai_discards
      131: ukeire / max_ukeire (per legal discard tile)
      132: clip(ukeire, 0, 40) / 40.0 (per legal discard tile)
      133: max_ukeire_tile indicator
      134: current_waits (or required tiles when !can_discard)
      135: sp_tenpai_prob (full remaining turns, per discard tile or broadcast)
      136: sp_win_prob (full remaining turns, per discard tile or broadcast)
      137: sp_ev / max_ev (full remaining turns, per discard tile or broadcast)
      138..142: shanten one-hot (0, 1, 2, 3, >=4, broadcast)
      143: at_furiten flag (broadcast)
    """
    obs = np.zeros((C_OBS_V2, NUM_TILES), dtype=np.float32)
    obs[:C_OBS] = encode_observation(env, seat, legal_mask)

    p = env.players[seat]
    vis = env.visible_counts(seat)
    dora_factor = env._dora_counts()
    can_discard = bool(env.phase == "discard" and seat == env.turn_seat)
    cur_sh = calc_shanten(p.hand34, len(p.melds))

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

    if can_discard:
        sh_arr, uke_arr = eval_discards(p.hand34, vis, len(p.melds))
        obs[128] = sp["keep_sh"].astype(np.float32)
        obs[129] = sp["next_sh"].astype(np.float32)
        obs[130] = sp["uncond_tp"].astype(np.float32)
        max_uke = max(1, int(np.max(uke_arr)))
        obs[131] = uke_arr.astype(np.float32) / float(max_uke)
        obs[132] = np.clip(uke_arr.astype(np.float32) / 40.0, 0.0, 1.0)
        m_tid = int(sp["max_req_tid"])
        if 0 <= m_tid < 34:
            obs[133, m_tid] = 1.0
        if p.last_drawn >= 0 and p.hand34[p.last_drawn] > 0:
            h13 = p.hand34.copy()
            h13[p.last_drawn] -= 1
            waits = get_waits(h13, len(p.melds))
        else:
            waits = np.zeros(34, dtype=np.int32)
        obs[134] = waits.astype(np.float32)
    else:
        waits = get_waits(p.hand34, len(p.melds))
        obs[134] = waits.astype(np.float32) if np.any(waits > 0) else sp["cur_req"]

    max_ev = float(sp["max_ev"])
    ev_scale = 0.0 if max_ev < 1.0 else (1.0 / max_ev)
    obs[135] = np.clip(sp["sp_tenpai"][0], 0.0, 1.0)
    obs[136] = np.clip(sp["sp_win"][0], 0.0, 1.0)
    obs[137] = np.clip(sp["sp_ev"][0] * ev_scale, 0.0, 1.0)

    sh_b = int(np.clip(cur_sh, 0, 4))
    obs[138 + sh_b] = 1.0
    if np.any(waits > 0) and env._is_furiten(seat, waits):
        obs[143] = 1.0

    return obs


def _suji_safety_vector(genbutsu34: np.ndarray) -> np.ndarray:
    """Strictly S3-equivariant suji safety score per tile against one opponent's genbutsu.
    Within each suit:
      r in {0,1,2}: 1.0 if r+3 in genbutsu
      r in {6,7,8}: 1.0 if r-3 in genbutsu
      r in {3,4,5}: 0.5 per side (r-3 and r+3), 1.0 if both in genbutsu (double suji)
    """
    out = np.zeros(34, dtype=np.float32)
    for s in range(3):
        b = s * 9
        for r in range(3):
            if genbutsu34[b + r + 3] > 0:
                out[b + r] = 1.0
        for r in range(6, 9):
            if genbutsu34[b + r - 3] > 0:
                out[b + r] = 1.0
        for r in range(3, 6):
            val = 0.0
            if genbutsu34[b + r - 3] > 0:
                val += 0.5
            if genbutsu34[b + r + 3] > 0:
                val += 0.5
            out[b + r] = val
    return out


def _kabe_safety_vector(vis34: np.ndarray) -> np.ndarray:
    """Strictly S3-equivariant kabe (no-chance / one-chance) wall safety per number tile.
    If all 4 copies of a barrier tile are visible, terminal/outer tiles behind it cannot form ryanmen.
    """
    out = np.zeros(34, dtype=np.float32)
    for s in range(3):
        b = s * 9
        # 1m/2m blocked by 3m (b+2); 1m also blocked by 2m (b+1)
        if vis34[b + 1] >= 4:
            out[b + 0] = 1.0
        elif vis34[b + 1] == 3:
            out[b + 0] = max(out[b + 0], 0.5)
        if vis34[b + 2] >= 4:
            out[b + 0] = 1.0
            out[b + 1] = 1.0
        elif vis34[b + 2] == 3:
            out[b + 0] = max(out[b + 0], 0.5)
            out[b + 1] = max(out[b + 1], 0.5)
        if vis34[b + 3] >= 4:
            out[b + 1] = max(out[b + 1], 0.75)
            out[b + 2] = max(out[b + 2], 0.75)
        # Mirror for 7/8/9
        if vis34[b + 7] >= 4:
            out[b + 8] = 1.0
        elif vis34[b + 7] == 3:
            out[b + 8] = max(out[b + 8], 0.5)
        if vis34[b + 6] >= 4:
            out[b + 8] = 1.0
            out[b + 7] = 1.0
        elif vis34[b + 6] == 3:
            out[b + 8] = max(out[b + 8], 0.5)
            out[b + 7] = max(out[b + 7], 0.5)
        if vis34[b + 5] >= 4:
            out[b + 7] = max(out[b + 7], 0.75)
            out[b + 6] = max(out[b + 6], 0.75)
    return out


def encode_observation_v3_and_edges(
    env, seat: int, legal_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Encode lossless strictly S3-equivariant (C_OBS_V3=216, 34) obs + (K_SP_EDGES=6, 34, 34) dynamic SP edges.

    Every single channel in `obs` and every `(i, j)` edge channel in `sp_edges` satisfies exact
    S3 suit-permutation equivariance across {Man, Pin, Sou}.
    """
    obs = np.zeros((C_OBS_V3, NUM_TILES), dtype=np.float32)
    edges = np.zeros((K_SP_EDGES, NUM_TILES, NUM_TILES), dtype=np.float32)

    # 0..127: core game state
    obs[:C_OBS] = encode_observation(env, seat, legal_mask)

    p = env.players[seat]
    rel_seats = [(seat + k) % 4 for k in range(4)]
    vis = env.visible_counts(seat)
    dora_factor = env._dora_counts()
    can_discard = bool(env.phase == "discard" and seat == env.turn_seat)
    cur_sh = calc_shanten(p.hand34, len(p.melds))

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

    # 128..143: exact C++ shanten / ukeire / SP-EV single-step invariants
    if can_discard:
        _sh_arr, uke_arr = eval_discards(p.hand34, vis, len(p.melds))
        obs[128] = sp["keep_sh"].astype(np.float32)
        obs[129] = sp["next_sh"].astype(np.float32)
        obs[130] = sp["uncond_tp"].astype(np.float32)
        max_uke = max(1, int(np.max(uke_arr)))
        obs[131] = uke_arr.astype(np.float32) / float(max_uke)
        obs[132] = np.clip(uke_arr.astype(np.float32) / 40.0, 0.0, 1.0)
        m_tid = int(sp["max_req_tid"])
        if 0 <= m_tid < 34:
            obs[133, m_tid] = 1.0
        if p.last_drawn >= 0 and p.hand34[p.last_drawn] > 0:
            h13 = p.hand34.copy()
            h13[p.last_drawn] -= 1
            waits = get_waits(h13, len(p.melds))
        else:
            waits = np.zeros(34, dtype=np.int32)
        obs[134] = waits.astype(np.float32)
    else:
        waits = get_waits(p.hand34, len(p.melds))
        obs[134] = waits.astype(np.float32) if np.any(waits > 0) else sp["cur_req"]

    max_ev = float(sp["max_ev"])
    ev_scale = 0.0 if max_ev < 1.0 else (1.0 / max_ev)
    obs[135] = np.clip(sp["sp_tenpai"][0], 0.0, 1.0)
    obs[136] = np.clip(sp["sp_win"][0], 0.0, 1.0)
    obs[137] = np.clip(sp["sp_ev"][0] * ev_scale, 0.0, 1.0)
    obs[138 + int(np.clip(cur_sh, 0, 4))] = 1.0
    if np.any(waits > 0) and env._is_furiten(seat, waits):
        obs[143] = 1.0

    # 144..146: 3 opponents' post-riichi passed safe tiles (tiles discarded after opp riichi)
    # 147..161: last tedashi tile/dora/aka & riichi discard dora/aka
    # 162..179: 3 opponents' 3-phase chronological river & tedashi buckets (0..5, 6..11, 12+)
    # 180..185: 3 opponents' suji safety & kabe safety
    all_riichi_safe = np.ones(34, dtype=np.float32)
    any_opp_riichi = False
    for k, opp_id in enumerate(rel_seats[1:]):
        op = env.players[opp_id]
        if op.riichi_accepted:
            any_opp_riichi = True
            # Post-riichi passed tiles = genbutsu minus pre-riichi own river
            pre_r = np.zeros(34, dtype=np.float32)
            saw_riichi = False
            for item in op.kawa_details:
                if not saw_riichi:
                    pre_r[item.tile] = 1.0
                    if item.is_riichi:
                        saw_riichi = True
            post_r = np.clip(op.genbutsu34.astype(np.float32) - pre_r, 0.0, 1.0)
            obs[144 + k] = post_r
            all_riichi_safe *= op.genbutsu34.astype(np.float32)

        if op.last_tedashi is not None:
            lt_tid, lt_aka, lt_dora = op.last_tedashi
            obs[147 + k, lt_tid] = 1.0
            if lt_dora:
                obs[150 + k] = 1.0
            if lt_aka:
                obs[153 + k] = 1.0
        if op.riichi_sutehai is not None:
            _rs_tid, rs_aka, rs_dora = op.riichi_sutehai
            if rs_dora:
                obs[156 + k] = 1.0
            if rs_aka:
                obs[159 + k] = 1.0

        n_ted = 0
        for turn_i, item in enumerate(op.kawa_details):
            phase_b = 0 if turn_i < 6 else (1 if turn_i < 12 else 2)
            obs[162 + k * 3 + phase_b, item.tile] = 1.0
            if item.is_tedashi:
                n_ted += 1
                obs[171 + k * 3 + phase_b, item.tile] = 1.0

        obs[180 + k] = _suji_safety_vector(op.genbutsu34)
        obs[191 + k] = min(n_ted, 18) / 18.0
        opp_vis_dora = int(np.sum(op.meld_tiles34 * dora_factor)) + sum(op.aka_in_melds)
        obs[194 + k] = min(opp_vis_dora, 8) / 8.0

    kabe = _kabe_safety_vector(vis)
    obs[183] = kabe
    obs[184] = (vis == 4).astype(np.float32)  # dead tiles (0 left in wall)
    obs[185] = (vis == 3).astype(np.float32)  # last-copy tiles (1 left in wall)

    # 186..190: exact remaining unseen count one-hot (0, 1, 2, 3, 4)
    unseen = np.clip(4 - vis, 0, 4)
    for c_rem in range(5):
        obs[186 + c_rem] = (unseen == c_rem).astype(np.float32)

    # 197: unseen dora count / 23
    aka_seen = sum(p.aka_in_hand) + sum(sum(pl.aka_in_melds) for pl in env.players) + sum(
        1 for pl in env.players for item in pl.kawa_details if item.is_aka
    )
    doras_seen = int(np.sum(vis * dora_factor)) + aka_seen
    doras_unseen = max(0, len(env.dora_indicators) * 4 + 3 - doras_seen)
    obs[197] = min(doras_unseen, 23) / 23.0

    # 198..201: low-end score resolution clip(score, 0, 30000)/30000
    for k, s_id in enumerate(rel_seats):
        obs[198 + k] = float(np.clip(env.players[s_id].score, 0, 30_000)) / 30_000.0

    # 202..205: score gap vs sorted 1st/2nd/3rd/4th place
    sorted_scores = sorted([pl.score for pl in env.players], reverse=True)
    for r_i in range(4):
        obs[202 + r_i] = float(np.clip((p.score - sorted_scores[r_i]) / 20_000.0, -1.0, 1.0))

    # 206..209: multi-horizon SP curves (mid-turn & short-turn tenpai/win probs)
    obs[206] = np.clip(sp["sp_tenpai"][4], 0.0, 1.0)
    obs[207] = np.clip(sp["sp_win"][4], 0.0, 1.0)
    obs[208] = np.clip(sp["sp_tenpai"][8], 0.0, 1.0)
    obs[209] = np.clip(sp["sp_win"][8], 0.0, 1.0)

    # 210..213: strictly S3-invariant own hand yaku-path & value-ceiling flags
    tot34 = p.hand34 + p.meld_tiles34
    yaochuu_mask = np.zeros(34, dtype=bool)
    for t_y in (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33):
        yaochuu_mask[t_y] = True
    obs[210] = 1.0 if int(np.sum(tot34[yaochuu_mask])) <= 1 else 0.0  # tanyao path
    round_w = 27 + min(env.round_wind, 3)
    seat_w = 27 + ((seat - env.oya) % 4)
    has_yk = any(tot34[t_h] >= 2 for t_h in (31, 32, 33, round_w, seat_w))
    obs[211] = 1.0 if has_yk else 0.0  # yakuhai pair/triplet
    suit_cnts = [int(np.sum(tot34[s * 9 : (s + 1) * 9])) for s in range(3)]
    obs[212] = 1.0 if (max(suit_cnts) + int(np.sum(tot34[27:])) >= 11) else 0.0  # honitsu/chinitsu path
    obs[213] = float(np.clip(max_ev / 12_000.0, 0.0, 1.5))

    # 214: unseen ratio; 215: all-riichi-safe genbutsu mask
    unseen_f = unseen.astype(np.float32) / 4.0
    obs[214] = unseen_f
    if any_opp_riichi:
        obs[215] = all_riichi_safe

    # ==================== Dynamic 34x34 SP Edge Tensor (K=6, 34, 34) ====================
    dora_w = np.clip(dora_factor.astype(np.float32) / 2.0, 0.0, 1.0)
    if can_discard:
        rk = sp["req_keep"]  # (34, 34): row=discard i, col=required tile j
        rd = sp["req_down"]  # (34, 34)
        edges[0] = rk
        edges[1] = rk * unseen_f[None, :]
        edges[2] = rd
        edges[3] = rd * unseen_f[None, :]
        edges[4] = rk * dora_w[None, :]
        if any_opp_riichi:
            edges[5] = rk * all_riichi_safe[:, None]
    else:
        # Response phase: populate diagonal/trigger column with current required/wait tiles
        req_vec = obs[134]  # (34,)
        if env.trigger_tile >= 0:
            edges[0, env.trigger_tile, :] = req_vec
            edges[1, env.trigger_tile, :] = req_vec * unseen_f
            edges[4, env.trigger_tile, :] = req_vec * dora_w
        np.fill_diagonal(edges[0], np.maximum(np.diag(edges[0]), req_vec))

    return obs, edges


def encode_events(env, seat: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode recent kyoku event stream relative to `seat`.

    Returns:
      event_feats: (MAX_EVENTS, EVENT_FEAT_DIM) float32
      event_tiles: (MAX_EVENTS,) int64 in 0..33 (34 for non-tile/pad)
      event_mask:  (MAX_EVENTS,) bool (True = valid event)
    """
    feats = np.zeros((MAX_EVENTS, EVENT_FEAT_DIM), dtype=np.float32)
    tiles = np.full(MAX_EVENTS, 34, dtype=np.int64)
    mask = np.zeros(MAX_EVENTS, dtype=bool)

    evts = env.kyoku_events[-MAX_EVENTS:]
    for i, ev in enumerate(evts):
        # ev = (actor, evt_type_id, tile34, tedashi, is_aka, turn_norm)
        actor, etype, tile, tedashi, is_aka, turn_norm = ev
        rel = (actor - seat) % 4 if actor >= 0 else 0
        feats[i, rel] = 1.0
        feats[i, 4 + min(etype, 7)] = 1.0
        feats[i, 12] = 1.0 if tedashi else 0.0
        feats[i, 13] = 1.0 if is_aka else 0.0
        feats[i, 14] = float(turn_norm)
        feats[i, 15] = 1.0
        tiles[i] = int(tile) if 0 <= tile < 34 else 34
        mask[i] = True
    return feats, tiles, mask


def encode_oracle_and_labels(env, seat: int) -> dict[str, np.ndarray]:
    """Extract privileged Oracle features (24, 34) and exact auxiliary supervision labels."""
    oracle = np.zeros((C_ORACLE, NUM_TILES), dtype=np.float32)
    opp_seats = [(seat + k) % 4 for k in (1, 2, 3)]

    opp_tenpai = np.zeros(3, dtype=np.float32)
    opp_hand = np.zeros((3, NUM_TILES), dtype=np.float32)
    deal_in_risk = np.zeros(NUM_TILES, dtype=np.float32)
    deal_in_pts = np.zeros(NUM_TILES, dtype=np.float32)

    for k, opp_id in enumerate(opp_seats):
        opp = env.players[opp_id]
        encode_count_planes(opp.hand34, oracle, 4 * k)
        opp_hand[k] = opp.hand34.astype(np.float32) / 4.0

        waits, est_pts = env.opponent_ron_waits_and_pts(opp_id)
        if np.any(waits > 0):
            opp_tenpai[k] = 1.0
            oracle[12 + k] = waits.astype(np.float32)
            oracle[15 + k] = 1.0
            deal_in_risk = np.maximum(deal_in_risk, waits.astype(np.float32))
            deal_in_pts = np.maximum(deal_in_pts, waits.astype(np.float32) * (est_pts / 12000.0))

    # Remaining live wall counts
    rem_wall = env.remaining_wall_counts()
    encode_count_planes(rem_wall, oracle, 18)

    # Immediate top-4 and top-12 wall tiles
    top4 = env.top_wall_counts(4)
    top12 = env.top_wall_counts(12)
    oracle[22] = np.clip(top4.astype(np.float32) / 2.0, 0.0, 1.0)
    oracle[23] = np.clip(top12.astype(np.float32) / 4.0, 0.0, 1.0)

    return {
        "oracle_obs": oracle,
        "deal_in_risk": deal_in_risk,
        "deal_in_pts": np.clip(deal_in_pts, 0.0, 3.0),
        "opp_tenpai": opp_tenpai,
        "opp_hand": opp_hand,
    }


def encode_endgame_features(env, seat: int, legal_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V5 Exact Endgame Arithmetic, HORA Rank-Flip Simulation & Per-Discard Yaku Features (C++ kernel).

    Returns:
      eg_global: (ENDGAME_GLOBAL_DIM=48,) float32 — strictly S3-invariant!
      eg_tile:   (ENDGAME_TILE_DIM=8, 34) float32 — strictly S3-equivariant!
    """
    p = env.players[seat]
    scores4 = np.array([pl.score for pl in env.players], dtype=np.int32)
    can_discard = bool(env.phase == "discard" and seat == env.turn_seat)
    can_agari = bool(legal_mask[ACT_HORA])
    is_tsumo = bool(can_agari and can_discard)
    agari_pts = 0
    if can_agari:
        is_dealer = (seat == env.oya)
        if is_tsumo:
            han = max(1, env._estimate_han(seat, p.last_drawn, is_tsumo=True))
        else:
            han = max(1, env._estimate_han(seat, env.trigger_tile, is_tsumo=False, extra_aka=env.trigger_aka))
        agari_pts = int(env._han_to_points(han, is_dealer))

    legal_disc34 = legal_mask[:34].astype(np.int32).copy()
    for suit in range(3):
        if legal_mask[ACT_AKA_BASE + suit]:
            legal_disc34[AKA_TILE_IDX[suit]] = 1

    dora_factor = env._dora_counts()
    base_aka = int(sum(p.aka_in_hand) + sum(p.aka_in_melds))
    round_wind_idx = 27 + min(env.round_wind, 3)
    seat_wind_idx = 27 + ((seat - env.oya) % 4)

    return compute_endgame_and_discard_feats(
        scores4=scores4,
        seat=seat,
        oya=env.oya,
        kyoku_index=env.kyoku_index,
        max_kyoku=env.max_kyoku,
        honba=env.honba,
        kyotaku=env.kyotaku,
        left_tiles=env.left_tiles,
        can_agari=can_agari,
        is_tsumo_agari=is_tsumo,
        trigger_actor=env.trigger_actor,
        agari_pts_total=agari_pts,
        hand34=p.hand34,
        meld34=p.meld_tiles34,
        dora_factor34=dora_factor,
        base_aka_count=base_aka,
        is_closed=p.is_closed,
        round_wind_idx=round_wind_idx,
        seat_wind_idx=seat_wind_idx,
        can_discard=can_discard,
        legal_disc34=legal_disc34,
    )
