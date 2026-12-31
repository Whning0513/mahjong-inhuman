"""ctypes wrapper for the compiled C++ fast Riichi Mahjong core (_fast_mahjong.so)."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
import numpy as np

_DIR = Path(__file__).resolve().parent
_CPP = _DIR / "fast_mahjong.cpp"
_SO = _DIR / "_fast_mahjong.so"


def _load_lib() -> ctypes.CDLL:
    if not _SO.exists() or _SO.stat().st_mtime < _CPP.stat().st_mtime:
        subprocess.run(
            ["g++", "-O3", "-march=native", "-shared", "-fPIC", str(_CPP), "-o", str(_SO)],
            check=True,
        )
    lib = ctypes.CDLL(str(_SO))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.calc_shanten.argtypes = [c_i32_p, ctypes.c_int]
    lib.calc_shanten.restype = ctypes.c_int

    lib.is_agari.argtypes = [c_i32_p, ctypes.c_int]
    lib.is_agari.restype = ctypes.c_int

    lib.get_waits.argtypes = [c_i32_p, ctypes.c_int, c_i32_p]
    lib.get_waits.restype = ctypes.c_int

    lib.eval_discards.argtypes = [c_i32_p, c_i32_p, ctypes.c_int, c_i32_p, c_i32_p]
    lib.eval_discards.restype = None

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    lib.compute_mortal_sp_v4.argtypes = [
        c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_i32_p, c_i32_p,
        c_f32_p, c_f32_p, c_f32_p,
        c_i32_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.compute_mortal_sp_v4.restype = None

    lib.compute_endgame_and_discard_feats.argtypes = [
        c_i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p,
        c_f32_p, c_f32_p,
    ]
    lib.compute_endgame_and_discard_feats.restype = None

    lib.compute_yakuman_probe.argtypes = [
        c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_f32_p,
    ]
    lib.compute_yakuman_probe.restype = None
    return lib


_LIB = _load_lib()


def calc_shanten(counts34: np.ndarray, num_melds: int = 0) -> int:
    arr = np.ascontiguousarray(counts34, dtype=np.int32)
    return int(_LIB.calc_shanten(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), int(num_melds)))


def is_agari(counts34: np.ndarray, num_melds: int = 0) -> bool:
    arr = np.ascontiguousarray(counts34, dtype=np.int32)
    return bool(_LIB.is_agari(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), int(num_melds)))


def get_waits(counts34: np.ndarray, num_melds: int = 0) -> np.ndarray:
    arr = np.ascontiguousarray(counts34, dtype=np.int32)
    out = np.zeros(34, dtype=np.int32)
    _LIB.get_waits(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(num_melds),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return out


def eval_discards(
    counts34: np.ndarray, visible34: np.ndarray, num_melds: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    c = np.ascontiguousarray(counts34, dtype=np.int32)
    v = np.ascontiguousarray(visible34, dtype=np.int32)
    sh = np.empty(34, dtype=np.int32)
    uke = np.empty(34, dtype=np.int32)
    _LIB.eval_discards(
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(num_melds),
        sh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        uke.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return sh, uke


def compute_mortal_sp_v4(
    counts34: np.ndarray,
    visible34: np.ndarray,
    dora_factor34: np.ndarray,
    num_melds: int,
    can_discard: bool,
    tiles_left: int,
    is_closed: bool,
    is_oya: bool,
    base_aka_dora: int,
) -> dict[str, np.ndarray | int | float]:
    c = np.ascontiguousarray(counts34, dtype=np.int32)
    v = np.ascontiguousarray(visible34, dtype=np.int32)
    df = np.ascontiguousarray(dora_factor34, dtype=np.int32)

    keep_sh = np.empty(34, dtype=np.int32)
    next_sh = np.empty(34, dtype=np.int32)
    uncond_tp = np.empty(34, dtype=np.int32)
    req_keep = np.empty((34, 34), dtype=np.float32)
    req_down = np.empty((34, 34), dtype=np.float32)
    cur_req = np.empty(34, dtype=np.float32)
    max_req_tid = np.empty(1, dtype=np.int32)
    sp_tenpai = np.empty((17, 34), dtype=np.float32)
    sp_win = np.empty((17, 34), dtype=np.float32)
    sp_ev = np.empty((17, 34), dtype=np.float32)
    max_ev = np.empty(1, dtype=np.float32)

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    _LIB.compute_mortal_sp_v4(
        c.ctypes.data_as(c_i32_p),
        v.ctypes.data_as(c_i32_p),
        df.ctypes.data_as(c_i32_p),
        int(num_melds),
        1 if can_discard else 0,
        int(tiles_left),
        1 if is_closed else 0,
        1 if is_oya else 0,
        int(base_aka_dora),
        keep_sh.ctypes.data_as(c_i32_p),
        next_sh.ctypes.data_as(c_i32_p),
        uncond_tp.ctypes.data_as(c_i32_p),
        req_keep.ctypes.data_as(c_f32_p),
        req_down.ctypes.data_as(c_f32_p),
        cur_req.ctypes.data_as(c_f32_p),
        max_req_tid.ctypes.data_as(c_i32_p),
        sp_tenpai.ctypes.data_as(c_f32_p),
        sp_win.ctypes.data_as(c_f32_p),
        sp_ev.ctypes.data_as(c_f32_p),
        max_ev.ctypes.data_as(c_f32_p),
    )
    return {
        "keep_sh": keep_sh,
        "next_sh": next_sh,
        "uncond_tp": uncond_tp,
        "req_keep": req_keep,
        "req_down": req_down,
        "cur_req": cur_req,
        "max_req_tid": int(max_req_tid[0]),
        "sp_tenpai": sp_tenpai,
        "sp_win": sp_win,
        "sp_ev": sp_ev,
        "max_ev": float(max_ev[0]),
    }


def compute_endgame_and_discard_feats(
    scores4: np.ndarray,
    seat: int,
    oya: int,
    kyoku_index: int,
    max_kyoku: int,
    honba: int,
    kyotaku: int,
    left_tiles: int,
    can_agari: bool,
    is_tsumo_agari: bool,
    trigger_actor: int,
    agari_pts_total: int,
    hand34: np.ndarray,
    meld34: np.ndarray,
    dora_factor34: np.ndarray,
    base_aka_count: int,
    is_closed: bool,
    round_wind_idx: int,
    seat_wind_idx: int,
    can_discard: bool,
    legal_disc34: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sc = np.ascontiguousarray(scores4, dtype=np.int32)
    h34 = np.ascontiguousarray(hand34, dtype=np.int32)
    m34 = np.ascontiguousarray(meld34, dtype=np.int32)
    df34 = np.ascontiguousarray(dora_factor34, dtype=np.int32)
    ld34 = np.ascontiguousarray(legal_disc34, dtype=np.int32)
    eg_global = np.empty(48, dtype=np.float32)
    eg_tile = np.empty((8, 34), dtype=np.float32)

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    _LIB.compute_endgame_and_discard_feats(
        sc.ctypes.data_as(c_i32_p),
        int(seat), int(oya), int(kyoku_index), int(max_kyoku), int(honba), int(kyotaku), int(left_tiles),
        1 if can_agari else 0, 1 if is_tsumo_agari else 0, int(trigger_actor), int(agari_pts_total),
        h34.ctypes.data_as(c_i32_p), m34.ctypes.data_as(c_i32_p), df34.ctypes.data_as(c_i32_p),
        int(base_aka_count), 1 if is_closed else 0, int(round_wind_idx), int(seat_wind_idx),
        1 if can_discard else 0,
        ld34.ctypes.data_as(c_i32_p),
        eg_global.ctypes.data_as(c_f32_p),
        eg_tile.ctypes.data_as(c_f32_p),
    )
    return eg_global, eg_tile


def compute_yakuman_probe(
    hand34: np.ndarray,
    meld34: np.ndarray,
    visible34: np.ndarray,
    dora_factor34: np.ndarray,
    num_melds: int,
    is_closed: bool,
    base_aka_dora: int,
    can_discard: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ym_global (16,), ym_tile (4, 34))` strictly S3-equivariant Yakuman probe."""
    h = np.ascontiguousarray(hand34, dtype=np.int32)
    m = np.ascontiguousarray(meld34, dtype=np.int32)
    v = np.ascontiguousarray(visible34, dtype=np.int32)
    df = np.ascontiguousarray(dora_factor34, dtype=np.int32)
    ym_g = np.empty(16, dtype=np.float32)
    ym_t = np.empty((4, 34), dtype=np.float32)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    _LIB.compute_yakuman_probe(
        h.ctypes.data_as(c_i32_p),
        m.ctypes.data_as(c_i32_p),
        v.ctypes.data_as(c_i32_p),
        df.ctypes.data_as(c_i32_p),
        int(num_melds),
        1 if is_closed else 0,
        int(base_aka_dora),
        1 if can_discard else 0,
        ym_g.ctypes.data_as(c_f32_p),
        ym_t.ctypes.data_as(c_f32_p),
    )
    return ym_g, ym_t
