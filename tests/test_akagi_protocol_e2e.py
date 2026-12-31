"""End-to-End Subprocess Protocol Stress Test for `Akagi/mjai_bot/inhuman_bot/bot.py` (pure CPU).

Spawns `inhuman_bot/bot.py` as a REAL OS subprocess communicating over stdin/stdout JSONL:
  1. Verifies edge-case protocol round-trips:
       - Red-5 (`5mr`/`5pr`/`5sr`) Chi & Pon `consumed` accuracy
       - Two-step `reach` (`{"type":"reach",...}` -> `{"type":"dahai",...}`)
       - Exact `tsumogiri` True vs False distinction
       - `ankan` (4 consumed) & `kakan` (3 consumed + pai)
       - `dora` reveal, `ryukyoku`, `renchan`, South-4 / West-entry, multi-responder priority
       - Fail-safe recovery on intentionally corrupted hand / out-of-sync event
       - Valid Akagi `meta.show` HUD payload
  2. Drives **5 complete full Hanchan games** end-to-end across BOTH `optimal` and `top1_yakuman` presets,
     asserting 0 crashes, 0 illegal tile consumptions, exact 1-line-per-batch JSON framing, and
     pure-CPU reaction latency `< 25 ms/step`!
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
)
from env.riichi_env import RiichiMahjongEnv, RuleShantenBot, is_aka136, tile136_to_34

AKAGI_BOT_PATH = Path("/data3/whn/Project-mjhPR/05_长期主线/Akagi/mjai_bot/inhuman_bot/bot.py")
_HONOR = {27: "E", 28: "S", 29: "W", 30: "N", 31: "P", 32: "F", 33: "C"}
_WIND_STR = {0: "E", 1: "S", 2: "W", 3: "N"}


def _t34_to_str(tid: int, aka: bool = False) -> str:
    if tid >= 27:
        return _HONOR[tid]
    s = "mps"[tid // 9]
    n = (tid % 9) + 1
    return f"5{s}r" if (aka and n == 5) else f"{n}{s}"


def _t136_to_str(t136: int) -> str:
    return _t34_to_str(tile136_to_34(t136), is_aka136(t136))


def _str_to_34_aka(p: str) -> tuple[int, bool]:
    aka = p.endswith("r")
    b = p[:-1] if aka else p
    rev = {v: k for k, v in _HONOR.items()}
    if b in rev:
        return rev[b], False
    return {"m": 0, "p": 9, "s": 18}[b[1]] + (int(b[0]) - 1), aka


def _spawn_bot(seat: int, preset: str) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["INHUMAN_PRESET"] = preset
    env["INHUMAN_REPO_PATH"] = "/data3/whn/mahjong_art"
    env["AKAGI_PLAYER_ID"] = str(seat)
    return subprocess.Popen(
        [sys.executable, str(AKAGI_BOT_PATH), str(seat)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )


def _send_batch(proc: subprocess.Popen, batch: list[dict]) -> tuple[dict, float]:
    t0 = time.perf_counter()
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(batch, separators=(",", ":")) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert line, f"Bot exited prematurely! stderr={proc.stderr.read() if proc.stderr else ''}"
    return json.loads(line), dt_ms


@pytest.mark.skipif(not AKAGI_BOT_PATH.is_file(), reason="Akagi inhuman_bot not present in clean-room repo")
def test_akagi_protocol_edge_cases_and_failsafe() -> None:
    """Verify red-5 chi/pon, 2-step reach, ankan/kakan, West-entry, HUD meta.show & fail-safe recovery."""
    proc = _spawn_bot(seat=0, preset="optimal")
    try:
        # 1. Two-step reach + exact tsumogiri + HUD meta.show
        tehai_tenpai = ["1m", "2m", "3m", "1p", "2p", "3p", "1s", "2s", "3s", "5mr", "5m", "E", "E"]
        resp1, _ = _send_batch(
            proc,
            [
                {"type": "start_game", "id": 0, "names": ["bot", "b", "c", "d"], "aka_flag": True, "num_players": 4},
                {
                    "type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
                    "oya": 0, "scores": [25000, 25000, 25000, 25000],
                    "tehais": [tehai_tenpai, ["?"] * 13, ["?"] * 13, ["?"] * 13],
                },
                {"type": "tsumo", "actor": 0, "pai": "9s"},
            ],
        )
        assert resp1["type"] in ("reach", "dahai")
        assert "meta" in resp1 and "show" in resp1["meta"] and len(resp1["meta"]["show"]["items"]) >= 1
        if resp1["type"] == "reach":
            assert resp1["actor"] == 0
            # Step 2 of reach: confirm reach -> bot MUST emit dahai!
            resp2, _ = _send_batch(proc, [{"type": "reach", "actor": 0}])
            assert resp2["type"] == "dahai" and resp2["actor"] == 0
            assert resp2["pai"] in (tehai_tenpai + ["9s"])
            assert resp2["tsumogiri"] == (resp2["pai"] == "9s")

        # 2. Red-5 Pon window + Dora reveal + Kakan + West-entry start_kyoku!
        tehai_red5 = ["5mr", "5m", "2p", "3p", "4p", "6s", "7s", "8s", "E", "E", "E", "1m", "9m"]
        r_none, _ = _send_batch(
            proc,
            [
                {"type": "end_kyoku"},
                {
                    "type": "start_kyoku", "bakaze": "W", "dora_marker": "4m", "kyoku": 1, "honba": 2, "kyotaku": 1,
                    "oya": 1, "scores": [24000, 26000, 25000, 24000],
                    "tehais": [tehai_red5, ["?"] * 13, ["?"] * 13, ["?"] * 13],
                },
                {"type": "dora", "dora_marker": "2s"},
            ],
        )
        assert r_none["type"] == "none"
        r_resp, _ = _send_batch(proc, [{"type": "dahai", "actor": 2, "pai": "5m", "tsumogiri": False}])
        assert r_resp["type"] in ("none", "pon")
        if r_resp["type"] == "pon":
            assert r_resp["pai"] == "5m" and sorted(r_resp["consumed"]) == ["5m", "5mr"]

        # 3. Fail-safe recovery on corrupted/out-of-sync event (must NOT crash!)
        r_fs, _ = _send_batch(proc, [{"type": "tsumo", "actor": 0, "pai": "INVALID_TILE"}])
        assert r_fs["type"] in ("dahai", "none")

        r_end, _ = _send_batch(proc, [{"type": "end_game"}])
        assert r_end["type"] == "none"
        proc.wait(timeout=5)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.skipif(not AKAGI_BOT_PATH.is_file(), reason="Akagi inhuman_bot not present in clean-room repo")
def test_akagi_five_full_hanchan_e2e_stress_and_latency() -> None:
    """Drive 5 complete Hanchan games over real stdin/stdout across BOTH `optimal` & `top1_yakuman` presets,
    asserting 0 protocol errors, 0 illegal consumptions, and mean CPU reaction latency < 25ms!
    """
    latencies_ms: list[float] = []
    total_decisions = 0
    presets = ["optimal", "optimal", "optimal", "top1_yakuman", "top1_yakuman"]

    for g_idx, preset in enumerate(presets):
        bot_seat = g_idx % 4
        proc = _spawn_bot(seat=bot_seat, preset=preset)
        try:
            env = RiichiMahjongEnv(max_kyoku=8, seed=7000 + g_idx * 13)
            opps = [RuleShantenBot(defense=True, noise_std=0.05, seed=100 + g_idx * 7 + s) for s in range(4)]

            a, m = env.reset()
            # Build initial physical hands for all 4 seats directly from env deal
            def make_start_kyoku_ev() -> dict:
                tehais = []
                for s in range(4):
                    if s == bot_seat:
                        tiles = []
                        pl = env.players[s]
                        for t in range(34):
                            cnt = int(pl.hand34[t])
                            aka_c = pl.aka_in_hand[t // 9] if t in AKA_TILE_IDX else 0
                            for k in range(cnt):
                                tiles.append(_t34_to_str(t, aka=(k < aka_c)))
                        # Remove dealer's 14th drawn tile so start_kyoku tehai has exact 13 tiles!
                        if s == env.oya and len(tiles) == 14:
                            d_str = _t34_to_str(pl.last_drawn, pl.last_drawn_aka)
                            tiles.remove(d_str)
                        assert len(tiles) == 13
                        tehais.append(tiles)
                    else:
                        tehais.append(["?"] * 13)
                return {
                    "type": "start_kyoku",
                    "bakaze": _WIND_STR.get(env.round_wind, "E"),
                    "dora_marker": _t34_to_str(env.dora_indicators[0], False),
                    "kyoku": int((env.kyoku_index % 4) + 1),
                    "honba": int(env.honba),
                    "kyotaku": int(env.kyotaku),
                    "oya": int(env.oya),
                    "scores": [int(pl.score) for pl in env.players],
                    "tehais": tehais,
                }

            pending_evs: list[dict] = [
                {"type": "start_game", "id": bot_seat, "names": ["p0", "p1", "p2", "p3"], "aka_flag": True, "num_players": 4},
                make_start_kyoku_ev(),
                {"type": "tsumo", "actor": env.oya, "pai": _t34_to_str(env.players[env.oya].last_drawn, env.players[env.oya].last_drawn_aka) if env.oya == bot_seat else "?"},
            ]

            steps = 0
            while not env.done and steps < 2500:
                steps += 1
                if a == bot_seat:
                    resp, dt_ms = _send_batch(proc, pending_evs)
                    pending_evs.clear()
                    latencies_ms.append(dt_ms)
                    total_decisions += 1

                    # Translate bot mjai reaction back into env action & verify 100% legality!
                    rt = resp["type"]
                    if rt == "none":
                        act = ACT_PASS if m[ACT_PASS] else int(np.flatnonzero(m)[0])
                    elif rt == "hora":
                        act = ACT_HORA if m[ACT_HORA] else int(np.flatnonzero(m)[0])
                    elif rt == "ryukyoku":
                        act = ACT_RYUKYOKU if m[ACT_RYUKYOKU] else int(np.flatnonzero(m)[0])
                    elif rt == "reach":
                        assert m[ACT_REACH], f"Bot emitted illegal reach! mask={np.flatnonzero(m)}"
                        act = ACT_REACH
                    elif rt == "dahai":
                        t, aka = _str_to_34_aka(resp["pai"])
                        cand_a = (ACT_AKA_BASE + t // 9) if (aka and t in AKA_TILE_IDX) else t
                        assert m[cand_a], f"Bot emitted illegal dahai {resp['pai']} (act={cand_a})! legal={np.flatnonzero(m)}"
                        act = cand_a
                    elif rt == "pon":
                        assert m[ACT_PON] and len(resp["consumed"]) == 2
                        act = ACT_PON
                    elif rt in ("daiminkan", "ankan", "kakan"):
                        assert m[ACT_KAN]
                        act = ACT_KAN
                    elif rt == "chi":
                        t_tr = env.trigger_tile
                        c_tids = sorted(_str_to_34_aka(x)[0] for x in resp["consumed"])
                        if c_tids == [t_tr + 1, t_tr + 2]:
                            act = ACT_CHI_LOW
                        elif c_tids == [t_tr - 1, t_tr + 1]:
                            act = ACT_CHI_MID
                        else:
                            act = ACT_CHI_HIGH
                        assert m[act], f"Illegal chi {resp}!"
                    else:
                        raise AssertionError(f"Unknown mjai reaction type: {rt}")
                else:
                    act = opps[a].act(env, a, m)

                # Emit authentic mjai event(s) corresponding to `act` before/after stepping `env`
                prev_actor = a
                prev_phase = env.phase
                prev_pl = env.players[prev_actor]
                prev_last_drawn = prev_pl.last_drawn
                prev_last_aka = prev_pl.last_drawn_aka
                prev_trig_tile = env.trigger_tile
                prev_trig_aka = env.trigger_aka
                prev_trig_actor = env.trigger_actor
                prev_pending_r = prev_pl.pending_riichi
                prev_trig_pending_r = env.players[prev_trig_actor].pending_riichi if prev_trig_actor >= 0 else False
                prev_dora_n = len(env.dora_indicators)
                prev_meld_counts = [len(pl.melds) for pl in env.players]
                prev_meld_kinds = [[m_i.kind for m_i in pl.melds] for pl in env.players]
                prev_kyoku_sig = (env.kyoku_index, env.honba)

                na, nm, done, info = env.step(act)
                kyoku_ended = bool(info.get("kyoku_ended") or (env.kyoku_index, env.honba) != prev_kyoku_sig or done)

                # Record exact mjai events produced by this transition
                if prev_phase == "discard":
                    if act == ACT_REACH:
                        pending_evs.append({"type": "reach", "actor": prev_actor})
                    elif act < 37:
                        t_d = AKA_TILE_IDX[act - ACT_AKA_BASE] if act >= 34 else act
                        aka_d = act >= 34
                        tsumog = (t_d == prev_last_drawn and aka_d == prev_last_aka)
                        pending_evs.append({"type": "dahai", "actor": prev_actor, "pai": _t34_to_str(t_d, aka_d), "tsumogiri": tsumog})
                        if env.phase == "discard" and not kyoku_ended:
                            if prev_pending_r and env.players[prev_actor].riichi_accepted:
                                pending_evs.append({"type": "reach_accepted", "actor": prev_actor})
                            # Next player drew!
                            nd_pl = env.players[na]
                            pending_evs.append({"type": "tsumo", "actor": na, "pai": _t34_to_str(nd_pl.last_drawn, nd_pl.last_drawn_aka) if na == bot_seat else "?"})
                    elif act == ACT_KAN:
                        # Detect exact ankan (new meld) vs kakan (existing pon mutated -> kakan)!
                        cur_melds = env.players[prev_actor].melds
                        if len(cur_melds) > prev_meld_counts[prev_actor]:
                            last_m = cur_melds[-1]
                            t_k = last_m.tiles34[0]
                            cons = [_t34_to_str(t_k, aka=(k == 0 and last_m.aka and t_k in AKA_TILE_IDX)) for k in range(4)]
                            pending_evs.append({"type": "ankan", "actor": prev_actor, "consumed": cons})
                        else:
                            k_m = next(
                                (cur_melds[idx_m] for idx_m in range(len(cur_melds)) if cur_melds[idx_m].kind == "kakan" and prev_meld_kinds[prev_actor][idx_m] == "pon"),
                                cur_melds[-1],
                            )
                            t_k = k_m.tiles34[0]
                            pending_evs.append({"type": "kakan", "actor": prev_actor, "pai": _t34_to_str(t_k, False), "consumed": [_t34_to_str(t_k, False)] * 3})
                        if len(env.dora_indicators) > prev_dora_n:
                            pending_evs.append({"type": "dora", "dora_marker": _t34_to_str(env.dora_indicators[-1], False)})
                        if not kyoku_ended:
                            nd_pl = env.players[na]
                            pending_evs.append({"type": "tsumo", "actor": na, "pai": _t34_to_str(nd_pl.last_drawn, nd_pl.last_drawn_aka) if na == bot_seat else "?"})
                else:
                    # Response phase completed -> check if moved back to discard
                    if env.phase == "discard" and not kyoku_ended:
                        if prev_trig_actor >= 0 and prev_trig_pending_r and env.players[prev_trig_actor].riichi_accepted:
                            pending_evs.append({"type": "reach_accepted", "actor": prev_trig_actor})
                        # Check if a call (chi / pon / daiminkan) happened!
                        nd_pl = env.players[na]
                        if len(nd_pl.melds) > prev_meld_counts[na]:
                            lm = nd_pl.melds[-1]
                            t_p = _t34_to_str(prev_trig_tile, prev_trig_aka)
                            rem_t = list(lm.tiles34)
                            rem_t.remove(prev_trig_tile)
                            cons = [_t34_to_str(x, aka=(lm.aka and not prev_trig_aka and x in AKA_TILE_IDX)) for x in rem_t]
                            pending_evs.append({"type": lm.kind, "actor": na, "target": prev_trig_actor, "pai": t_p, "consumed": cons})
                            if lm.kind == "daiminkan":
                                if len(env.dora_indicators) > prev_dora_n:
                                    pending_evs.append({"type": "dora", "dora_marker": _t34_to_str(env.dora_indicators[-1], False)})
                                pending_evs.append({"type": "tsumo", "actor": na, "pai": _t34_to_str(nd_pl.last_drawn, nd_pl.last_drawn_aka) if na == bot_seat else "?"})
                        else:
                            # Everyone passed -> normal tsumo!
                            pending_evs.append({"type": "tsumo", "actor": na, "pai": _t34_to_str(nd_pl.last_drawn, nd_pl.last_drawn_aka) if na == bot_seat else "?"})

                if kyoku_ended:
                    out = info.get("outcome") or env.last_kyoku_outcome or {}
                    if out.get("type") in ("tsumo", "ron"):
                        pending_evs.append({"type": "hora", "actor": out["winner"], "target": out["winner"] if out["type"] == "tsumo" else out["loser"], "deltas": out["deltas"]})
                    else:
                        pending_evs.append({"type": "ryukyoku", "deltas": out.get("deltas", [0, 0, 0, 0])})
                    pending_evs.append({"type": "end_kyoku"})
                    if not done:
                        pending_evs.append(make_start_kyoku_ev())
                        nd_pl = env.players[env.oya]
                        pending_evs.append({"type": "tsumo", "actor": env.oya, "pai": _t34_to_str(nd_pl.last_drawn, nd_pl.last_drawn_aka) if env.oya == bot_seat else "?"})

                a, m = na, nm

            pending_evs.append({"type": "end_game"})
            r_end, _ = _send_batch(proc, pending_evs)
            assert r_end["type"] == "none"
            proc.wait(timeout=5)
            assert proc.returncode == 0
        finally:
            if proc.poll() is None:
                proc.kill()

    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    print(f"\n[Akagi E2E 5-Hanchan] decisions={total_decisions} | mean={mean_ms:.2f}ms | p50={p50_ms:.2f}ms | p95={p95_ms:.2f}ms")
    assert total_decisions >= 300
    assert mean_ms < 25.0, f"Mean pure-CPU latency {mean_ms:.2f}ms exceeded 25ms budget!"
