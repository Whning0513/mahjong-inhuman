"""End-to-end Akagi mjai_bot/art_v5_bot subprocess protocol & latency smoke test (pure CPU)."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import subprocess
import sys
import time
from pathlib import Path

BOT_PY = Path("/data3/whn/Project-mjhPR/05_长期主线/Akagi/mjai_bot/art_v5_bot/bot.py")


def _run_mjai_session(mode_env: str) -> list[dict]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["MODE"] = mode_env

    batches = [
        [{"type": "start_game", "id": 0, "names": ["ART", "M1", "M2", "M3"], "num_players": 4, "aka_flag": True}],
        [
            {
                "type": "start_kyoku",
                "bakaze": "S",
                "kyoku": 4,
                "honba": 0,
                "kyotaku": 1,
                "oya": 3,
                "dora_marker": "1m",
                "scores": [21000, 23500, 29000, 26500],
                "tehais": [
                    ["2m", "3m", "4m", "5mr", "6m", "2p", "3p", "4p", "6p", "6p", "3s", "4s", "W"],
                    ["?"] * 13,
                    ["?"] * 13,
                    ["?"] * 13,
                ],
            },
            {"type": "tsumo", "actor": 0, "pai": "5s"},
        ],
        [
            {"type": "dahai", "actor": 0, "pai": "W", "tsumogiri": False},
            {"type": "tsumo", "actor": 1, "pai": "?"},
            {"type": "reach", "actor": 1},
            {"type": "dahai", "actor": 1, "pai": "6p", "tsumogiri": False},
        ],
        [
            {"type": "reach_accepted", "actor": 1},
            {"type": "tsumo", "actor": 2, "pai": "?"},
            {"type": "dahai", "actor": 2, "pai": "9s", "tsumogiri": True},
            {"type": "tsumo", "actor": 3, "pai": "?"},
            {"type": "dahai", "actor": 3, "pai": "E", "tsumogiri": False},
            {"type": "tsumo", "actor": 0, "pai": "7m"},
        ],
        [{"type": "end_kyoku"}, {"type": "end_game"}],
    ]

    proc = subprocess.Popen(
        [sys.executable, str(BOT_PY), "0"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    replies = []
    latencies = []
    try:
        assert proc.stdin is not None and proc.stdout is not None
        for b in batches:
            t0 = time.perf_counter()
            proc.stdin.write(json.dumps(b) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert line, f"Bot died early! stderr={proc.stderr.read() if proc.stderr else ''}"
            resp = json.loads(line)
            replies.append(resp)
            if resp.get("type") != "none":
                latencies.append(dt_ms)
        rc = proc.wait(timeout=10)
        assert rc == 0, f"Non-zero exit {rc}: {proc.stderr.read() if proc.stderr else ''}"
    finally:
        if proc.poll() is None:
            proc.kill()
    print(f"[Akagi Bot MODE={mode_env}] replies={len(replies)}, decision_latencies_ms={[round(x,1) for x in latencies]}")
    return replies


def test_akagi_art_v5_bot_all_three_modes() -> None:
    for mode in ("avoid4", "top1", "blend:0.5"):
        replies = _run_mjai_session(mode)
        assert len(replies) == 5
        assert replies[0]["type"] == "none"
        # Batch 1: own tsumo -> must emit dahai or reach with rich HUD meta!
        r1 = replies[1]
        assert r1["type"] in ("dahai", "reach", "hora", "ankan", "kakan")
        meta = r1["meta"]
        assert meta["bot"] == "ART-V5"
        assert len(meta["rank_probs"]) == 4
        assert abs(sum(meta["rank_probs"]) - 1.0) < 1e-2
        assert len(meta["candidates"]) >= 1
        assert "show" in meta and len(meta["show"]["items"]) >= 1
        assert meta["latency_ms"] < 500.0
        # Batch 2: opp dahai 6p (we hold 6p6p -> pon or none)
        assert replies[2]["type"] in ("pon", "none")
        # Batch 3: own tsumo 7m -> dahai/reach/hora
        assert replies[3]["type"] in ("dahai", "reach", "hora")
        # Batch 4: end_game -> none and clean exit
        assert replies[4]["type"] == "none"


if __name__ == "__main__":
    test_akagi_art_v5_bot_all_three_modes()
