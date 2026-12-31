"""Online Opponent Profiling Features (Strictly S3 Suit-Permutation Invariant).

Tracks Bayesian-smoothed per-Hanchan behavioral statistics for all 3 relative opponents
(shimocha, toimen, kamicha) using zero suit-specific indices, guaranteeing exact S3 invariance
(max error == 0.0 < 1e-6) under all 6 permutations of {Man, Pin, Sou}.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

OPP_PROFILE_DIM = 36  # 3 opponents x 10 behavioral/pressure scalars + 6 self/table scalars


def encode_opponent_profile(env, seat: int) -> np.ndarray:
    """Return `(36,)` float32 strictly S3-invariant online opponent profile for `seat`."""
    out = np.zeros(OPP_PROFILE_DIM, dtype=np.float32)
    stats = getattr(env, "hanchan_stats", None)
    ranks = env.final_ranks()
    my_score = float(env.players[seat].score)
    my_rank = int(ranks[seat])

    idx = 0
    any_urgent = 0.0
    for k in (1, 2, 3):
        opp_s = (seat + k) % 4
        opp = env.players[opp_s]
        if opp.riichi_accepted or len(opp.melds) >= 2:
            any_urgent = 1.0

        if stats is not None:
            st = stats[opp_s]
            hp = float(st["hands_played"])
            # Bayesian-smoothed behavioral rates (safe at East-1 step 0 with zero div-by-zero noise)
            furo_rate = (float(st["open_call_hands"]) + 0.90) / (hp + 3.0)
            avg_call_turn = (float(st["call_turn_sum"]) + 9.0 * 1.5) / ((float(st["call_events"]) + 1.5) * 18.0)
            riichi_rate = (float(st["riichi_hands"]) + 0.60) / (hp + 3.0)
            push_rate = (float(st["threat_non_genbutsu"]) + 1.50) / (float(st["threat_discards"]) + 3.0)
            high_val_rate = min(1.0, (float(st["high_value_signals"]) + 0.25) / (hp + 2.0))
            evidence = min(1.0, hp / 6.0)
        else:
            furo_rate = 0.30
            avg_call_turn = 0.50
            riichi_rate = 0.20
            push_rate = 0.50
            high_val_rate = 0.125
            evidence = 0.0

        out[idx + 0] = float(np.clip(furo_rate, 0.0, 1.0))
        out[idx + 1] = float(np.clip(avg_call_turn, 0.0, 1.0))
        out[idx + 2] = float(np.clip(riichi_rate, 0.0, 1.0))
        out[idx + 3] = float(np.clip(push_rate, 0.0, 1.0))
        out[idx + 4] = float(np.clip(high_val_rate, 0.0, 1.0))
        out[idx + 5] = float(min(4, len(opp.melds)) / 4.0)
        out[idx + 6] = 1.0 if opp.riichi_accepted else 0.0
        out[idx + 7] = float(np.clip((float(opp.score) - my_score) / 25000.0, -1.5, 1.5))
        out[idx + 8] = float(ranks[opp_s]) / 3.0
        out[idx + 9] = float(evidence)
        idx += 10

    # 6 self / table pressure scalars (all strictly S3-invariant)
    sorted_scores = sorted([float(pl.score) for pl in env.players], reverse=True)
    gap_above = (sorted_scores[my_rank - 1] - my_score) / 20000.0 if my_rank > 0 else 0.0
    gap_below = (my_score - sorted_scores[my_rank + 1]) / 20000.0 if my_rank < 3 else 0.0

    out[30] = float(my_rank) / 3.0
    out[31] = float(np.clip((my_score - 25000.0) / 25000.0, -1.5, 1.5))
    out[32] = float(min(env.kyoku_index, max(1, env.max_kyoku)) / max(1, env.max_kyoku))
    out[33] = float(np.clip(gap_above, 0.0, 2.0))
    out[34] = float(np.clip(gap_below, 0.0, 2.0))
    out[35] = any_urgent
    return out
