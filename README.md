---
license: mit
library_name: pytorch
tags:
  - reinforcement-learning
  - riichi-mahjong
  - mahjong
  - game-ai
  - transformer
  - equivariant
  - pytorch
---

# mahjong-inhuman

**Algebraic Relational Transformer (ART)**, $S_3$-equivariant online opponent profiling, bounded-regret quality-diversity policies, and a self-contained C++ `-O3` Riichi Mahjong RL environment (Mortal-v4 46-action space compatible).

> Companion regional Mahjong rule encyclopedia & normalized rule cards: **[`Whning0513/mahjong-rules`](https://github.com/Whning0513/mahjong-rules)**.

## Key Components

- **Pure-CPU `InhumanEngine` SDK (`inhuman/api.py`)** with 4 calibrated presets:
  - `"optimal"` — Auto-calibrated Pareto-optimal Inhuman v0.2 (`tau_cap=0.16`, balanced Avoid-4 / Top-1)
  - `"qd_diverse"` (alias `"stealth_diverse"`) — Higher-diversity bounded-regret quality-diversity policy
  - `"core_argmax"` — Deterministic `Inhuman-v0.2-Core` (online opponent profiling + orthogonal RL)
  - `"top1_yakuman"` — Inhuman v0.3 Top-1 Chaser + Conditional Yakuman Hunter (`InhumanV03Net`)
- **Algebraic Relational Transformer (`models/art_net.py`, `models/algebraic_rel.py`)**:
  - Strictly $S_3$ suit-permutation equivariant `(128, 34)` observation encoder and `(64, 16)` dual-axis event stream encoder
  - Static `34×34` algebraic relation attention bias (`B_alg`) + C51 distributional rank-utility critic + deal-in risk & opponent belief probes
- **Fast C++17 `-O3` Core (`env/fast_mahjong.cpp`, `env/riichi_env.py`)**:
  - Exact shanten, waits, agari, and discard-ukeire core + full 4-player Riichi Mahjong Hanchan/East environment (136 tiles, 3 akadora, chi/pon/kan/riichi/ron/tsumo/furiten, 46-action Mortal-v4 space)
- **Cross-Architecture Non-Equilibrium Opponent Pool (`inhuman/neural_archetypes.py`)**:
  - 6 high-dan archetypes (`Yaku-Heavy`, `Zenmen-Aggro`, `Furo-Rush`, `Over-Tight`, `Dama-Trapper`, `Noisy-Balanced`) to evaluate robustness beyond homogeneous self-play

## Quick Start

```bash
pip install -e .
```

```python
from env.riichi_env import RiichiMahjongEnv
from inhuman.api import InhumanEngine

# Automatically downloads weights from GitHub Releases (or Hugging Face if available)
engine = InhumanEngine.from_pretrained(preset="optimal", num_threads=1)
env = RiichiMahjongEnv(seed=42)
env.reset()
seat = env.current_player
action_id, meta = engine.decide(env, seat)
print("Chosen action:", action_id, meta)
```

## Released Checkpoints (`v0.3.0`)

Pretrained PyTorch weights (~15–16 MB each) are attached to the **[`v0.3.0` GitHub Release](https://github.com/Whning0513/mahjong-inhuman/releases/tag/v0.3.0)** (and packaged for Hugging Face `whning0513/mahjong-inhuman`):

| Checkpoint | Size | Description |
| :--- | ---: | :--- |
| `inhuman_v02_core_best.pt` | 15.0 MB | Inhuman v0.2 Core policy (online $S_3$-invariant opponent profiling + orthogonal RL) |
| `inhuman_v02_top1_best.pt` | 15.0 MB | Inhuman v0.2 Top-1 specialist head |
| `inhuman_v03_top1_yakuman_best.pt` | 15.3 MB | Inhuman v0.3 Top-1 + Conditional Yakuman Hunter (`InhumanV03Net`) |
| `v4_dagger.pt` | 14.3 MB | ART V4 DAgger policy |
| `v4_rl_avoid4_best.pt` | 14.3 MB | ART V4 RL Avoid-4 policy |

## Benchmark Highlights

Raw JSON outputs are stored in [`benchmarks/results/`](benchmarks/results/).

**V4 Arena — 800 Paired Games vs 3× Mortal-v4** (`v4_final_summary.json`):

| Policy | Games | Avg Rank (vs 3× Mortal) | Mixed 400g Avg Rank |
| :--- | ---: | ---: | ---: |
| `V4-DAgger` | 800 | **2.5187** (95% CI `[2.4587, 2.5788]`) | 2.1925 |
| `V4-RL-Avoid4` | 800 | 2.5450 | **2.1650** |
| Reference `Mortal-v4` | 400 | — | 2.1125 |

**Inhuman v0.2 Blind Cross-Architecture Table — 400 Games (`blind_960k`)** (`inhuman_v02_summary.json`):

| Policy | Games | Avg Rank |
| :--- | ---: | ---: |
| `Ref: Mortal-v4 (argmax)` | 400 | 2.3600 |
| **`Inhuman-v0.2 (Optimal)`** | 400 | **2.4425** |
| `Inhuman-v0.2-Core (argmax)` | 400 | 2.4450 |
| `Inhuman-v0.1 (Divergent)` | 400 | 2.4675 |
| `Inhuman-v0.2 (Stealth-Diverse)` | 400 | 2.5300 |
| `V5-Avoid4 + Naive-Boltzmann (T=1.45)` | 400 | 2.5600 |

> Note: Third-party Mortal reference weights (`mortal_582500.pth`) are **not** redistributed in this repository.

## License

Released under the [MIT License](LICENSE).
