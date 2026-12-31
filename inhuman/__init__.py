"""Inhuman v0.1 / v0.2 — Structured Bounded-Regret Riichi Mahjong Policy & Cross-Arch Archetype Suite.

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`). Offline research package inside `mahjong_art`.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from .api import InhumanEngine
from .neural_archetypes import (
    NEURAL_ARCHETYPES,
    V02_ARCHETYPES,
    CrossArchArchetypePool,
    NeuralArchetypeBackbone,
    NeuralArchetypeBot,
    NeuralArchetypePool,
    ResNetArchetypeBackbone,
    sample_test_table_specs,
)
from .opponent_profile import OPP_PROFILE_DIM, encode_opponent_profile
from .v01_policy import (
    InhumanV01Config,
    InhumanV01Policy,
    is_desperate_defense_state,
)
from .v02_model import (
    InhumanV02Net,
    InhumanV02OracleCritic,
    load_inhuman_v02_checkpoint,
    load_inhuman_v02_critic,
)
from .v02_policy import (
    InhumanV02Config,
    InhumanV02Policy,
    is_v02_desperate_defense_state,
)

__all__ = [
    "InhumanEngine",
    "NEURAL_ARCHETYPES",
    "V02_ARCHETYPES",
    "CrossArchArchetypePool",
    "NeuralArchetypeBackbone",
    "ResNetArchetypeBackbone",
    "NeuralArchetypeBot",
    "NeuralArchetypePool",
    "sample_test_table_specs",
    "OPP_PROFILE_DIM",
    "encode_opponent_profile",
    "InhumanV01Config",
    "InhumanV01Policy",
    "is_desperate_defense_state",
    "InhumanV02Net",
    "InhumanV02OracleCritic",
    "load_inhuman_v02_checkpoint",
    "load_inhuman_v02_critic",
    "InhumanV02Config",
    "InhumanV02Policy",
    "is_v02_desperate_defense_state",
]
