"""Inhuman v0.2 / v0.3 High-Level Inference SDK (`InhumanEngine`).

Clean, single-file out-of-the-box pure-CPU inference interface:
    engine = InhumanEngine(preset="optimal", num_threads=1)
    action_id, decision_meta = engine.decide(env, seat, legal_mask)

Supported presets:
  - `"optimal"`         : Auto-calibrated Pareto-optimal Inhuman v0.2 (tau_cap=0.16, balanced Avoid-4 / Top-1)
  - `"qd_diverse"`      : Higher-diversity Bounded-Regret Quality-Diversity preset (alias: `"stealth_diverse"`)
  - `"core_argmax"`     : Deterministic `Inhuman-v0.2-Core` (online opponent profiling + orthogonal RL)
  - `"top1_yakuman"`    : Inhuman v0.3 Top-1 Chaser + Conditional Yakuman Hunter (`InhumanV03Net`)

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
from typing import Any
import urllib.request
import numpy as np
import torch

from env.riichi_env import RiichiMahjongEnv
from inhuman.v02_policy import InhumanV02Config, InhumanV02Policy
from inhuman.v03_policy import InhumanV03Config, InhumanV03YakumanPolicy

DEFAULT_HF_REPO_ID = "whning0513/mahjong-inhuman"
DEFAULT_GITHUB_RELEASE_BASE = "https://github.com/Whning0513/mahjong-inhuman/releases/download/v0.3.0"
PRESET_WEIGHT_FILES: dict[str, tuple[str, ...]] = {
    "optimal": ("inhuman_v02_core_best.pt", "inhuman_v02_top1_best.pt"),
    "qd_diverse": ("inhuman_v02_core_best.pt", "inhuman_v02_top1_best.pt"),
    "stealth_diverse": ("inhuman_v02_core_best.pt", "inhuman_v02_top1_best.pt"),
    "core_argmax": ("inhuman_v02_core_best.pt",),
    "top1_yakuman": ("inhuman_v03_top1_yakuman_best.pt",),
}


def download_weights(
    preset: str = "optimal",
    cache_dir: str | Path | None = None,
    source: str = "auto",
    hf_repo_id: str = DEFAULT_HF_REPO_ID,
) -> dict[str, str]:
    """Download checkpoint files required for `preset` from Hugging Face or GitHub Releases."""
    if preset not in PRESET_WEIGHT_FILES:
        raise ValueError(f"Unknown preset '{preset}'. Expected one of {tuple(PRESET_WEIGHT_FILES)}.")
    dest = Path(cache_dir).expanduser() if cache_dir else Path.home() / ".cache" / "mahjong-inhuman"
    dest.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for fname in PRESET_WEIGHT_FILES[preset]:
        target = dest / fname
        if not (target.exists() and target.stat().st_size > 0):
            downloaded = False
            if source in ("auto", "hf"):
                try:
                    from huggingface_hub import hf_hub_download

                    cached = hf_hub_download(repo_id=hf_repo_id, filename=fname, local_dir=str(dest))
                    if Path(cached).exists():
                        target = Path(cached)
                        downloaded = True
                except Exception:
                    if source == "hf":
                        raise
            if not downloaded:
                url = f"{DEFAULT_GITHUB_RELEASE_BASE}/{fname}"
                urllib.request.urlretrieve(url, target)
        paths[fname] = str(target)
    return paths


class InhumanEngine:
    """Out-of-the-box pure-CPU inference SDK for Inhuman v0.2 / v0.3."""

    VALID_PRESETS = ("optimal", "qd_diverse", "stealth_diverse", "core_argmax", "top1_yakuman")

    def __init__(
        self,
        preset: str = "optimal",
        num_threads: int = 1,
        seed: int = 20261230,
        core_ckpt: str | None = None,
        top1_ckpt: str | None = None,
        yakuman_ckpt: str | None = None,
    ) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.setdefault("OMP_NUM_THREADS", str(num_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(num_threads))
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(num_threads))
        torch.set_num_threads(int(max(1, num_threads)))

        if preset not in self.VALID_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Expected one of {self.VALID_PRESETS}.")
        self.preset = "qd_diverse" if preset == "stealth_diverse" else preset

        if self.preset == "top1_yakuman":
            cfg3 = InhumanV03Config(ckpt=yakuman_ckpt or "", seed=seed)
            self.cfg = cfg3
            self.policy = InhumanV03YakumanPolicy(cfg3)
            return

        if self.preset == "optimal":
            cfg = InhumanV02Config.optimal(seed=seed)
        elif self.preset == "qd_diverse":
            cfg = InhumanV02Config.qd_diverse(seed=seed)
        else:
            cfg = InhumanV02Config.core_argmax(seed=seed)

        if core_ckpt is not None:
            cfg.core_ckpt = core_ckpt
        if top1_ckpt is not None:
            cfg.top1_ckpt = top1_ckpt

        self.cfg = cfg
        self.policy = InhumanV02Policy(cfg)

    def reset_episode(self, env_or_id: RiichiMahjongEnv | int) -> None:
        eid = env_or_id if isinstance(env_or_id, int) else id(env_or_id)
        self.policy.reset_episode(eid)

    def decide(
        self,
        env: RiichiMahjongEnv,
        seat: int,
        legal_mask: np.ndarray | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Decide a single legal action and return `(action_id, decision_meta)`."""
        mask = env.legal_action_mask(seat) if legal_mask is None else legal_mask
        return self.policy.select_action(env, seat, mask, return_meta=True)

    def decide_batch(
        self,
        envs: list[RiichiMahjongEnv],
        seats: list[int],
        masks: list[np.ndarray],
    ) -> tuple[list[int], list[dict[str, Any]]]:
        """Batched pure-CPU inference returning `(action_ids, decision_metas)`."""
        return self.policy.select_batch(envs, seats, masks, return_meta=True)

    @classmethod
    def from_pretrained(
        cls,
        preset: str = "optimal",
        cache_dir: str | Path | None = None,
        source: str = "auto",
        hf_repo_id: str = DEFAULT_HF_REPO_ID,
        num_threads: int = 1,
        seed: int = 20261230,
    ) -> "InhumanEngine":
        """Download required checkpoints (Hugging Face or GitHub Releases) and build an `InhumanEngine`."""
        files = download_weights(preset=preset, cache_dir=cache_dir, source=source, hf_repo_id=hf_repo_id)
        return cls(
            preset=preset,
            num_threads=num_threads,
            seed=seed,
            core_ckpt=files.get("inhuman_v02_core_best.pt"),
            top1_ckpt=files.get("inhuman_v02_top1_best.pt"),
            yakuman_ckpt=files.get("inhuman_v03_top1_yakuman_best.pt"),
        )
