"""Self-contained Riichi Mahjong dataset generator, PyTorch Dataset, and .mjson/.mjai adapter."""
from __future__ import annotations

import gzip
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset

from env.obs_encoder import (
    ACTION_DIM,
    C_OBS,
    C_ORACLE,
    EVENT_FEAT_DIM,
    MAX_EVENTS,
)
from env.riichi_env import RANK_UTILITY_UMA, RiichiMahjongEnv, RuleShantenBot


def _generate_games_worker(args: tuple[int, int, int, int, float]) -> dict[str, np.ndarray]:
    start_gid, num_games, max_kyoku, base_seed, noise_std = args
    env = RiichiMahjongEnv(max_kyoku=max_kyoku)

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_list: list[int] = []
    ef_list: list[np.ndarray] = []
    et_list: list[np.ndarray] = []
    em_list: list[np.ndarray] = []
    ora_list: list[np.ndarray] = []
    risk_list: list[np.ndarray] = []
    rpts_list: list[np.ndarray] = []
    oten_list: list[np.ndarray] = []
    ohand_list: list[np.ndarray] = []
    rank_list: list[int] = []
    util_list: list[float] = []
    gid_list: list[int] = []

    for g_offset in range(num_games):
        gid = start_gid + g_offset
        bots = [RuleShantenBot(defense=True, noise_std=noise_std, seed=base_seed + gid * 4 + s) for s in range(4)]
        actor, mask = env.reset(seed=base_seed + gid * 17)
        game_records: list[tuple[int, dict[str, Any], int]] = []

        while not env.done:
            action = bots[actor].act(env, actor, mask)
            # Only record non-trivial decisions (>1 legal action)
            if int(np.sum(mask)) > 1:
                rec = env.get_obs(actor)
                game_records.append((actor, rec, action))
            actor, mask, _done, _info = env.step(action)

        final_ranks = env.final_ranks()
        final_utils = RANK_UTILITY_UMA[final_ranks]

        for seat, rec, action in game_records:
            obs_list.append(rec["obs"].astype(np.float16))
            mask_list.append(rec["legal_mask"].astype(bool))
            act_list.append(action)
            ef_list.append(rec["event_feats"].astype(np.float16))
            et_list.append(rec["event_tiles"].astype(np.uint8))
            em_list.append(rec["event_mask"].astype(bool))
            ora_list.append(rec["oracle_obs"].astype(np.float16))
            risk_list.append(rec["deal_in_risk"].astype(np.float16))
            rpts_list.append(rec["deal_in_pts"].astype(np.float16))
            oten_list.append(rec["opp_tenpai"].astype(np.float16))
            ohand_list.append(rec["opp_hand"].astype(np.float16))
            rank_list.append(int(final_ranks[seat]))
            util_list.append(float(final_utils[seat]))
            gid_list.append(gid)

    return {
        "obs": np.stack(obs_list, axis=0),
        "legal_mask": np.stack(mask_list, axis=0),
        "action": np.asarray(act_list, dtype=np.int64),
        "event_feats": np.stack(ef_list, axis=0),
        "event_tiles": np.stack(et_list, axis=0),
        "event_mask": np.stack(em_list, axis=0),
        "oracle_obs": np.stack(ora_list, axis=0),
        "deal_in_risk": np.stack(risk_list, axis=0),
        "deal_in_pts": np.stack(rpts_list, axis=0),
        "opp_tenpai": np.stack(oten_list, axis=0),
        "opp_hand": np.stack(ohand_list, axis=0),
        "final_rank": np.asarray(rank_list, dtype=np.int64),
        "rank_utility": np.asarray(util_list, dtype=np.float32),
        "game_id": np.asarray(gid_list, dtype=np.int64),
    }


def generate_expert_dataset(
    out_path: str | Path,
    num_games: int = 120,
    max_kyoku: int = 8,
    seed: int = 2026,
    noise_std: float = 0.05,
    num_workers: int = 8,
) -> Path:
    """Generate a packed .npz dataset of full Riichi Mahjong games in parallel."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_workers = max(1, min(num_workers, num_games))
    chunks = []
    per = num_games // num_workers
    rem = num_games % num_workers
    cur = 0
    for w in range(num_workers):
        cnt = per + (1 if w < rem else 0)
        chunks.append((cur, cnt, max_kyoku, seed, noise_std))
        cur += cnt

    if num_workers == 1:
        parts = [_generate_games_worker(chunks[0])]
    else:
        with mp.Pool(processes=num_workers) as pool:
            parts = pool.map(_generate_games_worker, chunks)

    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
    np.savez(out_path, **merged)
    return out_path


class MahjongDecisionDataset(Dataset):
    """In-memory PyTorch Dataset for BC & auxiliary probe training (strict game-ID split)."""

    def __init__(self, npz_path: str | Path, split: str = "train", val_ratio: float = 0.15):
        data = np.load(npz_path)
        gids = data["game_id"]
        unique_gids = np.unique(gids)
        n_val = max(1, int(round(len(unique_gids) * val_ratio)))
        val_gids = set(unique_gids[-n_val:].tolist())

        if split == "val":
            keep = np.isin(gids, list(val_gids))
        elif split == "train":
            keep = ~np.isin(gids, list(val_gids))
        else:
            keep = np.ones(len(gids), dtype=bool)

        idx = np.flatnonzero(keep)
        self.obs = data["obs"][idx]
        self.legal_mask = data["legal_mask"][idx]
        self.action = data["action"][idx]
        self.event_feats = data["event_feats"][idx]
        self.event_tiles = data["event_tiles"][idx]
        self.event_mask = data["event_mask"][idx]
        self.deal_in_risk = data["deal_in_risk"][idx]
        self.deal_in_pts = data["deal_in_pts"][idx]
        self.opp_tenpai = data["opp_tenpai"][idx]
        self.opp_hand = data["opp_hand"][idx]
        self.final_rank = data["final_rank"][idx]
        self.rank_utility = data["rank_utility"][idx]

    def __len__(self) -> int:
        return len(self.action)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "obs": torch.from_numpy(self.obs[i].astype(np.float32)),
            "legal_mask": torch.from_numpy(self.legal_mask[i]),
            "action": torch.tensor(int(self.action[i]), dtype=torch.long),
            "event_feats": torch.from_numpy(self.event_feats[i].astype(np.float32)),
            "event_tiles": torch.from_numpy(self.event_tiles[i].astype(np.int64)),
            "event_mask": torch.from_numpy(self.event_mask[i]),
            "deal_in_risk": torch.from_numpy(self.deal_in_risk[i].astype(np.float32)),
            "deal_in_pts": torch.from_numpy(self.deal_in_pts[i].astype(np.float32)),
            "opp_tenpai": torch.from_numpy(self.opp_tenpai[i].astype(np.float32)),
            "opp_hand": torch.from_numpy(self.opp_hand[i].astype(np.float32)),
            "final_rank": torch.tensor(int(self.final_rank[i]), dtype=torch.long),
            "rank_utility": torch.tensor(float(self.rank_utility[i]), dtype=torch.float32),
        }


# ==================== Tenhou / mjai (.mjson / .mjson.json.gz) Adapter ====================

_MJAI_HONOR = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}


def mjai_tile_to_34(tile: str) -> tuple[int, bool]:
    is_aka = tile.endswith("r")
    t = tile[:-1] if is_aka else tile
    if t in _MJAI_HONOR:
        return _MJAI_HONOR[t], False
    num = int(t[0])
    if num == 0:
        num = 5
        is_aka = True
    suit = {"m": 0, "p": 9, "s": 18}[t[1]]
    return suit + (num - 1), is_aka


def iter_mjai_file(path: str | Path):
    """Yield parsed JSON events from a .mjai, .mjson, or .mjson.json.gz file."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
