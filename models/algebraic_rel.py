"""34x34 Algebraic Equivalence Relations and S3 Suit-Permutation Equivariance utilities.

Tile indexing (34):
  0..8   : 1m..9m (suit 0, rank 1..9)
  9..17  : 1p..9p (suit 1, rank 1..9)
  18..26 : 1s..9s (suit 2, rank 1..9)
  27..30 : E, S, W, N (winds)
  31..33 : P, F, C (dragons)

Every relation matrix built here satisfies exact S3 suit-permutation invariance:
  R[pi(i), pi(j)] == R[i, j]   for all pi in S_3 acting on {Man, Pin, Sou}.
"""
from __future__ import annotations

import itertools
import torch

NUM_TILES = 34
NUM_ALGEBRAIC_RELS = 15
NUM_SYM5_CLASSES = 5  # 0=none, 1=(4,6), 2=(3,7), 3=(2,8), 4=(1,9)
NUM_GRAPH_RELS = 9


def _tile_info(t: int) -> tuple[int, int]:
    """Return (group, rank):
      group 0,1,2 -> Man, Pin, Sou with rank 1..9
      group 3     -> Wind (27..30)
      group 4     -> Dragon (31..33)
    """
    if t < 27:
        return t // 9, (t % 9) + 1
    if t < 31:
        return 3, t - 27
    return 4, t - 31


def build_algebraic_relation_matrix() -> tuple[torch.Tensor, torch.Tensor]:
    """Build static (34, 34) algebraic relation index matrix `rel_idx` and `sym5_idx`.

    rel_idx classes (15 total, all non-empty):
      0     : self (i == j)
      1..8  : same suit number tiles, |rank_i - rank_j| == 1..8
      9     : different suit, same rank (Sanshoku relation)
      10    : different suit, different rank
      11    : both winds (i != j)
      12    : both dragons (i != j)
      13    : wind <-> dragon
      14    : number tile <-> honor tile

    sym5_idx classes (5 total):
      0     : not same-suit symmetric around 5
      1..4  : same suit, i != j, rank_i + rank_j == 10 (pairs (4,6)=1, (3,7)=2, (2,8)=3, (1,9)=4)
    """
    rel = torch.zeros((NUM_TILES, NUM_TILES), dtype=torch.long)
    sym5 = torch.zeros((NUM_TILES, NUM_TILES), dtype=torch.long)

    for i in range(NUM_TILES):
        gi, ri = _tile_info(i)
        for j in range(NUM_TILES):
            gj, rj = _tile_info(j)
            if i == j:
                rel[i, j] = 0
                continue
            if gi < 3 and gj < 3:
                if gi == gj:
                    dist = abs(ri - rj)
                    rel[i, j] = dist  # 1..8
                    if ri + rj == 10:
                        sym5[i, j] = abs(ri - 5)  # 1, 2, 3, or 4
                else:
                    rel[i, j] = 9 if ri == rj else 10
            elif gi >= 3 and gj >= 3:
                if gi == 3 and gj == 3:
                    rel[i, j] = 11
                elif gi == 4 and gj == 4:
                    rel[i, j] = 12
                else:
                    rel[i, j] = 13
            else:
                rel[i, j] = 14
    return rel, sym5


def build_graph_adjacencies() -> torch.Tensor:
    """Build row-normalized (NUM_GRAPH_RELS=9, 34, 34) algebraic relation adjacency matrices.

    Channels:
      0: self
      1: same-suit |d| == 1 (ryanmen / penchan / shuntsu)
      2: same-suit |d| == 2 (kanchan)
      3: same-suit |d| == 3 (suji / nobetan)
      4: same-suit symmetric around 5 (r_i + r_j == 10, i != j)
      5: same-suit long-range (|d| >= 4)
      6: cross-suit same-number (sanshoku)
      7: other winds (wind <-> wind, i != j)
      8: other dragons (dragon <-> dragon, i != j)
    """
    rel, sym5 = build_algebraic_relation_matrix()
    adj = torch.zeros((NUM_GRAPH_RELS, NUM_TILES, NUM_TILES), dtype=torch.float32)

    adj[0] = (rel == 0).float()
    adj[1] = (rel == 1).float()
    adj[2] = (rel == 2).float()
    adj[3] = (rel == 3).float()
    adj[4] = (sym5 > 0).float()
    adj[5] = ((rel >= 4) & (rel <= 8)).float()
    adj[6] = (rel == 9).float()
    adj[7] = (rel == 11).float()
    adj[8] = (rel == 12).float()

    # Row-normalize each relation adjacency (safe divide by degree >= 1)
    deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
    adj = adj / deg
    return adj


def build_tile_type_indices() -> tuple[torch.Tensor, torch.Tensor]:
    """Return S3-invariant per-tile rank/honor indices for positional embeddings.

    rank_idx (34,): 0..8 for digits 1..9 (shared identically across Man/Pin/Sou!), 9 for honors
    honor_idx (34,): 0 for all number tiles, 1..7 for E, S, W, N, P, F, C
    """
    rank_idx = torch.full((NUM_TILES,), 9, dtype=torch.long)
    honor_idx = torch.zeros((NUM_TILES,), dtype=torch.long)
    for t in range(27):
        rank_idx[t] = t % 9
    for h in range(7):
        honor_idx[27 + h] = h + 1
    return rank_idx, honor_idx


# ==================== S3 Suit-Permutation Helpers ====================

ALL_S3_PERMS: list[tuple[int, int, int]] = list(itertools.permutations((0, 1, 2)))


def suit_perm_tile_indices(suit_perm: tuple[int, int, int]) -> torch.Tensor:
    """Return 34-index gather permutation where new suit `s` takes tiles from old suit `suit_perm[s]`."""
    idx = []
    for new_s in range(3):
        old_s = suit_perm[new_s]
        idx.extend(range(old_s * 9, (old_s + 1) * 9))
    idx.extend(range(27, 34))
    return torch.tensor(idx, dtype=torch.long)


def suit_perm_action_indices(suit_perm: tuple[int, int, int], action_dim: int = 46) -> torch.Tensor:
    """Return 46-action gather permutation matching `suit_perm_tile_indices`.

    - Actions 0..26 permute by suit blocks of 9
    - Actions 27..33 (honors) stay fixed
    - Actions 34..36 (5mr, 5pr, 5sr) permute by `suit_perm`
    - Actions 37..45 (reach, chi, pon, kan, hora, ryukyoku, pass) stay fixed
    """
    idx = suit_perm_tile_indices(suit_perm).tolist()
    for new_s in range(3):
        idx.append(34 + suit_perm[new_s])
    idx.extend(range(37, action_dim))
    return torch.tensor(idx, dtype=torch.long)


def permute_obs_s3(obs: torch.Tensor, suit_perm: tuple[int, int, int]) -> torch.Tensor:
    """Permute (..., 34) observation tensor along the tile dimension by `suit_perm`."""
    p = suit_perm_tile_indices(suit_perm).to(obs.device)
    return obs.index_select(-1, p)


def permute_edges_s3(edges: torch.Tensor, suit_perm: tuple[int, int, int]) -> torch.Tensor:
    """Permute (..., 34, 34) pairwise tile edge tensor simultaneously on rows and cols by `suit_perm`."""
    p = suit_perm_tile_indices(suit_perm).to(edges.device)
    return edges.index_select(-2, p).index_select(-1, p)


def permute_actions_s3(logits: torch.Tensor, suit_perm: tuple[int, int, int]) -> torch.Tensor:
    """Permute (..., 46) action logits or masks by `suit_perm`."""
    p = suit_perm_action_indices(suit_perm, logits.shape[-1]).to(logits.device)
    return logits.index_select(-1, p)


def permute_event_tiles_s3(event_tiles: torch.Tensor, suit_perm: tuple[int, int, int]) -> torch.Tensor:
    """Map old tile IDs in `event_tiles` (0..33, 34=pad) into the permuted tile numbering.

    If `obs_perm[..., new_i] = obs[..., old_i]` where `old_i = gather_idx[new_i]`,
    then an event referring to `old_i` now refers to `new_i = inv_perm[old_i]`.
    """
    gather_idx = suit_perm_tile_indices(suit_perm)
    inv = torch.full((35,), 34, dtype=torch.long)
    for new_i, old_i in enumerate(gather_idx.tolist()):
        inv[old_i] = new_i
    return inv.to(event_tiles.device)[event_tiles]
