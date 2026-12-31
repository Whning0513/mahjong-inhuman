"""V5 ART-Dual-SP-Endgame model factory & lossless V4->V5 hot-start loader."""
from __future__ import annotations

import torch

from env.obs_encoder import C_OBS_V3, ENDGAME_GLOBAL_DIM, ENDGAME_TILE_DIM, EVENT_FEAT_DIM, K_SP_EDGES
from models.art_net import ARTConfig, AlgebraicRelationalTransformer


def build_art_v5_endgame(
    d_model: int = 192,
    num_layers: int = 6,
    num_heads: int = 6,
    ffn_mult: float = 2.4,
    use_event_stream: bool = True,
    use_aux_probes: bool = True,
    endgame_global_dim: int = ENDGAME_GLOBAL_DIM,
    endgame_tile_dim: int = ENDGAME_TILE_DIM,
) -> AlgebraicRelationalTransformer:
    cfg = ARTConfig(
        in_channels=C_OBS_V3,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        ffn_mult=ffn_mult,
        dropout=0.0,
        action_dim=46,
        num_atoms=51,
        use_graph_branch=True,
        use_event_stream=use_event_stream,
        event_feat_dim=EVENT_FEAT_DIM,
        edge_channels=K_SP_EDGES,
        use_aux_probes=use_aux_probes,
        endgame_global_dim=endgame_global_dim,
        endgame_tile_dim=endgame_tile_dim,
    )
    return AlgebraicRelationalTransformer(cfg)


def load_art_v5_checkpoint(ckpt_path: str) -> tuple[AlgebraicRelationalTransformer, dict]:
    """Load either a V5 checkpoint (strict=True) or hot-start from V4 checkpoint (strict=False, zero-init residual)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    model = build_art_v5_endgame(
        d_model=cfg.get("d_model", 192),
        num_layers=cfg.get("num_layers", 6),
        num_heads=cfg.get("num_heads", 6),
        ffn_mult=cfg.get("ffn_mult", 2.4),
        use_event_stream=cfg.get("use_event_stream", True),
        use_aux_probes=cfg.get("use_aux_probes", True),
        endgame_global_dim=ENDGAME_GLOBAL_DIM,
        endgame_tile_dim=ENDGAME_TILE_DIM,
    )
    sd = ck["state_dict"]
    if any(k.startswith("eg_global_res.") for k in sd.keys()):
        model.load_state_dict(sd, strict=True)
    else:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, f"Unexpected keys when hot-starting V5 from V4: {unexpected}"
        assert all(k.startswith(("eg_global_res.", "eg_action_res.", "eg_tile_res.", "eg_aka_res.")) for k in missing), (
            f"Unexpected missing keys: {missing}"
        )
    cfg["endgame_global_dim"] = ENDGAME_GLOBAL_DIM
    cfg["endgame_tile_dim"] = ENDGAME_TILE_DIM
    return model, cfg
