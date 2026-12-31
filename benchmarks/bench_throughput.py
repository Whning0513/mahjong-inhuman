"""Matched parameter count & single-GPU BF16/FP16 + torch.compile throughput benchmark.

Compares Baseline 1D-ResNet vs ART at both:
  1. Ablation scale (~2.1M params, in_channels=128)
  2. Mortal v4 full scale (~10.8M params, in_channels=1012)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.art_net import AlgebraicRelationalTransformer, ARTConfig
from models.baseline_resnet import MortalResNetBaseline, ResNetConfig


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def bench_model(
    name: str,
    model: torch.nn.Module,
    in_channels: int,
    batch_sizes: list[int],
    dtype: torch.dtype,
    use_compile: bool = False,
    with_events: bool = False,
    warmup: int = 15,
    iters: int = 60,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device=device).eval()
    n_params = count_params(model)

    results = {"name": name, "params": n_params, "dtype": str(dtype), "compiled": use_compile, "batches": {}}
    for bs in batch_sizes:
        fn = model
        if use_compile and device.type == "cuda":
            try:
                import triton  # noqa: F401
                fn = torch.compile(model, mode="reduce-overhead")
            except ImportError:
                fn = torch.compile(model, backend="cudagraphs")
        obs = torch.randn(bs, in_channels, 34, device=device, dtype=dtype)
        mask = torch.ones(bs, 46, device=device, dtype=torch.bool)
        kwargs = {}
        if with_events:
            kwargs["event_feats"] = torch.randn(bs, 64, 16, device=device, dtype=dtype)
            kwargs["event_tiles"] = torch.randint(0, 35, (bs, 64), device=device)
            kwargs["event_mask"] = torch.ones(bs, 64, device=device, dtype=torch.bool)

        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            for _ in range(warmup):
                _ = fn(obs, legal_mask=mask, **kwargs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = fn(obs, legal_mask=mask, **kwargs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

        ms_per_batch = (dt / iters) * 1000.0
        sps = (bs * iters) / dt
        results["batches"][str(bs)] = {
            "ms_per_batch": round(ms_per_batch, 3),
            "samples_per_sec": round(sps, 1),
        }
    return results


def main() -> None:
    if not torch.cuda.is_available():
        torch.set_num_threads(16)
    else:
        torch.backends.cudnn.benchmark = True
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    batch_sizes = [1, 32, 128] if not torch.cuda.is_available() else [1, 64, 256]
    warmup = 5 if not torch.cuda.is_available() else 15
    iters = 20 if not torch.cuda.is_available() else 60

    specs = [
        # Small CPU-ablation scale (~0.78M params, C=128)
        (
            "ResNet-Small (112ch, 6blk, C=128)",
            MortalResNetBaseline(ResNetConfig(in_channels=128, conv_channels=112, num_blocks=6, latent_dim=192, use_aux_probes=True)),
            128,
            False,
        ),
        (
            "ART-Small (d=128, 4L, 4H, Graph, C=128)",
            AlgebraicRelationalTransformer(ARTConfig(in_channels=128, d_model=128, num_layers=4, num_heads=4, ffn_mult=2.2, use_graph_branch=True, use_event_stream=False, use_aux_probes=True)),
            128,
            False,
        ),
        (
            "ART-Small-Dual (d=128, 4L, 4H, Graph+Evt)",
            AlgebraicRelationalTransformer(ARTConfig(in_channels=128, d_model=128, num_layers=4, num_heads=4, ffn_mult=2.2, use_graph_branch=True, use_event_stream=True, use_aux_probes=True)),
            128,
            True,
        ),
        # Mortal v4 Full Scale (~10.8M params, C=1012)
        (
            "Mortal-v4-ResNet (192ch, 40blk, C=1012)",
            MortalResNetBaseline(ResNetConfig(mortal_v4_exact=True, use_aux_probes=False)),
            1012,
            False,
        ),
        (
            "ART-Large-v4 (d=288, 9L, 9H, Graph, C=1012)",
            AlgebraicRelationalTransformer(ARTConfig(in_channels=1012, d_model=288, num_layers=9, num_heads=9, ffn_mult=2.5, use_graph_branch=True, use_event_stream=False, use_aux_probes=False)),
            1012,
            False,
        ),
    ]

    all_res = []
    b_mid = str(batch_sizes[1])
    b_hi = str(batch_sizes[2])
    print(f"=== Inference Throughput Benchmark (device={'cuda' if torch.cuda.is_available() else 'cpu(16 threads)'}, dtype={dtype}) ===")
    for name, model, in_c, with_evt in specs:
        r_eager = bench_model(name, model, in_c, batch_sizes, dtype, use_compile=False, with_events=with_evt, warmup=warmup, iters=iters)
        all_res.append(r_eager)
        bm = r_eager["batches"][b_mid]
        bh = r_eager["batches"][b_hi]
        print(
            f"[Eager   ] {name:46s} | params={r_eager['params']/1e6:5.2f}M | "
            f"B=1:{r_eager['batches']['1']['ms_per_batch']:5.2f}ms | "
            f"B={b_mid}:{bm['ms_per_batch']:6.2f}ms ({bm['samples_per_sec']:7.0f}/s) | "
            f"B={b_hi}:{bh['ms_per_batch']:6.2f}ms ({bh['samples_per_sec']:7.0f}/s)"
        )

    out_path = Path(__file__).resolve().parents[1] / "runs" / "throughput_bench_cpu.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
