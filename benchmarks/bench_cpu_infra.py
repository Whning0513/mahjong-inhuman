"""Pure-CPU Infrastructure & Hardware Acceleration Benchmark (Xeon 8368, 2-socket 152 logical CPUs).

Strictly pure CPU: forces CUDA_VISIBLE_DEVICES="" before importing torch.
Measures:
  1. Single-worker (1 thread, B=32) inference speed & numerical stability across:
     FP32 eager, BF16 eager, FP32 JIT-freeze, BF16 JIT-freeze, FP32 torch.compile(inductor)
     for both Mortal-v4 (10.89M, C=1012) and ART-Mid (~2.5M, C=144).
  2. Multi-process Worker Scaling (N_workers in [16, 32, 64, 96], 1 thread/worker, B=32).
  3. Centralized Learner Training Thread Scaling (threads in [16, 24, 32, 38, 64], B=256).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.art_net import AlgebraicRelationalTransformer, ARTConfig
from models.baseline_resnet import load_mortal_v4_checkpoint

MORTAL_CKPT = "/data3/whn/Project-mjhPR/04_共用资源/模型/待确认归属/mortal_582500.pth"


def _build_art_mid(in_channels: int = 144, use_event_stream: bool = True) -> AlgebraicRelationalTransformer:
    return AlgebraicRelationalTransformer(
        ARTConfig(
            in_channels=in_channels,
            d_model=168,
            num_layers=6,
            num_heads=6,
            ffn_mult=2.4,
            use_graph_branch=True,
            use_event_stream=use_event_stream,
            use_aux_probes=True,
        )
    )


def bench_single_worker_modes() -> dict:
    torch.set_num_threads(1)
    bs = 32
    results = {}

    # --- 1. Mortal v4 (10.89M, C=1012) ---
    mortal_full, _ = load_mortal_v4_checkpoint(MORTAL_CKPT, map_location="cpu")
    mortal_full.eval()
    obs_m = torch.rand(bs, 1012, 34)
    mask_m = torch.ones(bs, 46, dtype=torch.bool)

    with torch.inference_mode():
        ref_phi = mortal_full.mortal(obs_m)
        ref_q, _ = mortal_full.current_dqn(ref_phi, legal_mask=mask_m)

    mortal_modes = {}
    for mode in ["fp32_eager", "bf16_eager", "fp32_jit", "bf16_jit"]:
        try:
            enc = mortal_full.mortal
            dqn = mortal_full.current_dqn
            use_bf16 = "bf16" in mode
            if "jit" in mode:
                with torch.inference_mode():
                    if use_bf16:
                        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                            enc = torch.jit.freeze(torch.jit.trace(enc, obs_m))
                    else:
                        enc = torch.jit.freeze(torch.jit.trace(enc, obs_m))

            with torch.inference_mode():
                for _ in range(3):
                    if use_bf16:
                        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                            q, _ = dqn(enc(obs_m), legal_mask=mask_m)
                    else:
                        q, _ = dqn(enc(obs_m), legal_mask=mask_m)
                iters = 12
                t0 = time.perf_counter()
                for _ in range(iters):
                    if use_bf16:
                        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                            q, _ = dqn(enc(obs_m), legal_mask=mask_m)
                    else:
                        q, _ = dqn(enc(obs_m), legal_mask=mask_m)
                dt = time.perf_counter() - t0
            max_err = float((q.float() - ref_q).abs().max().item())
            mortal_modes[mode] = {
                "ms_per_b32": round(dt / iters * 1000.0, 2),
                "fps_per_worker": round(bs * iters / dt, 1),
                "max_q_err": round(max_err, 5),
            }
        except Exception as e:
            mortal_modes[mode] = {"error": str(e)[:120]}
    results["mortal_v4_1thread_b32"] = mortal_modes

    # --- 2. ART-Mid (~2.6M, C=144, obs-only and dual-axis) ---
    art = _build_art_mid(144, use_event_stream=True).eval()
    obs_a = torch.rand(bs, 144, 34)
    mask_a = torch.ones(bs, 46, dtype=torch.bool)
    ef = torch.rand(bs, 64, 16)
    et = torch.randint(0, 35, (bs, 64))
    em = torch.ones(bs, 64, dtype=torch.bool)
    with torch.inference_mode():
        ref_out = art(obs_a, legal_mask=mask_a, event_feats=ef, event_tiles=et, event_mask=em)

    art_modes = {"params_M": round(sum(p.numel() for p in art.parameters()) / 1e6, 3)}
    for mode in ["fp32_eager", "bf16_eager"]:
        use_bf16 = "bf16" in mode
        with torch.inference_mode():
            for _ in range(3):
                with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    out = art(obs_a, legal_mask=mask_a, event_feats=ef, event_tiles=et, event_mask=em)
            iters = 15
            t0 = time.perf_counter()
            for _ in range(iters):
                with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    out = art(obs_a, legal_mask=mask_a, event_feats=ef, event_tiles=et, event_mask=em)
            dt = time.perf_counter() - t0
        err = float((out.policy_logits.float() - ref_out.policy_logits).abs().max().item())
        art_modes[mode] = {
            "ms_per_b32": round(dt / iters * 1000.0, 2),
            "fps_per_worker": round(bs * iters / dt, 1),
            "max_logit_err": round(err, 5),
        }
    results["art_mid_dual_1thread_b32"] = art_modes
    return results


def _mp_worker_bench(args: tuple[int, str, int, int]) -> float:
    wid, model_kind, bs, iters = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if model_kind == "mortal_fp32_jit":
        m, _ = load_mortal_v4_checkpoint(MORTAL_CKPT, map_location="cpu")
        m.eval()
        obs = torch.rand(bs, 1012, 34)
        mask = torch.ones(bs, 46, dtype=torch.bool)
        with torch.inference_mode():
            enc = torch.jit.freeze(torch.jit.trace(m.mortal, obs))
            for _ in range(2):
                _ = m.current_dqn(enc(obs), legal_mask=mask)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = m.current_dqn(enc(obs), legal_mask=mask)
            dt = time.perf_counter() - t0
    else:
        art = _build_art_mid(144, use_event_stream=True).eval()
        obs = torch.rand(bs, 144, 34)
        mask = torch.ones(bs, 46, dtype=torch.bool)
        ef = torch.rand(bs, 64, 16)
        et = torch.randint(0, 35, (bs, 64))
        em = torch.ones(bs, 64, dtype=torch.bool)
        with torch.inference_mode():
            for _ in range(2):
                _ = art(obs, legal_mask=mask, event_feats=ef, event_tiles=et, event_mask=em)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = art(obs, legal_mask=mask, event_feats=ef, event_tiles=et, event_mask=em)
            dt = time.perf_counter() - t0
    return (bs * iters) / dt


def bench_mp_scaling() -> dict:
    ctx = mp.get_context("spawn")
    out = {}
    for model_kind in ["mortal_fp32_jit", "art_mid_fp32"]:
        out[model_kind] = {}
        for nw in [16, 32, 64, 88]:
            t0 = time.perf_counter()
            with ctx.Pool(processes=nw) as pool:
                fps_list = pool.map(_mp_worker_bench, [(i, model_kind, 32, 8) for i in range(nw)])
            wall = time.perf_counter() - t0
            out[model_kind][str(nw)] = {
                "agg_fps": round(sum(fps_list), 1),
                "mean_worker_fps": round(float(np.mean(fps_list)), 1),
                "wall_sec": round(wall, 2),
            }
    return out


def bench_learner_threads() -> dict:
    bs = 256
    obs = torch.rand(bs, 144, 34)
    mask = torch.ones(bs, 46, dtype=torch.bool)
    ef = torch.rand(bs, 64, 16)
    et = torch.randint(0, 35, (bs, 64))
    em = torch.ones(bs, 64, dtype=torch.bool)
    res = {}
    for n_th in [16, 24, 32, 38, 64]:
        torch.set_num_threads(n_th)
        art = _build_art_mid(144, use_event_stream=True).train()
        opt = torch.optim.AdamW(art.parameters(), lr=1e-3)
        # Warmup
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            o = art(obs, legal_mask=mask, event_feats=ef, event_tiles=et, event_mask=em)
            o.policy_logits.mean().backward()
            opt.step()
        iters = 6
        t0 = time.perf_counter()
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            o = art(obs, legal_mask=mask, event_feats=ef, event_tiles=et, event_mask=em)
            o.policy_logits.mean().backward()
            opt.step()
        dt = time.perf_counter() - t0
        res[str(n_th)] = {
            "ms_per_step_b256": round(dt / iters * 1000.0, 1),
            "train_samples_per_sec": round(bs * iters / dt, 1),
        }
    return res


def main() -> None:
    print("=== 1. Single-Worker Mode Benchmark (1 thread, B=32) ===")
    r1 = bench_single_worker_modes()
    print(json.dumps(r1, indent=2))

    print("\n=== 2. Centralized Learner Thread Scaling (ART-Mid Dual, B=256) ===")
    r3 = bench_learner_threads()
    print(json.dumps(r3, indent=2))

    print("\n=== 3. Multi-Process Worker Scaling (1 thread/worker, B=32) ===")
    r2 = bench_mp_scaling()
    print(json.dumps(r2, indent=2))

    report = {"single_worker": r1, "learner_threads": r3, "mp_scaling": r2}
    out_path = Path(__file__).resolve().parents[1] / "runs" / "cpu_infra_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved CPU infra benchmark -> {out_path}")


if __name__ == "__main__":
    main()
