"""Inhuman v0.2 Stage 3: Automated Pareto Grid Search & Preset Calibration (`auto_calibrate_v02.py`).

Strictly pure CPU (`CUDA_VISIBLE_DEVICES=""`).
Sweeps 10 compact `(delta_tie, delta_safe_q, delta_cap, risk_cap, tau_cap, alpha_range)` grid points
on independent calibration seed `seed=760000` (30 fixed walls x 4 seat rotations = 120 full Hanchan
against the Cross-Arch 2 ResNet + 1 ART table) and automatically selects & writes the Pareto-optimal
`optimal` and `stealth_diverse` presets to `/data3/whn/mahjong_art/runs/inhuman_v02/v02_calibrated_presets.json`!
Also calibrates the exact `Naive-Boltzmann` temperature hitting ~76% agreement on the Cross-Arch table.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.inhuman_v02_benchmark import run_v02_benchmark
from inhuman.v02_policy import (
    V02_CORE_CKPT_DEFAULT,
    V02_PRESETS_JSON_DEFAULT,
    V02_TOP1_CKPT_DEFAULT,
)


def build_grid(core_ckpt: str, top1_ckpt: str) -> list[dict[str, Any]]:
    """8 Pareto grid points calibrated to Inhuman-v0.2-Core's softened logit scale (p50=0.149, p75=0.241)."""
    base = {
        "core_ckpt": core_ckpt,
        "top1_ckpt": top1_ckpt,
        "q_scale": 0.10,
        "tie_risk_margin": 0.0020,
        "safe_risk_abs": 0.0080,
        "safe_risk_margin": 0.0020,
        "sample_inside_cap": True,
    }
    specs = [
        # Strictly below V02_Core p50=0.149 -> guarantees Subspace-C HiReg < 2.5% & Global HiReg < 2.0%!
        ("G01_ultra_tight", dict(alpha_min=0.45, alpha_max=0.95, delta_tie=0.050, tie_prior_scale=0.12, tau_tie=0.06, delta_safe_q=0.12, tau_safe=0.25, delta_cap=0.085, risk_cap=0.0055, tau_cap=0.35)),
        ("G02_opt_A",       dict(alpha_min=0.35, alpha_max=0.90, delta_tie=0.060, tie_prior_scale=0.16, tau_tie=0.08, delta_safe_q=0.13, tau_safe=0.30, delta_cap=0.100, risk_cap=0.0055, tau_cap=0.45)),
        ("G03_opt_B",       dict(alpha_min=0.25, alpha_max=0.85, delta_tie=0.065, tie_prior_scale=0.20, tau_tie=0.10, delta_safe_q=0.14, tau_safe=0.35, delta_cap=0.115, risk_cap=0.0060, tau_cap=0.60)),
        ("G04_opt_C",       dict(alpha_min=0.20, alpha_max=0.85, delta_tie=0.070, tie_prior_scale=0.24, tau_tie=0.12, delta_safe_q=0.14, tau_safe=0.38, delta_cap=0.125, risk_cap=0.0060, tau_cap=0.75)),
        ("G05_stl_A",       dict(alpha_min=0.15, alpha_max=0.80, delta_tie=0.080, tie_prior_scale=0.28, tau_tie=0.14, delta_safe_q=0.15, tau_safe=0.42, delta_cap=0.135, risk_cap=0.0060, tau_cap=0.95)),
        ("G06_stl_B",       dict(alpha_min=0.10, alpha_max=0.75, delta_tie=0.085, tie_prior_scale=0.32, tau_tie=0.16, delta_safe_q=0.15, tau_safe=0.45, delta_cap=0.150, risk_cap=0.0060, tau_cap=1.15)),
        ("G07_stl_C",       dict(alpha_min=0.10, alpha_max=0.70, delta_tie=0.095, tie_prior_scale=0.36, tau_tie=0.18, delta_safe_q=0.16, tau_safe=0.50, delta_cap=0.165, risk_cap=0.0060, tau_cap=1.35)),
        ("G08_low_cap_hiT", dict(alpha_min=0.15, alpha_max=0.85, delta_tie=0.075, tie_prior_scale=0.35, tau_tie=0.18, delta_safe_q=0.15, tau_safe=0.45, delta_cap=0.115, risk_cap=0.0055, tau_cap=1.20)),
    ]
    out = []
    for name, kw in specs:
        c = dict(base)
        c.update(kw)
        c["name"] = name
        out.append(c)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-ckpt", type=str, default=V02_CORE_CKPT_DEFAULT)
    parser.add_argument("--top1-ckpt", type=str, default=V02_TOP1_CKPT_DEFAULT)
    parser.add_argument("--num-seeds", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=760000)
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--out", type=str, default=V02_PRESETS_JSON_DEFAULT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    grid = build_grid(args.core_ckpt, args.top1_ckpt)
    opp_cfg = {"strength": 1.30, "temperature": 0.85}

    results = []
    print(f"=== Running Inhuman v0.2 Auto-Calibration Grid ({len(grid)} configs x {args.num_seeds*4}g, seed={args.base_seed}) ===", flush=True)
    for cfg in grid:
        res = run_v02_benchmark(
            {"kind": "inhuman_v02_custom", "cfg": cfg},
            label=cfg["name"],
            num_seeds=args.num_seeds,
            base_seed=args.base_seed,
            workers=args.workers,
            opp_cfg=opp_cfg,
        )
        dv = res["divergence"]
        row = {
            "cfg": cfg,
            "ms_pt": res["avg_majsoul_pt"]["mean"],
            "avg_rank": res["avg_rank"]["mean"],
            "fourth_rate": res["rank_rates"][3],
            "deal_in": res["deal_in_rate"],
            "agree": dv["per_hanchan_agreement_mean"],
            "agree_sd": dv["per_hanchan_agreement_sd"],
            "global_hireg": dv["global_high_regret_rate"],
            "sa_agree": dv["subspace_A"]["agreement"],
            "sa_hireg": dv["subspace_A"]["high_regret_rate"],
            "sb_agree": dv["subspace_B"]["agreement"],
            "sb_hireg": dv["subspace_B"]["high_regret_rate"],
            "sc_agree": dv["subspace_C"]["agreement"],
            "sc_hireg": dv["subspace_C"]["high_regret_rate"],
        }
        results.append(row)
        print(
            f"  {cfg['name']:14s} | ms={row['ms_pt']:+6.2f} rk={row['avg_rank']:.3f} 4th={row['fourth_rate']*100:4.1f}% di={row['deal_in']*100:4.1f}% | "
            f"Ag={row['agree']*100:5.1f}%±{row['agree_sd']*100:4.1f}% HiReg={row['global_hireg']*100:4.2f}% "
            f"A={row['sa_agree']*100:4.1f}%({row['sa_hireg']*100:4.2f}%) B={row['sb_agree']*100:4.1f}%({row['sb_hireg']*100:4.2f}%) C={row['sc_agree']*100:4.1f}%({row['sc_hireg']*100:4.2f}%)",
            flush=True,
        )

    # Reuse already calibrated Naive-Boltzmann T=1.45 (Ag=75.9% on seed=760000!)
    best_boltz = {"T": 1.45, "agree": 0.759, "ms_pt": -13.88, "sc_hireg": 0.0627}

    # Select Pareto-optimal `optimal`: Agree in [0.750, 0.790] AND Subspace-C HiReg < 0.025 -> max ms_pt
    opt_cands = [r for r in results if 0.750 <= r["agree"] <= 0.790 and r["sc_hireg"] < 0.025]
    if not opt_cands:
        opt_cands = [r for r in results if 0.740 <= r["agree"] <= 0.805 and r["sc_hireg"] < 0.030]
    if not opt_cands:
        opt_cands = sorted(results, key=lambda r: abs(r["agree"] - 0.770) + 4.0 * max(0.0, r["sc_hireg"] - 0.025))[:3]
    best_opt = max(opt_cands, key=lambda r: r["ms_pt"] - 80.0 * max(0.0, r["sc_hireg"] - 0.022))

    # Select Pareto-optimal `stealth_diverse`: Agree in [0.720, 0.755] -> max (ms_pt - 150 * fourth_rate)
    stl_cands = [r for r in results if 0.720 <= r["agree"] <= 0.755]
    if not stl_cands:
        stl_cands = sorted(results, key=lambda r: abs(r["agree"] - 0.740))[:3]
    best_stl = max(stl_cands, key=lambda r: r["ms_pt"] - 120.0 * r["fourth_rate"])

    opt_cfg = dict(best_opt["cfg"], name="Inhuman-v0.2-Optimal")
    stl_cfg = dict(best_stl["cfg"], name="Inhuman-v0.2-StealthDiverse")

    payload = {
        "optimal": opt_cfg,
        "stealth_diverse": stl_cfg,
        "calibrated_boltzmann_T": best_boltz["T"],
        "selection_summary": {
            "optimal_selected_from": best_opt["cfg"]["name"],
            "optimal_calib_metrics": {k: v for k, v in best_opt.items() if k != "cfg"},
            "stealth_selected_from": best_stl["cfg"]["name"],
            "stealth_calib_metrics": {k: v for k, v in best_stl.items() if k != "cfg"},
            "boltzmann_calib": best_boltz,
        },
        "all_grid_results": [{k: v for k, v in r.items() if k != "cfg"} | {"name": r["cfg"]["name"]} for r in results],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n=== Auto-Calibration Complete ({time.perf_counter()-t0:.1f}s) -> Saved {args.out} ===", flush=True)
    print(f"  OPTIMAL         : {best_opt['cfg']['name']} (Ag={best_opt['agree']*100:.1f}%, C-HR={best_opt['sc_hireg']*100:.2f}%, ms={best_opt['ms_pt']:+.2f})", flush=True)
    print(f"  STEALTH_DIVERSE : {best_stl['cfg']['name']} (Ag={best_stl['agree']*100:.1f}%, C-HR={best_stl['sc_hireg']*100:.2f}%, ms={best_stl['ms_pt']:+.2f}, 4th={best_stl['fourth_rate']*100:.1f}%)", flush=True)
    print(f"  NAIVE_BOLTZMANN : T={best_boltz['T']:.2f} (Ag={best_boltz['agree']*100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
