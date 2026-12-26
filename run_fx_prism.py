"""
Main Driver for BW-FX-PRISM:
Runs all 10 G10 Foreign Exchange models across 324 continuous expanding-window OOS months
(1999-01..2025-12), evaluates Portfolio Net Sharpe/Sortino/CER/MaxDD at 0, 10, and 25 bps TC,
evaluates Meese-Rogoff Spot-Return RMSE & Directional Accuracy, evaluates 90%/95% Adaptive
Conformal FX Hedging Bands vs Gaussian RW, executes the OP-16 Hostile Future-Month Corruption
Audit (>= 2012-01), persists compact OOS NPZ archive, and writes verbatim JSON.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from fx_data import (
    CURRENCIES,
    OOS_START,
    SAMPLE_END,
    SAMPLE_START,
    build_or_verify_manifest,
    load_g10_fx_panel,
)
from fx_metrics import (
    evaluate_conformal_bands,
    evaluate_fx_portfolio,
    evaluate_spot_forecasts,
    portfolio_returns_series,
    sharpe_diff_test,
)
from fx_prism_engine import FX_MODEL_NAMES, run_fx_benchmark

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = build_or_verify_manifest(write_if_missing=True)
    print(f"[BW-FX-PRISM] Verified {len(manifest)} SHA-256 pinned official FRED/BIS CSV files.", flush=True)

    panel = load_g10_fx_panel()
    print(f"[BW-FX-PRISM] Loaded G10 FX panel: {len(panel['yms'])} months ({SAMPLE_START}..{SAMPLE_END}), 9 currencies vs USD.", flush=True)

    res = run_fx_benchmark(panel)
    print(f"[BW-FX-PRISM] Completed 10-model G10 FX + ACI Hedging suite in {time.perf_counter()-t0:.1f}s.", flush=True)

    yms_oos = res["yms"]
    rx_true = res["rx_true"]
    spot_true = res["spot_true"]

    # Portfolio metrics at 0, 10, and 25 bps proportional TC + Sharpe difference tests vs PRISM
    prism_r10 = portfolio_returns_series(res["weights"]["BW_FX_PRISM"], rx_true, tc_bps=10.0)
    portfolio_results: Dict[str, Dict[str, object]] = {}
    spot_results: Dict[str, Dict[str, float]] = {}

    for m in FX_MODEL_NAMES:
        w_m = res["weights"][m]
        p0 = evaluate_fx_portfolio(w_m, rx_true, yms_oos, tc_bps=0.0, gamma=3.0)
        p10 = evaluate_fx_portfolio(w_m, rx_true, yms_oos, tc_bps=10.0, gamma=3.0)
        p25 = evaluate_fx_portfolio(w_m, rx_true, yms_oos, tc_bps=25.0, gamma=3.0)
        r10_m = portfolio_returns_series(w_m, rx_true, tc_bps=10.0)
        jk = sharpe_diff_test(prism_r10, r10_m) if m != "BW_FX_PRISM" else {"z_stat": 0.0, "p_value_two_sided": 1.0}
        portfolio_results[m] = {
            "tc_0bps": p0,
            "tc_10bps": p10,
            "tc_25bps": p25,
            "prism_vs_model_sr10_z": jk["z_stat"],
            "prism_vs_model_sr10_p": jk["p_value_two_sided"],
        }
        spot_results[m] = evaluate_spot_forecasts(spot_true, res["spot_preds"][m])

    # Conformal FX Hedging Bands (90% & 95%) vs Static Gaussian RW
    hedging_bands = {
        "aci_90": evaluate_conformal_bands(spot_true, res["aci_bands"]["90"]["lo"], res["aci_bands"]["90"]["hi"], alpha=0.10),
        "gauss_rw_90": evaluate_conformal_bands(spot_true, res["gauss_bands"]["90"]["lo"], res["gauss_bands"]["90"]["hi"], alpha=0.10),
        "aci_95": evaluate_conformal_bands(spot_true, res["aci_bands"]["95"]["lo"], res["aci_bands"]["95"]["hi"], alpha=0.05),
        "gauss_rw_95": evaluate_conformal_bands(spot_true, res["gauss_bands"]["95"]["lo"], res["gauss_bands"]["95"]["hi"], alpha=0.05),
    }

    # OP-16 Hostile Future-Month Corruption Audit (>= 2012-01)
    cutoff_ym = "2012-01"
    print(f"[BW-FX-PRISM] Running OP-16 Hostile Future-Month Corruption Audit (>= {cutoff_ym})...", flush=True)
    panel_c = load_g10_fx_panel(corrupt_after_ym=cutoff_ym)
    res_c = run_fx_benchmark(panel_c)

    pre_m = yms_oos < cutoff_ym
    max_w_drift = 0.0
    max_sp_drift = 0.0
    for m in FX_MODEL_NAMES:
        dw = float(np.max(np.abs(res["weights"][m][pre_m] - res_c["weights"][m][pre_m])))
        ds = float(np.max(np.abs(res["spot_preds"][m][pre_m] - res_c["spot_preds"][m][pre_m])))
        max_w_drift = max(max_w_drift, dw)
        max_sp_drift = max(max_sp_drift, ds)

    max_band_drift = 0.0
    for lvl in ("90", "95"):
        for side in ("lo", "hi"):
            db = float(np.max(np.abs(res["aci_bands"][lvl][side][pre_m] - res_c["aci_bands"][lvl][side][pre_m])))
            max_band_drift = max(max_band_drift, db)

    overall_drift = max(max_w_drift, max_sp_drift, max_band_drift)
    hostile_audit = {
        "cutoff_ym": cutoff_ym,
        "pre_cutoff_oos_months": int(np.sum(pre_m)),
        "max_abs_drift_weights": max_w_drift,
        "max_abs_drift_spot": max_sp_drift,
        "max_abs_drift_bands": max_band_drift,
        "max_abs_drift_overall": overall_drift,
        "exact_zero_invariance_pass": bool(overall_drift == 0.0),
    }
    print(f"  OP-16 Hostile Audit: max_drift={overall_drift:.6e} across {int(np.sum(pre_m))} pre-2012 OOS months | PASS={hostile_audit['exact_zero_invariance_pass']}", flush=True)

    # Persist compact NPZ archive for independent OP-16 replay
    npz_d: Dict[str, np.ndarray] = {
        "yms": yms_oos.astype("U7"),
        "rx_true": rx_true.astype(np.float64),
        "spot_true": spot_true.astype(np.float64),
        "vix_oos": res["vix_oos"].astype(np.float64),
        "crash_gate_oos": res["crash_gate_oos"].astype(np.float64),
        "afd_oos": res["afd_oos"].astype(np.float64),
    }
    for m in FX_MODEL_NAMES:
        npz_d[f"w__{m}"] = res["weights"][m].astype(np.float64)
        npz_d[f"sp__{m}"] = res["spot_preds"][m].astype(np.float64)
    for lvl in ("90", "95"):
        npz_d[f"aci_{lvl}__lo"] = res["aci_bands"][lvl]["lo"].astype(np.float64)
        npz_d[f"aci_{lvl}__hi"] = res["aci_bands"][lvl]["hi"].astype(np.float64)
        npz_d[f"gauss_{lvl}__lo"] = res["gauss_bands"][lvl]["lo"].astype(np.float64)
        npz_d[f"gauss_{lvl}__hi"] = res["gauss_bands"][lvl]["hi"].astype(np.float64)
    np.savez_compressed(RESULTS_DIR / "fx_g10_oos.npz", **npz_d)

    summary = {
        "benchmark_name": "BW-FX-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": len(manifest),
        "currencies": CURRENCIES,
        "sample_start": SAMPLE_START,
        "sample_end": SAMPLE_END,
        "oos_start": OOS_START,
        "n_total_months": int(len(panel["yms"])),
        "n_oos_months": int(len(yms_oos)),
        "portfolio_results": portfolio_results,
        "spot_forecast_results": spot_results,
        "conformal_hedging_bands": hedging_bands,
        "op16_hostile_future_corruption_audit": hostile_audit,
        "total_runtime_sec": float(time.perf_counter() - t0),
    }

    out_json = RESULTS_DIR / "bw_fx_prism_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ BW-FX-PRISM (35-YR G10 FX, 1999-2025 = 324 OOS MONTHS) ================", flush=True)
    print(f"{'Model':21s} | {'NetSR10':7s} | {'NetSR25':7s} | {'Sort10':6s} | {'CER10%':7s} | {'MaxDD%':7s} | {'GFC08%':7s} | {'TO%/yr':6s} | {'JK p':6s}", flush=True)
    for m in FX_MODEL_NAMES:
        p10 = portfolio_results[m]["tc_10bps"]
        p25 = portfolio_results[m]["tc_25bps"]
        jkp = portfolio_results[m]["prism_vs_model_sr10_p"]
        print(
            f"{m:21s} | {p10['sharpe']:+7.3f} | {p25['sharpe']:+7.3f} | {p10['sortino']:+6.2f} | "
            f"{p10['ann_cer_pct']:+6.2f}% | {p10['max_drawdown_pct']:+6.1f}% | {p10['gfc_2008_ret_pct']:+6.1f}% | "
            f"{p10['annual_turnover_pct']:6.0f} | {jkp:6.4f}",
            flush=True,
        )
    print("\n--- MEESE-ROGOFF SPOT-RETURN FORECASTING (324 OOS MONTHS x 9 CURRENCIES = 2,916 OBS) ---")
    for m in FX_MODEL_NAMES:
        sr = spot_results[m]
        print(f"  {m:21s} | RMSE={sr['rmse_bps']:6.2f} bps | RelRW={sr['rel_rw_rmse']:.4f} | R2={sr['r2_oos_vs_rw_pct']:+6.2f}% | Hit={sr['directional_hit_pct']:5.2f}% | DM_p={sr['dm_p_two_sided']:.4f}")
    print("\n--- CONFORMAL FX HEDGING BANDS (90% / 95% COVERAGE & WINKLER SCORE) ---")
    for k_b, v_b in hedging_bands.items():
        print(f"  {k_b:14s} | Cov={v_b['coverage_pct']:5.2f}% (nom {v_b['nominal_pct']:.0f}%) | Err={v_b['coverage_err_pp']:4.2f}pp | Winkler={v_b['winkler_bps']:6.1f} bps | Width={v_b['mean_width_bps']:6.1f} bps")
    print(f"Total runtime: {summary['total_runtime_sec']:.1f}s | Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
