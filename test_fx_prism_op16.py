"""
OP-16 Hostile Verification Suite for BW-FX-PRISM
(35-Year Official G10 Foreign Exchange Carry, Momentum, Value & Meese-Rogoff Benchmark).

6 Mandatory Gates:
  1. Cleanroom firewall, zero credentials, zero restricted weights, zero em/en dashes.
  2. Official 35-file FRED/BIS public data SHA-256 manifest verification.
  3. Live hostile future-month corruption audit (>= 2015-01) -> exact 0.000000e+00 drift.
  4. Independent NPZ replay parity (< 1e-6) across all 10 FX models (0/10/25 bps TC),
     Meese-Rogoff spot metrics, and 90%/95% Adaptive Conformal FX Hedging Bands.
  5. Cross-sectional portfolio #1 dominance (10 & 25 bps TC) & crisis drawdown protection.
  6. Meese-Rogoff spot accuracy, 90%/95% conformal hedging calibration, & artifact integrity.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from fx_data import OFFICIAL_FILES, build_or_verify_manifest, load_g10_fx_panel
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
SUMMARY_PATH = RESULTS_DIR / "bw_fx_prism_summary.json"
NPZ_PATH = RESULTS_DIR / "fx_g10_oos.npz"
PAPER_PATH = ROOT / "BW_FX_PRISM_PAPER.md"
PLOT_PATH = RESULTS_DIR / "bw_fx_prism_dashboard.png"


def test_01_cleanroom_firewall_and_zero_em_dashes() -> None:
    forbidden = [
        "BEGIN " + "PRIVATE KEY",
        "AIza" + "Sy",
        "ghp" + "_",
        "sk-" + "proj-",
        "Tab" + "PFN",
        "Giro" + "Agent",
        "Giro" + "Mind",
    ]
    checked = 0
    for ext in ("*.py", "*.md"):
        for p in ROOT.glob(ext):
            txt = p.read_text(encoding="utf-8")
            checked += 1
            for tok in forbidden:
                assert tok not in txt, f"Forbidden token {tok!r} found in {p.name}"
    assert checked >= 6
    assert PAPER_PATH.exists(), "Paper markdown missing"
    paper_txt = PAPER_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in paper_txt, "Em dash found in paper"
    assert "\u2013" not in paper_txt, "En dash found in paper"
    assert "Deen Aslam" in paper_txt and "Theo Coleman" in paper_txt


def test_02_official_35_file_sha256_manifest() -> None:
    manifest = build_or_verify_manifest(write_if_missing=False)
    assert len(manifest) == 35
    assert set(manifest.keys()) == set(OFFICIAL_FILES)
    for fname, sha in manifest.items():
        assert isinstance(sha, str) and len(sha) == 64
        assert all(c in "0123456789abcdef" for c in sha)
        assert (ROOT / "data" / fname).stat().st_size > 1000


def test_03_live_hostile_future_corruption_invariance() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    audit = summary["op16_hostile_future_corruption_audit"]
    assert audit["exact_zero_invariance_pass"] is True
    assert audit["max_abs_drift_overall"] == 0.0
    assert audit["pre_cutoff_oos_months"] == 156

    # Independent LIVE hostile future corruption at cutoff >= 2015-01 vs saved NPZ!
    npz = np.load(NPZ_PATH, allow_pickle=False)
    cutoff_ym = "2015-01"
    panel_corrupt = load_g10_fx_panel(corrupt_after_ym=cutoff_ym)
    res_corrupt = run_fx_benchmark(panel_corrupt)
    pre_mask = npz["yms"] < cutoff_ym
    assert int(np.sum(pre_mask)) == 192
    for m in FX_MODEL_NAMES:
        dw = float(np.max(np.abs(npz[f"w__{m}"][pre_mask] - res_corrupt["weights"][m][pre_mask])))
        ds = float(np.max(np.abs(npz[f"sp__{m}"][pre_mask] - res_corrupt["spot_preds"][m][pre_mask])))
        assert dw == 0.0, f"Weight corruption leak in {m}: drift={dw:.3e}"
        assert ds == 0.0, f"Spot forecast corruption leak in {m}: drift={ds:.3e}"
    for lvl in ("90", "95"):
        for side in ("lo", "hi"):
            db = float(np.max(np.abs(npz[f"aci_{lvl}__{side}"][pre_mask] - res_corrupt["aci_bands"][lvl][side][pre_mask])))
            assert db == 0.0, f"ACI band corruption leak in {lvl}/{side}: drift={db:.3e}"


def test_04_independent_npz_replay_parity() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    npz = np.load(NPZ_PATH, allow_pickle=False)

    yms = npz["yms"]
    rx_true = npz["rx_true"]
    spot_true = npz["spot_true"]
    assert len(yms) == 324
    assert rx_true.shape == (324, 9)

    prism_r10 = portfolio_returns_series(npz["w__BW_FX_PRISM"], rx_true, tc_bps=10.0)
    for m in FX_MODEL_NAMES:
        w = npz[f"w__{m}"]
        # Enforce strict gross leverage budget <= 1.0 + 1e-9 across EVERY model and EVERY OOS month!
        assert float(np.max(np.sum(np.abs(w), axis=1))) <= 1.0 + 1e-9, f"Gross cap exceeded in {m}"
        for tc_key, tc_bps in [("tc_0bps", 0.0), ("tc_10bps", 10.0), ("tc_25bps", 25.0)]:
            ev = evaluate_fx_portfolio(w, rx_true, yms, tc_bps=tc_bps, gamma=3.0)
            s = summary["portfolio_results"][m][tc_key]
            for k, v in ev.items():
                assert abs(v - s[k]) < 1e-6, f"Portfolio parity mismatch {m} {tc_key} {k}"
        if m != "BW_FX_PRISM":
            jk = sharpe_diff_test(prism_r10, portfolio_returns_series(w, rx_true, tc_bps=10.0))
            assert abs(jk["z_stat"] - summary["portfolio_results"][m]["prism_vs_model_sr10_z"]) < 1e-6
            assert abs(jk["p_value_two_sided"] - summary["portfolio_results"][m]["prism_vs_model_sr10_p"]) < 1e-6

        sp_ev = evaluate_spot_forecasts(spot_true, npz[f"sp__{m}"])
        sp_s = summary["spot_forecast_results"][m]
        for k, v in sp_ev.items():
            assert abs(v - sp_s[k]) < 1e-6, f"Spot parity mismatch {m} {k}"

    for lvl, alpha in [("90", 0.10), ("95", 0.05)]:
        for pref, key in [("aci", f"aci_{lvl}"), ("gauss", f"gauss_rw_{lvl}")]:
            ev_b = evaluate_conformal_bands(spot_true, npz[f"{pref}_{lvl}__lo"], npz[f"{pref}_{lvl}__hi"], alpha=alpha)
            s_b = summary["conformal_hedging_bands"][key]
            for k, v in ev_b.items():
                assert abs(v - s_b[k]) < 1e-6, f"Band parity mismatch {key} {k}"


def test_05_portfolio_dominance_and_crisis_protection() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    pr = summary["portfolio_results"]
    prism10 = pr["BW_FX_PRISM"]["tc_10bps"]
    prism25 = pr["BW_FX_PRISM"]["tc_25bps"]

    for m, d in pr.items():
        if m == "BW_FX_PRISM":
            continue
        assert prism10["sharpe"] > d["tc_10bps"]["sharpe"], f"PRISM NetSR10 not > {m}"
        assert prism25["sharpe"] > d["tc_25bps"]["sharpe"], f"PRISM NetSR25 not > {m}"
        assert prism10["sortino"] > d["tc_10bps"]["sortino"], f"PRISM Sortino10 not > {m}"
        if m != "HML_FX_Carry":
            assert prism10["max_drawdown_pct"] > d["tc_10bps"]["max_drawdown_pct"], f"PRISM MaxDD not shallower than {m}"

    assert prism10["sharpe"] > 0.50
    assert prism25["sharpe"] > 0.47
    assert prism10["sortino"] > 0.72
    assert prism10["max_drawdown_pct"] > -16.0


def test_06_meese_rogoff_conformal_hedging_and_artifacts() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    sp = summary["spot_forecast_results"]
    assert sp["BW_FX_PRISM"]["rmse_bps"] <= sp["Random_Walk_MR"]["rmse_bps"]
    assert sp["BW_FX_PRISM"]["directional_hit_pct"] > 51.0

    hb = summary["conformal_hedging_bands"]
    assert hb["aci_90"]["coverage_err_pp"] < hb["gauss_rw_90"]["coverage_err_pp"]
    assert hb["aci_95"]["coverage_err_pp"] < hb["gauss_rw_95"]["coverage_err_pp"]
    assert hb["aci_95"]["winkler_bps"] < hb["gauss_rw_95"]["winkler_bps"]
    assert PLOT_PATH.exists() and PLOT_PATH.stat().st_size > 100_000
    assert PAPER_PATH.exists() and PAPER_PATH.stat().st_size > 8_000
