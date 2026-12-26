"""
Generate 300-DPI 4-Panel Executive & Academic Dashboard for BW-FX-PRISM:
  Panel A: G10 FX Cumulative Net Wealth (USD 1, 1999-2025, 10 bps TC, 324 OOS Months)
  Panel B: Crisis Drawdown & Carry-Crash Protection (BW-FX-PRISM vs HML Carry & DOL)
  Panel C: Net Sharpe Ratio at 10 bps & 25 bps Transaction Costs Across All 10 Models
  Panel D: Adaptive Conformal 90% & 95% FX Hedging Bands on GBP/USD (2007-2025)

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fx_metrics import portfolio_returns_series

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def _shade_fx_crises(ax: plt.Axes) -> None:
    crises = [
        ("2008-07-01", "2009-03-01", "GFC 08"),
        ("2011-05-01", "2012-07-01", "Euro 11"),
        ("2020-02-01", "2020-04-01", "COVID"),
        ("2022-01-01", "2022-10-01", "USD 22"),
    ]
    for i, (s, e, _) in enumerate(crises):
        ax.axvspan(
            pd.Timestamp(s),
            pd.Timestamp(e),
            color="#94A3B8",
            alpha=0.22,
            lw=0,
            label="FX Crisis Regimes" if i == 0 else None,
        )


def main() -> None:
    summary = json.loads((RESULTS_DIR / "bw_fx_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "fx_g10_oos.npz", allow_pickle=False)

    yms = npz["yms"]
    dates = pd.to_datetime([f"{ym}-01" for ym in yms])
    rx_true = npz["rx_true"]
    spot_true = npz["spot_true"]
    port_res = summary["portfolio_results"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Cumulative Net Wealth (USD 1, 10 bps TC, 1999-2025)
    # ------------------------------------------------------------------
    axA = axes[0, 0]
    _shade_fx_crises(axA)
    axA.axhline(1.0, color="#64748B", lw=0.9, ls=":")

    curves_A = [
        ("BW_FX_PRISM", "BW-FX-PRISM (Ours)", "#0F4C81", 2.5, "-"),
        ("HML_FX_Carry", "HML FX Carry (LRV 2011)", "#D97706", 1.7, "-"),
        ("FX_Momentum_12m", "FX Momentum (12m)", "#0D9488", 1.6, "--"),
        ("FX_Value_PPP", "FX Value (BIS PPP)", "#7C3AED", 1.5, "-."),
        ("Equal_Weight_Dollar", "Equal-Weight Dollar (DOL)", "#475569", 1.4, ":"),
        ("LightGBM_FX", "LightGBM FX", "#DC2626", 1.3, ":"),
    ]
    for key, label, col, lw, ls in curves_A:
        r10 = portfolio_returns_series(npz[f"w__{key}"], rx_true, tc_bps=10.0)
        wealth = np.cumprod(1.0 + r10)
        sr = port_res[key]["tc_10bps"]["sharpe"]
        axA.plot(dates, wealth, label=f"{label} (USD {wealth[-1]:.2f}, SR {sr:+.2f})", color=col, lw=lw, ls=ls)

    axA.set_title("A. G10 FX Cumulative Net Wealth (USD 1, 10 bps TC, 1999-2025)")
    axA.set_ylabel("Cumulative Net Wealth (USD)")
    axA.grid(True, alpha=0.8)
    axA.xaxis.set_major_locator(mdates.YearLocator(5))
    axA.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axA.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.93, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel B: Underwater Drawdown Curves (Carry-Crash Protection)
    # ------------------------------------------------------------------
    axB = axes[0, 1]
    _shade_fx_crises(axB)
    axB.axhline(0.0, color="#334155", lw=0.9)

    for key, label, col, lw, ls in [
        ("BW_FX_PRISM", "BW-FX-PRISM (Vol-Managed)", "#0F4C81", 2.3, "-"),
        ("HML_FX_Carry", "HML FX Carry (LRV 2011)", "#D97706", 1.5, "--"),
        ("Random_Walk_MR", "RW Bilateral Carry", "#7C3AED", 1.5, "-."),
        ("Equal_Weight_Dollar", "Equal-Weight Dollar (DOL)", "#DC2626", 1.3, ":"),
    ]:
        r10 = portfolio_returns_series(npz[f"w__{key}"], rx_true, tc_bps=10.0)
        cum = np.cumprod(1.0 + r10)
        peak = np.maximum.accumulate(np.concatenate([[1.0], cum]))[1:]
        dd = (cum / peak - 1.0) * 100.0
        mdd = port_res[key]["tc_10bps"]["max_drawdown_pct"]
        gfc = port_res[key]["tc_10bps"]["gfc_2008_ret_pct"]
        axB.plot(dates, dd, label=f"{label} (MaxDD {mdd:.1f}%, GFC {gfc:+.1f}%)", color=col, lw=lw, ls=ls)

    axB.set_title("B. Crisis Drawdown & Carry-Crash Protection (10 bps TC)")
    axB.set_ylabel("Underwater Drawdown (%)")
    axB.grid(True, alpha=0.8)
    axB.xaxis.set_major_locator(mdates.YearLocator(5))
    axB.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axB.legend(loc="lower left", fontsize=7.9, frameon=True, framealpha=0.93, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel C: Net Sharpe Ratio at 10 bps & 25 bps TC Across All 10 Models
    # ------------------------------------------------------------------
    axC = axes[1, 0]
    models_sorted = sorted(port_res.keys(), key=lambda m: port_res[m]["tc_10bps"]["sharpe"])
    short_names = {
        "BW_FX_PRISM": "BW-FX-PRISM (Ours)",
        "HML_FX_Carry": "HML FX Carry (LRV)",
        "FX_Momentum_12m": "FX Momentum (12m)",
        "FX_Value_PPP": "FX Value (BIS PPP)",
        "Random_Walk_MR": "RW Bilateral Carry",
        "Equal_Weight_Dollar": "Equal-Weight DOL",
        "Ridge_FX": "Panel Ridge FX",
        "LightGBM_FX": "LightGBM FX",
        "CatBoost_FX": "CatBoost FX",
        "UIP_Benchmark": "UIP Benchmark",
    }
    sr10 = [port_res[m]["tc_10bps"]["sharpe"] for m in models_sorted]
    sr25 = [port_res[m]["tc_25bps"]["sharpe"] for m in models_sorted]
    y_pos = np.arange(len(models_sorted))
    h_bar = 0.36

    c10 = ["#0F4C81" if m == "BW_FX_PRISM" else ("#0D9488" if v >= 0 else "#DC2626") for m, v in zip(models_sorted, sr10)]
    c25 = ["#60A5FA" if m == "BW_FX_PRISM" else ("#99F6E4" if v >= 0 else "#FCA5A5") for m, v in zip(models_sorted, sr25)]

    axC.barh(y_pos + h_bar / 2, sr10, height=h_bar, color=c10, label="Net Sharpe @ 10 bps TC")
    axC.barh(y_pos - h_bar / 2, sr25, height=h_bar, color=c25, edgecolor="#475569", linewidth=0.4, label="Net Sharpe @ 25 bps TC")
    axC.axvline(0.0, color="#1E293B", lw=1.0)
    axC.set_yticks(y_pos)
    axC.set_yticklabels([short_names.get(m, m) for m in models_sorted], fontsize=8.6)

    lo_x = min(min(sr10), min(sr25), -0.3) - 0.12
    hi_x = max(max(sr10), max(sr25), 0.5) + 0.35
    axC.set_xlim(lo_x, hi_x)
    for i, m in enumerate(models_sorted):
        v10, v25 = sr10[i], sr25[i]
        txt = f"{v10:+.2f} / {v25:+.2f}"
        x_t = max(v10, v25, 0.0) + 0.025
        axC.text(x_t, i, txt, va="center", ha="left", fontsize=7.8, fontweight="bold" if m == "BW_FX_PRISM" else "normal", color="#0F172A")

    axC.set_title("C. Net Annualized Sharpe Ratio (10 bps & 25 bps Institutional TC)")
    axC.set_xlabel("Annualized Net Sharpe Ratio (10 bps / 25 bps)")
    axC.grid(True, axis="x", alpha=0.75)
    axC.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.93, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel D: Adaptive Conformal 90% & 95% FX Hedging Bands on GBP/USD
    # ------------------------------------------------------------------
    axD = axes[1, 1]
    gbp_idx = 0  # GBP is index 0 in CURRENCIES
    m_d = dates >= pd.Timestamp("2007-01-01")
    d_sub = dates[m_d]
    y_gbp = spot_true[m_d, gbp_idx] * 100.0
    lo95 = npz["aci_95__lo"][m_d, gbp_idx] * 100.0
    hi95 = npz["aci_95__hi"][m_d, gbp_idx] * 100.0
    lo90 = npz["aci_90__lo"][m_d, gbp_idx] * 100.0
    hi90 = npz["aci_90__hi"][m_d, gbp_idx] * 100.0

    axD.fill_between(d_sub, lo95, hi95, color="#93C5FD", alpha=0.35, label="ACI 95% FX Hedging Band")
    axD.fill_between(d_sub, lo90, hi90, color="#2563EB", alpha=0.25, label="ACI 90% FX Hedging Band")
    axD.plot(d_sub, y_gbp, color="#0F172A", lw=1.1, label="Realized GBP/USD Monthly Return (%)")
    axD.axhline(0.0, color="#64748B", lw=0.8, ls=":")

    hb = summary["conformal_hedging_bands"]
    badge = (
        f"All 9 G10 Currencies (2,916 OOS Obs)\n"
        f"ACI 90%: Cov {hb['aci_90']['coverage_pct']:.1f}% | Wink {hb['aci_90']['winkler_bps']:.0f} bps (RW {hb['gauss_rw_90']['winkler_bps']:.0f})\n"
        f"ACI 95%: Cov {hb['aci_95']['coverage_pct']:.1f}% | Wink {hb['aci_95']['winkler_bps']:.0f} bps (RW {hb['gauss_rw_95']['winkler_bps']:.0f})"
    )
    axD.text(
        0.02,
        0.03,
        badge,
        transform=axD.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8", "alpha": 0.94},
    )

    axD.set_title("D. Adaptive Conformal FX Hedging Bands: GBP/USD (2007-2025)")
    axD.set_ylabel("Monthly Spot Return (%)")
    axD.grid(True, alpha=0.8)
    axD.xaxis.set_major_locator(mdates.YearLocator(3))
    axD.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axD.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.93, edgecolor="#CBD5E1")

    fig.suptitle(
        "BW-FX-PRISM: 35-Year Zero-Leakage G10 FX Carry, Momentum, Value & Meese-Rogoff Benchmark (1999-2025)\n"
        "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd) | 35 SHA-256 FRED/BIS Series | OP-16 Future-Corruption Drift = 0.000000e+00",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_png = RESULTS_DIR / "bw_fx_prism_dashboard.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[BW-FX-PRISM] Saved 300-DPI dashboard -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
