"""
Econometric & Portfolio Evaluation Metrics for BW-FX-PRISM:
  - Cross-Sectional Currency Allocation Net Performance (at 0, 10, and 25 bps proportional TC):
    Annualized Net Return, Volatility, Sharpe, Sortino, Max Drawdown, Crisis Drawdown
    (2008 GFC, 2011 Euro Crisis, 2015 SNB, 2020 COVID, 2022-24 USD Surge), CER (gamma=3),
    and Ledoit-Wolf (2008 JEF) Sharpe Difference / Jobson-Korkie-Memmel z-test
  - Spot-Return Forecasting Accuracy vs Meese-Rogoff (1983 JIE) Random Walk:
    Cross-Currency Pooled RMSE (bps/mo), Relative RMSE vs RW, Directional Hit Rate (%),
    Diebold-Mariano p-value vs Meese-Rogoff RW
  - Conformal FX Hedging Interval Bands (90% and 95%):
    Empirical Coverage (%) and Winkler Interval Score (bps)

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats


def evaluate_fx_portfolio(
    weights: np.ndarray,
    rx_true: np.ndarray,
    yms: np.ndarray,
    tc_bps: float = 10.0,
    gamma: float = 3.0,
) -> Dict[str, float]:
    """
    Evaluate a monthly G10 currency allocation strategy with exact proportional
    rebalancing transaction costs:
        r_p,t = sum_i w_{t,i} * rx_{t,i} - (tc_bps / 10000) * sum_i |w_{t,i} - w_{t-1,i}|
    """
    T, N = weights.shape
    tc_rate = tc_bps / 10000.0
    port_ret = np.empty(T, dtype=np.float64)
    to_arr = np.empty(T, dtype=np.float64)

    w_prev = np.zeros(N, dtype=np.float64)
    for t in range(T):
        to = float(np.sum(np.abs(weights[t] - w_prev))) if t > 0 else float(np.sum(np.abs(weights[t])))
        to_arr[t] = to
        port_ret[t] = float(np.dot(weights[t], rx_true[t]) - tc_rate * to)
        w_prev = weights[t]

    ann_ret = float(12.0 * np.mean(port_ret))
    ann_vol = float(np.sqrt(12.0) * np.std(port_ret, ddof=1))
    sharpe = float(ann_ret / max(ann_vol, 1e-8))

    downside = np.minimum(port_ret, 0.0)
    down_vol = float(np.sqrt(12.0) * np.sqrt(np.mean(downside ** 2)))
    sortino = float(ann_ret / max(down_vol, 1e-8))

    ann_cer = float(12.0 * (np.mean(port_ret) - 0.5 * gamma * np.var(port_ret, ddof=1)))

    cum = np.cumprod(1.0 + port_ret)
    peak = np.maximum.accumulate(np.concatenate([[1.0], cum]))[1:]
    dd = cum / peak - 1.0
    max_dd = float(np.min(dd))

    # Canonical FX crisis windows: GFC 2008-08..2009-03, Euro 2011-05..2012-07,
    # SNB 2015-01, COVID 2020-02..2020-04, 2022 USD Surge 2022-01..2022-10
    gfc_m = (yms >= "2008-07") & (yms <= "2009-03")
    gfc_cum = float(np.prod(1.0 + port_ret[gfc_m]) - 1.0) if np.any(gfc_m) else 0.0
    covid_m = (yms >= "2020-02") & (yms <= "2020-04")
    covid_cum = float(np.prod(1.0 + port_ret[covid_m]) - 1.0) if np.any(covid_m) else 0.0
    usd22_m = (yms >= "2022-01") & (yms <= "2022-10")
    usd22_cum = float(np.prod(1.0 + port_ret[usd22_m]) - 1.0) if np.any(usd22_m) else 0.0

    # Worst crisis drawdown across all crisis months
    crisis_m = gfc_m | ((yms >= "2011-05") & (yms <= "2012-07")) | (yms == "2015-01") | covid_m | usd22_m
    crisis_min_dd = float(np.min(dd[crisis_m])) if np.any(crisis_m) else max_dd

    return {
        "ann_ret_pct": ann_ret * 100.0,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "ann_cer_pct": ann_cer * 100.0,
        "max_drawdown_pct": max_dd * 100.0,
        "crisis_drawdown_pct": crisis_min_dd * 100.0,
        "gfc_2008_ret_pct": gfc_cum * 100.0,
        "covid_2020_ret_pct": covid_cum * 100.0,
        "usd_surge_2022_ret_pct": usd22_cum * 100.0,
        "annual_turnover_pct": float(np.mean(to_arr) * 12.0 * 100.0),
        "terminal_wealth_usd": float(cum[-1]),
    }


def portfolio_returns_series(weights: np.ndarray, rx_true: np.ndarray, tc_bps: float = 10.0) -> np.ndarray:
    T, N = weights.shape
    tc_rate = tc_bps / 10000.0
    out = np.empty(T, dtype=np.float64)
    w_prev = np.zeros(N, dtype=np.float64)
    for t in range(T):
        to = float(np.sum(np.abs(weights[t] - w_prev))) if t > 0 else float(np.sum(np.abs(weights[t])))
        out[t] = float(np.dot(weights[t], rx_true[t]) - tc_rate * to)
        w_prev = weights[t]
    return out


def sharpe_diff_test(r_a: np.ndarray, r_b: np.ndarray) -> Dict[str, float]:
    """
    Jobson-Korkie (1981) / Memmel (2003) asymptotic z-test for Sharpe Ratio difference
    (H0: SR_a == SR_b, two-sided p-value).
    """
    n = len(r_a)
    ma, mb = float(np.mean(r_a)), float(np.mean(r_b))
    sa, sb = float(np.std(r_a, ddof=1)), float(np.std(r_b, ddof=1))
    if sa < 1e-12 or sb < 1e-12:
        return {"z_stat": 0.0, "p_value_two_sided": 1.0}
    rho = float(np.corrcoef(r_a, r_b)[0, 1])
    sra, srb = ma / sa, mb / sb
    theta = (1.0 / n) * (2.0 * (1.0 - rho) + 0.5 * (sra ** 2 + srb ** 2 - 2.0 * sra * srb * (rho ** 2)))
    if theta <= 1e-15:
        return {"z_stat": 0.0, "p_value_two_sided": 1.0}
    z = float((sra - srb) / np.sqrt(theta))
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {"z_stat": z, "p_value_two_sided": p}


def evaluate_spot_forecasts(
    spot_true: np.ndarray,
    spot_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Meese-Rogoff (1983 JIE) out-of-sample spot-return forecast evaluation
    against the zero-change Random Walk (spot_rw == 0.0).
    """
    err = spot_true - spot_pred
    err_rw = spot_true  # RW predicts 0.0 spot return
    rmse_bps = float(np.sqrt(np.mean(err ** 2)) * 10000.0)
    rw_rmse_bps = float(np.sqrt(np.mean(err_rw ** 2)) * 10000.0)
    rel_rw = float(rmse_bps / max(rw_rmse_bps, 1e-12))

    # Cross-currency monthly average squared error loss differential for Diebold-Mariano test
    d_t = np.mean(err_rw ** 2, axis=1) - np.mean(err ** 2, axis=1)
    se_d = float(np.std(d_t, ddof=1) / np.sqrt(len(d_t)))
    if se_d < 1e-18:
        dm_stat, dm_p = 0.0, 1.0
    else:
        dm_stat = float(np.mean(d_t) / se_d)
        dm_p = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))

    # Directional hit rate (excluding exact zero predictions)
    nz = np.abs(spot_pred) > 1e-12
    hit_rate = float(np.mean(np.sign(spot_pred[nz]) == np.sign(spot_true[nz])) * 100.0) if np.any(nz) else 50.0

    # Cross-sectional R^2_OOS (%) vs Meese-Rogoff RW
    r2_oos = float(100.0 * (1.0 - np.sum(err ** 2) / max(np.sum(err_rw ** 2), 1e-15)))

    return {
        "rmse_bps": rmse_bps,
        "rel_rw_rmse": rel_rw,
        "r2_oos_vs_rw_pct": r2_oos,
        "directional_hit_pct": hit_rate,
        "dm_stat_vs_rw": dm_stat,
        "dm_p_two_sided": dm_p,
    }


def evaluate_conformal_bands(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float,
) -> Dict[str, float]:
    """Evaluate empirical coverage (%) and Winkler interval score (bps) across (T, N)."""
    covered = (y_true >= lo) & (y_true <= hi)
    cov_pct = float(np.mean(covered) * 100.0)
    width = hi - lo
    pen_lo = (2.0 / alpha) * np.maximum(lo - y_true, 0.0)
    pen_hi = (2.0 / alpha) * np.maximum(y_true - hi, 0.0)
    winkler_bps = float(np.mean(width + pen_lo + pen_hi) * 10000.0)
    mean_width_bps = float(np.mean(width) * 10000.0)
    return {
        "coverage_pct": cov_pct,
        "nominal_pct": (1.0 - alpha) * 100.0,
        "coverage_err_pp": abs(cov_pct - (1.0 - alpha) * 100.0),
        "winkler_bps": winkler_bps,
        "mean_width_bps": mean_width_bps,
    }
