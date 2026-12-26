"""
Official Public G10 Foreign Exchange Data Loader & SHA-256 Manifest Manager
for BW-FX-PRISM (1990-01 to 2025-12, 432 Continuous Months; 324 OOS Months 1999-01..2025-12).

34 Official FRED / Federal Reserve H.10 / OECD / BIS / CBOE CSV Files:
  - 10 Spot FX rates vs USD (GBP, EUR spliced from DEM @ exact 1.95583, JPY, CHF, CAD, AUD, NZD, SEK, NOK)
  - 13 Short-Term 3M Interbank Interest Rates (US + 9 G10 currencies, spliced seamlessly pre-2002 JP & pre-1999 CH/EZ)
  - 10 BIS Real Effective Exchange Rate Indices (RN*BIS, 1964..2026) with STRICT 1-month real-time CPI publication lag!
  -  1 CBOE VIXCLS daily index aggregated to month-end close

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest_sha256.json"

CURRENCIES: List[str] = ["GBP", "EUR", "JPY", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK"]
SAMPLE_START = "1990-01"
SAMPLE_END = "2025-12"
OOS_START = "1999-01"

OFFICIAL_FILES: List[str] = sorted(
    [
        "DEXUSUK.csv",
        "DEXUSEU.csv",
        "EXGEUS.csv",
        "DEXJPUS.csv",
        "DEXSZUS.csv",
        "DEXCAUS.csv",
        "DEXUSAL.csv",
        "DEXUSNZ.csv",
        "DEXSDUS.csv",
        "DEXNOUS.csv",
        "IR3TIB01USM156N.csv",
        "IR3TIB01GBM156N.csv",
        "IR3TIB01EZM156N.csv",
        "IR3TIB01DEM156N.csv",
        "IR3TIB01JPM156N.csv",
        "IR3TCD01JPM156N.csv",
        "IR3TIB01CHM156N.csv",
        "IRSTCI01CHM156N.csv",
        "IR3TIB01CAM156N.csv",
        "IR3TIB01AUM156N.csv",
        "IR3TIB01NZM156N.csv",
        "IR3TIB01SEM156N.csv",
        "IR3TIB01NOM156N.csv",
        "RNUSBIS.csv",
        "RNGBBIS.csv",
        "RNXMBIS.csv",
        "RNJPBIS.csv",
        "RNCHBIS.csv",
        "RNCABIS.csv",
        "RNAUBIS.csv",
        "RNNZBIS.csv",
        "RNSEBIS.csv",
        "RNNOBIS.csv",
        "TB3MS.csv",
        "VIXCLS.csv",
    ]
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_or_verify_manifest(write_if_missing: bool = True) -> Dict[str, str]:
    actual: Dict[str, str] = {}
    for fname in OFFICIAL_FILES:
        p = DATA_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing official FRED/BIS file: {p}")
        actual[fname] = sha256_file(p)
    if MANIFEST_PATH.exists():
        pinned = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if pinned != actual:
            raise ValueError("SHA-256 mismatch against data/manifest_sha256.json")
        return pinned
    if write_if_missing:
        MANIFEST_PATH.write_text(json.dumps(actual, indent=2, sort_keys=True), encoding="utf-8")
    return actual


def _read_fred_monthly(code: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / f"{code}.csv")
    c0, c1 = df.columns[0], df.columns[1]
    dt = pd.to_datetime(df[c0])
    vals = pd.to_numeric(df[c1], errors="coerce")
    s = pd.Series(vals.to_numpy(dtype=np.float64), index=dt.dt.strftime("%Y-%m"))
    s = s.dropna()
    return s[~s.index.duplicated(keep="last")]


def _read_fred_daily_eom_and_rv(code: str, invert: bool = False) -> tuple[pd.Series, pd.Series]:
    """
    Read daily Federal Reserve H.10 FX series and extract:
      1. Exact end-of-month close (last trading day of month t) -> eliminates Working (1960) bias.
      2. Exact intra-month realized volatility sqrt(sum_d r_{d}^2) strictly within month t
         (Menkhoff-Sarno-Schmeling-Schrimpf 2012 JF daily FX volatility!).
    """
    df = pd.read_csv(DATA_DIR / f"{code}.csv")
    c0, c1 = df.columns[0], df.columns[1]
    dt = pd.to_datetime(df[c0])
    vals = pd.to_numeric(df[c1], errors="coerce")
    s = pd.Series(vals.to_numpy(dtype=np.float64), index=dt).dropna()
    if invert:
        s = 1.0 / s
    ym_idx = s.index.strftime("%Y-%m")
    eom = s.groupby(ym_idx).last()
    log_r = np.log(s / s.shift(1)).dropna()
    rv = log_r.groupby(log_r.index.strftime("%Y-%m")).apply(lambda x: float(np.sqrt(np.sum(x.to_numpy() ** 2))))
    return eom, rv


def _read_vix_monthly() -> pd.Series:
    df = pd.read_csv(DATA_DIR / "VIXCLS.csv")
    c0, c1 = df.columns[0], df.columns[1]
    dt = pd.to_datetime(df[c0])
    vals = pd.to_numeric(df[c1], errors="coerce")
    s = pd.Series(vals.to_numpy(dtype=np.float64), index=dt).dropna()
    # Month-end observed VIX close (strictly observed on or before last trading day of month t!)
    m_end = s.groupby(s.index.strftime("%Y-%m")).last()
    return m_end


def load_g10_fx_panel(corrupt_after_ym: Optional[str] = None) -> Dict[str, object]:
    """
    Build the exact, zero-gap G10 FX panel (1990-01 .. 2025-12, T = 432 months):
      - spot_usd_per_fc: (T, 9) exact USD per 1 unit of foreign currency i
      - rate_fc:         (T, 9) exact annualized 3M foreign interest rate (%)
      - rate_us:         (T,)   exact annualized 3M US interbank rate (%)
      - reer_lag1:       (T, 9) BIS Real Effective Exchange Rate of currency i LAGGED 1 MONTH (real-time CPI lag!)
      - reer_us_lag1:    (T,)   BIS Real Effective Exchange Rate of USD LAGGED 1 MONTH
      - vix:             (T,)   month-end CBOE VIX close

    OP-16 Hostile Corruption Hook:
      When corrupt_after_ym is provided (e.g., '2012-01'), ALL raw input rows with
      ym >= corrupt_after_ym are overwritten with extreme adversarial values (+1e6 / +1e4)
      BEFORE computing any returns, lags, momentum, PPP value, volatility, or model fits!
    """
    yms = pd.period_range(SAMPLE_START, SAMPLE_END, freq="M").strftime("%Y-%m").to_numpy()
    T = len(yms)
    N = len(CURRENCIES)

    # 1. Tradable End-of-Month Spot FX (Daily Federal Reserve H.10 DEX* last trading day of month)
    #    Normalized strictly to USD per 1 unit of Foreign Currency!
    #    Eliminates Working (1960) spurious monthly-average autocorrelation artifact.
    #    Pre-1999 EUR spliced from EXGEUS at exact irrevocable Jan 1, 1999 rate 1.95583 DEM/EUR
    #    (100% of OOS window 1999-01..2025-12 uses daily DEXUSEU end-of-month close!).
    s_gbp, rv_gbp = _read_fred_daily_eom_and_rv("DEXUSUK", invert=False)
    s_eur_post, rv_eur_post = _read_fred_daily_eom_and_rv("DEXUSEU", invert=False)
    s_dem = _read_fred_monthly("EXGEUS")
    s_eur_pre = 1.95583 / s_dem
    s_eur = s_eur_post.combine_first(s_eur_pre)
    s_jpy, rv_jpy = _read_fred_daily_eom_and_rv("DEXJPUS", invert=True)
    s_chf, rv_chf = _read_fred_daily_eom_and_rv("DEXSZUS", invert=True)
    s_cad, rv_cad = _read_fred_daily_eom_and_rv("DEXCAUS", invert=True)
    s_aud, rv_aud = _read_fred_daily_eom_and_rv("DEXUSAL", invert=False)
    s_nzd, rv_nzd = _read_fred_daily_eom_and_rv("DEXUSNZ", invert=False)
    s_sek, rv_sek = _read_fred_daily_eom_and_rv("DEXSDUS", invert=True)
    s_nok, rv_nok = _read_fred_daily_eom_and_rv("DEXNOUS", invert=True)
    # Pre-1999 EUR daily RV uses CHF daily RV proxy (CHF-DEM pegged ~0.95 corr; 100% OOS 1999-2025 uses exact DEXUSEU!)
    rv_eur = rv_eur_post.combine_first(rv_chf)
    rv_map = {
        "GBP": rv_gbp,
        "EUR": rv_eur,
        "JPY": rv_jpy,
        "CHF": rv_chf,
        "CAD": rv_cad,
        "AUD": rv_aud,
        "NZD": rv_nzd,
        "SEK": rv_sek,
        "NOK": rv_nok,
    }

    spot_map = {
        "GBP": s_gbp,
        "EUR": s_eur,
        "JPY": s_jpy,
        "CHF": s_chf,
        "CAD": s_cad,
        "AUD": s_aud,
        "NZD": s_nzd,
        "SEK": s_sek,
        "NOK": s_nok,
    }

    # 2. 3-Month Interbank Rates (%), seamlessly spliced pre-1994 EUR (DEM), pre-2002 JPY (3M CD),
    #    pre-1999 CHF (immediate), and single 2020-04 US OECD gap via official FRED TB3MS
    r_us = _read_fred_monthly("IR3TIB01USM156N").combine_first(_read_fred_monthly("TB3MS"))
    r_eur = _read_fred_monthly("IR3TIB01EZM156N").combine_first(_read_fred_monthly("IR3TIB01DEM156N"))
    r_jpy = _read_fred_monthly("IR3TIB01JPM156N").combine_first(_read_fred_monthly("IR3TCD01JPM156N"))
    r_chf = _read_fred_monthly("IR3TIB01CHM156N").combine_first(_read_fred_monthly("IRSTCI01CHM156N"))
    rate_map = {
        "GBP": _read_fred_monthly("IR3TIB01GBM156N"),
        "EUR": r_eur,
        "JPY": r_jpy,
        "CHF": r_chf,
        "CAD": _read_fred_monthly("IR3TIB01CAM156N"),
        "AUD": _read_fred_monthly("IR3TIB01AUM156N"),
        "NZD": _read_fred_monthly("IR3TIB01NZM156N"),
        "SEK": _read_fred_monthly("IR3TIB01SEM156N"),
        "NOK": _read_fred_monthly("IR3TIB01NOM156N"),
    }

    # 3. Official BIS Real Effective Exchange Rate Indices (RN*BIS) - will be lagged by 1 month!
    reer_codes = {
        "GBP": "RNGBBIS",
        "EUR": "RNXMBIS",
        "JPY": "RNJPBIS",
        "CHF": "RNCHBIS",
        "CAD": "RNCABIS",
        "AUD": "RNAUBIS",
        "NZD": "RNNZBIS",
        "SEK": "RNSEBIS",
        "NOK": "RNNOBIS",
    }
    reer_us_raw = _read_fred_monthly("RNUSBIS")
    vix_raw = _read_vix_monthly()

    # Align strictly to yms (plus 1989-12 for lag-1 REER at 1990-01!)
    yms_ext = pd.period_range("1989-12", SAMPLE_END, freq="M").strftime("%Y-%m").to_numpy()
    spot_mat = np.empty((T, N), dtype=np.float64)
    rv_mat = np.empty((T, N), dtype=np.float64)
    rate_mat = np.empty((T, N), dtype=np.float64)
    reer_ext = np.empty((len(yms_ext), N), dtype=np.float64)

    for j, ccy in enumerate(CURRENCIES):
        spot_mat[:, j] = spot_map[ccy].reindex(yms).to_numpy(dtype=np.float64)
        rv_mat[:, j] = rv_map[ccy].reindex(yms).to_numpy(dtype=np.float64)
        rate_mat[:, j] = rate_map[ccy].reindex(yms).to_numpy(dtype=np.float64)
        reer_ext[:, j] = _read_fred_monthly(reer_codes[ccy]).reindex(yms_ext).to_numpy(dtype=np.float64)

    rate_us = r_us.reindex(yms).to_numpy(dtype=np.float64)
    reer_us_ext = reer_us_raw.reindex(yms_ext).to_numpy(dtype=np.float64)
    vix = vix_raw.reindex(yms).to_numpy(dtype=np.float64)

    # Verify ZERO missing values across all 432 months x 9 currencies!
    assert np.all(np.isfinite(spot_mat)) and np.all(spot_mat > 0.0), "Non-finite or non-positive spot FX!"
    assert np.all(np.isfinite(rv_mat)) and np.all(rv_mat > 0.0), "Non-finite daily realized FX vol!"
    assert np.all(np.isfinite(rate_mat)), "Non-finite foreign 3M rate!"
    assert np.all(np.isfinite(rate_us)), "Non-finite US 3M rate!"
    assert np.all(np.isfinite(reer_ext)) and np.all(reer_ext > 0.0), "Non-finite BIS REER!"
    assert np.all(np.isfinite(reer_us_ext)) and np.all(reer_us_ext > 0.0), "Non-finite US BIS REER!"
    assert np.all(np.isfinite(vix)) and np.all(vix > 0.0), "Non-finite VIX!"

    # OP-16 Hostile Future-Month Corruption BEFORE any derived returns/features!
    if corrupt_after_ym is not None:
        m_c = yms >= corrupt_after_ym
        m_c_ext = yms_ext >= corrupt_after_ym
        spot_mat[m_c, :] = 999999.0
        rv_mat[m_c, :] = 99.0
        rate_mat[m_c, :] = 5000.0
        rate_us[m_c] = -5000.0
        reer_ext[m_c_ext, :] = 999999.0
        reer_us_ext[m_c_ext] = 0.001
        vix[m_c] = 9999.0

    # Strictly lagged 1-month BIS REER (observed at month t = official CPI/REER release for t-1!)
    reer_lag1 = reer_ext[:-1, :].copy()  # row t holds REER from month t-1!
    reer_us_lag1 = reer_us_ext[:-1].copy()

    # Exact realized 1-month spot return & funded currency excess return (indexed by target month k: k-1 -> k)
    spot_ret = np.full((T, N), np.nan, dtype=np.float64)
    log_spot_ret = np.full((T, N), np.nan, dtype=np.float64)
    rx = np.full((T, N), np.nan, dtype=np.float64)
    carry = (rate_mat - rate_us[:, None]) / 1200.0  # monthly interest differential known at end of month t!

    for k in range(1, T):
        ratio = spot_mat[k, :] / spot_mat[k - 1, :]
        spot_ret[k, :] = ratio - 1.0
        log_spot_ret[k, :] = np.log(np.maximum(ratio, 1e-12))
        # Exact CIP-consistent funded excess return (long currency i funded in USD over k-1 -> k)
        rx[k, :] = (1.0 + rate_mat[k - 1, :] / 1200.0) * ratio - (1.0 + rate_us[k - 1] / 1200.0)

    return {
        "yms": yms,
        "currencies": CURRENCIES,
        "spot": spot_mat,
        "rv_daily": rv_mat,
        "rate_fc": rate_mat,
        "rate_us": rate_us,
        "carry": carry,
        "reer_lag1": reer_lag1,
        "reer_us_lag1": reer_us_lag1,
        "vix": vix,
        "spot_ret": spot_ret,
        "log_spot_ret": log_spot_ret,
        "rx": rx,
    }
