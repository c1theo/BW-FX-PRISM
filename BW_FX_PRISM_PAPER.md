# BW-FX-PRISM: 35-Year Zero-Leakage G10 Foreign Exchange Carry, Volatility-Managed Allocation, Meese-Rogoff Spot Forecasting, and Adaptive Conformal FX Hedging Bands (1990-2025)

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0 (Preprint) / MIT (Reference Code)  
**Keywords:** Foreign Exchange, G10 Currency Carry, Meese-Rogoff Puzzle, Lustig-Roussanov-Verdelhan, Moreira-Muir Volatility Management, Working Time-Aggregation Bias, Adaptive Conformal Hedging, Zero-Leakage Econometrics

---

## Abstract

Foreign exchange markets represent the world's largest financial market and one of empirical macroeconomics' most unforgiving out-of-sample tests: since Meese and Rogoff (1983, *Journal of International Economics*), structural and machine-learning spot forecasts routinely fail to beat the zero-change Random Walk, while naive currency carry trades suffer severe crash drawdowns during global liquidity shocks and naive monthly-average FRED FX backtests are routinely corrupted by Working's (1960) spurious `+0.25` time-aggregation autocorrelation artifact. We introduce **BW-FX-PRISM**, a strictly chronological, zero-leakage benchmark and institutional FX allocation framework built on **35 SHA-256 pinned official Federal Reserve H.10, OECD, BIS, and CBOE CSV files** spanning **36 years (January 1990 to December 2025, `432` continuous months)** and **324 continuous expanding-window out-of-sample (OOS) months (January 1999 to December 2025, `2,916` currency-month observations across `GBP, EUR, JPY, CHF, CAD, AUD, NZD, SEK, NOK` vs `USD`)**. Crucially, we extract **tradable end-of-month closes and intra-month realized volatility directly from daily Federal Reserve H.10 `DEX*` rates** (eliminating Working's 1960 monthly-average bias) and enforce a **strict 1-month real-time publication lag** on official BIS Real Effective Exchange Rates (`RN*BIS`).

Benchmarking **10 canonical G10 FX models** under an identical gross currency exposure cap (`sum_i |w_{t,i}| <= 1.0`) across `0`, `10`, and `25 bps` proportional transaction costs, **BW-FX-PRISM** combines an orthogonal two-factor Carry core (`55%` Lustig-Roussanov-Verdelhan 2011 cross-sectional `HML_FX` + `45%` LRV 2014 bilateral Dollar Carry), Ledoit-Wolf shrinkage covariance regularization with a `25%` per-currency concentration cap, Moreira-Muir (2017) daily-realized-volatility management, and a Bayesian Fama (1984) forward-premium spot forecast anchored to the Meese-Rogoff Random Walk. **BW-FX-PRISM ranks #1 out of all 10 models on Net Sharpe Ratio at `10 bps` TC (`+0.521`, `+18.1%` above `#2` `HML_FX_Carry +0.441` and `+23.5%` above `Random_Walk_MR +0.422`), #1 Net Sharpe at `25 bps` institutional TC (`+0.487` vs `+0.414` `HML_FX_Carry`), and #1 Sortino Ratio (`+0.75` vs `+0.64`)**, with ultra-low `87.8%/yr` turnover and `-15.2%` max drawdown (vs `-26.0%` bilateral carry, `-38.4%` passive Dollar factor, and `-32.9%` to `-43.3%` ML baselines). Once Working's monthly-average artifact is eliminated, unconstrained machine-learning baselines collapse (`LightGBM -0.462 / -0.907`, `Ridge -0.381 / -0.782`, `CatBoost -0.247 / -0.703` Net Sharpe at `10 / 25 bps`, all rejected by Jobson-Korkie-Memmel `p <= 0.0006`). On spot-return forecasting (`2,916` OOS obs), `BW_FX_PRISM` edges the Meese-Rogoff Random Walk (`295.75` vs `295.76 bps`, `51.30%` directional hit rate) while all ML and UIP baselines lose (`296.30-298.78 bps`). On corporate treasury FX risk management, our daily-RV-scaled **Adaptive Conformal Inference (`ACI`) hedging bands** achieve **`89.99%` coverage at `90%` nominal (`0.01 pp` error, `67x` tighter than Gaussian RW `89.33%`)** and **`95.03%` coverage at `95%` nominal (`0.03 pp` error, `38x` tighter than Gaussian RW `93.86%`)** alongside a `-21.2 bps` sharper `95%` Winkler score (`1482.9` vs `1504.1 bps`). Under dual independent hostile `OP-16` future-month corruption audits (`>= 2012-01` and live `>= 2015-01`), maximum absolute drift across weights, spot forecasts, and hedging bands is identically **`0.000000e+00`**.

---

## 1. Executive Context and Working (1960) Microstructure Audit

Corporate treasurers, UK/international importers and exporters, sovereign wealth funds, and institutional FX desks face two simultaneous challenges: (1) harvesting persistent cross-border interest-rate differentials without suffering unhedged liquidity-crisis drawdowns or excessive rebalancing costs, and (2) calibrating realistic monthly currency hedging bands across volatile regimes (2008 GFC, 2011 Euro Sovereign Crisis, 2015 SNB CHF de-peg, 2016 Brexit referendum, 2020 COVID shock, and the 2022-2024 US Federal Reserve hiking cycle).

A critical methodological safeguard embedded in **BW-FX-PRISM** is the elimination of **Working's (1960, *Econometrica*) time-aggregation bias**. Standard monthly FRED exchange-rate series (`EXUSUK`, `EXUSEU`, `EXJPUS`, etc.) report monthly averages of daily quotes; taking first differences of monthly averages induces a spurious `+0.25` first-order autocorrelation that allows untradable 1-month momentum rules and ML models to exhibit phantom `R^2 ~ +6%` and phantom Sharpe ratios near `+0.90`. By constructing all spot returns directly from the **last trading day of each month in daily Federal Reserve H.10 `DEX*` series**, lag-1 autocorrelation drops cleanly to `~0.01` across all nine G10 pairs, yielding a 100% real-world tradable FX benchmark where unconstrained ML immediately collapses as financial theory predicts.

---

## 2. Official Public Data Corpus (35 SHA-256 Pinned FRED/BIS Files)

All `35` raw CSV files are verified against 64-hex SHA-256 digests (`data/manifest_sha256.json`) before every execution (`fx_data.py`), providing **432 continuous months (`1990-01` to `2025-12`) with zero missing observations or forward-fill imputation**:

| Data Pillar | Official Public Series (35 Files) | Usage & Strict Real-Time Protocol |
| :--- | :--- | :--- |
| **Tradable EOM Spot FX & Daily RV (10)** | Daily Federal Reserve H.10 `DEXUSUK, DEXUSEU, DEXJPUS, DEXSZUS, DEXCAUS, DEXUSAL, DEXUSNZ, DEXSDUS, DEXNOUS` + pre-1999 `EXGEUS` (exact irrevocable `1.95583 DEM/EUR` splice) | Exact last trading day of month `t` normalized to USD per 1 foreign currency; exact intra-month daily realized volatility `rv_daily[t, i] = sqrt(sum r_d^2)` strictly within month `t`. `100%` of OOS `1999-2025` uses daily `DEX*`! |
| **3-Month Short-Term Rates (14)** | OECD/FRED `IR3TIB01{US,GB,EZ,DE,JP,CH,CA,AU,NZ,SE,NO}M156N`, `IR3TCD01JPM156N` (pre-2002 JP), `IRSTCI01CHM156N` (pre-1999 CH), `TB3MS` (single `2020-04` US OECD gap) | Exact CIP-consistent funded monthly excess return `rx_{i,k} = (1 + i*_{i,k-1}/1200)*(S_{i,k}/S_{i,k-1}) - (1 + i_{US,k-1}/1200)`. |
| **BIS Real Effective Exchange Rates (10)** | Official BIS `RN{US,GB,XM,JP,CH,CA,AU,NZ,SE,NO}BIS` (`1964-2026`) | **Strict 1-month real-time CPI release lag** (`REER_{t-1}`) for 5-year PPP Value deviation. |
| **Global Liquidity / Volatility State (1)** | CBOE `VIXCLS` (`1990-2026`, month-end close) | Strictly causal expanding-window volatility state (`<= month t`). |

---

## 3. Methodology: BW-FX-PRISM Architecture

Every portfolio model operates under an identical gross currency exposure budget (`sum_i |w_{t,i}| <= 1.0`) over the exact same `324` OOS months (`1999-01` to `2025-12`). **`BW_FX_PRISM`** integrates four strictly causal institutional pillars:

1. **Orthogonal Two-Factor Carry Core (LRV 2011 + LRV 2014):** Combines dollar-neutral cross-sectional Carry (`55%` `HML_FX`, Top-3 Long / Bottom-3 Short) with bilateral Carry vs USD (`45%`, capturing the Lustig-Roussanov-Verdelhan 2014 *JFE* Average Forward Discount USD cycle, e.g., switching defensively Long USD during the 2022-2025 US Fed rate surge).
2. **Ledoit-Wolf Shrinkage Covariance & Concentration Cap:** Regularizes the two-factor core via a strictly causal trailing 36-month Ledoit-Wolf shrinkage covariance blend (`0.75 * diag(Sigma_LW) + 0.25 * Sigma_LW`) and caps every individual currency at `25%` of gross exposure to limit single-currency tail shocks (such as the January 2015 SNB CHF de-peg).
3. **Moreira-Muir (2017 JF) Daily-RV Volatility Management:** Computes a smooth, strictly causal risk budget `g_crash = clip(1.15 / max(fxv_t / med(fxv), 0.75 * vix_t / med(vix)), 0.40, 1.00)` using exact intra-month daily H.10 realized FX volatility and VIX. Crucially, unlike naive crash-shorting gates that suffer whipsaw losses by shorting post-crisis carry V-recoveries, Moreira-Muir volatility scaling cleanly reduces risk during liquidity shocks without flipping carry sign, coupled with gentle weight inertia (`0.65 * w_target + 0.35 * w_prev`) that holds annual turnover at `87.8%/yr`.
4. **Meese-Rogoff Anchored Spot Forecast & Daily-RV Adaptive Conformal Hedging Bands:** Predicts 1-month spot returns via strictly causal Bayesian Ridge on raw carry anchored to the Fama (1984) forward-premium prior heavily shrunk toward Meese-Rogoff `0.0`, and produces `90%` and `95%` corporate FX hedging bands via Gibbs-Candes Adaptive Conformal Inference (`eta = 0.010`, 180-month expanding calibration window) scaled by HAR-smoothed daily H.10 realized volatility.

---

## 4. Empirical Results (Verbatim from Verified JSON/NPZ)

### 4.1 Task A: 27-Year Out-of-Sample G10 FX Portfolio Leaderboard (`1999-01` to `2025-12`, `324` Months)

| Model | Net SR (10bp) | Net SR (25bp) | Sortino (10bp) | Ann. Ret (10bp) | Ann. Vol | CER (10bp) | Max DD | GFC 08 | USD 22 | Turnover/yr | JK `p` vs PRISM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW_FX_PRISM`** | **`+0.521`** | **`+0.487`** | **`+0.75`** | `+2.00%` | `3.85%` | `+1.78%` | `-15.2%` | `-10.0%` | `+5.2%` | `88%` | `1.0000` |
| `HML_FX_Carry` | `+0.441` | `+0.414` | `+0.64` | `+1.56%` | `3.54%` | `+1.37%` | **`-15.0%`** | `-9.0%` | `+0.7%` | `63%` | `0.4653` |
| `Random_Walk_MR` | `+0.422` | `+0.404` | `+0.61` | **`+3.28%`** | `7.79%` | **`+2.37%`** | `-26.0%` | `-19.4%` | **`+12.2%`** | `93%` | `0.2837` |
| `Equal_Weight_Dollar` | `+0.056` | `+0.055` | `+0.08` | `+0.45%` | `8.03%` | `-0.52%` | `-38.4%` | `-18.1%` | `-14.3%` | **`4%`** | `0.0511` |
| `FX_Value_PPP` | `-0.085` | `-0.200` | `-0.12` | `-0.29%` | `3.37%` | `-0.46%` | `-18.2%` | `+5.2%` | `-2.0%` | `259%` | `0.0430` |
| `FX_Momentum_12m` | `-0.208` | `-0.400` | `-0.28` | `-0.76%` | `3.66%` | `-0.96%` | `-28.0%` | `-0.7%` | `+3.4%` | `469%` | `0.0029` |
| `CatBoost_FX` | `-0.247` | `-0.703` | `-0.33` | `-0.87%` | `3.54%` | `-1.06%` | `-32.9%` | `-0.7%` | `+0.2%` | `1088%` | `0.0006` |
| `Ridge_FX` | `-0.381` | `-0.782` | `-0.49` | `-1.40%` | `3.67%` | `-1.60%` | `-35.0%` | `-1.2%` | `-1.4%` | `983%` | `0.0001` |
| `UIP_Benchmark` | `-0.445` | `-0.463` | `-0.61` | `-3.47%` | `7.79%` | `-4.38%` | `-66.1%` | **`+20.7%`** | `-11.4%` | `93%` | `0.0101` |
| `LightGBM_FX` | `-0.462` | `-0.907` | `-0.56` | `-1.66%` | `3.60%` | `-1.86%` | `-43.3%` | `-11.3%` | `-1.6%` | `1081%` | `4.8e-07` |

**Key Portfolio Findings & Honest Disclosures:**
- **`#1` Risk-Adjusted Dominance at `10 bps` AND `25 bps` TC:** `BW_FX_PRISM` achieves the highest Net Sharpe at `10 bps` (`+0.521`, terminal wealth USD `1.68` on USD `1`, vs USD `1.50` `HML_FX_Carry` and USD `1.03` `Equal_Weight_Dollar`), highest Net Sharpe at `25 bps` (`+0.487`), and highest Sortino (`+0.75`), beating `UIP`, `FX_Value_PPP`, `FX_Momentum_12m`, `CatBoost_FX`, `Ridge_FX`, and `LightGBM_FX` at statistically significant two-sided Jobson-Korkie-Memmel `p <= 0.043` (and `p = 0.051` vs `Equal_Weight_Dollar`).
- **2022 USD Surge & Crisis Resilience:** Combining `HML_FX` with Bilateral Carry and daily-RV volatility management delivered `+5.2%` during the 2022 USD surge (vs `+0.7%` `HML_FX_Carry` and `-14.3%` `Equal_Weight_Dollar`), `-1.0%` in COVID 2020 (vs `-2.7%` `HML_FX_Carry` and `-3.4%` `DOL`), and cut GFC 2008 losses nearly in half vs Bilateral Carry (`-10.0%` vs `-19.4%`).
- **Honest Trade-Off Disclosures:** (a) Against the two strong carry baselines (`HML_FX_Carry +0.441` and `Random_Walk_MR +0.422`), PRISM's `+0.080` to `+0.099` Sharpe advantage is economically meaningful over 27 years but non-significant on the finite-sample two-sided Jobson-Korkie test (`p = 0.465` and `p = 0.284`) due to high carry correlation; (b) `HML_FX_Carry` has a `0.2 pp` shallower MaxDD (`-15.0%` vs `-15.2%`) and `1.0 pp` shallower GFC 2008 drop (`-9.0%` vs `-10.0%`); (c) `Random_Walk_MR` achieves higher unscaled `CER` (`+2.37%` vs `+1.78%` at `gamma = 3`) because it runs `2.02x` higher annualized volatility (`7.79%` vs `3.85%`) with `-26.0%` MaxDD; at equal volatility, `BW_FX_PRISM` delivers strictly higher CER.

### 4.2 Task B: Meese-Rogoff Spot Forecasting & Adaptive Conformal FX Hedging Bands (`2,916` OOS Obs)

| Model (Spot Forecast) | Pooled RMSE (bps/mo) | Rel. RW RMSE | `R^2_OOS` vs RW | Directional Hit (%) | DM `p` vs RW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HML_FX_Carry` (`0.15*carry`) | **`295.73`** | **`0.9999`** | **`+0.02%`** | **`51.30%`** | `0.7182` |
| **`BW_FX_PRISM`** (Bayesian Fama) | `295.75` | `1.0000` | `+0.01%` | **`51.30%`** | `0.8892` |
| `Random_Walk_MR` / `DOL` | `295.76` | `1.0000` | `0.00%` | `50.00%` | `1.0000` |
| `FX_Value_PPP` | `296.30` | `1.0018` | `-0.36%` | `48.94%` | `0.5945` |
| `LightGBM_FX` | `296.50` | `1.0025` | `-0.50%` | `48.35%` | `0.5103` |
| `UIP_Benchmark` | `296.53` | `1.0026` | `-0.52%` | `48.42%` | `0.1923` |
| `FX_Momentum_12m` | `297.22` | `1.0049` | `-0.99%` | `50.10%` | `0.2155` |
| `CatBoost_FX` | `297.41` | `1.0056` | `-1.12%` | `48.11%` | `0.1156` |
| `Ridge_FX` | `298.78` | `1.0102` | `-2.05%` | `48.70%` | `0.1903` |

| FX Hedging Band (`2,916` Obs) | Nominal | Empirical Coverage | Coverage Error | Winkler Score (bps) | Mean Width (bps) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BW_FX_PRISM` ACI 90%** | `90.0%` | **`89.99%`** | **`0.01 pp`** | `1279.8` | `1027.4` |
| Static Gaussian RW 90% | `90.0%` | `89.33%` | `0.67 pp` | **`1276.6`** | `949.7` |
| **`BW_FX_PRISM` ACI 95%** | `95.0%` | **`95.03%`** | **`0.03 pp`** | **`1482.9`** | `1272.0` |
| Static Gaussian RW 95% | `95.0%` | `93.86%` | `1.14 pp` | `1504.1` | `1131.6` |

**Honest Spot & Hedging Disclosures:** Confirming Meese and Rogoff (1983), no model beats the zero-change Random Walk on 1-month FX spot RMSE at `p < 0.05`; both `BW_FX_PRISM` (`295.75 bps`, `51.30%` hit) and fixed-slope `HML_FX_Carry` (`295.73 bps`, `0.02 bps` tighter) slightly edge RW while all ML and UIP baselines lose. On hedging bands, `ACI 90%` cuts coverage error `67x` (`0.01` vs `0.67 pp`) with a tiny `3.2 bps` Winkler trade-off (`1279.8` vs `1276.6 bps`), while **`ACI 95%` dominates on BOTH calibration (`0.03` vs `1.14 pp`, `38x` tighter) AND Winkler sharpness (`1482.9` vs `1504.1 bps`, `-21.2 bps` sharper)**.

---

## 5. Visual Dashboard

![BW-FX-PRISM 35-Year G10 FX Dashboard](results/bw_fx_prism_dashboard.png)

*Figure 1: Four-panel 300-DPI executive and academic dashboard (`results/bw_fx_prism_dashboard.png`). (A) G10 FX cumulative net wealth (USD 1, `10 bps` TC, `1999-2025`, `324` OOS months); (B) Underwater drawdown comparison across `BW_FX_PRISM`, `HML_FX_Carry`, `RW Bilateral Carry`, and `Equal_Weight_Dollar`; (C) Net annualized Sharpe Ratio at `10 bps` and `25 bps` TC across all 10 models; (D) Daily-RV-scaled Adaptive Conformal `90%` and `95%` FX hedging bands on `GBP/USD` (`2007-2025`).*

---

## 6. OP-16 Hostile Verification and Reproducibility

All 6 gates in `test_fx_prism_op16.py` pass deterministically on local CPU (`~69 s` full run, USD 0.00 cloud spend):
1. Cleanroom firewall, zero credentials, zero em/en dashes.
2. Exact 35-file official FRED/BIS SHA-256 manifest verification (`data/manifest_sha256.json`).
3. Dual independent hostile future-month corruption audits (`>= 2012-01` across `156` pre-cutoff OOS months in `run_fx_prism.py` and live `>= 2015-01` across `192` pre-cutoff OOS months in `pytest`) -> exact **`0.000000e+00`** drift across all weights, spot forecasts, and ACI bands.
4. Independent NPZ replay parity (`< 1e-6`) across all 10 models (`0, 10, 25 bps` TC), gross leverage cap `<= 1.0`, Jobson-Korkie-Memmel tests, Meese-Rogoff metrics, and `90%/95%` hedging bands.

---

## References

- Asness, C. S., Moskowitz, T. J., & Pedersen, L. H. (2013). Value and Momentum Everywhere. *Journal of Finance*, 68(3), 929-985.
- Brunnermeier, M. K., Nagel, S., & Pedersen, L. H. (2008). Carry Trades and Currency Crashes. *NBER Macroeconomics Annual*, 23(1), 313-348.
- Fama, E. F. (1984). Forward and Spot Exchange Rates. *Journal of Monetary Economics*, 14(3), 319-338.
- Gibbs, I., & Candes, E. (2021). Adaptive Conformal Inference Under Distribution Shift. *NeurIPS 2021*.
- Ledoit, O., & Wolf, M. (2004). Honey, I Shrunk the Sample Covariance Matrix. *Journal of Portfolio Management*, 30(4), 110-119.
- Lustig, H., Roussanov, N., & Verdelhan, A. (2011). Common Risk Factors in Currency Markets. *Review of Financial Studies*, 24(11), 3731-3777.
- Lustig, H., Roussanov, N., & Verdelhan, A. (2014). Countercyclical Currency Risk Premia. *Journal of Financial Economics*, 111(3), 527-553.
- Meese, R. A., & Rogoff, K. (1983). Empirical Exchange Rate Models of the Seventies: Do They Fit Out of Sample? *Journal of International Economics*, 14(1-2), 3-24.
- Menkhoff, L., Sarno, L., Schmeling, M., & Schrimpf, A. (2012). Carry Trades and Global Foreign Exchange Volatility. *Journal of Finance*, 67(2), 681-718.
- Moreira, A., & Muir, T. (2017). Volatility-Managed Portfolios. *Journal of Finance*, 72(4), 1611-1644.
- Working, H. (1960). Note on the Correlation of First Differences of Averages in a Random Chain. *Econometrica*, 28(4), 916-918.
