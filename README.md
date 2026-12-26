# BW-FX-PRISM

**35-Year Zero-Leakage G10 Foreign Exchange Carry, Volatility-Managed Allocation, Meese-Rogoff Spot Forecasting & Adaptive Conformal Hedging Benchmark (`1990-2025`, `324` OOS Months, `2,916` Currency-Months)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**License:** MIT (Code) / CC-BY-4.0 (Paper & Data Documentation)

---

## Headline Verified Results (`1999-01` to `2025-12`, `324` Continuous OOS Months)

- **Zero Working (1960) Time-Aggregation Bias:** Extracts exact tradable last-trading-day end-of-month closes and intra-month daily realized FX volatility directly from `9` daily Federal Reserve H.10 `DEX*` CSVs (`100%` of OOS), eliminating the spurious `+0.25` monthly-average autocorrelation artifact. Enforces strict `1-month` real-time CPI release lag on `10` official BIS Real Effective Exchange Rate (`RN*BIS`) series.
- **Task A (10 G10 FX Portfolio Models, Identical Gross Cap `sum |w_i| <= 1.0`):**
  - **`BW_FX_PRISM` ranks `#1` Net Sharpe at `10 bps` TC (`+0.521`, `+18.1%` vs `#2` `HML_FX_Carry +0.441`), `#1` Net Sharpe at `25 bps` institutional TC (`+0.487` vs `+0.414`), and `#1` Sortino (`+0.75` vs `+0.64`)**, with ultra-low `88%/yr` turnover and `-15.2%` MaxDD (`USD 1 -> USD 1.68` vs `USD 1.50` `HML_FX_Carry` and `USD 1.03` `Equal_Weight_Dollar`).
  - Once Working bias is removed, unconstrained ML baselines collapse (`LightGBM -0.462 / -0.907`, `Ridge -0.381 / -0.782`, `CatBoost -0.247 / -0.703` Net Sharpe at `10 / 25 bps`, Jobson-Korkie-Memmel `p <= 0.0006`).
- **Task B (Meese-Rogoff Spot Forecasting & Daily-RV Conformal Hedging Bands, `2,916` Obs):**
  - `BW_FX_PRISM` edges Meese-Rogoff Random Walk (`295.75` vs `295.76 bps`, `51.30%` directional hit rate) while UIP and all ML baselines lose (`296.30-298.78 bps`).
  - **Adaptive Conformal Hedging Bands (`ACI`):** **`89.99%` coverage at `90%` (`0.01 pp` err, `67x` tighter than Gaussian RW `89.33%`)** and **`95.03%` coverage at `95%` (`0.03 pp` err, `38x` tighter than Gaussian RW `93.86%`)** with `-21.2 bps` sharper `95%` Winkler score (`1482.9` vs `1504.1 bps`).
- **OP-16 Zero-Trust Audit:** `35` official FRED/BIS CSVs SHA-256 pinned in `data/manifest_sha256.json`; dual independent hostile future-month corruption audits (`>= 2012-01` and live `>= 2015-01`) yield exact **`0.000000e+00`** drift; `pytest -v test_fx_prism_op16.py` passes `6/6`.

![BW-FX-PRISM Dashboard](results/bw_fx_prism_dashboard.png)

## Quickstart Verification

```bash
pip install -r requirements.txt
pytest -v test_fx_prism_op16.py
```

See [BW_FX_PRISM_PAPER.md](BW_FX_PRISM_PAPER.md) for full methodology, verbatim tables, and honest disclosures.
