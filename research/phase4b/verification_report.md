# Phase 4B Independent Verification Report (`Statistician`)

- **Verifier:** Statistician (independent of author `portfolio_execution`)
- **Date (UTC):** `2026-12-25` (`measured`)
- **Result:** **`30 PASS / 0 FAIL / 1 WARN / 0 INFO`** (`elapsed = 18.6s`, `exit 0`, `measured`)
- **Exact Rerun Command:**
  ```powershell
  $env:PYTHONDONTWRITEBYTECODE='1'; .venv\Scripts\python.exe research/phase4b/verify_phase4b.py
  ```
- **Verified Artifacts:**
  - [run_phase4b_leverage_rr.py](file:///c:/Users/lgtm/Documents/trade/research/phase4b/run_phase4b_leverage_rr.py)
  - [phase4b_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md) & [phase4b_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.sha256)
  - [phase4b_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_results.json)
  - [phase4b_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_report.md)
  - [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) (`69,074` bytes, `3,375 × 15`)

---

## 1. Summary by Check Group (`measured`)

| Check Group | Status | Verified Detail |
| --- | :---: | --- |
| **1. Prereg Lock & Zero-Weakening** (`1a–1e`) | **`5/5 PASS`** | SHA-256 of [phase4b_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md) matches [phase4b_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.sha256) and `phase4b_results.json` (`14A8FB088CE16C5B809FB3B6EE00A2404CC914D09AF2F3B7BDC206A6588D1CC7`). Zero stale `trials.csv` references. All `21` locked literals (`SEED_P4B_BOOT = 20260451`, `SEED_P4B_MC_DD = 20260452`, Bar A `+10.0%/mo` / `>= +3.0%/mo` Pre-train, Bar B `P30 < 5.0%` base & `ρ = 1.0`, MMR `0.50%` / `1.00%`, clearance fee `0.50%`, `25.0%` daily breaker, `2×` stop slip, exact TP cap, `1.5%` eq/`1R`, `|s|>=0.50`, `1R=2.0*ATR_24`, trail `2.5*ATR_24`, `K_nominal=216→258`, `2,997→3,375`, `dsr_k265`) unchanged vs [arxiv_stop_leverage.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/arxiv_stop_leverage.md) and code constants (`100%` match). |
| **2. Ledger Audit (`trials.csv` vs `trials.parquet`)** (`2a–2h`) | **`7/7 PASS`, `1 WARN`** | `research/trials.csv`: **absent** (`False`, Parquet-only post-migration). `research/trials.parquet`: **present** (`True`), shape `(3375, 15)`, exact schema. Breakdown: `phase2_round1=567`, `phase2_round1_sanitized=567`, `phase2_round2=648`, `phase2_round3=324`, `phase3_stage1=405`, `phase4_portfolio=486` (**`2,997` entering**) + **`phase4b_leverage_rr=378`** (`selection` only) = **`3,375`**. Sanitized Selection **`K_nominal = 216 + 42 = 258`**. `3,375/3,375` unique `trial_id`, `0` duplicate keys, `0` sealed/purge rows, `378/378` exact metric match vs JSON (`max|diff|=4.969e-07`, `%.6f` rounding). **`WARN 2h`**: `trials.parquet` uses `phase='phase4b_leverage_rr'` while prereg Sec 5 wrote `'phase4b_stop_lev'`; all `378` `notes` preserve `prereg_phase_tag=phase4b_stop_lev` (harmless naming alias, zero math/count effect). |
| **3. Synthetic Unit Tests** (`3a–3b`) | **`2/2 PASS` (`5/5` tests)** | `run_unit_tests()` **`5/5 PASS`** plus **`5/5`** independent boundary spot-checks: (i) exact-touch SL+TP tie-break picks SL (long & short), (ii) gap-through SL (`min(open, SL)` / `max(open, SL)`) & capped TP (zero gap gain), (iii) `2×` stressed stop slippage (`m ∈ {1,2,3}`, fee & spread unchanged), (iv) cross-margin Tier 1 MMR boundary (`BTC/ETH=0.50%`, alts=`1.00%`, `Maint Amt=0`, intra-bar adverse extreme triggers liquidation even if close recovers + `0.50%` clearance fee), (v) external `-25.0%` UTC daily-loss breaker triggers exactly at `750.00/1000.00`, stays locked intraday, resets `00:00Z`. |
| **4. Quantitative Parity, Conservation, Kelly, Bars, Replay & DSR** (`4a–4k`) | **`11/11 PASS`** | `P1_e6_base` parity vs `phase4_results.json`: **`0.000000`** USDT/metric across all `3` tracks × `2` regimes. Independent `P1_e6_base` (`10k`, `taker_1x`, Sel) replay: **`0.000000`** USDT diff. Max PnL conservation error: **`2.601e-10` USDT** across all `84` runs and all `91` runs incl. `taker_3x` (`<= 1e-9`). Log-growth/monthly-comp/fixed-cost/`G_max` trade-time invariants: `0.00e+00` (`fixed_err=2.62e-10`). Kelly ceiling `g_max = max(SR,0)^2/2`: `0.00e+00` error. Bar A & Bar B booleans: **`0` mismatches** (`0/7` PASS on `acct_10k_top30`, `acct_1k_top30`, `acct_100_alt5_nosurv`). `ATR_24` causality perturbation (`t_cut=18820`): `0.000e+00` diff, `0` NaN mask diffs. Independent replay of all `7` `acct_10k_top30` `taker_1x` Sel runs: **`max|dPnL|=0.000e+00`, `max|dSR|=0.000e+00`, `max|dDD|=0.000e+00`**. Independent Bailey & López de Prado (2014) `DSR(258)` / `DSR(265)` / `PSR(1)`: **`0.00e+00` error** (`var_sr_hourly = 1.3757022674e-04`, `SR_0_ann(258) = 3.1262`; sensitivity using all-258 rounded `trials.parquet` SR: `var_sr_pq = 1.3757022424e-04`, `max_dsr_sens = 1.67e-09`). `R4 − L1` ablation paired block-bootstrap: **`0.00e+00` error**. Report headline spot-check (`16/16` strings): `0` missing. |
| **5. Seal & Live-Key/Order Audit** (`5a–5e`) | **`5/5 PASS`** | Raw `hourly_panel.parquet` `max(open_time_ms) = 1702854000000 < 1702857600000` (`2023-12-18T00:00Z`). AST scan: **`0`** live-exchange/network/key imports. Regex scan: **`0`** key/order calls, **`0`** OI feature refs, **`0`** non-guard sealed-date literals, `2` `assert_unsealed(` calls. **`0`** plot/image files in `research/phase4b/`. `phase4b_results.json` contains `['pretrain', 'selection']` only (`max_open_time_ms = 1702854000000`). |

---

## 2. Independently Verified Key Metrics (`acct_10k_top30`, `taker_1x`, Selection `T = 10,343h`, `measured`)

*Note: `61.6` independent `168h` blocks (`N_eff ≈ 1.41` across 30 coins at `ρ = 0.7`, `assumed`). `SR_0_ann(K=258) = 3.1262`. All `DSR(258) < 50%` → **`LOW_DSR_UNVALIDATED`**.*

| Variant | Net PnL ($) | Mo % | Ann LogG | Net SR | Max DD | `P30` b / `ρ=1` | Kelly `g_max` (Mo%) | `DSR(258)` | `DSR(265)` | `PSR(1)` | Bar A / B |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `P1_e6_base` *(anchor)* | `+1,971.55` | `+1.28%` | `+0.1524` | `+1.1590` | `10.04%` | `0.05% / 2.04%` | `0.6716` (`5.76%`) | `1.56%` *(indep)* | `1.52%` | `89.79%` | anchor |
| `L1_e6_lev2x_s24` | `+4,326.03` | `+2.57%` | `+0.3045` | `+1.2255` | `18.98%` | `10.14% / 39.80%` | `0.7509` (`6.46%`) | `1.86%` | `1.82%` | `91.03%` | `FAIL / FAIL` |
| `L2_e6_lev3x_s36` | `+6,395.45` | `+3.55%` | `+0.4187` | `+1.2044` | `27.80%` | `43.99% / 81.78%` | `0.7253` (`6.23%`) | `1.77%` | `1.72%` | `90.64%` | `FAIL / FAIL` |
| `L3_e6_lev5x_s60` | `+11,887.13` | `+5.68%` | `+0.6634` | `+1.2978` | `41.76%` | `90.49% / 99.15%` | `0.8421` (`7.27%`) | `2.26%` | `2.20%` | `92.24%` | `FAIL / FAIL` |
| `R1_tsmom_2R_1R` | `-9,036.03` | `-15.22%` | `-1.9813` | `-1.2821` | `96.12%` | `100.00% / 100.00%` | `0.0000` (`0.00%`) | `0.00%` | `0.00%` | `8.18%` | `FAIL / FAIL` |
| `R2_tsmom_3R_1R` | `-9,610.86` | `-20.48%` | `-2.7495` | `-1.6449` | `97.57%` | `100.00% / 100.00%` | `0.0000` (`0.00%`) | `0.00%` | `0.00%` | `3.65%` | `FAIL / FAIL` |
| `R3_tsmom_trail_1R` | `-8,129.33` | `-11.16%` | `-1.4197` | `-0.8538` | `91.97%` | `100.00% / 100.00%` | `0.0000` (`0.00%`) | `0.00%` | `0.00%` | `18.02%` | `FAIL / FAIL` |
| `R4_e6_lev2x_trail` | `-2,324.63` | `-1.85%` | `-0.2241` | `-1.0869` | `31.99%` | `45.12% / 93.51%` | `0.0000` (`0.00%`) | `0.00%` | `0.00%` | `12.49%` | `FAIL / FAIL` |

**Trailing-Stop Ablation (`R4_e6_lev2x_trail − L1_e6_lev2x_s24`, `168h` circular block boot, `B = 1,000`, `SEED_P4B_BOOT = 20260451`, `measured`):**
- `acct_10k_top30`: `ΔLogG = -0.5285` (`95% CI [-0.9375, -0.1589]`, `P(Δ > 0) = 0.3%`), `ΔNSR = -2.3124` (`95% CI [-3.9598, -0.8184]`, `P(Δ > 0) = 0.2%`), `ΔMaxDD = +13.01 pp`.
- `acct_1k_top30`: `ΔLogG = -0.5067` (`95% CI [-0.8325, -0.1612]`, `P(Δ > 0) = 0.2%`), `ΔNSR = -2.3550`, `ΔMaxDD = +12.50 pp`.
- `acct_100_alt5_nosurv`: `ΔLogG = -0.2033` (`95% CI [-0.4658, +0.0385]`, `P(Δ > 0) = 5.9%`), `ΔNSR = -1.1003`, `ΔMaxDD = +0.61 pp`.

---

## 3. Warnings & Non-Blocking Notes

1. **`WARN 2h` (`phase` tag alias):** `research/trials.parquet` records `phase = "phase4b_leverage_rr"`, whereas `phase4b_preregistration.md` Sec 5 wrote `"phase4b_stop_lev"`. All `378` appended rows preserve `prereg_phase_tag=phase4b_stop_lev` in `notes`. Row count (`378`), total (`3,375`), and `K_nominal` (`258`) are exact.
2. **Legacy `P1_e6_base` `DSR` comparison:** In Phase 4 (`K=216`, `var_sr_hourly=9.5427e-05`), `P1_e6_base` had `DSR(216) = 6.36%`. Re-evaluated against the expanded Phase 4B dispersion (`K=258`, `var_sr_hourly=1.3757e-04`, `SR_0_ann=3.1262`), `P1_e6_base` drops to **`DSR(258) = 1.56%`** (`DSR(265) = 1.52%`). Both remain **`LOW_DSR_UNVALIDATED`**.
3. **CSV-to-Parquet migration confirmed:** `research/trials.csv` does not exist; `research/trials.parquet` is the sole authoritative ledger (`69,074` B, `3,375 × 15`).

## 4. Statistician Sign-Off

Phase 4B is **independently verified (`30 PASS / 0 FAIL / 1 WARN`)**. All `7` variants fail both **Bar A (`+10.0%/mo`)** and **Bar B (risk-safe promotion vs `P1_e6_base`)** across all `3` tracks (`100/1k/10k`), and the `2.5×ATR_24` trailing stop (`R4`) decisively degrades `2×` `E6` (`L1`). Valid negative result: **retain `P1_e6_base` (with `LOW_DSR_UNVALIDATED` disclosure) or `P0_no_trade`**. Do **not** unseal the Final `50%` slice based on Phase 4B.
