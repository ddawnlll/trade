# Phase 7 Independent Red Team Review (`S1`, `M5_lin8`, `M6a`–`M6c`, Step 4 Stress Suite)

- **Reviewer:** Independent Red Teamer (strict isolation: `research/round1/*` and `docs/DECISIONS.md` NOT read)
- **Audit Date (UTC):** `2026-12-25`
- **Artifacts Audited:** `research/phase7/phase7_preregistration.md` & `.sha256`, `run_phase7_models.py`, `phase7_results.json`, `phase7_report.md`, `checkpoints/*` (`signals_phase7.npz`, `m5_lin8.json`, `scaler_daily12.json`, `m6{a,b,c}_seed*.pt`), `run_phase7_stress.py`, `phase7_stress_results.json`, `phase7_stress_report.md`, `src/trade/signals/{factors,meta_linear,daily_mtf}.py`, `src/trade/model.py`, `src/trade/risk/breaker.py`, `src/trade/engine/backtest.py`, `tests/test_phase7_signals.py`, `research/trials.parquet`.
- **Sealed Slice Discipline:** Zero reads and zero return/alpha calculations on `open_time_ms >= 1702857600000` (`2023-12-18T00:00:00Z`).
- **Overall Verdict:** **`BLOCKED`** (`3` `BLOCKING`, `8` `NON-BLOCKING`)
  - **Causality / Seal / Zero-OI / Accounting Audit:** **`PASS`** — Prereg SHA-256 verified (`268A440369F8E23C8AC45F7EE35BD835308E5554F769C1AE1E45B29389EA7A3E`), hard seal intact, `0` OI fields/keys, `s_ofi_z` centered on both Pre-train and Selection, Purge Gap 1 respected, `M6b` step-0 exact `M5` parity (`0.0`), and `DSR(K=444/451)` recomputed exactly (`rel_diff = 0.000e+00`).
  - **Promotion / Risk-Engine / Deployment Verdict:** **`BLOCKED`** — `DailyLossBreaker` `00:00Z` rollover blind spot (`RT-P7-01`), `5×` instantaneous gap-to-zero ruin (`RT-P7-02`), and zero blind-OOS ML/DL promotion edge with `DSR(444) ≤ 6.20%` (`RT-P7-03`).

> Label legend: all figures are **`measured`** directly from workspace artifacts/re-runs unless explicitly marked `sourced (<url>)` or `assumed`.

---

## Summary Table

| ID | Severity | Area | Short Finding |
| --- | :---: | --- | --- |
| `RT-P7-01` | **`BLOCKING`** | Risk Engine (`breaker.py:39-47`) | `DailyLossBreaker` resets `day_start_equity` & `halted_today` at `00:00Z` **before** checking the `23:00Z→00:00Z` bar loss (`-36.49%` & `-72.14%` shocks recorded `Brk=0`). |
| `RT-P7-02` | **`BLOCKING`** | Leverage Risk (`5×` mode) | `-30%` adverse gap at peak gross (`5.10–5.34×`) liquidates `M5_5x`, `N4_5x`, `S1_5x` to `$0.00` (`-100%`, `Ruin=True`, `Brk=0`) before the `-25%` breaker can fire. |
| `RT-P7-03` | **`BLOCKING`** | Statistical Promotion / `DSR(444)` | Zero blind-OOS Phase 7 model beats `P1` (`+0.1524`, `+1.1590`) or `N4` (`+0.2019`, `+1.5458`); all fail `P7-1X`/`2X`/`5X`/`BAR-A`; max blind-OOS `DSR(444) = 2.37%` (max post-hoc `S1_5x = 6.20%`). |
| `RT-P7-04` | `NON-BLOCKING` | Continual Gate (`daily_mtf.py:424-478`) | `M6c` `SBS` `28d` validation window lies entirely inside the `60d` recent training window (`62.2%` chunk overlap, `45.6%` mean day overlap, `28.9%` fully inside), inflating swap rates (`77.0%–88.5%`). |
| `RT-P7-05` | `NON-BLOCKING` | Optimization (`meta_linear.py:130,175`) | `shrinkage=0.02*||w-w_E6||^2` dwarfs `|ΔL_log|=1.23e-05` by `16.3×` (`Δw=0.10`) to `199.7×` (`Δw=0.35`), pinning `M5_lin8` at `s_E6=+0.99818` (`corr=0.9968`). |
| `RT-P7-06` | `NON-BLOCKING` | Cost Formula (`meta_linear.py:55`) | `volnorm_llog_loss` multiplies 1-way `|a[t]-a[t-1]|` by `m_cost=2.0 * cost_1w` (`~25.1 bps` 1-way instead of `~12.55 bps`). Conservative, but prereg Sec 4.2 prose says "exact 1-way". |
| `RT-P7-07` | `NON-BLOCKING` | Post-Hoc & Concentration (`S1` vs `N4`) | `S1_e6btc` is `POST_HOC_ABLATION_BENCHMARK` (`DSR(444) ≤ 6.20%`). On `$100`, `S1_5x` drops `+90.64% → -16.76%` (`-107.40 pp`) ex-`SOLUSDT` and `-3.82%` in `2023-03` (vs `N4_5x` `+7.68%` / `+6.89%`). |
| `RT-P7-08` | `NON-BLOCKING` | Small Account (`$100`) Viability | `68.4%–75.6%` of `1×` orders rejected by `minNotional`; `ex-SOLUSDT` flips `$100` `P1`/`M5`/`S1_5x` negative; `$2/mo` VPS (`$28.34 / 14.17 mo`) wipes out every `1×`/`2×` `$100` profit. |
| `RT-P7-09` | `NON-BLOCKING` | Seed Instability (`M6a`–`M6c`) | `M6a_1x` 3-seed `NSR`: `-1.027, -0.943, +0.430` (`std=0.8181`). All 3 `M6b_1x` seeds (`+1.063..+1.292`) beat their `nanmean` ensemble (`+1.0157`). `M6c` lost to `M6b` on all 3 seeds at `1×` and `5×`. |
| `RT-P7-10` | `NON-BLOCKING` | Config Path (`src/trade/config.py`) | `DEFAULT_PHASE7_SIGNALS` points to `research/phase7/signals_phase7.npz` (`exists=False`); actual artifact is `research/phase7/checkpoints/signals_phase7.npz` (`exists=True`). |
| `RT-P7-11` | `NON-BLOCKING` | Verified Hygiene & Minor Test Gap | Seal, zero-OI, `s_ofi_z` centering, Purge Gap 1, `M6b` step-0, and `32d` warmup all `PASS`. Minor note: `test_feature_future_perturbation` skips non-float mask arrays (no leak in `factors.py`). |

---

## Detailed Quantitative Findings

### `RT-P7-01` [`BLOCKING`] — `DailyLossBreaker` `00:00Z` Rollover Blind Spot
- **Location:** [breaker.py](file:///c:/Users/lgtm/Documents/trade/src/trade/risk/breaker.py#L39-L47), called by [backtest.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/backtest.py#L225).
- **Defect:** `DailyLossBreaker.update(ts_ms, equity_usdt)` checks `if self.current_day_id is None or day_id != self.current_day_id:` **first**, overwriting `self.day_start_equity = eq` (post-shock equity) and setting `self.halted_today = False` **before** checking `eq <= threshold`.
- **Concrete Step 4 Reproductions (`measured`, `phase7_stress_results.json`, `acct_100_alt5_nosurv`):**
  - `M5_lin8_lev2x_s24` at `2023-01-09T00:00:00Z` (`G=1.21×`): equity drops `$107.12 → $68.03` (**`-36.49%`**), **`liquidations=0`**, **`breaker_trips=0` (`breaker_tripped_at_shock=False`)**.
  - `S1_e6btc_lev5x_s60` at `2023-01-05T00:00:00Z` (`G=2.40×`): equity drops `$85.73 → $23.88` (**`-72.14%`**), **`liquidations=0`**, **`breaker_trips=0` (`breaker_tripped_at_shock=False`)**.
- **Standalone Python Repro (`measured`):**
  - *Scenario A (`23:00Z → 00:00Z` shock):* `br.update(2023-01-04T23:00Z, 85.71) -> False`; `br.update(2023-01-05T00:00Z, 23.88) -> False` (`day_start_equity` silently reset to `23.88`, `trips=0`); `br.update(2023-01-05T01:00Z, 20.00) -> False` (cumulative **`-76.7%`** loss with zero halt!).
  - *Scenario B (`23:00Z` trip then immediate `00:00Z` unlock):* `br.update(23:00Z, 100.00) -> False`; `br.update(23:00Z, 60.00) -> True` (trips at `-40%`); `br.update(00:00Z, 59.50) -> False` — unlocks **1 hour later** right on the `00:00Z` rebalance bar, permitting full re-leveraging post-crash.
- **Required Fix:** Evaluate bar loss against prior-day `day_start_equity` **before** rolling over to a new UTC day, and add an independent rolling `1h`/`24h` drawdown circuit breaker with mandatory cooldown (never unlock 1 hour after a `-25%+` shock).

### `RT-P7-02` [`BLOCKING`] — `5×` Leverage Instantaneous Gap-to-Zero Ruin (`-100%`)
- **Evidence (`measured`, `phase7_stress_results.json`, `acct_10k_top30`, `-30%` instantaneous adverse gap at peak gross):**

| Variant | Peak UTC | `G_pre` | `1 - 0.30 × G_pre` (pre-fee) | Post-Shock ($) | Loss (%) | Liq / Ruin | Brk | `min_eq_mm` | `P30` Base / `ρ=1.0` |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `M5_lin8_lev5x_s60` | `2023-10-06T22Z` | `5.34×` | `-60.2%` (`-0.6017`) | `$0.00` | **`-100.00%`** | `1` / `True` | `0` | `-12.15` | `0.9078` / `0.9904` |
| `N4_btcspill_lev5x_s60` | `2023-09-22T23Z` | `5.17×` | `-55.1%` (`-0.5512`) | `$0.00` | **`-100.00%`** | `1` / `True` | `0` | `-11.08` | `0.7508` / `0.9763` |
| `S1_e6btc_lev5x_s60` | `2023-09-22T16Z` | `5.10×` | `-53.1%` (`-0.5308`) | `$0.00` | **`-100.00%`** | `1` / `True` | `0` | `-11.36` | `0.7794` / `0.9784` |

- At `G_pre > 3.33×`, any instantaneous `-30%` adverse gap produces negative equity before the hourly `-25%` breaker is even evaluated. Cross-margin liquidation fires first, clearing equity to `$0.00`. Even at `2×` (`M5_lin8_lev2x_s24`, `G_pre=2.06×`), the same gap causes `-62.22%` loss (`$11,329.61 → $4,280.73`), `2.5×` worse than the `-25%` breaker threshold.
- **Required Fix:** Keep `5×` leverage strictly prohibited for live/real capital (`<= 1.0×` mandate enforced).

### `RT-P7-03` [`BLOCKING`] — Zero Blind-OOS ML/DL Improvement & `DSR(444/451)` Collapse
- **Comparison vs Entering Anchors (`measured`, `acct_10k_top30`, Selection `taker_1x`):**
  - Anchors: `P1_e6_base` `LogG=+0.1524`, `NSR=+1.1590`; `N4_btcspill_s12` `LogG=+0.2019`, `NSR=+1.5458`; `N4_btcspill_lev5x_s60` `LogG=+0.8959`, `NSR=+1.6623`.
  - **`M5_lin8_s12`**: `LogG=+0.1504`, `NSR=+1.1500` (`ΔLogG=-0.0020`, `P(>0)=0.435` vs `P1`); Pre-train `+0.1208 < +0.1349` (fails even `IN_SAMPLE_PRETRAIN`).
  - **`M6a_dmtf_pre_s12`**: **`LogG=-0.0302`, `NSR=-0.1661`** (`ΔLogG=-0.1826` vs `P1`). Massive IS→OOS overfit: `1×` Pre-train `SR=+5.9176 → -0.1661` (**`ΔSR=-6.0838`**); `5×` Pre-train `SR=+5.9992 → -0.2016` (**`ΔSR=-6.2008`**).
  - **`M6b_dmtf_pt_s12`**: `LogG=+0.1301`, `NSR=+1.0157` (`ΔLogG=-0.0223` vs `P1`, `-0.0203` vs `M5`; IS→OOS `SR=+2.8655 → +1.0157`, **`ΔSR=-1.8498`**).
  - **`M6c_dmtf_cont_s12`**: `LogG=+0.1314`, `NSR=+1.0252` (`ΔLogG=-0.0210` vs `P1`, `+0.0013` vs `M6b`, `P(>0)=0.562`).
  - **Preliminary & Final Gates:** All 12 blind-OOS variants (`M5`/`M6a`/`M6b`/`M6c` × `{1×,2×,5×}`) **`FAIL`** `P7-1X`, `P7-2X`, `P7-5X`, and `BAR-A`.
- **Exact `DSR(K=444)` & `DSR(K=451)` Recomputation (`measured`, `research/trials.parquet`):**
  - Total rows: **`5,049`** (`4,239` entering + `810` `phase7_daily_mtf`). Unsanitized `phase2_round1` (`567` rows, `63` Selection `net_sharpe` rows) properly excluded.
  - Sanitized prior Selection `net_sharpe` count: **`354`**; Phase 7 count: **`90`**; **`K_nominal = 444`**, **`K_audit_grid = 451`**.
  - Recomputed pooled `var_sr_hourly = 1.18969590e-04` (exact match to JSON, **`rel_diff = 0.000e+00`**).
  - Expected max SR under null: **`SR_0_ann(K=444) = 3.0796`**, **`SR_0_ann(K=451) = 3.0844`**.
  - Key `DSR` results (`acct_10k_top30`, `taker_1x`, parquet `dsr_running` diff `0.00e+00`):
    - `S1_e6btc_s12` (`POST_HOC`): `DSR(444) = 4.34%`, `DSR(451) = 4.29%`
    - `S1_e6btc_lev5x_s60` (`POST_HOC`): `DSR(444) = 6.20%`, `DSR(451) = 6.13%`
    - `M5_lin8_s12`: `DSR(444) = 1.72%`, `DSR(451) = 1.70%`
    - `M5_lin8_lev5x_s60`: `DSR(444) = 2.37%`, `DSR(451) = 2.34%`
    - `M6a_dmtf_pre_s12`: `DSR(444) = 0.02%`, `DSR(451) = 0.02%`
    - `M6b_dmtf_pt_s12`: `DSR(444) = 1.19%`, `DSR(451) = 1.17%`
    - `M6c_dmtf_cont_s12`: `DSR(444) = 1.22%`, `DSR(451) = 1.20%`

### `RT-P7-04` [`NON-BLOCKING`] — `M6c` `SBS` `28d` Validation Window Overlaps Training Data
- **Location:** [daily_mtf.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/daily_mtf.py#L424-L478).
- **Defect:** `val_days = [matured_end_d - 27 .. matured_end_d]` (`28d`) lies **entirely inside** `ContiguousChunkSampler`'s `recent_days = 60` sampling pool (`45` possible `16d` starts).
- **Exact Overlap Math (`measured`):**
  - `P(overlap > 0 days) = 62.2%` (`28 / 45` chunk starts)
  - `P(overlap >= 8 days) = 46.7%`
  - `P(100% of 16d chunk inside val_days) = 28.9%` (`13 / 45` starts)
  - Mean overlap = **`7.29 / 16` days (`45.6%`)** per recent training chunk.
- **Impact:** Inflates `SBS` swap rates to **`77.0%`, `78.7%`, `88.5%`** (`47–54 / 61` weeks) because `loss_cand` is partly measured **in-sample**. Meanwhile actual weight drift is tiny (`||M6c-M6b||/||M6b|| = 0.0040–0.0049`, `std(sig_M6c - sig_M6b) = 0.00743`), and `M6c` **underperformed `M6b` on all 3 individual seeds at `1×` and `5×`**.
- **Fix (if ever revisited):** Hold out `val_days` strictly disjoint from training chunks (e.g., recent training ends at `matured_end_d - sbs_val_days`).

### `RT-P7-05` [`NON-BLOCKING`] — `M5_lin8` Over-Regularization Pins Weights Near `E6`
- **Location:** [meta_linear.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/meta_linear.py#L130) & [L175](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/meta_linear.py#L175).
- **Evidence (`measured`, `m5_lin8.json`):** Training loss moves only **`-0.00029327 → -0.00030554`** (`|Δloss| = 1.23e-05`), while `reg = 0.02 * ||w - w_E6||_2^2`. Shifting any non-`E6` weight by `0.10` incurs penalty **`+2.00e-04` (`16.3×` the entire loss drop)**; shifting `s_BTC_E6` to `0.35` (as in `S1`) incurs **`+2.45e-03` (`199.7×` the entire loss drop)**.
- **Result:** `s_E6 = +0.99818`, `max_{k>=2}|w_k| = 0.01695`, `||w - w_E6||_2 = 0.02809`, Selection `corr(M5, E6) = +0.9968`. Thus `M5_lin8` effectively replayed `E6`, never meaningfully testing the 7 new factors.

### `RT-P7-06` [`NON-BLOCKING`] — `volnorm_llog_loss` Applies `m_cost = 2.0` to 1-Way Delta
- **Location:** [meta_linear.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/meta_linear.py#L55) vs `phase7_preregistration.md` Sec 4.2.
- **Detail:** `da = a[1:] - a[:-1]` is the 1-way trade notional change; multiplying by `m_cost=2.0 * cost_1w` charges **`~25.1 bps` per 1-way trade** (full round-trip cost), double the actual 1-way rate (`~12.55 bps`, `measured` `avg_cost_bps_rt = 25.04–25.12 bps`). Direction is conservative (discourages turnover), not optimistic, but contradicts the prereg description (`"exact per-coin 1-way VIP 0 cost"`).

### `RT-P7-07` [`NON-BLOCKING`] — `S1_e6btc` Post-Hoc Bias & Concentration vs `N4_btcspill`
- `S1_e6btc_*` is properly tagged `POST_HOC_ABLATION_BENCHMARK` and excluded from `P7-1X`. Its `DSR(444)` is only `4.34%` (`1×`) / `6.20%` (`5×`).
- **Concentration Comparison (`measured`, `phase7_stress_results.json`):**
  - **`$10k` `top30_pit`:** `S1_5x` drops `-11.07 pp` ex-`SOLUSDT` (`+194.09% → +183.02%`) vs `N4_5x` `-2.08 pp` (`+188.00% → +185.92%`); `2023-01` alone contributes `+53.78%` to `S1_5x` (`ex-2023-01` `+91.24%`, `LogG +0.5917` vs `+0.9136`). `2023-03` standalone: `S1_1x +1.22%`, `N4_1x +1.49%`; `S1_5x +4.89%`, `N4_5x +6.51%`.
  - **`$100` `alt5_pit_nosurv`:** **`S1_5x` collapses `+90.64% → -16.76%` (`-107.40 pp`) ex-`SOLUSDT`** and loses **`-3.82%`** in `2023-03`, whereas `N4_5x` remains **`+7.68%`** ex-`SOLUSDT` (`-78.38 pp`) and `+6.89%` in `2023-03`. At `1×`: `S1_1x` falls `+12.34% → +0.78%` (`-11.55 pp`) vs `N4_1x` `+6.49% → +2.29%` (`-4.21 pp`).

### `RT-P7-08` [`NON-BLOCKING`] — `$100` Account Reality (`minNotional`, `SOLUSDT`, Fixed VPS Drag)
- **`minNotional` Order Rejections (`measured`, `acct_100_alt5_nosurv`, `taker_1x`):**
  - `1×`: `S1_1x` **`70.8%`** (`1,486` rej / `612` exec), `M5_1x` **`68.4%`** (`1,396`/`645`), `M6a_1x` **`75.6%`** (`1,643`/`531`), `M6b_1x` **`68.4%`** (`1,360`/`627`), `M6c_1x` **`68.8%`** (`1,368`/`620`).
  - `2×`: `40.8%–49.9%` rejected; `5×`: `15.7%–23.6%` rejected.
- **`ex-SOLUSDT` (`$100`):** Flips `P1_e6_base` (`+9.41% → -6.26%`), `M5_lin8_s12` (`+9.57% → -4.12%`), `M5_lin8_lev2x_s24` (`+14.67% → -14.54%`), `M5_lin8_lev5x_s60` (`+11.52% → -43.75%`), and `S1_e6btc_lev5x_s60` (`+90.64% → -16.76%`) negative.
- **Fixed VPS Drag over `14.17 mo` (`measured`, `phase7_results.json`, `$100` `alt5_pit_nosurv`):**

| Variant | `$0/mo` | `$2/mo` (`-$28.34`) | `$5/mo` (`-$70.84`) | `$10/mo` (`-$141.68`) | `$20/mo` (`-$283.37`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `S1_e6btc_s12` (`POST_HOC`) | `+$12.34` | `-$16.00` | `-$58.51` | `-$129.35` | `-$271.03` |
| `S1_e6btc_lev2x_s24` (`POST_HOC`) | `+$25.62` | `-$2.72` | `-$45.23` | `-$116.07` | `-$257.75` |
| `S1_e6btc_lev5x_s60` (`POST_HOC`) | `+$90.64` | `+$62.30` | `+$19.80` | `-$51.04` | `-$192.73` |
| `M5_lin8_s12` | `+$9.57` | `-$18.77` | `-$61.28` | `-$132.12` | `-$273.80` |
| `M5_lin8_lev2x_s24` | `+$14.67` | `-$13.66` | `-$56.17` | `-$127.01` | `-$268.70` |
| `M5_lin8_lev5x_s60` | `+$11.52` | `-$16.82` | `-$59.33` | `-$130.17` | `-$271.85` |
| `M6b_dmtf_pt_s12` | `+$10.31` | `-$18.02` | `-$60.53` | `-$131.37` | `-$273.06` |
| `M6c_dmtf_cont_s12` | `+$9.82` | `-$18.52` | `-$61.02` | `-$131.86` | `-$273.55` |

  - Not a single `1×` or `2×` strategy survives even a **`$2/mo`** VPS on `$100`. Only `S1_5x` (`+$19.80` at `$5/mo`, `-$51.04` at `$10/mo`) clears `$2–$5/mo`, and it suffers `P(DD>=30%)=75.1%` base / `95.1%` tail plus `-107.40 pp` `SOLUSDT` concentration.

### `RT-P7-09` [`NON-BLOCKING`] — 3-Seed Dispersion & Ensemble-Below-Seeds Anomaly
- **`M6a` instability (`measured`):** Selection `1×` seed `NSR` = **`-1.027`, `-0.943`, `+0.430` (`std = 0.8181`)**; pairwise seed signal correlations = `+0.314, +0.408, +0.538` (`vs E6: -0.103, +0.019, -0.046`).
- **`M6b` / `M6c` ensemble anomaly (`measured`):** Exact `nanmean` parity verified (`max|diff| = 0.00e+00`, `12,803` coin-days all finite across all 3 seeds). Yet **all 3 individual `M6b_1x` seeds (`+1.063`, `+1.209`, `+1.292`) beat the 3-seed ensemble (`+1.0157`)**, and all 3 `M6b_2x` seeds (`+1.084`, `+1.248`, `+1.296`) beat the ensemble (`+1.0784`). Meanwhile `M6c` lost to `M6b` on **every individual seed** at `1×` (`-0.043`, `-0.049`, `-0.054` SR) and `5×` (`-0.056`, `-0.046`, `-0.006` SR).

### `RT-P7-10` [`NON-BLOCKING`] — `DEFAULT_PHASE7_SIGNALS` Config Path Mismatch
- `trade.config.DEFAULT_PHASE7_SIGNALS` resolves to `c:\Users\lgtm\Documents\trade\research\phase7\signals_phase7.npz` (**`exists = False`**), whereas `run_phase7_models.py` writes to `research/phase7/checkpoints/signals_phase7.npz` (**`exists = True`**). Update constant before any CLI/paper caller references it.

### `RT-P7-11` [`NON-BLOCKING`] — Verified Causality / Seal / Zero-OI / `RT-P6-02` Checks (`PASS`)
- Prereg SHA-256 verified (`268A440369F8E23C8AC45F7EE35BD835308E5554F769C1AE1E45B29389EA7A3E`).
- Hard seal verified: `panel.ts_ms` max = `1702854000000` (`2023-12-17T23:00:00Z < 1702857600000`); `signals_phase7.npz` `day_ts_ms` max = `1702771200000` (`2023-12-17T00:00:00Z`, `24.0h` below seal); **`0` OI fields/keys**.
- `s_ofi_z` (`RT-P6-02`): Pre-train `mean = -0.0155` (`%neg = 51.6%`, `%|s|>0.9 = 8.8%`); Selection `mean = -0.0492` (`%neg = 53.7%`, `%|s|>0.9 = 1.3%`).
- Purge Gap 1: `scaler fit_end_ms = 2022-10-09T00:00:00Z < GAP1`; `M5/M6b max_label_end_ms = 2022-10-10T00:05:00Z < GAP1` (`23.92h` gap); `M6a` per-horizon last valid days `2022-10-09` (`24h`), `2022-10-07` (`72h`), `2022-10-03` (`168h`), all `t+h+1h = 2022-10-10T01:00:00Z <= PRETRAIN_END_MS`.
- `M6b` step-0 exact `M5` parity (`0.0` across all 3 seeds); param counts exact (`M6a=4,739`, `M6b=M6c=4,705`, `M5=8`); `pretrain_d[0] = 31 >= 31` (full `32d` warmup history available).
- Minor unit-test coverage note: `test_feature_future_perturbation` ([run_phase7_models.py](file:///c:/Users/lgtm/Documents/trade/research/phase7/run_phase7_models.py#L283-L300)) perturbs floating-point arrays only (not boolean/integer mask arrays `funding_interval_h`, `is_frozen`, `contract_epoch`, `in_top30`). Manual audit of `factors.py` confirms strict causality (`[lo .. idx]` same-epoch rolling windows).

---

## Independent Verdict & Required Actions

- **Verdict:** **`BLOCKED`** (`3` `BLOCKING`, `8` `NON-BLOCKING`)
- **To Unblock Future Deployment / Research:**
  1. Fix **`RT-P7-01`** in `src/trade/risk/breaker.py` (evaluate prior-day equity anchor **before** UTC `00:00Z` rollover reset + add cooldown/rolling loss check) and add regression tests for `23:00Z→00:00Z` shocks and `23:00Z` trip-then-`00:00Z` unlock.
  2. Enforce **`RT-P7-02`** prohibition on `5×` leverage for real capital (`<= 1.0×` primary cap).
  3. Accept **`RT-P7-03`** negative scientific result: **no Phase 7 blind-OOS ML/DL model improves over `E6` (`P1`) or `N4_btcspill`**. Do **not** promote `M5`, `M6a–M6c`, or post-hoc `S1`.
  4. Fix `DEFAULT_PHASE7_SIGNALS` path (`RT-P7-10`), clarify `m_cost` prose (`RT-P7-06`), and ensure any future continual `SBS` gate uses a strictly disjoint validation window (`RT-P7-04`).
