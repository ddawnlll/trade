# Phase 2 Round 2 Pre-Registration — Vol-Normalized Trend, Downside-Asymmetry, Slow Trend-Gated Carry & Risk-Parity Combination

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 2 Round 2 backtest executes  
**Lock Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase2/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Governing & Input Documents:**
- Round 1 locked pre-registration: [phase2_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md) (SHA-256 external lock: [phase2_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.sha256))
- Round 1 sanitized report & raw JSON: [phase2_round1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round1_report.md), [phase2_round1_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round1_results.json)
- Round 2 arXiv blueprint (`6` new live-verified papers): [phase2_round2_arxiv.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_arxiv.md)
- Cost & accounting implementation: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py)
- Unsealed warehouse builder: [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py)

**Supersession Note:** This Round 2 pre-registration supersedes the provisional Round 2 placeholder names listed in [phase2_preregistration.md Sec 4.7](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md#L196-L200) (`E7_basis_mean_rev_filter` is **not** run in Round 2). Only the **`4`** exact variants specified in Sec 4 below are authorized for Round 2.  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`**, **`sourced (<url/ref>)`**, or **`assumed`**.

---

## 1. Inherited Immutable Splits, Sealed Slice, Seeds, Costs & Accounts

All governance, split boundaries, purge buffers, seeds, execution rules, cost regimes, infrastructure scenarios, and account tracks are **inherited verbatim** from [phase2_preregistration.md Sec 1–3](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md#L18-L108) (zero changes):

### 1.1 Canonical Split Boundaries & Hard Seal (`< 2023-12-18 00:00:00 UTC`)

| Slice | Role in Round 2 | Start `open_time` (UTC, incl.) | Last Valid `h=24` `open_time` (UTC, incl.) | Raw Hours (`measured`) | Valid `h=24` Bars (`measured`) | Approx. Years (`measured`) | Independent `168h` Blocks (`measured`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-11-01 00:00` / `2020-12-01 00:00` | — | `744` (`2020-12`) | — | — | — |
| **Pre-training** | Calibration & Round 2 diagnostics (non-gating) | `2021-01-01 00:00` | `2022-10-09 22:00` | `15,552` | **`15,527`** | **`1.772 yr`** | **`92.4`** (`15,527 / 168`) |
| **Purge Gap 1** | Excluded (`24h` gap + `25h` open-time buffer) | `2022-10-11 00:00` | — | `24` | `0` | — | — |
| **Selection** | **OOS Phase 2 Round 2 evaluation & kill decisions** | `2022-10-12 00:00` | `2023-12-16 22:00` | `10,368` | **`10,343`** | **`1.181 yr`** | **`61.6`** (`10,343 / 168`) |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00` | — | `24` | `0` | — | — |
| **Final** | **STRICTLY SEALED** (zero reads, zero stats, zero plots, zero debugging) | `2023-12-19 00:00` | — | `25,872` | — | `2.953 yr` | — |

- Any non-metadata access requesting `timestamp >= 2023-12-18 00:00:00 UTC` **MUST** raise `SealedSliceError`.
- **Zero Open Interest (`OI`)** (`assumed` owner decision, triggered by `51.54%` missing Pre-training OI coverage, `measured` [DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md#L62)).
- Enforce `RT-P0-04` (epoch splits + `1,440h` burn-in + forced taker close), `RT-P0-09` (`±1,000 ms` snapped funding + `Δcalc_time` interval + explicit `NaN` mask), `RT-P0-10` (daily klines patch + causal `k <= 3d` recency + hard frozen-bar mask), and the `p_bar_5m` physical-range guard (catching corrupt `p_bar_5m` outside next-1h `[low, high]`; Round 1 flagged `ARBUSDT 2023-09-19T15:00:00+00:00` with raw `p_bar_5m = 4.421188` vs next-1h `[0.8388, 0.8459]`, replaced by `open_next_1h = 0.8451`, `measured`).

### 1.2 Immutable Seeds (`assumed` locked constants)
```text
SEED_P2_BOOT  = 20260201
SEED_P2_MC_DD = 20260202
```
Sub-streams derived deterministically via `numpy.random.SeedSequence(SEED_P2_*)`. Wall-clock time, OS entropy, and hash randomization are prohibited.

### 1.3 Execution, Cost Regimes, Fixed Infra & Account Tracks
- **Fill & Risk Rules:** Post-close `5m` VWAP `P_bar` (with physical-range guard & `ohlc4_fallback` flagged/counted); forced taker close on halts (`>= 24h`), delistings, `*SETTLED` epoch exits, or monthly universe exits; `decimal.Decimal` `ROUND_FLOOR` step-size quantization; post-rounding gross leverage **`<= 1.0 + 1e-12`** (`assumed` hard zero-leverage rule); external intraday UTC daily-loss breaker **`<= -25.0%`** (`assumed` hard rule).
- **Cost Regimes** (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule), [Binance Futures FAQ](https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231) — VIP 0 `5.0 bps/side` taker, `2.0 bps/side` maker; `k_vol = 0.05` `assumed`; tier fallback RT spread `0.5 / 2.0 / 4.0 bps` & 1-way base slip `1.0 / 2.0 / 2.0 bps` `assumed`):
  1. **`taker_1x` (PRIMARY gating regime):** `taker_fee + (half_spread_bps + base_slip_bps) * 1e-4 + 0.05 * sigma_1h`.
  2. **`taker_2x` (mandatory stress regime):** `2.0 * c_one_way(taker_1x)` (doubles ALL fees, spread, base slip, vol slip).
  3. **`maker_70` (informational sensitivity ONLY):** `compute_maker_effective_cost(..., fill_prob=0.70, adverse_sel_bps=2.0)` (`9.95 / 10.40 / 11.00 bps` RT across tiers, `measured` arithmetic; `assumed` fill/adverse-selection model).
- **Fixed Infrastructure Scenarios (`assumed`; Binance API fee = `$0/mo`, `sourced`: [Binance USDS-M Futures API docs](https://developers.binance.com/docs/derivatives/usds-margined-futures/general-info)):** **`$0/mo`**, **`$2/mo`**, **`$5/mo`**, **`$10/mo`**, **`$20/mo`** (all reported per track).
- **Account Tracks (ALL `3` simulated independently; zero cross-track reuse):**
  - **`acct_10k_top30`** (`10,000 USDT`, `assumed`; `top30_pit` — PRIMARY gating track)
  - **`acct_1k_top30`** (`1,000 USDT`, `assumed`; `top30_pit`)
  - **`acct_100_alt5`** (`100 USDT`, `assumed`; `alt5_pit` — excludes `BTCUSDT`/`ETHUSDT`, `smallest_valid_order_usdt <= $6.00`, `lot_step_usdt <= $1.00`, top `5` trailing-30d `quote_volume`)

---

## 2. Immutable Round 1 Anchors (Apples-to-Apples Reference — DO NOT MODIFY)

Round 1 sanitized results (`phase2_round1_sanitized` in [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) and [phase2_round1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round1_report.md), **immutable**, `measured` on Selection `acct_10k_top30`, `taker_1x`, `$0/mo` infra):

| Anchor Edge | Net PnL ($) | Ann Log Growth | Gross SR | Net SR | Max DD | `P(DD>=30%, 12m)` | Turn/yr | Cost bps RT | Funding Income ($) | DSR (`K_nom=63`) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`E0_no_trade`** | `+0.00` | **`+0.0000`** | `+0.00` | **`+0.00`** | `0.00%` | `0.00%` | `0.0` | `0.00` | `-0.00` | `0.000` | `BENCHMARK_NULL` |
| **`E1a_tsmom`** | `+381.34` | **`+0.0317`** (`0.031697`) | `+1.12` | **`+0.80`** (`0.7987`) | `3.16%` | `0.00%` | `5.4` | `24.01` | `-15.61` | `0.0875` | `PASS` |
| **`E1b_tsmom_longflat`** | `+318.91` | **`+0.0266`** (`0.026588`) | `+1.13` | **`+0.92`** (`0.9211`) | `3.68%` | `0.00%` | `2.6` | `23.92` | `-2.18` | `0.1164` | `PASS` |
| **`E5_mom_plus_funding`** | `+198.34` | **`+0.0166`** (`0.016634`) | `+0.71` | **`+0.51`** (`0.5136`) | `2.76%` | `0.00%` | `2.7` | `24.38` | `+77.60` | `0.0449` | `PASS` |
| *`E3_funding_carry` (ref for `E7`)* | `-592.71` | `-0.0517` (`-0.051749`) | `+0.32` | `-0.46` (`-0.4599`) | `12.84%` | `0.83%` | `30.6` | `25.79` | `+1,022.79` | `0.0034` | `KILLED` |

- Round 1 results JSON, report, and `trials.parquet` rows MUST remain **completely untouched**. Round 2 MUST NOT re-run or alter Round 1 anchors; comparisons against `E1a_tsmom`, `E1b_tsmom_longflat`, `E5_mom_plus_funding`, and `E3_funding_carry` use the exact frozen Round 1 sanitized series/metrics (re-verified read-only for paired bootstrap diffs if hourly equity series are needed).

---

## 3. Shared Round 2 Causal Notation & Risk Engine (Zero OI, Strictly Causal)

- `r_{i,t} = ln(C_{i,t} / C_{i,t-1})` (masked `NaN` on frozen / cross-epoch / missing bars).
- `R_{i,t}(L) = ln(C_{i,t} / C_{i,t-L})` valid iff same `contract_epoch` at `t` and `t-L`, `>= 80%` active non-frozen bars in `(t-L, t]`.
- `sigma_{i,t}(W)` = causal rolling std (`ddof=1`) of non-frozen `r_{i,·}` over `[t-W+1 .. t]` (`min_periods = 168` for `W=720`, `72` for `W=168`, `12` for `W=24`); `sigma_ann_{i,t} = max(sigma_{i,t}(720) * sqrt(8760), 0.10)`.
- `f_{i,t}` = realized `funding_per_h` (`RT-P0-09`); `beta_720` = causal `720h` BTC beta clipped to `[0.0, 3.0]` (`min_periods = 168`, identical to Round 1 `E2`/`E3`).
- **Correlation-Preserving Covariance `Sigma_t^{(0.10)}` (`lambda_cov = 0.10`, `assumed` Round 2 fix):**
  Over past `720h` (`[t-719 .. t]`), compute pairwise-safe sample covariance `S` (`min_periods = 24`, `NaN` off-diag → `0`, `NaN` diag → median valid var or `0.10^2 / 8760`), shrink with **`lambda_cov = 0.10`**:
  $$\Sigma_t^{(0.10)} = 8760 \cdot \left(0.90\, S + 0.10\, \text{diag}(S)\right)$$
  Symmetrize `0.5 * (M + M^T)` and floor minimum eigenvalue at `1e-12` (annualized variance units).
  *(Rationale: crypto average cross-coin correlation `ρ̄ ≈ 0.60`, `sourced`: [arXiv:2412.04263](https://arxiv.org/abs/2412.04263); on `N=30`, `sqrt((1+29×0.60)/30) = 0.783` vs `0.569` at `0.50` shrinkage, `measured` arithmetic — avoiding `27%` vol understatement when scaling up.)*
- **Exact Portfolio Vol-Normalization Operator `VolNorm(w_raw, Sigma, sigma_target = 0.12)`** *(scales UP or DOWN, strictly `<= 1.0×` gross equity!)*:
  $$\hat{\sigma}_{\text{port}}(w_{\text{raw}}) = \sqrt{\max\!\left(w_{\text{raw}}^T\, \Sigma\, w_{\text{raw}},\; 0\right)}, \qquad s_{\text{vol}} = \min\!\left(\frac{0.12}{\max(\hat{\sigma}_{\text{port}}(w_{\text{raw}}),\, 10^{-8})},\; \frac{1.0}{\max(\sum_i |w_{\text{raw},i}|,\, 10^{-8})}\right)$$
  $$w_{\text{tgt}} = \begin{cases} s_{\text{vol}} \cdot w_{\text{raw}}, & \text{if } \sum_i |w_{\text{raw},i}| > 10^{-12} \\ \mathbf{0}, & \text{otherwise} \end{cases}$$
- **Exact Cap-Only Operator `VolCap(w_ls, Sigma, sigma_target = 0.12)`** *(used for `E7` beta-neutral carry where gross `<= 1.0` already sets size)*: multiply by `min(1.0, 0.12 / max(sqrt(max(w_ls^T Sigma w_ls, 0)), 1e-8))`, then divide by `max(1.0, sum_i |w_i|)`.
- Signal timestamps use strictly information available at bar `t` close; execution fills at post-close `5m` VWAP `P_bar` of bar `t+1`.

---

## 4. Locked Round 2 Candidate Variants (EXACTLY `4` — Zero Tuning, Zero OI, Strictly Causal)

### 4.1 `E6_tsmom_volnorm_12` *(Vol-Normalized Slow Multi-Horizon TSMOM)*
*arXiv basis: [2603.01298](https://arxiv.org/abs/2603.01298), [2607.19497](https://arxiv.org/abs/2607.19497), [1404.3274](https://arxiv.org/abs/1404.3274).*

- **Rebalance cadence:** Daily at **`00:00 UTC`** (forced closes / breaker checked hourly).
- **Eligibility (`e_idxs`):** `tradable`, in universe, non-frozen at `t`, finite `sigma_ann`, `sigma_720 > 0`, `can_hold_next`, and valid `R_{i,t}(L)` for **all** `L ∈ {72, 168, 336, 720}` hours.
- **Exact causal formula:**
  $$z^{(L)}_{i,t} = \frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}, \qquad s_{i,t} = \frac{1}{4}\sum_{L \in \{72,\, 168,\, 336,\, 720\}} \tanh\!\left(z^{(L)}_{i,t}\right)$$
  $$w^{\text{raw}}_{i,t} = \frac{s_{i,t}}{\sigma^{\text{ann}}_{i,t}}, \qquad w^{\text{tgt}}_t = \text{VolNorm}\!\left(w^{\text{raw}}_t,\; \Sigma_t^{(0.10)},\; 0.12\right)$$
- **Scale-invariant no-trade buffer ([1204.6488](https://arxiv.org/abs/1204.6488), fixed `kappa_b = 4.0`, `assumed`):**
  Let `G_t = sum_i |w_tgt_{i,t}|` and `c_RT_{i,t} = 2 * c_one_way_taker_1x_{i,t}` (decimal fraction).
  $$\delta_{i,t} = \frac{\max(G_t,\, 0.05)}{N_{\text{act}}} \cdot \text{clip}\!\left(4.0 \cdot c_{\text{RT},i,t}^{1/3} \cdot 0.12^{2/3},\; 0.10,\; 0.40\right)$$
  *(Check at `c_RT = 0.0025`: `4.0 × 0.1357 × 0.2433 = 0.132`, `measured` arithmetic.)*
  Execute coin `i` (`w_exec = w_tgt`) **iff** `|w_tgt_i - w_cur_i| > delta_{i,t}` **OR** `w_tgt_i == 0` **OR** (`w_tgt_i * w_cur_i < 0` AND `|w_tgt_i| > delta_{i,t}`). Exit any held coin not in `e_idxs`.
- **Expected behavior (`assumed`):** Realized vol `~10%–13%/yr`, turnover `~4–10×/yr`.
- **Kill / comparison test:** Standard survival gate (Sec 5.2) AND direct paired comparison vs `E1a_tsmom` on realized vol, `LogG`, `NSR`, `DSR`, and `taker_2x`.

### 4.2 `E6b_skew_asym_tsmom` *(Downside-Semivolatility + Fast BTC Stress-Gated TSMOM)*
*arXiv basis: [2510.19271](https://arxiv.org/abs/2510.19271), [2611.04533](https://arxiv.org/abs/2611.04533), [2605.09123](https://arxiv.org/abs/2605.09123).*

- **Rebalance cadence:** Daily at **`00:00 UTC`** for signal/sizing & exposure recovery; **hourly (`1h`)** check ONLY for newly triggered BTC defensive stress step-down (forced closes / breaker checked hourly).
- **Eligibility (`e_idxs`):** Same as `E6_tsmom_volnorm_12` (valid non-frozen active set `A_{i,t}` over `W = 720h` with `|A_{i,t}| >= 168`).
- **Signal & asymmetric long/short tilt (identical `s_{i,t}` to `E6`):**
  $$a_{i,t} = \begin{cases} s_{i,t}, & \text{if } s_{i,t} \ge 0 \\ 0.40 \cdot s_{i,t}, & \text{if } s_{i,t} < 0 \end{cases}$$
- **Causal downside semivolatility & exact PSD covariance inflation (`W = 720h`, `|A_{i,t}| >= 168`):**
  $$\sigma^-_{i,t} = \sqrt{\frac{8760}{|A_{i,t}|} \sum_{u \in A_{i,t}} \min(r_{i,u},\, 0)^2}, \qquad \sigma^{\text{eff}}_{i,t} = \max\!\left(\sqrt{2}\,\sigma^-_{i,t},\; \sigma^{\text{ann}}_{i,t},\; 0.10\right)$$
  $$\Sigma_t^{(\text{down})} = D_t\, \Sigma_t^{(0.10)}\, D_t, \qquad D_{t} = \text{diag}\!\left(\max\!\left(\frac{\sigma^{\text{eff}}_{j,t}}{\sigma^{\text{ann}}_{j,t}},\; 1.0\right)\right)$$
  *(Symmetric congruence preserves correlations and strictly guarantees PSD.)*
  $$w^{\text{raw}}_{i,t} = \frac{a_{i,t}}{\sigma^{\text{eff}}_{i,t}}, \qquad w^{\text{base}}_t = \text{VolNorm}\!\left(w^{\text{raw}}_t,\; \Sigma_t^{(\text{down})},\; 0.12\right)$$
- **Fast defensive BTC stress gate (`q_t`, evaluated every hourly bar `t` close; initial state `q = 1.00`, `q_last_rebal = 1.00`):**
  Let `stress_t = True` iff `BTCUSDT` is valid & non-frozen at `t` AND `r_{BTC,t} < -2.5 * sigma_{BTC,t}(168)` AND `sigma_{BTC,t}(24) > 1.5 * sigma_{BTC,t}(720)`.
  $$q_t = \begin{cases} 0.50, & \text{if } \text{stress}_t = \text{True} \\ \min\!\left(1.00,\; q_{t-1} + \frac{0.50}{48}\right), & \text{otherwise} \end{cases}$$
  - **On `00:00 UTC` rebalance:** `w_tgt_t = q_t * w_base_t`. Apply `E6`'s `delta_{i,t}` buffer **unless** `q_t < q_last_rebal` (step-down bypasses buffer!). Update `q_last_rebal = q_t`.
  - **On non-`00:00 UTC` hours:** Trade **only** if `stress_t == True` AND `q_{t-1} > 0.50`, scaling currently held weights uniformly by **`0.50 / q_{t-1}`** (bypasses buffer; update `q_last_rebal = 0.50`). Recovery ramps `q_t` internally over `48h` and is applied **only** at `00:00 UTC` (zero hourly micro-rebalancing).
- **Expected behavior (`assumed`):** Realized vol `~8%–11%/yr`, turnover `~5–14×/yr`, lower max DD / `P(DD>=30%, 12m)` vs `E6`.
- **Kill / comparison test:** Standard survival gate (Sec 5.2) AND direct paired comparison vs `E6_tsmom_volnorm_12` on Max DD, `P(DD>=30%, 12m)`, `NSR`, `LogG` under `taker_1x` and `taker_2x`.

### 4.3 `E7_slow_trend_gated_carry` *(Ultra-Low-Turnover `14d`-Smoothed Trend-Gated Funding Carry)*
*arXiv basis: [2605.05089](https://arxiv.org/abs/2605.05089), [2212.06888](https://arxiv.org/abs/2212.06888), [2506.08573](https://arxiv.org/abs/2506.08573), [2601.06084](https://arxiv.org/abs/2601.06084).*

- **Rebalance cadence:** Weekly, **Monday `00:00 UTC`** for full rank/fill rebalance; **daily `00:00 UTC`** (non-Monday) check ONLY to exit any held coin failing the trend gate or eligibility (forced closes / breaker checked hourly).
- **Eligibility (`e_idxs`):** `tradable`, in universe, non-frozen at `t`, `can_hold_next`, `epoch_active_run >= 336`, **complete `336h` funding history** (zero `NaN` in `[t-335 .. t]`), current `funding_interval_h > 2.0` (`RT-P0-09`), finite `sigma_ann`, finite `beta_720`, valid `R_{i,t}(336)`.
- **Smoothed pure-funding carry score & trend gate (zero `premiumIndex` noise, zero tuned weights):**
  $$C^{(336)}_{i,t} = \frac{8760}{336}\sum_{k=0}^{335} f_{i,t-k}, \qquad z^{(336)}_{i,t} = \frac{R_{i,t}(336)}{\sigma_{i,t}(720)\sqrt{336}}$$
  - **Short-eligible:** `i ∈ e_idxs` AND `z^{(336)}_{i,t} <= +1.0` AND `C^{(336)}_{i,t} >= +0.02` (`+2%/yr` exit floor; **`+0.05`** required for **new** entries!).
  - **Long-eligible:** `i ∈ e_idxs` AND `z^{(336)}_{i,t} >= -1.0`.
- **Selection & wide hysteresis (deterministic tie-break: ascending `symbol`):**
  - Target leg count `k_leg = max(1, N_active // 5)` (`6`/leg on `N=30`; `1`/leg on `N=5`).
  - Rank `C^{(336)}` descending over Short-eligible pool (`rank_desc`); rank `C^{(336)}` ascending over Long-eligible pool (`rank_asc`). Keep-band: `k_keep_S = ceil(0.40 * |pool_S|)`, `k_keep_L = ceil(0.40 * |pool_L|)`.
  - **Non-Monday daily `00:00 UTC` check:** Drop any held Short no longer Short-eligible (`z > +1.0` or `C < +0.02` or ineligible); drop any held Long no longer Long-eligible (`z < -1.0` or ineligible). If either leg becomes empty, close the other leg too (`flat`, `basket_active = False`). Re-apply weights if any exit occurs.
  - **Monday `00:00 UTC` rebalance:**
    1. Keep held Shorts in top `k_keep_S` of Short-eligible; keep held Longs in top `k_keep_L` of Long-eligible (disjoint; if overlap, exclude from both).
    2. Fill remaining Short slots up to `k_leg` from unheld Short-eligible coins with **`C^{(336)} >= +0.05`** (highest first); fill remaining Long slots up to `k_leg` from unheld Long-eligible coins (lowest `C^{(336)}` first).
    3. Balance legs to equal count `m_cnt = min(len(S), len(L))` by trimming weakest surplus names.
    4. **Basket spread gate (`2605.05089`):**
       - If `basket_active == False`: enter **only** if `m_cnt >= 1` AND **`mean_S(C^{(336)}) - mean_L(C^{(336)}) >= 0.15`** (`15%/yr`).
       - If `basket_active == True`: hold **only** if `m_cnt >= 1` AND **`mean_S(C^{(336)}) - mean_L(C^{(336)}) >= 0.05`** (`5%/yr`); otherwise close all to flat (`basket_active = False`).
- **Weighting & beta neutralization:** Identical to Round 1 `E3`: inverse-vol inside each leg (`+0.50` Long, `-0.50` Short), locked 1-step BTC-beta hedge (`alpha_short = clip((sum_Long w_i * beta_hat_i) / max(sum_Short |w_i| * beta_hat_i, 1e-6), 0.50, 2.00)`), divide by `max(1.0, sum_i |w_i|)` so gross `<= 1.0`, then apply **`VolCap(w_hedged, Sigma_t^{(0.10)}, 0.12)`** (cap-only).
- **Expected behavior (`assumed`):** Realized vol `~7%–12%/yr`, turnover `~5–10×/yr` (vs `30.6×/yr` in `E3`).
- **Kill / comparison test:** Standard survival gate (Sec 5.2) AND direct comparison vs `E3_funding_carry` (`-$592.71`, `30.6×/yr`).

### 4.4 `E8_trend_carry_riskparity` *(Fixed `70/30` Trend + Carry Risk-Parity Combination)*
*arXiv basis: [2201.06635](https://arxiv.org/abs/2201.06635), [1610.08818](https://arxiv.org/abs/1610.08818).*

- **Fixed a priori risk-budget weights (`assumed`, zero fitted blend weights):** **`0.70` `E6` + `0.30` `E7`**.
- **Rebalance cadence:** Daily at **`00:00 UTC`** (forced closes / breaker checked hourly).
- **Exact causal formula:**
  1. Compute `w^{(E6)}_t` (exact `E6_tsmom_volnorm_12` **unbuffered** target vector at `sigma_target = 0.12`, gross `<= 1.0`) and `w^{(E7)}_t` (exact `E7_slow_trend_gated_carry` target vector generated by running `E7`'s identical internal state machine — held sets & `basket_active` — on Monday `00:00 UTC` / daily trend-gate exits, carried forward between Mondays; `0` when carry spread gate is inactive).
  2. **Blend rule (union of active symbols `u_idxs`):**
     $$w^{\text{blend}}_t = \begin{cases} w^{(E6)}_t, & \text{if } \sum_i |w^{(E7)}_{i,t}| = 0 \\ 0.70\, w^{(E6)}_t + 0.30\, w^{(E7)}_t, & \text{otherwise} \end{cases}$$
     *(Cross-sleeve opposite positions on the same coin net automatically prior to trading.)*
  3. **Re-normalize to portfolio vol target `0.12` (strictly `<= 1.0×` gross equity):**
     $$w^{\text{tgt}}_t = \text{VolNorm}\!\left(w^{\text{blend}}_t,\; \Sigma_t^{(0.10)},\; 0.12\right)$$
  4. Apply `E6`'s scale-invariant `1204.6488` no-trade buffer `delta_{i,t}` (`kappa_b = 4.0`, computed with `G_t = sum_i |w_tgt_{i,t}|` and `N_act = count(union_active)`). Exit any held coin with `w_tgt == 0`.
- **Expected behavior (`assumed`):** Realized vol `~10%–13%/yr`, turnover `~5–12×/yr`.
- **Kill / comparison test:** Standard survival gate (Sec 5.2) AND incremental check vs simpler `E6` (must survive `taker_2x` with `LogG > 0` and beat `E6` on `NSR` / material bar below to earn promotion over `E6`).

---

## 5. Mandatory Metrics, Multiple-Testing Ledger (`trials.parquet`) & Survival / Stopping Rules

### 5.1 Mandatory Round 2 Metrics & Diagnostics
All Round 1 mandatory metrics ([phase2_preregistration.md Sec 5.1](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md#L206-L225)) remain required: `net_log_growth_ann`, `net_return_pct`, `net_pnl_usdt` (conservation within `1e-9` USDT, `RT-P0-08`), `gross_sharpe`, `net_sharpe` (`168h` circular block bootstrap `B = 1,000`, `SEED_P2_BOOT = 20260201`, `95%` CI + `L95`), `max_drawdown_pct`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `funding_usdt` (sign clearly labeled: `funding_income_usdt = -funding_usdt`), `p_dd30_12m` (`10,000`-path `168h` circular block-bootstrap MC, `SEED_P2_MC_DD = 20260202`, `8,760h` horizon, `25%` daily-loss breaker active inside every UTC day), `be_sr_log`, `dsr_running`, `n_trades`, `n_forced_close`, `n_rejected_min_notional`, `fill_fallback_pct`, `rounding_drag_usdt`, and nominal vs effective sample size (`T = 10,343h` vs `~61.6` independent `168h` blocks on Selection, `measured`).

**Additional Mandatory Round 2 Fields (JSON + Report):**
- `realized_vol_ann` (annualized hourly net return std)
- `avg_gross_exposure` and `max_gross_exposure` (fraction of equity)
- `pct_time_active` (fraction of bars with `sum(|w|) > 0`)
- `n_short_blocked`, `n_long_blocked`, `mean_entry_spread_ann`, `funding_income_usdt`, `price_actual_usdt` (for `E7` / `E8`)
- `n_btc_stress_triggers` (for `E6b`)
- `corr_E6_E7_hourly` (Selection & Pre-training hourly return correlation between `E6` and `E7`)
- **Paired `168h` circular block-bootstrap diffs** (`B = 1,000`, `SEED_P2_BOOT`, reporting `Δ net_log_growth_ann`, `Δ net_sharpe`, `95% CI`, `P(Δ > 0)`): **`(E6 - E1a)`**, **`(E6b - E6)`**, **`(E7 - E3)`**, **`(E8 - E6)`**, **`(E8 - E7)`**, and **`(E8 - E5)`**.

### 5.2 Cumulative Multiple-Testing Accounting (`research/trials.parquet`)
Current measured state of [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) prior to Round 2 (`measured`):
- **Total rows:** **`1,134`** = `567` raw unguarded audit rows (`phase=phase2_round1`, `63` configs × `9` metrics, **permanently preserved**, excluded from sanitized DSR `K_nominal`) + **`567` sanitized rows** (`phase=phase2_round1_sanitized`, `63` Selection configs × `9` metrics; `6` non-null strategies × `3` tracks × `3` cost regimes = `54` non-null configs + `9` `E0` null configs).
- **Round 1 sanitized empirical `K_eff` (`measured`):** `4.35` (`acct_10k_top30 taker_1x`), `6.61` (all non-flat Selection).

**Round 2 Appending & DSR Rules (STRICT — NEVER reset `K`):**
- Append every Round 2 Selection config (**`+36` Selection configs** = `4 variants × 3 tracks × 3 cost regimes`; **`+324` long-format metric rows** matching Round 1's `9` metrics/config schema, tagged `phase=phase2_round2`, `slice=selection`) **PLUS** Pre-training diagnostic rows (tagged `phase=phase2_round2`, `slice=pretrain`; Pre-training rows MUST NOT inflate Selection `K_nominal`).
- **Cumulative sanitized Selection `K_nominal`:** **`63 + 36 = 99`** configs (`10` distinct non-null strategies, `90` non-null configs, `9` `E0` null configs).
- **Primary `dsr_running`:** Deflated Sharpe Ratio (Bailey & López de Prado 2014, hourly units matched consistently, adjusting for sample skewness `γ_3` and excess kurtosis `γ_4`) computed over **ALL sanitized Selection configs** using **`K_nominal = 99`** (conservative primary).
- **Explicitly disclose alongside `K_nominal = 99`:** empirical **`K_eff`** (eigenvalue participation ratio `(Σλ)^2 / Σλ^2` of the sanitized Round 1 + Round 2 Selection hourly return correlation matrix) both for `acct_10k_top30 taker_1x` and across all non-flat sanitized Selection configs!

### 5.3 Survival / Kill Gate (Selection, `acct_10k_top30`, `taker_1x`, `$0/mo` Infra)
Unchanged from [phase2_preregistration.md Sec 5.2](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md#L226-L241):
1. **`net_log_growth_ann > 0.0` AND `net_sharpe > 0.0`**, AND
2. **`p_dd30_12m < 0.05`** (or flagged **`PASS_NEEDS_VOL_CAL`** iff `gross_sharpe > 0.50` AND `net_log_growth_ann > 0.0`), AND
3. **Strictly NOT dominated by `E0_no_trade`**.
- Any variant with `net_log_growth_ann <= 0.0` on Selection (`acct_10k_top30`, `taker_1x`) is permanently marked **`KILLED`** in `trials.parquet`.
- **`acct_100_alt5` honest note:** Under `N=5` and `VolNorm(0.12)` with `ρ̄ ≈ 0.60`, expected gross notional is `~20.8%` (`$20.80 / 5 = $4.16`/coin, `measured` arithmetic, below `$5–$6` `minNotional`). Report exact rejections honestly without modifying `alt5_pit` rules inside Round 2; concentrated `top-2`/`top-3` liquid-slot execution belongs in a separately pre-registered study if warranted.

### 5.4 Material Improvement Stopping Rule (Inherited Verbatim from Phase 2 Prereg Sec 5.3)
- **Max rounds:** `5` rounds (`assumed` cap). Early stop after **`2` consecutive non-improving rounds**.
- **Best Round 1 anchors on Selection (`acct_10k_top30`, `taker_1x`, `measured`):**
  - Best `net_sharpe`: **`E1b_tsmom_longflat` = `+0.9211` (`+0.92`)** → `+0.15` threshold = **`>= +1.0711` (`+1.07`)**
  - Best `net_log_growth_ann`: **`E1a_tsmom` = `+0.031697` (`+0.0317`)** → `+0.02` threshold = **`>= +0.051697` (`+0.0517`)**
  - *(Note: `E1b` `LogG = +0.0266`; `E1a` `NSR = +0.80`.)*
- **Exact inherited stopping definition ([phase2_preregistration.md Sec 5.3](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md#L243-L246)):** Round 2 counts as **no material improvement** if **`Δ net_sharpe < +0.15 OR Δ net_log_growth_ann < +0.02`** (i.e., strict **material improvement** requires **`Δ net_sharpe >= +0.15 AND Δ net_log_growth_ann >= +0.02`** over the running best Round 1 anchor metric!).
- **Transparent reporting:** Because the Round 2 task brief also notes `AND/OR`, the Round 2 report MUST display **both** indicators side-by-side (`pass_nsr_bar: ΔNSR >= +0.15 vs E1b`, `pass_logg_bar: ΔLogG >= +0.02 vs E1a`, and `material_improvement_strict = pass_nsr_bar AND pass_logg_bar`). Under strict Phase 2 governance, **never weaken the locked Sec 5.3 rule**: `material_improvement_strict` governs the `2`-consecutive-round stop counter!
- **"No tradable edge found"** (or no improvement over Round 1's `E1a`/`E1b`) is a **valid, successful scientific result**.

---

## 6. Independent Verification & Governance

1. **Author ≠ Verifier:** Whoever runs Round 2 does **not** certify their own outputs. The Statistician independently reruns the script and spot-checks raw unsealed OHLCV/funding/PnL calculations against `data/unsealed_panel/` and `trials.parquet`.
2. **No Final-Slice Touches:** Gap 2 + Final (`>= 2023-12-18 00:00:00 UTC`) remain **strictly sealed**.
3. **Immutability:** Once hashed in `phase2_round2_prereg.sha256`, this document is immutable; any mismatch invalidates Round 2 results until audited.

---

## 7. Lock Integrity Check (SHA-256 Verification)

The canonical SHA-256 digest of this file is stored externally in [phase2_round2_prereg.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.sha256) and verified via:

```powershell
Get-FileHash -Algorithm SHA256 "c:\Users\lgtm\Documents\trade\research\phase2\phase2_round2_prereg.md"
```
