# Phase 4 Pre-Registration — Portfolio Construction, Feasibility Tracks, 5 Stress Tests & Pre-Phase-5 DSR Gate

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 4 portfolio or stress test executes  
**Lock Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase4/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Governing & Input Documents:**
- Phase 2 Post-Fix Verification Report (`RT-P2-01` + `RT-P2-02` + `RT-P2-03`): [phase2_postfix_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_postfix_report.md)
- Phase 2 Red Team Review (`32.9×` `E9` weekday luck, `RT-P2-04`–`RT-P2-07`): [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/red_team_review.md)
- Phase 2 Round 1–3 locked strategy definitions: [phase2_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md), [phase2_round2_prereg.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md), [phase2_round3_prereg.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_prereg.md)
- Phase 3 Stage 3.1 Report (Gate 3A **FAIL** → hard stop, no Transformer, `E6_tsmom_volnorm_12` retained): [phase3_stage1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_report.md)
- Smallest viable account framework: [account_100_feasibility.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/account_100_feasibility.md)
- Split & seal guard module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)

**Parsimony & Zero-Curve-Fitting Mandate:** Phase 4 evaluates **exactly `6` locked portfolio candidates (`P0`–`P5`)** built strictly from surviving post-fix Phase 2 edges (`E6`, `E9b`, `E1b`, `E9`) — **zero** weight optimization on Selection, **zero** grid search on Selection, **zero** OI features, and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`).  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`**, **`sourced (<url/ref>)`**, or **`assumed`**.

---

## 1. Immutable Splits, Seal Guard, Seeds & Post-Fix Baseline Anchors

### 1.1 Canonical Split Boundaries & Hard Seal (`< 2023-12-18 00:00:00 UTC`)

| Slice | Role in Phase 4 | Start `open_time` (UTC, incl.) | Last Valid `h=24` `open_time` (UTC, incl.) | Raw Hours (`measured`) | Valid `h=24` Bars (`measured`) | Approx. Years (`measured`) | Independent `168h` Blocks (`measured`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00` | — | `744` | — | — | — |
| **Pre-training** | `P2` `σ_target` calibration & non-gating diagnostics | `2021-01-01 00:00` | `2022-10-09 22:00` | `15,552` | **`15,527`** | **`1.772 yr`** | **`92.4`** (`15,527 / 168`) |
| **Purge Gap 1** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00` | — | `24` | `0` | — | — |
| **Selection** | **OOS portfolio evaluation & all `5` stress tests** | `2022-10-12 00:00` | `2023-12-16 22:00` | `10,368` | **`10,343`** | **`1.181 yr`** | **`61.6`** (`10,343 / 168`) |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00` | — | `24` | `0` | — | — |
| **Final** | **STRICTLY SEALED** (zero reads, zero stats, zero plots, zero debugging) | `2023-12-19 00:00` | — | `25,872` | — | `2.953 yr` | — |

- Hard seal check (`assert_unsealed`): `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`) **<** `1702857600000` (`2023-12-18 00:00:00 UTC`, `measured` [phase2_postfix_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_postfix_report.md)). Any non-metadata request `>= 1702857600000` **MUST** raise `SealedSliceError`.
- **Effective sample size disclosure:** Selection contains `10,343` nominal hourly bars (**`61.6` independent `168h` blocks**, `measured`); under cross-coin correlation `ρ = 0.7` (`assumed`), `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arithmetic). All bootstrap CIs and paired tests resample jointly across all coins in `168h` circular blocks (`B = 1,000`).
- **Inherited data & causality hygiene:** `RT-P2-01` (`2022-03` monthly universe restored: `30` top-30 coins, `5` alt5 coins), `RT-P2-02` (zero look-ahead perturbation PASS: `max_diff[<=00:00Z] = 0.000e+00`, `diff[00:00Z] = 0.000e+00`, `diff[01:00Z] = 0.001249`, `measured`), `RT-P2-03` (zero-2026-survivorship `alt5_pit_nosurv`), `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` patch (`corrupt_pbar_replaced_count = 0`, `measured`), and zero Open Interest features.

### 1.2 Immutable Phase 4 Seeds (`assumed` locked constants)

```text
SEED_P4_STRESS = 20260401
SEED_P4_MC_DD  = 20260402
```

- All stochastic sub-streams (block-bootstrap CIs, paired diffs, stress shocks, and `10,000`-path `P(DD>=30%, 12m)` Monte Carlos) derive deterministically via `numpy.random.SeedSequence(SEED_P4_*)`. Wall-clock time, OS entropy, and hash randomization are prohibited.

### 1.3 Post-Fix Phase 2 Reference Anchors (`acct_10k_top30`, `taker_1x`, `measured`)

From [phase2_postfix_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_postfix_report.md) (after `RT-P2-01`/`02`/`03` remediation; Phase 3 Stage 3.1 Gate 3A **FAIL** retained `E6_tsmom_volnorm_12`):

| Edge | Slice | Net PnL ($) | Net Ret | Ann LogG | Net SR | Max DD | `P(DD>=30%)` | Turn/yr | `taker_2x` Net / NSR | `taker_3x` Net / NSR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_no_trade` | Sel | `+0.00` | `+0.00%` | `+0.0000` | `+0.0000` | `0.00%` | `0.00%` | `0.0` | `+0.00 / +0.00` | `+0.00 / +0.00` |
| `E1a_tsmom` | Sel | `+382.29` | `+3.82%` | `+0.0318` | `+0.8009` | `3.14%` | `0.00%` | `5.4` | `+220.19 / +0.47` | `+62.82 / +0.15` |
| `E1b_tsmom_longflat` | Sel | `+319.96` | `+3.20%` | `+0.0267` | `+0.9239` | `3.67%` | `0.00%` | `2.6` | `+231.01 / +0.68` | `+163.38 / +0.48` |
| `E5_mom_plus_funding` | Sel | `+198.72` | `+1.99%` | `+0.0167` | `+0.5144` | `2.76%` | `0.00%` | `2.7` | `+117.81 / +0.31` | `+40.59 / +0.12` |
| **`E6_tsmom_volnorm_12`** | Pre | `+2,699.99` | `+27.00%` | `+0.1348` | `+1.1353` | `10.77%` | `0.05%` | `20.3` | `+1,404.66 / +0.65` | `+284.08 / +0.19` |
| **`E6_tsmom_volnorm_12`** | **Sel** | **`+1,971.38`** | **`+19.71%`** | **`+0.1524`** | **`+1.1591`** | **`10.04%`** | **`0.08%`** | **`39.1`** | **`+682.11 / +0.47`** | **`-480.53 / -0.22`** |
| `E9_e6_weekly_rebal` | Pre | `+4,342.97` | `+43.43%` | `+0.2035` | `+1.6547` | `9.22%` | `0.00%` | `5.3` | `+4,018.18 / +1.55` | `+3,630.67 / +1.43` |
| `E9_e6_weekly_rebal` | Sel | `+537.06` | `+5.37%` | `+0.0443` | `+0.3912` | `8.98%` | `0.25%` | `9.9` | `+242.96 / +0.22` | `-52.21 / +0.04` |
| `E9b_e6_slow_horizons` | Pre | `+3,105.24` | `+31.05%` | `+0.1526` | `+1.2932` | `12.69%` | `0.01%` | `13.7` | `+2,204.61 / +0.97` | `+1,342.77 / +0.63` |
| `E9b_e6_slow_horizons` | Sel | `+1,320.40` | `+13.20%` | `+0.1050` | `+0.8254` | `14.99%` | `0.26%` | `28.0` | `+417.56 / +0.32` | `-433.99 / -0.20` |

- **Known `E9` weekday timing luck (`measured`, [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/red_team_review.md#L76-L88)):** Rebalance-day sweep across Mon–Sun `00:00Z` produced a **`32.9×` dollar spread** on Selection (`Sat +$41.22, NSR +0.094` vs `Fri +$1,355.29, NSR +0.836`, `ΔNSR = 0.74`) and `4.2×` on Pre-training (`Wed +$1,286.35` vs `Sun +$5,369.26`, `ΔNSR = 1.39`).

---

## 2. Exact Locked Portfolio Candidates (`P0`–`P5`, Zero Selection Tuning)

Shared causal primitives inherited verbatim from [phase2_round2_prereg.md Sec 3](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md#L73-L94):
- Covariance matrix `Sigma_t^{(0.10)} = 8760 * (0.90 * S + 0.10 * diag(S))` over trailing `720h` (`min_periods = 24`, symmetrized, min eigenvalue floored at `1e-12`).
- Vol-normalization operator `VolNorm(w_raw, Sigma, sigma_target)`: scales UP or DOWN to target annualized vol `sigma_target`, strictly capped at **trade-time gross leverage `<= 1.0 + 1e-12`**.
- Scale-invariant no-trade buffer (`1204.6488`):
  $$\delta_{i,t}(\kappa_b, \sigma_{\text{target}}) = \frac{\max(G_t,\, 0.05)}{N_{\text{act}}} \cdot \text{clip}\!\left(\kappa_b \cdot c_{\text{RT},i,t}^{1/3} \cdot \sigma_{\text{target}}^{2/3},\; 0.10,\; 0.40\right)$$
  Execute coin `i` (`w_exec = w_tgt`) **iff** `|w_tgt_i - w_cur_i| > delta_{i,t}` **OR** `w_tgt_i == 0` **OR** (`w_tgt_i * w_cur_i < 0` AND `|w_tgt_i| > delta_{i,t}`).
- **Hourly safety rules on ALL candidates (`P1`–`P5`):** Forced taker closes on delistings, `*SETTLED` epoch exits, halts (`>= 24h`), or monthly universe exits, plus the **external `-25.0%` UTC daily-loss breaker** (`assumed`), run **every hour** outside the signal model.

| Candidate ID | Construction (Exact, Frozen A Priori — Zero Selection Curve-Fitting) | Rebal Cadence | Buffer `κ_b` | Risk Target / Cap | Scientific Hypothesis Tested |
| --- | --- | :---: | :---: | :---: | --- |
| **`P0_no_trade`** | Zero line (`w = 0` always; `0%` return, `0%` DD). | — | — | `0%` vol, `0×` gross | Null capital-preservation baseline. |
| **`P1_e6_base`** | Surviving post-fix **`E6_tsmom_volnorm_12`** (`{72, 168, 336, 720}h`, `λ_cov = 0.10`, `σ_ann` floor `0.10`). | Daily `00:00Z` | `4.0` | `σ_target = 0.12`, `≤ 1.0×` gross | Primary Phase 2/3 survivor benchmark. |
| **`P2_e6_volcal_pretrain`** | Identical `E6` with **`σ_target*`** chosen **strictly on Pre-training** (`2021-01 → 2022-10`, `acct_10k_top30`, `taker_1x`) over grid **`{0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20}`** (`7` values) to **maximize expected Pre-training net log growth** subject to **`P(DD>=30%, 12m) < 0.05` AND `≤ 1.0×` trade-time gross**, then **frozen** across ALL Selection tracks & stress tests. | Daily `00:00Z` | `4.0` *(at `σ_target*`)* | `σ_target*`, `≤ 1.0×` gross | Tests whether Pre-training Kelly-constrained vol scaling improves Selection log growth without blowing tail DD. |
| **`P3_e6_e9b_blend`** | Equal **`50/50` risk-budget blend** of unbuffered **`E6`** (`{72, 168, 336, 720}h`, `VolNorm(0.12)`) + unbuffered **`E9b`** (`{168, 336, 720, 1440}h`, `VolNorm(0.12)`): `w_blend = 0.50 * w_E6 + 0.50 * w_E9b`, then **`VolNorm(w_blend, Sigma_t^{(0.10)}, 0.12)`**. | Daily `00:00Z` | `4.0` | `σ_target = 0.12`, `≤ 1.0×` gross | Tests horizon diversification (`3d–30d` + `7d–60d`) & turnover drag reduction. |
| **`P4_e6_e1b_blend`** | Equal **`50/50` risk-budget blend** of unbuffered **`E6`** (L/S, `VolNorm(0.12)`) + unbuffered **`E1b`** (L/F, `{24, 72, 168, 336}h`, `a = max(0, s)`, scaled to `σ_target = 0.12` via **`VolNorm(w_raw_E1b, Sigma_t^{(0.10)}, 0.12)`**): `w_blend = 0.50 * w_E6 + 0.50 * w_E1b_12`, then **`VolNorm(w_blend, Sigma_t^{(0.10)}, 0.12)`**. | Daily `00:00Z` | `4.0` | `σ_target = 0.12`, `≤ 1.0×` gross | Tests whether adding ultra-low-turnover L/F (`2.6×/yr`, `E1b`) reduces drawdown, turnover, and crash risk. |
| **`P5_e6_e9_blend`** | Equal **`50/50` risk-budget blend** of unbuffered **`E6`** (daily `00:00Z`, `VolNorm(0.12)`) + **`E9`** (weekly **Mon `00:00Z`** `VolNorm(0.12)` held forward Tue–Sun; forced closes hourly): `w_blend = 0.50 * w_E6 + 0.50 * w_E9`, then **`VolNorm(w_blend, Sigma_t^{(0.10)}, 0.12)`**. | Daily `00:00Z` *(E9 sleeve Mon `00:00Z`)* | `4.0` | `σ_target = 0.12`, `≤ 1.0×` gross | Tests cadence diversification vs `E9`'s **`32.9×`** Selection weekday timing luck. |

### 2.1 Detailed Rules for `P2` Pre-Training Calibration (Zero Selection Peeking!)

- Evaluate all `7` grid points `σ ∈ {0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20}` **strictly** on Pre-training (`2021-01-01 00:00Z → 2022-10-09 22:00Z`, `acct_10k_top30`, `taker_1x`, `$0/mo` infra), using `10,000`-path `168h` circular block-bootstrap MC (`SEED_P4_MC_DD = 20260402`, `8,760h` horizon, `25%` daily-loss breaker) to compute `P(DD>=30%, 12m)` at each `σ`.
- **Feasible set:** `F = {σ : P(DD>=30%, 12m) < 0.05 AND max_trade_time_gross <= 1.0 + 1e-12}`.
- **Selection rule (deterministic):** If `F` is non-empty, `σ_target* = argmax_{σ ∈ F} net_log_growth_ann(pretrain)` (ties broken by **smallest `σ`**). If `F` is empty, select `σ_target* = 0.08` and flag `P2_CALIBRATION_NO_FEASIBLE_FALLBACK`.
- **Freeze rule:** Once `σ_target*` is selected from Pre-training, **never** recalibrate on Selection or per account track — run that single frozen `σ_target*` across all tracks and stress tests. (Log the entire `7`-row Pre-training calibration table in `phase4_results.json` and report.)
- **Note on `P4` sleeve scaling & empty `E1b`:** Because raw `E1b` realizes only `2.9%` vol on Selection (`measured` [phase2_round3_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_report.md)) while `E6` targets `12.0%`, pre-scaling `E1b` via `VolNorm(..., 0.12)` ensures true equal `50/50` ex-ante risk weighting. When `E1b` is fully flat (bear regime), `0.50 * w_E6` is passed to the outer `VolNorm(..., 0.12)`, which restores portfolio target vol to `0.12`; report `%` of days where `E1b == 0` alongside `corr(E6, E1b)`, `corr(E6, E9b)`, and `corr(E6, E9)`.
- **Note on `P5` weekday diagnostic:** Informational only — also note whether `P5` cuts `E9`'s weekday sensitivity vs standalone `E9`. Do **not** optimize `E9`'s rebalance weekday (`Mon` stays locked!).
- **Note on `RT-P2-05` passive MTM drift:** Record `max_gross_ratio_hourly` (between-rebalance mark-to-market gross / equity) for every candidate `P0`–`P5` and verify trade-time `gross / equity <= 1.0 + 1e-12` on every rebalance. Also report an informational `1.02×` passive-drift trim check for `P1_e6_base` (matching Red Team recommendation; non-gating).

---

## 3. All 5 Account & Feasibility Tracks (ALWAYS Reported Separately)

**Strict separation rule:** Never reuse `30`-coin results (`10k`/`1k`) to represent `100 USDT` feasibility. Every candidate `P0`–`P5` runs independently on Tracks `1–4` with exact `Decimal` `ROUND_FLOOR` step-size quantization and `<= 1.0×` trade-time equity cap:

| # | Track ID | Capital (`assumed`) | Universe | Role / `trials.parquet` Accounting |
| :---: | --- | ---: | --- | --- |
| 1 | **`acct_10k_top30`** | `10,000 USDT` | `top30_pit` | **Primary evaluation & stress-test track** (counted in `K_nominal`). |
| 2 | **`acct_1k_top30`** | `1,000 USDT` | `top30_pit` | Small-account cross-sectional track (counted in `K_nominal`). |
| 3 | **`acct_100_alt5_nosurv`** | `100 USDT` | `alt5_pit_nosurv` (`RT-P2-03`) | **Canonical zero-survivorship `$100` track** (`Decimal` floor, `≤ 1.0×` equity; counted in `K_nominal`). |
| 4 | **`acct_100_alt5`** | `100 USDT` | `alt5_pit` (legacy live-filter) | **Informational continuity check only** vs Phase 2 reports (NOT counted in `K_nominal`). |
| 5 | **Smallest Viable Account Matrix** | Continuous equity sweep | Both `top30_pit` & `alt5_pit_nosurv` | Computed **separately per candidate (`P1`–`P5`, where `P1 = E6`)** across Order-Fit, Rebalanceable, and `≤ 5%/yr` Fixed-Cost tiers (`$0/$2/$5/$10/$20/mo`). |

### 3.1 Exact Definitions for Track 5 — Smallest Viable Account (`E6`/`P1`, `P2`, `P3`, `P4`, `P5`)

Using each candidate's Selection `avg_gross_exposure` (`G_avg`), median active coin count (`N_act`), and empirical `median(|Δw|)` per non-zero rebalance trade (alongside the standardized Phase 0 `10%` rebalance benchmark), compute strictly `<= 1.0×` equity minimums across **3 tiers**:

1. **Order-Fit Minimum (`E_order_fit`):** Smallest account equity `E` where `>= 80%` (and report `100%`!) of active slot target notionals satisfy `smallest_valid_order_usdt <= E * (G_avg / N_act)` (zero leverage).
2. **Rebalanceable Minimum (`E_rebal`):** Smallest account equity `E` where **both** `smallest_valid_order_usdt <= E * q_50(|Δw|)` **AND** `lot_step_usdt <= 0.05 * E * q_50(|Δw|)` for the binding/median coin in the basket (`top30_pit` and `alt5_pit_nosurv` reported separately!), cross-checked against simulated `% rejected min_notional` and `rounding_drag_usdt` at `E ∈ {$100, $250, $500, $1,000, $2,500, $5,000, $10,000, $25,000}`.
3. **Fixed-Cost `≤ 5.0%/yr` Minimum (`E_fixed = 12 × monthly_cost / 0.05`, `measured` arithmetic on `assumed` VPS tiers):**
   - `$0/mo` (local/free compute): **`$0`**
   - `$2/mo`: **`$480`**
   - `$5/mo`: **`$1,200`**
   - `$10/mo`: **`$2,400`**
   - `$20/mo`: **`$4,800`**
   - Also report strategy-specific **`SR drag <= 0.25`** (`E_sr_drag = (12 × monthly_cost) / (0.25 × σ_realized)`), and **Combined Smallest Practical Account = `max(E_order_fit, E_rebal, E_fixed)`** per candidate and fixed-cost tier!

---

## 4. ALL `5` Mandatory Stress Tests (`Selection`, `2022-10-12 → 2023-12-16 22:00Z`, STRICTLY `< 2023-12-18 00:00Z`)

Executed on **`acct_10k_top30`** (and `taker_2x`/`3x` + delay + crash/downtime summary also reported for `acct_1k_top30` and `acct_100_alt5_nosurv` where applicable), using **`SEED_P4_STRESS = 20260401`** and **`SEED_P4_MC_DD = 20260402`**:

| # | Stress Test | Exact Pre-Registered Protocol | Mandatory Output Metrics |
| :---: | --- | --- | --- |
| **1** | **Doubled costs (`2×`) + `3×` sensitivity** | Multiply ALL one-way taker costs (`VIP 0 taker_fee + half_spread + base_slip + k_vol * sigma_1h`) by **`2.0×`** (`taker_2x`). Also run **`3.0×`** (`taker_3x`) and solve/interpolate **break-even cost multiplier `m*`** where `net_log_growth_ann(m*) = 0.0`. | Net PnL, Ann LogG, Net SR, Max DD, `P(DD>=30%)`, avg cost bps RT, `taker_3x` Net/NSR/LogG, and exact **`m*`**. |
| **2** | **Delayed fills (`+1h` latency)** | Execute target weights computed at bar `t` close at **`p_bar_5m[t+1]`** instead of **`p_bar_5m[t]`** (full `1h` latency penalty across ALL entries, exits, and rebalances; safe handling at slice end / halts / epoch exits without look-ahead). | Net PnL, Ann LogG, Net SR, `ΔLogG` vs baseline `t`, `ΔNSR` vs baseline, Max DD, Turnover. |
| **3** | **Flash crash (`-30%` 1h shock)** | Identify the worst **peak-long-exposure** bar in Selection: `t* = argmax_t sum_i max(w_cur_{i,t}, 0)` (causal state right before bar return). Inject a simultaneous **`-30.0%`** 1h multiplicative price shock (`× 0.70`) across **ALL active coins** during bar `t*`. Verify **external `25%` UTC daily-loss breaker** executes **outside** any signal model. *(Also run a deterministic **unit-test check** at `gross_long = 0.95×`, `-30%` shock → `-28.5%` loss verifying the external breaker trips and flattens to `0` even if `t*` exposure is `< 0.833×`!)* | Shock bar UTC timestamp `t*`, `gross_long(t*)`, `gross_net(t*)`, single-bar PnL ($ and %), post-shock Max DD, **external `25%` breaker fired (`True/False`)**, final Net PnL, recovery days, unit-test breaker assertion (`PASS/FAIL`). |
| **4** | **Correlation → `1.0`** | **(a) Covariance stress:** Override all off-diagonal pairwise correlations inside `Σ_t` to **`ρ = 1.0`** (`Σ_t^{(ρ=1)} = σ_t σ_t^T`, preserving marginal vols `diag(Σ_t)` and flooring min eigenvalue at `1e-12`), re-run `VolNorm` & full Selection backtest. **(b) Tail-shock `10,000`-path MC (`SEED_P4_MC_DD = 20260402`):** `8,760h` horizon, `168h` circular block bootstrap with **`ρ = 1.0` synchronized tail shocks** (whenever market standardized return `|z_mkt,t| > 2.0`, replace all coin returns at bar `t` with `(σ_{i,t} / σ_{mkt,t}) * r_{mkt,t}`, preserving marginal vols while forcing exact `ρ = 1.0` co-movement; `25%` daily-loss breaker active inside every UTC day!). | **(a)** Realized vol, avg/max gross, Net PnL, Ann LogG, Net SR, Max DD vs baseline `λ_cov = 0.10`. **(b)** Baseline `P(DD>=30%, 12m)` vs **`ρ = 1.0` tail-shock `P(DD>=30%, 12m)`**, median & `95th` pct simulated Max DD, breaker trip rate across `10,000` paths. |
| **5** | **Exchange downtime (`6h` and `24h`)** | Freeze **ALL** trading, rebalancing, exits, stops, and breaker liquidations (**positions ride completely unhedged** through realized market moves and funding settlements!) starting at: **(a)** **`t_vol` = highest-volatility bar in Selection** (`argmax_t σ_EW(24)`, equal-weighted active `top30_pit` causal `24h` realized vol) for **`6h`** AND **`24h`**; **(b)** **rolling worst-case `24h` window** (`min_t` realized unhedged `24h` portfolio return across all Selection bars where trading is frozen for `[t, t+24h)`). | `t_vol` UTC timestamp, `6h` & `24h` unhedged PnL ($ and %), Max DD during downtime, end-of-Selection Net PnL & Net SR, worst-case rolling `24h` start UTC & unhedged loss ($ and %). |

- **Cost regimes tested across tracks:** `taker_1x` (primary), `taker_2x` (mandatory stress), `maker_70` (informational sensitivity only: `fill_prob=0.70, adverse_sel_bps=2.0`, `assumed`). Fixed infra scenarios (`$0/$2/$5/$10/$20/mo`, `assumed`) reported on all primary tracks.

---

## 5. Multiple-Testing Ledger (`research/trials.parquet`), Pre-Phase-5 DSR & Strict Honesty Rule

### 5.1 Current Measured Ledger State Entering Phase 4 (`research/trials.parquet`)

Verified directly from [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) and [phase3_stage1_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_results.json) (`measured`):
- **Total data rows:** **`2,511`** (`2,512` lines incl. header)
  - `phase2_round1, selection`: `567` raw audit rows (preserved intact, **excluded** from sanitized `K_nominal`).
  - `phase2_round1_sanitized, selection`: `567` rows (`63` configs).
  - `phase2_round2, pretrain`: `324` rows (`36` configs; **excluded** from Selection `K_nominal`).
  - `phase2_round2, selection`: `324` rows (`36` configs).
  - `phase2_round3, pretrain`: `162` rows (`18` configs; **excluded** from Selection `K_nominal`).
  - `phase2_round3, selection`: `162` rows (`18` configs).
  - `phase3_stage1, selection`: `405` rows (`45` configs).
- **Cumulative sanitized Selection `K_nominal` entering Phase 4:** **`63 + 36 + 18 + 45 = 162`** configs (`measured`).
- **Empirical `K_eff` entering Phase 4:** **`5.1225`** (`acct_10k_top30 taker_1x`, `17` non-flat) | **`8.4415`** (all `153` non-flat Selection configs) (`measured`).

### 5.2 Phase 4 Appending Rules & Exact `9`-Metric Schema

- **Selection configs appended (`phase = phase4_portfolio`, `slice = selection`):**
  - **`6` candidates (`P0`–`P5`) × `3` primary tracks (`acct_10k_top30`, `acct_1k_top30`, `acct_100_alt5_nosurv`) × `3` cost regimes (`taker_1x`, `taker_2x`, `maker_70`) = `54` configs × `9` metrics = `486` rows**.
  - **Cumulative `trials.parquet` data rows after Phase 4:** **`2,511 + 486 = 2,997`** (`measured` arithmetic; if optional `slice = pretrain` diagnostic rows are appended, exclude from Selection `K_nominal` and document exact count).
  - **Cumulative sanitized Selection `K_nominal` after Phase 4:** **`162 + 54 = 216`** configs.
  - **Conservative audit sensitivity `K_nominal_w_grid`:** Also disclose **`DSR(K = 223)`** (`216 + 7` Pre-training `σ_target` grid points evaluated for `P2`) alongside primary **`DSR(K_nominal = 216)`**!
- **Schema continuity:** Match the existing `9` metric names in `trials.parquet` verbatim (`net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running`) and store `be_sr_log` in `notes`, `phase4_results.json`, and the Phase 4 report (consistent with `phase3_stage1` disclosure).
- **Mandatory DSR & uncertainty outputs per candidate:** Bailey & López de Prado (2014) hourly-matched **`DSR(K_nominal = 216)`** (primary), **`DSR(K_nominal_w_grid = 223)`**, **`DSR(K_eff_10k)`**, **`DSR(K_eff_all)`**, **`PSR(K = 1)`**, sample skewness `γ_3`, excess kurtosis `γ_4`, `168h` circular block-bootstrap `95%` CIs (`B = 1,000`, `SEED_P4_STRESS`), **paired `168h` diffs vs `P1_e6_base`** (`P2 - P1`, `P3 - P1`, `P4 - P1`, `P5 - P1`: `ΔLogG`, `ΔNSR`, `95%` CI, `P(Δ > 0)`), and `var_sr_hourly` + hurdle `SR_0_ann`.

### 5.3 Selection Pass / Candidate Choice Rule (`acct_10k_top30`, `taker_1x`)

A portfolio candidate `P ∈ {P1, P2, P3, P4, P5}` passes Phase 4 Selection screening iff **ALL** hold:
1. `net_log_growth_ann(taker_1x) > 0.0` **AND** `net_sharpe(taker_1x) > 0.0`.
2. Baseline `P(DD>=30%, 12m) < 0.05` (stress `ρ = 1.0` `P(DD>=30%, 12m)` disclosed prominently beside it).
3. Survives **doubled costs (`taker_2x`)** with `net_log_growth_ann > 0.0`.
4. Survives **delayed fills (`+1h`)** with `net_log_growth_ann > 0.0`.
5. External `25%` daily-loss breaker unit test passes (`PASS`).
- **Pre-Phase-5 lead candidate:** Highest `net_log_growth_ann(taker_1x)` among passing candidates (if no blend `P2`–`P5` beats `P1_e6_base` with paired `P(ΔLogG > 0) >= 0.50` AND lower or matched risk, retain simpler **`P1_e6_base`**!). If **zero** candidates pass, `P0_no_trade` wins and Phase 5 does **not** recommend trading.

### 5.4 **STRICT HONESTY RULE — Pre-Phase-5 `DSR < 50%` Warning Mandate**

> **MANDATORY HONESTY GATE:** If **`DSR(K_nominal = 216) < 0.50` (`50%`)** on Selection at the end of Phase 4 for the selected lead candidate (and/or all candidates `P1`–`P5`):
> 1. Phase 4 **MUST** label the candidate **`LOW_DSR_UNVALIDATED`** (NOT "statistically significant", NOT "validated edge", NOT "live-ready").
> 2. Phase 5 **MUST** prominently record that exact `DSR(K_nominal)` value, explicitly warn the owner that **Selection does NOT provide `>= 50%` confidence of a true positive Sharpe after accounting for `K_nominal = 216` cumulative tests** (plus disclose `PSR(K=1)` and `K_eff`), and require **explicit informed owner acknowledgment** **before** any Final-slice (`>= 2023-12-19 00:00:00 UTC`) unlock decision occurs.
> 3. *"No statistically validated edge found after multiple testing"* is a **valid, successful scientific outcome**. Never reset `K_nominal`, never hide failed rows, never weaken a test.

---

## 6. Independent Verification & Governance

1. **Author ≠ Verifier:** Whoever runs Phase 4 does **not** certify their own outputs. The Statistician independently reruns the Phase 4 script and spot-checks raw unsealed `data/unsealed_panel/` data, `P2` Pre-training-only calibration isolation, all `5` stress-test mechanics, external `25%` breaker firing, `Decimal` `$100` `alt5_pit_nosurv` quantization, `trials.parquet` integrity (`2,997` rows, `K_nominal = 216`), and DSR arithmetic.
2. **No Final-Slice Touches:** Gap 2 + Final (`>= 2023-12-18 00:00:00 UTC`) remain **strictly sealed**.
3. **Immutability:** Once hashed in [phase4_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.sha256), this file is immutable; any byte mismatch invalidates Phase 4 results until audited.

---

## 7. Lock Integrity Check (SHA-256 Verification)

The canonical SHA-256 digest of this file is stored externally in [phase4_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.sha256) and verified via:

```powershell
Get-FileHash -Algorithm SHA256 "c:\Users\lgtm\Documents\trade\research\phase4\phase4_preregistration.md"
```
