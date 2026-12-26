# Phase 4B Independent Red Team Review (Strict Isolation)

**Reviewer:** Independent Red Teamer  
**Date (UTC):** `2026-12-25` (`measured` session date)  
**Scope:** Phase 4B artifacts (`research/phase4b/*`), `research/trials.parquet`, `research/pipeline/*`, and `docs/RED_TEAM.md`. Zero access to `research/round1/*`, `docs/DECISIONS.md`, or sealed slice (`>= 2023-12-18 00:00:00 UTC`).  
**Verdict Summary:** **`0 BLOCKING`** / **`7 NON-BLOCKING`** (`RT-P4B-01..07`).  
**Phase 4B Close Verdict:** **`PASS`** — **Honest negative result confirmed.** Zero implementation bugs sabotaged `R1–R4`; **`0/7`** variants pass Bar A (`+10.0%/mo`) and **`0/7`** pass Bar B (vs `P1_e6_base`) on all `3` tracks; `max DSR(K=258) = 2.26%` (`LOW_DSR_UNVALIDATED`). Retain **`P1_e6_base` (`σ = 0.12`, `LOW_DSR_UNVALIDATED`)** or `P0_no_trade`; **do NOT unlock Final** without explicit owner sign-off.

---

## 1. Verification of the 5 Red Team Attack Axes

### Axis 1 — Intra-Bar Stop / TP / Trail Realism & Strict Causality (`PASS`)

- **Prereg SHA-256 lock:** `14A8FB088CE16C5B809FB3B6EE00A2404CC914D09AF2F3B7BDC206A6588D1CC7` — exact match (`measured`).
- **Fill-time alignment verified:** On `BTCUSDT` Selection (`measured`), `mean|p_fill[t] - open[t]| = 28.22 bps`, `mean|p_fill[t] - close[t]| = 5.47 bps`, and **`mean|p_fill[t] - open[t+1]| = 5.46 bps`**. Thus `entry_t = t` signals at bar `t` close, fills at `p_bar_5m[t+1]` (inside first `5 min` of bar `t+1`), and `u >= t_entry + 2` cleanly avoids checking `low[t+1]` before entry.
- **Perturbation causality test (zero peek at `high[t]`/`low[t]`/`atr24[t]`):** Setting `atr24[t0:, :] = 999.0` at non-`00:00Z` bar `t0 = s_sel + 245` (`measured`):
  - **`R4_e6_lev2x_trail`:** `max|Δr| before t0 = 0.000e+00`, **`|Δr| AT t0 = 0.000e+00`**, `max|Δr| after t0 = 3.521e-02`.
  - **`R3_tsmom_trail_1R`:** `max|Δr| before t0 = 0.000e+00`, **`|Δr| AT t0 = 0.000e+00`**, `max|Δr| after t0 = 2.675e-01`.
- **Real-data `STEP 3` event counts (`acct_10k_top30`, Selection, `taker_1x`, `measured`):**
  - Independent loop replay matched `phase4b_results.json` to the penny (`R1=$963.97`, `R2=$389.14`, `R3=$1,870.67`, `R4=$7,675.38`).
  - `SL+TP` same-bar tie-breaks (`SL`-first): `R1 = 3`, `R2 = 1`, `R3 = 0`, `R4 = 0`.
  - Gap-through `SL` (`min(open, SL)` / `max(open, SL)`): `R1 = 20`, `R2 = 11`, `R3 = 175`, `R4 = 380`.
  - Gap-through `TP` (capped at exact `TP`): `R1 = 9`, `R2 = 4`.
- **Minor caveats logged:** Unmonitored `t_entry + 1` bar breaches (`RT-P4B-03`, `1.08%–2.19%`) and skipped exit-bar funding (`RT-P4B-04`, `<$10` net).

### Axis 2 — Liquidation & Leverage Realism (`PASS`)

- **Why `L3 (5× lev)` had `0` liquidations (`min Eq/MM = 18.39×`, `measured`):**
  1. `VolNorm(σ_target = 0.60, G_max = 5.0)` keeps **`avg_gross = 1.707×`** Selection (`0.951×` Pre-train; `1.042×` `$100 alt5_pit_nosurv`). Only **`6.50%`** of hourly checks exceed `3.0×`, **`3.11%`** exceed `4.0×`, and **`0.24%`** (`49` checks) exceed `5.0×` (`max_gross_hourly = 5.351×`).
  2. Exact `min Eq/MM` check (`measured`): `18.3943×` occurred at `eq_ref = $13,556.32`, `eq_mark = $11,231.23` (`-17.15%` simultaneous intra-bar adverse move across ALL `29` open positions), `mm_req = $610.58`, `gross = 4.6515×`. Near peak gross (`>5.0×`), `L3` held balanced books (`13L / 15S` at `5.329×`), and liquidating at `5.351×` (`MMR = 1.0%`) requires a simultaneous **`17.51%`** 1-hour adverse move on *every* long (`low`) and short (`high`) simultaneously (`(1 - G·MMR) / (G·(1 + MMR))`, `measured` arithmetic).
  3. **Code path verified on real data:** Total `check_cross_margin_liquidation` calls = `20,684` (`= 2 × 10,342`, `max_n_held = 30`). Injecting a synthetic wipeout wick (`low = 0.05×open`, `high = 3.00×open`) at `s_sel + 2500` (`eq_ref = $16,968.75`, `29` positions) triggered **`liquidations = 1, ruin = True, eq_end = $0.00, liq_clearance_fee = $4.77`** (`measured`).
- **Independently verified `L3` drawdown risk:** Recomputing `mc_dd_diagnostics` with `SEED_P4B_MC_DD` matched JSON identically: **`p_dd30_12m = 90.49%`** (`median DD = 42.73%`, `p95 = 65.69%`, `p99 = 74.25%`); `ρ = 1.0` tail-shock MC: **`99.15%`** (`median DD = 57.97%`, `p95 = 81.56%`, `breaker_trip_path_rate = 24.81%`).

### Axis 3 — Why `R1–R4` Lost `-$8,129` to `-$9,611`: Bug vs Genuine? (`PASS — 100% GENUINE`)

No inverted `SL/TP` sign, double-counted costs, wrong `ATR_24` unit, or broken `risk_frac` sizing exists (`max PnL conservation err = 2.60e-10 USDT` across all `84` runs). **Zero-cost and `1×`-stop-slippage ablations (`acct_10k_top30`, Selection, `measured`):**

| Variant | Normal (`2×` SL slip) Net / SR / Tx | `1×` SL slip only Net / SR / Tx | **Zero Tx Cost** Net / SR / DD | Win % / Real R (norm) | Breakeven `p` / `E[R]` |
| --- | ---: | ---: | ---: | :---: | :---: |
| `L1_e6_lev2x_s24` | `+$4,326.03` / `+1.23` / `$2,612` | `+$4,326.11` / `+1.23` / `$2,612` | `+$7,961.34` / `+1.91` / `17.1%` | `24.3%` / `3.56` | — |
| `R1_tsmom_2R_1R` | `-$9,036.03` / `-1.28` / `$15,207` | `-$8,702.02` / `-1.06` / `$14,325` | **`-$2,646.39`** / `+0.30` / `83.6%` | `34.4%` / `1.75` | `36.3%` / `-0.053R` |
| `R2_tsmom_3R_1R` | `-$9,610.86` / `-1.64` / `$7,822` | `-$9,491.73` / `-1.47` / `$7,060` | **`-$8,016.14`** / `-0.53` / `91.6%` | `24.9%` / `2.57` | `28.0%` / `-0.109R` |
| `R3_tsmom_trail_1R` | `-$8,129.33` / `-0.85` / `$27,838` | `-$6,647.37` / `-0.39` / `$27,943` | **`+$25,233.06`** / `+1.54` / `53.4%` | `34.1%` / `1.80` | `35.7%` / `-0.047R` |
| `R4_e6_lev2x_trail` | `-$2,324.63` / `-1.09` / `$7,608` | `-$1,075.12` / `-0.42` / `$6,613` | **`+$6,872.21`** / **`+2.47`** / **`9.7%`** | `34.7%` / `1.72` | `36.8%` / `-0.055R` |

- **Proof of zero bug:** `R3` earns **`+$25,233.06 (+252.3%, SR +1.54)`** and `R4` earns **`+$6,872.21 (+68.7%, SR +2.47, DD 9.7%)`** at zero tx cost. Their live losses are **pure taker turnover drag** (`R3: 789.2×/yr, $27,838 tx`; `R4: 217.0×/yr, $7,608 tx`; `2×` stop slippage adds only `$1,482` on `R3` and `$1,250` on `R4` — even `1×` slip loses `-$6,647` / `-$1,075`!). Meanwhile `R1` and `R2` lose **even at zero tx cost** (`-$2,646` / `-$8,016`) because hard `2R/3R` TP truncates TSMOM's right-tail winners (`+1.88R`/`+2.76R` zero-cost realized R vs `34.4%`/`24.9%` win rate), plus `2022-11-10 13:00Z` breaker trips.

### Axis 4 — `R4` vs `L1` Re-Entry Cooldown & Stop-Width Diagnostic (`PASS — GENUINE FAILURE`)

Measured `top30_pit` `00:00Z` `ATR_24(1h) / close` is **`median = 1.185%`** (`p10 = 0.602%`, `mean = 1.354%`, `p90 = 2.256%`), so `2.5 × ATR_24 = 2.963%` — literally **`0.504×`** of the median `24h` High–Low range (**`5.88%`**). That causes `9,743` trail exits (`22.6/day`). Diagnostic ablations (NOT tuning, `acct_10k_top30`, Selection, `taker_1x`, `measured`):

| Diagnostic Sweep | `gross ($)` | `tx ($)` | `net ($)` | `SR` | `DD` | `avgG` | `turn/yr` | `n_trail` | `0×` Net / SR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `trail=2.5×, cd=0h` *(prereg)* | `+5,283.73` | `7,608.35` | `-2,324.62` | `-1.09` | `31.99%` | `0.355×` | `217.0` | `9,743` | `+$6,872 / +2.47` |
| `trail=2.5×, cd=24h` | `+2,989.91` | `4,380.41` | `-1,390.50` | `-0.93` | `23.89%` | `0.193×` | `121.3` | `5,551` | `+$3,412 / +2.04` |
| `trail=2.5×, cd=72h` | `+1,753.66` | `2,332.22` | `-578.57` | `-0.58` | `11.64%` | `0.103×` | `64.8` | `3,004` | `+$1,966 / +1.95` |
| `trail=2.5×, cd=168h` | `+1,338.61` | `1,291.73` | `+46.88` | `+0.10` | `7.29%` | `0.055×` | `34.1` | `1,591` | `+$1,372 / +2.00` |
| `trail=5.0×, cd=0h` | `+4,185.67` | `4,894.94` | `-709.26` | `-0.12` | `25.43%` | `0.535×` | `137.9` | `5,029` | `+$5,006 / +1.50` |
| `trail=10.0×, cd=0h` | `+7,055.51` | `3,469.93` | `+3,585.57` | `+1.09` | `19.07%` | `0.638×` | `91.7` | `1,780` | `+$8,234 / +2.02` |
| `trail=20.0×, cd=0h` | `+6,009.86` | `2,668.70` | `+3,341.16` | `+1.01` | `19.04%` | `0.674×` | `78.7` | `462` | `+$6,947 / +1.74` |
| **`L1` *(no trail, ref)*** | **`+6,938.04`** | **`2,612.01`** | **`+4,326.03`** | **`+1.23`** | **`18.98%`** | **`0.687×`** | **`76.3`** | **`0`** | **`+$7,961 / +1.91`** |

Even with a **`168h` (7-day) cooldown**, `tx` consumes **`96.5%`** of gross (`+$46.88`, `SR +0.10`). Even widening the trail to `10×–20× ATR_24` still underperforms `L1` (`+$3,586 / +$3,341` vs `+$4,326`). **`R4` genuinely fails vs `L1`.**

### Axis 5 — Sealed-Slice Compliance, `trials.parquet`, & Evaluation Bars (`PASS`)

- **Hard seal:** `max_open_time_ms = 1702854000000` (`2023-12-17T23:00:00Z`) `< 1702857600000` (`1.0h` gap before Purge Gap 2; `assert_unsealed()` PASS, `0` sealed reads).
- **`trials.parquet` (`research/trials.csv` does not exist):** **`3,375`** rows × `15` cols (`0` dup `trial_id`), `378` appended (`42` configs × `9` metrics, `phase = phase4b_leverage_rr`), sanitized Selection **`K_nominal = 258`** (`measured`).
- **Independent `DSR(K=258)` check:** `var_sr_hourly` recomputed = `1.3757022424e-04` vs JSON `1.3757022674e-04` (6-decimal ledger rounding); `L3 DSR(258)` = **`2.2592%`** exact match.
- **Exact Bar A / Bar B audit (`21/21` track×variant flags recomputed):**
  - **Bar A (`+10.0%/mo`):** `0/7` `acct_10k_top30`, `0/7` `acct_1k_top30`, `0/7` `acct_100_alt5_nosurv`.
  - **Bar B (vs `P1_e6_base`):** `0/7` `acct_10k_top30`, `0/7` `acct_1k_top30`, `0/7` `acct_100_alt5_nosurv`.
- **Kelly ceiling & monthly compound arithmetic:** All exact to `1e-9`.

---

## 2. Formal Findings (`RT-P4B-01..07`)

| ID | Severity | Objection / Evidence (`measured`) |
| --- | --- | --- |
| `RT-P4B-01` | NON-BLOCKING | `phase4b_preregistration.md` Sec 5 & `arxiv_stop_leverage.md` Sec 6 list `taker_3x`, `+1h` delayed entry fills, and `maker` TP sensitivity; `phase4b_results.json` omits `+1h` delay and `maker` TP (contains `supp_taker_3x` only). Zero effect on `0/7` Bar A/B verdicts. |
| `RT-P4B-02` | NON-BLOCKING | `2.5× ATR_24(1h)` (`med = 2.963%`) is `0.504×` median `24h` H–L range (`5.88%`), triggering `9,743` trail exits (`22.6/day`, `$7,608` tx drag) on `R4`. Zero-cost `R4` (`SR +2.47`) and `R3` (`+$25,233`) prove no bug; even `168h` cooldown (`+$46.88`) and `10×/20×` trail (`+$3,586/+$3,341`) lose to `L1` (`+$4,326`). |
| `RT-P4B-03` | NON-BLOCKING | `u >= t_entry + 2` cleanly avoids peeking before `p_bar_5m[t+1]` fill, but leaves `t_entry + 1` unmonitored: `R1 62/2,827 (2.19%)`, `R2 38/2,275 (1.67%)`, `R3 76/3,742 (2.03%)`, `R4 106/9,791 (1.08%)` breached `SL`/`TP` during bar `t_entry + 1`. |
| `RT-P4B-04` | NON-BLOCKING | `STEP 3` exits skip `STEP 4` funding accrual on exact funding-settlement exit hours (`00/08/16Z`). Net missed paid funding across `14.17 mo` is `<$10`: `R1 -$1.26` (`382` exits), `R2 +$5.74` (`297`), `R3 +$9.94` (`486`), `R4 -$8.88` (`1,240`). |
| `RT-P4B-05` | NON-BLOCKING | `trials.parquet` uses `phase = phase4b_leverage_rr` vs prereg Sec 5 `phase4b_stop_lev` (alias preserved in `notes`). `trials.csv` does not exist. `p1_reference` sets `p_dd30_12m_tail_rho1 = 0.0` placeholder on `5` non-`(10k,1x)` tracks; `supp_taker_3x` sets skipped `CI`/`MC` to `0.0` instead of `null`. |
| `RT-P4B-06` | NON-BLOCKING | `L3 (5× lev)` headline overstates typical exposure: `avg_gross = 1.707×` (`6.50% > 3×`, `3.11% > 4×`, `0.24% > 5×`, max `5.351×`). Balanced `13L/15S` books explain `0` liq (`min Eq/MM = 18.39×`), yet `P(DD≥30%, 12m) = 90.49% / 99.15%` (`ρ=1.0` breaker rate `24.81%`). |
| `RT-P4B-07` | NON-BLOCKING | Inherited `nanvar` `RuntimeWarning` in panel/R2 load (benign). `R1` (`$10,682.32`, `3` pos) & `R2` (`$9,542.08`, `16` pos) tripped the `25%` daily-loss breaker on `2022-11-10 13:00Z` (CPI/FTX); Pre-training `R1/R2/R3` tripped `4/5/3` times (`max DD 98.2%–99.6%`). |

---

## 3. Close Verdict

- **`BLOCKING`:** **`0`**
- **`NON-BLOCKING`:** **`7`** (`RT-P4B-01..07`)
- **Did a bug sabotage `R1–R4`?** **NO** — `100%` genuine economic/friction failure (`R3/R4` die to taker turnover drag; `R1/R2` die even at zero cost from hard-TP right-tail truncation).
- **Phase 4B Close Verdict:** **`PASS`** *(retain `P1_e6_base` w/ `LOW_DSR_UNVALIDATED` disclosure or `P0_no_trade`; do **NOT** unlock Final).*
