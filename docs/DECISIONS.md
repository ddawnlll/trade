# Decisions, Dissents, and Rejected Ideas

All decisions, dissents, and rejected ideas across the six-agent quant research council are recorded here.

## Initial Inputs & Governance (2026-12-24)

| Item | Value | Status / Label | Source |
| --- | --- | --- | --- |
| Primary `ACCOUNT_SIZE_USDT` | `100` USDT | Confirmed input | Owner |
| Comparison account sizes | `1,000` USDT and `10,000` USDT + smallest viable account per strategy | Confirmed input | Owner |
| Leverage cap | `<= 1x` equity total gross exposure (no leverage to force minimum orders to fit) | Hard rule | Owner |
| Live coin count (100 USDT) | 3–5 coins selected by fixed pre-registered rule (never past profit); trained/evaluated on full 30-coin universe, small portfolio tested separately | Hard rule | Owner |
| Monograph source | `doc.pdf` extracted to `docs/MONOGRAPH.md` (18 pages; 5 version checks passed; 11 equations visually verified) | Verified | Local file |
| Fee tier | Binance USDS-M Futures VIP 0, no BNB discount: **0.0200% maker / 0.0500% taker** | Sourced | https://www.binance.com/en/fee/feeSchedule and https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231 |
| Fill cost base case | All fills taker (0.05%/side = 0.10% round-trip) + per-coin spread and slippage | Confirmed input | Owner |
| Time split | 30% pre-training / 20% selection / 50% final (SEALED) with 24h gaps | Hard rule | Prompt & Monograph Sec 10.1 |
| Risk objective | Maximize expected log growth after fees/spread/slippage/funding; P(30% DD in 12m) < 5%; 25% daily-loss breaker outside model | Hard rule | Prompt |

### File Ownership Rules
No two agents edit the same file simultaneously.
- `edge_researcher`: `research/round1/edge_researcher.md`, later Phase 2 edge specs
- `data_microstructure_engineer`: `research/round1/data_microstructure.md`, `research/phase0/run_census.py`, `research/phase0/census_report.md`, `research/phase0/monthly_census.parquet`, `research/phase0/delisted_frozen_audit.parquet`, `research/phase0/oi_coverage.parquet`, `research/phase0/exchange_info.json`, `research/phase0/ticker_prices.json`, `research/phase0/s3_manifest.json`
- `ml_engineer`: `research/round1/ml_engineer.md`
- `portfolio_execution_engineer`: `research/round1/portfolio_execution.md`, `research/phase0/run_feasibility.py`, `research/phase0/account_100_feasibility.md`, `research/phase0/symbol_feasibility.parquet`, `research/phase0/account_comparison.parquet`
- `statistician`: `research/round1/statistician.md`, `research/phase0/phase0_preregistration.md`, `research/phase0/verify_phase0.py`, `research/phase0/verification_report.md`, `research/trials.parquet`, `docs/EVIDENCE.md`
- `red_teamer`: `research/round1/red_teamer.md`, `research/phase0/red_team_review.md`, `docs/RED_TEAM.md`
- Orchestrator: `docs/MONOGRAPH.md`, `docs/DECISIONS.md`

---

## Round 1 Synthesis (Independent — 2026-12-24)

Each agent answered independently before reading any other report: *"What is most likely to make this system lose money, and what is the cheapest test that would show it?"*

| Agent | Report | #1 Failure Mode | Cheapest Kill-Test |
| --- | --- | --- | --- |
| Edge Researcher | [edge_researcher.md](file:///c:/Users/lgtm/Documents/trade/research/round1/edge_researcher.md) | Insufficient gross edge per unit turnover to clear VIP 0 taker (`0.10%` RT) + spread/slippage (`~0.15%` RT assumed) + `$5–$10/mo` VPS (`60%–120%/yr` drag) and min-order constraints on `100 USDT`. | Test parameter-free simple signals (`1–168h`) with `P_bar` fills, `0.10%–0.20%` RT costs, and `exchangeInfo` rounding on Pre-train + Selection only. |
| Data & Microstructure Engineer | [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md) | Understated execution drag (`0.10%` leaves `0 bps` for spread/slippage) + funding/timestamp/frozen-candle bugs (`4h`/`1h` funding, `calc_time` jitter, duplicate `metrics` rows, mixed headers, frozen post-delisting tails). | `<15 min` metadata/integrity audit: `±1000 ms` vs exact funding join, dynamic headers/dedup, `vol > 0` truncation, fill proxy vs `1m_open`, `100 USDT` rounding. |
| ML Engineer | [ml_engineer.md](file:///c:/Users/lgtm/Documents/trade/research/round1/ml_engineer.md) | Zero/sub-cost signal masked by overparameterization (~170k params vs ~926 eff. 24h blocks in 1.8y pre-train); EMA `α=0.01` lag (`99h` mean) exceeds weekly retraining (`84h`); clamped `ω` misses crash tail. | `<1h` CPU shuffled-label null + causal linear & shallow LightGBM on Pre-train + Selection only; kill Transformer if neither clears positive block-bootstrapped IC and `>0.10%` RT gross edge. |
| Portfolio & Execution Engineer | [portfolio_execution.md](file:///c:/Users/lgtm/Documents/trade/research/round1/portfolio_execution.md) | Arithmetic impossibility at `100 USDT` (`<= 1x` equity) with paid VPS (`$4/mo = 48%/yr` needs `SR > 2.06` at 20% vol); `BTC`/`ETH` min notional/step break diversified `N=5` and `m_t` vol targeting; `25%` daily breaker barely fires (`-23.9σ`). | Live `exchangeInfo` + `bookTicker` simulation of `m_t`-scaled rounding, dead-zones, spreads, and VPS drag across `$100/$1k/$10k`. |
| Statistician | [statistician.md](file:///c:/Users/lgtm/Documents/trade/research/round1/statistician.md) | Multiple-testing false discovery (`DSR > 50%` passes pure noise ~43.8% of the time for `K=35` on 1.2y selection slice) + negative net expectancy after fees/slippage/VPS; rolling-30d plug-in SE inflates 3.6/3.8 SE alarms to `66%–91%`. | Block-shifted null, vol-only baseline, linear+funding+momentum, and LightGBM on 30%+20% only; halt before Transformer if gross edge/trade fails to clear RT costs or `MDE_80% > 1.5 SR`. |
| Red Teamer (isolated) | [red_teamer.md](file:///c:/Users/lgtm/Documents/trade/research/round1/red_teamer.md) | Structural impossibility at `100 USDT` before alpha is even tested (`$10/mo` VPS = `120%/yr` drag; live `MIN_NOTIONAL`/`stepSize` + 20% vol target breaks continuous sizing & blocks `BTC`); `N=30→5` mismatch; fat-tail `s_t` under-sizing; DSR hurdle `SR 1.74–2.08` on 1.2y slice. | Test 0 (5 min/$0 contract & fixed-cost math — fails `100 USDT` paid VPS) + Test 3 (2 hr/$0 linear/LightGBM/simple rules on 30%/20% slices). |

**Key Round 1 Convergence (recorded as hypotheses to test, NOT votes/proof):** All six agents independently flagged **cost/scale feasibility at `100 USDT`** (VPS fixed drag + Binance `MIN_NOTIONAL`/`stepSize` quantization + all-taker `0.10%` RT fee floor before spread/slippage) and **weak signal / overfitting risk** ahead of any Transformer training.

---

## Phase 0 Decisions, Dissents, and Escalations (2026-12-24)

### Phase 0 Outcome
- **Preregistration:** [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md) locked before Phase 0 scripts ran. Exact split (`2021-01-01 00:00` → `2026-11-30 23:00 UTC`, `71` months, `51,840` h): Pre-training `2021-01-01..2022-10-10` (`15,552` h / `30.00%`), Gap 1 `2022-10-11` (`24` h), Selection `2022-10-12..2023-12-17` (`10,368` h / `20.00%`), Gap 2 `2023-12-18` (`24` h), Sealed Final `2023-12-19..2026-11-30` (`25,872` h / `49.91%`).
- **Data Census (fixed & verified):** [census_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/census_report.md) — `690` candidate USDT-M perpetuals (`22,791/22,791` `1d` zips parsed, `0` errors), `2021-01` has `70` eligible coins (`>= 30` passed; range `70–537`), `71/71` months `top_n_used = 30`, `SRMUSDT` post-delisting frozen tail confirmed (`13,443` frozen `1h` bars, `-82.7%` Dec 2022 size cliff), `45.17%` funding `calc_time` jitter (`<= 47 ms`), `11/12` early-2021 majors missing OI prior to `2021-12-01`.
- **Account Feasibility (fixed & verified):** [account_100_feasibility.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/account_100_feasibility.md) — `517` `TRADING` USDT-M `PERPETUAL` (`510` pure crypto), `259` `TRADIFI_PERPETUAL` (`15` of top 30 combined volume — excluded), quantized `BTCUSDT` min valid order = `$99.31` (`2` steps), `0/510` pass quantized `<= $5.00` (`491/510` `<= $5.60`, `492/510` `<= $6.00`), `$5/$10/$20/mo` VPS = `60%/120%/240%/yr` drag at `100 USDT`.
- **Independent Verification:** [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/verification_report.md) — **`26 PASS / 0 FAIL / 1 INFO / 27 TOTAL`** (exit code `0`; `0` sealed-slice leaks).
- **Red Team Review:** [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/red_team_review.md) — **Phase 0 Close: `PASS`**. `RT-P0-01`, `RT-P0-02`, `RT-P0-03`, `RT-P0-11`, `RT-P0-12`, `RT-P0-13`, `RT-P0-15` **CLOSED**. **Before Phase 1/2: `HOLD`** on `RT-P0-04`–`RT-P0-10` (+ `k <= 3d` recency filter) and `RT-P0-14`, `RT-P0-16` (`NON-BLOCKING`).

### Escalations Requiring Owner Decision Before Phase 1
1. **Open Interest (`OI`) coverage (`Phase 0 Sec 6.2 trigger`):** `11/12` (`91.7%`) early-2021 majors start `2021-12-01` (missing `51.54%` of Pre-training). **Decision needed:** Confirm excluding OI from global v1 features (keep as separate `2021-12+` experiment branch).
2. **`100 USDT` capital & fixed-cost viability (`Phase 0 Sec 6.2 trigger`):** Without leverage (`<= 1x` equity), `100 USDT` cannot run `N=30` (`0/30`), multi-coin `BTC`/`ETH`, `10%` partial rebalances (`0/30`), original quantized `<= $5.00` gate (`0/510`), or any paid VPS (`$5/mo = 60%/yr` drag). **Decision needed:** Choose among (a) research/paper-trade `N=30` + separate alt-only `N=3–5` `$0/mo` local-execution track, (b) amend pre-registered `100 USDT` quantized min-order cap to `<= $6.00` (`|a| >= 0.30` at `$20` slot; `492/510` pass), or (c) set a higher live capital baseline (`>= $1,200` alt-only for `<= 5%/yr` VPS drag; `>= $5,000` to include `BTC`/`ETH`).
3. **Purge-gap extension (`RT-P0-05`):** Extend inter-slice purge gap from `24h` to **`25h`** (`Selection` last `open_time` `2023-12-16 22:00 UTC` instead of `2023-12-17 23:00 UTC`) so `P_bar_{t+24}` (`+1..+5m`) never touches the sealed Final slice.
4. **Before Phase 1/2 Red Team Queue (`RT-P0-04`..`RT-P0-10`):** Patch `12` halted/relisted/migrated contracts (`PUMP`, `BNX`, `AERGO`, etc.), enforce `k <= 3d` active recency after patching `2022-02-26..28` from `daily/klines/`, use `±1000 ms` `calc_time` matching + actual `Δcalc_time` interval scaling (never CSV column), handle `2024-10-28 20:00 UTC` & `AIAUSDT` frozen bars, and model conservative `3×`/`5×` spreads + realistic `σ_i` / turnover drag.
5. **Explicit Dissent / Open Note:** Under the `k=30d` causal fix (`RT-P0-02`), `3` recently-delisted symbols (`2022-06 LUNAUSDT`, `2022-12 FTTUSDT`, `2025-05 ALPACAUSDT`) briefly entered next-month Top-30; both Data Engineer and Red Teamer agree Phase 1+ loaders should add a causal `k <= 3d` recency rule once `2022-02-26..28` is patched from `daily/klines/`.

---

## Phase 1 Decisions, Attempt Log Summary & Closure (2026-12-25)

### Standing Owner Decisions Confirmed (Before Phase 1)
1. **OI Exclusion:** Open Interest excluded from global v1 features (isolated to separate `2021-12+` branch).
2. **`100 USDT` Track:** Primary `ACCOUNT_SIZE_USDT = 100` (`≤ 1×` equity, VIP 0 all-taker `5.0 bps/side` + spread/slippage); alt-only `N=3–5` quantized `≤ $6.00` (`|a| ≥ 0.30` at `$20` slot) alongside `N=30` research universe; `$0/mo` local PC baseline + `$5/$10/$20/mo` VPS (`$2/mo` PC electricity sensitivity); `1,000` & `10,000 USDT` reported alongside.
3. **`25h` Open-Time Purge Gap (`RT-P0-05`):** Pre-training last valid `h=24` `open_time = 2022-10-09 22:00 UTC`; Selection last valid `h=24` `open_time = 2023-12-16 22:00 UTC`; runtime `SealedSliceError` for `≥ 2023-12-18 00:00 UTC`.

### Phase 1 Outcome — **`PASS`** (Stopped Before Phase 2)
- **Preregistration:** [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md) locked **before** any Phase 1 code ran (`SHA-256: DAFD9D858B472AB5CAA08C8FB4C2F8B4747384546CC6CA1A92DAAA83E1AF9520`). Seeds (`20260101..20260105`) and all thresholds untouched throughout.
- **Bug-Fix Attempts (`≤ 3` cap strictly respected; all initial FAILs preserved in [attempt_log.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/attempt_log.md)):**
  - `RT-P0-10` Attempt `1/3`: Fixed pre-launch guard skipping `2022-04-01..02` (`1,296 → 2,256` recovered bars, incl. `1,584/1,584` Phase 0 top-30 missing bars across `94` zips).
  - `Test 1` & `Test 2` Attempt `1/3`: Initial run honestly failed (`Test 1: FAIL 3/4`, `Test 2: FAIL 3/5`). Fixed 2 genuine bugs: (1) `synthetic.py` `funding_sigma = 0.00018/h` (`~10×` realistic) + `fund_mean = +1 bp/8h` planted free carry in Null World → fixed to `0.000022/h` and `fund_mean = 0.0`; (2) `models.py` hardcoded `RIDGE_ALPHA = 50.0` → replaced with strictly causal train-only purged blocked CV (`K=4`, `h+2` purge). `kappa_mom`/`kappa_fund` untouched.
  - `RT-P0-04` (`RT-P1-01`) Attempt `1/3`: Fixed Red Team blocker — added `contract_epoch` masking to `compute_pbar_targets` and required prior active-bar count (excluding frozen bars) in `split_contract_epochs` `burn_in_ok`.
- **Pipeline Proof Verdicts (`phase1_results.json`, reproduced identically by Statistician):**
  - **Test 1 — No-Signal (`20260101`): `PASS (4/4)`** (`hit=0.50923`, `IC=+0.00526` CI `[-0.05140, +0.05336]`, `skill L95=-0.00019`, `net SR=-0.66795` L95 `-4.42681`).
  - **Test 2 — Planted Weak (`20260102`): `PASS (5/5)`** (`IC=+0.05839` L95 `+0.01244`, `hit=0.53104` L95 `+0.51364`, `skill=+0.00044` L95 `+0.00017`, `gross SR=+5.72208` L95 `+2.70712`, `net log-g $10k=+0.55703/+0.55172`; note **`$100 alt5` still lost `-$3.94` at `$5/mo` VPS and `-$48.92` at `$20/mo` VPS** even on this strong synthetic signal!).
  - **Test 3 — Deliberate-Leak Canary (`20260103`): `PASS (3/3)`** (`3/3` caught, leaked `IC=+0.4718`, `hit=0.6567`, clean repro diff `0.00e+00`).
  - **Test 4 — Position-Rule & Risk-Breaker Invariants (`20260104`): `PASS (8/8)`** (`10,000` random + `6` stress states, `0` violations).
- **Independent Clean-Start Reproduction (Statistician):** [reproduction_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/reproduction_report.md) — **`62/62` pytest passed** (`-p no:cacheprovider`), **`max_float_diff = 0.0`** across `1,137` numerics / `71` bools / `52` strings / `16` nulls, **`0` OOS leaks**, `research/trials.parquet` untouched (`0` data rows). Logged in [EVIDENCE.md](file:///c:/Users/lgtm/Documents/trade/docs/EVIDENCE.md).
- **Independent Red Team Sign-Off (isolated):** [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/red_team_review.md), [RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md) — **`RT-P0-04`..`RT-P0-10`, `RT-P1-01`, `RT-P1-05` ALL `CLOSED` (`2026-12-25`)**. **Phase 1 Close Verdict: `PASS — Ready to close Phase 1 & report to owner.`**
- **Open Non-Blocking Items Carried to Phase 2 Hardening:** `RT-P1-02` (`NaT`/Unix-sec guard in `assert_unsealed`), `RT-P1-03` (quarantined funding row gap bridging), `RT-P1-04` (L2 sort/crossed-book validation & `bool` check), `RT-P1-06` (schedule-aware `exp_fund`, explicit `slippage_usdt`, flat+`trades=0`+`vol>0` mask, in-fold scaling + expand `CV_ALPHA_GRID` to `1e6`), `RT-P1-07` (stale `floor_error_pct` after post-cap trim), plus Phase 0 NB `RT-P0-14` and `RT-P0-16` (`1m` coverage audit on unsealed `top-30` pairs before Phase 2 backtests).
- **Hard Boundary Honored:** Final slice (`≥ 2023-12-18 00:00 UTC`) strictly sealed; **Phase 2 NOT started**.

---

## Phase 2, 3, 4 & 5 Freeze Decisions, arXiv Hypotheses & Killed Ideas (2026-12-25)

### Phase 2 — Real-Data Simple Edges (`2021-01-01 → 2023-12-17 23:00Z`, Final Sealed)
- **arXiv grounding:** `29` live-verified papers in [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md) + `6` targeted Round 2 papers in [phase2_round2_arxiv.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_arxiv.md) (`2603.01298v3`, `2607.19497v1`, `1404.3274v1`, `2201.06635v1`, `2510.19271v2`, `2605.05089v1`).
- **Round 1 (`phase2_preregistration.md`, SHA-256 `EE2BC90D...`):** `E1a_tsmom` (`NSR=+0.80`), `E1b_tsmom_longflat` (`NSR=+0.92`), `E5_mom_plus_funding` (`NSR=+0.51`) survived `taker_1x` & `taker_2x` (under-vol at `2.9–4.1%`); `E2_csmom` (`-$631`), `E3_funding_carry` (`-$593`, killed by `30.6×/yr` turnover & adverse price despite `+$1,023` funding), and `E4_post_liq_reversal` (`-$5,998`, `235.8×/yr`) **KILLED**. Upstream Binance `5m` CSV corruption caught (`ARBUSDT 2023-09-19 15:00Z`: `4.42` vs `0.8451`) and patched upstream (raw run preserved in `trials.parquet`).
- **Round 2 (`phase2_round2_prereg.md`, SHA-256 `5DB65C34...`):** Fixing cap-only vol scaling + `COV_SHRINK=0.50 → λ_cov=0.10` produced **`E6_tsmom_volnorm_12`** — Pre-training `+$2,746.08 (NSR=+1.15)`, Selection **`+$1,969.45 (+19.69%, LogG=+0.1523, GSR=+1.86 → NSR=+1.16, DD=10.04%, taker_2x: +$681.92)`**, passing both strict material-improvement bars. `E7_slow_trend_gated_carry` (`-$1,216.26`) **KILLED** (pure-perp carry regime-fragile).
- **Round 3 (`phase2_round3_prereg.md`, SHA-256 `1EC5B253...`):** `E9_e6_weekly_rebal` (Pretrain `NSR=+1.65` → Sel `+$538.56 / NSR=+0.39`, `32.9×` weekday dispersion) and `E9b_e6_slow_horizons` (`+$1,326.19 / NSR=+0.83`) failed material improvement vs `E6`; Phase 2 closed after Round 3.
- **Red Team (`RT-P2-01..04`) Fixed & Disclosed:** Patched `2022-03` missing daily `1d` patches (`10/10` core coins restored), decoupled `next_bar_ok` (`max_diff[<=00:00Z] = 0.000e+00`), added zero-survivorship `in_alt5_pit_nosurv` (`E6` Selection `$100`: `+$13.06 → +$9.41`, Pretrain: `+$17.11 → +$9.04`). Recorded honestly: `2023-01` = `47.5%` of `E6` Sel PnL; `$100 alt5` Selection profit driven by `SOLUSDT`; `E6` turns negative at `taker_3x`. Verification: `35/36` substantive PASS ([verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/verification_report.md)).

### Phase 3 — ML vs Simple Edges (`phase3_preregistration.md`, SHA-256 `421533AD...`)
- **arXiv grounding:** `10` verified papers in [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md) (`2205.13504`, `2207.08815`, `2306.13812`, `2612.23048`, `2608.23761`, `2610.27255`, `2508.15922`, etc.).
- **Gate 3A Result — `FAIL` (0 / 4 ML models passed; STOP Phase 3; Stage 3.2 Transformer NOT trained!):**
  - `M0_unconditional`: `-$1,421.11` (`NSR=-0.88`)
  - `M1_ridge_14`: `-$1,631.43` (`NSR=-1.04`, `100%` of `h=4/24` refits collapsed to `α=1e6/inf`) — **FAIL**
  - `M2_ridge_18`: `-$1,198.60` (`NSR=-0.72`; even without bear-market intercept, `taker_2x = -$277.27`, lost to `E6`) — **FAIL**
  - `M3_lgbm_14`: `-$2,027.16` (`NSR=-1.36`, `OOS−Train PB +0.0019` overfit) — **FAIL**
  - `M4_lgbm_18`: `-$731.07` (`NSR=-0.40`, `60.1×/yr`, `OOS−Train PB +0.0028` overfit) — **FAIL**
- **Verified (`32/32` PASS) & Red Team (`PASS — STOP before Transformer`, `0 BLOCKING / 5 NON-BLOCKING`).** Simple parameter-free `E6_tsmom_volnorm_12` retained.

### Phase 4 — Portfolio, Feasibility & 5 Mandatory Stress Tests (`phase4_preregistration.md`, SHA-256 `ABFA05CB...`)
- **Decision (P1 vs P2 dissent/risk resolution):** Both Statistician (`WARN 6b`) and Red Team (`RT-P4-01`) flagged that `P2_e6_volcal_pretrain` (`σ*=0.20`, `+$3,298.25`, `NSR=+1.17`) breaches the `<5%` 12m DD-30% cap by **`4.7×`** under `ρ=1.0` synchronized tail shocks (**`23.65%` vs `P1`'s `2.04%`**!). **Therefore, `P1_e6_base` (`σ=0.12`) is selected as the literal risk-matched Phase 5 Freeze Candidate** (`P2` documented only as higher-risk comparator).
- **`P1_e6_base` Selection (`$10k top30`, `taker_1x`):** `+$1,971.55 (+19.72%, LogG=+0.1524, NSR=+1.159, DD=10.04%, P(DD≥30%)=0.05%)`. All 5 stress tests passed/quantified: `2×` costs `+$683.84` (`m* = 2.554×`), `+1h` delay `+16.63%` (not tuned to `01:00Z`!), `-30%` 1h crash `-5.52%` (worst net-long bar `-10.82%`; external `25%` breaker unit test PASS at `-28.5%`), `ρ=1.0` tail `2.04%` (`< 5%`), `6h/24h` downtime `-0.93%/-1.11%` (worst `24h`: `-4.02%`).
- **Honest DSR & `100 USDT` status:** `trials.parquet = 2,997` data rows (`K_nominal = 216`). **`DSR(216) = 6.36%` (`P1`) / `6.54%` (`P2`)** (`PSR K=1`: `89.79% / 90.06%`) → **`LOW_DSR_UNVALIDATED`**. On **`100 USDT (alt5_nosurv)`**, `P1` earned `+$9.41 (+9.41%)` at `$0/mo` local PC only (**`-$18.93` at `$2/mo`**, `-$273.96` at `$20/mo`). Smallest viable account (`P1`): `$377` (`alt5`, `$0/mo`; `$246` unconstrained diagnostic), `$958` (`top30`, `$0/mo`), `$1,200/$2,400/$4,800` (`$5/$10/$20/mo` VPS).
- **Verified (`26 PASS / 0 FAIL / 1 WARN`) & Red Team (`PASS`, `0 BLOCKING / 7 NON-BLOCKING`).**

### Phase 5 Freeze Status
- Frozen specification locked in [final_test_spec.md](file:///c:/Users/lgtm/Documents/trade/research/phase5/final_test_spec.md); system design in [SYSTEM_DESIGN.md](file:///c:/Users/lgtm/Documents/trade/docs/SYSTEM_DESIGN.md); plain Turkish summary in [OZET.md](file:///c:/Users/lgtm/Documents/trade/docs/OZET.md).
- **SEALED FINAL 50% SLICE (`2023-12-19 → 2026-11-30`) REMAINS STRICTLY CLOSED** pending explicit owner decision (unlock once vs forward paper-trade vs stop).

---

## Phase 4B — Leverage (`2×/3×/5×`) & Asymmetric R:R (`2R:1R`, `3R:1R`, Trailing Stop) Study (2026-12-25)

- **Owner hypothesis tested:** Can controlled leverage (`> 1×`) and/or asymmetric stops (`1R` SL with `2R`/`3R` TP or `2.5×ATR_24` trailing stop) achieve **`+10%/month`** (`ann_log_growth >= 1.1437`) on real unsealed Binance USDT-M data (`2021-01-01 → 2023-12-17 23:00Z`)?
- **arXiv & Kelly ceiling:** `12` live-verified papers in [arxiv_stop_leverage.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/arxiv_stop_leverage.md) (`1701.03960`, `1609.00869`, `2102.04591`, `1603.06183`, `2608.03616`, etc.). Mathematical Full-Kelly GBM ceiling for `+10%/mo` requires **`SR ≥ 1.51`** (`σ = 151%`, `100%` `12m P(DD≥30%)`); Half Kelly requires `SR ≥ 1.75`; risk-safe `P30 ≤ 5%` requires **`SR ≥ 3.12`**. Best unsealed `P1` (`SR = 1.159`) has Full-Kelly ceiling **`+5.76%/mo`**.
- **Preregistration:** [phase4b_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md) (`SHA-256: 14A8FB088CE16C5B809FB3B6EE00A2404CC914D09AF2F3B7BDC206A6588D1CC7`, `trials.parquet` migration verified zero threshold/seed weakening; **`3,375` rows, `K_nominal = 258`**).
- **Result — `0 / 7` PASS Bar A (`+10%/mo`) and `0 / 7` PASS Bar B (risk-safe promotion vs `P1_e6_base`):**
  - `L1 (2×, σ=24%)`: `+2.57%/mo`, `DD=18.98%`, `P30=10.14%/39.80% ρ=1` — **FAIL**
  - `L2 (3×, σ=36%)`: `+3.55%/mo`, `DD=27.80%`, `P30=43.99%/81.78% ρ=1` — **FAIL**
  - `L3 (5×, σ=60%)`: `+5.68%/mo` (hits Kelly ceiling `+5.76%/mo`), `DD=41.76%`, `P30=90.49%/99.15% ρ=1` (`0` liquidations, `avg_gross=1.71×`) — **FAIL**
  - `R1 (2R:1R)` / `R2 (3R:1R)`: `-15.22% / -20.48% /mo` (`DD 96%–98%`; **lose even at zero tx cost: `-$2,646 / -$8,016`**, right-tail truncation) — **FAIL**
  - `R3 (Trail 1R)`: `-11.16%/mo` (`+$25,233` zero-cost gross wiped by `$27,838` tx cost at `789.2×/yr` turnover) — **FAIL**
  - `R4 (L1 2× + 2.5×ATR Trail)`: `-1.85%/mo` vs `L1 +2.57%/mo` (`ΔNSR = -2.3124`, `P(R4>L1)=0.2%`; even `168h` cooldown or `10×/20× ATR` trailed `L1`) — **FAIL**
  - **`$100 (alt5_nosurv)`:** ALL `7/7` net negative even at `$2/mo` electricity (`L3`: `-$1.90` at `$2/mo`).
  - Max `DSR(K=258) = 2.26%` (`LOW_DSR_UNVALIDATED`).
- **Verification & Red Team:** Statistician **`30 PASS / 0 FAIL / 1 WARN`** (`max|dPnL|=0.000e+00`, [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/verification_report.md)); Isolated Red Team **`PASS`** (`0 BLOCKING / 7 NON-BLOCKING`, [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/red_team_review.md)).
- **Decision:** Keep **`P1_e6_base` (`σ=0.12`, `≤1.0×`, `LOW_DSR_UNVALIDATED`)** as the frozen Phase 5 candidate (unchanged). Do **NOT** promote `L1–L3` or `R1–R4`. Final `50%` slice remains **STRICTLY SEALED**.

---

## Phase 2 Hygiene Closure — Non-Blocking Red-Team Items (2026-12-25)

Owner-directed engineering-hygiene goal (no research gate re-opened): close the `7` carried non-blocking items with code, regression tests and evidence, keeping the Final slice sealed, all pre-registration locks, Phase 1/2 verdicts and `research/trials.parquet` untouched.

| Item | Status (`2026-12-25`) | Evidence |
| --- | --- | --- |
| `RT-P1-02` | **CLOSED** | `splits.py` fails closed on `None`/`NaT`/`NaN`/`±inf`/`bool`/ambiguous seconds; `test_rt_p1_02_assert_unsealed_rejects_invalid_timestamps` (`23` cases, `measured`). |
| `RT-P1-03` | **CLOSED** | `data_loader.py` sets `interval_h=NaN` after a quarantined funding row (no `Δcalc_time` bridge); `test_rt_p1_03_no_interval_bridge_across_quarantined_funding` (`measured`). |
| `RT-P1-04` | **CLOSED** | `costs.py` sorts L2 levels, rejects crossed/inverted books & `bool` timestamps; `test_rt_p1_04_l2_sorting_crossed_book_and_bool_timestamp` (`measured`). |
| `RT-P1-06` | **CLOSED** | `features.py` `schedule_aware_expected_funding` + `run_phase1_proofs.py` wiring (a), explicit slippage `2.0 bps + 0.05·σ_1h` (`assumed`) (b), `inferred_frozen` flat+zero-trades (c), `models.py` `CV_ALPHA_GRID` upper bound `1e6` (`assumed` grid extension) + in-fold scaler (d); `test_rt_p1_06_hygiene.py` (`8` tests) + `test_rt_p1_06c_...` (`measured`). |
| `RT-P1-07` | **CLOSED** | `execution.py` recomputes `floor_error_pct` on post-cap trims; `test_rt_p1_07_floor_error_pct_consistent_after_post_cap_trim` (`measured`). |
| `RT-P0-16` | **CLOSED** | Full unsealed top-30 `1m` metadata audit: `136` symbols across `36` months (`30` pairs/month) = `1,080` (symbol, month) pairs, `1,080/1,080` present, `0` missing (`measured`); artifact `research/phase2/one_minute_coverage_audit.md` (+ `.parquet`), zero `1m` zips downloaded. |
| `RT-P0-14` | **CLOSED (disclosed)** | `recent_2026_11_top30` appears only in `run_census.py` → `oi_coverage.parquet` (metadata only, zero OI values); zero references in Phase 1/2 design/backtest artifacts; `2026-11` top-30 forbidden from influencing Phase 1/2 design. |

- **Test suite:** `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider research/phase1` → **`98 passed, 0 failed`** (`measured`; `90` pre-existing + `8` new `RT-P1-06` tests).
- **Forward-fix note (`RT-P1-06d` grid extension):** a temp-dir rerun of `run_phase1_proofs.py` (never written into `research/phase1/`) yields Test 1 `1a` FAIL (`hit=0.51740`, band `0.485–0.515`) and Test 2 `2b` FAIL (`hit=0.48278`, bar `>0.515`) under the extended `CV_ALPHA_GRID` (`α=1e6` / `1e5–1e6` selected); restoring the old `50000` cap reproduces the locked values exactly (`Test 1 hit=0.50923`, `Test 2 hit=0.53104`, `measured`). Locked `phase1_results.json` / `phase1_report.md` and their PASS verdicts were **NOT overwritten or re-run as gates**; the fix is recorded as forward-looking for Phase 2+ only.
- **Invariants:** preregistration SHA-256 locks unchanged, `research/trials.parquet` row count unchanged, Final slice (`>= 2023-12-18 00:00 UTC`) never read.
- **Boundary:** Phase 2 Round 3 / Phase 3 execution, strategy tuning and gate verdicts remained out of scope for this hygiene goal.

---

## CSV -> Parquet Migration (2026-12-25)

Owner-directed migration: Parquet becomes the single artifact format in both the data-loading layer and `research/`. Raw Binance zip archives stay immutable as the source of truth.

### Decisions
1. **Data-layer Parquet cache:** `research/pipeline/data_loader.py` gains `PARQUET_CACHE_ROOT = data/cache/parquet/` + `parquet_cache_path_for_zip()` + `read_binance_zip_cached()`. `load_cached_klines`, `load_cached_funding`, `find_missing_pretrain_gap_symbols` and the `build_unsealed_dataset.py` readers are cache-first. Cache writes are atomic and contain ONLY unsealed rows (any `open_time`/`close_time`/`calc_time >= 2023-12-18 00:00 UTC` is dropped before write). `allow_metadata_only=True` reads bypass the cache (legacy raw-zip semantics preserved).
2. **Research artifacts:** all `8` research CSV artifacts (6 Phase 0 tables: `symbol_feasibility`, `account_comparison`, `monthly_census`, `delisted_frozen_audit`, `funding_interval_audit`, `oi_coverage`; plus the trials ledger and the `1m` coverage audit) migrated to `.parquet` with exact content parity (`pd.read_csv(...).equals(pd.read_parquet(...))` verified BEFORE deleting CSV originals). CSV originals removed; `research/` now holds Parquet artifacts only. Trials ledger helpers live in `research/pipeline/artifacts.py` (schema-preserving, atomic append).
3. **Locked document references:** preregistration/phase documents that referenced `.csv` artifact filenames were updated to `.parquet` names only (no rule substance change), so their SHA-256 locks were recomputed and all lock files + embedded hash references (`prereg_sha256` metadata in locked JSONs, docs, verifier/runner constants) updated. Old->new pairs recorded in `docs/EVIDENCE.md`. No threshold, seed, split boundary, gate verdict or result number changed.
4. **Verifier ledger scoping:** `verify_phase2.py` (Phase 2 close), `verify_phase3.py` (Phase 3 close) and `verify_phase4.py` (Phase 4 close) audits of the cumulative trials ledger now filter to the phases that existed at that phase's close (`2,106` `phase2_*`; `2,511` P2+P3S1; `2,997` incl. `phase4_portfolio`), so later appends (`phase4b`) do not invalidate historical phase audits. `verify_phase0.py` check 1 compares Parquet byte equality then exact DataFrame/value parity; deterministic `run_feasibility.py` float rounding (`%.8g` / `%.6g`) preserved so reruns remain value-identical.
5. **`reproduce_phase1.py` check 4b** reads `research/trials.parquet` and validates ledger schema + zero Phase 1 rows (header-only CSV check was obsolete after Phase 2/3/4 appends).

### Residual notes / boundaries
- Raw `data/cache/**` zips and `data/unsealed_panel/*.parquet` untouched; new derived cache lives under `data/cache/parquet/` (`307` files, `7.1 MB` at close, lazy on-demand build; `measured`).
- **Concurrent Phase 4B append (`measured`):** after migration, the Phase 4B runner appended `378` rows to `research/trials.parquet` via the migrated Parquet append helper (`2,997 -> 3,375` rows; `0` duplicate keys; schema intact), confirming append-compatibility of the ledger.
- Phase 2 Round 3 / Phase 3 / Phase 4 / Phase 4B research decisions, rejections and gate verdicts are unchanged by this migration.

---

## Phase 6 — New arXiv Edges (`N1`–`N4`) & PyTorch Causal Transformer Pre-/Post-Training (`T1`–`T4`) (2026-12-25)

Owner rejected Phase 4B's fail and explicitly requested new internet/arXiv edge research plus implementing, training, and post-training a PyTorch Causal Transformer alongside `L3_e6_lev5x_s60`, with exact monthly and annual `100 USDT` profit reporting.

### Preregistration & Execution Governance
- **Locked spec:** `research/phase6/phase6_preregistration.md` (`SHA-256: 1572CFB5C9A09F084D79999A6AED9EA7197DEF69A3813E7F89E17A7728A8DD99`, zero OI, Final 50% `>= 2023-12-18 00:00Z` strictly sealed).
- **Literature:** `12` live-verified arXiv papers in `research/phase6/arxiv_new_edges_and_posttrain.md`.
- **Trials ledger:** `research/trials.parquet` **`3,375 -> 3,807` (6A `+432`) -> `4,239` (6B `+432`)** rows (`0` dup `trial_id`, `K_nominal: 258 -> 306 -> 354`, `K_audit_grid = 361`).
- **Environment:** CPU PyTorch `2.16.0+cpu`, deterministic (`SEED_P6_TORCH=20260601`, `threads=6`), Small Causal Transformer (`d_model=32, n_heads=4, n_layers=2, d_ff=128, L=64, 22 inputs`: `T1 = 26,901` params, `T2/T3/T4 = 26,241` params).

### Measured Selection Results (`acct_10k_top30`, `taker_1x`, `14.17 mo`)
- **Stage 6A (`N1`–`N4`):** `N1_ofi_s12 -$493.33` (`5× -$3,195.84`), `N2_basis_s12 -$1,057.94` (`5× -$5,003.22`; `mark_basis` leg `-$4,119.71`), `N3_uncrowd_s12 +$1,954.51` (`corr=0.9968` vs `E6`; `5× +$11,762.21`), **`N4_btcspill_s12 +$2,691.26` (`+1.70%/mo`, `SR +1.546`, `DD 6.83%`, `P30 0.00%/0.49%`, `2× +$1,664.11`, Gate `P6-1X PASS`)**, **`N4_btcspill_lev5x_s60 +$18,800.10` (`+7.75%/mo`, `SR +1.662`, `DD 32.16%`, `P30 75.76%/97.95%`, `2× +$9,946.17`, Gate `P6-5X PASS`)**.
- **Stage 6B (`T1`–`T4`):** `T1_xf_q_s12 -$118.28` (`5× -$2,135.27`), `T2_xf_pt_s12 +$231.84` (`IN_SAMPLE SR +7.33 -> OOS +0.21`; `5× -$1,137.16`), `T3_xf_cont_s12 +$739.36` (`5× +$1,992.65`, `2× -$1,462.66`), **`T4_xf_res_s12 +$2,174.42` (`+1.40%/mo`, `SR +1.269`, `DD 9.49%`, `P30 0.02%/1.70%`, `2× +$1,032.87`, Gate `P6-1X PASS`)**, **`T4_xf_res_lev5x_s60 +$13,355.64` (`+6.17%/mo`, `SR +1.386`, `DD 42.54%`, `P30 89.33%/99.15%`, `2× +$4,854.87`, Gate `P6-5X PASS`)**.
- **Owner `BAR-A` (`+10%/mo`):** **`0/16` PASS**.
- **Independent Verification (`statistician`):** `research/phase6/verify_phase6.py` → **`28 PASS / 0 FAIL / 1 WARN`** (minor `var_306` vs `var_354` note on Stage 6A provisional DSR; exact `DSR(354)` confirmed). Replays exact (`N4_1x Δ=$0.000000`, `T4_1x Δ=$0.000042`).

### Independent Red Team Verdict (`BLOCKED` — `2 BLOCKING / 5 NON-BLOCKING`)
- **`RT-P6-01` (BLOCKING — No Validated Edge / Neural Alpha):** Exact `DSR(K=354/361)`: `N4_5x 5.59%/5.51%`, `N4_1x 4.27%/4.21%`, `T4_5x 2.94%/2.89%`, `T4_1x 2.17%/2.14%`, `L3_5x 2.35%/2.31%`, `P1_1x 1.63%/1.60%` (even `K_eff=10` null trials match `N4_5x`!). Naive `0.65·E6 + 0.35·s_BTC` (no `ρ+`, no `g72`, no `k_corr`) captures `95.6%` of `N4_1x` and beats `N4_5x` (`+$19,409` vs `+$18,800`), while `g72_only` loses `-$2,648.31` and `2023-03` drives `92.3%` of `N4_1x - E6_1x`. For `T4`, `76.8%` of `T4_1x - P1` is turnover reduction (`39.1 -> 33.8 RT/yr`); `E6 - 0.01877` recovers `49.4%`. On `$100 alt5_nosurv`, `N4_1x` (`+$6.49`, Pre `-$3.14`) and `T4_1x` (`+$5.91`) trail `P1` (`+$9.41`, Pre `+$9.16`); `N4_5x` (`+$86.06`) gets `71.2%` from `SOLUSDT` alone, has `P30 = 77.9%/97.1%`, and loses `-$55.62` at `$10/mo` VPS.
- **`RT-P6-02` (BLOCKING — `N1_ofi_trend` Un-demeaned Short-Beta Bug):** Sticky negative perpetual `TBQV/QV` without mean-centering made `N1` `92.9%` negative in Pre-training (`BTC 0.0% > 0`, `mean = -0.7819`) — not an order-flow momentum test.
- **`RT-P6-03` (NON-BLOCKING — `T3` Replay Turnover Bug):** Random non-contiguous replay days sorted into `compute_llog_chunk_loss` (`30/366` dup pairs; only `5.46%` `1d` apart). Also disclosed: `RT-P6-04..07` (`T2` overfit, `P6-5X` omits `P30`, `N2` mark-basis drag `-$4,120`, minor 6A/6B mask/metadata notes).

### Council Decision & Dissent
- **Decision:** **Do NOT promote `N4`, `T4`, `T1–T3`, or any `5×` variant** into `docs/SYSTEM_DESIGN.md` or `research/phase5/final_test_spec.md`, and **do NOT unlock the Final 50% slice (`>= 2023-12-18 00:00Z`)**. Retain `P1_e6_base` (`LOW_DSR_UNVALIDATED`, `DSR(354)=1.63%`) as the frozen risk-safe candidate — *no tradable edge at `>=50%` DSR has been proven*.
- **Rejected ideas:** Un-demeaned `N1_ofi`, `N2_basis`, `N3_uncrowd`, standalone `g72` catch-up, `T1`/`T2`/`T3` Transformer arms, and un-preregistered post-hoc tuning on Selection (`0.65·E6 + 0.35·s_BTC` and `N1` re-centering NOT run on Selection to avoid inflating `K`).
- **Next decision for owner:** Choose (A) unlock Final `2.95 yr` once for frozen `P1_e6_base`, (B) keep sealed & paper-trade `2–3` months, or (C) stop.

---

## `src/trade/` Installable Package Milestone (2026-12-25)

Owner requested moving from research scripts into a clean `src/` codebase. Built and installed editable package `trade==0.1.0` (`pyproject.toml`, `src/trade/`, `tests/`, `README.md`).

### Decisions & Safety Boundaries
- **Strictly read-only / research & paper-trading only:** `LIVE_ORDERS_DISABLED = True`; `BinancePublicClient` pins `https://fapi.binance.com` with `trust_env = False`, `allow_redirects = False`, strict GET-only path whitelist (zero API keys, zero HMAC signing, zero order routes, zero OI). Final 50% slice (`>= 2023-12-18 00:00Z`) remains strictly sealed via fail-closed `assert_unsealed()`.
- **Self-contained modules:** `config`, `data` (`splits`, `panel`, `binance_public`), `risk` (`costs`, `breaker`, `margin`), `portfolio` (`covariance`, `sizing`, `rounding`), `signals` (`e6_tsmom`, `n4_btcspill`, `s1_e6_btc`, PyTorch GELU `transformer`), `engine` (`metrics`, `backtest`, `paper`), and `cli` (`backtest`, `verify-parity`, `check-exchange`, `paper-step`).
- **Red Team remediation:** Isolated `red_teamer` flagged `5 BLOCKING` + `11 NON-BLOCKING` (`RT-SRC-01..16`). All **`5 BLOCKING`** (`RT-SRC-01..05`) plus `RT-SRC-06/07/08` and `RT-SRC-16`'s early `t4_xf_res` guard were fixed immediately and covered by automated regression tests + real AST security visitor. Remaining `NON-BLOCKING` hardening items (`RT-SRC-09..15`) are disclosed in `docs/RED_TEAM.md`.
- **Verification (`measured`):** `pytest -q tests/ research/phase1/` -> **`150 passed, 0 failed`**; `trade verify-parity` -> **`5/5 PASS`** (`p1_e6` `+$1,971.55`, `|Δ| = $0.0013`, `cons = 4.14e-11`); live read-only `trade check-exchange --account 100` (`514` pure-crypto perps) and `trade paper-step --strategy p1_e6 --account 100 --dry-run` (`fetch_errors: {}`, `orders: []`) both exited `0`.
- **Note:** Research `trials.parquet` (`4,239` rows, `K_nominal = 354`) and locked `research/` artifacts were untouched; no strategy promotion or Final-slice unlock occurred.

---

## Phase 7 — Daily `00:00Z` Multi-Timeframe Factors (`M5_lin8`), 3-Seed `L=32d` Momentum-Transformer (`M6a`–`M6c`), `src/trade/model.py` & Stress Suite (2026-12-25)

Owner requested `make signals better` and asked for `model.py`. Built clean modules directly inside `src/trade/` (`factors.py`, `meta_linear.py`, `daily_mtf.py`, `model.py` facade), executed locked Phase 7 preregistration (`SHA-256: 268A440369F8E23C8AC45F7EE35BD835308E5554F769C1AE1E45B29389EA7A3E`), full stress/concentration suite, independent verification, and isolated Red Team audit.

### Key Measured Outcomes (`research/trials.parquet`: `4,239 -> 5,049` rows, `K_nominal = 444`, `K_audit_grid = 451`)
- **Bugs fixed & verified:** `RT-P6-02` (`s_ofi_z` Pre-train mean `-0.0155 ∈ [-0.15, +0.15]`, `BTC %>0 = 47.9%`), `RT-P6-03` (`M6c` `100%` contiguous `16d` chunks, `0` dupes, `max(label-cutoff) = -78.9M ms`), `RT-P6-06` (`s_prem_slope` finite `f_int > 2.0`), `RT-P6-07` (`dsr_running = dsr_k444` exact match).
- **Selection `acct_10k_top30 taker_1x` (`14.17 mo`):**
  - `S1_e6btc` (`POST_HOC_ABLATION_BENCHMARK`): `1× +$2,659.55 (SR +1.52, DD 7.0%, m*=3.50×)`, `2× +$5,681.90 (DD 13.6%)`, `5× +$19,409.00 (SR +1.68, DD 31.5%, DSR(444)=6.20%)`.
  - `M5_lin8` (`8`-param zero-intercept; shrinkage pinned near `E6`: `s_E6=+0.998`): `1× +$1,943.73 (SR +1.15, DD 9.8%, m*=2.52×, DSR=1.72%)`, `2× +$4,047.48`, `5× +$11,349.11`.
  - `M6a` (3-seed pre-train `4,739` params): IS `SR +5.92` → OOS `SR -0.17` (`1× -$349.75`, `5× -$3,354.90`).
  - `M6b` (3-seed zero-init `M5`-res `4,705` params): `1× +$1,660.18 (SR +1.02, DD 12.8%, DSR=1.19%)`, `5× +$9,441.36` *(note: `$100 alt5_nosurv` nudged `+$10.31` vs `P1 +$9.41` at `1×`, `+$20.94` vs `L1 +$19.65` at `2×`)*.
  - `M6c` (3-seed contiguous continual + `SBS`): `1× +$1,677.87` (`ΔLogG vs M6b = +0.0013, P=0.562` — noise).
- **Stress & concentration (`run_phase7_stress.py`, `trials.parquet` untouched at `5,049`):** `N4_1x` & `S1_1x` beat `P1` and `M5` on `m*` (`3.87× / 3.50×` vs `2.55× / 2.52×`), `taker_3x` (`+0.059 / +0.039` vs `-0.042 / -0.046`), and `$100 ex-SOLUSDT` (`+0.019 / +0.007` vs `-0.055 / -0.036`). All `5×` models suffered **total `-100%` liquidation ruin** on an instantaneous `-30%` adverse gap at peak gross (`5.10–5.34×`).
- **Verification & Red Team:** Statistician **`26 PASS / 0 FAIL / 2 WARN`** (exact `$0.0000` replays). Red Team **`BLOCKED`** (`3 BLOCKING / 8 NON-BLOCKING`, `RT-P7-01..11`). Fixed both real code defects immediately: `RT-P7-01` (`DailyLossBreaker.update()` checks prior-day anchor **before** `00:00Z` rollover reset) and `RT-P7-10` (`DEFAULT_PHASE7_SIGNALS` path `/checkpoints/`).
- **Decision:** **0/12 blind-OOS Phase 7 models pass `P7-1X`/`2X`/`5X`/`BAR-A`.** Do **not** promote `M5`, `M6a–M6c`, post-hoc `S1`, or any `5×` variant; preserve `P1_e6_base` (`LOW_DSR_UNVALIDATED`) as the frozen risk-safe baseline and keep Final 50% (`>= 2023-12-18Z`) strictly sealed.




---

## Phase 8 — Bug Fixes, NautilusTrader `1.231.0` Cross-Check, AMD RX 7800 XT ROCm GPU & Enlarged `~251k`-param `CrossAssetTradingTransformer` (`2026-12-26`)

- **D-P8-01 (GPU & NautilusTrader Tooling):** Installed `nautilus-trader==1.231.0` and native Windows ROCm `7.2.1` PyTorch (`torch==2.9.1+rocm7.2.1`, `hip 7.2.53211-158bd99533`) via bootstrapped `pip 26.3.1` (`uv` rejected `rocm_sdk_core-7.2.1`'s `amdclang++` entry point). Measured real **`109.29×`** Transformer speedup on `AMD Radeon RX 7800 XT` (`15.98 GB` VRAM, `46.0 ms/step` vs CPU `5,031.3 ms/step`, `830.5 MB` peak VRAM). Created [device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py).
- **D-P8-02 (Step 2 Bug Fixes):** Fixed and regression-tested `RT-SRC-09` (`paper.py` idempotency + funding accrual), `RT-SRC-11` (`bankruptcy_shortfall_usdt` limited-liability conservation), `RT-SRC-12` (`_ref_px` fallback in rebalance weights/kept gross), `RT-SRC-13` (non-finite rejection + fast tie-boundary trim jump preserving `p1_e6` `$0.0013` parity), `RT-SRC-14` (ns timestamps + duplicate row guard), `RT-SRC-15` (panel shape/boundary cache key), `RT-SRC-16` (real `tail_mask` conditioning + removed `allow_leverage_override`), `RT-P7-04` (disjoint `SBS` val pool), and `RT-P7-05/06` (`m_cost` docstring + configurable/validated `shrinkage`). Test suite: **`172 passed, 0 failed`**; `trade verify-parity`: **`5/5 PASS`**.
- **D-P8-03 (NautilusTrader `1.231.0` Cross-Check):** Built [nautilus_bridge.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/nautilus_bridge.py) (`trade verify-nautilus`). Across all `5` `p_fill` benchmarks + `M9b_xasset_s12` (`7,811/7,811` fills), NautilusTrader reconciled PnL within **`0.00%–0.01%`** (`max |Δ| = $0.57` on `$18,800`, `fee_diff <= $0.0003`). Naive `bar_close` sensitivity on `p1_e6` ran `+$161.49` (`+8.19%`) higher than `p_fill`, confirming `p_bar_5m` conservatism. Explicit scope caveat (`RT-P8-05`): NautilusTrader independently verifies matching, netting, PnL, and taker fees — NOT signals, rounding logic, spread/slip, funding settlement, liquidation/MMR, or daily breaker.
- **D-P8-04 (Locked Phase 8 Prereg & GPU Models):** `statistician` locked [phase8_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase8/phase8_preregistration.md) (`SHA-256: 7576E1CDCB4373DEE2A6CD8D32C68CC139964B9FE0A0FC1A022569C73CFEE14B`). Trained strictly on internal Pre-train split (`Train 485d ..2022-04-30`, Purge `2022-05-01..02`, `Val 160d 2022-05-03..2022-10-09`; zero Selection peek). All 7 GPU architecture tests passed on `cuda:0`.
  - `M8_lin8_cal` (`shrinkage=0.0005` chosen on internal `Val`, `s_E6=+0.6824`): `$10k` `1× +$2,267.46`, `2× +$5,048.70`, `5× +$15,425.37`.
  - `M9a_xasset` (`251,268` params, pure multi-horizon pretrain): `$10k` `1× -$1,202.70` (early-stopped ep `1–2`, seed SR `-0.91..+0.78`, `std=0.8767`) — **rejected** as overfit/unanchored.
  - `M9b_xasset` (`251,073` params, zero-init `M8`-residual Cross-Asset Transformer, 3-seed mean, `sr_std=0.0202`, `step0=0.0`): `$10k` `1× +$2,608.07` (`NSR +1.5112`, `DD 6.50%`, `P30 0.0000/0.0043`), `2× +$5,804.76` (`NSR +1.5566`, `DD 12.92%`, `P30 2.21%/24.58%`), `5× +$20,788.20` (`+8.26%/mo`, `NSR +1.7386`, `DD 27.91%`, `ex-SOL +0.921`, `Liq=0`). `$100 alt5_pit_nosurv`: `1× +$14.30`, `2× +$31.67` (`+$3.33` after `$2/mo`, `ex-SOL +0.029`, `P30 0.41%/4.40%`), `5× +$96.05`.
- **D-P8-05 (Honest Gate Outcomes, Ledger & Audit Verdicts):** Appended `+486` rows to `research/trials.parquet` (`5,049 → 5,535`, `K_nominal = 498`, `K_audit_base = 505`, `K_audit_grid = 508`).
  - `P8-1X`: **FAIL** (`M9b_1x DSR 3.30%/3.25% << 95%`, `p_vs_P1 = 0.2501`, `p_vs_N4 = 0.5550`).
  - `P8-2X`: **FAIL** (`M9b_2x DSR 3.68%/3.63% << 95%`, though beats `L1`/`S1_2x` and keeps `P30_base = 2.21%`).
  - `P8-5X`: **`PASS_BEATS_BENCHMARKS_RESEARCH_ONLY`** (`M9b_5x +$20,788.20`, **mandatory warning:** `P30 72.1%/96.5%`, `-30%` 1h flash crash = **total liquidation ruin**).
  - `P8-BAR-A`: **`PASS`** for `M9b_xasset_lev2x_s24` (`+$3.33` after `$2/mo`), **with fragility warning (`RT-P8-03`):** `89.2%` from `SOLUSDT`, `-$39.17` at `$5/mo`, `-$7.12` at `taker_2x + $2/mo`.
  - **Independent Verification (`statistician`):** **`33 PASS / 0 FAIL / 2 WARN`** (`$0.000000` replay error across `7/7` saved checkpoint replays).
  - **Isolated Red Team (`red_teamer`):** Code/Integrity **`CLEAR`** (`0` blocking code bugs, `9` non-blocking findings `RT-P8-01..09`); Promotion/Live **`BLOCKED` / `DO NOT PROMOTE`** (`corr(M9b, M8) = +0.9988`, `M9b_1x - M8_1x p = 0.106`, `DSR <= 5.62%`).
  - **Decision:** Keep Final 50% slice (`>= 2023-12-18 00:00:00Z`) **STRICTLY SEALED**; do not deploy real capital. Remaining non-blocking follow-ups (`RT-P8-06`: rounding tie-loop perf, non-contiguous `mm_adv` guard, `paper.py` historical funding mark & `LIQUIDATE` fee, `23:00Z` rollover reset when `manual_reset_required=False`) deferred to future maintenance.

---

## Phase 9 — `~1.01M`-Param `LargeCrossAssetTradingTransformer`, RL Post-Training (`PPO` & `GRPO`), and `>= 10%/mo` Stress Audit (`2026-12-26`)

- **D-P9-01 (ArXiv-Grounded RL Design & Prereg Lock):** Synthesized `FineFT` (`2512.23773`), `FLAG-Trader` (`2502.11433`), `FinRL-DeepSeek` (`2502.07393`), `FinRL` (`2011.09607`), `Momentum Transformer` (`2112.08534`), `Enhanced Momentum` (`2412.12516`), and `Deep Momentum Networks` (`1904.04912`) in [arxiv_rl_posttrain_memo.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/arxiv_rl_posttrain_memo.md). `statistician` locked [phase9_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_preregistration.md) (`SHA-256: 3ED6CEA4AD22304DB2AD69AF3CDE4E8A3530AAD8E97BC94C94C2127E58272FC3`).
- **D-P9-02 (Architecture & RX 7800 XT GPU Execution):** Enlarged to **`993,536` backbone / `994,052` SFT MH / `1,010,820` RL actor-critic params** (`d_model=128, n_heads=4, d_ff=512, 3 temporal + 2 cross-asset layers, dropout=0.25, L=64d, F=12`, zero coin ID embedding). Measured **`208.6×` per-sample GPU speedup** on `AMD Radeon RX 7800 XT` (`73.9 ms` `B=16,N=30` vs CPU `2,056.0 ms` `B=4,N=16`, `1,346.3 MB` peak VRAM). All 3 seeds of `SFT → PPO & GRPO` trained in `406.6 s` strictly on internal `Train/Val` (`zero Selection peek`).
- **D-P9-03 (Results & Honest `>= 10%/mo` Assessment):** Appended `+648` rows (`5,535 → 6,183`, `K_nominal = 570`, `K_audit_base = 577`, `K_audit_grid = 580`).
  - **`$10,000 top30_pit` (`taker_1x`, `14.17 mo`):**
    - `M10a_1m_sft` (`1×/2×/5×/8×`): `+$2,676.78` (`SR +1.544`) / `+$6,055.05` / `+$21,683.92` (`+8.48%/mo`) / `+$39,498.95` (`+11.95%/mo`, `SR +1.797`).
    - `M10b_1m_ppo` (`1×/2×/5×/8×`): **`+$2,702.75`** (`SR +1.556`, `DD 6.32%`, `P30 0.000/0.002`) / `+$6,119.60` (`P30 2.1%`) / `+$21,445.64` / **`+$40,341.75` (`+12.08%/mo`, `SR +1.810`, `DD 39.93%`, `ex-SOL +1.290`, `Liq=0`)**.
    - `M10c_1m_grpo` (`1×/2×/5×/8×`): `+$2,686.95` (`SR +1.550`, `DD 6.24%`) / `+$5,894.53` / `+$20,988.09` / `+$38,657.61` (`+11.81%/mo`, `SR +1.785`).
  - **`$100 alt5_pit_nosurv` (`taker_1x`):** `M10b_1x +$15.02`, `M10b_2x +$33.99`, `M10b_5x +$124.95 (+5.89%/mo)`, `M10c_8x +$181.86 (+7.59%/mo, DD 48.5%, P30 99.0%/100.0%, ~77.8% SOL)`.
  - **NautilusTrader `1.231.0` Cross-Check:** `M10b_1m_ppo_s12` **`+$2,702.75` vs `+$2,702.89`** (`Δ=+$0.14`, `0.005%`, `7,796/7,796` fills); `M10b_1m_ppo_lev8x_s96` **`+$40,341.75` vs `+$40,342.86`** (`Δ=+$1.10`, `0.003%`, `4,512/4,512` fills, `fee_diff=$0.0004`).
- **D-P9-04 (Gates, Verification & Red Team Bug Fixes):**
  - `P9-1X`: **FAIL** (`0/3`; `DSR(570/580) = 2.63–2.72% << 95%`).
  - `P9-RL-GAIN`: **FAIL** (`0/8`; `p_vs_sft = 0.3087..0.7760`; `β_KL=0.05` pinned `corr(PPO, SFT) = +0.99995`, `corr(PPO, M8) = +0.9964`, `m_t ∈ [0.9990, 1.0011]`).
  - `P9-10PCT-10K`: **PASS (arithmetic, `8×` research-only)** on `M10a/b/c_8x`, **mandatory ruin warning:** `P30 = 99.1%–99.3%` (`ρ=1: 100.0%`), **`-25%` breaker bypassed at `-3.12%`**, **total liquidation ruin at `-11.6%` (alt MMR) / `-12.1%` (BTC/ETH MMR)**, `DSR(570) <= 5.02%`.
  - `P9-10PCT-100`: **FAIL** (`0/12`; max `+7.59%/mo`).
  - **`statistician` Verifier:** **`38 PASS / 0 FAIL / 2 WARN`** (`$0.000000` replay error on `8/8` replays).
  - **Isolated `red_teamer`:** Identified `2 BLOCKING` RL env bugs (`RT-P9-01` future-NaN `vm` masking, `RT-P9-02` packed-slot turnover tracking) + `2 NON-BLOCKING` (`RT-P9-03` Davis-Norman buffer exponent, `RT-P9-04` eval/train dropout phantom step-0 KL). **All 4 (`RT-P9-01..04`) were immediately fixed in `src/trade/engine/rl_env.py` & `src/trade/signals/large_rl_transformer.py`** and verified via new regression tests in `tests/test_phase9_large_rl.py` (**`7/7 PASS`**; `signals_phase9.npz` & `trials.parquet` preserved untouched for exact historical reproducibility).
  - **Decision:** Keep Final 50% slice (`>= 2023-12-18 00:00:00Z`) **STRICTLY SEALED**; do not deploy live capital on `8×` leverage (`-11.6%` instant ruin).

---

## Phase 10 — Pre-Training Trade-Loss Forensics, Orthogonal Cross-Sectional Funding Carry (`C1`–`C2`), Trend+Carry Combinations (`C3`–`C4`) & Small-Account `Top-K=3` (`2026-12-26`)

Owner asked to try genuinely different strategies, calculate where trades lose money, and fix those loss leaks. Executed strictly Pre-training forensics (`2021-01-01..2022-10-09`, zero Selection reads), locked [phase10_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_preregistration.md) (`SHA-256: BAC1C972BB7C6979689BA7EC42B34DBEA9E18E2BA95AF0BB1E801623C4182982`), implemented [carry_ortho.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/carry_ortho.py) (`16` presets added, `58` total), ran blind-OOS Selection evaluation, independent Statistician verification, and strictly isolated Red Team audit.

- **D-P10-01 (Pre-Training Loss Forensics & Screening):** Identified 4 major leaks in trend models (`signal_flip` whipsaw `-$815.09` / `WR 22.2%` on `E6_1x`; weak-signal churn `|s|<0.20` `55–73%` of episodes; LONG funding bleed `-$517.62` on `E6_1x`; `$100` `min_notional` dust rejections `59.4%`). Killed `F1_xsmom`, `F3_xsrev24h`, `F4_hyst_e6only`, `F5_idio_mom`, `Carry168_Mix` on Pre-train. Advanced Cross-Sectional Funding Carry + Basis Harvesting (`C1_carry72_cs`, `C2_carry168_cs`) and `50/50` Trend+Carry (`C3_ortho_n4_carry`, `C4_ortho_m10b_carry`) with `1.5σ` short-squeeze veto (`0.25×`) and `Top-K=3` small-account concentration.
- **D-P10-02 (Funding-Regime & Orthogonality Findings):** Mean `top30` funding flipped from **`+0.214 bps/h`** (`+18.74%/yr`, median `+0.125`, `pos_frac 75.1%`, CS disp `0.3582`) in Pre-train to **`-0.0255 bps/h`** (`-2.24%/yr`, median **`+0.125`**, `pos_frac 75.2%`, CS disp **`0.4734`**, `+32%` wider) in Selection — driven by 3 extreme negative-funding squeezes (`SOL -100.0` during FTX collapse, `BLZ -62.5`, `TRB -42.3 bps/h`). Return correlation with trend was near zero: **`Corr(C2, N4) = +0.061`**, **`Corr(C2, M10b) = +0.103`**.
- **D-P10-03 (`$10k` vs `$100` Selection Results — Ledger `6,183 → 7,047`, `K_nominal=666`, `K_audit_base=673`, `K_audit_grid=676`):**
  - **Standalone Carry (`1×`):** `C1_carry72_cs` `-$110.42` (`Fund +$1,100`, `NSR -0.015`); `C2_carry168_cs` `+$17.68` (`Fund +$1,048`, `NSR +0.074`; drops to `-$653.08` without the `1.5σ` squeeze veto).
  - **`$10k top30_pit` Trend+Carry (`50/50`):**
    - **`C3_ortho_n4_carry` (`0` ML params):** `1× +$3,114.11` (`+1.93%/mo`, `NSR +1.767`, `Fund +$660`, `DD 10.31%`, `P30 0.000/0.001`), `2× +$7,118.83` (`+3.87%/mo`, `NSR +1.824`, `P30 0.020/0.133`), `5× +$23,433.52` (`+8.89%/mo`, `NSR +1.870`), `8× +$48,568.52` (`+13.29%/mo`, `NSR +1.941`, `Fund +$9,779`, `DD 59.96%`, `Liq=0`).
    - **`C4_ortho_m10b_carry`:** `1× +$3,129.39` (`+1.94%/mo`, `NSR +1.774`, `Fund +$454`, `DD 10.06%`, `P30 0.000/0.001`), `2× +$7,180.11` (`+3.89%/mo`, `NSR +1.834`, `P30 0.017/0.139`), `5× +$26,056.37` (`+9.47%/mo`, `NSR +1.959`), `8× +$50,683.47` (`+13.57%/mo`, `NSR +1.967`, `Fund +$6,188`, `DD 57.29%`, `Liq=0`, `ex-SOL +1.263`, `DSR 7.39%/7.32%`).
  - **`$100 alt5_pit_nosurv`:** `Top-K=3` cut `min_notional` dust rejections in half (`45.4%–48.2% → 19.8%–23.9%`), improved `WR` (`38.6% → 42.6%`), and flipped funding positive (`-$1.15 → +$8.00`), **but 5-coin carry lacked cross-sectional breadth** and hurt `C4` at `5×–8×` (`C4_2x +$19.00`, `C4_5x +$4.48`, `C4_8x +$8.31`, `DD 77.8%`, `ex-SOL -0.668`).
  - **NautilusTrader `1.231.0` Parity (`p_fill`):** `C4_s12` `+$3,129.39` vs `+$3,129.17` (`0.007%`, `8,302` fills); `C4_lev8x_s96` `+$50,683.47` vs `+$50,677.72` (`0.011%`, `4,577` fills).
- **D-P10-04 (Gates, Verification & Red Team Verdict):**
  - `P10-1X`: **FAIL** (`0/4`, `DSR(666/676) <= 4.83%/4.78%`); `P10-ORTHO-GAIN`: **FAIL** (`0/8`, `p = 0.3057..0.3712`); `P10-10PCT-10K`: **PASS (arithmetic `8×` only)** on `C3_8x`/`C4_8x` (`P30 > 99%`, `ρ=1: 100%`, `-30%` 1h flash crash = RUIN at `-13.65% / -11.55%`, `taker_2x < +10%/mo`); `P10-10PCT-100`: **FAIL** (`0/16`).
  - **`statistician` Verifier:** **`24 PASS / 0 FAIL / 4 WARN`** (`max|ΔPnL| = $0.000e+00` on `10/10` replays, `DSR/boot/corr/regime Δ = 0.0`).
  - **Isolated `red_teamer`:** Pure-code **`C1–C3` `CLEAR`** (with `NON-BLOCKING` caveats `RT-P10-02..08`); **`C4` `BLOCKED`** (`RT-P10-01`: consumes frozen `signals_phase9.npz`, inheriting unfixed Phase 9 `RT-P9-01` & `RT-P9-02`). Promotion: **`DO NOT PROMOTE`**.
- **Council Decision:** Keep Final 50% slice (`>= 2023-12-18 00:00:00Z`) **STRICTLY SEALED**; do not deploy live capital. Prefer zero-ML-parameter **`C3_ortho_n4_carry`** over `C4` until Phase 9 `signals_phase9.npz` is regenerated post-fix; keep `1×–2×` (`P30 <= 2%`) as the only risk-tolerable research tier. Defer `NON-BLOCKING` hygiene items (`factors.py` per-epoch cumsum reset, `carry_ortho.py` content-keyed cache & `NaN` `risk_mult` guard, `paper.py` `c1–c4` live adapters) to future maintenance.

---

## Phase 11 — "The House" (`phase11_house_lev_asym`): Leverage-Aware & Asymmetric Stop-Loss Training (`2026-12-26`)

Owner requested rebuilding training around **leverage-conditioned sizing** and **asymmetric stop-loss** so the system plays like the **House** rather than a gambler. Locked [phase11_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase11/phase11_preregistration.md) (`SHA-256: EAB70C3718A423DDF26E6D780726D115EE0B38FD0660415E22B9798250FC2B30`), fixed Phase 10 `WARN 3c` (`factors.py` exact per-epoch `np.cumsum` reset) & `RT-P10-02` (`carry_ortho.py` cache fingerprint + finite `rm`), built [stops.py](file:///c:/Users/lgtm/Documents/trade/src/trade/risk/stops.py), [house_features.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/house_features.py), [house_rl_env.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/house_rl_env.py), and [house_rl_transformer.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/house_rl_transformer.py) (`16` presets added, `74` total), trained strictly inside Pre-train (`Train 485d / Purge 7d / Val 148d`, `max(label_end_ts_ms) = 1665273600000 <= 1665352800000`), ran blind-OOS Selection (`7,047 → 7,911` rows, **`K_nominal=762`, `K_audit_base=769`, `K_audit_grid=772`**), independent Statistician verification, and strictly isolated Red Team audit.

- **D-P11-01 (Key Scientific Discovery — Tight Asymmetric Stops Kill Crypto Edge):**
  - **`H1_house_rule` (`C3` + `2×ATR_24` SL + BE `+1R` + Chandelier `2.5×ATR_24` + `24h` cooldown + CPPI + net cap, `0` ML):** Eliminated crash ruin (`CorrRuin=False`, `AdvRuin=False` across all tiers), **but** flipped unstopped `C3_1x` (`+$3,114.11`, `NSR +1.767`) → **`-$492.50` (`NSR -0.569`, `2,068` SL exits)** and `C3_5x` (`+$23,433.52`) → **`-$1,206.26`**.
  - **Exact Red Team Decomposition (`RT-P11-07`):** `C3 +$3,114.11` → `+|s|<0.25`: `+$3,067.10` (`-$47`) → `+SL=2×ATR_24`: `+$2,075.61` (`-$1,039`, `2,134` SL) → **`+BE=1R+2.5×ATR_24`: `-$842.59` (`-$2,918.20`, `8,785` SL, `101.7×/yr` turn!)** → `+cd=24h`: `-$1,141.36` → `+CPPI`: `-$716.61` (`net_cap` `$0`) → `+|s|<0.25`: `-$492.50`. Widening stops recovers monotonically (`6×: +$670`, `10×: +$1,951`, no tight stop: `+$3,114`).
- **D-P11-02 (Model Outcomes — `$10k top30_pit` & `$100 alt5_pit_nosurv`, `taker_1x`):**
  - **`H2_house_lgbm` (3-seed bagged LightGBM):** Only positive House family (`P30 = 0.000/0.000`, `Corr/Adv = OK/OK`): `$10k 1×` `+$138.55` (`+0.10%/mo`, `NSR +0.854`, `DD 1.15%`, `WR 37.1%`, `PR 3.07`, `taker_2x +$86.91`); `2×–5×`: `+$78.78 / +$103.66 / +$135.10`. `$100`: `+$1.29 / +$2.04 / +$3.01 / +$4.56` (`$2/mo` negative). **Fragility (`RT-P11-04`):** `H2_1x` beat `H2_2x` solely because a `$20 min_notional` rejection bypassed an `ETCUSDT` stop cooldown on `2023-03-11`, catching `+$146.57` (`105.8%`) on `2023-03-12`; `ex-2023-03 < 0` on all 4 tiers; `DSR(762/772) <= 0.0697%`.
  - **`H3_house_sft` (`~1.00M` GPU Transformer, `λ_asym=1.5`):** Correctly abstained `~100%` (`0.0000` active `1×–3×`, `0.0004` `5×`, `-$29.52` to `-$829.99`) because stopped EV skewed `<= 0` under `2×` stop slippage.
  - **`H4_house_ppo` (`~1.01M` GPU RL, `β_KL=0.005`):** Off the dead `H3` anchor, drifted into `5,549–5,557` stop-outs (`-$1,217.15` to `-$2,564.71`, `PR 0.97–1.00`).
  - **NautilusTrader `1.231.0` Parity (`p_fill`, incl. intrabar stops):** `H2_s12` `+$138.55` vs `+$138.55` (`0.006%`, `422` fills); `H2_lev5x_s60` `+$135.10` vs `+$135.02` (`0.060%`, `420` fills) — both **PASS**.
- **D-P11-03 (Gates, Verification & Immediate Red Team Bug Fixes):**
  - **Gates (`measured`):** `P11-HOUSE-SAFETY` **FAIL (`0/12`)**, `P11-HOUSE-EDGE` **FAIL (`0/12`)**, `P11-1X-PROMO` **FAIL (`0/4`)**, `P11-10PCT-10K` **FAIL (`0/16`)**, `P11-10PCT-100` **FAIL (`0/16`)**.
  - **`statistician` Verifier:** **`16 PASS / 0 FAIL / 5 WARN`** (`max|ΔPnL| = 0.000e+00` across `11/11` replays, `max_cons_err = 1.146e-10 USDT`).
  - **Isolated `red_teamer`:** Identified `RT-P11-01` (dead `risk_mult_head` grad), `RT-P11-02` (Selection `168h` `label_mask` peek in `rollout_rl_signals`), `RT-P11-03` (`paper.py` silent `E6` fallback on `h1–h4`), `RT-P11-04` (`H2_1x` SVB `ETCUSDT` artifact), and `RT-P11-05` (`HouseCryptoPerpEnv` double entry `c1w` on stopped new entries/flips). **Fixed `RT-P11-01`, `RT-P11-02` (`lbl_all_unsealed` `max_hold_h=24` in `run_phase11_house.py`), `RT-P11-03`, and `RT-P11-05` immediately in code with regression tests** (preserving locked historical `signals_phase11.npz` & `trials.parquet` untouched for exact reproducibility).
- **Council Decision:** Keep Final 50% slice (`>= 2023-12-18 00:00:00Z`) **STRICTLY SEALED**; do not deploy live capital or tight `2×ATR_24` intrabar stops. To play like the House in crypto perpetuals, control risk via **portfolio-level leverage (`1×–2×`), CPPI drawdown cushion, and net-beta cap on unstopped diversified Trend+Carry (`C3_ortho_n4_carry`)** — NOT tight intrabar stop-losses.

---

## Phase 12 — `C3 + H4_house_ppo` Hybrid & Causal Walk-Forward Post-Train (`phase12_c3_house_ppo`, 2026-12-26)

Owner requested combining **`C3_ortho_n4_carry`** and **`H4_house_ppo`** good sides and updating the model/policy walk-forward with post-train while approaching **10%/month**. Locked [phase12_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase12/phase12_preregistration.md) (`SHA-256: D1DBA4780C604CCC9B4203781BE49060AD7B55B709EE801BC38D513C19581903`), implemented [c3_house_ppo.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/c3_house_ppo.py), [run_phase12_c3_house_ppo.py](file:///c:/Users/lgtm/Documents/trade/research/phase12/run_phase12_c3_house_ppo.py), [verify_phase12.py](file:///c:/Users/lgtm/Documents/trade/research/phase12/verify_phase12.py), and 16 presets (`K1`–`K4` × `1×/2×/5×/7×`, `90` presets total).

- **D-P12-01 (Architecture):** `K1_c3_house_static` = C3 + wide `10×ATR_24` catastrophe stop + `24h` cooldown + deadband CPPI (`0.08/0.35/0.35`) + net-beta cap; `K2_c3_intervals_ppo` = C3 direction locked + stochastic PPO heads for `risk_mult ∈ [0.40,1.45]`, `band_mult ∈ [0.50,2.00]`, `sl_atr_mult ∈ [6,14]`; `K3_c3_full_ppo` = C3 + bounded coin refinement + interval heads; `K4` = same K3 policy/signals with external CPPI disabled. All 4 stochastic heads receive genuine PPO gradients (fixes `RT-P11-01`); evaluation uses `max_hold_h=24` (fixes `RT-P11-02`).
- **D-P12-02 (Causal Walk-Forward Post-Train):** `K2/K3` train 3 fixed seeds (`20261201..03`) on Pre-train Train/Val, then update every **30 days** inside Selection using only matured labels (`label_end + 24h embargo <= update_ts`), trailing **180-day** window, latest **14 matured days** as holdout, one PPO iteration per update; candidate accepted only if deterministic multi-tier holdout score strictly improves, otherwise reverted. `6` seed runs × `14` scheduled updates completed; accepted counts: `K2 5/9/9`, `K3 9/8/6`. Final checkpoint SHA-256 values match `train_meta.json`; K3 seed 20261201 schedule replay matched `217f8a9f...c6772` and accepted flags exactly. (`resume_ckpt_used=true`: initial checkpoints resumed from the aborted identical-prereg run.)
- **D-P12-03 (Selection Results, `$10,000 top30_pit`, `taker_1x`, `14.17 mo`):** `K1 1× +$3,242.59` (`+2.00%/mo`, DD `8.77%`, `P30=0.000`), `2× +$7,148.86` (`+3.88%/mo`); `K2 1× +$3,251.90` (`+2.01%/mo`), **`K2 2× +$7,229.47` (`+3.91%/mo`, DD `15.67%`, `P30=0.0076`, `ex-SOL=+0.384`, `ex-23-03=+0.485`, `taker_2x LogG=+0.294`, `DSR(858)=2.41%`)**; `K3 1× +$3,217.20`, `2× +$6,759.78`; `K4 5× +$23,774.65` (`+8.97%/mo`, `P30=0.665`, adversarial -30% RUIN), `K4 7× +$40,419.33` (`+12.10%/mo`, `P30=0.959`, adversarial -30% RUIN). **`P12-GOAL-9` = MISS (`0/16`)**: no locked variant met >=9.0%/mo with `P30_base < 5%`, positive `taker_2x`, positive `ex-SOL`, positive `ex-2023-03`, zero correlated ruin/liquidations. Closest hard-safe candidate is `K2_c3_intervals_ppo_lev2x_s24` at **`+3.91%/mo`**; PPO walk-forward gain is not statistically significant (`p_vs_K1=0.102`, `p_vs_C3=0.463`).
- **D-P12-04 (Verification, Ledger & Decision):** Independent verifier **13 PASS / 0 FAIL / 0 WARN** (`max|ΔPnL|=0.0` on 3 replays, max conservation `2.04e-10 USDT`, raw feature perturbation `0.0`, walk-forward perturbation `0.0`, indep `DSR(858/865/868)` `0` mismatches); `trials.parquet` `7,911 → 8,775` rows (`P12-7912..P12-8775`, `K_nominal=858`, `K_audit_base=865`, `K_audit_grid=868`); `NautilusTrader 1.231.0` parity `K2_s12 0.008%`, `K4_7x 0.009%` (both PASS); `pytest` 82/82. **Decision:** Final 50% slice (`>= 2023-12-18 00:00:00Z`) remains **STRICTLY SEALED**; no live deployment; no promotion (`LOW_DSR_UNVALIDATED`, 7×/5× no-CPPI tail risk extreme). Research-only: wide-stop + CPPI C3 at `1×–2×` remains preferable to tight stops or unproven RL interval overlays.
