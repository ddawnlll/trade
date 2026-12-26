# Phase 10 Independent Red Team Review (`phase10_ortho_carry`)

- **Reviewer:** Independent Red Teamer (strict isolation: `research/round1/*`, `docs/DECISIONS.md`, and council transcripts were **NOT** read; **ZERO** reads or stats on Purge Gap 2 / Final `>= 1702857600000`).
- **Date (UTC):** `2026-12-26`
- **Code / Integrity Verdict:** **`BLOCKED`** for **`C4_ortho_m10b_carry`** (inherits unfixed `BLOCKING` Phase 9 pipeline bugs `RT-P9-01`, `RT-P9-02` via frozen `signals_phase9.npz`); **`CLEAR` with `NON-BLOCKING` caveats** for standalone pure-code `C1–C3` causality, timestamp alignment, and accounting.
- **Promotion / Final-Slice Verdict:** **`DO NOT PROMOTE` / `FINAL SLICE REMAINS SEALED`** (`0/4` pass `P10-1X`, `0/8` pass `P10-ORTHO-GAIN`, `0/16` pass `P10-10PCT-100`; `2/16` nominal `P10-10PCT-10K` passes [`C3_8x`, `C4_8x`] suffer `-30%` 1h flash-crash total liquidation ruin, `P30 = 0.992–0.993 / 1.000`, `taker_2x < +10%/mo`, and `DSR(666/676) = 6.94%–7.39% / 6.87%–7.32%`).
- **Labeling:** Every number is `measured` (recomputed directly on unsealed data / workspace artifacts), `sourced (<url>)`, or `assumed`.

---

## Findings Table

| ID | Severity | Area | Summary |
| --- | :---: | --- | --- |
| `RT-P10-01` | **`BLOCKING`** | Upstream Leakage (`C4`) | `C4_ortho_m10b_carry` consumes frozen `signals_phase9.npz`, inheriting unfixed `RT-P9-01` & `RT-P9-02`; `rm_M10b` risk head is dead (`[0.9991, 1.0011]`). |
| `RT-P10-02` | `NON-BLOCKING` | Code / API Hygiene | `CrossSectionalCarrySignal` stale cache on in-place mutation (`max|Δ|=0.0`); `OrthogonalTrendCarrySignal` propagates `NaN` `risk_mult`, checks `len(u_idxs)` vs `len(out)`, silently halves trend if carry missing; `panel.sigma_720` lacks epoch reset; `paper.py` raises `NotImplementedError`. |
| `RT-P10-03` | `NON-BLOCKING` | Carry Collapse & Outliers | `C1`/`C2` collapse Pre-train→Selection (`+$4,375/+$3,592` → `-$110/+$18`); mean funding `-0.0255 bps/h` vs median `+0.1250` driven by `{BLZ, SOL, TRB}` squeezes; `C1`/`C2` lose on large-cap price moves and rely on `SOL`/`MASK` + `1.5σ` squeeze veto (`C2` drops to `-$653.08` without veto). |
| `RT-P10-04` | `NON-BLOCKING` | Drawdown Forensics | `C3`/`C4` Max DD jumped (`6.32% → 10.06%` at `1×`; `39.93% → 57.29%` at `8×`) in `2023-06-10 → 2023-07-30` due to synchronized Trend+Carry losses (`2023-07`: `C4_8x -$10,257`, `XRPUSDT -$3,774`). |
| `RT-P10-05` | `NON-BLOCKING` | Stats / Multiple Testing | `0/4` pass `P10-1X`, `0/8` pass `P10-ORTHO-GAIN` (`p1s = 0.3057–0.3712`); all `864` new `trials.parquet` rows are `LOW_DSR_UNVALIDATED` (`DSR(666/676)` max `7.39%/7.32%`). |
| `RT-P10-06` | `NON-BLOCKING` | `10%/mo` Honesty / Ruin | `C3_8x`/`C4_8x` `P10-10PCT-10K` passes ruin at `-13.65%` / `-11.55%` 1h gap (`fc30_ruin=True`), bypass `-25%` breaker at `-3.63%` / `-3.11%`, fail `+10%/mo` at `taker_2x`, and `C1_8x` drifts to `peakG=10.36×` (`ruin -8.74%`). |
| `RT-P10-07` | `NON-BLOCKING` | `$100` & `Top-K=3` | `0/16` pass `P10-10PCT-100` (best `C4_8x`: `+$8.31`, `$2/mo net -$20.03`, `ex-SOL -0.668`). `Top-K=3` helps `$100` at `1×–2×` (`rej -57% to -66%`) but **hurts `C4` at `5×–8×`** (`-$6.46` / `-$10.37`). |
| `RT-P10-08` | `NON-BLOCKING` | Reporting / Tests / NT | `phase10_report.md` omits mandatory `$1k`, `ex-23-03`, `P10-1X`/`P10-ORTHO-GAIN`, `DSR(673)`, `psr_k1`, flash-crash, NT parity, and funding median/`pos_frac`; `tests/test_phase10_carry_ortho.py` skips `C3`/`C4`, `p_roll`/`168h` epoch check, and long-side squeeze test. |
| `RT-P10-09` | `INFO` | Verified Passing Checks | Prereg SHA-256, hard seal, zero-OI, `p_fill[t]` causality (`9.0 bps` vs `open[t+1]`), zero `01:00Z` funding settlements, conservation (`<= 7.93e-10`), `trials.parquet` (`7,047`, `K=666/673/676`), exact `DSR`/`var_sr_hourly` (`diff=0`), exact `$0.00` forensics parity, and NT `1.231.0` replay (`0.007%–0.011%`). |

---

## Detailed Quantitative Objections & Repros

### `RT-P10-01` — **`BLOCKING`**: `C4_ortho_m10b_carry` Inherits Unfixed Phase 9 Pipeline Leakage (`RT-P9-01`, `RT-P9-02`) & Dead Risk Head
- **Evidence (`measured`):** `C4_ortho_m10b_carry` loads frozen `sig_M10b` and `rm_M10b` directly from `research/phase9/checkpoints/signals_phase9.npz` (`src/trade/engine/backtest.py:52-55`, `run_phase10_ortho_carry.py:451`). Per `docs/RED_TEAM.md` Phase 9 audit, `signals_phase9.npz` was produced with:
  1. `RT-P9-01` (`BLOCKING`): `_build_env_tensors` masked `vm` by future `t+24` return/funding finiteness, dropping `70/13,821` (`0.506%`) Train, `28/4,721` (`0.593%`) Val, and `92/12,773` (`0.720%`) Selection active coin-days 24h early.
  2. `RT-P9-02` (`BLOCKING`): `rl_env.py` tracked `w_prev`/turnover by slot `0..29` instead of symbol ID (`22/484` Train, `8/159` Val, `22/430` Selection shift days; turnover inflated `1.15×`, worst day `2.38×`).
- **Dead `risk_mult` check (`measured`):** Across all `430` Selection `day_00` bars, `rm_M10b` lies in **`[0.9991, 1.0011]`** (`p10=1.0001`, `med=1.0005`, `mean=1.0005`, `p90=1.0008`, `0` values outside `[0.50, 1.50]`). Thus `C4`'s claimed dynamic risk scaling is inert.
- **Required fix:** Regenerate `signals_phase9.npz` after fixing `RT-P9-01` and `RT-P9-02` before `C4` can be certified clean (or restrict Phase 10 clean claims strictly to pure-code `C1–C3`).

---

### `RT-P10-02` — `NON-BLOCKING`: Code, Cache, Edge-Case & Operational Hygiene Defects
1. **Stale cache on in-place mutation (`src/trade/signals/carry_ortho.py:57`):**
   - Key is `(id(panel), tuple(panel.close.shape), int(panel.ts_ms[0]), int(panel.ts_ms[-1]))`.
   - **Failing repro (`measured`):** Computing `signal_at(p, 80, u, ch)` on a synthetic 4-symbol panel, then negating `p.funding_per_h[:] = -p.funding_per_h[:]` and `p.premium_close[:] = -p.premium_close[:]` on the same object, yields **`max |s2 - s1| == 0.0`** (stale cache; expected `> 1.0`). Also vulnerable to Python `id()` reuse after GC.
2. **Unclipped / non-finite `risk_mult` propagation (`carry_ortho.py:165`):**
   - **Repro (`measured`):** A stub trend model returning `risk_mult=float('nan')` causes `OrthogonalTrendCarrySignal.signal_at` to return `risk_mult=nan` (`backtest.py:309` safely falls back to `1.0`, so no backtest corruption occurred, but the signal API leaks `NaN`).
3. **`Top-K=3` universe-size vs eligible-size check & silent trend halving (`carry_ortho.py:151-163`):**
   - Uses `len(u_idxs) <= small_univ_threshold` (raw universe count before trend eligibility filtering) instead of `len(out)`.
   - `vc = c_map.get(int(g), 0.0)` silently halves trend weight whenever a coin lacks finite Carry168 (`measured`: triggered **`0 / 12,773`** coin-days on Selection `top30`, so zero backtest impact on this slice, though dangerous on newly listed coins).
   - `np.argsort(-np.abs(out), kind="stable")` does not filter `NaN` values from `st.signals` before ranking.
4. **Latent `sigma_720` epoch-bleed in `panel.py:259`:** `pd.DataFrame(r_1h).rolling(720, min_periods=168).std(ddof=1)` does not reset across `contract_epoch` boundaries (`measured`: **`0` transitions** occurred in Selection `top30`/`alt5` within 720h, so zero Selection impact, but violates strict epoch isolation required by prereg Sec 4.3).
5. **`StrategyConfig` / `paper.py` gaps:** `run_phase10_ortho_carry.py:480,614` omits `checkpoint_path` when instantiating `StrategyConfig` for `C4` (works only because `signal_model=` is passed explicitly; `get_strategy_preset("c4_ortho_m10b_carry")` correctly sets `DEFAULT_PHASE9_SIGNALS`). `src/trade/engine/paper.py:132-135` raises `NotImplementedError` for all four `c1–c4` families (no shadow/paper execution path exists).

---

### `RT-P10-03` — `NON-BLOCKING`: Standalone Carry Collapse (`C1`/`C2`), Extreme Negative-Funding Outliers & Concentration
- **Pre-train → Selection collapse (`$10k top30_pit`, `taker_1x`, `measured`):**
  - `C1_carry72_cs_s12`: Pre-train `+$4,374.85` (`SR +1.784`, Fund `+$1,806.11`, DD `12.11%`) → Selection **`-$110.42`** (`SR -0.015`, Fund `+$1,100.12`, Price `-$181.20`, Cost `$1,029.34`, DD `11.91%`, `ex-SOL LogG -0.0456`, `DSR(666/676) = 0.02%/0.02%`).
  - `C2_carry168_cs_s12`: Pre-train `+$3,592.38` (`SR +1.530`, Fund `+$1,665.12`, DD `14.27%`) → Selection **`+$17.68`** (`SR +0.074`, Fund `+$1,048.03`, Price `-$386.79`, Cost `$643.56`, DD `9.24%`, `ex-SOL LogG -0.0317`, `DSR(666/676) = 0.02%/0.02%`).
- **Exact explanation for Selection mean funding `-0.0255 bps/h` vs median `+0.1250 bps/h` (`measured`):**
  - Pre-train vs Selection **median (`+0.1250` vs `+0.1250 bps/h`)**, **IQR (`0.1237` vs `0.1237 bps/h`)**, and **positive fraction (`0.7510` vs `0.7521`)** are virtually identical.
  - The negative Selection mean is driven by **extreme negative-funding squeeze outliers**: `BLZUSDT` (`min -62.50 bps/h`, `sum -3,934.9 bps`), `SOLUSDT` (`min -100.00 bps/h`, `sum -3,649.7 bps`), `TRBUSDT` (`min -42.34 bps/h`, `sum -3,150.8 bps`), `APEUSDT` (`-2,147.2`), `LINAUSDT` (`-1,732.6`), `UNFIUSDT` (`-1,673.3`), `SXPUSDT` (`-1,484.4`).
  - Removing just **`{BLZUSDT, SOLUSDT, TRBUSDT}`** flips Selection mean from `-0.0255` → **`+0.0096 bps/h`** and halves std (`1.1639` → `0.6258`); removing top 10 negative coins yields **`+0.0482 bps/h`** (std `0.3824`, `3.04×` lower).
- **`C1`/`C2` price losses & single-coin dependence (`measured`):**
  - Top `C2_1x` price losers are **large caps**, not just small-cap squeezes: `OPUSDT -$255.02`, `LINKUSDT -$242.83`, `BNBUSDT -$231.17`, `DOGEUSDT -$229.45`, `LTCUSDT -$210.60`, `FILUSDT -$173.06`.
  - Meanwhile, `C2_1x` total net PnL is **`+$17.68`**, yet **`SOLUSDT` alone = `+$521.08`** (`ex-SOL` net **`-$503.40`**) and `MASKUSDT` = `+$505.94`.
- **Extreme funding PnL concentration (`measured`):**
  - `C1_1x`: top-5 coins = **`48.2%`** (`TRB $166.57`, `SOL $104.52`, `APE $100.67`, `BNB $84.61`, `BLZ $74.01`).
  - `C2_1x`: top-5 coins = **`49.4%`** (`TRB $176.16`, `APE $98.19`, `SOL $90.86`, `BNB $77.55`, `BLZ $75.22`).
  - `C3_1x`: top-5 coins = **`58.4%`** (`LINA, BLZ, SXP, TRB, APE`).
  - `C4_1x`: top-5 coins = **`66.3%`** (`SXP, LINA, BLZ, TRB, APE`).
  - **`C4_8x`: top-5 coins = `83.5%`, top-3 = `59.1%`** (`BLZ $1,299.32`, `TRB $1,201.77`, `LINA $1,152.82`, `SXP $957.77`, `BNB $552.45` of `$6,187.80` total).
- **Heuristic squeeze-veto fragility (`measured`):** The `r_72h / (σ_720·√72) > 1.5` short-squeeze veto (`0.25×`) fired on **`549 / 9,460` (`5.80%`)** short coin-days (`4.26%` of all coin-days). Removing it turns `C2_1x` from `+$17.68 (SR +0.074, DD 9.24%, Price -$386.79)` into **`-$653.08 (SR -0.378, DD 12.49%, Price -$1,103.60)`**.

---

### `RT-P10-04` — `NON-BLOCKING`: Why `C3`/`C4` Max DD Jumped (`6.32% → 10.06%` at `1×`; `39.93% → 57.29%` at `8×`)
- **Different drawdown window (`measured`, `$10k top30_pit`, `taker_1x`):**
  - `M10b_1x`: `-6.32%` (`2023-09-11 19:00Z → 2023-10-21 01:00Z`, `avgG=0.44`).
  - `M10b_8x`: `-39.93%` (`2023-09-11 19:00Z → 2023-10-21 01:00Z`, `avgG=3.49`, `maxG=7.87`).
  - `C2_1x`: `-9.24%` (`2023-06-10 06:00Z → 2023-08-01 23:00Z`, `avgG=0.49`).
  - **`C3_1x`: `-10.31%`** (`2023-06-10 06:00Z → 2023-08-10 13:00Z`, `avgG=0.39`, `maxG=0.77`).
  - **`C4_1x`: `-10.06%`** (`2023-06-10 06:00Z → 2023-07-30 04:00Z`, `avgG=0.32`, `maxG=0.72`).
  - **`C4_8x`: `-57.29%`** (`2023-06-10 06:00Z ($39,867.56, G=1.46) → 2023-07-30 04:00Z ($17,027.27, G=2.68)`, window `avgG=2.60`, `maxG=6.50`).
- **Exact loss mechanism (`measured`):** In **`2023-07`**, Trend and Carry suffered **synchronized losses** — `C2_1x: -$425.12` (price `-$422.26`), `N4_1x: -$367.16`, `M10b_1x: -$221.43`, compounding to `C3_1x: -$714.33`, `C4_1x: -$630.66`, and **`C4_8x: -$10,256.88`** (`-25.7%` off the June peak in one month). Worst coins inside `C4_8x`'s Max DD window: **`XRPUSDT -$3,774.11`** (July 2023 SEC/Ripple ruling whipsaw), `MATICUSDT -$1,597.81`, `OPUSDT -$1,562.20`, `MASKUSDT -$1,439.68`, `TOMOUSDT -$1,409.66`, `LTCUSDT -$1,299.89`, `CFXUSDT -$1,174.22`, `APTUSDT -$1,089.45`.
- **Late-2023 funding flip (`measured`):** Even with the Carry leg, `C4_8x` net funding turned **negative** in `2023-11` (`-$358.09`) and `2023-12` (`-$532.97`) because its trend leg went heavily long into the rally.

---

### `RT-P10-05` — `NON-BLOCKING`: Zero Statistical Significance & Multiple-Testing Failure
- **Gate outcomes (`measured` from `phase10_results.json`):** `P10-1X`: **`0/4` PASS**. `P10-ORTHO-GAIN`: **`0/8` PASS** (matched-leverage `168h` circular block-bootstrap, `B = 10,000`, `SEED_P10_BOOT`):
  - `C3 − N4`: `1× p1s=0.3618` (`CI [-0.1315, +0.1905]`), `2× p1s=0.3492`, `5× p1s=0.3712`, `8× p1s=0.3332`.
  - `C4 − M10b`: `1× p1s=0.3057` (`CI [-0.0878, +0.1372]`), `2× p1s=0.3094`, `5× p1s=0.3363`, `8× p1s=0.3428`.
- **DSR & ledger (`measured`):** `K_nominal=666`, `K_audit_base=673`, `K_audit_grid=676`, `var_sr_hourly = 1.249700758896e-04`. Highest `DSR` across all `16` variants is `C4_8x`: **`7.39% / 7.34% / 7.32%`** (`C4_1x`: `4.83% / 4.79% / 4.78%`; `C3_1x`: `4.70% / 4.67% / 4.66%`; `C1/C2`: `0.02%–0.05%`). **`864/864`** new rows in `trials.parquet` carry status `LOW_DSR_UNVALIDATED`.

---

### `RT-P10-06` — `NON-BLOCKING`: `10%/mo` Target Honesty — `C3_8x`/`C4_8x` Are Tail-Ruin Artifacts
- **Nominal `P10-10PCT-10K` passes (`C3_8x`, `C4_8x`, `measured`):**
  - `C3_8x`: `+$48,568.52`, `+13.29%/mo` (`LogG +1.4971`), `DD 59.96%`, `P30 0.993/1.000`, `DSR(666/676)=6.94%/6.87%`.
  - `C4_8x`: `+$50,683.47`, `+13.57%/mo` (`LogG +1.5271`), `DD 57.29%`, `P30 0.992/1.000`, `DSR(666/676)=7.39%/7.32%`.
  - Top-5 net coin concentration in `C4_8x` = **`62.1%`** (`SOL $9,245 [18.2%]`, `ADA $8,202`, `AVAX $5,364`, `1000LUNC $4,350`, `DOT $4,333`).
- **1h gap ruin & breaker bypass (`mmr_alt = 0.010`, `measured`):** Using exact `r_ruin = -(1 - G·mmr) / (G·(1 - mmr))` and `r_bypass = -0.25 / G`:
  - `C4_8x` (`peakG=8.04×`): breaker bypassed at **`-3.11%`**, **total ruin at `-11.55%`**, `fc30_ruin = True`.
  - `C3_8x` (`peakG=6.89×`): breaker bypassed at **`-3.63%`**, **total ruin at `-13.65%`**, `fc30_ruin = True`.
  - `C1_8x` (`peakG=10.36×`, drifted `+29.5%` past `g_max=8.0`!): breaker bypassed at **`-2.41%`**, **ruin at `-8.74%`**, `breaker_trips=1`, `fc30_ruin = True`.
  - `C2_8x` (`peakG=9.82×`): breaker bypassed at **`-2.55%`**, **ruin at `-9.28%`**, `fc30_ruin = True`.
  - **All `8/8` `5×` and `8×` Phase 10 variants suffer `fc30_ruin = True` (`eq_after = $0.00`).**
- **`taker_2x` fails `+10%/mo` (`measured`):** `C3_8x` drops to **`+$22,241.58` (`+8.61%/mo`, `DD 64.54%`, `DSR666=2.25%`)**; `C4_8x` drops to **`+$24,903.02` (`+9.22%/mo`, `DD 60.51%`, `DSR666=2.67%`)**.

---

### `RT-P10-07` — `NON-BLOCKING`: `$100 alt5_pit_nosurv` Fails `P10-10PCT-100` & `Top-K=3` Hurts `C4` at `5×–8×`
- **`0/16` pass `P10-10PCT-100` (`measured`):** Best `1×` is `C4_1x` (`+$10.59`, `+0.71%/mo`, `$2/mo net -$17.74`, `ex-SOL -0.044`). Best `2×` is `C4_2x` (`+$19.00`, `+1.24%/mo`, `$2/mo net -$9.34`, `ex-SOL -0.114`). `C4_8x` yields `+$8.31` (`+0.56%/mo`, `DD 77.85%`, `P30 0.997/1.000`, `ex-SOL -0.668`, `$2/mo net -$20.03`).
- **`Top-K=3` Selection ablation (`$100 alt5_pit_nosurv`, `taker_1x`, `measured`):**
  - `C3_N4`: `1×` `+$7.19 (rej 519)` vs No-TopK `+$3.23 (rej 1207)` (`Δ=+$3.96`); `2×` `+$11.82 (rej 206)` vs `-$0.57 (rej 609)` (`Δ=+$12.39`); `5×` `+$8.77 (52)` vs `-$0.44 (194)` (`Δ=+$9.20`); `8×` `-$5.01 (38)` vs `-$21.42 (142)` (`Δ=+$16.41`).
  - `C4_M10b`: `1×` `+$10.59 (572)` vs No-TopK `+$6.79 (1235)` (`Δ=+$3.80`); `2×` `+$19.00 (245)` vs `+$11.68 (684)` (`Δ=+$7.32`); **`5×` `+$4.48 (SR +0.348)` vs No-TopK `+$10.94 (SR +0.443)` (`Δ=-$6.46`)**; **`8×` `+$8.31 (SR +0.531)` vs No-TopK `+$18.68 (SR +0.634)` (`Δ=-$10.37`)**.
  - **Root cause:** At `5×–8×`, notional per coin naturally clears Binance's `$5` `min_notional` floor (`sourced`: Binance USD-M Futures trading rules), so truncating 5 coins to 3 destroys diversification and raises variance.

---

### `RT-P10-08` — `NON-BLOCKING`: Incomplete Report Disclosures, Unit-Test Gaps & NT Replay Caveat
1. **`research/phase10/phase10_report.md` omits prereg-mandated disclosures** (`phase10_preregistration.md` Sec 4–5): missing `$1,000 top30_pit` results table, `ex-23-03` ablation, `P10-1X` / `P10-ORTHO-GAIN` gate summary table, `DSR(673)`, `psr_k1`, `-30%` 1h flash-crash table, NautilusTrader parity table, and Selection funding `median=+0.1250` / `IQR=0.1237` / `pos_frac=0.7521` (reporting only `mean=-0.0255` misleads readers into assuming broad funding compression instead of 3 squeeze outliers).
2. **`tests/test_phase10_carry_ortho.py` (`4/4` pass, `measured`) gaps:** Does not test future-perturbation causality on `C3`/`C4`, does not test `p_roll`, `window_h=168`, or `sigma_720` epoch isolation, and does not assert that **positive (long)** carry signals stay `1.0×` untouched under the short-squeeze veto.
3. **NautilusTrader `1.231.0` caveat:** Replays precomputed orders on flat OHLC bars with external spread/slip/funding ledgers (same caveat as `RT-P9-08`) and tested **only `C4`** (`C4_1x` and `C4_8x`), not any pure-code `C1–C3` variant.

---

### `RT-P10-09` — `INFO`: Independently Verified Passing Checks (`measured`)
- **Prereg SHA-256 lock:** `BAC1C972BB7C6979689BA7EC42B34DBEA9E18E2BA95AF0BB1E801623C4182982` (`PASS`).
- **Hard seal & Zero-OI:** `panel.ts_ms[-1] = 1702854000000 < 1702857600000`; `0` OI fields.
- **Timestamp & funding-settlement causality (NO leakage):** At `is_day_00` (`open_time=00:00Z`, `close_ts=01:00Z`), **`0` funding settlements** occur at `01:00Z` across all `10,343` Selection `top30` bars (settlements occur at `02/04/06/08/10/12/14/16/18/20/22/00Z`). On `day_00` bars, `p_fill[t]` matches **`open[t+1]` (`01:00Z`)** (`median 9.0 bps`, `mean 14.6 bps`) vs `open[t]` (`median 53.5 bps`, `mean 81.8 bps`), confirming `p_fill[t]` executes **after** bar `t` closes.
- **Epoch transitions:** `0` `contract_epoch` transitions while in `top30`/`alt5` during Selection (or 720h prior).
- **Accounting conservation:** Max `|conservation_err_usdt|` = **`2.219e-10`** (96 Selection runs) / **`7.931e-10`** (96 Pre-train runs).
- **`trials.parquet` & `DSR`:** `7,047` rows (`15` cols, `0` dup IDs), Phase 10 = `864` rows (`P10-6184..P10-7047`, `96` configs × `9` metrics, `K_nominal=666`, `K_audit_base=673`, `K_audit_grid=676`). Recomputed `var_sr_hourly = 1.249700758896e-04` (`diff = 0.000e+00`) and `DSR(666/673/676)` matches JSON to 4 decimal places (`C4_1x`: `4.8285%/4.7931%/4.7781%`; `C4_8x`: `7.3897%/7.3404%/7.3195%`; `C2_1x`: `0.0242%/0.0239%/0.0238%`).
- **Forensics vs Backtest parity:** Exact `$0.00` diff on price/funding/cost and exact trade/rejection counts across `C1–C4` (`$10k 1×` and `$100 2×`).
- **NautilusTrader `1.231.0` replay:** `C4_1x` custom `$+3,129.39` vs NT `$+3,129.17` (`0.007%`, fee `Δ=$0.0000`); `C4_8x` custom `$+50,683.47` vs NT `$+50,677.72` (`0.011%`, fee `Δ=-$0.0906`).
- **Scratch repro scripts:** `audit_p10.py`, `verify_p10_math.py`, `extra_p10.py` in `C:\Users\lgtm\.gemini\antigravity\brain\7883eabf-2b1f-441c-83ca-a1c8b71806c7\scratch\`.
