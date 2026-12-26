# Phase 4 Independent Red Team Review (Strict Isolation)

- **Reviewer Role:** Independent Red Teamer
- **Review Date (UTC):** `2026-12-25` (`measured`)
- **Isolation Verified:** Read **ONLY** Phase 4 code/artifacts, `docs/RED_TEAM.md`, `research/trials.parquet`, and `research/pipeline/{costs,execution}.py` (+ direct read-only unsealed panel checks `< 2023-12-18 00:00Z`). **Zero** reads of `research/round1/*` or `docs/DECISIONS.md`.
- **Prereg SHA-256 Verified:** `ABFA05CBD9CB80F03EDE8E4FFFBF94B4A7FE408CBD64661236D963970EB30712` (`PASS`, exact match to [phase4_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.sha256), `measured`)
- **Sealed-Slice Compliance:** **`PASS`** — `0` rows `>= 1702857600000` (`2023-12-18 00:00:00 UTC`); `max(panel.ts_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`); `sel_end_idx = 2023-12-16T22:00:00+00:00` (`measured`).
- **Ledger Integrity ([trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)):** **`PASS`** — `2,997` data rows (`2,511 + 486`), `0` duplicate `trial_id`s, `216` sanitized Selection configs (`measured`).
- **Findings Summary:** **`0 BLOCKING`** / **`7 NON-BLOCKING`** (`RT-P4-01`–`RT-P4-07`)
- **Phase 4 Close Verdict:** **`PASS`** *(conditional on keeping `LOW_DSR_UNVALIDATED` prominent, NOT over-claiming significance, and recommending **`P1_e6_base`** over `P2_e6_volcal_pretrain` as the safer freeze candidate if the owner chooses to inspect Final)*

---

## 1. Executive Checks Requested

| Check | Verdict | Key Quantitative Evidence (`measured` unless labeled) |
| --- | :---: | --- |
| **1. Risk-target honesty (`P1` vs `P2`)** | **Use `P1` over `P2`** | `P2` (`σ*=0.20`) breaches the `<5%` 12m DD-30% cap by **`4.7×`** under `ρ=1.0` tail shocks (**`23.65%` Sel / `23.75%` Pre**), hits the upper grid edge, passively drifts to **`1.0901×`**, and adds noise-level Sharpe (`ΔNSR = +0.0136`, `P=56.3%`, `DSR(216)=6.54% vs 6.36%`). **`P1_e6_base` (`σ=0.12`)** stays `<5%` (`2.04%` Sel / `1.35%` Pre), **but** breaches under compounded `2× costs + ρ=1` (`7.50%`) or `1.5×` shocks (`15.15%`). |
| **2. Stress-test realism (all `5`)** | **Valid w/ caveats** | Cost `2×`/`3×` exact (`2.0000×`/`3.0000×` unit ratio; `2.0014×` avg RT bps). `+1h` delay is **not a bug** — shifts off noisy `00:00Z` open (`81.9%` of diff, also `+0.0125` LogG on Pre-training). Flash crash at `argmax G_long` misses worse `argmax G_net` (`P1 -10.82%`, `P2 -17.98%`). `25%` breaker didn't fire due to short offsets + `<0.70×` longs. `6h` downtime at `t_vol` skips `0` rebalances. |
| **3. `DSR` & `LOW_DSR_UNVALIDATED`** | **Honest — Caution** | `DSR(216) = 6.36%` (`P1`) / `6.54%` (`P2`); `DSR(223) = 6.23% / 6.41%`; even stripping `E4` & restricting `var_sr` to `10k taker_1x` gives **`11.58% / 11.87%`**. `PSR(1) = 89.79% / 90.06%` (`<95%`). Selection does **NOT** statistically justify unlocking Final. |
| **4. Account feasibility (`100` / `1k` / `10k`)** | **Unviable at `$100`** | `$100` `alt5_pit_nosurv` **loses money across ALL paid VPS tiers** (`$2–$20/mo`): `P1 -$18.93` to `-$273.96`; `P2 -$13.66` to `-$268.69` (`assumed` VPS). Bug in `SVA` uses `$100` truncated trades for `alt5_pit_nosurv` (`E_rebal` understated `2.6×`: `$95` vs true `$246`). `P1` `top30_pit` at `$1,000` still rejects **`39.9%`** of orders; VPS tiers (`$5/$10/$20/mo`) bind at `$1,200/$2,400/$4,800`. |
| **5. Sealed-slice compliance** | **`PASS`** | Direct array check: `panel.ts_ms >= 1702857600000` count = **`0`**. |

---

## 2. Detailed Red Team Findings (`RT-P4-01`–`RT-P4-07`)

### `RT-P4-01` — **NON-BLOCKING** | Risk-Target Honesty: `P2` (`σ*=0.20`) Breaches `<5%` DD-30% Under `ρ=1.0` Tail Shocks (`23.65%` Sel / `23.75%` Pre)
- **Target:** [phase4_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_report.md), [phase4_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_results.json) (`lead_selection`, `p2_pretrain_calibration`)
- **Evidence (`measured`):**
  1. `run_phase4_portfolio.py` followed the locked prereg literally (baseline `P(DD>=30%) < 5%`), selecting `σ*=0.20` (`3.47%` Pre, `3.15%` Sel) at the **upper edge** of `{0.08..0.20}`.
  2. Under `ρ=1.0` synchronized tail shocks (`|z_mkt|>2.0`), `P2` breaches the `5%` cap **even on Pre-training itself**: **`23.75%`** (`p95 DD=40.0%`, 4,000 paths) and **`23.65%`** on Selection (`p95 DD=40.1%`, 10,000 paths) — **`4.7×` over limit**.
  3. **`P1_e6_base` (`σ=0.12`)** stays under `5%` on both slices: **`1.35%`** Pre (`p95 DD=25.7%`) and **`2.04%`** Sel (`p95 DD=26.8%`).
  4. `P2` buys **noise-level** risk-adjusted upside: `ΔNSR = +0.0136` (`95% CI [-0.1763, +0.2004]`, `P(ΔNSR>0)=56.3%`), `DSR(216) = 6.54% vs 6.36%` (`+0.18 pp`), passively breaches `1.0×` gross up to **`1.0901×`** (vs `P1 1.0266×`), and **loses to `P1`** on both `$100` (`NSR +0.77 vs +1.00`, `DD 18.00% vs 6.74%`) and `$10k` `alt5_pit_nosurv` (`NSR +0.527 vs +0.542`, `DD 27.98% vs 17.64%`).
  5. **Even `P1` is not immune to compounded tail stress (`measured`, 4,000 paths):**
     - `P1` `2× costs + ρ=1 |z|>2.0`: **`P(DD>=30%) = 7.50%`**, `p95 DD = 31.8%` (`P2`: **`42.08%`**, `p95 DD = 45.9%`).
     - `P1` `ρ=1 |z|>2.0 × 1.5 shock`: **`15.15%`**, `p95 DD = 35.9%` (`P2`: **`60.88%`**, `p95 DD = 52.4%`).
     - `P1` `ρ=1 |z|>1.5`: **`2.15%`**; `ρ=1 ALL bars`: **`1.00%`** (`P2`: `23.12%` / `13.73%`).
- **Required Mitigation:** In Phase 5, **freeze `P1_e6_base` (`σ=0.12`), NOT `P2` (`σ*=0.20`)**, and disclose `P2`'s `23.65%` tail breach prominently in the executive summary.

### `RT-P4-02` — **NON-BLOCKING** | Stress 3 Flash Crash Uses `argmax G_long`, Missing Worse `argmax G_net`; `25%` Breaker Is Not a Drawdown Limiter
- **Target:** [run_phase4_portfolio.py](file:///c:/Users/lgtm/Documents/trade/research/phase4/run_phase4_portfolio.py#L2118-L2142) (`crash_stress`)
- **Evidence (`measured`):**
  1. Simultaneous `-30%` shock applies cleanly to **all** active coins (`crash_active=True`, `×0.70` permanent level shift). Breaker didn't fire because offsetting shorts reduced `G_net` well below `0.833×`:
     - `P1` at `argmax G_long` (`2023-10-17T03:00Z`): `G_long=0.577`, `G_short=0.395`, `G_net=+0.182` → `-0.30×0.182 = -5.46%` (sim `-5.52%`). Even unhedged longs only (`-17.31%`) stay `<25%`.
     - `P2` at `argmax G_long` (`2023-05-30T12:00Z`): `G_long=0.697`, `G_short=0.308`, `G_net=+0.389` → `-0.30×0.389 = -11.67%` (sim `-11.63%`). Unhedged longs only (`-20.91%`) stay `<25%`.
  2. **Worst-case counterexample (`argmax G_net`, `2023-10-24T00:00Z`):**
     - `P1`: `G_net=+0.364` → sim **`-10.82%`** (`2.0×` worse than `-5.52%`), `DD=12.80%`, final net **`+$654.20`** (vs `+$1,258.10`).
     - `P2`: `G_net=+0.604` → sim **`-17.98%`** (`1.55×` worse than `-11.63%`), `DD=21.18%`, final net **`+$865.98`** (vs `+$1,709.99`).
     - Symmetric `+30%` short squeeze at `argmin G_net` (`2023-08-15T01:00Z`): `P1 -10.80%`, `P2 -18.30%`.
  3. **Why `Tail Breaker Rate = 0.00%` across `10,000` `ρ=1.0` MC paths:** Worst single UTC day in `rr_tail` is only **`-5.40%` (`P1`)** and **`-9.09%` (`P2`)** (`-7.81%` / `-13.07%` even at `1.5×` shock scale). The `25%` daily breaker protects against catastrophic intraday crashes, **not** multi-week `30%–40%` drawdowns.
- **Required Mitigation:** Disclose `argmax G_net` crash losses alongside `argmax G_long` in Phase 5 risk documentation.

### `RT-P4-03` — **NON-BLOCKING** | Stress 2 (`+1h` Delay) Improves Performance on Both Selection and Pre-training (`00:00Z` Open Reversal)
- **Target:** [run_phase4_portfolio.py](file:///c:/Users/lgtm/Documents/trade/research/phase4/run_phase4_portfolio.py#L848-L863) (`delay_1h`)
- **Evidence (`measured`):**
  1. Verified clean execution mechanics (no bug, no look-ahead): `pending_order` executes at `t+1` `p_fill`; `P1` pays `+$10.00` more tx (`$1,257.04 vs $1,247.04`), `Turn=39.14 vs 39.13`.
  2. **Decomposition of `P1` `rr_d1 - rr_base` (`+164.5 bps` sum on Selection, `+$198.10`, `ΔLogG=+0.0139`, `ΔNSR=+0.0975`):**
     - `UTC 00:00`: **`+1,135.2 bps`** (`mean=+2.634 bps/d`)
     - `UTC 01:00`: **`-1,000.5 bps`** (`mean=-2.321 bps/d`)
     - Net `00Z+01Z` = **`+134.7 bps` (`81.9%` of total gain)**; `02–23Z` = `+29.8 bps`.
     - `top30_pit` mean `|r_1h|` peaks at **`UTC 00:00 = 79.92 bps`** (vs `73.72` at `01:00Z`, `63.30` at `02:00Z`, `61.25` at `08:00Z`).
  3. **Out-of-sample replication on Pre-training (`P1`):** Base `+$2,701.31` (`LogG=+0.1349`, `NSR=+1.1356`) → `+1h` **`+$2,986.45` (`LogG=+0.1474`, `NSR=+1.2331`, `ΔLogG=+0.0125`, `ΔNSR=+0.0975`)**.
- **Required Mitigation:** Do **NOT** post-hoc tune live rebalance hour to `01:00Z`. Note in Phase 5 that `+1h` delay did not act as an adverse execution stress; rely on `taker_2x`/`3x` (`m* = 2.554×` `P1`, `2.743×` `P2`) as the binding execution penalty.

### `RT-P4-04` — **NON-BLOCKING** | Track 5 `SVA` Circularity on `alt5_pit_nosurv` (Uses Truncated `$100` Trades)
- **Target:** [run_phase4_portfolio.py](file:///c:/Users/lgtm/Documents/trade/research/phase4/run_phase4_portfolio.py#L1423-L1431) (`compute_smallest_viable_matrix`)
- **Evidence (`measured`):**
  1. `alt5_pit_nosurv` tiers feed from a **`$100` simulation**, where `min_notional ≈ $5` rejects **`68.7%` (`P1`: `1,448/2,108`)** and **`48.2%` (`P2`: `887/1,842`)** of orders.
  2. Dropping small trades truncates `abs_dw_q50` upward (`P1`: `5.28%` vs unconstrained `$10k` **`2.05%`**; `P2`: `6.02%` vs **`4.01%`**) and suppresses `g_avg` (`P1`: `0.1122` vs **`0.2235`**; `P2`: `0.2716` vs **`0.3718`**).
  3. **Corrected unconstrained `alt5_pit_nosurv` tiers (`P1`):** `E_rebal(med) = $246` (reported `$95`, **`2.6×` understated**), `E_order_fit(80%) = $189` (reported `$377`), `Combined $0/mo = $246` (reported `$377`). For `P2`: `E_rebal(med) = $126` (reported `$84`), `E_order_fit(80%) = $114` (reported `$156`).
  4. **Bottom line unchanged:** **`$100` `alt5_pit_nosurv` loses money under EVERY paid VPS tier (`assumed`)** — `P1`: `-$18.93` (`$2/mo`), `-$61.43` (`$5/mo`), `-$132.27` (`$10/mo`), `-$273.96` (`$20/mo`); `P2`: `-$13.66` to `-$268.69`. Even at **`$10k`**, `alt5_pit_nosurv` earns half the Sharpe (`P1 +$752.39, NSR +0.542, DD 17.64%`). On `top30_pit`, `P1` at `$1,000` still rejects **`39.9%`** of orders (`4,635/11,625`), and `$5/$10/$20/mo` VPS tiers dominate at `$1,200/$2,400/$4,800`.
- **Required Mitigation:** Recompute `alt5_pit_nosurv` `SVA` tiers from unconstrained `$10k` sizing in Phase 5 live spec (and fix `BTCUSDT` live-`exchangeInfo` caveat: `E_order_fit(100%) = $4,695` `P1` `top30_pit`).

### `RT-P4-05` — **NON-BLOCKING** | `DSR < 50%` Across Every Plausible `K` & Variance Choice; Phase 3 Returns Omitted from `K_eff`
- **Target:** [run_phase4_portfolio.py](file:///c:/Users/lgtm/Documents/trade/research/phase4/run_phase4_portfolio.py#L2215-L2275), [phase4_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_report.md)
- **Evidence (`measured`):**
  1. Verified exact `DSR` formula and `trials.parquet` (`2,997` rows, `K_nominal=216`, `var_sr_hourly=9.5427e-05`, `SR_0_ann=+2.5514`): `P1 DSR(216)=6.36%`, `P2 DSR(216)=6.54%`, `DSR(223)=6.23% / 6.41%`.
  2. **Variance sensitivity (checking `RT-P2-08` `E4` inflation):**
     - `var_sr_hourly` excl. `E4` (`8.545e-05`): `P1 8.45%`, `P2 8.68%`.
     - `var_sr_hourly` `10k taker_1x` excl. `E4` (`7.426e-05`): `P1 11.58%`, `P2 11.87%`.
     - `K=72` (`10k taker_1x` var): `P1 27.32%`, `P2 27.82%`.
     - `K=9` (entering Phase 3 `K_eff_all=8.44`): `P1 39.99%`, `P2 40.57%`.
     - `K=1` (`PSR`): `P1 89.79%`, `P2 90.06%` (`<95%` even with zero multiple testing; `ekurt=33.1–35.4`, `61.6` independent `168h` blocks).
  3. Phase 3 ML hourly returns were not persisted to disk, so reported `K_eff_p2_p4_all = 4.53` undercounts Phase 3 (disclosed transparently in report).
- **Required Mitigation:** Maintain `LOW_DSR_UNVALIDATED` status verbatim into Phase 5. Explicitly warn the owner that **Selection provides insufficient statistical evidence to unlock Final** without informed owner sign-off accepting a `~6%–12%` deflated Sharpe probability (and `~90%` unadjusted `PSR`).

### `RT-P4-06` — **NON-BLOCKING** | Stress 5 `6h` Downtime at `t_vol` Crosses `0` Rebalances
- **Target:** [run_phase4_portfolio.py](file:///c:/Users/lgtm/Documents/trade/research/phase4/run_phase4_portfolio.py#L2055-L2195)
- **Evidence (`measured`):** `t_vol = 2022-11-10T13:00:00Z` has `sum(is_day_00[t_vol:t_vol+6]) = 0` (`1` in `24h`). Hence `t_vol 6h End Net` equals baseline **to the penny** (`P1 +$1,971.55`, `P2 +$3,298.25`, `P3 +$1,654.60`, `P4 +$639.67`, `P5 +$1,052.43`).
- **Required Mitigation:** Cite `worst_24h` (`2022-11-07T21:00Z`, FTX collapse onset: `P1 -4.02%`, `P2 -6.66%`) as the primary downtime stress anchor.

### `RT-P4-07` — **NON-BLOCKING** | Exact `2×` Cost Ratio, Negative `rounding_drag_usdt` (`RT-P2-08`) & `P5` Weekday `ΔNSR`
- **Evidence (`measured`):**
  1. `_cost_components_mult` returns exact `[2.0, 2.0, 2.0, 2.0]` (`2×`) and `[3.0, 3.0, 3.0, 3.0]` (`3×`) ratios; `P1` `avg_cost_bps_rt` ratio `2.0014×` reflects slight trade-composition shift (`tx2/tx1 = 1.892×` because compounded equity drops `$11,972 → $10,684`).
  2. Inherited `RT-P2-08` stale `w_ideal_exec` negative `rounding_drag_usdt` persists (`P1 -$95.84`, `P2 -$220.07` at `$10k`; `-$273.56` at `$25k`). Cash conservation remains exact (`max_err = 9.98e-11 USDT`).
  3. `P5` reduces standalone `E9`'s `32.9×` dollar spread to `2.62×` (`Mon +$1,052.43` vs `Fri +$2,755.56`), **but `ΔNSR` increases** from `0.74` (`E9`) to **`0.855` (`Mon +0.685` vs `Fri +1.540`)** — and `P5` fails `2×` costs (`-$42.11`).

---

## 3. Verification Re-Run Evidence

- Audit scripts persisted in scratch:
  - [rt_p4_audit.py](file:///C:/Users/lgtm/.gemini/antigravity/brain/867040d1-004d-459c-85a8-bb0624726e7d/scratch/rt_p4_audit.py) (`trials.parquet`, `DSR` sensitivity, `SVA`, JSON cross-check) — exit `0`.
  - [rt_p4_deep_tests.py](file:///C:/Users/lgtm/.gemini/antigravity/brain/867040d1-004d-459c-85a8-bb0624726e7d/scratch/rt_p4_deep_tests.py) (seal, `argmax G_net`, stricter tail MC, Pre-training `P2` tail MC, `+1h` UTC-hour decomposition, `alt5` circularity, `t_vol` rebalance count) — exit `0`.
- **Phase 4 Close Verdict:** **`PASS`** (`0 BLOCKING` / `7 NON-BLOCKING`). **Mandatory handoff notes for Phase 5:** (1) Recommend **`P1_e6_base` (`σ=0.12`)**, NOT `P2` (`σ*=0.20`), if any candidate is frozen; (2) Keep **`LOW_DSR_UNVALIDATED` (`DSR(216) = 6.36% / 6.54%`)** front-and-center — Selection does NOT statistically validate unlocking the sealed Final slice.
