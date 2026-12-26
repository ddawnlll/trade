# Phase 4 Independent Verification Report (`Statistician`)

- **Verifier:** Statistician (independent; author of `run_phase4_portfolio.py` never verifies own work)
- **Verification Script:** [verify_phase4.py](file:///c:/Users/lgtm/Documents/trade/research/phase4/verify_phase4.py)
- **Rerun Command:** `$env:PYTHONDONTWRITEBYTECODE='1'; .venv\Scripts\python.exe research/phase4/verify_phase4.py`
- **Result:** **`26 PASS / 0 FAIL / 1 WARN`** (`measured`, elapsed `79.5s`, exit code `0`)
- **Pre-Phase-5 Honesty Status:** **`LOW_DSR_UNVALIDATED`** — **ALL active candidates (`P1–P5`) have `DSR(K_nominal=216) < 7%`** (far below `50%`). Do **NOT** unlock Final without explicit informed owner acknowledgment.

---

## 1. Summary Table of Verification Checks (`measured`)

| Check | Scope | Result | Key Evidence |
| --- | --- | :---: | --- |
| `1a` | `phase4_preregistration.md` SHA-256 lock | **PASS** | `ABFA05CBD9CB80F03EDE8E4FFFBF94B4A7FE408CBD64661236D963970EB30712` matches expected, `.sha256`, and JSON |
| `1b` | Plot-file prohibition (`research/phase4/`) | **PASS** | `0` plots (`.png/.jpg/.jpeg/.svg/.pdf/.html`) |
| `1c` | Static AST/regex audit (live keys/orders, OI, sealed slice) | **PASS** | `0` live/exchange/network imports, `0` OI patterns, `0` sealed-date code hits (`>=2023-12-18`), `assert_unsealed()` called |
| `1d` | Locked seeds | **PASS** | `SEED_P4_STRESS = 20260401`, `SEED_P4_MC_DD = 20260402` (`assumed` locked) |
| `2a` | `research/trials.parquet` total row count | **PASS** | Exact **`2,997`** data rows (`2,511` entering + **`486`** `phase4_portfolio`) |
| `2b` | Cumulative sanitized Selection `K_nominal` | **PASS** | Exact **`216`** (`63 + 36 + 18 + 45 + 54`); `486 = 54 × 9` metrics; `0` hidden/dropped runs |
| `2c` | Duplicate audit | **PASS** | `0` duplicate sanitized Selection keys, `0` duplicate `phase4_portfolio` `trial_id`s |
| `2d` | Sealed-slice ledger audit | **PASS** | `0` non-unsealed slices, `0` sealed/Gap-2 rows |
| `2e` | Track separation in `trials.parquet` | **PASS** | Only `top30_pit` & `alt5_pit_nosurv`; `0` legacy `alt5_pit` rows leaked into `phase4_portfolio` |
| `2f` | `486`-row JSON ↔ `trials.parquet` parity | **PASS** | `0` mismatches, `0` status mismatches, `max|diff| = 4.998e-07` (exact 6-dp CSV rounding) |
| `2g` | Conservation, leverage cap & fixed-cost monotonicity | **PASS** | `max_cons_err = 1.160e-10` USDT (`<= 1e-9`); `max_G_trade = 0.999999991415` (`<= 1.0 + 1e-12`); `max_G_hourly = 1.0911` (MTM drift); `0` fixed-cost monotonicity fails (`$0 > $2 > $5 > $10 > $20/mo`) across `54 + 18 + 1` sims |
| `2h` | `P0_no_trade` null baseline | **PASS** | All `12` `P0` rows (primary + legacy) exact zero (`Net=$0.00`, `DD=0.00%`, `trades=0`) |
| `3a` | Raw panel seal & inherited fixes | **PASS** | `max(open_time_ms) = 1702854000000 < 1702857600000`; `2022-03` `top30=30`, `alt5_nosurv=5`; `Pre=15,527h`, `Sel=10,343h`; `corrupt_pbar=0` |
| `3b` | `P2` Pre-training calibration (`0.08..0.20`, 7/7 replay) | **PASS** | `σ_target* = 0.20` (`Pre LogG = +0.2220`, `P(DD>=30%) = 3.47% < 5%`, `fallback = False`), strictly zero Selection peek; **`max|diff| = 0.000e+00`** |
| `3c` | `P1–P5` (`10k 1x`) + `P2` (`$100 alt5_pit_nosurv`) replay | **PASS** | **`max|diff| = 0.000e+00`**; `$100` `P2` `alt5_pit_nosurv`: `Net = +$14.68`, `rej = 887` (`Decimal` `ROUND_FLOOR`) |
| `3d` | Paired `168h` block-bootstrap `P2 - P1` | **PASS** | `P(ΔLogG>0) = 85.6%`, `P(ΔNSR>0) = 56.3%`, **`max|diff| = 0.000e+00`** |
| `4a` | Independent `var_sr_hourly` (`K=216`) | **PASS** | `9.542695e-05` (`|diff_exact| = 0.00e+00`; `csv_6dp = 9.542695e-05`) |
| `4b` | Independent hurdle `SR_0_ann` | **PASS** | `K=216 → +2.5514`, `K=223 → +2.5609` (`0.00e+00` diff) |
| `4c` | Independent zero-import Bailey & López de Prado (2014) DSR/PSR | **PASS** | `P1–P5`, `K ∈ {1, 5, 6, 8, 9, 10, 216, 223}`: **`max|diff| = 0.000e+00`** |
| `4d` | Mandatory honesty tag enforcement | **PASS** | All `P1–P5` have `DSR(216) < 0.50` (`1.07%–6.54%`) and are tagged `LOW_DSR_UNVALIDATED` in JSON, `trials.parquet`, and report |
| `5a` | **Stress 1:** `2×` / `3×` / break-even `m*` | **PASS** | `max|LogG(m*)| = 1.341e-04` across `P1–P5` (`P1 m*=2.554×`, `P2 m*=2.743×`); `P2` `2×/3×` exact replay |
| `5b` | **Stress 2:** `+1h` fill latency (`P1`, `P3`) | **PASS** | **`max|diff| = 0.000e+00`**; `P3` near-zero `ΔLogG = +0.0000` verified as genuine distinct path (`MaxDD 13.62% → 14.53%`) |
| `5c` | **Stress 3:** `-30%` 1h flash crash + external `25%` daily-loss breaker | **PASS** | Independent `DailyLossBreaker(0.25)` unit test (`0.95×` long × `-30%` → `-28.5%`) fires at `h1`, stays frozen `h2–h23`, resets `00:00Z`; `P1`/`P2` peak-long `t*` crash replay **`max|diff| = 0.000e+00`** |
| `5d` | **Stress 4:** Correlation → `1.0` (`Σ_t^{(ρ=1)}` + `10,000`-path tail-shock MC) | **PASS** | `ρ=1` matrix check exact; `n_tail = 498/10,343 (4.81%)`; **`P1 = 2.04% < 5%` vs `P2 = 23.65% >> 5%`**; worst 24h drop of `rr_tail` is `-6.33%` (`P1`) / `-10.59%` (`P2`), explaining `0.00%` daily-breaker trips; **`max|diff| = 0.000e+00`** |
| `5e` | **Stress 5:** Exchange downtime (`6h`/`24h` at `t_vol` + worst `24h`) | **PASS** | `t_vol = 2022-11-10T13:00:00+00:00` (`σ_EW(24) = 3.24%`/h); `P1`/`P2` `6h`/`24h` replay **`max|diff| = 0.000e+00`** |
| `6a` | Track 5 Smallest Viable Account & sweep parity | **PASS** | `0` arithmetic errors on `E_fixed = 12×mo/0.05` & `Combined = max(...)`; `sweep($10k)` = `P1(10k)` & `sweep($100ns)` = `P1(100ns)` (`0.000e+00` diff) |
| **`6b`** | **Governance Check:** Prereg Sec 5.3 lead-selection clause | **WARN** | `run_phase4_portfolio.py` selected `P2_e6_volcal_pretrain` using `P(ΔLogG>0) = 85.6% >= 50%` **without** checking Sec 5.3's literal `"AND lower or matched risk"` clause (`P2` has strictly **higher** risk on every metric — see Sec 2 below). |

---

## 2. Key Quantitative Findings & Phase 5 Governance Warning (`WARN 6b`)

1. **Prereg Sec 5.3 Literal Lead-Selection Clause (`P1_e6_base` vs `P2_e6_volcal_pretrain`):**
   - Pass Gate (`c1–c5`) accurately passes `P1_e6_base`, `P2_e6_volcal_pretrain`, and `P3_e6_e9b_blend`, and fails `P4_e6_e1b_blend` and `P5_e6_e9_blend` (both fail `taker_2x LogG > 0`).
   - However, under Prereg Sec 5.3's exact prose (*"if no blend `P2`–`P5` beats `P1_e6_base` with paired `P(ΔLogG > 0) >= 0.50` AND lower or matched risk, retain simpler `P1_e6_base`!"*), `P2` has **strictly higher risk** than `P1` on every measure (`measured`):
     - `MaxDD`: **`15.43%`** vs `10.04%` (`+5.39 pp`)
     - Baseline `P(DD>=30%, 12m)`: **`3.15%`** vs `0.05%` (`63×` higher)
     - **`ρ=1.0` tail-shock `P(DD>=30%, 12m)`:** **`23.65% >> 5%`** vs **`2.04% < 5%`** (`11.6×` higher!)
     - Flash crash (`-30%` 1h at peak long `t*`): **`-11.63%`** (post-shock DD `24.84%`, `159.5d` recovery) vs **`-5.52%`** (post-shock DD `12.12%`, `7.0d` recovery)
     - Worst rolling `24h` downtime loss: **`-6.66%`** vs **`-4.02%`**
     - `ΔNSR(P2 - P1)`: only `+0.0136` (`95% CI [-0.1763, +0.2004]`, `P(ΔNSR>0) = 56.3%`)
   - **Recommendation for Phase 5:** Present **both** `P1_e6_base` (conservative risk-matched lead under literal Sec 5.3) and `P2_e6_volcal_pretrain` (higher-return, higher-tail-risk Pre-training-calibrated variant), **both explicitly marked `LOW_DSR_UNVALIDATED`**.

2. **Multiple-Testing Honesty (`measured`, `K_nominal = 216`, `K_w_grid = 223`):**
   - Selection sample has **`10,343` nominal hours (`1.181 yr`, `61.6` independent `168h` blocks)**; with `var_sr_hourly = 9.542695e-05`, the annual Sharpe hurdle is **`+2.5514` (`K=216`)** / **`+2.5609` (`K=223`)**.
   - Lead candidates remain far below `50%` confidence: `P2`: `DSR(216) = 6.54%`, `DSR(223) = 6.41%`, `PSR(1) = 90.06%`; `P1`: `DSR(216) = 6.36%`, `DSR(223) = 6.23%`, `PSR(1) = 89.79%`.
   - Note: `P4`/`P5` fail `2×` cost stress; `P5` cuts `E9`'s weekday spread from `32.9×` to `2.62×` (`ΔNSR = 0.855`, `measured`).

3. **Small-Account Practicality (`measured` + `assumed` VPS tiers):**
   - `$100` `alt5_pit_nosurv` (`taker_1x`, `$0/mo` local): `P1 +$9.41` (`NSR +1.00`, `DD 6.74%`, `1,448` rej); `P2 +$14.68` (`NSR +0.77`, `DD 18.00%`, `887` rej). Any paid VPS (`≥ $2/mo`) turns `$100` net negative (`-$18.93` `P1`, `-$13.66` `P2`).
   - `$1,000` `top30_pit` (`taker_1x`, `$0/mo`): `P1 +$204.41` (`NSR +1.43`, `4,635` rej); `P2 +$314.26` (`NSR +1.22`, `2,530` rej). `$20/mo` VPS pushes `P1` negative (`-$78.96`).
   - Combined practical minimum (`≤ 5%/yr` infra, `≤ 1.0×` gross, `top30_pit`): `P1` = `$958 / $958 / $1,200 / $2,400 / $4,800`; `P2` = `$525 / $525 / $1,200 / $2,400 / $4,800` at `$0/$2/$5/$10/$20/mo`.

4. **Benign Runtime Note:** Two NumPy `RuntimeWarning` messages (`nanvar`/`nanmean` on all-NaN warmup slice rows) occurred during `verify_phase4.py` checks `3a`/`5d`; zero effect on results.
