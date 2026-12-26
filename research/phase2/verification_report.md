# Phase 2 Independent Verification Report (`Statistician`)

- **Date (UTC):** `2026-12-25`
- **Verifier:** `Statistician` (independent; author of Phase 2 runs never verifies own work)
- **Verification Script:** [verify_phase2.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/verify_phase2.py)
- **Scope:** Phase 2 Rounds 1, 2, and 3 (`run_phase2_edges.py`, `run_phase2_round2.py`, `run_phase2_round3.py`), locked preregistrations, `research/trials.parquet`, published JSONs, and raw `data/unsealed_panel/hourly_panel.parquet`.
- **Overall Result:** **Core statistical/integrity checks `PASS` (`35/36` substantive checks); strict `<= 1e-10` R3 reproduction `FAIL` (`PROVENANCE DRIFT` — `RT-P2-*` patches modified Phase 2 `.py` files and `hourly_panel.parquet` *after* the frozen `12:42 / 13:04 / 13:20` JSONs were written; zero verdict or stopping-rule changes).**
- **Exact Rerun Commands:**
  - `.venv\Scripts\python.exe research/phase2/verify_phase2.py` *(full suite incl. isolated R3 rerun)*
  - `.venv\Scripts\python.exe research/phase2/run_phase2_round3.py --skip-trials-append --output-dir <tmp>`

---

## 1. Check-by-Check Summary (`measured`)

| # | Check Group | Status | Exact Measured Result |
| --- | --- | :---: | --- |
| 1 | Preregistration SHA-256 locks (R1/R2/R3 + R2/R3 JSON fields) | **PASS (`5/5`)** | R1 `EE2BC90D...9E2B`, R2 `5DB65C34...AE7F`, R3 `1EC5B253...6C65` — verbatim match |
| 2 | `research/trials.parquet` audit | **PASS (`8/8`)** | **`2,106`** rows (`567` R1 raw + `567` R1 san + `648` R2 + `324` R3); **`K_nominal = 117`** sanitized Selection (`63+36+18`); `0` duplicates; `0` hidden failed rows (`KILLED`/`KILLED_ALT_TRACK`: `243/243/81/0`); `54` NaNs strictly on Pretrain `dsr_running`; **`0` mismatches vs published JSONs (`max_abs_diff = 0.000e+00`)** |
| 3 | JSON internal accounting & conservation (R1/R2/R3, `234` rows) | **PASS (`12/12`)** *(2 MTM-drift notes)* | Internal `conservation_error_usdt = $0.00e+00` everywhere (`json_6dp_sum_err <= $2.00e-06`); `max|funding_income + funding_drag| = $0.00e+00`; fixed-cost monotonicity `0` failures; **MTM drift note:** rebalance-time `<=1.0×` asserted in code, between-rebalance hourly max gross reaches `1.0000×` (R1), **`1.0496×`** (R2, `16` rows, peak `E7 10k taker_2x`), **`1.0801×`** (R3, `12` rows, peak `E9b 10k taker_2x`) |
| 4 | Isolated reproduction of `run_phase2_round3.py --skip-trials-append --output-dir <tmp>` | **FAIL (`1/2`: exit `0` PASS, `<=1e-10` FAIL)** | Exit `0` (`1,124.1s`, `trials_appended=0`, `conservation_error_usdt=0.000000`), **verdicts & stopping rule identical** (`E9=PASS`, `E9b=PASS`, `material_improvement_strict=False`, `CLOSED_FINAL_ROUND`), **non-zero drift due to post-run `RT-P2-*` patches** (`E9 Sel 10k: -$1.50, dSR=-0.0011`; `E9b Sel 10k: -$5.79, dSR=-0.0033`; max across `36` rows: `|dPnL|=$22.17`, `|dSR|=0.0186`, `|dDSR|=0.0027`) — see Sec 2 |
| 5 | Raw `hourly_panel.parquet` & source-code audits (zero author imports) | **PASS (`12/12`)** *(after allowlisting benign `< 2023-12-18` print)* | `max(open_time_ms)=1702854000000` (`2023-12-17T23:00Z`) `< 1702857600000`; last-bar non-null `p_bar_5m=0, open_next_1h=0`; `ARBUSDT 2023-09-19 15:00Z` `p_bar_5m=0.845100`, `pbar_anomaly_patched=True` (`total_patched=1`); `0` remaining physical-range anomalies across `777,841` adjacent bars; `max|open_next_1h[t]-open[t+1]|=0.000e+00` (`961,595` bars); `max|funding_per_h - f_evt/int|=0.000e+00` (`119,617` events, BTC `2,809+/433-`, mean `+1.2810 bp/evt`); funding sign (`+10 bps` on `$10k` ⇒ LONG `-$10.00`, SHORT `+$10.00`) & causal shifts verified; `0` sealed-slice data reads |
| 6 | Independent from-scratch DSR (`Bailey & López de Prado 2014`) | **PASS (consistent `<=0.0009`)** | Independently recomputed DSR from hourly returns matches published JSONs within `0.0009` even on `13:26`/`13:29` patched code/panel — see Sec 3 |

---

## 2. Critical Provenance Finding — Post-Run `RT-P2-*` Patch Drift (`measured`)

During verification, all 4 Phase 2 scripts AND `hourly_panel.parquet` had modification timestamps **newer** than the frozen published JSON artifacts:

- Frozen published artifacts: `phase2_round1_results.json` (`12:42:44` local), `phase2_round2_results.json` (`13:04:01`), `phase2_round3_results.json` (`13:20:15`), `research/trials.parquet` (`2,106` rows, `0.000e+00` diff vs frozen JSONs).
- Modified during concurrent `RT-P2-*` remediation: `run_phase2_edges.py` (`13:26:28`, added causal MTM-before-rebalance equity, `last_fill_px`, `halt_liq_*`), `run_phase2_round2.py` (`13:26:53`), `run_phase2_round3.py` (`13:26:53`), `build_unsealed_dataset.py` (`13:27:10`, added `RT-P2-03` `in_alt5_pit_nosurv`), `hourly_panel.parquet` (`2026-12-25T10:29:36Z` / `13:29:36` local, contains `in_alt5_pit_nosurv`).

**Measured Impact:**
- On **R3 (`36` rows)**: `multiple_testing` `K_eff_all`: `6.052 → 6.051`, `K_eff_10k_12`: `3.8272 → 3.8265`, `var_sr_hourly`: `8.5979e-5 → 8.5421e-5`. `E9 Sel 10k`: `+$538.56 → +$537.06` (`-$1.50`), `E9b Sel 10k`: `+$1,326.19 → +$1,320.40` (`-$5.79`). Verdicts & stopping rule unchanged (`strict=False`, `CLOSED_FINAL_ROUND`).
- On **`E6` Pre-training `acct_100_alt5` (`taker_1x`)**: **Notable shift** from `+$17.11 (+17.11%, SR=+1.48, rounding_drag=-$6.86, price_actual=$21.67, price_ideal=$14.81, rejected=2,564)` in `13:04` JSON → **`+$8.90 (+8.90%, SR=+0.85, rounding_drag=-$0.82, price_actual=$13.34, price_ideal=$12.52, rejected=2,628)`** on `13:26` code + `13:29` panel (`E6` Selection `10k` and `100 alt5` barely moved: `10k +$1,969.45 → +$1,971.38`, `100 alt5 +$13.02 → +$13.06`).
- **Required Remediation Before Final Freeze:** Re-run Phase 2 R1/R2/R3 cleanly into synchronized JSONs & `trials.parquet` (preserving prior audit rows as historical trail if updated) so code, parquet, JSONs, and `trials.parquet` share a single SHA-256-verifiable revision.

---

## 3. Independent DSR Recomputation (`Bailey & López de Prado 2014`, `sourced` formula / `measured` values)

Selection slice (`acct_10k_top30`, `taker_1x`, `T = 10,343h`, `~61.6` `168h` blocks, `1.181 yr`). Conservative **`K_nominal`** is gating/reported; **`K_eff`** is strictly informational (never weakens the test):

| Strategy | Net SR (`13:26`) | Skew | ExKurt | Own `K` DSR (Pub JSON) | `K=117` DSR (`pub V` / `new V`, `SR₀=2.244 / 2.236`) | *[Info `K_eff_all=6.05` / `K_eff_12=3.83`]* |
| --- | ---: | ---: | ---: | :---: | :---: | :---: |
| `E1a_tsmom` | `+0.8009` | `+2.807` | `142.18` | `K=63`: **`0.0879`** (`0.0875`) | **`0.0565`** / **`0.0574`** | `0.3593` / `0.4633` |
| `E1b_tsmom_longflat` | `+0.9239` | `-2.345` | `99.29` | `K=63`: **`0.1170`** (`0.1164`) | **`0.0784`** / **`0.0795`** | `0.4130` / `0.5167` |
| `E5_mom_plus_funding` | `+0.5144` | `+9.984` | `312.76` | `K=63`: **`0.0450`** (`0.0449`) | **`0.0268`** / **`0.0273`** | `0.2464` / `0.3396` |
| **`E6_tsmom_volnorm_12`** | **`+1.1591`** | `+1.443` | `33.11` | `K=99`: **`0.1069`** (`0.1068`) | **`0.1173`** / **`0.1189`** | `0.5132` / `0.6181` |
| `E6b_skew_asym_tsmom` | `+0.7448` | `+0.817` | `22.42` | `K=99`: **`0.0457`** (`0.0455`) | **`0.0512`** / **`0.0520`** | `0.3377` / `0.4393` |
| `E8_trend_carry_riskparity` | `+0.7829` | `+1.738` | `37.91` | `K=99`: **`0.0491`** (`0.0482`) | **`0.0550`** / **`0.0559`** | `0.3525` / `0.4556` |
| `E9_e6_weekly_rebal` | `+0.3912` | `+0.713` | `27.29` | `K=117`: **`0.0219`** (`0.0220`) | **`0.0219`** / **`0.0223`** | `0.2111` / `0.2956` |
| `E9b_e6_slow_horizons` | `+0.8254` | `+1.557` | `39.17` | `K=117`: **`0.0604`** (`0.0609`) | **`0.0604`** / **`0.0614`** | `0.3700` / `0.4741` |

*(Variances used: `V_63 = 8.4478e-5` `SR₀=2.033`, `V_99 = 9.4062e-5` `SR₀=2.294`, `V_117_pub = 8.5979e-5` `SR₀=2.244`, `V_117_new = 8.5421e-5` `SR₀=2.236`.)*

**Statistical Power Assessment:** Every strategy has **`DSR <= 0.1189` at `K_nominal=117`** (and even `E6` at optimistic `K_eff_all=6.05` is **`0.5132`**). Selection (`1.181 yr`, `~61.6` weekly blocks) is **underpowered** to declare significance (`DSR >= 0.95`) — **no strategy in Phase 2 has proven statistical significance on Selection alone**.

---

## 4. Full-Unsealed Combined Stats (`Pre-train + Selection`, **DESCRIPTIVE ONLY**, `measured`)

`T = 25,870h` (`15,527h` Pre-train + `10,343h` Selection, `2.953 yr`, excluding `24h` purge gap, `taker_1x`, `$0/mo` infra). **NOT a gating test.** Shown for BOTH frozen published JSONs (compounded) and `13:26`/`13:29` patched code/panel (concatenated hourly returns):

| Strategy | Track | Pre Ret / SR (`13:26`) | Sel Ret / SR (`13:26`) | **Combined `13:26` Ret ($ / LogG / Vol / SR / MaxDD)** | Published-JSON Compounded Ret ($ / LogG) |
| --- | --- | :---: | :---: | :---: | :---: |
| **`E6_tsmom_volnorm_12`** | `10k top30` | `+27.00%` / `+1.14` | `+19.71%` / `+1.16` | **`+52.04%`** (`+$5,203.65` / `+0.1419` / `13.16%` / **`+1.14`** / `11.38%`) | `+52.56%` (`+$5,256.36` / `+0.1430`) |
| **`E6_tsmom_volnorm_12`** | `1k top30` | `+18.13%` / `+1.28` | `+20.31%` / `+1.42` | **`+42.12%`** (`+$421.17` / `+0.1190` / `9.33%` / **`+1.32`** / `8.66%`) | `+41.46%` (`+$414.55` / `+0.1174`) |
| **`E6_tsmom_volnorm_12`** | `100 alt5` | `+8.90%` / `+0.85` | `+13.06%` / `+1.15` | **`+23.12%`** (`+$23.12` / `+0.0704` / `7.47%` / **`+0.98`** / `9.31%`) | `+32.35%` (`+$32.35` / `+0.0949`) |
| `E9_e6_weekly_rebal` | `10k top30` | `+43.43%` / `+1.65` | `+5.37%` / `+0.39` | `+51.13%` (`+$5,113.27` / `+0.1398` / `13.18%` / `+1.13` / `16.05%`) | `+50.78%` (`+$5,077.71` / `+0.1390`) |
| `E9_e6_weekly_rebal` | `1k top30` | `+29.13%` / `+1.87` | `+3.11%` / `+0.30` | `+33.15%` (`+$331.46` / `+0.0969` / `8.93%` / `+1.13` / `10.28%`) | `+32.22%` (`+$322.18` / `+0.0946`) |
| `E9_e6_weekly_rebal` | `100 alt5` | `+15.11%` / `+1.29` | `-8.34%` / `-0.79` | `+5.51%` (`+$5.51` / `+0.0181` / `7.42%` / `+0.28` / `15.94%`) | `+13.09%` (`+$13.09` / `+0.0416`) |
| `E9b_e6_slow_horizons` | `10k top30` | `+31.05%` / `+1.29` | `+13.20%` / `+0.83` | `+48.36%` (`+$4,835.66` / `+0.1336` / `13.01%` / `+1.09` / `14.99%`) | `+48.43%` (`+$4,842.51` / `+0.1337`) |
| `E9b_e6_slow_horizons` | `1k top30` | `+18.10%` / `+1.29` | `+13.65%` / `+1.01` | `+34.22%` (`+$342.17` / `+0.0997` / `9.24%` / `+1.12` / `10.22%`) | `+32.96%` (`+$329.63` / `+0.0965`) |
| `E9b_e6_slow_horizons` | `100 alt5` | `+0.86%` / `+0.12` | `+3.19%` / `+0.33` | `+4.08%` (`+$4.08` / `+0.0135` / `7.21%` / `+0.22` / `12.37%`) | `+9.85%` (`+$9.85` / `+0.0318`) |
| `E1a_tsmom` | `10k top30` | `+3.20%` / `+0.54` | `+3.82%` / `+0.80` | `+7.14%` (`+$714.31` / `+0.0234` / `3.66%` / `+0.66` / `3.28%`) | `+7.23%` (`+$722.88` / `+0.0236`) |
| `E1b_tsmom_longflat` | `10k top30` | `+3.12%` / `+0.91` | `+3.20%` / `+0.92` | `+6.41%` (`+$641.47` / `+0.0211` / `2.37%` / `+0.90` / `3.67%`) | `+6.81%` (`+$681.39` / `+0.0223`) |

*(Takeaway: `E6` shows the most consistent cross-slice Sharpe stability — `10k`: `+1.14` Pre / `+1.16` Sel; `1k`: `+1.28` Pre / `+1.42` Sel — whereas `E9` decayed sharply from Pre-train `+1.65` to Selection `+0.39`.)*

---

## 5. Key Caveats & Open Items for Phase 3

1. **Provenance sync (`RT-P2-*`):** Regenerate R1/R2/R3 JSONs & `trials.parquet` on the single `13:26`/`13:29` patched codebase/parquet so strict `<= 1e-10` reproduction passes end-to-end.
2. **Between-rebalance MTM gross drift:** `E6`/`E7`/`E8`/`E9`/`E9b` reach `1.03–1.08×` gross exposure between rebalances (rebalance-time cap is `<= 1.0×`). Confirm cash-collateral margin buffer in Phase 3.
3. **`$100` live viability:** Even with positive `$0/mo` returns (`E6` `+$13.06` Sel, `+$8.90` Pre on `13:26`), a `$5/mo` VPS (`$60/yr`) destroys `$100` net return (`-$57.83` in Selection). `$100` requires `$0/mo` local/free compute (`assumed`).
4. **Sealed Final 50%:** Remains **100% untouched** (`max_open_time_ms = 1702854000000 < 1702857600000`). Do NOT unseal until Phase 3 execution/cost/red-team gates and pre-registered Final evaluation protocol are locked.
