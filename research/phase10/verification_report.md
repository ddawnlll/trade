# Phase 10 Independent Verification Report (`phase10_ortho_carry`)

- **Verifier:** Statistician (*author ≠ verifier*)
- **Verification Date (UTC):** `2026-12-26` (`measured`)
- **Standalone Suite:** [verify_phase10.py](file:///c:/Users/lgtm/Documents/trade/research/phase10/verify_phase10.py) (`exit 0`, `134.3s`, `PYTHONDONTWRITEBYTECODE=1`)
- **Overall Tally:** **`24 PASS / 0 FAIL / 4 WARN`** (`28` checks, `measured`)
- **Verified SHA-256 Lock:** `BAC1C972BB7C6979689BA7EC42B34DBEA9E18E2BA95AF0BB1E801623C4182982` ([phase10_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_preregistration.md), [phase10_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_preregistration.sha256), [phase10_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_results.json) — exact 3-way match)
- **Mutations Check:** Zero modifications made to `src/`, [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet), [phase10_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_preregistration.md), or [phase10_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_results.json). Every figure below is labeled `measured`, `sourced (<url>)`, or `assumed`.

---

## 1. Check-by-Check Tally (`24 PASS / 0 FAIL / 4 WARN`)

| Check ID | Status | Key Measured Result |
| :--- | :---: | :--- |
| `1a_prereg_sha256` | **PASS** | Exact 3-way match `BAC1C972BB7C6979689BA7EC42B34DBEA9E18E2BA95AF0BB1E801623C4182982` across `.sha256`, `.md`, and JSON (`measured`). |
| `2a_hard_seal` | **PASS** | `hourly_panel.parquet` max=`1702854000000`, `MarketPanel` max=`1702854000000`, `signals_phase9.npz` `day_ts_ms` max=`1702771200000` — all `< SEALED_CUTOFF_MS` (`1702857600000`, `2023-12-18T00:00:00Z`, `measured`). |
| `2b_zero_oi` | **PASS** | `0` OI columns in `hourly_panel.parquet`, `0` OI fields in `MarketPanel`, `0` unallowlisted OI hits in [carry_ortho.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/carry_ortho.py) & [run_phase10_ortho_carry.py](file:///c:/Users/lgtm/Documents/trade/research/phase10/run_phase10_ortho_carry.py) (`measured`). |
| `2c_zero_plots_no_live` | **PASS** | `0` plot files in `research/phase10/`, `0` live-order/API-key references (`measured`). |
| `3a_c1_c2_formula_parity` | **PASS** | Pure-loop naive reference vs `CrossSectionalCarrySignal` across `5` Selection daily probe bars × `{72h, 168h}`: `max|Δ| = 7.863e-13` (`< 1e-12`, `measured`). |
| `3b_future_perturbation_causality` | **PASS** | Extreme future shocks strictly `> t=21120` (cache invalidated): `max|Δ| = 0.0` for `C1`, `C2`, `C3`, `C4` (`measured`). |
| `3c_same_epoch_no_bleed` | **PASS** | `NaN` masks identical across epoch `1`; `f_roll max|Δ| = 2.223e-17` (`shock=0.02`) / `9.499e-12` (`shock=999.0`), `p_roll = 6.670e-16` (true window bleed would be `~+13.9`; `measured`). |
| `3c_same_epoch_strict_zero` | **WARN** | Literal `== 0.0` NOT met at `shock=999.0` (`f_roll = 9.499e-12`, `sig = 9.329e-09`; scales linearly with `shock`: `0.02 → 3.314e-14`, `1.0 → 6.556e-12`, `999.0 → 9.329e-09`, `measured`). Cause: global `np.cumsum` float64 cancellation in [factors.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/factors.py) (`_rolling_epoch_mean_std`). Zero economic bleed; forward-fix: reset `cumsum` inside each contiguous epoch slice `[s:e]`. |
| `3d_short_squeeze_veto` | **PASS** | `long(s>0, z72=2.0)` err `0.0`, `short(s<0, z72=2.0)` vs `0.25×` err `0.0`, boundary `short(s<0, z72=1.5)` err `0.0` (`measured`). |
| `3e_small_account_topk3` | **PASS** | Across all Selection daily bars: `alt5_pit_nosurv` `max_nonzero = 3` (`<=3`), `0` order mismatches vs top-3 by `|s|`; `top30_pit` inactive `max|Δ| = 0.0` (`measured`). |
| `3f_c4_rm_and_carry_coverage` | **PASS** | `C4` locked `risk_mult ∈ [0.9991, 1.0011]` (`max|rm-1| = 0.00110`); `C2` missing-carry fallback on `top30_pit` = `0 / 12,889` (`0.00%`, `measured`). |
| `4a_trials_shape_schema` | **PASS** | `trials.parquet` shape `(7047, 15)`, canonical 15 columns exact, `0` duplicate `trial_id`s (`measured`). |
| `4b_trials_p10_integrity` | **PASS** | Exact `+864` rows `P10-6184..P10-7047`, `slice == {'selection'}`, `9` canonical metrics, `0` `NaN` in `metric_value` & `net_sharpe` CIs, `K_ent=570`, `K_nom=666`, `K_base=673`, `K_grid=676` (`measured`). |
| `4c_trials_json_parity_and_varsr` | **PASS** | All `864` rows match JSON (`max|pq-json| = 0.000e+00`), `0` malformed `notes`, recomputed `var_sr_hourly = 1.249700758896e-04` (`|Δ| = 0.000e+00`, `measured`). |
| `5a_all192_conservation_and_arith` | **PASS** | All `96` Selection + `96` Pre-train rows: `max_cons = 7.931e-10 USDT` (`<< 1e-6`), `max_arith = 8.004e-10 USDT`, `max_fc_err = 2.274e-13`, `0` flash-crash mismatches (`sel_mo = 14.1685`, `measured`). |
| `6a_indep_replays_10cfg` | **PASS** | `10/10` independent `BacktestEngine` replays: `max|ΔPnL| = $0.000e+00`, `max|ΔSR| = 0.000e+00`, `max|ΔFund| = $0.000e+00`, `max|ΔDD| = 0.000e+00`, `max_cons = $1.593e-10` (`measured`). |
| `6b_ablations_ex2303_exsol` | **PASS** | `C4_1x` & `C4_8x` independent `ex-2023-03` & `ex-SOL` `ann_log_growth`: `max|Δ| = 0.000e+00` (`measured`). |
| `7a_indep_dsr_666_673_676_psr1` | **PASS** | Independent `scipy.stats` BLP(2014) skew/kurtosis `DSR(666/673/676)` & `PSR(1)` across `6` configs: `max|Δ| = 0.000e+00`; `SR0_ann(666/673/676) = 3.2830 / 3.2862 / 3.2875` (`measured`). |
| `8a_paired_boot_10k_168h` | **PASS** | `8` key pairs (`B=10,000`, `L=168h`, `SEED_P10_BOOT=20261011`, SHA-256 hash): `max|Δ| = 0.000e+00` across all CIs & p-values (`measured`). |
| `8b_entering_anchors` | **WARN** | `P1_e6_base` (`+$1,971.5513`, `Δ=$0.0000`) and `M10b_1m_ppo_s12` (`+$2,702.7517`, `Δ=$0.0000`) match `trials.parquet` exactly; `N4_btcspill_s12` replays at `+$2,691.2749` (`Δ=+$0.0127` vs `P6A-3433 = +$2,691.2622`, `0.0005%` post-Phase-6a drift, `measured`). |
| `9a_funding_regime_audit` | **PASS** | Exact recomputation from `panel.funding_per_h` & `in_top30` (`max|Δ| = 0.0000e+00`, `measured`). |
| `9b_funding_regime_tail_note` | **WARN** | Sel median (`+0.1250 bps/h`) and `pos_frac` (`75.21%`) match Pre-train (`+0.1250`, `75.10%`), yet Sel mean flipped negative (`-0.0255` vs `+0.2140 bps/h`) and `cs_disp` rose (`0.4734` vs `0.3582 bps/h`). Right-tail compressed (`p95/p99`: Pre `[+1.52, +3.11]` → Sel `[+0.18, +0.49] bps/h`) while left-tail spiked on **`SOLUSDT 2022-11-10` FTX collapse (`-100.00 bps/h` `05:00–12:00Z`, `-89.65 bps/h` `19:00–20:00Z`; Sel `p01 = -1.72` vs Pre `-1.26 bps/h`)** (`measured`). |
| `9c_corr_matrix_10k_1x` | **PASS** | Exact `7×7` hourly return correlation matrix match (`max|Δ| = 0.0000e+00`); `corr(C1, M10b) = +0.1091`, `corr(C2, M10b) = +0.1034`, `corr(C2, N4) = +0.0614` (`measured`). |
| `9d_forensics_consistency` | **PASS** | `7× $10k` + `$100 C4_2x` reconcile vs `BacktestEngine` (`max|Δ| = $0.009` rounding), exact `n_orders`/`n_rejected` match, `reject_rate_pct` arithmetic exact (`$100` rej: `E6=40.7%`, `N4=48.2%`, `M10b=45.4%` → `C3=19.8%`, `C4=23.9%`, `measured`). |
| `10a_gate_audit_all16` | **PASS** | `0` gate mismatches across all `16` variants: **`P10-1X = 0/4`**, **`P10-ORTHO-GAIN = 0/8`**, **`P10-10PCT-10K = 2/16`**, **`P10-10PCT-100 = 0/16`** (`measured`). |
| `10b_tail_risk_and_report_warn` | **WARN** | `2/16` arithmetic `P10-10PCT-10K` `PASS` (`C3_8x`, `C4_8x`) are **research-only tail-risk tiers** (`MaxDD 59.96%/57.29%`, `P30=0.993/0.992`, `ρ=1: 1.000/1.000`, **`-30%` 1h gap = RUIN**, `DSR666=6.94%/7.39%`). Also [phase10_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_report.md) omits NautilusTrader parity, `P10-1X`, and `P10-ORTHO-GAIN` summary tables (`measured`). |
| `11_nautilus_1x` | **PASS** | `C4_ortho_m10b_carry_s12` (`p_fill`, `acct_10k_top30`): custom `$+3,129.39` vs NT `1.231.0` `$+3,129.17` (`Δ=$-0.22`, **`0.007%`** `<< 5%`), `8,302` fills, `recon_err = $0.0000`, JSON exact match (`measured`). |
| `11_nautilus_8x` | **PASS** | `C4_ortho_m10b_carry_lev8x_s96` (`p_fill`, `acct_10k_top30`): custom `$+50,683.47` vs NT `1.231.0` `$+50,677.72` (`Δ=$-5.76`, **`0.011%`** `<< 5%`), `4,577` fills, `recon_err = $0.0000`, JSON exact match (`measured`). |

---

## 2. Independent Replay Table (`10` Key Selection Configs, `measured`)

| Track | Cost | Variant | Replayed Net PnL (`$`) | `|Δ vs JSON|` | Conservation Err (`$`) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `acct_10k_top30` | `taker_1x` | `C1_carry72_cs_s12` | `-$110.42` | `$0.000e+00` | `$1.593e-10` |
| `acct_10k_top30` | `taker_1x` | `C2_carry168_cs_s12` | `+$17.68` | `$0.000e+00` | `$1.137e-13` |
| `acct_10k_top30` | `taker_1x` | `C3_ortho_n4_carry_s12` | `+$3,114.11` | `$0.000e+00` | `$9.095e-13` |
| `acct_10k_top30` | `taker_1x` | `C3_ortho_n4_carry_lev8x_s96` | `+$48,568.52` | `$0.000e+00` | `$5.093e-11` |
| `acct_10k_top30` | `taker_1x` | `C4_ortho_m10b_carry_s12` | `+$3,129.39` | `$0.000e+00` | `$4.184e-11` |
| `acct_10k_top30` | `taker_1x` | `C4_ortho_m10b_carry_lev8x_s96` | `+$50,683.47` | `$0.000e+00` | `$1.382e-10` |
| `acct_100_alt5_nosurv` | `taker_1x` | `C4_ortho_m10b_carry_lev2x_s24` | `+$19.00` | `$0.000e+00` | `$7.816e-13` |
| `acct_100_alt5_nosurv` | `taker_1x` | `C4_ortho_m10b_carry_lev5x_s60` | `+$4.48` | `$0.000e+00` | `$1.776e-13` |
| `acct_10k_top30` | `taker_2x` | `C4_ortho_m10b_carry_s12` | `+$2,094.04` | `$0.000e+00` | `$7.185e-11` |
| `acct_10k_top30` | `taker_2x` | `C4_ortho_m10b_carry_lev8x_s96` | `+$24,903.02` | `$0.000e+00` | `$5.093e-11` |

---

## 3. Independent `DSR(666/673/676)` & Paired `168h` Block-Bootstrap (`measured`)

**Parameters:** `var_sr_hourly = 1.249700758896e-04`, `SR0_ann(666) = 3.2830`, `SR0_ann(673) = 3.2862`, `SR0_ann(676) = 3.2875`; Selection `T = 10,343h` (`61.6` independent `168h` blocks, `N_eff = 1.41` at `assumed ρ = 0.7`).

| Variant (`$10k taker_1x`) | `skew` | `kurt_P` | `PSR(K=1)` | `DSR(666)` | `DSR(673)` | `DSR(676)` | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `C1_carry72_cs_s12` | `+1.51` | `30.44` | `49.33%` | `0.02%` | `0.02%` | `0.02%` | `LOW_DSR_UNVALIDATED` |
| `C2_carry168_cs_s12` | `+1.76` | `32.01` | `53.20%` | `0.02%` | `0.02%` | `0.02%` | `LOW_DSR_UNVALIDATED` |
| `C3_ortho_n4_carry_s12` | `+1.87` | `40.83` | `97.45%` | `4.70%` | `4.67%` | `4.66%` | `LOW_DSR_UNVALIDATED` |
| `C3_ortho_n4_carry_lev8x_s96` | `+1.63` | `36.00` | `98.39%` | `6.94%` | `6.89%` | `6.87%` | `LOW_DSR_UNVALIDATED` |
| `C4_ortho_m10b_carry_s12` | `+1.60` | `39.77` | `97.47%` | `4.83%` | `4.79%` | `4.78%` | `LOW_DSR_UNVALIDATED` |
| `C4_ortho_m10b_carry_lev8x_s96` | `+1.31` | `34.05` | `98.47%` | `7.39%` | `7.34%` | `7.32%` | `LOW_DSR_UNVALIDATED` |

**Paired `168h` Circular Block-Bootstrap (`B = 10,000`, `SEED_P10_BOOT = 20261011`, `max|Δ| = 0.0`):**

| Pair (`A - B`) | `ΔLogG` 95% CI | `p_one_sided (H0: ΔLogG <= 0)` | `ΔNSR` 95% CI |
| :--- | :---: | ---: | :---: |
| `C1_1x - P1_e6` | `[-0.4955, +0.1556]` | `0.8289` | `[-3.6787, +1.2643]` |
| `C2_1x - P1_e6` | `[-0.4852, +0.1696]` | `0.8109` | `[-3.5906, +1.3588]` |
| `C3_1x - N4_1x` | `[-0.1315, +0.1905]` | `0.3618` | `[-0.9598, +1.3984]` |
| `C4_1x - M10b_1x` | `[-0.0878, +0.1372]` | `0.3057` | `[-0.6481, +1.0277]` |
| `C4_1x - P1_e6` | `[-0.0725, +0.2259]` | `0.1508` | `[-0.4855, +1.6910]` |
| `C4_1x - N4_1x` | `[-0.1211, +0.1719]` | `0.3391` | `[-0.8693, +1.2924]` |
| `C3_8x - N4_8x` | `[-1.0060, +1.5723]` | `0.3332` | `[-0.9521, +1.4927]` |
| `C4_8x - M10b_8x` | `[-0.7117, +0.9991]` | `0.3428` | `[-0.6646, +0.9470]` |

---

## 4. Scientific Conclusion & Open Actions

1. **No Phase 10 model clears `P10-1X` (`0/4`), `P10-ORTHO-GAIN` (`0/8`), or `P10-10PCT-100` (`0/16`).** Adding orthogonal carry (`corr(C2, M10b) = +0.1034`, `corr(C2, N4) = +0.0614`) raises `1×` point-estimate Sharpe from `+1.556` (`M10b`) to **`+1.774` (`C4_1x`, `+$3,129.39`, `+1.94%/mo`, `PSR1 = 97.47%`)**, yet `p_one_sided = 0.3057` and `DSR(666/676) = 4.83%/4.78%` remain far below statistical significance on `14.17 mo` (`61.6` weekly blocks).
2. **Standalone carry collapses out-of-sample:** `C1_carry72_cs_s12` (`-$110.42`, `NSR -0.015`, `ex-SOL -0.046`) and `C2_carry168_cs_s12` (`+$17.68`, `NSR +0.074`, `ex-SOL -0.032`) retained positive funding income (`+$1,100` / `+$1,048`) but price losses and costs wiped it out under compressed right-tail funding (`p99: +3.11 → +0.49 bps/h`).
3. **`Top-K=3` works mechanically on `$100 alt5_pit_nosurv`:** order rejection rate dropped from `40.7%–48.2%` (`E6`/`N4`/`M10b`) to `19.8%–23.9%` (`C3`/`C4`), though zero `$100` variant survives `$2/mo` fixed infra fee (`$28.34`).
4. **`2/16` `8×` variants pass `P10-10PCT-10K` arithmetically ONLY as research-only stress tiers:** `C3_8x` (`+13.29%/mo`) and `C4_8x` (`+13.57%/mo`) carry `MaxDD 59.96%/57.29%`, `P30=0.993/0.992` (`ρ=1: 1.000`), **`-30%` 1h flash-crash RUIN**, and `DSR(666) <= 7.39%`.
5. **Recommended forward-fixes (non-blocking):** reset `np.cumsum` per contiguous `contract_epoch` in [factors.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/factors.py) (`WARN 3c`); include `NautilusTrader` & gate summary tables in future phase reports (`WARN 10b`).
6. **Final 50% slice remains strictly sealed (`>= 2023-12-18 00:00:00Z`).**
