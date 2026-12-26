# Phase 6 Independent Verification Report (Stage 6A `N1`–`N4` + Stage 6B `T1`–`T4`)

- **Verifier:** Statistician *(author ≠ verifier)*
- **Verification Date (UTC):** `2026-12-25` (`measured` session date)
- **Verification Script:** [verify_phase6.py](file:///c:/Users/lgtm/Documents/trade/research/phase6/verify_phase6.py) (`exit 0`, runtime `60s`)
- **Result Summary:** **`28 PASS / 0 FAIL / 1 WARN`** (`29` total checks, `measured`)
- **Rerun Command:** `$env:PYTHONDONTWRITEBYTECODE='1'; .venv\Scripts\python.exe research/phase6/verify_phase6.py`

> [!IMPORTANT]
> **Independent Scientific Verdict:** Phase 6 artifacts are **reproducible, seal-compliant, OI-free, leak-free, and arithmetically exact**. **Zero** variants clear **`BAR-A` (`+10.0%/mo`)** (`0/16`). Two variants clear **`P6-1X`** (`N4_btcspill_s12`, `T4_xf_res_s12`) and two clear **`P6-5X`** (`N4_btcspill_lev5x_s60`, `T4_xf_res_lev5x_s60`) on `acct_10k_top30`, **but ALL 16 variants remain `LOW_DSR_UNVALIDATED`** — maximum exact cumulative **`DSR(K=354)` = `5.59%`** (`N4_btcspill_lev5x_s60`, `DSR(K=361) = 5.51%`, vs `50%`/`95%` thresholds) and every paired `168h` block-bootstrap `95%` CI vs `P1`/`L3`/`T4` spans zero (`measured`). Standalone deep learning (`T1`, `T2`, `T3`) fails to beat `P1_e6_base` OOS despite massive in-sample Pre-training fits (`T2` `5×` `+$31.56M` IS → `-$1,137` Sel `1×` / `+$232` `1×`), confirming `26.2k` params overfit `~914` effective `24h` blocks.

---

## 1. Check-by-Check Audit Summary (`measured`)

| Check ID | Status | Key Measured Evidence |
| --- | :---: | --- |
| `1a_prereg_sha256_lock` | `PASS` | `phase6_preregistration.md` SHA-256 = `.sha256` = `1572CFB5C9A09F084D79999A6AED9EA7197DEF69A3813E7F89E17A7728A8DD99` |
| `1b_json_prereg_sha_match` | `PASS` | Both `phase6a_results.json` and `phase6b_results.json` match exact lock SHA-256 |
| `2a_hourly_panel_seal` | `PASS` | `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00Z`) `< 1702857600000` |
| `2b_artifacts_seal` | `PASS` | `0` unsealed hits in `6A` JSON, `0` in `6B` JSON; `signals_phase6b.npz` `max(day_ts_ms) = 1702771200000 < 1702857600000` |
| `2c_zero_oi_in_code` | `PASS` | `0` OI column reads/derivations in `run_phase6a_new_edges.py`, `run_phase6b_transformer.py`, `transformer_model.py` |
| `3a_trials_shape_schema` | `PASS` | `research/trials.parquet` = `(4239, 15)` exact canonical 15-col schema |
| `3b_trials_no_duplicates` | `PASS` | `0` duplicate `trial_id`; `0` duplicate Phase 6 logical keys |
| `3c_trials_no_nan_metrics` | `PASS` | `0` NaN `metric_value` on Selection / Phase 6 (`54` legacy Phase 2 Pre-train `dsr_running` NaNs: `36` R2 + `18` R3) |
| `3d_phase6_rows_and_ids` | `PASS` | Exact `432` `phase6a_new_edges` + `432` `phase6b_transformer` (`P6B-3808..P6B-4239`), `0` non-Selection Phase 6 rows |
| `3e_pending_matches_trials` | `PASS` | `phase6b_pending_trials.parquet` is exact DataFrame-equal to merged `trials.parquet` rows (`432` rows) |
| `3f_exact_9_metrics_per_config` | `PASS` | `0` bad groups across all `96` Phase 6 configs |
| `3g_k_nominal_recomputation` | `PASS` | Selection: `R1=63 (san=63) + R2=36 + R3=18 + P3=45 + P4=54 + P4B=42 = 258 -> +6A(48)=306 -> +6B(48)=354` (`K_audit_grid=361`) |
| `3h_indep_dsr_variance_and_norm_check` | `PASS` | Canonical sanitized R1 (`drop phase2_round1`): `var_306 = 1.31967365e-04` (`dvar=8.66e-13`), `var_354 = 1.27160326e-04` (`dvar=0.00e+00`); `SR0_ann(306)=3.1199`, `SR0_ann(354)=3.1105` |
| `3i_6a_prov_vs_6b_exact_dsr354` | **`WARN`** | Stage 6A provisional `DSR(354)` used `var_306` prior to 6B; exact `var_354` shifts `N4` upward slightly (see §3 below). Non-blocking; verdict unchanged. |
| `4a_torch_version` | `PASS` | `torch 2.16.0+cpu` |
| `4b_ckpt_params_and_finiteness` | `PASS` | Backbone `26,208`; `T1: 26,901`, `T2: 26,241`, `T3: 26,241`, `T4: 26,241`; all weights finite |
| `4c_indep_future_perturbation` | `PASS` | Corrupting timesteps `> t` yields **`max|delta_out(<=t)| == 0.0`** across all 4 checkpoints & `cut_t ∈ {0, 15, 31, 47, 62}` |
| `4d_t4_zero_init_and_trained_head` | `PASS` | Fresh `init_zero_residual_head`: `w=0.0, b=0.0, out=0.0`; trained `t4_residual.pt` head max `|param| = 0.021732` |
| `4e_signals_npz_integrity` | `PASS` | All 5 arrays `(1081, 136)`, bounded `[-1, 1]`, `0` Inf, `max|T4-E6|=0.17038 (<=0.50)`, `max|T3-T2|_pre=0.0`, `max|T3-T2|_sel=0.8456` |
| `4f_scaler_zero_selection_leak` | `PASS` | `scaler_pretrain.json`: `fit_slice=pretrain_top30_pit`, `fit_end_ms=1665352800000 < purge1`, `22` features |
| `4g_training_loop_leak_audit` | `PASS` | `T1` purge guard + `T1/T2/T4` strictly `pre_day_mask`; `T3` `61` weekly updates, `lag=26h`, `max_target_minus_cutoff_ms = -79,200,000 ms` (`-22h <= 0`) |
| `5a_conservation_and_caps` | `PASS` | All `192` JSON rows: `max_cons_err = 3.35e-08 USDT` (`< 1e-6`, on `$31.56M` IS `T2` Pre-train `5×`); `0` `G_max` fails; `0` ruin/liq fails |
| `5b_compounding_and_fixed_cost_arith` | `PASS` | `logG` err `0.00e+00`, `mo%` err `2.22e-14`, `ann%` err `0.00e+00`, `alt5_nosurv` `$0/$2/$5/$10/$20/mo` err `1.31e-12` (`32` runs) |
| `5c_gate_reverification_all16` | `PASS` | `0` boolean mismatches across `16` variants × `3` tracks vs `P1`/`L3` JSON anchors |
| `6a_replay_N4_btcspill_s12` | `PASS` | `10k`: **`+$2,691.26` (`|Δ|=$0.000000`)**; `100 alt5_nosurv`: **`+$6.49` (`|Δ|=$0.000000`)** |
| `6b_replay_T4_xf_res_s12` | `PASS` | `10k`: **`+$2,174.42` (`|Δ|=$0.000042`)** |
| `6c_paired_boot_N4_vs_P1_L3` | `PASS` | `N4−P1 ΔLogG=+0.0494` (`pubΔ=2.52e-06`); `N4_5x−L3 ΔLogG=+0.2325` (`pubΔ=4.44e-16`) |
| `6d_paired_boot_N4_vs_T4` | `PASS` | `1x N4−T4 ΔLogG=+0.0352 (P=70.7%)`, `ΔNSR=+0.2763 (P=72.7%)`, `ΔDD=-2.66 pp`; `5x N4−T4 ΔLogG=+0.1775 (P=72.2%)`, `ΔNSR=+0.2760`, `ΔDD=-10.38 pp` |
| `6e_exact_skewkurt_dsr_replay` | `PASS` | Exact Bailey & López de Prado (2014) skew/kurt DSR matches JSONs to **`max_err = 1.19e-09`** |

---

## 2. Independent Exact DSR & Paired Comparison Summary (`acct_10k_top30`, Selection `taker_1x`, `measured`)

| Variant | Net PnL ($) | Ann LogG | Net SR | Skew / ExKurt | `DSR(306)` | `6A prov DSR(354)` | **Exact `DSR(354)`** | **Exact `DSR(361)`** | `P6-1X` / `P6-5X` / `BAR-A` |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **`N4_btcspill_s12`** | `+$2,691.26` | `+0.2019` | `+1.546` | `+1.53 / +38.2` | `4.18%` | `3.72%` | **`4.28%`** | **`4.21%`** | **`P / — / F`** |
| **`N4_btcspill_lev5x_s60`** | `+$18,800.10` | `+0.8959` | `+1.662` | — | `5.47%` | `4.90%` | **`5.59%`** | **`5.51%`** | **`— / P / F`** |
| **`T4_xf_res_s12`** | `+$2,174.42` | `+0.1666` | `+1.269` | `+1.49 / +34.1` | — | — | **`2.17%`** | **`2.14%`** | **`P / — / F`** |
| **`T4_xf_res_lev5x_s60`** | `+$13,355.64` | `+0.7184` | `+1.386` | — | — | — | **`2.94%`** | **`2.89%`** | **`— / P / F`** |

- **`N4` vs `T4` paired `168h` block bootstrap (`B = 1,000`, `SEED_P6_BOOT = 20260602`):**
  - `1×`: `N4_btcspill_s12 − T4_xf_res_s12`: `ΔLogG = +0.0352` (`95% CI [-0.0922, +0.1753]`, `P(Δ>0) = 70.7%`), `ΔNSR = +0.2763` (`[-0.6574, +1.2701]`, `P = 72.7%`), `ΔMaxDD = -2.66 pp`.
  - `5×`: `N4_btcspill_lev5x_s60 − T4_xf_res_lev5x_s60`: `ΔLogG = +0.1775` (`95% CI [-0.4487, +0.8282]`, `P = 72.2%`), `ΔNSR = +0.2760` (`P = 73.1%`), `ΔMaxDD = -10.38 pp`.
- **`N4` vs Phase 4/4B Anchors (Selection `taker_1x`, `acct_10k_top30`):**
  - `N4_btcspill_s12 − P1_e6_base`: `ΔLogG = +0.0494` (`95% CI [-0.0703, +0.1765]`, `P = 79.2%`). *(Small CI width difference vs 6A report's `[-0.0807, +0.1891], 76.0%` reflects bootstrap RNG draw stream ordering; point diff matches to `2.52e-06`.)*
  - `N4_btcspill_lev5x_s60 − L3_e6_lev5x_s60`: `ΔLogG = +0.2325` (`95% CI [-0.3380, +0.8190]`, `P = 79.5%`, point diff matches to `4.44e-16`).

---

## 3. Warnings & Informational Notes

1. **`WARN 3i` — Stage 6A Provisional vs Exact `DSR(K=354)`:** Stage 6A ran before Stage 6B rows existed, so its `dsr_k354_prov` field used `var_sr_306 = 1.31967365e-04` (`SR0_ann(306) = 3.1199`). Once Stage 6B's `48` Selection configs (many near-zero/negative) were added, exact `var_sr_354` dropped slightly to `1.27160326e-04` (`SR0_ann(354) = 3.1105`). Exact `DSR(K=354)` for `N4_btcspill_s12` is **`4.28%`** (vs `3.72%` prov) and for `N4_btcspill_lev5x_s60` is **`5.59%`** (vs `4.90%` prov). No verdict changes (`<< 50%`).
2. **Informational Note — `T3` Turnover Penalty Sampling:** In `run_t3_weekly_continual` (`run_phase6b_transformer.py` L1106–L1114), each AdamW step draws `16` matured days (`8` uniform + `8` recency-weighted) and sorts them chronologically before applying ` compute_llog_chunk_loss`. This is strictly leak-free (`target_end_ts_ms <= t_now_ms - 26h`), though `a_seq[i] - a_seq[i-1]` applies turnover regularization between non-adjacent sampled days rather than consecutive days.
3. **Owner Account (`$100`, `acct_100_alt5_nosurv`):** Neither `N4_btcspill_s12` (`+$6.49`, `-0.0229 ΔLogG` vs `P1`'s `+$9.41`) nor `T4_xf_res_s12` (`+$5.91`) beats `P1_e6_base` at `$100` `1×` zero-survivorship, and `$2/mo` VPS (`$28.34` over `14.17 mo`) turns both net negative (`-$21.84`, `-$22.43` pre-annualized).
4. **Canonical Variance Convention:** `trials.parquet` holds both `phase2_round1` (original) and `phase2_round1_sanitized` (RT-sanitized). Both Phase 6 scripts match Phase 4/4B's canonical convention by excluding `phase2_round1` (`dvar354 = 0.00e+00`).
