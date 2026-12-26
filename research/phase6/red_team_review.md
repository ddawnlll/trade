# Phase 6 Independent Red Team Review — Stage 6A (`N1`–`N4`) & Stage 6B Causal Transformer (`T1`–`T4`)

- **Reviewer:** Independent Red Teamer (strict isolation: zero council discussion or round-1 memos read)
- **Date (UTC):** `2026-12-25` (`measured`)
- **Verdict:** **`BLOCKED` for promotion, deployment, or Final-slice unlock** (`2 BLOCKING` / `5 NON-BLOCKING`). Zero look-ahead leaks, zero sealed reads (`>= 2023-12-18 00:00:00Z`), and zero OI violations were found — the **blocks are on claiming validated edge/alpha** from `N4`/`T4` or treating `N1` as a valid OFI-trend test.

---

## Summary Table

| ID | Severity | Target | Core Quantitative Failure |
| --- | :---: | --- | --- |
| **`RT-P6-01`** | **BLOCKING** | `N4_btcspill` & `T4_xf_res` (`P6-1X`/`P6-5X` claims) | **No validated edge or neural alpha; Final unlock blocked.** `DSR(K=354)` max **`5.59%`** (`N4_5x`, `N4_1x=4.27%`, `T4_5x=2.94%`, `T4_1x=2.17%`); naive `0.65·E6+0.35·s_BTC` **beats `N4_5x`** (`+$19,409 / SR +1.678` vs `+$18,800 / +1.662`); `g72` standalone loses **`-$2,648` (`SR -1.806`)**; `2023-03` = **`92.3%`** of `N4−E6`; **`76.8%`** of `T4−P1` is lower turnover; **both `N4_1x` and `T4_1x` lose to `P1` on `$100 alt5_nosurv`**. (`measured`) |
| **`RT-P6-02`** | **BLOCKING** | `N1_ofi_trend` (`run_phase6a_new_edges.py:354-375`, `build_features_22`) | **Structural short-beta bug from un-demeaned `TBQV/QV` + IID `√(4/L)` scaling.** `N1` is **`92.9%` negative in Pre-training** (`mean=-0.7819`, `median=-0.9723`, `BTC 0.0% > 0`, `66.0% |s|>0.9`) and **`88.5%` negative in Selection** (`mean=-0.6199`, `38.2% |s|>0.9`). Same bias in `scaler_pretrain.json`: `ofi_24h mean=-1.08064`, `ofi_168h mean=-2.53958`. (`measured`) |
| `RT-P6-03` | NON-BLOCKING | `T3` replay buffer (`run_phase6b_transformer.py:1095-1103`) | **Non-contiguous & duplicate-day turnover-penalty bug.** Only **`5.46%`** of consecutive pairs in `T3` mini-batches are `1d` apart (`median=19d`, `max=475d`); **`30/366 (8.2%)`** contain duplicate days (`da == 0` phantom zero turnover). Loss drifts `-0.00792 → -0.00302`; weights move only `1.41%` (`head cos=0.99993`). (`measured`) |
| `RT-P6-04` | NON-BLOCKING | `T1`–`T3` training (`run_phase6b_transformer.py:455, 727`) | **Extreme Pre-training overfitting, `2×` turnover burn & train-test mismatch.** `T2` `SR +7.33 → +0.21` (`-97.1%`, `5×: +$31.56M → -$1,137`), `T1` `SR +4.89 → -0.01` (`-100.2%`). `T1–T3` turn **`76.4–83.2 RT/yr`** (`$2,309–$2,554` tx drag vs `E6 $1,247`). `L_log` omits `VolNorm`, covariance, and `κ_b=4.0` no-trade buffer. (`measured`) |
| `RT-P6-05` | NON-BLOCKING | `P6-5X` gate & `$100` `5×` realism | **Gate `P6-5X` omits `P(DD≥30%)`; `5×` headline overstates `$100` exposure.** `N4_5x` prints `PASS` with **`P30 = 75.76%` base / `97.95%` `ρ=1.0`** (`T4_5x`: `89.33% / 99.15%`). On `$100 alt5_nosurv`, `N4_5x` averages **`0.994×` gross** (`max 2.519×`, `min Eq/MM = 39.16×`), **`SOLUSDT = +$61.27 (71.2%)`**, loses at `$10/mo` VPS (`-$55.62`). Passive drift breaches `G_max` (`N4_5x 5.171×`, `T1_5x 5.699×`, `T4_5x 5.089×`). (`measured`) |
| `RT-P6-06` | NON-BLOCKING | `N2_basis_momentum` (`run_phase6a_new_edges.py:389`) | **Toxic mark-basis leg & permissive `isnan(f_int)` mask.** `N2_leg_markbasis` (`20%` wt) loses **`-$4,119.71` (`SR -3.400`, `123.7 RT/yr`)**. `p_mask` allows `np.isnan(f_int)` (`896` active bars total, `0` on Selection `top30 day00`). (`measured`) |
| `RT-P6-07` | NON-BLOCKING | Cross-stage consistency & `trials.parquet` | **Minor hygiene.** 6A `E6` uses `panel.present` ([run_phase6a_new_edges.py:311](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6a_new_edges.py#L311)) vs 6B `panel.tradable` ([run_phase6b_transformer.py:252](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6b_transformer.py#L252)): `212` mask diffs on `day00 & top30` (`0.0` where both finite). `N4` `rho_plus` uses non-overlapping `sigma_720` (`mean_abs=0.00003`, `max=0.03727`, `n=1,273`). `trials.parquet` (`4,239` rows, `0` dups) stores `dsr_k306` in Stage 6A `dsr_running` vs prereg Sec 6 `dsr_k354`; 6A `dsr_k354_prov` used pre-6B `var_sr=1.3197e-04` (`0.0490` vs final `0.0559`). `phase6b_report.md` retains pre-merge note; `T4` top `input_proj` col norm is `tod_cos` (`0.8045`). (`measured`) |

---

## Clean Hygiene Verified (`PASS` — Zero Leakage / Zero Seal Breach / Zero OI)

- **Prereg SHA-256 lock (`measured`):** exact match `1572CFB5C9A09F084D79999A6AED9EA7197DEF69A3813E7F89E17A7728A8DD99`.
- **Hard seal (`< 2023-12-18 00:00:00Z`, `measured`):** `hourly_panel.parquet` max `2023-12-17 23:00:00Z` (`1702854000000`), `monthly_universe.parquet` max `2023-12-01 00:00:00Z`, `warmup_2020_12.parquet` max `2020-12-31 23:00:00Z`, `signals_phase6b.npz` max `2023-12-17 00:00:00Z`.
- **Zero Open Interest (`measured`):** `0` OI columns in all 3 panel parquets; `0` OI code references across `run_phase6a_new_edges.py`, `run_phase6b_transformer.py`, and `transformer_model.py`.
- **PyTorch `2.16.0+cpu` causal mask ([transformer_model.py:163](file:///c:/Users/lgtm/Documents/trade/research/pipeline/transformer_model.py#L163), `measured`):** `causal_mask` is `float32 (64,64)` upper-triangular `-inf`. Perturbing tokens `>32` yields `max|diff(<=32)| = 0.000e+00` (`eval`, `train` w/ fixed seed, and short `L=16` sequence), `max|diff(>32)| = 1.270`. `float` vs `bool` mask `max|diff| = 0.000e+00`; `is_causal=True` vs `False` `max|diff| = 0.000e+00`; zero warnings emitted.
- **Purge Gap 1 & `T3` maturity (`measured`):** `T1` last `p_bar_5m[t+24]` ends `2022-10-10 13:05:00Z`, `T2/T4` last ends `2022-10-10 01:05:00Z` (both strictly `< 2022-10-11 00:00:00Z`; [run_phase6b_transformer.py:389](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6b_transformer.py#L389), [727](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6b_transformer.py#L727)). `T3` `max_target_minus_cutoff_ms = -79,200,000 ms` (`-22h`, strictly matured). `f24` manual vs code `max|diff| = 8.941e-10`. `N4` checks BTC active status at bar `t` close (`0` missing BTC days on Sel `day00`; no stale carry-forward).
- **Simulator parity (`measured`):** `P1_e6_base` `+$1,971.59` vs `+$1,971.55` (`|Δ|=$0.036`); `L3_e6_lev5x_s60` `+$11,887.13` (`|Δ|=$0.000`).
- **Ledger (`measured`):** `research/trials.parquet` has `4,239` rows (`P6A-3376..3807`, `P6B-3808..4239`), `0` duplicate `trial_id`s, `p6b == phase6b_pending_trials.parquet` exact.

---

## Detailed Quantitative Attacks

### `RT-P6-01` (**BLOCKING**) — Breaking `N4_btc_spillover_trend` & `T4_xf_res`

#### 1. `N4` Component Ablation (`acct_10k_top30`, Selection, `taker_1x`, `measured`)

| Signal Matrix | `1×` Net ($) | `1×` LogG | `1×` SR | `1×` DD | `1×` Turn/yr | `5×` Net ($) | `5×` SR | `5×` DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E6_base` (`P1`/`L3`) | `+$1,971.59` | `+0.1524` | `+1.159` | `10.04%` | `39.1` | `+$11,887.13` | `+1.298` | `41.76%` |
| `0.55·E6_only` | `+$2,064.74` | `+0.1590` | `+1.206` | `9.71%` | `39.8` | — | — | — |
| `E6 · k_corr_only` | `+$1,971.71` | `+0.1524` | `+1.159` | `10.04%` | `39.1` | — | — | — |
| `0.55·E6 + 0.30·ρ+·BTC` | `+$2,581.22` | `+0.1945` | `+1.476` | `7.15%` | `35.3` | `+$18,098.34` | `+1.615` | `32.59%` |
| `0.55·E6 + 0.15·g72` | `+$2,427.01` | `+0.1840` | `+1.408` | `9.08%` | `33.6` | `+$17,772.47` | `+1.612` | `37.26%` |
| `N4_no_kcorr` | `+$2,691.47` | `+0.2019` | `+1.546` | `6.83%` | `28.2` | `+$18,804.17` | `+1.663` | `32.16%` |
| **`N4_full`** | `+$2,691.26` | `+0.2019` | `+1.546` | `6.83%` | `28.2` | `+$18,800.10` | `+1.662` | `32.16%` |
| `BTC_E6_only_all` | `+$2,342.23` | `+0.1782` | `+1.411` | `9.06%` | `11.4` | `+$14,797.72` | `+1.506` | `38.72%` |
| **`g72_only`** | **`-$2,648.31`** | **`-0.2606`** | **`-1.806`** | `29.46%` | `70.3` | — | — | — |
| **`0.65·E6 + 0.35·s_BTC`** | **`+$2,659.50`** | `+0.1997` | `+1.520` | `6.99%` | `31.7` | **`+$19,408.85`** | **`+1.678`** | **`31.49%`** |

- **Naive blend beats/matches `N4`:** `0.65·E6 + 0.35·s_BTC` (zero `ρ+`, zero `g72`, zero `k_corr`) captures **`95.6%`** of `N4`'s `1×` dollar gain (`+$687.91 / +$719.67`) and **`93.3%`** of `ΔSR`, and **beats `N4` outright at `5×`** (`+$19,408.85` vs `+$18,800.10`, `Δ=+$608.75`, `+0.016 SR`, `-0.67 pp DD`).
- **`g72` is toxic standalone** (`-$2,648.31`, `SR -1.806`) and bought the May 2022 `LUNAUSDT` falling knife (`10/13` days `g72 > 0`, `mean +0.4259`, cutting `LUNA` short PnL by `-66.4%`: `+$260.38 → +$87.45`).
- **`k_corr` is inert:** active on only **`40 / 12,920` (`0.31%`)** of Selection `top30 day00` coin-days ([run_phase6a_new_edges.py:543](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6a_new_edges.py#L543)); removing it slightly improves PnL at both `1×` (`+$0.21`) and `5×` (`+$4.07`).
- **Turnover & funding:** `48.6%` of `N4_1x`'s `+$719.67` gain over `P1` is lower taker cost (`ΔTx = +$349.92`, `39.1 → 28.2 RT/yr`), while losing **`82.1%`** of `E6`'s funding income (`+$102.89 → +$18.41`; at `5×`, `+$554.58 → -$31.57`).
- **Single-month concentration (`measured`):** **`2023-03` (SVB/USDC depeg: `N4 +1.49%` vs `E6 -3.84%`, `Δ=+5.32 pp`)** accounts for **`92.3%`** of `N4_1x − E6_1x` excess log-growth (`2023-03 + 2023-06 = 158.6%`). Removing `2023-03` collapses `ΔSR(N4 − E6)` from **`+0.387` → `+0.066` (`-83%`)**; removing `2023-01` leaves `N4_1x` at `SR +1.111` (`35.4%` of `N4` log-growth).
- **Pre-training & owner `$100` failures (`measured`):** Pre-training `$10k 1×`: `N4 +$2,725.88 / SR +1.171` vs `E6 +$2,701.31 / SR +1.136` (**`+$24.57` over `21.3 mo`**). Owner **`$100 alt5_nosurv 1×`**: `N4` **loses to `E6`** in Selection (`+$6.49 / SR +0.79` vs `+$9.41 / SR +1.00`, `1,533` rejections, `avg_gross=0.091×`) **AND** Pre-training (**`-$3.14 / SR -0.485`** vs `+$9.16 / SR +0.887`, `avg_gross=0.017×`).

#### 2. `T4_xf_res` Is Turnover Damping + Constant Short Bias, Not Neural Alpha (`measured`)

- PnL decomposition (`acct_10k_top30`, Selection, `taker_1x`, `1×`): `T4` `+$2,174.42` (`price +$3,160.80`, `fund +$104.96`, `tx -$1,091.35`, `turn 33.81`) vs `P1` `+$1,971.59` (`price +$3,115.77`, `fund +$102.89`, `tx -$1,247.07`, `turn 39.13`). **`76.8%` of `T4`'s `+$202.83` gain is lower turnover (`ΔTx = +$155.72`)**; `ΔPrice = +$45.03` (`22.2%`, noise).
- Residual `δ = s_T4 − s_E6` (`mean=-0.01877`, `std=0.09012`, `rms=0.09205`, `corr(T4,E6)=0.9816`) regresses as **`δ = -0.0492·E6 - 0.01982`** (`R²=0.0661`, `corr(δ, E6)=-0.2570`), i.e., **E6 shrinkage + constant short bias**.
- **1-line counterfactual `E6 - 0.01877`** recovers **`49.4%`** of `T4`'s gain (`+$2,071.86`, `SR +1.207`); 2-param OLS `0.9508·E6 - 0.01982` recovers **`53.2%`** (`+$2,079.54`, `SR +1.210`).
- **Owner `$100 alt5_nosurv`:** `T4` **loses to BOTH anchors**: `T4_1x +$5.91 / SR +0.65` vs `P1 +$9.41 / SR +1.00`; `T4_5x +$17.65 / SR +0.53` vs `L3 +$26.44 / SR +0.63`. Paired bootstrap `T4_1x − P1`: `ΔNSR = +0.1104` (`95% CI [-0.4696, +0.6554]`, `P>0 = 63.6%`).

#### 3. Exact Multiple-Testing & `DSR(K=354/361)` (`trials.parquet`, `4,239` rows, `measured`)

- `354` sanitized Selection `net_sharpe` configs → **`var_sr_hourly = 1.27160326e-04`**.
- Expected max null Sharpe: **`SR_0_ann(K=258)=+3.0056`**, **`(K=306)=+3.0626`**, **`(K=354)=+3.1105`**, **`(K=361)=+3.1169`**.
- Exact `DSR`: `N4_5x` **`5.59%` / `5.51%`** (`SR=+1.6623`, `kurt=37.22`, `PSR(1)=96.60%`); `N4_1x` **`4.27%` / `4.21%`**; `T4_5x` **`2.94%` / `2.89%`**; `L3_5x` **`2.35%` / `2.31%`**; `T4_1x` **`2.17%` / `2.14%`**; `P1_1x` **`1.63%` / `1.60%`**; `N4_5x $100 alt5` **`1.60%` / `1.58%`**.
- **Null-noise equivalence:** Just **`K_eff = 10` independent null trials** produce **`E[max(SR_null)] = +1.6619`**, matching our single best Phase 6 variant (`N4_5x +1.6623`, `DSR(K_eff=10) = 50.02%`).

### `RT-P6-02` (**BLOCKING**) — `N1_ofi_trend` Structural Short-Beta Defect

- In [run_phase6a_new_edges.py:354-375](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6a_new_edges.py#L354-L375), `N1` omits mean subtraction on sticky `TBQV/QV` and divides by `σ_ofi(720) · √(4/L)` (treating autocorrelated flow as IID; `√(4/720)=0.0745`).
- Result (`measured`, `top30 day00`): Pre-training **`mean=-0.7819`, `median=-0.9723`, `92.9%` negative (`BTC 0.0% > 0`), `66.0% |s| > 0.9`**; Selection **`mean=-0.6199`, `median=-0.8191`, `88.5%` negative, `38.2% |s| > 0.9`**. Stage 6B `scaler_pretrain.json` confirms the same structural skew: `ofi_24h mean=-1.08064`, `ofi_168h mean=-2.53958`.

### `RT-P6-03` (`NON-BLOCKING`) — `T3` Replay Buffer Turnover-Penalty Bug

- [run_phase6b_transformer.py:1095-1103](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6b_transformer.py#L1095-L1103) samples `8` uniform + `8` recency-weighted days, sorts them, and feeds them to `compute_llog_chunk_loss` as if consecutive days.
- `measured` across `366` weekly mini-batches: **`30/366 (8.2%)`** contain duplicate days (`da == 0` phantom zero turnover); only **`5.46%`** of consecutive pairs are truly `1` day apart (`median=19.0d`, `mean=51.3d`, `p90=149.0d`, `max=475d`). Weekly loss drifts worse (`-0.00792 → -0.00302`); total `T2→T3` L2 weight shift is only `1.41%` (`head cos=0.99993`).

### `RT-P6-04` (`NON-BLOCKING`) — `T1`–`T3` Overfitting, `2×` Turnover & Objective Mismatch

- `T2` collapses **`SR +7.3314 → +0.2125` (`-97.1%`)**, `5×: +$31,555,418 → -$1,137`; `T1` collapses **`+4.8855 → -0.0098` (`-100.2%`)**. All three turn **`76.4–83.2 RT/yr`** (`$2,309–$2,554` tx drag vs `P1 $1,247`) while trailing `E6`'s gross price PnL (`+$1,962 / +$2,713 / +$3,025` vs `+$3,116`). `L_log` ([run_phase6b_transformer.py:455](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6b_transformer.py#L455)) trains on raw L1-normalized `G_max=1.0` returns without `VolNorm`, covariance shrinkage, or the `κ_b=4.0` buffer used at execution.

### `RT-P6-05` (`NON-BLOCKING`) — `P6-5X` Risk Blind Spot & `$100` `5×` Illusion

- `P6-5X` omits `P(DD≥30%)`, letting `N4_5x` (`P30 = 75.76%` base / **`97.95%` `ρ=1.0`**, `max_gross_hourly=5.171×`, `min Eq/MM=19.70×`) and `T4_5x` (`89.33% / 99.15%`, `max_gross_hourly=5.089×`) print `PASS`.
- On `$100 alt5_nosurv`, `N4_5x` (`+$86.06`, `0` liq) only averages **`0.994×` gross** (`max 2.519×`, `min Eq/MM=39.16×`, `165` rejections, worst hour `2023-06-05 15:00Z: -8.53%`), **`SOLUSDT` = `+$61.27 (71.2%)`** (`ex-top1 = +$24.79`; note `E6_5x` is `SOLUSDT +$56.48 = 213.7%`, `ex-top1 = -$30.04`), `P30 = 77.91% / 97.06%`, `DSR(354) = 1.60%`, and loses at `$10/mo` VPS (`-$55.62`).

### `RT-P6-06` (`NON-BLOCKING`) & `RT-P6-07` (`NON-BLOCKING`)

- **`RT-P6-06`:** `N2_leg_markbasis` (`20%` weight) loses **`-$4,119.71` (`SR -3.400`, `123.7 RT/yr`)**. `p_mask` ([run_phase6a_new_edges.py:389](file:///c:/Users/lgtm/Documents/trade/research/phase6/run_phase6a_new_edges.py#L389)) permits `np.isnan(f_int)` (`896` active bars total, `0` on Sel `top30 day00`).
- **`RT-P6-07`:** Minor hygiene: 6A `E6` (`panel.present`, L311) vs 6B `E6` (`panel.tradable`, L252) differ on `212` `day00 & top30` masks (`0.0` where finite); `N4` `rho_plus` uses non-overlapping `sigma_720` (`mean_abs=0.00003`, `max=0.03727`, `n=1,273`); `trials.parquet` Stage 6A stores `dsr_k306` in `dsr_running` vs prereg Sec 6 `dsr_k354` (with `dsr_k354_prov` computed under pre-6B `var_sr=1.3197e-04`); `phase6b_report.md` preserves pre-merge note; `T4`'s largest `input_proj` column norm is `tod_cos` (`0.8045`).

---

## Recommendation

1. **Do NOT promote `N4`, `T4`, or any `5×` variant** and **do NOT unlock the sealed Final slice (`>= 2023-12-18 00:00:00Z`)** on Phase 6 results.
2. **Retain `P1_e6_base` (`1×`, `DSR(354)=1.63%`, `LOW_DSR_UNVALIDATED`) or `P0_no_trade`** as the sole honest baseline (`$100` owner account still fails all paid VPS tiers under `1×`).
3. If OFI is ever re-tested in a future preregistration, fix `RT-P6-02` (causal demeaning + HAC/autocorrelation-adjusted scaling). If continual learning is ever re-tested, fix `RT-P6-03` (true sequential windows or zero out turnover across non-adjacent days).
