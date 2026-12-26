# Phase 1 Independent Clean-Start Reproduction Report

- **Independent Verifier:** Statistician (`author` never verifies own work)
- **Verification Date (UTC):** `2026-12-25` (`measured` clean-run timestamp `2026-12-25T07:06:18Z`, re-verified after `RT-P1-01` Attempt `1/3` fix & `RT-P1-05` doc sign fix)
- **Reproduction Script:** [reproduce_phase1.py](file:///c:/Users/lgtm/Documents/trade/research/phase1/reproduce_phase1.py)
- **Locked Preregistration:** [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md) (SHA-256 `DAFD9D858B472AB5CAA08C8FB4C2F8B4747384546CC6CA1A92DAAA83E1AF9520`)
- **Overall Reproduction Verdict:** **PASS** (exit code `0`; `0` mismatches; `max_float_diff = 0.0`)

---

## 1. Check-by-Check Summary

| Check | Status | Key Quantitative Result (`measured` unless labeled) |
| --- | :---: | --- |
| **1. Preregistration Lock Integrity** | **PASS** | SHA-256 exact match (`DAFD9D85...E1AF9520` across disk, `.sha256`, and expected); `5/5` seeds (`20260101..20260105`) match verbatim; `19/19` numeric constants & threshold predicates in [run_phase1_proofs.py](file:///c:/Users/lgtm/Documents/trade/research/phase1/run_phase1_proofs.py) match preregistration verbatim (`0` post-hoc edits). |
| **2. Clean-Start `pytest` Rerun** | **PASS** | Fresh subprocess (`PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`): **`62 / 62` passed** in `8.92s` (`0` failed, `0` errors) — `test_rt_data_loaders.py`: **`36`**, `test_rt_execution.py`: **`26`**. |
| **3. Clean-Start `run_phase1_proofs.py` Rerun** | **PASS** | Fresh subprocess (`PYTHONDONTWRITEBYTECODE=1`) to isolated temp dir (`ref 2026-12-25T06:53:42Z` vs `fresh 2026-12-25T07:06:18Z`): recursive comparison across **`1,137` numerics, `71` bools, `52` strings, `16` nulls** (excl. `timestamp_utc`) yields **`0` mismatches** and **`max_float_diff = 0.0`** (tol `<= 1e-12`). |
| **4a. `models.py` Purged CV & `alpha = 50,000` Audit** | **PASS** | Adversarial `1000×` OOS + boundary-bar corruption yields **`0.0`** diff on `coef_`, `intercept_`, `alpha_by_horizon_`, `scaler_`, `resid_quantiles_`, and `cv_mse_by_horizon_` on both Test 1 and Test 2. Confirmed `alpha = 50,000` is legitimate shrinkage under low `N_eff` (`~711–766` at `h=4h`), NOT an OOS leak (details Sec 2). |
| **4b. `research/trials.parquet` Integrity** | **PASS** | Phase 1 pollution = **`0` rows** (at Phase 1 close the header-only ledger had `0` data rows; post-migration `check_4b_trials_ledger` validates canonical schema + `0` Phase 1 rows; later-phase rows are out of Phase 1 scope). |
| **4c. `attempt_log.md` Audit** | **PASS** | Preserves honest initial Attempt 0 FAILs (`RT-P0-10` patch bug `1,296` vs `1,584`; `Test 1: FAIL 3/4`; `Test 2: FAIL 3/5`); max attempt = **`1/3`** (`<= 3` cap). |
| **4d. Sealed-Slice & Phase 2 Prohibition Audit** | **PASS** | Runtime `assert_unsealed`: `2023-12-17 23:59:59.999Z` allowed; `2023-12-18 00:00:00.000Z` & `2026-11-30 23:00:00.000Z` raise `SealedSliceError`. `run_phase1_proofs.py` imports `0` `data_loader` modules and references `0` cache/zip/CSV/Parquet reads. `data_loader.py` enforces `7` `assert_unsealed(` calls with `0` non-docstring sealed-date literals. Zero unexpected files reference `>= 2023-12-18`. |
| **4e. `synthetic.py` Realism & `$100` VPS Check** | **PASS (Flagged)** | Honest realism caveats verified & documented in Sec 3 (Test 2 gross SR `+5.72` vs real crypto; `net_sharpe_10k_0mo` L95 `-0.41`; `$100` `alt5` loses at `$5/mo` and `$20/mo` VPS). |
| **4f. Independent Math & Cache Spot-Checks** | **PASS** | Closed-form `BE_SR_log` (`52×/yr` `$5/mo` `15.3 bp` = `3.4978`, `104×/yr` = `3.8956`, `260×/yr` = `5.0890`, `$2/mo` elec delta = `+1.2000`), `BTCUSDT` `Decimal` `qMin = 99.31070`, and local unsealed daily patch cache = **`94` `.zip` files** under `data/cache/1h_daily_patch/<SYMBOL>/`. |
| **4g. `RT-P1-01` Independent Regression Check** | **PASS** | (a) Cross-epoch `p_bar` jump `100 → 200` (`contract_epoch` `0 → 1` at `t=30`) returns **`NaN`** for all cross-epoch targets across `h ∈ {1, 4, 24}` while same-epoch boundary targets remain finite. (b) Sparse `5`-bar `22h`-gap fixture (`burn_in_hours=60`) stays in `epoch 0` and yields `burn_in_ok = [False, False, False, False, False]`; dense `61h` control yields `idx 59 = False, idx 60 = True`. |

### Exact `pytest` Class Breakdown (`measured`, `62 / 62` passed)
- [test_rt_data_loaders.py](file:///c:/Users/lgtm/Documents/trade/research/phase1/test_rt_data_loaders.py) (`36`): `TestRTP004ContractEpochs` (`12`), `TestRTP005SplitsAndSealGuard` (`11`), `TestRTP009FundingLoader` (`4`), `TestRTP010PatchRecencyAndFrozen` (`4`), `TestFeaturesAndLeakageAudits` (`5`).
- [test_rt_execution.py](file:///c:/Users/lgtm/Documents/trade/research/phase1/test_rt_execution.py) (`26`): `TestRTP006` (`5`), `TestRTP007` (`3`), `TestRTP008` (`16`), `TestPositionRuleInvariants` (`2`).

---

## 2. Independent Audit of `models.py` Purged Blocked CV & `alpha = 50,000`

### 2.1 Zero OOS Leakage Confirmed
- Training horizon boundary cutoff (`_causal_train_time_mask`, `strict_pbar_buffer=True`): `offset = horizon + 2`, so the latest valid train bar is `train_end - h - 2`, ensuring `P_bar_{t+h}` (`+1..+5m`) never reads past `train_end - 1`.
- Internal CV purge gap (`_select_alpha_blocked_cv`): `purge = int(h) + 2` bars excluded on **both** sides of each chronological validation fold inside `[0:train_end]`.
- Scaler fit (`_fit_scaler(X_arr[:t_end], t_end)`): strictly inside `[0:train_end]`. *(Minor intra-train hygiene note: the scaler is fit once on full `[0:train_end]` prior to splitting the 4 internal CV folds, creating minor intra-train standardization coupling between CV-train and CV-val folds; zero OOS leak.)*
- **Adversarial perturbation test:** Multiplying `X[train_end:]` by `1000× + 777`, `y[train_end:]` by `-1000× + 555`, and setting boundary targets `[train_end - h - 1 : train_end]` to `99999.0` produced exact **`0.0`** difference across all fitted attributes on both `SEED_NULL` and `SEED_PLANTED`.

### 2.2 Why CV Selected `alpha = 50,000` (Upper Grid Edge) on All 3 Horizons
Diagnostic re-fit strictly inside `[0:train_end]` using an extended grid (`10` .. `1,000,000`, `measured`):

| World | Horizon | `N_nom` rows | `ρ̄` | `N_cs_eff` | `N_t_eff` (Bartlett) | Joint `N_eff` | Shrink `N_tr/(N_tr+50k)` | CV MSE @ `10` | CV MSE @ `50k` | Ext. Best `α` | CV MSE @ Ext. Best | `ΔMSE` beyond `50k` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test 1 (Null) | `h=1` | `21,340` | `0.638` | `1.48` | `1,929` | `2,863` | `0.242` | `1.06783` | `1.06314` | `1,000,000` | `1.06248` | `0.00066` |
| Test 1 (Null) | `h=4` | `21,310` | `0.683` | `1.40` | `548` | `766` | `0.242` | `1.15947` | `1.14962` | `1,000,000` | `1.14829` | `0.00133` |
| Test 1 (Null) | `h=24` | `21,110` | `0.704` | `1.36` | `100` | `136` | `0.240` | `1.25563` | `1.24665` | `1,000,000` | `1.24292` | `0.00374` |
| Test 2 (Planted) | `h=1` | `21,340` | `0.627` | `1.51` | `1,772` | `2,668` | `0.242` | `1.05373` | `1.04813` | **`100,000`** | `1.04807` | `0.00006` |
| Test 2 (Planted) | `h=4` | `21,310` | `0.664` | `1.43` | `496` | `711` | `0.242` | `1.14231` | `1.12490` | `1,000,000` | `1.12394` | `0.00096` |
| Test 2 (Planted) | `h=24` | `21,110` | `0.636` | `1.49` | `82` | `122` | `0.240` | `1.10637` | `1.07593` | **`100,000`** | `1.07554` | `0.00039` |

*(Where `N_cs_eff = N / (1 + (N - 1) ρ̄)`, `N_t_eff` uses a Bartlett kernel with `max_lag = 168h` on the equal-weighted cross-sectional mean target series, and `F = 14` standardized features.)*

**Statistical Interpretation:**
- Nominal `~21,300` rows drastically overstates information content: `ρ̄ ≈ 0.63–0.70` collapses `N = 10` coins to **`N_cs_eff ≈ 1.36–1.51`** independent assets, and overlapping `h`-bar returns collapse `~2,130` hours to **`N_t_eff ≈ 496–548`** (`h=4`) and **`82–100`** (`h=24`). Joint `N_eff` is **`~711–766` at `h=4h`** (`~122–136` at `h=24h`).
- Per CV fold, `diag(X^T X) ≈ N_tr ≈ 16,000`, so `alpha = 50,000` yields shrinkage factor `≈ 0.24` (`~76%` shrinkage toward zero) — **textbook optimal** for low-SNR (`R^2 ≈ 0.005–0.007`) regression with `F = 14` features and strong cross-coin/temporal dependence.
- In Test 1 (Null), CV MSE decreases monotonically toward `alpha → ∞` (expected when true `β = 0`).
- In Test 2 (Planted), `h=1` and `h=24` hit clean **interior CV minima at `alpha = 100,000`** (rising again at `200k–1M`), while `h=4` improves only `0.00096` MSE past `50,000`.
- **Phase 2 recommendation (no Phase 1 code change):** Expand `CV_ALPHA_GRID` upper bound to `1e6` (and consider fitting the scaler inside each CV fold) before running Phase 2 real-data baselines.

---

## 3. Realism & Economic Viability Caveats (`synthetic.py` Test 1 vs Test 2)

1. **Test 2 gross Sharpe is unrealistically high relative to live crypto:** On `SEED_PLANTED`, `oracle_oos_h4_ic = +0.0820` (`measured`, `assumed` synthetic DGP) yields model OOS `h4_ic = +0.0584` (one-sided 95% lower bound `+0.0124`) and **`10,000 USDT` gross Sharpe = `+5.72`** (`L95 = +2.71`, `measured`). Typical live crypto hourly cross-asset/momentum edges are substantially weaker.
2. **Even with gross SR `+5.72`, net Sharpe CI still crosses zero on 90d OOS:** After VIP 0 taker fees (`5.0 bps/side`, `sourced` Binance) + spread + rounding + funding (`funding_usdt = -$169.44` on `$10k`, i.e. **`+$169.44` funding RECEIVED**, positive credit per `RT-P1-05` sign convention), `Test 2` `10,000 USDT` (`$0/mo`) achieves **net Sharpe = `+2.66` with one-sided `95%` lower bound `-0.41` (`p_le0 = 0.084`)** (`measured`). Preregistered check `2e` passed on **point** net log growth (`+0.557` at `$0/mo`, `+0.552` at `$5/mo`), consistent with `phase1_preregistration.md` Sec 5.3.
3. **`$100 USDT` (`alt5`) loses money on paid VPS even on this strong synthetic signal (`measured`):**
   - `$0/mo` local PC: **`+$11.05` (`+11.05%`)**, net SR `+2.26`, `BE_SR_log = 3.19`
   - `$2/mo` local PC electricity: **`+$5.06` (`+5.06%`)**, net SR `+1.02`, `BE_SR_log = 4.34`
   - **`$5/mo` VPS: `-$3.94` (`-3.94%`)**, net SR `-0.83`, `BE_SR_log = 6.05`
   - `$10/mo` VPS: **`-$18.93` (`-18.93%`)**, net SR `-3.93`, `BE_SR_log = 8.91`
   - **`$20/mo` VPS: `-$48.92` (`-48.92%`)**, net SR `-10.12`, `BE_SR_log = 14.63`
   This confirms Round 1 & Phase 0 findings: fixed VPS costs dominate `100 USDT` economics independent of pipeline correctness.
4. **Funding realism after Attempt `1/3` fix (`RT-P1-05` sign clarified):** In `run_phase1_proofs.py` (`bar_net = gross - (rounding + fees + spread + funding)`), positive `funding_usdt` is funding paid and **negative `funding_usdt` is funding RECEIVED (profit)**. Post-fix (`fund_mean = 0.0`, `funding_sigma = 0.000022/h`, `assumed`), `10,000 USDT` 90d `funding_usdt` is **`-$132.55`** (Test 1, i.e., **`+$132.55` received**) and **`-$169.44`** (Test 2, i.e., **`+$169.44` received**) — modest funding credit rather than the spurious `10×` static short-carry edge caught in Attempt 0.
5. **Fixed-cost modeling note:** Per `run_phase1_proofs.py` (`fixed_cost_mode = "post_hoc_outside_dynamic_sizing"`), monthly VPS/electricity drags are subtracted post-hoc from the base `$0/mo` dynamic equity path rather than compounding equity drawdown into intra-window position sizing (acceptable for Phase 1 proof; noted for exact ruin modeling in Phase 2+).

---

## 4. Exact Clean-Start Rerun Command

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .venv\Scripts\python.exe research/phase1/reproduce_phase1.py
```

Exit code: **`0`** (`overall_pass: true`).
