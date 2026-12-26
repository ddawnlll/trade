# Phase 11 Independent Verification Report — 'The House' (`phase11_house_lev_asym`)

- **Generated (UTC):** `2026-12-26T11:46:27.773339+00:00` (`elapsed 99.7s`)
- **Verifier:** Independent Statistician (`verify_phase11.py`, Author ≠ Verifier)
- **Overall Tally:** **`16 PASS / 0 FAIL / 5 WARN`** (`21` checks, `measured`)
- **Prereg SHA-256:** `EAB70C3718A423DDF26E6D780726D115EE0B38FD0660415E22B9798250FC2B30` (`PASS`)
- **Ledger State:** `7,911` rows × `15` cols (`P11-7048..P11-7911`, **`K_nominal = 762`**, **`K_audit_base = 769`**, **`K_audit_grid = 772`**)
- **Gate Outcome:** **`P11-HOUSE-SAFETY = 0/12`**, **`P11-HOUSE-EDGE = 0/12`**, **`P11-1X-PROMO = 0/4`**, **`P11-10PCT-10K = 0/16`**, **`P11-10PCT-100 = 0/16`** (valid negative result — no tradable House edge found on Selection OOS).

## 1. Check Matrix (`PASS / FAIL / WARN`)

| ID | Check | Status | Measured Detail |
| :--- | :--- | :---: | :--- |
| `1a` | Preregistration SHA-256 lock | **`PASS`** | actual=EAB70C3718A423DDF26E6D780726D115EE0B38FD0660415E22B9798250FC2B30, sha_file_match=True, expected_match=True, json_match=True |
| `2a` | Hard seal & signals_phase11.npz bounds | **`PASS`** | panel_max=1702854000000, npz_max=1702771200000, cutoff=1702857600000, bad_sig=[], bad_rm=[], n_sig_keys=12, n_rm_keys=4 |
| `2b` | Zero OI features & zero live order/key code | **`PASS`** | panel_oi=[], code_oi_hits=[], live_key_hits=[] |
| `2c` | Pre-train internal 7d purge & label horizon bound | **`PASS`** | train_days=485, val_days=148, gap_h=192.0, indep_max_end=1665273600000, meta_max_end=1665273600000, PRETRAIN_LAST_H24_MS=1665352800000 |
| `3a` | Exact 0.0 same-epoch isolation (shock=999, fixes P10 WARN 3c) | **`PASS`** | d_mean=0.0, d_std=0.0, d_sum=0.0, d_cnt=0 (epoch 1 after shock=999 in epoch 0) |
| `3b` | ATR_24 exact 0.0 same-epoch isolation (shock=999) | **`PASS`** | max|Δ ATR_24[epoch1]|=0.0 |
| `3c` | Future-perturbation causality (features_16 + ATR_24) | **`PASS`** | t_cut=25728, d_atr_fut=0.0, nan_match=True, d_raw_fut=0.0, d_std_fut=0.0 |
| `3d` | StopConfig tie-break, gap-through, BE+0.15R, 2x slip, CPPI & net-cap | **`PASS`** | err_tie=0.0e+00, err_gl=0.0e+00, err_gs=0.0e+00, err_be=0.0e+00, slip_ratio=2.000, cppi_ok=True, cap_ok=True |
| `4a` | trials.parquet exact schema, rows, IDs, K counts & NaN audit | **`PASS`** | shape=(7911, 15), dup_ids=0, dup_rows=0, p11_rows=864, id_match=True, K=762/769/772, p11_nan=0, sel_sr_nan=0 |
| `4b` | trials.parquet vs JSON parity (864 rows) & 96-row conservation | **`PASS`** | max|pq-json|=0.000e+00, max_json_cons=1.146e-10 USDT |
| `5a` | 11 independent BacktestEngine replays (ΔPnL, conservation, ablations) | **`PASS`** | max|ΔPnL|=0.000e+00, max|ΔLogG|=0.000e+00, max|ΔNSR|=0.000e+00, max_cons=1.123e-10 USDT, max|Δex23-03|=0.000e+00, max|ΔexSOL|=0.000e+00 |
| `6a` | Independent var_sr_hourly, DSR(762/769/772) & PSR(K=1) | **`PASS`** | var_sr_h=1.504515975425e-04 (|Δ|=0.00e+00), max|ΔDSR|=0.00e+00, max|ΔPSR1|=0.00e+00 |
| `6b` | Gambler anchors (N4/M10b/C3 x 4 tiers) & P1 replay | **`PASS`** | max|ΔPnL|=0.00, max|ΔSR|=0.000, max|ΔDD|=0.00, P1_pnl=+1971.55 |
| `6c` | Paired B=10,000 168h circular block bootstraps (9 pairs) | **`PASS`** | max|Δboot|=0.000e+00, H2_1x-H1 p=0.1793, H2_1x-C3 p=0.9657 |
| `6d` | Dual -30% crash tests & all 4 gate audits (16 variants) | **`PASS`** | crash_mismatches=[], gate_mismatches=[]; SAFETY=0/12, EDGE=0/12, 1X-PROMO=0/4, 10PCT-10K=0/16, 10PCT-100=0/16 |
| `7a` | Independent NautilusTrader 1.231.0 parity (2/2, p_fill incl. stops) | **`PASS`** | H2_1x: custom=$+138.55 vs NT=$+138.55 (0.006%, 422 fills); H2_5x: custom=$+135.10 vs NT=$+135.02 (0.060%, 420 fills) |
| `8a` | H3_house_sft trading collapse & H2/H3 ev_thresh calibration floor | **`WARN`** | H3 nonzero frac Sel={'1x': 0.0, '2x': 0.0, '3x': 0.0, '5x': 0.0004}; H3_1x n_trades=2 (0 SL exits, -$29.52); H2/H3 ev_thresh=[0.0,0.0,0.0], val_score=-1e9 (all 3 seeds failed internal Val threshold filter) |
| `8b` | H4_house_ppo stop-out drift, single-seed dominance & pinned rm_H4=1.0 | **`WARN`** | H4 best_iter=[0, 0, 10] (2/3 seeds stayed at iter 0); identical nonzero_frac=0.2206 across tiers; stop_exits={'1x': 5550, '2x': 5549, '3x': 5554, '5x': 5557}; rm_H4 min=max=1.0 (std=0.0) because deterministic risk_mult is excluded from PPO log-prob and KL-anchored to 1.0 |
| `8c` | H1_house_rule stop-out whipsaw vs unstopped C3 anchor | **`WARN`** | H1_1x stop_exits=2068 -> PnL=$-492.50 (NSR=-0.569, DD=8.56%) vs unstopped C3_1x PnL=$+3114.11 (NSR=+1.767); ΔPnL=$-3606.61 |
| `8d` | H2_house_lgbm regime fragility (ex-2023-03, taker_2x) & DSR <= 0.07% | **`WARN`** | H2 ex-2023-03 LogG={'s12': -0.00039, 'lev2x_s24': -0.00089, 'lev3x_s36': -0.00129, 'lev5x_s60': -0.00168} (negative at 1x-5x); taker_2x LogG={'s12': 0.00733, 'lev2x_s24': -0.00175, 'lev3x_s36': -0.00377, 'lev5x_s60': -0.00885} (negative at 2x-5x); max DSR(762)=0.07% (<<95%) |
| `8e` | phase11_report.md omits several Sec 4.8 disclosure tables | **`WARN`** | omitted_sections_or_cols=['Gambler', 'Bootstrap', 'Paired', 'Abstention', 'min_eq_mm'] (all underlying values present in phase11_results.json) |

## 2. Independent Backtest Replay Table (`11` Selection Configs)

| Variant | Track | Cost | Replayed Net PnL (`$`) | `\|ΔPnL\|` (`$`) | Conservation (`USDT`) | SL Exits |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `H1_house_rule_s12` | `acct_10k_top30` | `taker_1x` | `$-492.50` | `$0.000e+00` | `1.123e-10` | `2068` |
| `H1_house_rule_lev5x_s60` | `acct_10k_top30` | `taker_1x` | `$-1,206.26` | `$0.000e+00` | `6.821e-12` | `2068` |
| `H2_house_lgbm_s12` | `acct_10k_top30` | `taker_1x` | `$+138.55` | `$0.000e+00` | `1.074e-11` | `179` |
| `H2_house_lgbm_lev2x_s24` | `acct_10k_top30` | `taker_1x` | `$+78.78` | `$0.000e+00` | `1.154e-11` | `181` |
| `H2_house_lgbm_lev5x_s60` | `acct_10k_top30` | `taker_1x` | `$+135.10` | `$0.000e+00` | `1.387e-11` | `179` |
| `H3_house_sft_s12` | `acct_10k_top30` | `taker_1x` | `$-29.52` | `$0.000e+00` | `7.283e-13` | `0` |
| `H4_house_ppo_s12` | `acct_10k_top30` | `taker_1x` | `$-1,217.15` | `$0.000e+00` | `6.503e-11` | `5550` |
| `H4_house_ppo_lev5x_s60` | `acct_10k_top30` | `taker_1x` | `$-2,564.71` | `$0.000e+00` | `6.003e-11` | `5557` |
| `H2_house_lgbm_s12` | `acct_100_alt5_nosurv` | `taker_1x` | `$+1.29` | `$0.000e+00` | `9.326e-15` | `4` |
| `H2_house_lgbm_lev5x_s60` | `acct_100_alt5_nosurv` | `taker_1x` | `$+4.56` | `$0.000e+00` | `1.066e-14` | `26` |
| `H2_house_lgbm_s12` | `acct_10k_top30` | `taker_2x` | `$+86.91` | `$0.000e+00` | `1.185e-11` | `179` |

## 3. Independent `DSR(762/769/772)` & `PSR(K=1)` (`$10k top30_pit`, `taker_1x`)

- **Independent `var_sr_hourly`:** `1.504515975425e-04` (`|Δ| = 0.00e+00` vs JSON, `measured`)
- **Hurdle `SR0_ann`:** `762: 3.6473`, `769: 3.6503`, `772: 3.6516` (`measured`)

| Variant | `DSR(762)` | `DSR(769)` | `DSR(772)` | `PSR(K=1)` |
| :--- | ---: | ---: | ---: | ---: |
| `H1_house_rule_s12` | `0.0003%` | `0.0003%` | `0.0003%` | `27.02%` |
| `H1_house_rule_lev5x_s60` | `0.0003%` | `0.0003%` | `0.0003%` | `27.18%` |
| `H2_house_lgbm_s12` | `0.0697%` | `0.0689%` | `0.0685%` | `83.57%` |
| `H2_house_lgbm_lev2x_s24` | `0.0136%` | `0.0134%` | `0.0134%` | `62.90%` |
| `H2_house_lgbm_lev5x_s60` | `0.0107%` | `0.0106%` | `0.0105%` | `60.25%` |
| `H3_house_sft_s12` | `0.0003%` | `0.0003%` | `0.0003%` | `34.61%` |
| `H4_house_ppo_s12` | `0.0000%` | `0.0000%` | `0.0000%` | `2.60%` |
| `H4_house_ppo_lev5x_s60` | `0.0000%` | `0.0000%` | `0.0000%` | `2.63%` |

## 4. Independent Paired `168h` Block Bootstraps (`B = 10,000`, `SEED_P11_BOOT = 20261111`)

| Comparison (`A - B`) | `Δ LogG (/yr)` | `95% CI` | `p_one_sided (A > B)` |
| :--- | ---: | :---: | ---: |
| `H2_house_lgbm_s12-H1_house_rule_s12` | `+0.05443` | `[-0.0677, +0.1736]` | `0.1793` |
| `H2_house_lgbm_lev5x_s60-H1_house_rule_lev5x_s60` | `+0.12024` | `[-0.1582, +0.3911]` | `0.1883` |
| `H3_house_sft_s12-H1_house_rule_s12` | `+0.04027` | `[-0.0806, +0.1567]` | `0.2415` |
| `H4_house_ppo_s12-H1_house_rule_s12` | `-0.06715` | `[-0.2324, +0.0869]` | `0.8036` |
| `H4_house_ppo_s12-H3_house_sft_s12` | `-0.10742` | `[-0.2145, +0.0063]` | `0.9672` |
| `H2_house_lgbm_s12-P1` | `-0.14075` | `[-0.4037, +0.1192]` | `0.8537` |
| `H2_house_lgbm_s12-N4` | `-0.19020` | `[-0.4383, +0.0456]` | `0.9424` |
| `H2_house_lgbm_s12-C3` | `-0.21796` | `[-0.4688, +0.0153]` | `0.9657` |
| `H1_house_rule_s12-C3` | `-0.27239` | `[-0.4619, -0.0828]` | `0.9980` |

## 5. Independent NautilusTrader `1.231.0` Parity (`p_fill`, incl. Intrabar Stops)

| Variant | Custom PnL (`$`) | NT Reconciled (`$`) | `Δ` (`$`) | `Δ` (`%`) | NT Fills | Parity `<= 5%` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `H2_house_lgbm_s12` | `$+138.55` | `$+138.55` | `$-0.0079` | `0.006%` | `422` | `PASS` |
| `H2_house_lgbm_lev5x_s60` | `$+135.10` | `$+135.02` | `$-0.0810` | `0.060%` | `420` | `PASS` |

## 6. Key Honest `WARN` Explanations & Methodological Notes

1. **Phase 10 `WARN 3c` resolved (`PASS 3a`):** `_rolling_epoch_mean_std` and `_rolling_epoch_sum_count` in `src/trade/signals/factors.py` now reset `np.cumsum` per contiguous `contract_epoch` run, yielding exact **`0.0`** float64 drift even at `shock = 999`.
2. **`H3_house_sft` collapse (`WARN 8a`):** All 3 seeds had `ev_thresh = 0.0` and `val_score = -1e9` on internal `Val` (no threshold passed the minimum activity/score filter). On Selection, `h3_nonzero_frac_sel` was `0.0` at `1×–3×` (`H3_1x`: `2` trades, `0` SL exits, `$-29.52`) and `0.0004` at `5×` (`$-829.99`). Similarly, all 3 `H2_house_lgbm` seeds had `ev_thresh = 0.0` and `val_score = -1e9`.
3. **`H4_house_ppo` drift & pinned `rm_H4 = 1.0` (`WARN 8b`):** Seeds `20261101` and `20261102` stayed at `best_iter = 0`, while seed `20261103` selected `best_iter = 10` (`val_logg = -1.612`, `val_dd = 0.589`), driving an identical `0.2206` nonzero fraction across all 4 tiers and `5,549–5,557` stop-out exits (`$-1,217.15` to `$-2,564.71`). In `train_house_ppo_seed`, `risk_mult` is deterministic (excluded from the Gaussian action log-prob `lp`) and KL-regularized to `ref_o['risk_mult'] == 1.0`, giving exact zero policy gradient (`rm_H4 min = max = 1.0`, `std = 0.0`).
4. **`H1_house_rule` stop-out whipsaw (`WARN 8c`):** Adding `StopConfig` (`2.0×ATR` SL, `BE+0.15R`, `2.5×ATR` trail, `24h` cooldown, `2×` stop slip) and `|s| >= 0.25` abstention to `C3` caused `2,068` stop-out exits at `1×`, dropping Selection PnL from **`+$3,114.11` (`NSR +1.767`)** to **`$-492.50` (`NSR -0.569`)** (`-3,606.61` delta).
5. **`H2_house_lgbm` fragility & DSR (`WARN 8d`):** Though `H2_1x` was the only positive-PnL House variant at `$10k` (`+$138.55`, `+0.10%/mo`, `NSR +0.854`, `DD 1.15%`, `179` SL exits, `NT parity 0.006%`), its `ex-2023-03` log-growth is slightly negative across **`1×–5×`**, `taker_2x` is negative across **`2×–5×`**, and `DSR(762/769/772) <= 0.07%` (`<< 95%`, `61.57` independent `168h` blocks, `N_eff = 1.41` at `ρ = 0.7` `assumed`).
6. **Report table completeness (`WARN 8e`):** `phase11_report.md` omits printed Gambler anchor, paired bootstrap, and several Sec 4.8 columns (`abstention_pct`, `min_eq_mm_ratio`), though all values exist in `phase11_results.json`.

## 7. Number Provenance

- All backtest PnLs, Sharpes, drawdowns, DSR/PSR values, bootstrap p-values, conservation errors, and NT parity metrics are **`measured`** from local execution.
- Binance VIP 0 taker fee (`5 bps/side`) is **`sourced`** ([binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule)).
- Cross-coin correlation `ρ = 0.7`, `StopConfig` multipliers, seeds, and `10%/mo` target are **`assumed`** locked pre-registration constants.

## 8. Reproducible Command

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .venv\Scripts\python.exe research/phase11/verify_phase11.py
```
