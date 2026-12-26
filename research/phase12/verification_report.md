# Phase 12 Independent Verification Report (`phase12_c3_house_ppo`)

- **Verified (UTC):** `2026-12-26T16:08:10.569128+00:00` (`elapsed 109.8s`)
- **Checks:** `13 PASS / 0 FAIL / 0 WARN`
- **Goal target `P12-GOAL-9`:** **`MISS`** (no variant hits >=9.0%/mo with all hard constraints)
- **Closest hard-safe candidate:** `K2_c3_intervals_ppo_lev2x_s24` at `3.9144`%/mo
- **Nautilus parity:** `K2_c3_intervals_ppo_s12` Δ=0.008%; `K4_c3_full_ppo_nocppi_lev7x_s84` Δ=0.009% (both <=5%)

## Checks

| ID | Check | Status | Detail |
| :--- | :--- | :---: | :--- |
| `1` | Preregistration SHA-256 lock | **PASS** | actual=D1DBA4780C604CCC9B4203781BE49060AD7B55B709EE801BC38D513C19581903 file=D1DBA4780C60 expected_match=True json_match=True |
| `2a` | Research-only safety flags | **PASS** | LIVE_ORDERS_DISABLED=True |
| `2b` | Hard seal, zero OI & zero live-order code | **PASS** | panel_max=1702854000000 cutoff=1702857600000 oi_hits=[] key_hits=[] |
| `3a` | signals_phase12.npz bounds/finiteness & hard seal | **PASS** | keys=50 max_day_ts=1702771200000 < cutoff; bad=[] |
| `3b` | Initial/final checkpoints & logged state hashes | **PASS** | 6 seeds x (initial+walkfinal); mismatches=[]; resume_ckpt_used=True |
| `4` | Trials ledger (+864, IDs, metric values, prior rows intact) | **PASS** | rows=8775 p12=864 matched=864 K=762->858/865/868 bad=[] |
| `5` | Walk-forward 30d schedule, label maturity/embargo & pool disjointness | **PASS** | 6 seeds x 14 updates verified; expected_updates=14; bad=[] |
| `6a` | Raw future-perturbation feature causality | **PASS** | max\|Δ x_raw[:993]\|=0.0 |
| `6b` | Walk-forward future-perturbation replay (2 updates, K2 seed1) | **PASS** | cut_day=741 n_updates=2 hashes_equal=True max\|Δlog\|=0.0 |
| `7` | Independent BacktestEngine replays (3 configs) & conservation | **PASS** | max\|Δpnl\|=0.000e+00 max_cons=1.601e-10 bad=[] |
| `8` | Independent DSR(858/865/868) recomputation over 96 configs | **PASS** | prior_K=762 var_sr_h_match=True mismatches=0 |
| `9` | Gate/goal recomputation (MISS, closest safe) & Nautilus parity | **PASS** | goal=MISS hits=[] hard_safe=8 closest=(3.914433659692129, 'K2_c3_intervals_ppo_lev2x_s24') bad=[] nt_bad=[] |
| `10` | C1-C4/H1-H4 presets & Phase 11 artifacts preserved | **PASS** | c3/h1/h2/h3/h4 presets present with original family/sigma/g_max; phase11 checkpoints present |

## Independent Replays

| Variant | Track | Cost | Replayed PnL ($) | |Δ PnL| | Conservation err |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `K2_c3_intervals_ppo_lev2x_s24` | `acct_10k_top30` | `taker_1x` | `+7,229.47` | `0.000e+00` | `7.276e-11` |
| `K4_c3_full_ppo_nocppi_lev7x_s84` | `acct_10k_top30` | `taker_1x` | `+40,419.33` | `0.000e+00` | `1.601e-10` |
| `K2_c3_intervals_ppo_s12` | `acct_100_alt5_nosurv` | `taker_1x` | `+7.26` | `0.000e+00` | `6.013e-13` |

## C3 / H4 Comparison (`$10,000 top30_pit`, `taker_1x`)

| Strategy | Net PnL ($) | Mo Comp (%) | Net SR | Max DD (%) | P30_base |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `C3 raw 1x` | `+3,114.11` | `+1.93` | `+1.767` | `10.31` | `—` |
| `H1_house_rule 1x` | `-492.50` | `-0.36` | `-0.569` | `8.56` | `—` |
| `H2_house_lgbm 1x` | `+138.55` | `+0.10` | `+0.854` | `1.15` | `—` |
| `H4_house_ppo 1x` | `-1,217.15` | `-0.91` | `-1.839` | `13.56` | `—` |
| `H4_house_ppo 2x` | `-1,666.46` | `-1.28` | `-1.678` | `18.95` | `—` |
| `H4_house_ppo 5x` | `-2,564.71` | `-2.07` | `-1.803` | `30.16` | `—` |
| `K1_c3_house_static_s12` | `+3,242.59` | `+2.00` | `+1.830` | `8.77` | `0.0000` |
| `K2_c3_intervals_ppo_s12` | `+3,251.90` | `+2.01` | `+1.830` | `8.68` | `0.0000` |
| `K2_c3_intervals_ppo_lev2x_s24` | `+7,229.47` | `+3.91` | `+1.876` | `15.67` | `0.0076` |
| `K3_c3_full_ppo_s12` | `+3,217.20` | `+1.99` | `+1.818` | `8.65` | `0.0000` |
| `K4_c3_full_ppo_nocppi_lev5x_s60` | `+23,774.65` | `+8.97` | `+1.882` | `36.58` | `0.6654` |
| `K4_c3_full_ppo_nocppi_lev7x_s84` | `+40,419.33` | `+12.10` | `+1.943` | `46.78` | `0.9593` |

## Honest Limitations
- `P12-GOAL-9` is **MISS**: no locked variant reached +9.0%/mo compounded net return with `P30_base < 5%`, positive `taker_2x`, positive `ex-SOL`, positive `ex-2023-03`, zero correlated ruin and zero liquidations.
- The best monthly variant `K4_c3_full_ppo_nocppi_lev7x_s84` (`+12.10%/mo`) fails hard risk (`P30_base=0.9593`, adversarial -30% crash ruin), so it is not an acceptable goal solution.
- Closest hard-safe candidate `K2_c3_intervals_ppo_lev2x_s24` reaches `+3.91%/mo` (`P30_base=0.0076`, `DSR(858)=2.41%`); PPO walk-forward gain vs K1/C3 is not statistically significant (`p_vs_K1=0.102`, `p_vs_C3=0.463`).
- `train_meta.json` records `resume_ckpt_used=true`: initial checkpoints were resumed from the aborted identical-prereg run; walk-forward schedule reproduction for K3 seed 20261201 matched the logged final SHA-256 (`217f8a9f...c6772`) and accepted flags exactly.
- Selection evaluation used cached per-config results after the initial evaluation pass completed; all 96 configs were recomputed with the same deterministic engine and 3 independent replays matched to <1e-6.
