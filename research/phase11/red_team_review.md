# Phase 11 Independent Red Team Review — "The House" (`phase11_house_lev_asym`)

- **Date (UTC):** `2026-12-26`
- **Role:** Independent Red Teamer (strict isolation: `research/round1/*`, `docs/DECISIONS.md`, and council transcripts NOT read; zero reads/stats on sealed final slice `>= 1702857600000`).
- **Code / Integrity Verdict:** **`BLOCKED`** — **`3` code/design `BLOCKING` bugs** (`RT-P11-01`, `RT-P11-02`, `RT-P11-03`).
- **Promotion / Final-Slice Unlock Verdict:** **`BLOCKED` / `DO NOT PROMOTE`** — **`1` statistical `BLOCKING` finding** (`RT-P11-04`: `H2_house_lgbm_s12` is a single `min_notional`/cooldown artifact on the `2023-03-12` SVB/USDC depeg bottom; `0/16` pass `10%/mo`, `0/12` pass `P11-HOUSE-SAFETY`, `0/4` pass `P11-1X-PROMO`, `0/12` pass `P11-HOUSE-EDGE`). **Final slice (`>= 2023-12-18 00:00:00Z`) remains SEALED.**
- **Existing Test Suite (`measured`):** `tests/test_phase11_house.py` → `7 passed` (`20s`).
- **Data Labels:** Every number below is labeled `measured`, `sourced`, or `assumed`.

---

## Summary Table (`RT-P11-01` .. `RT-P11-11`)

| ID | Severity | Target | Key Finding |
| :--- | :---: | :--- | :--- |
| `RT-P11-01` | **`BLOCKING`** | `house_rl_transformer.py:881-922`, `h4_ppo_seed*.pt` | `H4` `risk_mult_head` gets **exact `0.0` gradient** (`rm_H4 === 1.000000`); `2/3` PPO seeds reverted to zero-init RL heads (`best_iter=0`). |
| `RT-P11-02` | **`BLOCKING`** | `run_phase11_house.py:513`, `house_rl_transformer.py:708` | `env_t_eval` masks `H4` Selection rollouts using `max_hold_h=168` `valid_long & valid_short` (peeks `t+6d` future validity). |
| `RT-P11-03` | **`BLOCKING`** | `src/trade/engine/paper.py:134-141` | `PaperTradingEngine` silently accepts `h1_house_rule`..`h4_house_ppo` and runs `E6` instead (missing `NotImplementedError` guard). |
| `RT-P11-04` | **`BLOCKING`** | `H2_house_lgbm_s12..5x` (`phase11_results.json`) | `H2_1x` beat `H2_2x` solely because `$20 min_notional` rejected `ETCUSDT` on `03-11`, skipping cooldown and catching `+$146.57` (`105.8%` of total) on `03-12`. `ex-2023-03 < 0` on ALL 4 tiers. |
| `RT-P11-05` | `NON-BLOCKING` | `src/trade/engine/house_rl_env.py:253-274` | `HouseCryptoPerpEnv.step()` double-charges entry cost `c1w` on stopped new entries (`-0.036` vs `-0.034`) and flips (`-0.026` vs `-0.024`). |
| `RT-P11-06` | `NON-BLOCKING` | `house_rl_transformer.py:420-427, 650-657` | `ev_thresh` `mean_abs_sig > 0.01` guard rejected all thresholds on all `6` `H2`/`H3` seeds (`val_score = -1e9`, `ev_thresh = 0.0`). |
| `RT-P11-07` | `NON-BLOCKING` | `H1_house_rule_s12` (`+$3,114 → -$493`) | Exact decomposition: `BE=1R + 2.5×ATR_24` Chandelier trail caused **`-$2,918.20`** of the collapse (`SL` `2,134→8,785`, turn `101.7×/yr`). |
| `RT-P11-08` | `NON-BLOCKING` | `src/trade/engine/backtest.py:241-315, 404-504` | `t_entry+1` intrabar ordering ambiguity (`44/2,068` `H1_1x`), `520` stale-`entry_px` partial rebalances, `net_cap` checked before buffer/rounding. |
| `RT-P11-09` | `NON-BLOCKING` | `src/trade/engine/nautilus_bridge.py:432-560` | NT parity overrides `422`/`420` bar prices (`179` stop fills, max `Δ=692.4 bps`) and substitutes `custom` funding on `31`/`32` stop-funding bars (`+$0.0465`/`+$0.2153`). |
| `RT-P11-10` | `NON-BLOCKING` | `factors.py`, `carry_ortho.py`, `trials.parquet` | Verified fixes: `1e15` shock bleed = exact `0.0`; carry cache invalidation + finite `rm` pass; `trials.parquet=7,911`, `K=762/769/772`, `DSR` exact. |
| `RT-P11-11` | `INFO` | `phase11_report.md` (`10%/mo` honesty) | `0/16` hit `+10%/mo`; tight `2×ATR_24` stops destroyed `C3` at every leverage tier (`Δ = -$3,607` to `-$24,640`). |

---

## Detailed Findings

### `RT-P11-01` — `BLOCKING`: `H4_house_ppo` `risk_mult_head` has exact zero gradient & `2/3` seeds reverted to zero-init
- **Locations:** [house_rl_transformer.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/house_rl_transformer.py#L881-L925), [train_meta.json](file:///c:/Users/lgtm/Documents/trade/research/phase11/checkpoints/train_meta.json)
- **Mechanism:**
  1. In `train_house_ppo_seed`, `logp` is computed solely from coin actions `act ~ Normal(out["mu"], std)`. `out["risk_mult"]` is **never sampled**, never appears in `pi_loss`, only enters `@torch.no_grad()` `env.step()`, and its only loss term is `kl_rm = ((out["risk_mult"] - ref_o["risk_mult"]) ** 2).mean()`. Because `risk_mult_head[-1]` is zero-initialized (`rm == ref_rm == 1.0`), gradients are identically zero forever.
  2. **Measured autograd reproducer:** `risk_mult_head[-1].weight.grad.norm() = 0.000000e+00`, `bias.grad = 0.000000e+00`, `risk_mult_head[0].weight.grad.norm() = 0.000000e+00`.
  3. **Measured checkpoint inspection (`h4_ppo_seed20261101.pt`):** `risk_mult_head[-1]`, `actor_head`, `state_proj`, and `gate_head.weight` are ALL identically `0.000000e+00` (`gate_head.bias = [2.0]`, `lev_embed` diff vs `H3 = 0.000000e+00`). `train_meta.json` confirms seeds `1` and `2` had `best_iter = 0, best_val_score = -1e9` (reverted to zero-init RL heads). Only seed `3` (`best_iter = 10, val_score = -2.490`) moved.
  4. **Impact (`measured`):** `rm_H4` is constant `[1.000000, 1.000000]` (`std=0.0`) across all 4 tiers and all 10 PPO iterations of all 3 seeds. Seed `3`'s random drift (`1/3` averaged) fired nonzero noise on `12,930/58,616` (`22.0588%`, i.e., `100%` of active `top30_pit` coin-days) across ALL 4 tiers (`100.00%` sign agreement; `lev_embed` *did* scale magnitude `mean|nz|: 0.0030 → 0.0044 → 0.0058 → 0.0087`), which `vol_norm_weights` normalized into full-risk noise (`avg_gross 0.0885` `1×`, `0.1792` `5×`), causing **`5,550–5,557` stop-outs** and **`-$1,217.15` to `-$2,564.71`** losses.
- **Required Fix:** Sample `risk_mult` stochastically inside `logp` / `pi_loss` (or differentiate through a proxy loss), remove dead `best_iter=0` silent revert, and require non-degenerate `rm_std` in unit tests.

### `RT-P11-02` — `BLOCKING`: Selection-slice `label_mask` leaks `t+6d` data validity into `H4` rollout
- **Locations:** [run_phase11_house.py](file:///c:/Users/lgtm/Documents/trade/research/phase11/run_phase11_house.py#L512-L526), [house_rl_transformer.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/house_rl_transformer.py#L708)
- **Mechanism:** `lbl_all_unsealed` is computed with `max_hold_h=168` (`7d`) up to `sel_end_idx`. `_build_env_tensors` defines `lm_p = ms_all & valid_long & valid_short`, which requires the full **`168h` future path** to remain valid and `<= sel_end_idx`. During `rollout_rl_signals` on Selection, `env.step(d_i - 1, ...)` uses `label_mask[d_i - 1]` to zero `r_side` and suppress `stopped_24h` / cooldown — thus peeking up to **`6` days ahead** of day `d_i`!
- **Measured check:** Across `12,930` active Selection coin-days, `216` (`1.671%`) were dropped by `valid_long & valid_short` across `13` days: `210` in the final `7` days (`2023-12-10..2023-12-16`, `valid_168=0`) and `6` earlier `COCOSUSDT` coin-days (`2023-05-26..31`, all already `24h_contig_ok=False`).
- **Pre-train purge verification (`PASS`, `measured`):** `max_val_label_end_ts_ms = 1665273600000` (`2022-10-09 00:00Z`) `<= PRETRAIN_LAST_H24_MS = 1665352800000` (`2022-10-09 22:00Z`).
- **Required Fix:** Decouple `24h` causal rollout tracking (`ret_24h`/`stopped_24h` valid flags using `max_hold_h=24`) from `168h` training labels (`r_mult`).

### `RT-P11-03` — `BLOCKING`: `PaperTradingEngine` silently accepts `h1–h4` and trades `E6`
- **Location:** [paper.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/paper.py#L134-L141)
- **Measured reproducer:** Calling `PaperTradingEngine(get_strategy_preset(p), AccountConfig(10_000.0, "top30_pit"))` for `h1_house_rule`, `h2_house_lgbm`, `h3_house_sft`, and `h4_house_ppo` returns normally without raising `NotImplementedError` because none of the 4 families are in the guard tuple. Calling `.step()` would silently execute plain `E6` (`p1_e6`) with zero stops, zero CPPI, and zero net-beta cap.
- **Required Fix:** Add `"h1_house_rule", "h2_house_lgbm", "h3_house_sft", "h4_house_ppo"` to the `NotImplementedError` guard in `PaperTradingEngine.__init__` and add a pytest regression check.

### `RT-P11-04` — `BLOCKING` (Promotion): `H2_house_lgbm_s12` is a `min_notional`/cooldown SVB-bottom artifact
- **Identical signals across tiers (`measured`):** `sig_H2_1x == sig_H2_2x == sig_H2_3x == sig_H2_5x` (`max|diff| = 0.00000`). Only `238/58,616` (`0.406%`) Selection cells are nonzero (`28` long, `210` short — `88.2%` short), active `198/10,343h` (`1.91%`), spanning only `5` months (`2022-12, 2023-03, 2023-04, 2023-05, 2023-08`).
- **Exact mechanism explaining why `1×` (`+$138.55, NSR +0.854, PR 3.07`) beat `2×` (`+$78.78, NSR +0.303, PR 2.15`) and `5×` (`+$135.10, NSR +0.239, PR 2.00`) (`measured`):**
  1. On `2023-03-11 00:00Z`, `H2` went long `25` coins at `2×/3×/5×`, including `ETCUSDT` (`sig=+0.00434`, `min_notional=$20.0`) and `LINKUSDT` (`min_notional=$20.0`). At `1×`, both fell below `$20.0` and were rejected (`n_rej=2`, only `23` filled).
  2. On `2023-03-11 07:00Z` (SVB/USDC panic wick), all held longs stopped out → `24h` cooldown until `2023-03-12 07:00Z`.
  3. On `2023-03-12 00:00Z`, `H2` fired `+0.00864` on `{DOGEUSDT, DOTUSDT, ETCUSDT}`:
     - `DOTUSDT` (`min_not=$5.0`) was in cooldown across ALL 4 tiers (`+9.48%` missed).
     - `DOGEUSDT` (`sig=0` on `03-11`) was bought across ALL 4 tiers (`+7.68%`: `+$63.76` `1×`, `+$225.41` `2×`, `+$483.57` `5×`).
     - **`ETCUSDT` was blocked by cooldown at `2×/3×/5×`, but NOT at `1×`** (due to the accidental `03-11` `min_notional` rejection!). `H2_1x` bought `51.07 ETCUSDT` (`$875.55`) at `17.1441` and exited `24h` later at `20.0621` (`+17.02%`, **`+$146.57` net = `105.8%` of `H2_1x`'s entire 14.17m PnL!**).
  4. **Confirmation on `$1,000 top30_pit` (`measured`):** At `$1k`, `ETCUSDT` was `< $20.0` on `03-11` across ALL 4 tiers, so ALL 4 bought `{DOGEUSDT, ETCUSDT}` on `03-12` (`$88.98 / $168.36 / $238.99 / $359.68`) and scaled monotonically (`+$18.12 / +$29.73 / +$38.47 / +$54.00`).
- **Extreme concentration (`measured`, `$10k taker_1x`):**
  - `H2_1x`: `2023-03 = +$143.00` (`103.2%`), **`ex-2023-03 = -$4.44`**, `ex-top1 ep = -$7.96`, `ex-top3 eps = -$82.91`.
  - `H2_2x`: `2023-03 = +$88.73` (`112.6%`), **`ex-2023-03 = -$9.95`**, `ex-top1 ep = -$146.11`.
  - `H2_3x`: `2023-03 = +$118.26` (`114.1%`), **`ex-2023-03 = -$14.60`**.
  - `H2_5x`: `2023-03 = +$154.35` (`114.2%`), **`ex-2023-03 = -$19.25`**, `ex-top1 ep = -$347.54`.
  - `$100 alt5_pit_nosurv` `H2_1x`: only **`5` episodes total** (`+$1.29`; `DOGEUSDT 03-12` = `253 × ($0.0709-$0.0659) ≈ +$1.265` before costs; `$2/mo` net = `-$27.05`).
- **Multiple testing & episode forensics (`measured`):** `_episode_forensics_from_fills` is accurate (`H2_1x`: `205` episodes, `WR=37.07%`, `PR=3.072`, `sum_closed_net (no fund) = +$138.61 == net_pnl - funding`). `H2_1x` `DSR(762/769/772) = 0.0697% / 0.0689% / 0.0685%` (`sr_0_ann = 3.6473 / 3.6503 / 3.6516`, `skew=+12.35`, `excess_kurt=700.51`). Paired `168h` block-bootstrap `H2_1x − C3_1x`: `p(ΔLogG > 0) = 0.0343` (H2 significantly *worse* than `C3`).

### `RT-P11-05` — `NON-BLOCKING`: `HouseCryptoPerpEnv.step()` double-charges entry cost on stops & flips
- **Location:** [house_rl_env.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/house_rl_env.py#L253-L274)
- **Measured deterministic counterexamples (`c1w=0.002`, `w=1.0`, `kappa_b=0.0`):**
  1. **Stopped new entry (`w: 0→1`, `stopped_long_24h=True`, `ret_long_24h=-0.034` incl. entry+exit):** returns **`-0.036000`** (double-charges entry `c1w=0.002` via `turn_cost_all`).
  2. **Flip (`w: +1→-1`, not stopped, `ret_short_24h=-0.024` incl. entry+exit):** returns **`-0.026000`** (double-charges new short entry `c1w=0.002`).
  3. **2-day hold (not stopped, `ret_long_24h=+0.016` each day):** step 0 = `+0.016000` (vs `+0.018` open), step 1 = `+0.020000`, sum = `+0.036000` (matches closed round-trip).

### `RT-P11-06` — `NON-BLOCKING`: `ev_thresh` calibration failed on all `6` `H2`/`H3` seeds (`val_score = -1e9`)
- **Locations:** [house_rl_transformer.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/house_rl_transformer.py#L420-L427), [L650-L657](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/house_rl_transformer.py#L650-L657)
- **Measured evidence:** On internal Val (`148d`), `mean|sig|` (active `top30` only) was **`0.004492`** (`H2_2x`, `all 136 cols: 0.000987`) and **`0.000099`** (`H3_2x`, `all 136 cols: 0.000022`). Both fail `mean_abs_sig > 0.01`, so all 5 thresholds were skipped for all 3 `H2` seeds and all 3 `H3` seeds, forcing `ev_thresh = 0.0, val_score = -1e9`. `H3` collapsed (`0.0017%` active at `1×–3×`, `0.0375%` at `5×`) because `asymmetric_huber_loss` (`lambda_asym=1.5`) penalizes false-positive EV entries `1.5×`, suppressing `asym_ev_head` (`seed1 bias = [+0.04194, -0.05493]`).

### `RT-P11-07` — `NON-BLOCKING`: Exact `H1_house_rule` collapse decomposition (`C3 +$3,114 → -$493`)
Read-only sequential ablation (`$10k top30_pit`, Selection `14.17 mo`, `taker_1x`, `measured`):

| Configuration | Net PnL | `Δ` vs prev | Net SR | Max DD | SL Exits | Fee+Spr+Slp | Fund `$` | Turn/yr | CPPI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C3_1x` anchor (no House layer) | `$+3,114.11` | — | `+1.767` | `10.31%` | `0` | `$986.47` | `$+660.26` | `28.8` | `1.000` |
| `C3 + |s|<0.25` abstain only | `$+3,067.10` | `$-47.01` | `+1.751` | `6.76%` | `0` | `$1,002.02` | `$+959.85` | `29.4` | `1.000` |
| `C3 + net_cap=1.0 + CPPI` only | `$+2,558.99` | — | `+1.676` | `8.68%` | `1` | `$819.03` | `$+546.07` | `24.2` | `0.861` |
| `C3 + SL=2×ATR_24` only | `$+2,075.61` | `$-1,038.50` vs C3 | `+1.240` | `11.81%` | `2,134` | `$1,466.40` | `$+602.98` | `39.1` | `1.000` |
| **`+ BE=1R + Trail=2.5×ATR_24`** | **`$-842.59`** | **`$-2,918.20`** | `-0.701` | `17.77%` | **`8,785`** | **`$3,802.68`** | `$+329.67` | **`101.7`** | `1.000` |
| `+ cooldown=24h` | `$-1,141.36` | `$-298.77` | `-1.030` | `17.42%` | `5,444` | `$3,474.68` | `$+325.30` | `96.2` | `1.000` |
| `+ CPPI (0.22/0.20)` | `$-716.61` | `$+424.75` | `-0.822` | `12.63%` | `5,448` | `$2,533.21` | `$+230.34` | `68.5` | `0.721` |
| `+ net_cap=1.0` | `$-716.61` | `$0.00` | `-0.822` | `12.63%` | `5,448` | `$2,533.21` | `$+230.34` | `68.5` | `0.721` |
| **`+ |s|<0.25` (full `H1_1x`)** | **`$-492.50`** | `$+224.11` | `-0.569` | `8.56%` | `2,068` | `$1,948.65` | `$+300.21` | `53.2` | `0.783` |
| Full `H1_1x` unstressed (`1×` slip) | `$-163.20` | `$+329.30` | `-0.147` | `6.87%` | `2,068` | — | — | — | `0.845` |
| Full `H1_1x` ~zero cost (`1e-6`) | `$+2,053.74` | — | `+1.944` | `3.68%` | `2,068` | `$0.00` | `$+436.09` | `64.4` | `0.944` |
| `C3_1x` ~zero cost (`1e-6`) | `$+4,294.35` | — | `+2.308` | `9.10%` | `0` | `$0.00` | — | — | `1.000` |

- Direct per-fill `2×` stressed stop slippage surcharge on `H1_1x` = `$359.93` (`$329.30` net after CPPI compounding).
- Widening `SL` (with `BE=1R, Trail=2.5×, cd=24h, CPPI, net_cap=1.0`, no abst): `2× -$716.61`, `4× -$211.04`, `6× +$669.67`, `10× +$1,951.24`. Confirms Phase 4B `RT-P4B-02`: `2.5×ATR_24` trailing stops sit inside normal daily range and liquidate winners into taker friction.
- Across all 4 tiers (`C3 → H1`): `1× Δ=-$3,606.61`, `2× Δ=-$8,005.54`, `3× Δ=-$13,228.42`, `5× Δ=-$24,639.78`.

### `RT-P11-08` — `NON-BLOCKING`: `backtest.py` stop/rebalance fidelity caveats
- **Locations:** [backtest.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/backtest.py#L241-L315), [L404-L447](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/backtest.py#L404-L447), [L489-L504](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/backtest.py#L489-L504)
- **Measured checks:**
  1. **`p_fill[t]` vs bar `t+1` intrabar ordering (`L264`):** `p_fill[t]` aligns with `open[t+1]` (`mean|p_fill[t]-open[t+1]| = 14.55 bps`, `p95=46.12`, `max=380.36` vs `open[t]` `81.60 bps`, `n=12,930`). `H1_1x` triggered `44/2,068` (`2.12%`) stops on bar `t_entry+1` (`44/44` intrabar, `0` open-gap); `H2_5x` triggered `2/179` (`2023-04-11 01:00Z` `BNBUSDT`, `BTCUSDT`).
  2. **Partial same-side rebalance (`L489-L504`):** `entry_px`, `r_dist`, `stop_px`, `peak_fav` are NOT reset when `old_s == new_s` (`H1_1x`: `520` same-side rebalances, `0` flips; `H2_1x/2x/5x`: `12` each).
  3. **`net_cap` ordering (`L404-L447`):** `enforce_net_beta_cap` runs before `compute_no_trade_buffer` & `round_portfolio_gmax` (no empirical breach: max `max_abs_net_hourly = 1.309 <= 1.5`).
  4. **Verified clean:** `cooldown_until_t = t + cooldown_h` (`t < cooldown_until_t`) is exact (`>= 24h`, no off-by-one); `H1_1x` `2,074` non-`00Z`/price-diff closes = `2,068` stops + `6` forced `~can_hold_next_top30` exits; `0` `H1_1x` entries hit the `0.05*px` NaN-`ATR_24` fallback; `281` `H1_1x` stop exits landed on funding settlement hours (`00/08/16Z`, funding charged prior to close = conservative).

### `RT-P11-09` — `NON-BLOCKING`: `nautilus_bridge.py` stop-fill parity weakens independence
- **Location:** [nautilus_bridge.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/nautilus_bridge.py#L432-L560)
- **Measured exposure:** When `stop_config` is active, `nautilus_bridge.py` overrides Bar OHLC with `custom_res.fill_events` prices and replaces `strat.funding_income_usdt` with `custom` `funding_income_usdt` whenever they differ by `> 1e-6`:
  - `H2_house_lgbm_s12`: **`422`** overridden bars (`179` where `fill_px != p_fill`, `max Δ = 692.4 bps`); **`31`** stop-on-funding bars → **`+$0.0465`** substituted funding (`custom == nt == -$0.0549`).
  - `H2_house_lgbm_lev5x_s60`: **`420`** overridden bars (`179` where `fill_px != p_fill`, `max Δ = 692.4 bps`); **`32`** stop-on-funding bars → **`+$0.2153`** substituted funding (`custom == nt == -$0.9244`).
- **Assessment:** Reported `0.006%` / `0.060%` parity genuinely validates NT's netting/commission/equity accounting on those fill events, NOT independent intrabar stop detection, stressed slippage, or stop-hour funding.

### `RT-P11-10` — `NON-BLOCKING`: Verified Prior Fixes, Seal & `trials.parquet` Integrity
- `factors.py` (`_rolling_epoch_mean_std`, `_rolling_epoch_sum_count`): `1e15` extreme shock before epoch boundary gives exact **`0.0`** post-epoch bleed (`mean=0.0, std=0.0, sum=0.0`, `measured`; Phase 10 `WARN 3c` **FIXED**).
- `carry_ortho.py`: content-hashed cache invalidation + finite `risk_mult` verified in `test_phase11_house.py` (`7/7 passed`; `RT-P10-02` **FIXED**).
- `trials.parquet`: **`7,911`** rows (`0` dup IDs), `864` Phase 11 rows (`P11-7048..P11-7911`, `864/864 LOW_DSR_UNVALIDATED`), `K_nominal = 762`, `var_sr_hourly = 1.504515975425e-04` (`diff = 0.000e+00`), `H2_s12 DSR(762/769/772)` exact match (`0.0697%/0.0689%/0.0685%`).
- Hard seal (`measured`): `panel max = 1702854000000` (`2023-12-17 23:00Z`), `signals_phase11.npz max = 1702771200000` (`2023-12-17 00:00Z`), `train_meta max_val_label_end_ts_ms = 1665273600000 <= PRETRAIN_LAST_H24_MS (1665352800000)`.

### `RT-P11-11` — `INFO`: Honest Verdict on `10%/mo` & House-Style Stops
- **`0/16`** variants hit `+10%/mo` on `$10k` or `$100`; **`0/12`** pass `P11-HOUSE-SAFETY`; **`0/4`** pass `P11-1X-PROMO`; **`0/12`** pass `P11-HOUSE-EDGE`.
- House stops (`2×ATR_24` SL + `BE=1R` + `2.5×ATR_24` Chandelier) strictly hurt risk-adjusted performance versus unstopped `C3` across all 4 leverage tiers (`NSR +1.767..+1.870 → -0.562..-0.661`). Do not promote any Phase 11 model or unlock the sealed final 50% slice.
