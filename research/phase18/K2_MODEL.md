# K2 model code (issue #10) — interface and measured numbers

Code: `src/trade/signals/k2_100m.py` · Tests: `tests/test_phase18_k2_model.py` ·
Check script: `research/phase18/k2_model_check.py`
Design: `research/phase18/DESIGN.md` §5. No training, no data download, no sealed data.

## What one code builds

`build_k2_model(size)` returns `K2Model(config)` for `size` in `6m` / `25m` / `100m`
(`K2Config` in `SIZE_CONFIGS`). One transformer block (`K2Block`, pre-LN, MultiheadAttention +
GELU FFN, same parameter layout as `nn.TransformerEncoderLayer(norm_first=True)`):

`4d² + 4d` (qkv + out + biases) + `2·d·ff + ff + d` (FFN) + `4d` (2 LayerNorms)

| Size | d | heads | ff | time / day / cross / event blocks | block params | **body** | input | output | decision | total |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 6m | 256 | 4 | 1024 | 4 / 1 / 2 / 1 (8) | 789,760 | 6,318,080 | 19,968 | 12,593 | 22,850 | 6,373,491 |
| 25m | 512 | 8 | 2048 | 4 / 1 / 2 / 1 (8) | 3,152,384 | 25,219,072 | 39,936 | 25,137 | 39,234 | 25,323,379 |
| **100m** | **768** | **12** | **3072** | **8 / 2 / 3 / 1 (14)** | **7,087,872** | **99,230,208** | **59,904** | **37,681** | **55,618** | **99,383,411** |

100m body by axis: time 56,702,976 + day 14,175,744 + cross 21,263,616 + event 7,087,872.
`parameter_report(model)` returns these numbers; the body count is the locked acceptance number.

## Forward interface (`K2Model.forward` / `K2Body.forward`)

One leading batch `B` = a batch of decision days; `N` = padded coin slots (no coin identity).

| tensor | shape | meaning |
|---|---|---|
| `chunk_x` | `(B, N, T=14, K=96, 16)` | 15-min chunk features (`CHUNK_FEATURE_NAMES`), NaN/inf = missing value |
| `chunk_obs` | `(B, N, T, K)` bool | chunk present; False → learned absent token (`chunk_absent`) |
| `day_x` | `(B, N, D=128, 12)` | daily features: funding + OI + daily aggregates (`DAY_FEATURE_NAMES`) |
| `day_obs` | `(B, N, D)` bool | coin-day present/active; **also the cross-coin universe of that day** |
| `event_x` | `(B, D, 8)` | daily event features news / on-chain / macro on the same day grid |
| `event_obs` | `(B, D)` bool | event data available that day; False → learned absent token |

Data flow: chunks → `Linear([value, observed_mask])` → time stack (8 causal blocks over
`T·K = 1344` flattened positions) → per-day masked-mean summaries → added to the last `T` day
slots → day stack (2 causal blocks over `D = 128` days) + per-day event context from the event
stack (1 causal block over the same day grid) → cross-coin stack (3 blocks, self-attention over
the coins with `day_obs=True` on each day, no positional or coin-identity embedding) →
`z_day (B, D, N, d)` and `z = z_day[:, -1] (B, N, d)`.

Outputs: `z_day`, `z`, `day_states (B,N,D,d)`, `day_summaries (B,N,T,d)`,
`event_states (B,D,d)`, `pretrain (B,D,N,6,4,2)` = (mean, log_scale) for
`PRETRAIN_HORIZONS = (15m, 1h, 4h, 1d, 3d, 7d)` × `PRETRAIN_TARGETS = (ret, vol, volume, funding)`,
`rank (B,D,N)` cross-sectional score, and (when `k1_weights` is passed) `decision`.

Missing data: NaN/inf never reads as a zero measurement (the observed-mask channel is 0);
absent chunks / coin-days / event days are replaced by learned absent tokens; an inactive coin
slot is exactly zero and never seen by other coins.

## Decision layer (`K2Model.decision`, `K2DecisionLayer`, 55,618 params < 200,000)

Inputs: frozen body `z (B,N,d)` for the decision day, K1 v2 target weights `k1_weights (B,N)`
(daily target weights of `k1v2_adaptive_carry_2x`: `vol_norm_weights` + `enforce_net_beta_cap`),
`coin_mask` (default `day_obs[:, :, -1]`), optional `gross_cap`.

```
coin_mult_i = 2 * sigmoid(coin_head([z_i, w_i]))       in (0, 2)
port_mult   = clamp(1 + port_head(pool_active(h_i)), 0, 1)   in [0, 1]
interval    = w_i * coin_mult_i * port_mult, rescaled if sum|interval| > gross_cap
```

- `gross_cap=None` → the K1 v2 gross exposure itself (leverage can never increase); a preset
  `g_max` (2.0 for `k1v2_adaptive_carry_2x`) may be passed as an explicit ceiling.
- Untrained: `coin_mult = 1` exactly, `port_mult = 1 - 1e-7` (offset keeps the clamp gradient 1),
  so the output equals the K1 v2 target weights (measured max diff 1.2e-7 synthetic,
  1.5e-8 on real panel dates 2021-11/2022-12/2023-12).
- `freeze_body()` freezes all body parameters and leaves `decision` trainable.

## Measured (this checkout)

`PYTHONPATH=src python -m pytest tests/test_phase18_k2_model.py -q` → 14 passed.
`PYTHONPATH=src python research/phase18/k2_model_check.py`:

- 100m body 99,230,208 = (time 56,702,976 | day 14,175,744 | cross 21,263,616 | event 7,087,872),
  input 59,904, output 37,681, decision 55,618, total 99,383,411.
- causality (100m, tiny windows): past outputs unchanged at max|Δ| = 0.0 for time tokens, day
  summaries, day states, event states and `z_day`; perturbed future outputs move (2.8 … 79.4).
- coin-order permutation (5 slots, one inactive): `z_day` 1.9e-6, `pretrain` 1.2e-6, `rank` 7.2e-7
  (float32 cancellation only; decision layer 0.0).
- untrained decision layer vs K1 v2: synthetic 1.19e-7; real panel 1.49e-8 / 7.45e-9 / 1.49e-8.

Not done here (later issues): training loop / data tensors (#11), cost-aware decision loss
(#13), GPU runs (#11 with owner approval).

## Cost-aware decision loss (issue #13)

Code: `src/trade/signals/k2_decision_loss.py` · Tests: `tests/test_phase18_k2_decision_loss.py`

The 10M model improved forecasts but not money (DESIGN §5.2): the decision layer is
therefore trained on a loss whose PnL is computed *after* commission, spread, slippage
and funding, not on forecast error.

- `build_decision_episode(panel, start_idx, end_idx)` freezes one episode of K1 v2
  target weights (`k1v2_adaptive_carry_2x`, real stop-enabled sizing) plus the hourly
  paths the replay needs. It refuses any decision timestamp >= 2025-01-01 (sealed Final).
- `simulate_decision_episode(weights, batch, cfg)` replays the engine chain exactly:
  decision multipliers -> no-trade buffer (on the eligible subset, as the engine
  computes it) -> 50% execution slice -> lot/min-notional rounding -> hourly MTM on the
  engine's `last_fill_px` marks (including the pre-rebalance bar) -> funding ->
  forced structural exits -> and the fixed risk layer (intrabar liquidation checks,
  catastrophe-stop exits with stressed slippage, trailing/breakeven updates, stop
  cooldown with signal-level renormalisation, UTC daily-loss breaker). Forward values
  use the rounded quantities; gradients flow through the pre-rounding weights
  (straight-through).
- Loss: `-(mean daily log growth after costs) + downside_lambda * downside + turnover_lambda * mean turnover`,
  with `DecisionLossConfig.from_preset()` reading `kappa_b` / `exec_slice_frac` /
  `g_max` from the preset. Defaults: `downside_lambda=0.5`, `turnover_lambda=2e-4`.
- `compute_decision_loss(decision_module, z, batch, cfg)` wires frozen body
  representations `z (D,N,d)` through the decision layer to the loss.

Measured parity (identity weights, REAL stop-enabled K1 v2, 12 selection days from the
first selection day-00, 2022-01-01): engine return -0.02707920 vs loss PnL return
-0.02705029 -> relative difference 0.11% (issue criterion: < 1%), with an identical
stop-exit count (7 = 7). Component-wise: price -262.23 vs -261.93 USDT, funding +13.85
vs +13.86, fees 8.52 vs 8.53, spread 2.69 vs 2.69, slippage 11.20 vs 11.20. The stop-free
path also matches its engine (relative difference 0.0036%).

Not in scope here: the frozen-body tensor pipeline (#11) and any GPU training
(owner approval required).
