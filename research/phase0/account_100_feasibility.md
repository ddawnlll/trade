# Phase 0 Account Feasibility Report — `100` / `1,000` / `10,000` USDT

**Owner:** Portfolio and Execution Engineer  
**Pre-Registration Reference:** [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md) (Sec 5)  
**Live Snapshot UTC:** `2026-12-24T17:30:09.405409+00:00` (`measured` `_fetched_utc` across all 4 JSON files; `exchangeInfo.serverTime = 2026-12-24T09:11:55.805Z`, `8.30h` lag — see Sec 6 Caveats)  
**Constraints:** Hard gross exposure cap **`<= 1.0×` equity (NO leverage)** (`sourced`: owner); VIP 0 no-BNB fees **maker `0.0200%` (`2.0 bps`) / taker `0.0500%` (`5.0 bps`)** per side (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule)); base case **all-taker + live spread + `4.0 bps` RT slippage stress** (`assumed`).  
**Reproducible Outputs:** [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py) · [symbol_feasibility.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/symbol_feasibility.parquet) · [account_comparison.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/account_comparison.parquet)

> **Number-Labeling Convention:** Every numeric figure is tagged **`measured`** (computed verbatim from the 4 live JSON snapshots or exact arithmetic), **`sourced (<link>)`**, or **`assumed`** (planning/cost/vol parameter). Zero historical sealed-slice data (`2023-12-18`–`2026-11-30`) was accessed.

---

## Executive Verdict

- **`100 USDT` (`<= 1×` equity) does NOT fit `N = 30` (`0 / 30`), does NOT fit `BTCUSDT` alongside any other coin (`min valid order = $99.31` = `2 × 0.001 BTC`), and does NOT fit `ETHUSDT` or `LINKUSDT` in an `N = 5` (`$20.00`/slot) basket after step-size quantization (`27 / 30` fit).** (`measured`)
- **What DOES fit `100 USDT` (amended quantized rule `RT-P0-03`):** Under the **original unquantized** `<= $5.00` (`|a| >= 0.25`) threshold, **`0 / 517` coins pass once integer-step quantization is applied** (`smallest_valid_order_usdt > $5.00` on every symbol, `measured`). Amending the gate to **quantized `smallest_valid_order_usdt <= $6.00` (`|a| >= 0.30` at `$20` slot)** and `lot_step_usdt <= $1.00` passes **`492 / 510` pure-crypto coins** (`491 / 510` at `<= $5.60`, `426 / 510` strict `step <= $0.15`; `measured`). The top-5 basket executes full-slot orders (`5 / 5`) and `20%`-vol target orders at `σ_i = 60%–80%` (`$5.74–$7.65`/slot), **but fails `0 / 5` at `σ_i >= 100%` altcoin vol (`RT-P0-07`), fails `10%` small rebalances (`$2.00`/order `< $5.00`, `0 / 30` fit), and carries `0.20%–1.95%` half-step rounding error per full `$20` slot (`3.33%–8.55%` floor-only error at `$7.60`).** (`measured`)
- **Fixed VPS cost kills `100 USDT` economically:** Even an entry `$5/mo` VPS (`$60/yr`, `assumed`) drains **`60.0%/yr`** of equity (requiring **`SR = 3.00`** arithmetic / **`3.10`** log-growth at `20%` vol *before* turnover costs; **`3.39–6.35`** log SR with `52×–260×/yr` turnover, `RT-P0-08`). Live `100 USDT` is only economically non-negative on a **`$0/mo` local PC** (with explicit uptime/sleep/ISP risk and unpriced electricity) or for paper-trading validation. (`measured` arithmetic on `assumed` VPS tiers)
- **Critical Dec 2026 Universe Finding:** `exchangeInfo.json` now contains **`259` `TRADING` USDT-M `TRADIFI_PERPETUAL` contracts** (equities, commodities, KR equities) — **15 of the top 30** combined USDT-M perpetuals by 24h volume (`SOXLUSDT`, `ANTUSDT`, `XAUUSDT`, `SNDKUSDT`, `NVDAUSDT`, etc.). Filtering strictly by `contractType == "PERPETUAL"` cleanly removes all non-crypto TradFi contracts. (`measured`)

---

## 1. Live `exchangeInfo` Universe & Filter Audit (`2026-12-24`)

Source snapshots: `exchange_info.json` (`983` total symbols), `ticker_prices.json` (`838`), `book_tickers.json` (`838`), `ticker_24hr.json` (`838`) (`measured`).

| Contract Class (`quote=USDT, margin=USDT`) | `TRADING` | `SETTLING` | `PENDING_TRADING` | Inclusion in Phase 0 Feasibility |
| --- | ---: | ---: | ---: | --- |
| `PERPETUAL` (crypto/index/RWA) | **`517`** (`measured`) | `141` (`measured`) | `1` (`measured`) | **Included (`TRADING` = `517`)** |
| `TRADIFI_PERPETUAL` (equities/commodities) | **`259`** (`measured`) | `1` (`measured`) | `0` (`measured`) | **Excluded** (non-crypto) |
| `CURRENT_QUARTER` / `NEXT_QUARTER` | `4` (`measured`) | `0` (`measured`) | `0` (`measured`) | **Excluded** (delivery contracts) |

*(Remaining `60` of `983` symbols are non-USDT-quoted: `USDC`, `USD1`, `U`, `BTC`; `measured`.)*

### Filter Integrity (`517` `TRADING` USDT-M `PERPETUAL`s, `measured`)
- **Notional filter schema:** `517 / 517` carry `MIN_NOTIONAL` using exact JSON key **`"notional"`** (`0` use `NOTIONAL`). Distribution: **`511`** at `$5.00`, **`5`** at `$20.00` (`ETHUSDT`, `LINKUSDT`, `LTCUSDT`, `BCHUSDT`, `ETCUSDT`), **`1`** at `$50.00` (`BTCUSDT`).
- **`LOT_SIZE` vs `MARKET_LOT_SIZE`:** `0 / 517` missing `MARKET_LOT_SIZE`. `stepSize` and `minQty` are identical between `LOT_SIZE` and `MARKET_LOT_SIZE` on all `517` symbols; only `maxQty` differs (`MARKET_LOT_SIZE.maxQty < LOT_SIZE.maxQty` on all `517`). Code still takes `max()` of both for safety.
- **Price & bookTicker completeness:** `517 / 517` have valid `PRICE_FILTER`, `ticker/price`, `ticker/24hr`, and non-zero, non-inverted `bookTicker` quotes (`bid > 0`, `ask >= bid`).
- **Binding constraint (`RT-P0-03` quantized classification):** Distinguishing exact integer-step quantization past `min_notional`: **`513 / 517`** are **`MIN_NOTIONAL+STEP_SIZE`** (smallest valid quantized notional strictly exceeds `min_notional`; **`242`** jump `> $0.01`, **`99`** `> 1%`, **`25`** `> 5%`, **`15`** `> 10%`, including `BTCUSDT` `+$49.31` / `+98.6%`, `ETHUSDT` `+$0.52`, `LINKUSDT` `+$0.07`), **`4 / 517`** are **`LOT_STEP`** (`AVAXUSDT` `$6.01`, `AAVEUSDT` `$9.50`, `QNTUSDT` `$11.96`, `BTCDOMUSDT` `$5.30`), **`0`** are unquantized `MIN_NOTIONAL`, and **`0`** are `MIN_QTY`. Total with `effective_min_order_usdt > $5.00`: **`10 / 517`**; total with **`smallest_valid_order_usdt > $5.00`: `517 / 517` (`100.0%`)** (`measured`).
- **Non-crypto / RWA / stablecoin check inside `517` `PERPETUAL`s (`RT-P0-11` fix):** `is_crypto_coin` now requires **`"Crypto" in underlyingSubType`** explicitly (removing the `len(underlying_subtypes) > 0` bypass). **0 non-`COIN` contracts in top 30** (`30 / 30` have `underlyingType == "COIN"` and `"Crypto"` in `underlyingSubType`). Outside top 30, **`7 / 517`** are excluded by the pure-crypto rule (`510 / 517` eligible): `2` `INDEX` (`BTCDOMUSDT` `#282`, `ALLUSDT` `#508`), `1` stablecoin (`USDCUSDT` `#292`), `2` gold-backed RWA (`PAXGUSDT` `#44`, `XAUTUSDT` `#57`), and `2` `COIN` symbols lacking the `"Crypto"` tag (`CTUSDT` `['Alpha']`, `$2.34M` qv; `PREDICTUSDT` `['DeFi']`, `$3.77M` qv) (`measured`).
- **Young contracts (`age < 60d` from `onboardDate`):** `0 / 517` (`measured`).

### Critical Quantization Finding (`smallest_valid_order_usdt`, `RT-P0-03` Fix)
Because Binance requires order quantity to be an **integer multiple** of `effective_step_size`, an order must satisfy **both** `qty >= eff_min_qty` and `qty * price >= min_notional`. In [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py) and [symbol_feasibility.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/symbol_feasibility.parquet), `min_slot_usdt_*`, `fit_*_full`, and `passes_prereg_100*` now all use quantized `smallest_valid_order_usdt = max(ceil(min_notional / lot_step_usdt), ceil(eff_min_qty / eff_step_size), 1) * lot_step_usdt` — **fixing the prior `1.986×` understatement on `BTCUSDT` (`$50.00` → `$99.31` full, `$131.58` → `$261.34` vol20, `$500.00` → `$993.11` rebal10) and `ETHUSDT` (`$20.00` → `$20.52` full)** (`measured`):

| Symbol | `qv` Rank | `min_notional` | `stepSize` | `lot_step_usdt` | `min_valid_steps` | **`smallest_valid_order_usdt`** | Failure Impact at `$100` (`N=5`, `$20`/slot) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `BTCUSDT` | `#1` | `$50.00` | `0.001` | `$49.66` | **`2`** | **`$99.31`** | **1 step = `$49.66 < $50` → rejected; smallest valid order is `99.3%` of `$100`!** |
| `ETHUSDT` | `#2` | `$20.00` | `0.001` | `$1.58` | **`13`** | **`$20.52`** | `12` steps = `$18.94 < $20` → rejected; `13` steps exceed `$20` slot! |
| `LINKUSDT` | `#28` | `$20.00` | `0.01` | `$0.08` | **`251`** | **`$20.07`** | `250` steps = `$19.99 < $20` → rejected; `251` steps exceed `$20` slot! |
| `BNBUSDT` | `#15` | `$5.00` | `0.01` | `$4.68` | `2` | `$9.36` | Fits `$20` slot but `half_step = 11.70%` (`6.37%` floor err) — fails `step <= $1` |
| `UNIUSDT` | `#26` | `$5.00` | `1` | `$4.48` | `2` | `$8.96` | Fits `$20` slot but `half_step = 11.20%` (`10.43%` floor err) — fails `step <= $1` |
| `NEARUSDT` | `#16` | `$5.00` | `1` | `$2.25` | `3` | `$6.75` | Fits `$20` slot but `half_step = 5.63%` (`9.94%` floor err) — fails `step <= $1` |

---

## 2. Top-30 Fit Counts & Rounding Error (`<= 1.0×` Equity, Post-Floor Quantized)

All counts are out of the **top 30 `TRADING` USDT-M `PERPETUAL`s by 24h `quoteVolume`** (`measured`; full 517-symbol table in [symbol_feasibility.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/symbol_feasibility.parquet)):

| Account Equity | `N` Slots | `slot_usdt` | Full-Slot Fit (`100%`) | `20%` Vol (`38%` slot) | `15%` Vol (`29%` slot) | Rebal `25%` | Rebal `10%` | Fails (Full Slot) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`$100`** | `30` | `$3.33` | **`0 / 30`** | `0 / 30` | `0 / 30` | `0 / 30` | `0 / 30` | All `30` |
| **`$100`** | `5` | `$20.00` | **`27 / 30`** | **`25 / 30`** | `24 / 30` | **`0 / 30`** | **`0 / 30`** | `BTC`, `ETH`, `LINK` |
| **`$100`** | `4` | `$25.00` | **`29 / 30`** | — | — | — | — | `BTC` |
| **`$100`** | `3` | `$33.33` | **`29 / 30`** | — | — | — | — | `BTC` |
| **`$100`** | `1` | `$100.00` | **`30 / 30`** | — | — | — | — | None (`BTC` uses `$99.31` = binary on/off) |
| **`$1,000`** | `30` | `$33.33` | **`29 / 30`** | `27 / 30` | `27 / 30` | `25 / 30` | **`0 / 30`** | `BTC` |
| **`$1,000`** | `5` | `$200.00` | **`30 / 30`** | `29 / 30` | `29 / 30` | `29 / 30` | **`27 / 30`** | None |
| **`$10,000`** | `30` | `$333.33` | **`30 / 30`** | `30 / 30` | `30 / 30` | `30 / 30` | `29 / 30` | None |
| **`$10,000`** | `5` | `$2,000.00` | **`30 / 30`** | `30 / 30` | `30 / 30` | `30 / 30` | `30 / 30` | None |

*(All counts `measured` from live snapshot; `38%` = `20%` vol target and `29%` = `15%` vol target scaling factors `assumed` per preregistration Sec 5.2 under `60%` crypto vol, `ρ = 0.70`.)*

### Live Cost Floor & Step-Size Rounding Error — Representative Top-30 Sample (`measured`)
Cost floor uses VIP 0 taker **`5.00 bps`/side** (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule)) + `0.5 × live_spread_bps` (`measured`). Stress RT adds **`4.00 bps`** (`assumed` `2.0 bps`/side slippage).

| Rank | Symbol | 24h `quoteVol` | Mid Price | `eff_min` / `qMin` | `step$` | `spread` | RT Floor | RT Stress | Half-Step `@$20` | Full-Step `@$20` | Half-Step `@$200` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `BTCUSDT` | `$12,219.2M` | `$49,655.35` | `$50.00` / **`$99.31`** | `$49.66` | `0.02 bp` | `10.02 bp` | `14.02 bp` | `124.14%` | `248.28%` | `12.41%` |
| `2` | `ETHUSDT` | `$7,915.5M` | `$1,578.58` | `$20.00` / **`$20.52`** | `$1.58` | `0.06 bp` | `10.06 bp` | `14.06 bp` | `3.95%` | `7.89%` | `0.39%` |
| `3` | `ZECUSDT` | `$1,662.8M` | `$778.26` | `$5.00` / `$5.45` | `$0.78` | `0.13 bp` | `10.13 bp` | `14.13 bp` | `1.95%` | `3.89%` | `0.19%` |
| `4` | `SOLUSDT` | `$1,153.7M` | `$61.23` | `$5.00` / `$5.51` | `$0.61` | `1.63 bp` | `11.63 bp` | `15.63 bp` | `1.53%` | `3.06%` | `0.15%` |
| `5` | `XRPUSDT` | `$655.5M` | `$0.8117` | `$5.00` / `$5.03` | `$0.08` | `1.23 bp` | `11.23 bp` | `15.23 bp` | `0.20%` | `0.41%` | `0.02%` |
| `6` | `HYPEUSDT` | `$429.2M` | `$69.50` | `$5.00` / `$5.56` | `$0.70` | `0.14 bp` | `10.14 bp` | `14.14 bp` | `1.74%` | `3.48%` | `0.17%` |
| `7` | `SKYAIUSDT` | `$421.9M` | `$0.0901` | `$5.00` / `$5.05` | `$0.09` | `3.33 bp` | `13.33 bp` | `17.33 bp` | `0.23%` | `0.45%` | `0.02%` |
| `11` | `DOGEUSDT` | `$231.6M` | `$0.0507` | `$5.00` / `$5.01` | `$0.05` | `1.97 bp` | `11.97 bp` | `15.97 bp` | `0.13%` | `0.25%` | `0.01%` |
| `15` | `BNBUSDT` | `$196.7M` | `$468.18` | `$5.00` / `$9.36` | `$4.68` | `0.21 bp` | `10.21 bp` | `14.21 bp` | `11.70%` | `23.41%` | `1.17%` |
| `26` | `UNIUSDT` | `$87.8M` | `$4.48` | `$5.00` / `$8.96` | `$4.48` | `2.23 bp` | `12.23 bp` | `16.23 bp` | `11.20%` | `22.39%` | `1.12%` |
| `28` | `LINKUSDT` | `$77.9M` | `$7.99` | `$20.00` / **`$20.07`** | `$0.08` | `1.25 bp` | `11.25 bp` | `15.25 bp` | `0.20%` | `0.40%` | `0.02%` |

*(Calm-state single-instant snapshot; historical/crisis spreads are strictly wider. Across all `517` `PERPETUAL`s, median spread = `5.50 bps`, p90 = `11.10 bps`, max = `22.47 bps`; across top 30, median = `1.37 bps`, mean = `2.17 bps`, max = `7.90 bps` [`QUSDT`], `measured`.)*

---

## 3. Pre-Registered 3–5 Coin Selection Rule for `100 USDT`

Locked rule ([phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md) Sec 5.3) — **strictly liquidity + exchange filter feasibility + rounding error, NEVER past profit/return/Sharpe:**
1. `contractType == "PERPETUAL"`, `status == "TRADING"`, `quoteAsset == marginAsset == "USDT"`, pure crypto (`underlyingType == "COIN"`, excluding `INDEX`, stablecoins, gold/commodity RWAs).
2. Prior active history `>= 60` calendar days (`onboardDate` proxy live; `first_active_1h <= M_start - 60d` point-in-time on historical months).
3. **Amended `RT-P0-03` quantized order gate:** `smallest_valid_order_usdt <= $6.00` (`|a| >= 0.30` at `$20` slot) AND `lot_step_usdt <= $1.00` (stricter sensitivity tier: `lot_step_usdt <= $0.15`).
   - **Original `<= $5.00` (`|a| >= 0.25`) audit (`measured`):** `passes_prereg_100_unquant_500` (`eff_min_order_usdt <= $5.00`) = **`492 / 510`**, but quantized `passes_prereg_100_q500` (`smallest_valid_order_usdt <= $5.00`) = **`0 / 510`** (`0 / 517` total — even `1000SATSUSDT` is `$5.000003`).
   - **Sensitivity `<= $5.60` (`|a| >= 0.28`) quantized (`measured`):** `passes_prereg_100_q560` = **`491 / 510`** (`PENDLEUSDT` at `$5.71` fails alongside `LINK`, `LTC`, `BCH`, `ETC` at `~$20`).
   - **Amended `<= $6.00` (`|a| >= 0.30`) quantized (`measured`):** `passes_prereg_100` = **`492 / 510`**; strict `passes_prereg_100_strict` (`step <= $0.15`) = **`426 / 510`**.
4. Rank descending by trailing `quoteVolume` (`24h` live; trailing `30d` in Phase 1+ backtests), tie-break ascending by `symbol`. Take top **`5`** (or top **`3`**).

> **Illustrative Live-Filter Snapshot Notice:** The symbols below reflect the `2026-12-24` live snapshot **only** — they are **NOT** a backtest selection. In Phase 1+, this exact rule executes point-in-time at the start of every calendar month `M` using trailing 30d `quote_volume` and active-history checks.

### Selected `100 USDT` Live-Filter Snapshot (`492 / 510` pass `q<=$6.00`; `491 / 510` pass `q<=$5.60`; `0 / 510` pass `q<=$5.00`; `426 / 510` strict)

| Basket | #1 | #2 | #3 | #4 | #5 | Mean Spread / RT Floor / RT Stress | Max Half-Step `@$20` |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| **Pre-reg `N=5` (`step <= $1.00`)** | `ZECUSDT` (`#3`) | `SOLUSDT` (`#4`) | `XRPUSDT` (`#5`) | `HYPEUSDT` (`#6`) | `SKYAIUSDT` (`#7`) | `1.29` / `11.29` / `15.29 bps` (`measured`) | `1.95%` (`ZEC`) |
| **Pre-reg `N=3` (`step <= $1.00`)** | `ZECUSDT` (`#3`) | `SOLUSDT` (`#4`) | `XRPUSDT` (`#5`) | — | — | `1.00` / `11.00` / `15.00 bps` (`measured`) | `1.17%` (`@$33.33`) |
| **Strict `N=5` (`step <= $0.15`)** | `XRPUSDT` (`#5`) | `SKYAIUSDT` (`#7`) | `HOMEUSDT` (`#10`) | `DOGEUSDT` (`#11`) | `ENAUSDT` (`#12`) | `1.69` / `11.69` / `15.69 bps` (`measured`) | `0.33%` (`ENA`) |

*Unfiltered top-5 baseline (`BTC`, `ETH`, `ZEC`, `SOL`, `XRP`) suffers **`40%` order rejection (`2 / 5`)** at `$100` (`N=5`, `$20`/slot) because `BTCUSDT` (`$99.31`) and `ETHUSDT` (`$20.52`) both exceed `$20.00`. Top-30 unfiltered suffers **`100%` rejection (`30 / 30`)** at `$100` (`$3.33`/slot).* (`measured`)

**Rounding check at `20%` vol target (`|a| = 0.38`, `$7.60`/slot):** All `5` pre-registered coins execute (`$5.03–$5.56 <= $7.60`), but worst-case half-step error reaches **`5.12%`** on `ZECUSDT`, **`4.57%`** on `HYPEUSDT`, and **`4.03%`** on `SOLUSDT` (`measured`). The strict `step <= $0.15` basket keeps half-step error **`<= 0.87%`** even at `$7.60` (`<= 0.33%` full slot).

---

## 4. Fixed Cost Drag & Break-Even Sharpe Table (Before Turnover Costs)

API access = **`$0/mo`** (`sourced`: [Binance USDS-M Futures API Docs](https://developers.binance.com/docs/derivatives/usds-margined-futures/general-info)). Log-growth variance drag **`0.5 × σ²`** = **`2.00%/yr`** at `σ = 20%` (`1.125%/yr` at `σ = 15%`, `assumed` target vol).

| Account Equity | Fixed-Cost Tier (`assumed`) | `$/yr` | `%/yr` Drag | Break-Even SR (Arith, `σ=20%`) | Break-Even SR (Log, `σ=20%`) | Break-Even SR (Arith, `σ=15%`) | Break-Even SR (Log, `σ=15%`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`$100`** | Local PC (`$0/mo`) | `$0` | `0.0%` | `0.00` | `0.10` | `0.00` | `0.075` |
| **`$100`** | Entry VPS (`$5/mo`) | `$60` | **`60.0%`** | **`3.00`** | **`3.10`** | **`4.00`** | **`4.075`** |
| **`$100`** | Standard VPS (`$10/mo`) | `$120` | **`120.0%`** | **`6.00`** | **`6.10`** | **`8.00`** | **`8.075`** |
| **`$100`** | Higher-tier VPS (`$20/mo`) | `$240` | **`240.0%`** | **`12.00`** | **`12.10`** | **`16.00`** | **`16.075`** |
| **`$1,000`** | Local PC (`$0/mo`) | `$0` | `0.0%` | `0.00` | `0.10` | `0.00` | `0.075` |
| **`$1,000`** | Entry VPS (`$5/mo`) | `$60` | `6.0%` | `0.30` | `0.40` | `0.40` | `0.475` |
| **`$1,000`** | Standard VPS (`$10/mo`) | `$120` | `12.0%` | `0.60` | `0.70` | `0.80` | `0.875` |
| **`$1,000`** | Higher-tier VPS (`$20/mo`) | `$240` | `24.0%` | `1.20` | `1.30` | `1.60` | `1.675` |
| **`$10,000`** | Local PC (`$0/mo`) | `$0` | `0.0%` | `0.00` | `0.10` | `0.00` | `0.075` |
| **`$10,000`** | Entry VPS (`$5/mo`) | `$60` | `0.6%` | `0.03` | `0.13` | `0.04` | `0.115` |
| **`$10,000`** | Standard VPS (`$10/mo`) | `$120` | `1.2%` | `0.06` | `0.16` | `0.08` | `0.155` |
| **`$10,000`** | Higher-tier VPS (`$20/mo`) | `$240` | `2.4%` | `0.12` | `0.22` | `0.16` | `0.235` |

*(All drag & SR figures `measured` exact arithmetic on `assumed` VPS tiers and target vol.)*

> **Local PC (`$0/mo`) Operational Caveats & Omitted Turnover Drag (`RT-P0-08`, `assumed`):** The table above **EXCLUDES turnover drag** (so `local_pc_0` `BE_SR_log = 0.10` at `σ = 20%` reflects only `0.5 × σ² = 2.00%/yr` variance drag and is **NOT** a realistic live break-even). On `top5_prereg_100` (`σ = 20%`, `assumed`), adding round-trip turnover drag raises **`BE_SR_log`** (`measured` arithmetic):
> - **`52×/yr` RT (`1×/wk`):** `5.87%/yr` (`11.29 bp` floor) to `13.00%/yr` (`25 bp` stressed) → **`BE_SR_log = 0.39–0.75`** (`$0/mo`) or **`3.39–3.75`** (`$5/mo`, **`3.50`** at `15.29 bp` stress).
> - **`104×/yr` RT (`2×/wk`):** `11.74%–26.00%/yr` → **`BE_SR_log = 0.69–1.40`** (`$0/mo`) or **`3.69–4.40`** (`$5/mo`, **`3.90`** at `15.29 bp`).
> - **`260×/yr` RT (`5×/wk`):** `29.36%–65.00%/yr` → **`BE_SR_log = 1.57–3.35`** (`$0/mo`) or **`4.57–6.35`** (`$5/mo`, **`5.09`** at `15.29 bp`).
> - Residential power/ISP outages, OS auto-updates/sleep, dynamic IP / API rate-limit resets, missed stops/exits during disconnect, and unpriced electricity (even `$2/mo` `assumed` adds **`24%/yr` / `+1.20` SR** on `$100`). Acceptable for paper trading or low-frequency daily bars, **not** reliable unattended intraday execution.

---

## 5. Smallest Viable Account by Basket & Tier (`<= 1.0×` Equity)

Per [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md) Sec 5.5, all figures below are `measured` from quantized live filters:

### Tier 1 — Order-Fit & Execution-Feasible Minimum (Ignoring Fixed Costs)
*(Order-Only = `smallest_valid_order_usdt <= (E/N) × scale`; Exec w/ 5% Step Cap adds `lot_step_usdt <= 0.05 × (E/N) × scale`.)*

| Basket | `N` | Order-Only Full (`100%`) | Order-Only `20%` Vol (`38%`) | Order-Only Rebal `10%` | Exec (`<=5%` step) Full | Exec (`<=5%` step) `20%` Vol | Exec (`<=5%` step) Rebal `10%` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `top30_unfiltered` | `30` | **`$2,979`** | `$7,840` | `$29,793` | **`$29,793`** | `$78,403` | `$297,932` |
| `top30_prereg_alt_only` | `30` | `$167` | `$439` | **`$1,668`** | `$523` | `$1,377` | `$5,233` |
| `top5_unfiltered` | `5` | **`$497`** | `$1,307` | `$4,966` | **`$4,966`** | `$13,067` | `$49,655` |
| `top5_prereg_100` | `5` | **`$27.80`** | `$73.16` | **`$278`** | `$77.83` | `$205` | `$778` |
| `top5_prereg_100_strict` | `5` | **`$25.24`** | `$66.42` | **`$252`** | `$25.24` | `$66.42` | `$252` |
| `top4_prereg_100` | `4` | `$22.24` | `$58.53` | `$222` | `$62.26` | `$164` | `$623` |
| `top3_unfiltered` | `3` | `$298` | `$784` | `$2,979` | `$2,979` | `$7,840` | `$29,793` |
| `top3_prereg_100` | `3` | `$16.53` | `$43.50` | `$165` | `$46.70` | `$123` | `$467` |
| `single_btc` | `1` | **`$99.31`** | `$261` | `$993` | `$993` | `$2,613` | `$9,931` |
| `single_eth` | `1` | `$20.52` | `$54.00` | `$205` | `$31.57` | `$83.08` | `$316` |

### Tiers 2 & 3 — Fixed-Cost & Sharpe-Drag Viability Minimums (`measured` arithmetic on `assumed` VPS tiers)

| Fixed-Cost Tier | `<= 5.0%/yr` Equity Cap | `<= 2.0%/yr` Equity Cap | SR Drag `<= 0.25` (`σ=20%`) | SR Drag `<= 0.25` (`σ=15%`) |
| --- | ---: | ---: | ---: | ---: |
| Local PC (`$0/mo`) | `$0` | `$0` | `$0` | `$0` |
| Entry VPS (`$5/mo`, `$60/yr`) | **`$1,200`** | `$3,000` | **`$1,200`** | `$1,600` |
| Standard VPS (`$10/mo`, `$120/yr`) | **`$2,400`** | `$6,000` | **`$2,400`** | `$3,200` |
| Higher-tier VPS (`$20/mo`, `$240/yr`) | **`$4,800`** | `$12,000` | **`$4,800`** | `$6,400` |

**Combined smallest practical account (full-slot + `10%` partial rebalance + `$5/mo` VPS `<= 5%/yr`):**
- `top5_prereg_100` / `top3_prereg_100` / `top5_prereg_100_strict`: **`$1,200`** (fixed-cost bound; execution is `$252–$778`).
- `top30_prereg_alt_only`: **`$1,668`** (order-fit `10%` rebal) / **`$5,233`** (`<=5%` step cap).
- `top5_unfiltered` (with `BTC` & `ETH`): **`$4,966`** (order-fit `10%` rebal) / **`$49,655`** (`<=5%` step cap on `BTC`).
- `top30_unfiltered` (with `BTC` & `ETH`): **`$29,793`** (order-fit `10%` rebal).

---

## 6. Plain Statement — What Does NOT Fit `100 USDT` Without Leverage

1. **Any `N = 30` cross-sectional basket** (`$3.33`/slot): **`0 / 30`** coins fit — even `$5.00` `min_notional` blocks every single contract.
2. **Any multi-coin basket containing `BTCUSDT`**: `BTCUSDT` requires **`$99.31` minimum** (`2 × 0.001 BTC`). It alone consumes `99.3%` of a `$100` account, leaving `$0.69` cash and zero partial sizing.
3. **Unfiltered `top-5` equal-weight (`$20`/slot)**: `BTCUSDT` (`$99.31`), `ETHUSDT` (`$20.52`), and `LINKUSDT` (`$20.07`) all reject after `stepSize` quantization (`40%` top-5 rejection rate).
4. **Original `|a| >= 0.25` (`$5.00`) quantized minimum (`RT-P0-03`)**: **`0 / 517`** symbols satisfy `smallest_valid_order_usdt <= $5.00`. Even `$5.00` deltas (`|Δa| = 25%` of `$20` slot) and `$2.00` deltas (`10%`) reject **`30 / 30`** top-30 coins.
5. **Any paid cloud VPS (`$5–$20/mo`)**: `60%–240%/yr` fixed-cost drag destroys any realistic systematic edge (`SR_log = 3.10–12.10` break-even at `20%` vol before turnover costs; `3.50–5.09` at `$5/mo` with `52×–260×/yr` turnover at `15.29 bp`).
6. **Low-granularity high-unit-step alts (`BNBUSDT` `$4.68`, `UNIUSDT` `$4.48`, `NEARUSDT` `$2.25`)**: `5.6%–11.7%` half-step rounding error on a `$20` slot (excluded by the pre-registered `step <= $1.00` gate).

### Snapshot Freshness, Depth & Vol-Target Caveats (Red Team `RT-P0-06`, `RT-P0-07`, `RT-P0-08`)
- **`RT-P0-06` (Stale live snapshots & thin L1 touch depth, `measured`):** `exchangeInfo.serverTime = 2026-12-24T09:11:55.805Z` lagged `_fetched_utc` (`17:30:09Z`) by **`8.30h`**; `ticker_prices.json` timestamps span `16:18:45–17:30:08Z` (**`71 min`** staleness); `book_tickers.json` spans `17:17:42–17:30:09Z` (**`12.5 min`** staleness). On `top5_prereg_100`, L1 touch depth (`bid_qty × mid` / `ask_qty × mid`) is paper-thin on 3 of 5 names: **`ZECUSDT = $57 / $867`**, **`SKYAIUSDT = $78 / $293`**, **`HYPEUSDT = $2,325 / $140`** (a single `$20` market sell sweeps **`35%`** of `ZECUSDT` and **`26%`** of `SKYAIUSDT` L1 bid). Under `3×` and `5×` spread stress (`assumed` + `4 bp` / `10 bp` slip), mean RT cost on `top5_prereg_100` jumps from `11.29 bp` (calm floor) / `15.29 bp` (base stress) to **`17.88 bp`** (`3× + 4 bp`) and **`26.47 bp`** (`5× + 10 bp`; `SKYAIUSDT = 36.64 bp`). Phase 2+ code must enforce quote freshness `<= 5s` and evaluate L2 book depth.
- **`RT-P0-07` (`20%` vol-target slot failure & floor-only rounding, `measured` arithmetic, `assumed` `ρ = 0.70`, `N = 5`):** On `top5_prereg_100` (`$20`/slot), `σ_i = 60%` (`|a| = 0.382`, `$7.65`/slot) and `80%` (`|a| = 0.287`, `$5.74`/slot) fit **`5 / 5`**, but **`σ_i = 100%` (`|a| = 0.229`, `$4.59`/slot) and `σ_i = 120%` (`|a| = 0.191`, `$3.82`/slot) fit `0 / 5`**. Exact **floor-to-step** error at `$7.60` (`scale = 0.38`) is **`8.55%`** on `HYPEUSDT` (`$6.95` vs `4.57%` half-step) and **`7.84%`** on `ZECUSDT` (`$7.00` vs `5.12%` half-step) — up to `~2×` nearest-half-step. Phase 1+ must simulate exact floor rounding under rolling `Σ_t`.
- **`RT-P0-08` (Turnover drag):** See Sec 4 note — `local_pc_0` `BE_SR_log = 0.10` omits turnover drag and unpriced PC electricity.

---

## 7. Escalation Recommendation (Phase 0 Sec 6.2)

**Trigger Hit — Capital Viability Decision Required:** `100 USDT` fails `N = 30` execution (`0/30`), fails `BTC`/`ETH` multi-coin live execution (`$99.31`/`$20.52`), fails original `|a|>=0.25` (`$5.00`) quantized minimum (`0/517`), fails `10%` incremental rebalancing (`0/30`), fails `20%` vol-targeting at `>= 100%` altcoin vol (`0/5`), and fails paid-VPS fixed-cost viability (`60%/yr` at `$5/mo`). Before Phase 2+ execution engineering, owner should confirm one of:
1. **Paper trading on full `N = 30` research universe** (`$0` hosting, realistic filter/rounding simulation at `$100` / `$1,000` / `$10,000`).
2. **Live `100 USDT` test strictly as a mechanics check** on pre-registered alt-only `N = 3–5` (`$0/mo` local PC, coarse binary/large-step rebalances only, accepting `1.95%` half-step noise or `0.33%` strict tier).
3. **Raise minimum live capital to `>= $1,200`** (alt-only `N = 5` + `$5/mo` VPS at `5%/yr` cap) or **`>= $5,000`** (includes `BTC`/`ETH` in `N = 5`).
