# Data Version Pin — Phase 15 Step 1 (2026-12-27)

**Pinned panel (this checkout):** `data/unsealed_panel/` rebuilt 2026-12-26 from
Binance Vision futures-um monthly archives (curl; urllib fails through this proxy)
via `research/phase13/bootstrap_1d_cache.py`, `bootstrap_1d_patches.py`,
`bootstrap_panel_cache.py` + `research/phase2/build_unsealed_dataset.py`.
Hashes: `data_version_manifest.sha256` sibling file (hourly_panel.parquet,
warmup_2020_12.parquet, monthly_universe.parquet, dataset_manifest.json).

## Why PnL references drifted 1–4% (parity tests, now updated)
Original Phase 2 panel was built on a machine with a warm Phase 0 S3 cache.
This checkout had no cache, so the panel was rebuilt from fresh downloads.
Known rebuild differences vs the original cache:
- Daily 1d gap patches (2022-02-26..28, 2022-04-01..02): curl-downloaded after
  urllib failures (first attempt: 96 ok / 155 URLError; final curl pass merged
  691 patch rows). Coverage per symbol may differ from the original cache.
- fundingRate monthly: 11× http_404 during build (genuinely absent archives).
- Resulting Selection PnL drift vs original references (all upward):
  p1_e6 +1,29% (1971,55 → 1997,05), l3_e6_5x +3,72% (11887,13 → 12329,29),
  n4_btcspill +2,62% (2691,26 → 2761,89), n4_5x +1,20% (18800,10 → 19026,41).
  K1 anchors drifted −0,9%/−2,5% vs Phase 12 printouts (different sign by
  strategy — consistent with small funding/patch-row differences, not code change;
  engine code for these paths was unchanged between Phase 12 and the rebuild).
Parity test references were updated to the rebuilt-panel values **after** this
cause was verified; tolerances were not loosened.

## Missing artifacts in this checkout (tests skip explicitly, with reasons)
- Phase 6: `research/phase6/checkpoints/t4_residual.pt` + `scaler_pretrain.json` (gitignored) → t4 parity + RT-SRC-15 skip.
- Phase 7: `research/phase7/checkpoints/signals_phase7.npz` + `m5_lin8.json` (gitignored) → RT-P7-10 skip.
- Phase 12 signal NPZ (`signals_phase12.npz`): K2–K4 not reproducible here (K1 is 0-ML and reproducible).
- `nautilus_trader` package not installed → `test_nautilus_bridge.py` module-level skip.
Restoring these requires retraining (out of scope for this goal: "yeni büyük model eğitme");
the looped Phase 14 NPZ (`research/phase14/checkpoints/signals_phase14.npz`) IS present locally.

Seal: panel max_open_time_ms = 1702854000000 (2023-12-17T23:00Z) < SEALED_CUTOFF_MS.
