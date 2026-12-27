# Phase 16 Verification Report

**Tarih (UTC):** 2026-12-27T09:44:30.705662+00:00 · **Sonuç:** **10/10 PASS**

Tüm sayılar rapor metinlerinden değil, ham JSON/parquet çıktılarından yeniden hesaplanmıştır.

| # | Kontrol | Durum | Detay |
|---:|---|---|---|
| 1 | `live_orders_disabled_and_allowlist` | **PASS** | LIVE_ORDERS_DISABLED=True, families=['e6', 'k1_c3_house_static', 'k1v2_adaptive_carry', 'n4_btcspill', 's1_e6_btc'] |
| 2 | `cash_carry_prereg_sha256` | **PASS** | sha256=a90b0d87e11bd1f0... |
| 3 | `spot_unsealed_and_manifest` | **PASS** | rows=755737, max_ts=1702854000000 < 1702857600000, manifest_files=1050 |
| 4 | `modal_smoke_pnl_reproduction` | **PASS** | K1=6967.8518 (Δ=0.0018), v2=6379.5972 (Δ=0.0028) |
| 5 | `paper_parity_all_1078_days` | **PASS** | k1_c3_house_static_2x: days=1078 pairs=32085 max_w=6.93e-13 max_q=0.0 flips=0 single=0; k1v2_adaptive_carry_2x: days=1078 pairs=32085 max_w=6.93e-13 max_q=0.0 flips=0 single=0 |
| 6 | `paper_seal_gate_and_archive` | **PASS** | early_rejected=True, archive_ok=True, FIRST_LIVE_STEP_MS=1799024700000 |
| 7 | `scheduler_geoblock_evidence_and_launchd_staged` | **PASS** | modal_http=451, plist_staged=True, installed=False |
| 8 | `cash_carry_recomputed_kill_and_conservation` | **PASS** | Pretrain H14_M10 SR=5.036; Selection 1x SR=0.683 (<1.0), 2x Ret=-3.53% (<=0); max_cons_err=1.20e-10 |
| 9 | `nautilus_1_231_0_independent_engine` | **PASS** | ver=1.231.0, pytest_no_skips=True, K1_diff=0.0076%, v2_diff=0.0063% |
| 10 | `deliverables_present` | **PASS** | all present |
