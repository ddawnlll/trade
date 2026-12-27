# Phase 17 Verification Report

**Tarih (UTC):** 2026-12-27T15:19:30.193812+00:00 · **Sonuç:** **9/9 PASS**

Tüm temel sayılar ham saatlik getirilerden yeniden hesaplanmıştır.

| # | Kontrol | Durum | Detay |
|---:|---|---|---|
| 1 | `live_orders_disabled` | **PASS** | LIVE_ORDERS_DISABLED=True |
| 2 | `prereg_lock_before_2024_data` | **PASS** | sha=a3deb4a85e463edd..., dt_to_panel=2076s, dt_to_exam=2194s |
| 3 | `v3_and_v1_seals` | **PASS** | v3_max=1735686000000 < 1735689600000, leg_max=1702854000000 < 1702857600000, blocked_2025=True |
| 4 | `legacy_smoke_targets` | **PASS** | K1=6967.8518, v2=6379.5972 |
| 5 | `exam_2024_recomputed_from_hourly` | **PASS** | K1 1x: Ret=+31.00% SR=1.142 | v2 1x: Ret=+49.78% SR=1.692 |
| 6 | `walkforward_recomputed_and_kill_verified` | **PASS** | 84 jobs; v3 SR=1.4674, K1 SR=1.3270, v2 SR=1.4880 -> gate1_pass=False (KILL); ex-SOLUSDT=$+13911.11 |
| 7 | `nautilus_candidate_verified` | **PASS** | ver=1.231.0, diff=0.0076%, fee_diff=0.0 |
| 8 | `paper_launchd_swapped_cleanly` | **PASS** | old_archived=True, new_installed=True, in_launchctl=True |
| 9 | `deliverables_present` | **PASS** | all present |
