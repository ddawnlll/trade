# K1 v2 Paper Tracking Log (started 2026-12-27)

**Profile:** `k1v2_adaptive_carry_2x_top30_pit_10000` · **State:** `data/paper/k1v2_adaptive_carry_2x_top30_pit_10000_state.json`
**Ledger:** `data/paper/k1v2_adaptive_carry_2x_top30_pit_10000_ledger.jsonl` · **Mode:** PAPER_LIVE (read-only public API, `LIVE_ORDERS_DISABLED=True`)

| Zaman (UTC) | Komut | Sonuç |
|---|---|---|
| 2026-12-27T08:28:08Z | `paper-step --strategy k1v2_adaptive_carry_2x --account 10000 --universe top30_pit --dry-run` | Başarılı: 30 sembol, equity_after $9.995,60, maliyet $4,40, fetch_errors {} |
| 2026-12-27T08:28:49Z | `paper-step` (dry-run olmadan, state'li ilk adım) | Başarılı: PAPER_LIVE, equity_after $9.995,603, gross/equity %28,7, state+ledger yazıldı |

**Takip notu:** Adım 5'in "bitti" tanımı gereği implementasyon + parite + takip başlatma tamamdır; 3–6 aylık canlı gözlem bu goal dışında, aynı state/ledger üzerinden sahibince sürdürülür. Aynı ref_ms ile tekrar adım idempotent skip üretir (test kanıtı: `tests/test_phase15_step5_paper.py::test_full_step_smoke_and_idempotency`).

## Denetim düzeltmesi (2026-12-27)
- Yukarıdaki tek adım **arşivlendi**: `data/paper/archive_20261227_pre_scheduler/` (o adım 800s geçmiş veriyle koşulmuştu; Final dönemine taşan kısmı nedeniyle temiz takip sayılmaz).
- **Zamanlayıcı kuruldu:** LaunchAgent `com.trade.paperdaily` her gün 03:05 yerel (+03) = 00:05 UTC'de `research/phase15/paper_daily.sh`'i çalıştırır; script **2027-01-04 UTC öncesi çalışmaz** (guard ile doğrulandı). Böylece ilk takip adımı 4 Ocak 00:00 UTC mumuyla atılır ve 720s sinyal geçmişi tamamen Final sonrası veriye dayanır.
- İki strateji yan yana izlenir: `k1_c3_house_static_2x` (sabit K1) ve `k1v2_adaptive_carry_2x` (v2), ayrı state/ledger profilleriyle, $10.000 paper hesaplar.
