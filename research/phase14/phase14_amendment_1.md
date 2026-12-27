# Phase 14 Amendment 1 — Veri Erişilebilirliği Sapması (2026-12-26, koşu öncesi)

**Orijinal prereg:** `phase14_preregistration.md` (SHA-256 kilitli, değiştirilmedi).
**Neden:** Kilitli örneklem (aggTrades + bookTicker aylık, 4 ay × top30) HEAD census ile ölçülünce pratik dışı çıktı:

| Stream | 2021-05 | 2021-11 | 2023-03 | 2023-10 |
|---|---|---|---|---|
| aggTrades aylık (BTC/ETH/SOL/DOGE/ADA) | 177MB–1.433MB/dosya, 200 | 147MB–562MB, 200 | 56MB–732MB, 200 | 30MB–468MB, 200 |
| bookTicker aylık | **404 (yok)** | **404 (yok)** | **404 (yok)** | 780MB–4.239MB/dosya, 200 |

- bookTicker aylık arşivi örneklem aylarının ilk üçünde mevcut değil → H14-2 (queue imbalance) kilitli örneklemde test edilemez.
- aggTrades aylık toplamı ~40 GB mertebesinde olurdu; 1m klines aynı dakika-agregat taker akışını (taker_buy_quote_volume) ~2 MB/dosya ile verir.

**Revize örneklem (bu amendment):**
1. **H14-1/H14-3/H14-4/H14-5/H14-6:** futures-um **1m klines** aylık (aynı 4 ay × top30_pit). Kaybedilen: trade-seviyesi büyüklük dağılımı (large-trade payı) ve tick-zamanlama; kazanılan: tam örneklem uygulanabilirliği. Kyle λ proxy'si 1m close değişimi / işaretli hacim ile hesaplanır.
2. **H14-2 (queue imbalance):** yalnızca sub-test — bookTicker **günlük** 2023-10-16/17/18 × {BTC, ETH, SOL} (dosya ~50–160 MB/gün). Sonuç yalnızca bu pencerede geçerlidir; genelleme iddiası yoktur.
3. Kapılar, ufuklar, maliyet modeli ve ADVANCE/KILL kriterleri prereg'deki hâliyle aynen geçerli; değişen yalnızca veri kaynağı çözünürlüğüdür.

Bu sapma `phase14_report.md`'de açıkça tekrarlanacaktır; gizli genişleme yapılmadı.
