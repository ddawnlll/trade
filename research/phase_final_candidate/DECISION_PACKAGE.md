# Karar Paketi — Donmuş C3/K1 Adayı ve Final Dilim Kararı

**Tarih:** 2026-12-26 · **Kapsam:** Bu paket mühürlü Final dilimini (`>= 2023-12-18`) **AÇMAZ**. Karar sahibindir.
**Donmuş adaylar:** C3 (`c3_ortho_n4_carry`, 0 ML) ve K1 (`k1_c3_house_static`, C3 + geniş stop + CPPI), 1×/2× — bkz. `CANDIDATE_CARD.md` (SHA-256 `freeze_manifest.sha256` ile kilitli, verify 9/9 PASS).

## Kanıt özeti (Selection, rebuilt panel)
| Aday | %/ay | Sharpe | MaxDD | P30 | DSR notu |
|---|---:|---:|---:|---:|---|
| C3 1× | +%1,89 | 1,72 | %10,3 | 0,000 | DSR(K=666) %4,7 |
| K1 1× | +%1,99 | 1,81 | %8,8 | 0,000 | DSR(K=858) %2,1 |
| C3 2× | +%3,76 | 1,77 | %19,3 | 0,022 | DSR %5,4 |
| K1 2× | +%3,80 | 1,82 | %15,7 | 0,008 | DSR %2,3 |

Phase 13 (meta-labeling) ve Phase 14 (tick + Looped-10M) kolları bu adayları **geçemedi**; yeni aday üretilmedi. DSR'lar çoklu-test düzeltmesiyle düşük — Seçim'deki +%2–4/ay'ın ne kadarının şans olduğu bilinmiyor. Final testi bu belirsizliği çözen tek kaynaktır, ama tek örneklemdir.

## Seçenekler

### A) Tek seferlik Final testi (önerilen aday: K1 1×)
- **Ne yapılır:** Önce Final-test protokolü (Phase 5 donmuş spec'i) gereği: freeze hash'leri doğrulanır, **yalnızca bir aday** (öneri: `k1_c3_house_static` 1× — stoplu/CPPI'lı, en düşük DD/P30) için Final paneli üretilir ve sonuç ne olursa olsun raporlanır. 2× veya ikinci aday koşulmaz (çoklu-test enflasyonu yok).
- **Maliyet:** Mühendislik işi (panel builder'ın Sealed slice'a kontrollü genişletilmesi + unlock protokolü) + tek koşu. Para maliyeti yok denecek kadar az; asıl maliyet **mührün geri dönüşsüz açılmasıdır** — Final bir daha "bakılmamış" olamaz.
- **Risk:** Tek örneklem varyansı büyük; sonuç ne olursa olsun DSR düzeltmesiyle yorumlanmalı. Sonuç kötü çıkarsa strateji çöpe atılır, iyi çıkarsa bile canlıya çıkış ayrıca DSR/likidite doğrulaması ister.

### B) Paper-step takip (executor önerisi: önce bu)
- **Ne yapılır:** Canlı public veriyle gölge takip; mühür bozulmaz, maliyet sıfır.
- **Dürüst engel:** Mevcut `paper-step` yalnızca `p1_e6`, `n4_btcspill`, `s1_e6_btc` destekliyor; C3/K1 için paper engine'e genişletme gerekir (causal rolling getiriler + funding/basis canlı hesabı). Tahmini iş: orta ölçekli mühendislik, yeni sinyal kodu değil — dondurulmuş preset'lerin canlı karşılığı.
- **Değer:** 3–6 aylık canlı kâğıt getiri, Seçim sonrası rejimde (2024+) adayların hâlâ çalışıp çalışmadığını mührü bozmadan gösterir.

### C) Dur
- **Ne yapılır:** Hiçbir şey. Paket arşivde kalır; Final mührü bozulmadan gelecek araştırmalara saklanır.
- **Değer/maliyet:** Sıfır risk, sıfır bilgi. Piyasalar ve fonlama rejimleri değiştiği için ileride bu dondurulmuş adayların Final'deki anlamı da seyrelir.

## Executor önerisi
**B → gerekirse A.** Önce paper-step genişletmesiyle canlı gölge kanıt topla (mühür sağlam). Hâlâ kesin cevap istenirse A: tek aday **K1 1×**, ön-kayıtlı protokolle, sonuç ne olursa olsun tek sefer. C yalnızca fonlama rejimi veya strateji ailesine olan güven tamamen kaybolduysa.

## Ek (2026-12-27): Phase 15 K1 v2 güncellemesi
Donmuş C3/K1 adaylarına ek olarak **K1 v2** üretildi: `k1v2_adaptive_carry_2x` (2× tavan, CPPI kapalı, κ12 bant, %50 dilim, fonlama-adaptif carry) Selection'da **+%3,54/ay, Sharpe 1,77** (verify 13/13 PASS, `research/phase15/`). K1 paper takibi canlı başlatıldı. Seçenekler aynı sırayla geçerli: (A) Final testi artık K1 1× yerine **K1 v2 2×** ile tek aday olarak koşulabilir; (B) paper takip sürüyor; (C) dur. **Final dilim açılmamıştır.** Bu ek, dondurulmuş kartın hash'li dosyalarını değiştirmez.

## Bu paketin doğrulaması
`verify_frozen_candidate.py` → **9/9 PASS**: freeze SHA'ları (12/12), panel mühür assert'i, 4 adayın deterministik rerun PnL eşleşmesi (Δ=0). Önceki zincir: Phase 13 verify 10/10, Phase 14 verify 6/6, Looped verify 15/15. Ledger appendix: `research/phase14/trials_phase13_14_appendix.parquet` (traded K=862).
