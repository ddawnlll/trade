# Phase 15 Step 2 Report — Kaldıraca Göre CPPI Freni

**Prereg:** `phase15_preregistration.md` (SHA-256 `D3E0226A…`, koşu öncesi kilitli) · **Sonuç JSON:** `phase15_step2_results.json`

## Pretrain ekranı (9 konfigürasyon)
| Lev | Kol | %/ay | Sharpe | MaxDD | P30 | Fren-günü* | Gerçekleşen vol |
|---|---|---:|---:|---:|---:|---:|---:|
| 2× | A sabit | +%2,88 | 1,54 | %17,7 | %2,59 | %39 | %24,0 |
| 2× | B ölçekli | +%3,08 | 1,57 | %18,5 | %3,42 | %2 | %25,2 |
| 2× | C kapalı | +%3,09 | 1,58 | %18,5 | %3,36 | — | %25,2 |
| 2,5× | A sabit | +%3,44 | 1,56 | %20,6 | **%7,53** | %51 | %28,7 |
| 2,5× | B ölçekli | +%3,84 | 1,59 | %22,4 | **%11,32** | %1 | %31,5 |
| 2,5× | C kapalı | +%3,85 | 1,59 | %22,4 | **%11,26** | — | %31,6 |
| 3× | A sabit | +%4,06 | 1,61 | %23,0 | **%13,56** | %54 | %33,0 |
| 3× | B ölçekli | +%4,58 | 1,61 | %25,9 | **%23,0** | %0 | %37,9 |
| 3× | C kapalı | +%4,59 | 1,61 | %25,8 | **%22,9** | — | %37,9 |

\*Fren-günü = equity-DD'si o kolun dd_start'ını aşan günlerin oranı (proxy). C kolunda (dd_start=0) anlamsızdır.

## Selection (seçilen kollar, tek bakış)
| Lev | Seçilen kol | %/ay | Sharpe | MaxDD | P30 | Fren-günü | Vol |
|---|---|---:|---:|---:|---:|---:|---:|
| 2× | C kapalı | +%3,92 | 1,84 | %16,8 | **%1,07 ✓** | — | %27,0 |
| 2,5× | A sabit (fallback) | +%4,51 | 1,79 | %18,4 | %3,51 ✓ | %30 | %32,5 |
| 3× | A sabit (fallback) | +%5,03 | 1,74 | %20,8 | **%8,84 ✗** | %44 | %37,9 |

## Yorum
1. **Ölçekli fren (B) fiilen "kapalı" koluyla aynı:** dd_start=0,08×lev olduğu için DD o eşiğe neredeyse hiç ulaşmıyor (pretrain'de %0–2 gün). Kullanıcı hipotezi kısmen doğru (sabit fren 5×'te %78 gün devredeydi) ama vol-oranlı düzeltme freni tamamen devre dışı bırakıyor — kuyruk riski geri geliyor (2,5× pretrain P30 %11,3; 3× %23).
2. **Sabit fren (A) kuyruğu bastırıyor ama yetmiyor:** 2,5×'te pretrain P30 %7,5, 3×'te %13,6 — iki dönemde de <%5 koşulu yalnız **2× kolunda** (C, her iki dönemde de geçti: %3,36 / %1,07) sağlanıyor.
3. **İşletim kararı:** K1 v2 kaldıraç tavanı **2×**. 2,5×/3× bu hedef oynaklıklarda fren tasarımından bağımsız olarak P30 kapısını geçemiyor; daha fazla fren varyantı aranmadı (prereg kuralı).
4. İlginç bulgu: C kapalı 2×, sabit frenli K1 2×'e göre Selection'da daha iyi (+%3,92 vs +%3,80 rebuilt, Sharpe 1,84 vs 1,82) — 2×'te frenin getirisi maliyetten ibaret görünüyor; ama bu fark tek Selection bakışına dayalı, pretrain'de de C≈B>A sıralaması aynı yöndeydi.

**Adım 2 bitti sayılması:** 2×'te kapı iki dönemde de geçti; 2,5×/3× açıkça elendi ve v2 kapsamından çıkarıldı (gizli deneme yok).
