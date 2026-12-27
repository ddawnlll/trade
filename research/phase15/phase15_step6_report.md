# Phase 15 Step 6 Report — Spot-Perp Baz Arbitrajı

**Prereg:** `phase15_step6_preregistration.md` (SHA-256 kilitli) + Amendment disiplini (yalnızca unsealed aylar) · **Sonuç:** `phase15_step6_results.json` (+ brüt tanı: `phase15_step6_gross_diagnostic.json`)
**Kapsama:** Spot 1h aylık 1080 çiftin 1050'si indi (30 eksik, coverage loglu); spot close panel saatleriyle birebir eşleştirildi.

## Net sonuçlar (kilitli günlük rebalance + taker maliyetler)
| Eşik (pretrain) | Sharpe (ann.) | Kümülatif |
|---|---:|---:|
| thr=1,0 | −17,01 | −%67,25 |
| thr=1,5 | −13,38 | −%65,99 |
| **thr=2,0 (seçilen)** | **−5,59** | **−%43,76** |

Selection (thr=2,0): Sharpe **−4,47**, kümülatif **−%42,78**, K1v2 günlük getirileriyle korelasyon **0,162**.
**Kapı: ADVANCE = False** (Sharpe ≥1 koşulu açıkça sağlanmadı) → **KILL** (goal'ün kabul kriterindeki kill kolu).

## Brüt tanı (maliyet=0 aynı koşu)
Maliyetler sıfırlanınca pretrain Sharpe'ları +12,8 / +11,9 / +8,8 ve Selection (thr=1,0) +11,68 çıkıyor. Yani baz ortalamaya-dönüş sinyali **brüt olarak güçlü**; kilitli yürütme (her gün hedefe tam rebalance, taker ücretler) günde ~29bp sürüklenme yaratarak kenarı tamamen yiyor. Bu bir fırsat değil, bir yürütme dersi: histerezisli (eşik-altında pozisyonu tutma) veya maker'lı yürütme ancak yeni ön-kayıtlı bir varyant olarak denenebilir; Step 6 kapsamında denenmedi.

## Karar
Spot-perp baz kolu, kilitli taker yürütmeyle **KILL**. Bağımsız kaynak bu turda üretilmedi; K1 v2'nin bacakları (trend+carry) son haliyle kalıyor.

## Denetim açıklaması (2026-12-27)
Brüt tanı koşusu (maliyet=0) Selection'ı thr=1,0 ile de okudu; bu, prereg'deki "tek bakış" kuralının dışına çıkan **ikinci bir Selection bakışıdır** ve burada açıkça beyan edilir. Net KILL hükmü birincil (kilitli) koşudan gelir ve bundan etkilenmez. Bağımsız denetim ayrıca sinyalden 1 saat gecikmeli icrada brüt kazancın belirgin düştüğünü hesapladı; bu goal kapsamında yeniden koşulmadı. Histerezisli/maker'lı yürütme ancak yeni ön-kayıtlı bir varyantla denenebilir.
