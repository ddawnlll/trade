# Phase 15 Step 4 Report — Funding-Duyarlı Carry Kuralı

**Prereg:** `phase15_step4_preregistration.md` (SHA-256 kilitli) · **Sonuç JSON:** `phase15_step4_results.json`
**Taban:** Step 3 seçimi V2 (2×, κ12, dilim %50, CPPI kapalı). Kural: 168s fonlama büyüklüğü (günlük ≥ eşik) ise carry ağırlığı 0,75, değilse 0,50.

## Pretrain ekranı
| Varyant | %/ay | Sharpe | P30 | Turnover |
|---|---:|---:|---:|---:|
| Baz (sabit %50) | +%3,32 | 1,756 | %1,55 | 22,2 |
| A1 (thr p50=0,000406) | +%3,83 | 1,987 | %2,36 | 22,7 |
| **A2 (thr p75=0,000957) — SEÇİLDİ** | **+%3,94** | **2,053** | %1,85 | 22,7 |

## Selection (seçilen tek bakış)
| Koşu | %/ay | Sharpe | P30 | Ann LogG |
|---|---:|---:|---:|---:|
| A2 seçilen | +%3,54 | 1,773 | %0,59 | 0,4179 |
| Step 3 V2 (baz) Selection | +%3,52 | 1,74 | — | 0,4156 |

## Yorum
- **Bitti kriteri sağlandı:** Pretrain Sharpe 1,756 → 2,053 (+%17) ve Selection ann_log_growth bozulmadı (0,4156 → 0,4179, +%0,02pp aylık eşdeğeri).
- Dürüst ölçek: Selection iyileşmesi çok küçük (+0,02pp/ay); asıl kazanç pretrain'de. Kural, fonlamanın yüksek olduğu rejimlerde carry'ye yüklenerek pretrain'deki fırsatları yakalıyor; Selection'da fonlama sıkışık olduğu için eşik daha seyrek aşılıyor ve etki nötrleşiyor.
- Maliyet/turnover profili baza yakın (turnover 22,7 vs 22,2) — kural sinyal büyüklüğünü değil bileşimi değiştiriyor.
- Src preset'i: `k1v2_adaptive_carry_2x` (thr=0,000957, boost=0,75). Birim testleri: ağırlık geçişi, yetersiz geçmişte baza düşüş, preset wiring.

## Denetim düzeltmesi (2026-12-27, bağımsız denetim sonrası)
- **Kıyas kayması:** Yukarıdaki "Selection bozulmadı" hükmü Step 3 V2'ye göredir; özgün K1 2× Selection'da +%3,80/ay ile v2'nin +%3,54'ünden hâlâ önde. v2, K1'den **daha iyi olduğu kanıtlanmış değildir** — gerçek kazancı düşük maliyet ve taker_2x dayanıklılığıdır. Sharpe farkının %90 aralığı sıfırı içerir (denetim hesabı −0,34…+0,23).
- **Kural seyrekli çalışıyor:** Eşik Selection günlerinin yalnızca ~%8,8'inde aşılıyor (bu turda panelden yeniden hesaplandı: 431 günün 38'i); pretrain'de %25,0. Kural zayıf fonlama döneminde carry payını azaltmıyor, yalnızca güçlü dönemde artırıyor — etkisi bu yüzden küçük.
