# Frozen Candidate Card — C3 / K1 (Selection kanıtı, Final AÇILMADI)

**Freeze tarihi:** 2026-12-26 · **Durum:** DONDURULDU (bkz. `freeze_manifest.sha256`) · **Mühür:** Final dilim (`>= 2023-12-18`) okunmadı.
**Kaynaklar:** rebuilt-panel rerun `frozen_candidate_results.json` (bu klasör) · Phase 12 raporu · Phase 10 raporu · Phase 13/14 verify zinciri.

## Donmuş adaylar
| Aday | Preset | Sinyal | Stop/risk |
|---|---|---|---|
| C3 1× | `c3_ortho_n4_carry` | 0,50·N4 + 0,50·Carry168_CS (0 ML) | stopsuz, VolNorm σ=0,12 |
| C3 2× | `c3_ortho_n4_carry_2x` | aynı | σ=0,24 |
| K1 1× | `k1_c3_house_static` | C3 taban | SL=10×ATR, CPPI deadband, net-cap 1,0 |
| K1 2× | `k1_c3_house_static_2x` | C3 taban | SL=10×ATR, CPPI, net-cap 1,5 |

## Selection OOS — `$10,000 top30_pit`, taker_1x, 14,17 ay
İki kolon: **rebuilt panel** (2026-12-26'da bu checkout'ta yeniden üretilen panel; dondurma referansı budur) ve **özgün panel** (Phase 10/12 raporlarındaki değerler). Fark = panel rebuild sapması (patch indirme farkları), strateji değişikliği değil.

| Aday | Rebuilt: Net PnL / %ay | Rebuilt: SR / DD / P30 | Rebuilt: ex-SOL / ex-23-03 LogG | Özgün: Net PnL / %ay | Sapma |
|---|---|---|---|---|---:|
| C3 1× | +$3,032.45 / +%1,89 | 1,72 / %10,3 / 0,000 | +0,1940 / +0,2371 | +$3,114.11 / +%1,93 (Ph10) | −%2,6 |
| C3 2× | +$6,867.44 / +%3,76 | 1,77 / %19,3 / 0,022 | +0,3836 / +0,4688 | +$7,118.83 / +%3,87 (Ph10) | −%3,5 |
| K1 1× | +$3,214.54 / +%1,99 | 1,81 / %8,8 / 0,000 | +0,2069 / +0,2487 | +$3,242.59 / +%2,00 (Ph12) | −%0,9 |
| K1 2× | +$6,967.85 / +%3,80 | 1,82 / %15,7 / 0,008 | +0,3831 / +0,4724 | +$7,148.86 / +%3,88 (Ph12) | −%2,5 |

Şok testleri (rebuilt): dört adayda da correlated −%30 **OK**, adversarial −%30 **OK**, likidasyon 0, ruin yok (`frozen_candidate_results.json:crash_tests`).

## İstatistiksel uyarılar (gizlenmemeli)
- **DSR düşük:** C3 DSR(K=666/676) ≈ %4,7 (1×) / %5,4 (2×); K1 DSR(K=858) ≈ %2,1 / %2,3. Yani ~8.800 deneme sonrası bu Sharpe'ların şans bileşeni dışlanamıyor; Final tek-atış testi bu yüzden değerli ama sonucu da tek örneklem olacak.
- **Funding rejimi:** Pre-train funding ortalaması +0,214 bps/h → Selection −0,025 bps/h (Phase 10). Carry bacağı Final'de de sıkışık rejim görürse katkı azalabilir.
- **2× kuyruk riski:** 12 ayda ≥%30 DD olasılığı MC ile 1×'te ~0, 2×'te %0,8–2,2 (rebuilt). 5×+ presetler bu pakete **dahil değildir** (P30 %30+).
- **$100 hesabı bu pakette yoktur:** alt5'te min-notional reddi (%59) yapısal engel; $100 iddiası üretilmez.

## Kanıt zinciri (önceki goal)
- Phase 13 meta-labeling: **KILL** (val kapısı; `research/phase13/phase13_report.md`, verify 10/10 PASS)
- Phase 14 tick: **KILL** (maliyet kapısı; `research/phase14/phase14_report.md`, verify 6/6 PASS)
- Looped ~9.4M: pretrain kapısı geçti, Selection K1'in %26 gerisinde (`verification_report_looped.md` 15/15 PASS)
- Ledger appendix: `research/phase14/trials_phase13_14_appendix.parquet` (traded K=862)

## Dondurma beyanı
Bu kart ve referans verdiği artefaktlar `freeze_manifest.sha256` ile hash'lendi. Karttaki sayılar `frozen_candidate_results.json` ile birebir aynıdır; herhangi bir değişiklik paketin yeniden dondurulmasını gerektirir. **Bu paket Final dilimini açmaz; koşma kararı sahibe aittir (bkz. `DECISION_PACKAGE.md`).**
