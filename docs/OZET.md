# Özet: Binance USDT-M Vadeli Araştırma & Faz 11 + Faz 12 ("Kasa" & C3+H4 Walk-Forward Hibrit)

**Tarih:** 26 Aralık 2026 · **Durum:** Faz 0–12 tamamlandı (**mühürlü Final dilim hâlâ kapalı**) · **Kâr vaadi yoktur.**

## Faz 12 — `phase12_c3_house_ppo` (26 Aralık 2026): C3 + H4_house_ppo + Nedensel Walk-Forward Post-Train
- **Ön kayıt:** [phase12_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase12/phase12_preregistration.md) (`SHA-256: D1DBA4780C604CCC9B4203781BE49060AD7B55B709EE801BC38D513C19581903`). `K2/K3/K4` için 30 günlük takvim, 180 günlük pencere, 14 günlük holdout, 24 saatlik embargo ile yalnızca olgunlaşmış Selection etiketleri kullanıldı; 6 tohum × 14 güncelleme (kabul: K2 5/9/9, K3 9/8/6). Final dilim okunmadı.
- **Sonuç (`$10.000 top30_pit`, `taker_1x`, Selection OOS):** `K1` (%0 ML, C3 + 10×ATR geniş stop + CPPI) `1× +$3.242,59` (`+2,00%/mo`, DD `%8,77`, `P30 0,000`), `2× +$7.148,86` (`+3,88%/mo`). `K2` (yalnız interval/risk PPO) `2× +$7.229,47` (`+3,91%/mo`, DD `%15,67`, `P30 0,0076`, `ex-SOL +0,384`, `ex-23-03 +0,485`, `taker_2x LogG +0,294`) en iyi **sert-güvenli** aday; `DSR(858)=%2,41` ve K1/C3'e karşı PPO kazancı anlamlı değil (`p=0,102 / 0,463`). `K4` CPPI'sız `5× +$23.774,65` (`+8,97%/mo`, `P30 0,665`) ve `7× +$40.419,33` (`+12,10%/mo`, `P30 0,959`, adversarial `-%30` RUIN) hedefe aylık olarak yaklaşsa da **sert risk kısıtlarını ihlal ediyor**.
- **Hedef (`P12-GOAL-9`):** **MISS** — `P30_base < %5`, `taker_2x > 0`, `ex-SOL > 0`, `ex-2023-03 > 0`, korele crash ruin yok ve aylık bileşik ≥ %9 koşullarının tamamını sağlayan varyant yok. En yakın güvenli aday `K2_c3_intervals_ppo_lev2x_s24`: **`+3,91%/mo`**, `DSR %2,41` (doğrulanmamış).
- **Doğrulama:** `verify_phase12.py` **13 PASS / 0 FAIL**; `trials.parquet` `7.911 → 8.775` satır (`P12-7912..P12-8775`, `K=858/865/868`); nedensellik perturbasyonu `max|Δ|=0.0`; 3 bağımsız replay `ΔPnL=0.0`; `NautilusTrader 1.231.0` parite `K2_s12 %0,008`, `K4_7x %0,009` (PASS); `pytest` 82/82.
- **Karar:** Final dilim kapalı; canlıya çıkış yok. C3 tabanı + 10×ATR geniş stop + CPPI (`1×–2×`) araştırma açısından en makul; C3/H4 RL interval güncellemesi bu örneklemde istatistiksel olarak kanıtlanmadı.

## 1. Bu Turda Ne Test Edildi?
Tüm eğitim ve yürütme sistemi **kaldıraç-koşullu (`1×/2×/3×/5×`)**, **asimetrik stop-loss (`1R = 2×ATR_24`, `+1R`'de breakeven `+0,15R`, Chandelier `2,5×ATR_24`, `24h` bekleme, `2×` stresli stop kayması)**, **CPPI düşüş freni** ve **net-beta tavanı (`1,0–1,5×`)** üzerine yeniden kuruldu (`H1–H4`, `AMD RX 7800 XT` GPU, `Train 485g / Purge 7g / Val 148g`, `Seçim`'e sıfır bakış).

## 2. Acı Gerçek: Sıkı Stop-Loss Kriptoda "Kasa" Değil, Komisyon Makinesi Oldu
| Model (`$10.000 top30_pit`, `taker_1x`, `14,17 ay`) | `1×` Net / SR / DD | `2×` Net / DD | `5×` Net / DD | SL Çıkışı | WR / PR | `P30` (`5×`) | `Corr/Adv -30%` |
| --- | :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| *Karşılaştırma: `C3` (stopsuz Trend+Carry)* | **`+$3.114`** / `+1,77` / `%10,3` | **`+$7.119`** / `%19,3` | **`+$23.434`** / `%43,3` | `0` | `%32,5` / — | `%73,3` | — |
| `H1_house_rule` (`C3` + stop + CPPI) | `-$493` / `-0,57` / `%8,6` | `-$887` / `%14,3` | `-$1.206` / `%22,3` | **`2.068`** | `%44,7` / `1,11` | `%11,7` | **`OK / OK`** |
| **`H2_house_lgbm`** *(3-tohum LightGBM)* | **`+$139`** / **`+0,85`** / **`%1,2`** | `+$79` / `%2,1` | `+$135` / `%5,0` | `179` | `%37,1` / **`3,07`** | **`%0,0`** | **`OK / OK`** |
| `H3_house_sft` *(`1,00M` GPU, `λ_asym=1,5`)* | `-$30` / `-0,35` / `%1,1` | `-$59` / `%2,1` | `-$830` / `%9,6` | `0` | `%0,0` / — | `%0,1` | **`OK / OK`** |
| `H4_house_ppo` *(`1,01M` GPU RL)* | `-$1.217` / `-1,84` / `%13,6` | `-$1.666` / `%19,0` | `-$2.565` / `%30,2` | **`5.550`** | `%44,5` / `1,00` | `%34,3` | **`OK / OK`** |

- **`H1` neden çöktü? (`Red Team RT-P11-07`):** `C3 +$3.114` → `SL=2×ATR_24`: `+$2.076` → **`BE+2,5×ATR_24` Chandelier: `-$843` (`8.785` stop, yıllık `101,7×` devir!)**. Stop `6×ATR`'de `+$670`, `10×ATR`'de `+$1.951`'e geri dönüyor.
- **`H2_house_lgbm` uyarısı (`RT-P11-04`):** Tek pozitif House ailesi (`$100`: `+$1,29..+$4,56`, `$2/ay` sonrası negatif), **ancak** `1×` kârının **`%105,8`'i (`+$146,57`)** `$20 min_notional` reddinin `ETCUSDT` beklemesini atladığı tek bir `2023-03-12` işleminden geldi; **`ex-2023-03` tüm seviyelerde negatif (`-$4..-$19`)**, `DSR(762/772) = %0,07`.
- **`H3` & `H4`:** `H3`, sıkı stoplu beklenen değerin `<= 0` olduğunu öğrenip **`~%100` işlem yapmamayı** seçti; `H4` boş `H3` üzerinde `5.550` stop-out'a sürüklendi.

## 3. Doğrulama, Düzeltmeler & Sonraki Kararınız
- **Test & Parite:** `NautilusTrader 1.231.0` (`H2_1x %0,006`, `H2_5x %0,060`), `statistician` **`16 PASS / 0 FAIL / 5 WARN`** (`$0,0000` replay, `7.911` satır, `K=762/769/772`), `red_teamer` kod bulguları (`RT-P11-01/03/05`) **hemen düzeltildi**. Tüm 4 kapı (`P11-HOUSE-SAFETY`, `P11-HOUSE-EDGE`, `P11-1X-PROMO`, `P11-10PCT-HOUSE`) **FAIL**.
- **Ana Ders:** Kripto vadelilerde "Kasa" gibi oynamanın yolu **sıkı iç-bar stop-loss DEĞİL**, **düşük kaldıraç (`1×–2×`) + CPPI düşüş freni + net-beta tavanı** ile çeşitlendirilmiş Trend+Carry (**`C3_ortho_n4_carry`**, `0` ML) tutmaktır.
- **Kararınız:** Mühürlü **`2023-12-18 → 2026-11-30`** Final dilim kapalı. **(A)** Dondurulmuş **`C3` (`1×/2×`)** veya **`P1`** ile tek seferlik Final testi, **(B)** `paper-step` takip, veya **(C)** durmak.
