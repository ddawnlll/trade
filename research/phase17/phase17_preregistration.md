# Phase 17 Ön Kayıt — Yeni Veri Bölünmesi, 2024 Sınavı ve K1 v3 Yıl Yıl İlerleyen Test

**Tarih (UTC):** 2026-12-27 · **Durum:** 2023-12-18 – 2024-12-31 verisi indirilmeden ve açılmadan ÖNCE SHA-256 ile kilitlenir (`phase17_preregistration.sha256`). Sonradan hiçbir kol, eşik veya kapı değiştirilmez.

## 1. Veri Bölünmesi (`split_version="v3"`)
| Dönem (UTC) | Kullanım | Kilit Durumu |
|---|---|---|
| `2020-01-01 00:00` – `2020-06-30 23:00` | Yalnızca ısınma | Açık (v3) |
| `2020-07-01 00:00` – `2024-12-31 23:00` | Geliştirme (yeni Pretrain) | Çift kilitli (2023-12-18 – 2024-12-31 yalnızca bu ön kayıt hash'i doğrulandıktan sonra açılır) |
| `2025-01-01 00:00` – `2025-01-01 23:00` | Boşluk (24s purge gap) | **MÜHÜRLÜ (her zaman reddedilir)** |
| `2025-01-02 00:00` – `2026-11-30 23:00` | Final test | **MÜHÜRLÜ (her zaman reddedilir)** |
| `2026-12-01 00:00` ve sonrası | Yalnızca canlı paper | Ayrı canlı zamanlayıcı kapısı (`>= 2027-01-04 01:05 UTC`) |

- Varsayılan `split_version="v1"` sınırları (`<= 2023-12-17 23:00Z`) değişmez.
- `data/unsealed_panel/` değişmez; yeni panel `data/panel_v3/` altında kurulur.
- Evren her ay yalnızca geçmiş veriyle seçilen ilk 30 pure-crypto coindir (`>= 60g` geçmiş, `k <= 3g` güncellik, son 30g `quote_volume`). Delist olmuş coinler dahildir. 30'dan az uygun coin olan aylar raporlanır, doldurulmaz.
- Phase 0 sayımının 2025–2026 hacim ve listeleme üst verisini okuduğu bilinir; o bilgi v3'te kullanılmaz.

## 2. Aşama 2: 2024 Tek Seferlik Sınav (Donmuş K1 2× ve K1 v2 2×)
- **Dönem:** `2023-12-18 00:00 UTC` – `2024-12-31 23:00 UTC` (nakit 10.000 USDT başlangıç, `top30_pit`).
- **Ayarlar:** `k1_c3_house_static_2x` ve `k1v2_adaptive_carry_2x` — hiçbir parametre değişikliği yok, kaldıraç 2× sabit (`sigma_target=0.24`, `g_max=2.0`).
- **Maliyet:** `cost_mult=1.0` (ana) ve `cost_mult=2.0` (stres).
- **Raporlanacak metrikler:** aylık bileşik getiri, Sharpe (saatlik/yıllık) ve 14 günlük bloklu bootstrap %90 GA (B=2.000, seed=20261227), Max DD, P30 (10.000 yol, 168s blok, seed=20260603), maliyet payı, aylık sonuçlar, en çok kazandıran coin çıkarılınca sonuç.
- **Önceden yazılmış yorum bandı:** Sharpe ≥ 1,0 → "destekliyor"; 0,0 ≤ Sharpe < 1,0 → "zayıf"; Sharpe < 0,0 → "başarısız".
- Sonuç ne olursa olsun `exam_2024_report.md` dosyasına yazılır ve değiştirilmez.
- `2020-07-01` – `2020-12-31` dönemi ayrı satırda "az coinli dönem" uyarısıyla raporlanır.

## 3. Aşama 3: K1 v3 Seçimi (Yalnızca 12 Kol = 3 × 2 × 2)
Başka kol, eşik, sinyal veya stop ayarı denenmez. Tüm kollarda `sigma_target=0.24`, `g_max=2.0`, `lambda_cov=0.10`, `sigma_ann_floor=0.10`, `account=10.000 USDT`, `top30_pit`.

| Boyut | Seçenekler |
|---|---|
| Carry payı (`carry_mode`) | **F:** sabit `%50`. **V2:** donmuş v2 kuralı (`fund_mag >= 0,000957/gün` → `%75`, değilse `%50`). **S:** `fund_mag <= q25` → `%25`, `q25 < fund_mag < q75` → `%50`, `fund_mag >= q75` → `%75` (`q25`, `q75` yalnızca ilgili eğitim döneminden hesaplanır). |
| İşlem paketi (`exec_mode`) | **E1:** K1 (`kappa_b=4`, `exec_slice_frac=1,0`, K1 CPPI `dd_start=0,08, dd_limit=0,35, floor=0,35, net_cap=1,5, sl_atr=10, cooldown=24s`). **E2:** v2 (`kappa_b=12`, `exec_slice_frac=0,5`, CPPI kapalı, `net_cap=1,5, sl_atr=10, cooldown=24s`). |
| Oynaklık düzeltmesi (`vol_mode`) | **off:** çarpan = `1,0`. **on:** çarpan = `clip(0,24 / son_30g_yıllık_oynaklık, 0,5, 1,0)` (stratejinin kendi son 720 saatlik net getirilerinden nedensel; yalnızca azaltır; 720 saat dolmadan `1,0`). |

- **Zorunlu parite ön testi:** `F+E1+off` birebir K1 2×'i, `V2+E2+off` birebir K1 v2 2×'i üretmeden ızgara koşulmaz.

### Yıl Yıl İlerleyen Test (Walk-Forward)
| Tur | Eğitim (7 günlük boşluk düşülmüş) | Sınama (nakitle başlar) |
|---|---|---|
| 1 | `2020-07-01` – `2021-12-24` | `2022-01-01` – `2022-12-31` |
| 2 | `2020-07-01` – `2022-12-24` | `2023-01-01` – `2023-12-31` |
| 3 | `2020-07-01` – `2023-12-24` | `2024-01-01` – `2024-12-31` |

- **Seçim kuralı:** Eğitim döneminde `P30 < %5` VE `2× maliyette ann_log_growth > 0` koşullarını sağlayan kollardan en yüksek `net_sharpe (1×)`. En iyi Sharpe'a `0,10`'dan daha yakın olan birden fazla uygun kol varsa, aralarından **en düşük yıllık devir (`turnover_rt_per_yr`)** olan seçilir. Hiçbir kol uygun değilse `F+E1+off` (K1 2×) seçilir.
- **Birleştirme:** Üç sınama yılının getirileri birleştirilir ve aynı yıl-başı sıfırlamalı K1 2× ve v2 2× ile kıyaslanır.
- **Son v3 ayarı:** Aynı seçim kuralıyla tüm geliştirme döneminde (`2020-07-01` – `2024-12-31`) belirlenir.

### v3'ün K1'in Yerini Alması İçin Zorunlu Kapılar (Tümü)
1. Birleşik sınama Sharpe'ı K1 2× ve v2 2×'ten yüksek.
2. Üç yılın en az ikisinde (2022, 2023, 2024) Sharpe K1 2×'ten yüksek.
3. Birleşik sınamada Max DD ≤ K1 2× VE aylık bileşik getiri ≥ K1 2×.
4. Birleşik sınamada P30 < %5; 2× maliyette birleşik net getiri > 0; likidasyon = 0.
5. En çok kazandıran coin tamamen çıkarılınca birleşik net getiri > 0.
6. Son v3 ayarı K1 (`F+E1+off`) veya v2 (`V2+E2+off`) ile aynı değil.

- 14 günlük bloklu eşleştirilmiş bootstrap (B=2.000, seed=20261227) ile `v3 − K1` Sharpe farkının %90 GA'sı ve güncel deneme sayısıyla DSR raporlanır. Aralık sıfırı içeriyorsa "umut verici, kanıtlanmadı" notu düşülür.
- Kapılardan herhangi biri tutmazsa **v3 KILL** ve 2025–2026 Final paketi adayı **K1 2×** kalır. Yeni kol denenmez.

## 4. Bağımsız Motor ve Final Paketi
- Kazanan aday `nautilus_trader==1.231.0` ile Modal'da yeniden oynatılır (PnL farkı ≤ `%0,1`).
- Final test (`2025-01-02` – `2026-11-30`) **bu goal'de açılmaz**. `FINAL_TEST_PACKAGE.md` hazırlanır ve açma kararı kullanıcıya bırakılır.
