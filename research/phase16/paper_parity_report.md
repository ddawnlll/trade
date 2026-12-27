# Phase 16 Paper Parite ve Zamanlama Raporu

**Tarih:** 2026-12-27 · **Ham çıktı:** `research/phase16/paper_parity_results.json` · **Durum:** **GEÇTİ (tüm 1.078 gün, 64.170 coin-gün çifti)**

## Başarısız Kapılar
- **Kod paritesi kapısı:** Başarısız kapı yok (tüm günler ve tüm coinler tolerans içinde).
- **Modal zamanlayıcı (cron) erişimi:** **BAŞARISIZ / BÖLGE ENGELİ (HTTP 451)** — Modal konteynerinden yalnızca `GET https://fapi.binance.com/fapi/v1/exchangeInfo` isteği Binance tarafından `HTTP 451` ("Service unavailable from a restricted location") ile reddedildi (`research/phase16/binance_access_check.json`). Kural gereği bölge engeli aşılmaya çalışılmadı; Modal cron kurulmadı. Yerel `launchd` dosyası (`research/phase16/com.trade.phase16.paper.plist`) ve günlük çalıştırıcı (`research/phase16/run_paper_daily.py`) hazırlandı ve kurulum için kullanıcı onayını bekliyor.

## 1. Bilinen 0,49 Sinyal Farkı ve 7 Yön Tersliğinin Kök Nedenleri
Önceki paper motoru (`src/trade/engine/paper.py`) ile backtest motoru (`src/trade/engine/backtest.py` + `src/trade/signals/carry_ortho.py`) arasında 32 günlük örnekte görülen 0,49'a varan sinyal farkı ve 7 yön tersliğinin kök nedenleri şunlardı:

1. **Fonlama ortalamasının saatlik yerine olay-bazlı alınması (`_fund_roll168`):** Backtest, `funding_per_h`'i her saatlik barın kapanışına (`open_time + 1s`) ileri-doldurarak 168 saatlik ortalama alır ve fonlama aralığı (2s/4s → 8s) değiştiğinde `age_h > 1,5 × interval_h` kuralıyla bayat oranı `NaN` yapar. Eski paper kodu ise ham fonlama olaylarının ağırlıksız ortalamasını alıyordu; bu da 4s/2s fonlama rejimlerinde ve sınır saatlerinde kesit z-skorlarını kaydırıyordu.
2. **Adaptif carry ağırlığı (`w_carry`) evren uyumsuzluğu:** Backtest `w_carry` eşiğini (`0,000957/gün`) evrendeki tüm coinlerin 168 saatlik `funding_per_h` matrisinden hesaplıyor; eski paper ise yalnızca `carry_syms` alt kümesinin olay ortalamasını kullanıyordu. Sınır günlerde `w_carry`'nin 0,50 yerine 0,75'e (veya tersine) dönmesi tek coinde ~0,40–0,49 sinyal sıçraması ve yön tersliği üretiyordu.
3. **Kısa borsa kesintilerinde coin düşmesi:** Eski paper 721 saatte tek 1 saatlik boşlukta bile coini eliyordu (`np.diff == 1h`); backtest ise `min_active_frac >= 0,80` ve `min_periods = 168` kuralını uygular (Pretrain'de 14, Selection'da 4 coin-günde kısa borsa bakım boşluğu vardır).
4. **Tier spread/kayma ve CPPI/yuvarlama sırası:** Eski paper sabit sembol spread'i (`costs.py`) kullanırken backtest `rank_top30` tabanlı spread (`0,25 / 1,00 / 2,00` bp) kullanıyordu; ayrıca `peak_eq` güncelleme sırası, intrabar stop + fonlama kesim sırası ve `w_eff == 0` yuvarlama yolu hizalandı.

## 2. Tam Dönem Kod Paritesi Sonuçları (Pretrain + Selection)
Aynı panel girdileri, aynı başlangıç durumu (pozisyonlar, CPPI düşüş durumu, cooldown, işlem bandı, %50 dilimleme, yuvarlama) ile açık dönemlerin **tüm 1.078 uygun 00:00 UTC barında** (647 Pretrain + 431 Selection) Modal `.starmap()` ile 38 parça halinde koşuldu (yalnızca kod paritesi; performans raporlanmaz):

| Strateji | Gün | Coin-Gün Çifti | Maks. Sinyal Farkı | Maks. Ağırlık Farkı (≤ 1e-6) | Maks. Miktar Farkı (≤ 1 stepSize) | Yön Farkı (= 0) | Tek Taraflı (= 0) | Durum |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `k1_c3_house_static_2x` | 1.078 | 32.085 | `2,27e-12` | `6,93e-13` | `0,0` | 0 | 0 | **GEÇTİ** |
| `k1v2_adaptive_carry_2x` | 1.078 | 32.085 | `2,27e-12` | `6,93e-13` | `0,0` | 0 | 0 | **GEÇTİ** |

*Evren seçimi ayrımı:* Canlı paper evreni son 24 saatlik `quoteVolume` ile nedensel seçilir; backtest ise aylık `top30_pit` kullanır. Parite testinde her iki motora aynı evren verilerek yalnızca kod ve hesaplama eşliği sınanmıştır.

## 3. Mühür Kapısı, Arşivleme ve Zamanlama
- **İzin listesi:** `k1_c3_house_static` paper izin listesine eklendi (`PAPER_SUPPORTED_FAMILIES`); desteklenmeyen aileler (`k2/k3/k4`, `meta13_*`, `looped10m_*`, `t4_xf_res`, vb.) `NotImplementedError` ile reddedilmeye devam eder.
- **Mühür kapısı:** İlk izinli canlı adım **2027-01-04 01:05 UTC** (`FIRST_LIVE_STEP_MS`). Daha erken herhangi bir canlı adım `ValueError` ile reddedilir (`tests/test_phase16_paper.py`). Tüm canlı `klines`, `fundingRate` ve `premiumIndexKlines` sorguları `startTime >= 2026-12-01 00:00 UTC` (`LIVE_MIN_START_MS`) ile sınırlıdır ve daha eski satırlar okuyucuda atılır.
- **01:00 UTC sabitleme ve kaçan günler:** Günlük 01:05 UTC koşusunda `ref_ms` ilgili günün `01:00:00 UTC` (00:00 bar kapanışı) zamanına sabitlenir; kaçan günler `missed_days` olarak kaydedilir, geriye dönük işlem uydurulmaz.
- **Arşivleme:** 27 Aralık tarihli eski tek adımlı kayıt silinmeden `data/paper/archive_2026-12-27/` altına arşivlendi (kullanıcının mevcut `archive_20261227_pre_scheduler/` dizinine dokunulmadı). İki strateji ayrı state/ledger ile 10.000 USDT'den başlayacaktır.
- **Canlı dry-run yapılmadı:** 4 Ocak'tan önce canlı bar çekilen dry-run yapılmadı; tüm uçtan uca testler sahte istemciyle yapıldı.
- **Zamanlayıcı durumu:** Modal HTTP 451 bölge engeli nedeniyle yerel `launchd` dosyası (`research/phase16/com.trade.phase16.paper.plist`, her gün 01:05 UTC / 04:05 TRT) hazırlandı; `~/Library/LaunchAgents` altına **kurulmadı**, kullanıcı onayını bekliyor.
