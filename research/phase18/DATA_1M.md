# Phase 18 — 1 dk vadeli mum verisi (issue #3)

Durum: TAM (8.058 coin-ay indirildi, doğrulandı; panel karşılaştırması tam listede yapıldı)

## Ne üretildi
- `src/trade/data/minute_klines.py`: Binance Vision aylık 1m indirici/dönüştürücü.
  - Yalnız `2020-07..2024-12` istenir; dışı `SealedMonthError` ile reddedilir.
  - Her zip, Binance `.CHECKSUM` SHA-256'sı ile doğrulanmadan kullanılmaz.
  - Kayıp (404) doldurulmaz, `http_404` olarak raporlanır.
  - Satırlar `open_time >= 2025-01-01 (1735689600000)` ise atılır ve assert edilir.
  - Saklanan şema (kayıpsız): `open_time_ms, open, high, low, close, volume,
    quote_volume, trades, taker_buy_volume, taker_buy_quote_volume` (float64/int64).
    `close_time`/`ignore` gereksiz olduğundan atıldı.
- `scripts/download_1m.py`: en fazla 3 eşzamanlı indirme, kaldığı yerden devam
  (var olan parquet atlanır), `coverage.csv` + özet üretir, `--verify-panel` ile
  saatlik karşılaştırma yapar.
- `scripts/verify_1m_full.py`: indirilen 8.058 dosyanın tamamını yeniden okuyup
  bütünlüğü (sıra, tekrar, ay hizası, boyut) ve v3 panelle saatlik eşleşmeyi
  ölçer; kanıtı `verification_*.csv/json` olarak yazar.
- `scripts/measure_compression_1m.py`: BTC 2024-12 ve 1000PEPE 2023-08
  sıkıştırma örneklerini zip'ten yeniden üretir (checksum'lı; 1000PEPE evrene
  2023-08'de girer, bu yüzden 2023-06 kullanılmaz — evren dışıdır).
- `tests/test_phase18_1m.py`: 17 test (ağsız, enjekte edilmiş fetch).

## Evren
- Kaynak: `monthly_universe.parquet` — bu checkout'ta `data/panel_v3/monthly_universe.parquet`
  (symlink → `/home/quant/panel/panel_v3/monthly_universe.parquet`; yalnız 2025 öncesi nedensel evren).
- 8.058 coin-ay, 334 coin (delist olanlar dahil), 54 ay (2020-07..2024-12).
- Üst sınır dakika sayısı: 353.573.280. Gerçek sayı: **353.008.052 mum**,
  **565.228 eksik dakika** (%0,16). Eksiklerin 106 coin-aya yayıldığı,
  kalan 7.952 coin-ayın tam olduğu ölçüldü (`coverage1m_by_month.csv`).
- 42 coin 2024-12'den önce bitti (son ayı < 2024-12): LEND (2020-10) ...
  UNFI (2024-11); 292 coin 2024-12'ye kadar sürüyor. Delist coinler evrende
  ve arşivde yer alır; eksikleri doldurulmadı, raporlandı.

## Sıkıştırma / tür ölçümü (yeniden üretildi, checksum'lı zip'lerden)
| Coin-ay | Satır | Zip | Parquet plain zstd-3 (float64, KAYIPSIZ) | Tüm-float32 zstd-3 (KAYIPLI) |
|---|---:|---:|---:|---:|
| BTCUSDT 2024-12 | 44.640 | 1.929.835 B | 2.311.991 B (51,8 B/satır) | 1.977.793 B |
| 1000PEPEUSDT 2023-08 | 44.640 | 1.926.277 B | 2.123.895 B (47,6 B/satır) | 1.609.239 B |
| BNXUSDT 2022-06 (ek) | 41.760 | 1.325.637 B | 1.245.438 B (29,8 B/satır) | 1.161.432 B |

- Üç örnekte de saklanan parquet boyutu yeniden ölçümle birebir aynıdır
  (`stored_equals_remeasured_lossless=true`; `compression_summary.json`).
  1000PEPE için evrendeki ilk ay (2023-08) kullanılır — 2023-06 evren dışıdır
  (evren 2023-08'de başlar) ve saklanan dosyası yoktur.

- Seçim: kayıpsız float64 + zstd-3 (parquet varsayılanları). `float32` dönüşümü
  kayıplıdır: BTC örneğinde 8 float64 kolonda satırların %70-100'ünde değer
  float32'de tam temsil edilemez (ör. `quote_volume` 44.635/44.640); 1000PEPE'de
  fiyat kollarının tamamı kayıplı. Bu yüzden sessizce uygulanmaz.
  BYTE_STREAM_SPLIT üç örnekte de plain ile aynı boyutu verdi (fark 0 B).
- Toplam boyut (ölçüldü): parquet **13.249.504.902 B (~13,2 GB)**,
  37,5 B/satır ortalama. `ok` ile inen 2.204 dosyanın zip toplamı
  3.338.514.225 B (kalan 5.854 dosya ilk koşudan `cached`; zip'leri saklanmadı).

## Tam indirme durumu (son hal)
- 8.058 parquet dosyası, **hata yok**: 5.854 `cached` + 2.204 `ok`
  (ağ hatası / 404 / checksum uyumsuzluğu: 0). `coverage.csv` güncel sürümü:
  toplam 353.008.052 satır, 565.228 eksik dakika, 334 coin,
  son mum 2024-12-31 23:59 UTC (`max(open_time_ms)=1735689540000`).
- Repo içi kopyalar: `research/phase18/coverage1m_full.csv.gz` (81.522 B,
  tam coin-ay tablosu) ve `coverage1m_by_month.csv` (54 ay özeti).
- Çıktı yeri (repo dışı): `/home/quant/data/phase18_1m/<SYM>/<SYM>-1m-<YYYY-MM>.parquet`
- Eksik dakikaların yapısı: 106 coin-ayın tamamında eksik, dosyanın başında
  veya sonunda (delist/askı ayları; örn. BNX 2023-02 yalnız 22-28 Şub,
  LUNA 2022-05 yalnız 1-13 May). Dosya içi boşluk (gap) ayrıca sayıldı:
  tamamı kenar-kırpmasıdır, iç boşluk üretilmedi ve doldurulmadı.

## v3 panelle tam karşılaştırma (`scripts/verify_1m_full.py`, 8.058 dosya)
- Panel kaynağı: `data/panel_v3/hourly_panel.parquet` (bu checkout'ta symlink →
  `/home/quant/panel/panel_v3/hourly_panel.parquet`).
- Panel evrenin alt kümesidir: 173 coin, 2.001 coin-ay, 1.460.321 saat.
  Bunların 1.939 coin-ayı hem evrende hem panelde (62 panel coin-ayı evren
  dışıdır, karşılaştırma dışı); 6.119 evren coin-ayının panelde karşılığı
  yoktur (panel yalnız üyeleri tutar) — bunlar için saatlik eşleşme sınanamaz,
  dosyalar bütünlük denetiminden geçti.
- Karşılaştırılan: 1.939 coin-ay, 1.414.719 tam saat (her iki tarafta da
  60 dakika). Yalnız-1m tam saat: **0**. Yalnız-panel: **2** saat
  (LUNA 2022-05 ve MATIC 2024-09'daki eksik saatler; 1m tarafında o saatler
  eksik dakikalar içerir, tam saat sayılmadı). 1m tarafında eksik saat: 2.
- Alan bazında (`compare_hourly` toleransı: fiyat/hacimde
  `|a-b| <= |panel|*1e-7 + 1e-9`, trades tam eşitlik):
  - `close`: %99,9999 (1 saat fark); `trades`: %99,977 (325 saat fark — tamamı
    aşağıdaki 383 saatlik hacim kümesinin içinde).
  - `open`: 169 saat fark (%99,988). 168'i açıklandı: saatin ilk dakikası
    işlemsiz (trades=0) ve panel/native 1h `open`ı ilk işlemin fiyatını
    kullanırken 1m toplamı ilk (işlemsiz) dakikanın taşınan kotasyonunu alır;
    ilk işlemli dakikanın `open`ı panel `open`ına birebir eşit ölçüldü.
    Kümeler: 2020-07 (98 saat, ATOM/DASH/ETC/IOST/IOTA/NEO/ONT/QTUM/XLM/XMR/ZEC),
    2022-05-28 17:00 (23 coin), 2024-10-28 21:00 (35 coin) — hepsinde ilk
    işlemli dakika saatin ilk dakikası değildir.
  - Açıklanamayan **tek** open farkı: BTCUSDT 2023-11-10 16:00 UTC.
    1m'de 16:00-16:45 arası 46 dakika trades=0 taşınan kotasyon (37.118,4);
    panel `open`=37.092,6 o aralıktaki hiçbir 1m değerine eşit değildir
    (işlemli ilk dakika 16:46, open 37.349,5). Saatlik panel o duraklamada
    farklı bir kaynaktan (native 1h) geldiği için uyuşmaz; 1m verisi hatasız
    değil, iki kaynak o saatte ayrışır. Liste dışı bırakılmadı, raporlandı.
  - `high`/`low`: 11+35 saat farkın çoğu işlemsiz dakikanın ekstreminin
    panel dışında kalmasıdır (işlemli dakikalara kısıtlayınca panel ile
    birebir eşit ölçüldü; örn. IOTA 2020-07-16 12:00 low 0,2328 işlemsiz
    dakikada, panel low 0,2329 = işlemli minimum). Kalanlar tick altı
    yuvarlama farkıdır (IOTA/NEO/ONT/QTUM/XLM, 2020-07/08).
  - `volume`/`quote_volume`/`taker_*`: tolerans dışı **383 saat** (%0,027).
    Hepsinde panel tarafı daha büyüktür (medyan bağıl fark ~%0,1, en büyüğü
    %92 — MATIC/LUNA delist saatleri hariç kümeler: 2021-01-12 06:00 (38 coin),
    2021-05-06 07:00, 2022-06 (96 saat), 2022-07 (35), 2022-08 (68),
    2023-11 (45), 2024-10 (30)). 1m saatlerinde 60 dakika eksiksizdir;
    native 1h paneli aynı saatte daha çok işlem sayar. İki Binance arşivi
    (aylık 1m vs native 1h) o saatlerde uzlaşmaz; fark 1m tarafında
    uydurulmadı, dökümü `verification_mismatches.json` + by-coin-month CSV'de.
  - Float hassasiyeti: hacim kollarında birebir eşitlik yalnız ~%50-74
    (float64 toplama sırası); tolerans içinde %99,97+ eşleşme var,
    mutlak farklar 1e-7 mertebesinde (BTC 2024-12'de max bağıl 5,4e-16).
- Bütünlük denetimi (8.058 dosyanın tamamı yeniden okundu): hepsi sıralı,
  tekrarsız, ay-hizalı; satır/eksik/boyut alanları `coverage.csv` ile birebir
  aynı (0 uyumsuzluk). Kanıt: `verification_ledger.csv` (8.058 satır, `ok`).

## Kabul durumu
- [x] 1dk->saatlik v3 panel eşleşmesi tam listede (1.939 coin-ay) doğrulandı;
      farklar yukarıda döküldü ve açıklandı (168 open + 11 high/low kaynağı
      işlemsiz ilk dakika; 1 BTC open ve 383 volume saati kaynak ayrışması
      olarak raporlandı, gizlenmedi).
- [x] Coin-ay kapsama tablosu / gerçek mum sayısı: 8.058 coin-ay,
      353.008.052 mum, 565.228 eksik dakika (`coverage1m_full.csv.gz` +
      `coverage1m_by_month.csv` + `coverage.csv`).
- [x] `max(open_time) < 2025-01-01` korunumu: ölçülen
      `max=1735689540000` (2024-12-31 23:59) `< 1735689600000`;
      test + indirilen tüm dosyalarda assert'li.
