# Phase 18 — Açık pozisyon ve long/short oranları (issue #5)

Durum: KOD + KAPSAMA + PİLOT TAMAM. Tam indirme bu makinede yapılmadı (ölçüldü, 15 GB kuralı ve süre sınırı; komut aşağıda).

Bu dosya ve ekleri mühürlü dönemden (`>= 2025-01-01`) hiçbir veri içermez. Kapsama
tabloları yalnızca S3 nesne adları ve boyutlarından (indirme yapılmadan) çıkarıldı;
pilot indirme 2021-12 – 2024-09 aralığındadır ve en büyük zaman damgası
`2024-09-25T01:55:00Z` (`1727229300000 < 1735689600000`).

## Ne üretildi (repo içi)

- `src/trade/data/open_interest.py`: Binance Vision `daily/metrics` (5 dk) arşivi için
  indirici + çözümleyici + kapsama + 5 dk ızgara hizalama modülü.
  - Arşiv: `data/futures/um/daily/metrics/<SYM>/<SYM>-metrics-<YYYY-MM-DD>.zip`
    (sembol–gün başına bir zip, içinde bir CSV; 288 satır/5 dk, satır sırası karışık).
  - Sütunlar: `create_time, symbol, sum_open_interest, sum_open_interest_value,
    count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio,
    count_long_short_ratio, sum_taker_long_short_vol_ratio`.
  - Her zip Binance `.CHECKSUM` SHA-256'sı ile doğrulanır; kayıp gün (HTTP 404) ve
    bozuk dosya kaydedilir, asla doldurulmaz.
  - Depo: kayıpsız `float64` parquet, `(sembol, ay)` başına bir dosya:
    `/home/quant/data/phase18_metrics/<SYM>/<SYM>-metrics-<YYYY-MM>.parquet`
    (+ aynı adlı `.meta.json` denetim dosyası: gün durumları, sayımlar).
    Oran sütunları arşivde tam float64 hassasiyetinde (17 anlamlı ondalığa kadar,
    ör. `2.2931596091205213`); float32 veya sabit-noktalı tamsayı kayıplı olurdu, yapılmadı.
- `scripts/download_metrics.py`: kapsama taraması (`--scan-only`, S3 ad+boyut), pilot
  (`--pilot`), tüm evren (`--all`, 15 GB bütçe korumasıyla) ve `--symbols/--months`.
  Kaldığı yerden devam eder (ay parquet'i + meta varsa ağa çıkmaz), en fazla belirtilen
  eşzamanlı işçi.
- `scripts/make_issue5_figures.py`: üç şekli bu tablolardan yeniden üretir.
- `tests/test_phase18_open_interest.py`: 37 test (ağsız, enjekte `fetch`; 6'sı pilot
  ölçüm dosyalarından okur — 4'ü yerel depodan, depo yoksa açık nedenle atlar).
- `pyproject.toml`: `[tool.pytest.ini_options] pythonpath = ["src"]` eklendi; böylece
  `python -m pytest tests/test_x.py` (RULES komutu) `PYTHONPATH` olmadan da çalışır.
- Commit edilen tablolar (`research/phase18/`):
  - `oi_coverage.csv.gz` — **coin × ay kapsama tablosu, tam hâli** (8.873 satır: 8.058 evren
    coin-ayı + 815 arşivde olup evrende olmayan coin-ayı; gzip'li CSV; satır sınırı için sıkıştırıldı, pandas `read_csv` doğrudan okur).
  - `oi_coverage_preview.csv` — aynı tablodan 16 seçili satır, yalnız gözle okumak için
    (BTC 2020-07..10, ETH 2021-11..2022-01, ICP 2021-12..2022-06, AGIX 2024-06, SFP
    2023-11, EDU 2023-12, BTC 2023-01 + 2024-12, LENDUSDT 2020-10); testle tam tabloya
    birebir bağlıdır (`test_committed_coverage_preview_matches_full_table`).
  - `oi_coverage_by_month.csv` (54 ay), `oi_coverage_by_symbol.csv` (334 coin).
  - `oi_measured.csv` — pilotta indirilen 58 coin-ayın ölçülen kapsaması.
  - `oi_measured_gaps.csv` — pilotta gün bazında 404/boş/hata listesi.
  - `oi_measured_summary.json` — pilot toplamları ve mühür kontrolü.
  - `figures/issue-5-*.png` — aşağıdaki üç şekil.

## Arşiv kapsaması (S3 listelemesi; piyasa baytı okunmadı)

Evren: `data/panel_v3/monthly_universe.parquet` (334 USDT-M sözleşmesi, 2020-07..2024-12,
8.058 coin-ay). Kapsama: 333/334 coinin en az bir arşiv dosyası var (`LENDUSDT` yok;
evrende yalnız 2020-10 var). Toplam **223.518 günlük zip**, **2.520.875.975 bayt ≈ 2,521 GB**
(zip); bunun 206.086 dosyası / 2,342 GB'ı evrene ait, 815 coin-ayı evren dışı (arşiv
delist/rename sonrası da devam ediyor; tabloda `in_universe=False` ile duruyor).

| Yıl | Evren coin-ayı | Arşivde dosya olan coin-ay | Dosya (evren) | Zip GB (evren) | Evren dışı dosya |
|---|---:|---:|---:|---:|---:|
| 2020 | 220 | 4 (yalnız BTC, 2020-09..12) | 122 | 0,001 | 0 |
| 2021 | 1.201 | 137 (BTC + 2021-12) | 4.210 | 0,057 | 202 |
| 2022 | 1.605 | 1.599 | 48.455 | 0,480 | 2.456 |
| 2023 | 2.014 | 2.014 | 61.269 | 0,768 | 6.730 |
| 2024 | 3.018 | 3.018 | 92.030 | 1,036 | 8.044 |
| **Toplam** | **8.058** | **6.772** | **206.086** | **2,342** | **17.432** |

Evren kırılımı (`in_universe=True`): **tam 6.721**, **kısmi 51**, **yok 1.286**
coin-ay. "Yok" = o coin-ay için tek bir arşiv günü bile yok; toplam = 0 dosya.

![Aylık kapsama: tam / kısmi / yok](figures/issue-5-coverage-by-month.png)

### Ay bazında (evren coin-ayları)

| Ay | Coin-ay | Tam | Kısmi | Yok | Gün | Zip MB |
|---|---:|---:|---:|---:|---:|---:|
| 2020-07 | 24 | 0 | 0 | 24 | 0 | 0,0 |
| 2020-08 | 25 | 0 | 0 | 25 | 0 | 0,0 |
| 2020-09 | 31 | 1 | 0 | 30 | 30 | 0,4 |
| 2020-10 | 37 | 1 | 0 | 36 | 31 | 0,4 |
| 2020-11 | 43 | 1 | 0 | 42 | 30 | 0,4 |
| 2020-12 | 60 | 1 | 0 | 59 | 31 | 0,4 |
| 2021-01 | 69 | 1 | 0 | 68 | 31 | 0,4 |
| 2021-02 | 76 | 1 | 0 | 75 | 28 | 0,3 |
| 2021-03 | 79 | 1 | 0 | 78 | 31 | 0,4 |
| 2021-04 | 84 | 1 | 0 | 83 | 30 | 0,4 |
| 2021-05 | 91 | 1 | 0 | 90 | 31 | 0,4 |
| 2021-06 | 105 | 1 | 0 | 104 | 30 | 0,3 |
| 2021-07 | 109 | 1 | 0 | 108 | 31 | 0,4 |
| 2021-08 | 112 | 1 | 0 | 111 | 31 | 0,4 |
| 2021-09 | 114 | 1 | 0 | 113 | 30 | 0,4 |
| 2021-10 | 115 | 1 | 0 | 114 | 31 | 0,4 |
| 2021-11 | 121 | 1 | 0 | 120 | 30 | 0,4 |
| 2021-12 | 126 | 125 | 1 | 0 | 3.876 | 52,6 |
| 2022-01 | 129 | 127 | 1 | 1 | 3.956 | 39,2 |
| 2022-02 | 130 | 127 | 2 | 1 | 3.586 | 28,7 |
| 2022-03 | 120 | 119 | 0 | 1 | 3.689 | 30,5 |
| 2022-04 | 133 | 130 | 2 | 1 | 3.924 | 31,5 |
| 2022-05 | 134 | 129 | 4 | 1 | 4.097 | 40,6 |
| 2022-06 | 134 | 131 | 2 | 1 | 3.980 | 52,0 |
| 2022-07 | 135 | 135 | 0 | 0 | 4.185 | 41,4 |
| 2022-08 | 137 | 136 | 1 | 0 | 4.235 | 41,9 |
| 2022-09 | 136 | 136 | 0 | 0 | 4.080 | 39,6 |
| 2022-10 | 137 | 137 | 0 | 0 | 4.247 | 41,7 |
| 2022-11 | 139 | 136 | 3 | 0 | 4.129 | 40,7 |
| 2022-12 | 141 | 140 | 1 | 0 | 4.347 | 52,4 |
| 2023-01 | 142 | 142 | 0 | 0 | 4.402 | 61,6 |
| 2023-02 | 142 | 141 | 1 | 0 | 3.972 | 55,7 |
| 2023-03 | 142 | 141 | 1 | 0 | 4.395 | 61,2 |
| 2023-04 | 146 | 146 | 0 | 0 | 4.380 | 61,5 |
| 2023-05 | 160 | 160 | 0 | 0 | 4.960 | 69,0 |
| 2023-06 | 167 | 167 | 0 | 0 | 5.010 | 69,9 |
| 2023-07 | 172 | 172 | 0 | 0 | 5.332 | 64,2 |
| 2023-08 | 180 | 180 | 0 | 0 | 5.580 | 62,6 |
| 2023-09 | 183 | 183 | 0 | 0 | 5.490 | 61,5 |
| 2023-10 | 188 | 188 | 0 | 0 | 5.828 | 65,5 |
| 2023-11 | 194 | 192 | 2 | 0 | 5.811 | 65,8 |
| 2023-12 | 198 | 172 | 26 | 0 | 6.109 | 69,2 |
| 2024-01 | 214 | 214 | 0 | 0 | 6.634 | 75,1 |
| 2024-02 | 231 | 231 | 0 | 0 | 6.699 | 74,5 |
| 2024-03 | 238 | 238 | 0 | 0 | 7.378 | 84,6 |
| 2024-04 | 245 | 245 | 0 | 0 | 7.350 | 82,6 |
| 2024-05 | 253 | 253 | 0 | 0 | 7.843 | 86,9 |
| 2024-06 | 250 | 248 | 2 | 0 | 7.491 | 84,4 |
| 2024-07 | 253 | 252 | 1 | 0 | 7.828 | 87,7 |
| 2024-08 | 254 | 254 | 0 | 0 | 7.874 | 88,1 |
| 2024-09 | 258 | 257 | 1 | 0 | 7.723 | 86,6 |
| 2024-10 | 258 | 258 | 0 | 0 | 7.998 | 90,1 |
| 2024-11 | 272 | 272 | 0 | 0 | 8.160 | 93,0 |
| 2024-12 | 292 | 292 | 0 | 0 | 9.052 | 102,2 |

"Gün" = arşivde dosyası olan gün sayısı (o ayki evren coin-ayları üzerinden toplam).
(Kaynak: `oi_coverage_by_month.csv`; bu tablo evreni `in_universe=True` süzülmüş hâlidir.)

### Coin bazında

Tam coin × ay tablosu `oi_coverage.csv.gz` (her satır: `symbol, month, in_universe,
days_in_month, days_with_file, status, first_date, last_date, zip_bytes`; küçük önizleme
`oi_coverage_preview.csv`); coin özeti `oi_coverage_by_symbol.csv`. Öne çıkanlar:

- **2021-12 öncesi:** evrende 1.295 coin-ay (2020-07..2021-11) var; bunların **1.280'i
  "missing"** (hiç dosya yok). Dosyası olan 15 coin-ayın hepsi `BTCUSDT`
  (2020-09-01'den itibaren, 456 dosya). Başka hiçbir coinin 2021-12'den önce dosyası yok.
- **İlk arşiv günü:** `BTCUSDT` 2020-09-01; 2021-12'de 134 coin başlıyor: 130'u
  2021-12-01, 2'si 2021-12-23 (`ICPUSDT`, `PEOPLEUSDT`), 1'i 2021-12-27 (`ANTUSDT`),
  1'i 2021-12-30 (`ROSEUSDT`). Kalan 198 coin 2022 veya sonrasında başlıyor.
- **Hiç arşivi olmayan coin:** `LENDUSDT` (evrende yalnız 2020-10; 0 dosya).
- **Arşiv boşluğu (evren içi):** 2022-01..2022-06 `ICPUSDT` 6 ay tamamen yok
  (2021-12'de yalnız 23 Aralık dosyası var).
- **Kısmi aylar (51):** 2021:1 (ICPUSDT 2021-12), 2022:16, 2023:30, 2024:4. En
  belirginleri: delist/rename kaynaklı ay ortası kesilmeler — `AGIXUSDT` 2024-06
  (26/30 gün), `MATICUSDT` 2024-09 (13/30), `RNDRUSDT` 2024-07 (16/31),
  `WAVESUSDT` 2024-06 (25/30), `TOMOUSDT` 2023-11 (22/30), `HNTUSDT` 2023-03 (24/31),
  `BNXUSDT` 2023-02 (24/28); ve 2023-12'de 26 coin-ayda 1–3 gün eksik
  (`EDUUSDT` yalnız 2023-12-17; `RNDRUSDT` 2023-12-08 ve 12-17 gibi).
- **2023 ve 2024'te "yok" ay yoktur:** evrendeki 2.014 (2023) + 3.018 (2024) coin-ayın
  tamamında en az bir arşiv günü var (61.269 + 92.030 dosya).

## Yayımlanma gecikmesi varsayımı

- `create_time` Binance'in 5 dakikalık **ölçüm anıdır** (noktasal anlık görüntü).
- **Varsayım: bir değer `create_time + 5 dakika`dan (bir tam 5 dk'lık adım) önce
  kullanılamaz.** Karar anı `t` olan ızgarada yalnız `create_time == t − 5 dk` olan
  anlık görüntü görünür; `create_time == t` olan görünmez. Kodda: `PUBLICATION_LAG_STEPS=1`,
  `PUBLICATION_LAG_MS=300_000`, `available_ms = create_time_ms + 300_000`; `align_to_grid`
  `lag_ms < 300_000` olan her değeri reddeder (`ValueError`), yani gecikme kazara
  sıfıra çekilemez.
- Neden 5 dk: issue "en az bir 5 dk'lık adım" istiyor; Binance bu metrikleri 5 dk'lık
  pencerelerle yayımlıyor. Günlük arşiv dosyası ise ancak gün bittikten sonra yazılır;
  bu yüzden 5 dk **en küçük** varsayımdır. Daha muhafazakâr kullanım `lag_ms` ile
  yapılır (ör. 2 adım = 10 dk, 288 adım = 1 gün); hiçbir ayar değeri erkene çekmez.
  (DESIGN §4 kural 1 "yayın zamanı bilinmiyorsa en az 1 gün" der; burada yayın anı
  Binance'in 5 dk'lık anlık görüntüsüne bağlı olduğundan ve issue en az 1 adım dediği
  için 1 adım kullanıldı; model kartı duyarlılığı 1 adım ve daha büyük gecikmeyle
  sınayabilir.)
- Ölçüm: pilotta `lag=1` ile hizalanan ızgarada değer, kendi damgasından 5 dk sonra
  ilk kez `present=True` olur (test: `test_value_is_not_visible_at_its_own_timestamp`,
  gerçek veri: `test_real_pre_2021_12_eth_month_yields_missing_flag`).

## Eksik değer: sıfır yapılmaz, ayrı 'yok' işareti konur

İki tür eksik var; ikisi de değer sütununda **NaN** bırakır, **asla 0 yazmaz**:

1. **Eksik yuva** (o 5 dk'lık adım için arşiv satırı yok — dosya 404 ya da dosya içinde
   slot yok): hizalanmış ızgarada `present=False, missing=True, n_values=0`, değerler NaN,
   `obs_time_ms=-1`. Önceki değer **taşınmaz** (forward-fill yok), interpolasyon yok.
2. **Arşiv satırı var ama alan boş** (`""` CSV alanı): satır `present=True` kalır, o alan
   NaN olur, `n_values < 6`. Arşivdeki açık `0` / `0E-8` / `0E-16` ise **gerçek veridir
   ve 0.0 olarak korunur** (test: `test_parse_empty_fields_are_nan_and_archive_zeros_stay_zero`).

Yoğun ızgara `align_to_grid` ile geri kurulur (depo yalnız var olan satırları tutar):
sütunlar `ts_ms, obs_time_ms, present, missing, n_values` + 6 değer sütunu. Izgara
`end_ms > 2025-01-01` ise `SealedDateError`.

## Test edilebilir yıllar: **2023 ve 2024**

`TESTABLE_YEARS = (2023, 2024)` (modül sabiti; test ve rapor buna bağlı). Gerekçe
DESIGN §6 turları:

| Tur | Eğitim | Sınama | OI geçmişi (eğitim penceresi) | OI kolu test edilebilir mi? |
|---|---|---|---|---|
| 1 | < 2021-12-25 | 2022 | 3.457 dosya / 126 coin; yalnız `BTCUSDT` 480 gün, diğer 125 coin ≤ 24 gün | **Hayır** (kesitsel OI geçmişi yok) |
| 2 | < 2022-12-25 | **2023** | 51.806 dosya / 156 coin / 28 ay; 118 coin ≥ 330 gün | **Evet** |
| 3 | < 2023-12-25 | **2024** | 112.670 dosya / 216 coin / 40 ay; 146 coin ≥ 330 gün | **Evet** |
| — | — | 2025+ | MÜHÜRLÜ | Hayır (açılmaz) |

Yani 2022 turu için OI kolu eğitimde neredeyse hiç veri görmez (Faz 0'da kapsama eksik
diye dışarıda bırakılma nedeni tam olarak bu); **test edilebilir yıllar 2023 ve 2024'tür**.
Bu iki yılda evrenin her coin-ayında arşiv vardır (0 "yok" ay; 2023'te 30, 2024'te 4
kısmi ay yalnızca eksik gün olarak `missing` işaretlenir).

## Mühür: `2025-01-01` ve sonrası indirilmez, okunmaz

- Tarih doğrulaması URL/path kurulmadan **önce** yapılır: `assert_date_allowed`,
  `assert_ym_allowed`, `assert_year_allowed`; `2025-01-01`+ → `SealedDateError`.
- S3 taraması sembol–yıl önekiyle yapılır (`.../<SYM>/<SYM>-metrics-2024`); önek yılı
  ≥ 2025 ise reddedilir; dönen anahtarlarda 2025+ tarih görülürse `parse_listing_keys`
  hata verir. Tarama yalnız nesne adı + boyutu okur.
- Çözümleyici `create_time_ms >= 2025-01-01` satırlarını atar ve kalan olmadığını assert eder.
- `download_month`/`read_month` ay için 2025-01+ ve depodaki 2025+ satırı reddeder.
- Ölçülen: kapsama tablosunun en büyük tarihi `2024-12-31`, en küçük `2020-09-01`;
  pilot deposundaki en büyük `create_time_ms = 1727229300000` (2024-09-25 01:55 UTC);
  `n_sealed_rows_dropped = 0`; 2025 tarihli tek bir istek yapılmadı.
- Testler: `test_date_window_and_sealed_refusal`,
  `test_download_month_refuses_sealed_before_any_request`,
  `test_read_month_fails_closed_on_sealed_rows`,
  `test_align_grid_end_at_or_after_seal_refused`,
  `test_scan_archive_never_requests_or_returns_2025`,
  `test_parse_drops_rows_at_or_after_sealed_cutoff`.

## Pilot indirme (gerçek ağ, checksum'lı): 58 coin-ay

Plan `scripts/download_metrics.py` içinde `PILOT_PLAN`: arşiv başlangıç sınırı
(BTC 2020-08..10, ETH/SOL/1000SHIB 2021-11..12, ETH 2022-01), test yıllarından 8 likit
coin × 4 ay (2023-01, 2023-08, 2024-01, 2024-08) ve ölçülen uç durumlar (ICP, EDU,
AGIX, MATIC, RNDR, BNX, HNT, TOMO, WAVES, SFP, LUNA2, AUDIO, ZRX, SRM, 1000BONK).
Süre 157 s (12 işçi); depo **22.559.740 bayt** (415.111 satır, 58 ay; 42 `ok`,
11 `partial`, 5 `empty`; 0 `bad_file`, 0 hata).

| Ölçüm (58 coin-ay) | Değer |
|---|---:|
| Takvimdeki gün toplamı | 1.783 |
| Arşivde bulunan gün (`ok`) | 1.514 |
| 404 gün (kayıtlı, doldurulmadı) | 269 |
| Beklenen 5 dk yuvası (gün × 288) | 513.504 |
| İndirilen satır | 415.111 |
| Eksik yuva (`n_missing_rows`) | 98.393 |
| Birebir aynı kopya satır (atıldı, sayıldı) | 17.554 |
| 2025+ satır (atıldı) | 0 |
| Arşivdeki gerçek sıfır (korundu) | 350 |
| NaN hücre: sum_open_interest / sum_open_interest_value | 0 / 0 |
| NaN hücre: count_toptrader / sum_toptrader | 21.198 / 21.199 |
| NaN hücre: count_long_short / sum_taker | 1.040 / 21.138 |
| Parquet toplamı | 22.559.740 B (54,3 B/satır) |

Arşivde bulunan gün oranı: 1.514 / 1.783 = %84,9. Eksiklerin tamamı ya arşiv öncesi
aylar (2020-08 BTC; 2021-11 ETH/SOL/1000SHIB) ya da aşağıdaki ölçülen boşluklardır.

![Pilot: kısmi ve boş coin-aylarda arşiv günleri](figures/issue-5-pilot-gaps.png)

### Pilotun ölçtüğü uç durumlar (hepsi gerçek baytlardan)

| Coin-ay | Durum | Ölçüm |
|---|---|---|
| BTCUSDT 2020-09, 2020-10 | **erken arşivde her satır iki kez (birebir aynı)** | 8.636 + 8.918 = 17.554 kopya satır atıldı, sayıldı; kalan 8.636/8.918 satır (beklenen 8.640/8.928 → 4 ve 10 eksik yuva) |
| BTCUSDT 2020-08 | arşiv öncesi | 31/31 gün 404, 0 satır, 8.928 eksik yuva (0 değil, "yok") |
| ETHUSDT / SOLUSDT / 1000SHIBUSDT 2021-11 | arşiv öncesi | 30/30 gün 404, 0 satır, 8.640 eksik yuva |
| ETHUSDT 2021-12 | ilk arşiv ayı | 31/31 dosya, 8.921 satır (7 yuva eksik); 2021-12-31'de 287 satırın top-trader & taker oranları boş (NaN) |
| ETHUSDT 2022-01 | alan boşlukları | 31/31 dosya, 8.927 satır; 2022-01-20..24 dahil 11 günde 3.168 satırda oranlar NaN |
| ICPUSDT 2021-12 / 2022-01 | arşiv başlangıcı + boşluk | 2021-12: yalnız 23 Aralık (1 gün, 288 satır); 2022-01: 31/31 gün 404 → 0 satır |
| EDUUSDT 2023-12 | tek gün boşluğu | 30/31 gün; eksik 2023-12-17; 8.622 satır (30×288−18) |
| AGIXUSDT 2024-06 | delist kesilmesi | 26/30 gün; 7.024 satır |
| MATICUSDT 2024-09 | migration kesilmesi | 13/30 gün; 983 satır |
| RNDRUSDT 2024-07 | rename/boşluk | 16/31 gün; 4.430 satır |
| WAVESUSDT 2024-06 | ay ortası kesilme | 25/30 gün; 3.011 satır |
| TOMOUSDT 2023-11 | boşluk | 22/30 gün; 3.862 satır |
| HNTUSDT 2023-03 | boşluk | 24/31 gün; 5.586 satır |
| BNXUSDT 2023-02 | boşluk | 24/28 gün; 4.780 satır |
| SFPUSDT 2023-11 | satır içi boş alanlar | 30/30 gün, 8.640 satır; 18 satırda toplam 42 hücre NaN (ör. 2023-11-16 06:15 `sum_taker_long_short_vol_ratio` boş) |
| LUNA2USDT 2024-08 | satır içi boş alan | 31/31 gün; 3 günde 8 satırda 20 NaN hücre; bir satırda `0E-8` (gerçek 0) |
| AUDIOUSDT 2024-06 | **tek satırlık stub günler** | 25 dosya ama yalnız 26 satır (24 günde 1, 1 günde 2); 25 günde oranlar boş, OI `0E-16` (52 gerçek sıfır); 8.614 eksik yuva |
| ZRXUSDT 2022-03 | tam gün oran boşluğu | 31/31 gün, 8.928 satır; 29 günde 8.352 satırda top-trader & sum_taker NaN |
| SRMUSDT 2022-04 | tam ay oran boşluğu | 30/30 gün, 8.640 satır; 8.640 satırda top-trader & sum_taker NaN, `count_long_short_ratio` dolu |
| 1000BONKUSDT 2023-11 | ilk arşiv günleri evren öncesi | 9/30 gün (2023-11-22'den beri), 2.423 satır; evren girişi 2024-02 |

![ETHUSDT: arşiv öncesi 'yok' ve 5 dk'lık yayım gecikmesi](figures/issue-5-missing-and-lag.png)

## Tam indirme: ölçüldü, bu makinede yapılmadı

- Evren 2023+2024: **153.299 dosya, 1,803 GB zip**; pilot oranıyla (parquet ≈ 1,35 × zip)
  **≈ 2,43 GB parquet** + ~300 bin HTTP isteği. 2021-12..2024-12 tamamı: 2,342 GB zip →
  ≈ 3,16 GB parquet.
- `/home/quant/data` şu an **13,1 GB** kullanıyor (kural: toplam < 15 GB; boş alan 9,2 GB).
  2023+2024 parquet'i bu bütçeye sığmıyor; bu yüzden tam indirme yapılmadı. Script `--all`
  bunu ölçüp `--force` olmadan **reddeder** (çıkış kodu 2).
- Owner/büyük diskte komut (kaldığı yerden devam eder, 2025+ istemez):
  ```bash
  PYTHONPATH=src /home/quant/venv/bin/python scripts/download_metrics.py --no-scan --all --workers 16
  # 2024 tek başına (≈1,04 GB zip → ≈1,40 GB parquet, bütçeye sığar):
  PYTHONPATH=src /home/quant/venv/bin/python scripts/download_metrics.py --no-scan --all --first-month 2024-01 --last-month 2024-12 --workers 16
  ```
  Ölçülen hız: 12 işçiyle 58 coin-ay / 157 s (≈0,37 coin-ay/s). 16 işçiyle 2024'ün 3.018
  coin-ayı için kaba tahmin ~1,7–2,3 saat (ölçülen hızın işçi sayısıyla doğrusal
  ölçeklenmesi; bu bir tahmindir, ölçülmedi).

## Kabul durumu (issue #5)

- [x] **Coin ve ay bazında kapsama tablosu** — `research/phase18/oi_coverage.csv.gz`
  (8.873 satır; 334 coin × 2020-07..2024-12, `status` = complete/partial/missing;
  ayrıca `oi_coverage_by_month.csv`, `oi_coverage_by_symbol.csv`, `oi_coverage_preview.csv`;
  yukarıda ay tablosu).
- [x] **2021-12 öncesinin 'yok' işaretli geldiği test edilir** — (a) kapsama tablosu:
  2021-12 öncesi 1.295 evren coin-ayının 1.280'i `status=missing`, dosyalı 15'in hepsi
  BTCUSDT; `test_committed_coverage_marks_pre_2021_12_missing` bunu doğrular.
  (b) hizalama: 2021-11 için ızgara tamamen `missing=True`, değerler NaN
  (`test_pre_2021_12_slots_are_flagged_missing_not_zero`); gerçek ETHUSDT 2021-12
  dosyasıyla 2021-11-30'un tamamı + 2021-12-01 00:00 (289 yuva) `missing=True/NaN`, 00:05'te
  `present=True` (`test_real_pre_2021_12_eth_month_yields_missing_flag`); BTC 2020-08
  için aynısı (`test_real_btc_archive_starts_2020_09_and_pre_slots_are_missing`).
- [x] **Test edilebilir yıllar açıkça yazılır (2023 ve 2024); mühür: 2025-01-01 ve
  sonrası indirilmez, okunmaz** — yukarıda "Test edilebilir yıllar" ve "Mühür"
  bölümleri; `TESTABLE_YEARS = (2023, 2024)`; 2023/2024 evren kapsaması tam (0 yok ay);
  testler + ölçümler mühürü doğrular; 2025+ hiçbir istek/veri yok.

## Bilerek yapılmayan / dürüst notlar

- **Tam indirme yapılmadı** (yukarıdaki bütçe/süre nedeniyle); tablolar arşiv listelemesinden
  tam, satır sayıları/pilot ise 58 coin-ayda gerçek baytlardan ölçüldü. İndirilmeyen
  ayların satır sayıları henüz ölçülmedi (komut hazır).
- `--all` ile tam indirme yapıldığında günlük dosyalardaki satır içi eksikler (ör. 2021-12'de
  görülen 7 eksik yuva, 2023-12-17 gibi gün boşlukları) `oi_measured.csv` sayımlarına
  eklenecek; kapsama tablosu (`oi_coverage.csv.gz`) yalnız dosya var/yok bilgisini içerir.
- Gecikme varsayımı 1 adımdır (5 dk). Gerçek yayımlanma gecikmesi daha büyükse model
  kartı `lag_ms` ile büyütmelidir; kod 1 adımdan küçüğünü kabul etmez.
- 815 evren dışı coin-ay (arşiv delist/rename sonrası devam ediyor) modele girmez;
  tabloda `in_universe=False` olarak şeffaf durur.
