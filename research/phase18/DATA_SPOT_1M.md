# Phase 18 — 1 dk spot mum verisi (issue #4)

Durum: **TAMAM.** Tam indirme Modal'da (CPU, `scripts/modal_spot_1m.py`) yapıldı
ve bitti; 12.824 dosyanın hepsi indirildikten sonra baştan okundu. Dosyalar
Modal'daki `trade-phase18-data` deposunda `/spot_1m` altında durur (18,19 GB,
bu makineye sığmaz); bu makinede yalnızca küçük raporlar
(`/home/quant/data/phase18_spot_1m_full`) ve aşağıdaki repo özetleri vardır.

Bu dosya ve ekleri mühürlü dönemden (`>= 2025-01-01`) hiçbir veri içermez.
Ölçüm yalnızca S3 nesne adları/boyutlarıdır; fiyat baytı 2025+ için hiç istenmedi.

## Ne üretildi (repo içi)

- `src/trade/data/spot_minute_klines.py`: Binance Vision spot aylık 1m
  indirici/dönüştürücü + vadeli-spot eşlemesi.
  - Yalnız `2017-08..2024-12` istenir; dışı URL kurulmadan `SealedMonthError`
    ile reddedilir (2025 ayı hiçbir zaman istenmez).
  - Her zip, Binance `.CHECKSUM` SHA-256'sı ile doğrulanmadan kullanılmaz.
  - Kayıp (404) doldurulmaz, `http_404` olarak raporlanır.
  - Satırlar `open_time >= 2025-01-01 (1735689600000)` ise atılır ve assert edilir.
  - Saklanan şema (#3 vadeli hattıyla aynı, kayıpsız float64):
    `open_time_ms, open, high, low, close, volume, quote_volume, trades,
    taker_buy_volume, taker_buy_quote_volume`. Spot CSV başlıkları
    (`taker_buy_base_asset_volume`) bu adlara eşlenir; µs epoch normalize edilir.
  - `scan_open_times`: tek geçişte toplam satır + kesim başına eğitim satırı
    (iki özet birbirinden kayamaz).
  - `download_coin_month(..., fetch_missing=False)`: doğrulama modu; diskte
    olmayan dosya `missing` olarak raporlanır, ağa hiç çıkılmaz.
- `scripts/download_spot_1m.py`: önce ölçüm (`--measure-only`), sonra en fazla
  3 eşzamanlı indirme, kaldığı yerden devam (var olan parquet atlanır),
  `coverage.csv` + `mapping.csv` + `measure.json` + `download_summary.json` +
  `round_training_counts.json` üretir.
- `scripts/modal_spot_1m.py`: tam indirme Modal'da (paralel shard'lar, 40
  istekten fazlası aynı anda değil); bitince aynı komut tüm dosyaları yeniden
  okuyup raporları yazar.
- `scripts/publish_spot_1m_reports.py`: Modal raporlarını `research/phase18/`
  altındaki sürümlenmiş özet dosyalara çevirir (indirme yok, fiyat satırı yok).
- `scripts/make_issue4_figures.py`: üç şekli bu tablolardan yeniden üretir.
- `tests/test_phase18_spot_1m.py`: 40 test (ağsız, enjekte edilmiş `fetch`);
  4'ü bu turda eklendi, 2'si commit edilen kapsama tablolarını ve mührü okur.

Commit edilen özetler (`research/phase18/`):

| Dosya | İçerik |
|---|---|
| `spot_1m_coverage.csv.gz` | coin × ay kapsama tablosu, tam hâli (12.824 satır) |
| `spot_1m_coverage_by_month.csv` | 89 ay: mum, eksik dakika, kapsama %, parquet bayt |
| `spot_1m_coverage_by_year.csv` | 8 yıl: aynı alanlar |
| `spot_1m_coverage_by_symbol.csv` | 316 spot sembolü: ay sayısı, ilk/son ay, mum |
| `spot_1m_mapping.csv` | 334 vadeli sembol → spot eşlemesi ve gerekçesi |
| `spot_1m_summary.json` | toplamlar, mühür, tur sayıları, eşleme, yıl tablosu |
| `figures/issue-4-*.png` | üç şekil (aşağıda) |

## Eşleme ve ayıklama

Kaynak evren: `data/panel_v3/monthly_universe.parquet` — 334 vadeli sembol.
Kural (`map_futures_symbol`): önce `1000*` soyulmuş aday, sonra birebir ad;
Vision'da var olma kararı verir. Stablecoin tabanlı ve kaldıraçlı-token
çiftleri (`BTCUP/BTCDOWN/...`) `keep` dışındadır; indirilmez, raporda sayılır.

Ölçülen sonuç (`spot_1m_mapping.csv`, tam indirmenin `mapping.csv`'si):

| Sonuç | Sayı |
|---|---:|
| `mapped_exact` | 309 |
| `mapped_stripped_1000` | 7 |
| `no_spot` | 18 |
| `leveraged` | 0 |
| `stablecoin` | 0 |
| **Farklı spot sembol** | **316** |

- `1000*` eşleşmesi (soyunmuş): `1000BONKUSDT->BONKUSDT`, `1000BTTCUSDT->BTTCUSDT`,
  `1000FLOKIUSDT->FLOKIUSDT`, `1000LUNCUSDT->LUNCUSDT`, `1000PEPEUSDT->PEPEUSDT`,
  `1000SHIBUSDT->SHIBUSDT`, `1000XECUSDT->XECUSDT`; `1000SATSUSDT->1000SATSUSDT`
  (birebir); `1000RATSUSDT` için spot yok (`no_spot`).
- `no_spot` (18): 1000RATS, BIGTIME, BRETT, BSV, DODOX, ETHW, KAS, LUNA2, MAVIA,
  MEW, MYRO, NEIROETH, ONDO, ORBS, POPCAT, TOKEN, UXLINK, ZETA (hepsi USDT).
- Vision spot evreni sınıflandırması (3.781 ad; `measure.json`
  `vision_class_counts`): `keep` 750, `non_usdt_quote` 1.601, `bad` 1.357,
  `leveraged` 43, `stablecoin` 30 (toplam 3.781).
- Eşlemenin koddan yeniden üretilebildiği testle sabittir
  (`test_committed_spot_1m_mapping_matches_code`: 316 kapsanan spot adı verilince
  `build_mapping` commit edilen 334 satırla birebir aynı).

## Kapsama raporu ve toplam mum sayısı

Tam indirme: 12.824 coin-ay planlandı, 12.824'ü de indirildi; rapor geçişinde
12.824 dosyanın hepsi diskten yeniden okundu (`status=cached`, boş dosya 0).

| Ölçüm | Değer |
|---|---:|
| Dönem | 2017-08 .. 2024-12 (89 ay) |
| Coin-ay | **12.824** |
| Farklı spot sembol | **316** |
| Toplam mum | **554.377.192** |
| Takvim üst sınırı | 562.511.520 dakika |
| Eksik dakika | 8.134.328 (toplamın %1,45'i) |
| Kapsama | **%98,554** |
| Parquet boyutu | 18.188.554.273 B ≈ 18,19 GB |
| Zip toplamı (S3 ölçümü) | 16.750.208.448 B ≈ 16,75 GB (12.824 zip) |
| Coin-ay başına medyan mum | 44.560 |
| Eksik dakikası olan coin-ay | 2.203 |

### Yıllara göre kapsama

| Yıl | Coin-ay | Sembol | Mum | Eksik dk | Kapsama % |
|---|---:|---:|---:|---:|---:|
| 2017 | 15 | 5 | 560.671 | 100.289 | 84,827 |
| 2018 | 151 | 17 | 6.293.814 | 344.586 | 94,809 |
| 2019 | 516 | 63 | 21.357.090 | 1.292.670 | 94,293 |
| 2020 | 1.113 | 134 | 47.324.213 | 1.594.027 | 96,741 |
| 2021 | 2.015 | 205 | 86.572.976 | 1.763.824 | 98,003 |
| 2022 | 2.628 | 232 | 114.426.075 | 701.925 | 99,390 |
| 2023 | 2.963 | 267 | 128.769.353 | 1.062.487 | 99,182 |
| 2024 | 3.423 | 305 | 149.073.000 | 1.274.520 | 99,152 |
| **Toplam** | **12.824** | **316** | **554.377.192** | **8.134.328** | **98,554** |

![Yıllara göre spot mum sayısı ve kapsama](figures/issue-4-coverage-by-year.png)
![Aylara göre spot mum kapsaması](figures/issue-4-coverage-by-month.png)

İlk yılların düşük kapsaması veri kaybı değil, ilgili ayın ilk listelenme
tarihidir (ör. 2017-08: BTC ve ETH 17 Ağustos 04:00'da başlar, ikisi toplam
42.720 mum). Vadeli veri 2020-07'de başladığından **2017-08..2020-06 arası
46.419.055 mum vadeli veride olmayan ek geçmiş**, ön eğitim için issue'nun
amacıdır.

## Her test turu için eğitimde kalan mum sayısı

Turlar DESIGN.md bölüm 6: eğitim test yılından 7 gün önce biter; kesimler
`PHASE18_ROUNDS` (tur1 `2021-12-25T00:00Z` test 2022; tur2 `2022-12-25` test
2023; tur3 `2023-12-25` test 2024). Sayılar 12.824 dosyanın hepsinde
`open_time_ms < cutoff` ile tam sayıldı (`round_training_counts.json`):

| Tur | Eğitim kesimi | Eğitimde kalan mum | Toplamın %'si |
|---|---|---:|---:|
| 1 (test 2022) | `< 2021-12-25` (1640390400000) | **160.057.424** | 28,9 |
| 2 (test 2023) | `< 2022-12-25` (1671926400000) | **274.266.839** | 49,5 |
| 3 (test 2024) | `< 2023-12-25` (1703462400000) | **402.656.632** | 72,6 |

![Her tur için eğitimde kalan mum](figures/issue-4-training-candles.png)

Tutarlılık: her tur sayısı, aylık tabloda kesim ayından önceki ayların
toplamı ile o ayı içeren toplamın arasındadır ve Aralık ayının 24/31'i
payındadır (ölçülen 0,770 / 0,774 / 0,773). Testle sabit
(`test_committed_spot_1m_coverage_matches_summary_and_seal`).

Notlar:
- Sayılar `open_time < cutoff` ile kesildi; kesim günü (24 Aralık) eğitimde kalır.
- Eski pilot sayıları (42 dosya, 663.585 / 1.109.745 / 1.123.665) artık geçersizdir;
  yukarıdaki tam indirme sayıları onların yerine geçmiştir.

## Mühür: 2025-01-01 ve sonrası indirilmez, okunmaz

- **Kod (fail-closed):** `ym_range` / `assert_ym_allowed` yalnız
  `2017-08..2024-12` kabul eder; `archive_url` URL kurmadan önce reddeder;
  `list_spot_1m_sizes` 2025+ anahtarları listeye koymaz; `parse_kline_csv`
  satırları `open_time < 1735689600000` ile süzer; `read_parquet` /
  `read_open_times` / `assert_unsealed_inclusive` akışı assert ederek keser.
- **Ölçüm (tam indirme):** 12.824 dosyada `max(open_time_ms) = 1735689540000`
  = **2024-12-31T23:59:00Z** `< 1735689600000`; `min = 1502942400000`
  (2017-08-17T04:00Z); en büyük ay `2024-12`; mühürlü satır 0. Rapor bu değeri
  her koşuda `assert_unsealed_inclusive` ile doğrular.
- **Ölçüm listesi:** `measure.json` yalnız S3 ad/boyut kullanır; 2025+ zip
  baytı hiç istenmedi.
- **Test:** `test_ym_range_bounds_and_sealed_refusal`,
  `test_parse_drops_sealed_rows`, `test_download_refuses_sealed_month_and_excluded_symbol`,
  `test_committed_spot_1m_coverage_matches_summary_and_seal` (commit edilen
  tabloda `max(last_ms) < 2025-01-01` ve `month < 2025-01`).

## Denetim düzeltmeleri (bu tur)

1. **Tur 1 kesimi:** `PHASE18_ROUNDS[0]` `1639785600000` (2021-12-18) idi, doğrusu
   `1640390400000` (2021-12-25) — 7 gün fark. Düzeltildi; bağımsız literallerle
   `test_phase18_round_cutoffs_match_design_table` sabitler.
2. **`--verify-only` indiriyordu:** diskte olmayan dosya artık `missing` döner,
   ağa çıkılmaz (`download_coin_month(..., fetch_missing=False)`;
   `test_verify_only_reports_missing_without_any_fetch`).
3. **Özet karışıklığı:** `round_training_counts.json` `n_files`/`n_rows_total`
   artık `scan_open_times` ile aynı disk taramasından gelir; `download_summary.json`
   `coverage_scope` ve `zip_bytes_note` alanlarını taşır (cached satırlarda
   `zip_bytes=0`; planlanan zip boyutu `measure.json` `measured_zip_bytes`).

## Kabul durumu

- [x] Kapsama raporu ve toplam mum sayısı: 12.824 coin-ay / 316 coin / 89 ay /
      554.377.192 mum / %98,554; commit edilen tablolar + `spot_1m_summary.json`.
- [x] Her test turu için eğitimde kalan mum sayısı ayrı raporlanır:
      160.057.424 / 274.266.839 / 402.656.632 (12.824 dosyadan tam sayım).
- [x] Mühür: `2025-01-01` ve sonrası indirilmez, okunmaz (kod + 12.824 dosyada
      ölçüm + test).

## Yeniden üretme

```bash
# Raporlardan repo özetleri + şekiller
PYTHONPATH=src /home/quant/venv/bin/python scripts/publish_spot_1m_reports.py
PYTHONPATH=src /home/quant/venv/bin/python scripts/make_issue4_figures.py
# Testler
PYTHONPATH=src /home/quant/venv/bin/python -m pytest tests/test_phase18_spot_1m.py
```

Tam indirme yalnız Modal'da (dosyalar 18,19 GB, bu makineye sığmaz):

```bash
modal run --detach scripts/modal_spot_1m.py          # dosyalar trade-phase18-data:/spot_1m
modal volume get trade-phase18-data /spot_1m/coverage.csv .
```
