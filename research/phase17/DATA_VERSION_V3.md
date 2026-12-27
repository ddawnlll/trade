# Phase 17 Veri Sürümü ve Kapsama Raporu (`DATA_VERSION_V3`)

**Tarih (UTC):** 2026-12-27 · **Dizin:** `data/panel_v3/` · **Eski panel (`data/unsealed_panel/`):** Değiştirilmedi.
**Ön kayıt SHA-256:** `a3deb4a85e463edd234ac30001d1c98164556625436db9493b1fed14d24ec0b0` (`2026-12-27T14:35:47Z`)

## 1. Bölünme Sınırları (`split_version="v3"`)
| Dönem (UTC) | Kullanım | Kilit |
|---|---|---|
| `2020-01-01 00:00` – `2020-06-30 23:00` | Yalnızca ısınma (`warmup_2020_h1.parquet`, 89.132 satır) | Açık (v3) |
| `2020-07-01 00:00` – `2024-12-31 23:00` | Geliştirme (`hourly_panel.parquet`, 1.460.321 satır, 54 ay) | Çift kilitli (2023-12-18..2024-12-31 ön kayıt hash'i ister) |
| `2025-01-01 00:00` – `2025-01-01 23:00` | Boşluk (24s) | **MÜHÜRLÜ (her zaman reddedilir)** |
| `2025-01-02 00:00` – `2026-11-30 23:00` | Final test | **MÜHÜRLÜ (her zaman reddedilir)** |
| `2026-12-01 00:00` ve sonrası | Yalnızca canlı paper | Ayrı canlı kapı (`>= 2027-01-04 01:05 UTC`) |

- **Mühür kanıtı:** `max(open_time_ms) = 1735686000000` (`2024-12-31T23:00:00+00:00`) `< V3_SEALED_CUTOFF_MS = 1735689600000` (`2025-01-01T00:00:00+00:00`).
- **Tek kaynak:** Tüm v1 ve v3 sınırları ve çift kilitli `assert_unsealed()` işlevi `src/trade/data/splits.py` içindedir (`research/pipeline/splits.py` buradan yeniden dışa aktarır).
- **Phase 0 üst veri açıklaması:** Phase 0 sayımının 2025–2026 hacim ve listeleme üst verisini okuduğu bilinmektedir; bu bilgi v3 panelinde ve stratejilerde **kullanılmamıştır**.

## 2. Evren, İndirme ve `.CHECKSUM` Doğrulaması (Modal)
- **Aday keşfi:** Binance Vision S3 dizin adları (yalnızca isimler, fiyat/hacim verisi yok) → `920` pure-crypto aday sembol.
- **İndirilen günlük (`1d`) arşivler:** `9.548` zip dosyası (`.CHECKSUM` SHA-256 **%100 doğrulandı**, 0 uyuşmazlık; `49.332` HTTP 404). Ayrıca `2022-02-26..28` ve `2022-04-01..02` için `600` günlük `1d` boşluk yaması indirildi (`RT-P2-01`).
- **İndirilen stream arşivleri (`1h`, `fundingRate`, `mark`, `premium`, `5m`):** `10.506` zip dosyası (`.CHECKSUM` SHA-256 **%100 doğrulandı**, 0 uyuşmazlık; `69` HTTP 404).
- **Yüklü benzersiz coin sayısı (panelde):** `173` (delist olmuş coinler dahil).
- **30'dan az uygun coin olan aylar (doldurulmadı):** `2020-07`: **24** coin, `2020-08`: **25** coin.

## 3. Eksik Stream Kapsaması
| Stream | Eksik `(coin, ay)` Sayısı |
|---|---:|
| `klines_1h` | 13 |
| `fundingRate` | 28 |
| `markPriceKlines_1h` | 13 |
| `premiumIndexKlines_1h` | 13 |
| `klines_5m` | **0** |

- Karantinaya alınan fonlama satırları (`|jitter| > 1000 ms`): `0`
- `p_bar_5m` fallback (`vol == 0` → OHLC4): `969` bar
- `p_bar_5m` fiziksel aralık anomalisi yaması: `26` bar
- Son bar (`2024-12-31 23:00Z`) yürütme koruması: `p_bar_5m = NaN`, `open_next_1h = NaN` (2025-01-01'e sıfır bakış).

## 4. Eski Panel ile Ortak Dönem Doğrulaması (`2021-01` – `2023-12-17`)
- **Eski panel hedefleri (Modal smoke):** K1 2× = **`6.967,8518`** (hedef `6.967,85`, Δ=`0,0018`), K1 v2 2× = **`6.379,5972`** (hedef `6.379,60`, Δ=`0,0028`) — **GEÇTİ**.
- **Fiyat eşitliği:** `max|close_diff| = 0,0`, `max|p_bar_5m_diff| = 0,0`.
- **2022-10 – 2023-09 (12 ay) PnL örtüşmesi:** K1 2× fark **`%0,6752`** (`3.654,45` vs `3.629,78`), v2 2× fark **`%0,0884`** (`2.866,01` vs `2.868,54`) — ikisi de `< %1`.
- **2023-10 – 2023-12 farkının kök nedeni:** Eski Phase 0 S3 önbelleğinde `WLDUSDT`, `BNTUSDT`, `ARKUSDT`, `SEIUSDT` dizinleri boştu (`n_zips=0`). v3 paneli bu 4 gerçek top-30 coini doğru şekilde dahil ettiği için 2023-10..12 dönemindeki fark (K1: `+%2,62`, v2: `−%1,27`) v3'ün daha eksiksiz hayatta kalma yanlılıksız (survivorship-free) evreninden kaynaklanmaktadır.
- **2022-03 notu:** `2022-02-26..28` yamasıyla 10 çekirdek coin geri eklendi (`29/30` coin, `p_bar_5m` eksiği 0; yalnızca `ONEUSDT` 2022-03'te mevcut değil). `2022-05`'te `LTCUSDT` geri eklendi (`744/744` bar).
