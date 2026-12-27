# Phase 17 Karar Özeti (`DECISION.md`)

**Tarih (UTC):** 2026-12-27 · **Final Dilimi (`2025-01-01` – `2026-11-30`):** **MÜHÜRLÜ (AÇILMADI)**

## Başarısız Kapılar ve 2024 Sınavı (Önce Bunlar)
### 1) K1 v3 Yıl Yıl İlerleyen Test — **KILL**
- **Başarısız kapı (Kapı 1):** Birleşik 2022–2024 test Sharpe'ı K1 2×'ten **ve** K1 v2 2×'ten yüksek olmalıydı.
  - v3 (yıl yıl): **`1,4674`** (K1 2× `1,3270`'i geçti, ancak **K1 v2 2× `1,4880`'i −0,0206 ile geçemedi**).
  - Bootstrap `v3 − K1` %90 GA: **`[−0,1093, +0,3538]`** (sıfırı içeriyor).
- Diğer 5 kapı geçti (2/3 yıl Sharpe > K1, DD `%17,33 ≤ %18,23`, P30 `%1,27`, 2× getiri `+%107,96`, `SOLUSDT` hariç `+$13.911,11`, son ayar `V2_E2_on` ≠ K1/v2).
- **Kural gereği karar:** **v3 KILL**; yeni kol denenmedi. 2025–2026 Final paketi adayı **`K1 2×` (`k1_c3_house_static_2x`)** kaldı.

### 2) 2024 Tek Seferlik Sınav (`2023-12-18` – `2024-12-31`, 10.000 USDT)
| Strateji | 1× Net / Aylık | 1× Sharpe [%90 GA] | Max DD | P30 | 2× Net / SR | `BNBUSDT` Hariç | Yorum Bandı |
|---|---|---:|---:|---:|---|---|---|
| **K1 2×** | **+$3.100,01 (+%2,18/ay)** | **1,142** [`−0,317`, `+2,264`] | %18,29 | %3,20 | +$1.111,02 / 0,532 | +$2.521,29 | **destekliyor** |
| **K1 v2 2×** | **+$4.978,11 (+%3,29/ay)** | **1,692** [`+0,312`, `+2,733`] | **%12,91** | **%0,31** | **+$3.760,13 / 1,361** | **+$3.741,01** | **destekliyor** |

*Az coinli dönem (`2020-07..2020-12`, 24–25 coin):* K1 2× SR `2,156` (`+$3.309,54`), K1 v2 2× SR `2,041` (`+$2.998,99`).

### 3) Eski Panel Örtüşme Farkı (`> %1` kök neden açıklaması)
- `2022-10`–`2023-09` (12 ay): K1 2× **`%0,6752`**, v2 2× **`%0,0884`** (`< %1`).
- `2023-10`–`2023-12` (`+%2,62` K1 / `−%1,27` v2): eski Phase 0 S3 önbelleğinde `WLDUSDT`, `BNTUSDT`, `ARKUSDT`, `SEIUSDT` dizinlerinin boş olmasından kaynaklanıyor; v3 bu 4 gerçek top-30 coini doğru dahil ediyor. Eski panel değiştirilmedi.

## Geçen Teslimatlar
- **Çift kilitli v3 bölünmesi (`src/trade/data/splits.py`):** `>= 2025-01-01` her zaman reddedilir; `2023-12-18..2024-12-31` yalnızca SHA-256 doğrulamalı ön kayıtla açılır. `research/pipeline/splits.py` tek kaynaktan yeniden dışa aktarır.
- **v3 panel (`data/panel_v3/`):** Modal üzerinde `.CHECKSUM` doğrulamalı indirildi ve kuruldu (`1.460.321` geliştirme + `89.132` ısınma satırı, `173` coin, `missing klines_5m: 0`).
- **Bağımsız motor (`nautilus_trader==1.231.0`):** `K1 2×` (`7.279` fill) PnL farkı **`%0,0076`** (`≤ %0,1`), komisyon farkı `0,00 USDT`, `test_nautilus_bridge.py` 1/1 atlamasız GEÇTİ.
- **Paper geç çalışma düzeltmesi ve zamanlayıcı değişimi:**
  - `01:15 UTC` sonrası geç çalışmada `01:05 UTC` 1dk mum açılışı + `01:00 UTC` bitişli 24s hacim evreni; `late_run=true`, `wall_ts_utc`, boş spread; `01:05` fiyatı yoksa işlem yok + kaçan gün kaydı; stop kontrolü pozisyon açılışından (`opened_at_ms`) önceki mumlara bakmaz.
  - Test 1 (`01:05` vs `10:00 UTC`): birebir aynı evren, pozisyon, bakiye. Test 2 (431 gün durum taşıyan Selection): maks. günlük bakiye farkı K1 **`%1,5533`**, v2 **`%0,9153`** (`≤ %2`).
  - `com.trade.paperdaily` durdurulup `data/paper/archive_launchd/` altına arşivlendi; yerine **`com.trade.phase16.paper`** (`04:05 TRT` = `01:05 UTC`, 4 Ocak 2027 öncesi reddedilir) kuruldu.
- **Final Test Paketi (`FINAL_TEST_PACKAGE.md`):** Tek aday **`K1 2×`**, hash'li ve mühürlü olarak hazır.
- **Modal bütçesi:** Toplam tahmini harcama **~0,18 USD** (limit 10,00 USD); boşta çalışan uygulama yok.

## Bağlayıcı Not
- Final dilimi (`2025-01-02 – 2026-11-30`) **açılmamıştır**; açma kararı tamamen kullanıcıya aittir.
- Frozen **K1 v2 2×**'in 2024 sınavında (`SR 1,692`) ve 2022–2024 birleşik testte (`SR 1,488`, 2× maliyet `+%118`) K1 2×'in önünde olması dikkat çekicidir; canlı paper kıyası 3 ay dolmadan yorumlanmadan sürdürülecektir.
