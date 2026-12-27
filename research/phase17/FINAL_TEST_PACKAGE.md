# Phase 17 — Tek Adaylı Mühürlü Final Test Paketi (`2025-01-02` – `2026-11-30`)

**Durum:** **MÜHÜRLÜ — BU GOAL'DE AÇILMAMIŞTIR.** Açma kararı yalnızca kullanıcıya aittir.
**Donmuş Tek Aday:** **`k1_c3_house_static_2x` (K1 2×)** (0 ML parametresi)
*(Gerekçe: K1 v3 yıl yıl ilerleyen testte Kapı 1'i kaçırıp KILL olduğu için ön kayıt kuralı gereği aday K1 2× kaldı.)*

## 1. Aday Parametreleri (Değiştirilemez)
| Parametre | Değer |
|---|---|
| Strateji preset | `k1_c3_house_static_2x` |
| Sinyal | `0,50 × N4_btcspill + 0,50 × CrossSectionalCarry168` |
| Kaldıraç / Vol hedefi | `g_max = 2,0`, `sigma_target = 0,24` (yıllık %24) |
| İşlem bandı / dilim | `kappa_b = 4,0`, `exec_slice_frac = 1,0` |
| Stop / CPPI / Net cap | `sl_atr_mult = 10,0`, `cooldown_h = 24`, `cppi_dd_start = 0,08`, `cppi_dd_limit = 0,35`, `cppi_floor = 0,35`, `net_cap = 1,5` |
| Evren / Hesap / Maliyet | `top30_pit`, `10.000 USDT`, `taker_1x` (stres: `taker_2x`) |
| Bağımsız motor doğrulaması | `nautilus_trader==1.231.0`: `7.279` fill, PnL farkı **`%0,0076`** (`≤ %0,1`), komisyon farkı `0,00 USDT` |

## 2. Kilitli Kod ve Veri SHA-256 Hash'leri
Tam liste: `research/phase17/phase17_manifest.sha256`.
- `src/trade/config.py`: `8aa7a08ec64db1f1ae03e0d7df9ebf6389cd619266ec7b6675bf02901cb5927f`
- `src/trade/engine/backtest.py`: `1e61ee893f2e98e4901cd2fb0898f74083d71bad28dd380c8f2043bc6368d681`
- `src/trade/data/splits.py`: `988176cc7e672f33836b25cb2464f472610f6dc6c631a020fb03ec4d00d745b`
- `src/trade/data/panel.py`: `67b76c9cc83002df3bcb236a33925f7a31e96f53bc57924235bc86b7b43f21ab`
- `src/trade/signals/carry_ortho.py`: `dc8e13582cd079dbe48e070f798d42de67cc4ab6c9b796ac0d54c49e25f4d96c`
- `src/trade/signals/n4_btcspill.py`: `bbb113b20bae449f3ca5d8c417c4d0b203874ff5a056ec823e2bc1dc57efd903`
- `src/trade/risk/stops.py`: `ebaf186b7bb56588f8d02bacac611ed1b0517d01cfa29aa994f8710c6da44bac`
- `data/panel_v3/hourly_panel.parquet`: `5d8e50b0e28324436958f4696d20b30a4dbd8d87440dc6791ffd90d9c5e9d4b4`
- `research/phase17/phase17_preregistration.md`: `a3deb4a85e463edd234ac30001d1c98164556625436db9493b1fed14d24ec0b0`

## 3. İleride Kullanıcı Onaylarsa Çalıştırılacak Tek Komut
> **Uyarı:** `src/trade/data/splits.py` içinde `2025-01-01` ve sonrası **varsayılan olarak kilitlidir** ve Final verisi diskte/volume'da yoktur. Bu komut yalnızca kullanıcı mühür açma onayı verip `data/panel_v3_final/` panelini ayrı bir protokolle oluşturduktan sonra tek bir kez çalıştırılır:
```bash
# Önce tüm hash'leri doğrula (sıfır değişiklik şart)
shasum -a 256 -c research/phase17/phase17_manifest.sha256

# Tek aday, tek koşu (2025-01-02 00:00Z .. 2026-11-30 23:00Z, 1x maliyet + 2x stres)
# NOT: Final açma kodu varsayılan olarak kapalıdır; bu goal'de eklenmemiş / açılmamıştır.
```

## 4. Önceden Yazılmış Final Başarı Ölçütleri (~1,91 Yıl, Tek Örneklem)
| Ölçüt | Hedef | Not |
|---|---|---|
| Net Sharpe (`cost_mult=1,0`) | `≥ 1,00` | `0,0 – 1,0`: zayıf · `< 0,0`: başarısız |
| 2× maliyet stres net getiri | `> %0` | Maliyet dayanıklılığı |
| Likidasyon | `= 0` | Çapraz marjin MMR |
| Max DD | `≤ %30` | İdeal `< %20` |
| En çok kazandıran coin hariç getiri | `> %0` | Tek-coin bağımlılığı yok |
| İstatistiksel belirsizlik | **%90 GA ≈ ±1,2 Sharpe** | Yaklaşık 1,91 yıllık tek örneklemde gerçek Sharpe 1,5 olsa bile gözlenen değer kabaca `[0,3, 2,7]` aralığında düşebilir. |

## 5. Karşılaştırma Notu (Canlı Paper)
K1 v2 2× (`k1v2_adaptive_carry_2x`) kural gereği Final tek-aday paketine **girmemiştir**; ancak hem 2024 sınavında (`SR 1,692` vs `1,142`) hem de 2022–2024 birleşik testte (`SR 1,488` vs `1,327`, 2× maliyet `+%118` vs `+%61`) önde çıktığı için `com.trade.phase16.paper` altında **K1 2× ve K1 v2 2×'in yan yana canlı paper takibi** sürdürülecektir. Final açma kararı tamamen kullanıcıya aittir.
