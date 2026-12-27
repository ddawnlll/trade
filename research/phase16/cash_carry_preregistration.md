# Phase 16 Ön Kayıt — Funding Toplama (Cash-and-Carry: Spot Al + Perp Sat)

**Tarih:** 2026-12-27 · **Durum:** Koşudan önce SHA-256 ile kilitlenmiştir (`cash_carry_preregistration.sha256`). Eşikler sonradan gevşetilmez.

## 1. Hipotez
Sürekli vadeli (perp) fonlama oranı kalıcı olarak pozitifken spot bacağında uzun (+q) ve perp bacağında eşit miktarda kısa (-q) pozisyon tutarak fonlama gelirini toplamak, K1 2×'ten düşük korelasyonlu bağımsız bir getiri kaynağı sağlar. Spot açığa satılmaz; negatif fonlamada pozisyon yoktur.

## 2. Veri ve Mühür Kuralı
- **Mühürlü Final dilimi (2023-12-18 00:00 UTC – 2026-11-30 23:59 UTC)** hiçbir aşamada okunmaz.
- Spot 1s verisi (`data/cache/spot1h/{SYM}/{SYM}-1h-{YM}.zip`) okunurken `open_time_ms >= 2023-12-18T00:00:00Z` satırları okuyucuda derhal atılır ve `assert_unsealed()` ile doğrulanır. Tüm spot zip dosyalarının SHA-256 manifesti `spot_cache_manifest.sha256` dosyasına yazılır.
- **Evren:** İlgili ayın `top30_pit` üyesi olup spot karşılığı bulunan coinler. Eksik spot çiftleri raporlanır, sıfır getiriyle doldurulmaz.

## 3. Sinyal, Giriş/Çıkış ve Gecikmeli İşlem
- **Sinyal:** Yalnızca gerçekleşmiş `funding_per_h`'in nedensel 168 saatlik hareketli ortalaması (`f_roll168`, `min_valid = 56`).
- **Karar ve işlem zamanı:** Günlük 00:00 UTC barında karar verilir (`t`), işlem **bir sonraki saatlik barda (`t + 1`, 01:00 UTC)** gerçekleştirilir (gelecekten veri sızıntısı sıfır).
- **Giriş koşulu:** Beklenen fonlama `f_roll168 * (hold_days * 24) > m * c_rt_total` (baz 1× gidiş-dönüş toplam maliyetin `m` katı).
- **Çıkış koşulu:** `f_roll168 <= 0`, coin `top30_pit` evreninden/spot verisinden çıkarsa, delist/epoch sonu olursa, veya risk sınırı (perp likidasyon / günlük %25 kayıp kesici) aşılırsa.

## 4. Sermaye, Kaldıraç ve Maliyet Muhasebesi
- **Başlangıç sermayesi:** 10.000 USDT.
- **Sermaye kuralı:** Spot tutarı (`1.0 × N`) + perp teminatı (`0.5 × N`, perp bacağı en fazla 2× kaldıraçlı) = coin başına `1.5 × N` toplam sermaye.
- **Ağırlıklandırma:** Aktif `K` coin arasında eşit ağırlık, coin başına en fazla toplam sermayenin `%20`'si (`cap_i = min(equity / K, 0.20 * equity)`, `N_i = cap_i / 1.5`). Getiri toplam sermayeye bölünür.
- **Maliyet (maker varsayımı yok):**
  - Spot: 10 bp taker ücreti + 2 bp yarım spread = **12 bp/yön** × `cost_mult`.
  - Perp: 5 bp taker ücreti + panel `tier_half_spread_bps` + kayma (`tier_base_slip_bps + 0.05 * sigma_720`) × `cost_mult`.
  - Stres testi: `cost_mult = 2.0`.
- **Risk modeli:** Saatlik mark-to-market (spot + perp bacakları), perp intrabar `high` fiyatından çapraz marjin likidasyon kontrolü (`MMR`), baz açılması, fonlama yön değişimi ve delist zorunlu çıkışı.

## 5. Pretrain Izgarası ve Seçim Kapıları
- **Pretrain ızgarası (yalnızca 6 kol):** `hold_days ∈ {7, 14, 30}` × `m ∈ {1.0, 1.5}`.
- **Pretrain aday kapısı:**
  1. Tek başına net Sharpe ≥ 1,00 (`cost_mult = 1.0`)
  2. 2× maliyette net getiri > %0 (`cost_mult = 2.0`)
  3. Likidasyon sayısı = 0
  - Koşulları sağlayanlar arasından en yüksek Pretrain Sharpe'lı tek kol seçilir. Aday yoksa **KILL** ve Selection'a hiç bakılmaz.
- **Karışım oranı (yalnızca Pretrain'de seçilir):** Sermayenin `{%10, %20, %30}`'u funding stratejisine, kalanı `{%90, %80, %70}` K1 2×'e ayrılır (toplam sermaye ≤ %100). En yüksek Pretrain Sharpe'lı oran dondurulur.

## 6. Selection Tek Bakış Geçme Şartları (Tümü Zorunlu)
Seçilen tek kol ve tek karışım oranıyla Selection dilimine **en fazla bir kez** bakılır (`selection_ledger.md` kaydı zorunlu):
1. Tek başına net Sharpe ≥ 1,00 ve 2× maliyette net getiri > %0;
2. K1 2× ile günlük getiri korelasyonu < 0,30;
3. Karışımın Sharpe'ı > K1 2× Sharpe, Max DD'si < K1 2× Max DD ve P30 < %5;
4. 14 günlük bloklu eşleştirilmiş bootstrap (B=2000, sabit seed=20261227) ile Sharpe farkının %90 güven aralığı raporlanır; aralık sıfırı içeriyorsa sonuç "umut verici, kanıtlanmadı" olarak işaretlenir.
- Şartlardan herhangi biri tutmazsa **KILL**; yeni eşik veya varyant denenmez.
