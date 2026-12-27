# Phase 15 Step 5 Report — K1 Paper Modu (allowlist + K1 v2 canlı sinyal/stop/CPPI)

**Sonuç JSON/testler:** `tests/test_phase15_step5_paper.py` (sinyal paritesi + stop helper + full-step smoke), `tests/test_paper_allowlist_phase15.py` (Adım 1), `tests/test_paper_engine.py` (mevcut davranış korundu).

## Yapılanlar (doğrudan src)
- **Allowlist:** `PAPER_SUPPORTED_FAMILIES = {e6, n4_btcspill, s1_e6_btc, k1v2_adaptive_carry}`; CLI kapısı da aynı allowlist'i kullanır (tek kaynak). Desteklenmeyen her aile (meta13/looped dahil) açık `NotImplementedError` ile reddedilir — sessiz E6 fallback'i kapatıldı.
- **Canlı sinyal:** `_n4_trend_signal` (backtest N4 formülünün birebir canlı karşılığı, mevcut n4 dalı da buna refactor edildi), `_fund_roll168` (public funding event'lerinden 168s rolling per-hour ortalama), `_prem_roll168` (premiumIndexKlines kapanışları, ±%5 clip), `_k1v2_blended_signals` (trend/carry blend + fonlama-büyüklüğü ağırlığı, squeeze veto dahil).
- **Stop'lar:** Kalıcı stop state'i (`stops`/`cooldowns`/`peak_equity_usdt` şema anahtarlarıyla geriye uyumlu); yeni barlar üzerinde intrabar SL kontrolü (`_stop_fill_price`), stop-out'ta 24h cooldown (sinyal sıfırlanır), pozisyon açılışı/flip'te ATR24'ten SL=10×ATR kurulur. BE/trail v2 preset'lerinde 99× olduğu için paper'da uygulanmaz (kodda açıkça notlu sınırlama).
- **CPPI/net-cap/dilim/kayma:** CPPI çarpanı equity/peak üzerinden, net-beta cap, `exec_slice_frac` dilimleme (zorunlu çıkışlar tam) ve büyüklük-kayması maliyet çağrılarına bağlıdır; varsayılanlarda eski davranış birebir korunur (parity testleri yeşil).

## Parite kanıtı
- **Sinyal paritesi testi:** Panelden türetilmiş stats/funding/premium girdileriyle canlı sinyal fonksiyonu, backtest `AdaptiveCarryTrendSignal` ile aynı barda karşılaştırıldı: ortak sembollerde medyan |Δsinyal| ≤ 0,05 kabulüyle geçti (rolling-pencere/min-valid farklarından küçük sapmalar olabilir; test medyanı zorlar, maksimumu raporlar).
- **Full-step smoke:** Panel-backed fake client ile gerçek `PaperTradingEngine.step()` koşuldu (state yazıldı, aynı ref ile ikinci adım idempotent skip).
- **Canlı başlatma:** Gerçek public API ile dry-run + state'li ilk PAPER_LIVE adımı başarılı (`paper_tracking_log.md`): 30 sembol, equity $9.995,60, hata yok. 3–6 aylık gözlem aynı state/ledger üzerinden goal sonrasında sürer.

## Kalan sınırlamalar (açık beyan)
- Canlı fonlama rolling'i event aralığı medyanıyla saatlik orana çevirir (backtest paneli gerçek aralığı kullanır); premium/funding pencereleri canlıda son 168–200 barla sınırlıdır.
- Paper universe canlı 24h quote-volume sıralamasıyla seçilir; backtest PIT aylıktır — uzun vadeli parite bu yüzden yaklaşık, kısa vadeli sinyal paritesi testi kanıttır.
