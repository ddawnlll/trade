# Phase 13 Pre-Registration — Trade-Episode Meta-Labeling (`phase13_meta`)

**Status:** LOCKED before any Phase 13 training or Selection evaluation executes · **Lock date (UTC):** 2026-12-26
**Literature basis:** `research/phase13/arxiv_literature_review.md` (meta-labeling / triple-barrier, López de Prado 2018; Bieganowski & Ślepaczuk arXiv:2411.12753)
**Venue:** Modal (L40S for any GPU step; episode/meta training is CPU-scale and runs inside the Modal app for provenance). Toplam Modal tavanı ~$50 (Phase 13+14+Looped ortak).

## 1. Thesis
Phase 10 forenziği kaybı episode seviyesinde ölçtü: signal-flip whipsaw (pretrain E6'da −$815, WR %22,2), zayıf-sinyal churn'ü (`|s|<0,20`, maliyet −$571), long funding bleed. Birincil sinyal (K1 = C3 + geniş stop + CPPI, Phase 12) sabit tutulur; ikincil meta-model her coin-episode için **maliyet sonrası net pozitif olma olasılığını** öğrenir ve yalnızca kapıdan geçen episode'lar trade edilir (abstention). Yön değiştirme YOK; meta-model sadece 0/1 kapısıdır.

## 2. Splits & seal (canonical, değişmez)
- Pre-training `2021-01-01..2022-10-09 22:00Z` (son geçerli h=24): anchor episode üretimi + meta-model eğitimi.
- Internal split (episode bazında, kronolojik): Train = ilk %80 episode, Purge = 3 gün, Val = kalan %20. Hiçbir episode iki tarafa da giremez; aynı coin+aynı gün episode'ları aynı tarafta gruplanır.
- Selection `2022-10-12..2023-12-16 22:00Z`: **tek seferlik** kör değerlendirme (yalnızca pretrain ekranamını geçen meta-model).
- Final `>= 2023-12-18 00:00:00Z`: **SEALED** — `assert_unsealed()` her loader'da; panel/parquet yalnızca unsealed aralıkta üretilir.
- Panel: mevcut `research/phase2/build_unsealed_dataset.py` hattı (Binance Vision futures um klines 1h/5m/1m örneklem, fundingRate, mark/premium klines) Modal volume/cache içinde; çıktı `data/unsealed_panel/hourly_panel.parquet` manifesti ile doğrulanır. OI feature'ı **yok**. `LIVE_ORDERS_DISABLED=True`.

## 3. Episode dataset (locked tanım)
- Anchor: `k1_c3_house_static` 1× (`$10,000 top30_pit`, `taker_1x`), Pre-train slice, `record_fills=True`.
- Episode = aynı coin'de sıfır→pozisyona girişten sıfıra kapanışa kadar fill zinciri. Her episode için:
  - Etiketler: `win = net_pnl_usd > 0` (birincil), `net_r = net_pnl_usd / entry_notional_usd` (ikincil, clip [−1, 1]).
  - Ayrışım: gross price PnL, funding PnL, fee+spread+slip maliyeti (engine fill event'lerinden; ayrışım yoksa net olduğu loglanır).
  - Giriş feature'ları (hepsi causal, giriş barında):
    `s_base, abs_s, flip_flag (önceki episode'la işaret değişimi), episodes_same_coin_last20_net_mean (yalnızca kapanmış önceki episode'lar), funding_per_h, premium_close, sigma_720, core daily features (s_E6, s_BTC_E6, s_ofi_z, s_prem_slope, s_crowd_damp, s_vol_regime — build_daily_features_12'den o gün 00:00Z değeri), tier_half_spread_bps (panelde varsa), hour_of_day`.
  - Eksik feature: train medyanıyla doldurma (val/test aynı medyan); feature listesi koşu öncesi kilitlidir, seçim sonrası ekleme yok.

## 4. Modeller, loss ve kapı (locked)
- **M13_logreg:** sklearn `LogisticRegression(max_iter=1000, C=1.0)` standardize edilmiş feature'lar üzerinde. Loss: log-loss (raporlanır).
- **M13_hgb:** sklearn `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False)`. Loss: log-loss.
- Kapı eşiği: internal Val'de, ızgara `{0,40; 0,50; 0,60}` üzerinden **kapılı episode net PnL toplamını maksimize eden** tek eşik; tie-break en yüksek eşik. Seçim sonrası eşik ayarı YOK.
- Kapılı sinyal: `s_gated = s_K1 × 1{p_win > thr}` — büyüklük unchanged, yön unchanged.
- Raporlanan kayıplar: meta log-loss/Brier/AUC (train/val), val Spearman(tahmin, net_r).

## 5. Değerlendirme ve kill kriterleri
1. **Pretrain ekranı (Selection'a bakmadan önce):** Kapılı K1, Pre-train slice'da K1 anchor'ına karşı paralı (paired) net LogG iyileştirmesi vermezse **KILL** (Selection koşulmaz).
2. **Dejenerasyon:** Kapı episode'ların <%10'unu veya >%95'ini açarsa **KILL** (H3 dersi).
3. **Selection (tek sefer):** `$10,000 top30_pit, taker_1x`, lev `{1×, 2×}` (2× anchor K1 lev2x). Metrikler: net PnL, MoComp, SR, DD, P30, paired diff vs K1, ex-SOL / ex-2023-03 LogG, taker_2x.
4. **Hedef kapısı (goal sözleşmesi):** ≥+%10,0/ay bileşik + P30<%5 + taker_2x>0 + ex-SOL>0 + ex-2023-03>0 + −%30 şokta RUIN yok. Tutmazsa dürüst mesafe raporlanır; kapı gevşetilmez.

## 6. Varyant bütçesi (Phase 13 payı: 4 traded satır)
`M13_logreg_1x, M13_logreg_2x, M13_hgb_1x, M13_hgb_2x` (=4). Anchor K1 satırları yeniden üretilir ama yeni varyant sayılmaz. Toplam goal bütçesi ≤20 traded satır (Phase 14 + Looped ile birlikte).

## 7. Çıktılar
`research/phase13/run_phase13_meta.py`, Modal app (`research/phase13/modal_app.py`), `phase13_results.json`, `phase13_report.md`, `verify_phase13.py` + `verification_report.md`, `red_team_review.md`. Her sayı `measured` etiketiyle JSON'a izlenebilir.
