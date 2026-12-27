# Phase 14 Pre-Registration — Tick Order-Flow Edge Keşfi (14A), Koşullu Tick Model (14B) & Looped ~10M Transformer + RL

**Status:** LOCKED before any Phase 14 download-compute, training or Selection evaluation executes · **Lock date (UTC):** 2026-12-26
**Literature basis:** `research/phase13/arxiv_literature_review.md` §§B–D (Cont-Kukanov-Stoikov arXiv:1011.6402; Gould-Bonart 1512.03492; Su et al. 2112.02947; Cont-Cucuringu-Zhang 2112.13213; He et al. 2212.06888; Dehghani et al. 1807.03819; Giannou et al. 2301.13196; Yang et al. 2311.12424; Huang et al. 1603.09382; Hoffmann et al. 2203.15556; Schulman et al. 1707.06347; Shao et al. 2402.03300).
**Venue:** Modal **L40S**, goal'un toplam ~$50 tavanı Phase 13+14+Looped ortak; koşu öncesi süre/maliyet tahmini loglanır, tavan aşımı tahmininde durulur.

## 1. Faz 14A — Tick event-study (locked örneklem)
- **Veri:** Binance Vision `data/futures/um/monthly/{aggTrades,bookTicker}/` — örneklem ayları **2021-05, 2021-11, 2023-03, 2023-10** (yüksek-funding boğa, SVB volatilitesi, ETF rallisi başlangıcı). Semboller: ilgili ayda `top30_pit` üyesi olan USDT-M perpetual'lar (panel manifestinden; yoksa Phase 0 feasibility dondurulmuş listesi — seçim koşu manifestine yazılır).
- **Kapsama denetimi:** her (sembol, ay, stream) için HTTP durumu ve satır sayısı loglanır; eksik dosya impute edilmez, coverage tablosu rapora girer. URL deseni 404 verirse desen goal'un "blocked" kuralıyla durma nedenidir (tahmin yürütülmez).
- **Mühür:** hiçbir dosya `>= 2023-12-18` içermez; örneklem ayları bu sınırın çok gerisindedir. `assert_unsealed` eşdeğeri tarih guard'ı downloader'da assert edilir.
- **1dk bar inşası (causal):** aggTrades'ten işaretli hacim (`is_buyer_maker=False` → taker buy), trade sayısı, VWAP, ilk/son işlem zamanı; bookTicker'dan dakika-sonu mid, spread_bps, queue imbalance `(bidQty−askQty)/(bidQty+askQty)`.
- **Hipotezler (literatür memosu B/C bölümleri):**
  - H14-1 OFI persistence: `ofi_1m=(buy−sell)/(buy+sell)` (ve 15dk agregatı).
  - H14-2 queue imbalance (dk-sonu).
  - H14-3 Kyle λ proxy: `Δmid / (|signed_vol| + ε)` regülarize, mutlak şok büyüklüğü.
  - H14-4 cross-impact: BTC `ofi_1m` → altcoin forward return.
  - H14-5 funding-settlement zamanlaması: settlement barına uzaklık × premium/funding lokal seviyesi.
  - H14-6 burst exhaustion: hacim z (trailing 7 gün, aynı saat) + taker ekstermi sonrası koşullu getiri.
- **Ölçüm:** her hipotez × ufuk `{5dk, 15dk, 1sa, 4sa, 24sa}` için Spearman IC (pooled), gün-blok bootstrap CI (1000 tekrar, seed 20261231), ve **yönlü maliyet-sonrası PnL**: `sign(feature_tercile) × forward_ret − 2×(fee %0,05 + half_spread_bps)` (bps). Maker varsayımı YOK.
- **ADVANCE kapısı:** en az bir hipotezde, ≥1 ufkunda maliyet-sonrası IC > 0 **ve** bootstrap CI sıfırı dışarıda **ve** (panel feature'larıyla korelasyon ölçümü için) günlük agregat korelasyonu E6/C3 saatlik getirileriyle < 0,60. Aksi hâlde ilgili hipotez **KILL**; hiçbiri geçemezse 14B koşulmaz, tüm-dönem indirme için kullanıcı onayı istenir (goal blocked kuralı).

## 2. Faz 14B — Koşullu tick model (yalnızca ADVANCE varsa)
- Girdi: 14A'da ADVANCE eden feature'ların 1dk barları; hedef: ufukta maliyet-sonrası işaretli getiri (sınıflama) — triple-barrier etiketleri (Phase 13 ile aynı şema).
- Model: önce küçük model (HistGBM veya 2-katman MLP); kronolojik split (ilk 2 örneklem ayı train, 3. ay purge/val, 4. ay test) — aylar arası leakage yok.
- Değerlendirme: örneklem-dışı aylarda maliyet-sonrası net bps/trade ve win rate. Selection tam-dönem backtest'i **yalnızca** tüm Selection penceresi için tick indirme onayı verilirse yapılır (ayrı blocked/onay adımı); onsuz traded satır üretilmez.

## 3. Looped ~10M Transformer + RL (kullanıcı talebi; locked tasarım)
- **Mimari:** `LoopedCrossAssetTradingTransformer` — input `Linear(16, d_model)`; weight-shared **temporal block** (3 unique `TransformerEncoderLayer`, norm_first, GELU) ve **cross block** (2 unique layer) recurrent loop `R=3` kez uygulanır (effective temporal depth 9, cross depth 6); genişletilmiş `d_model=384, d_ff=1536` (nihai unique parametre sayısı kodda assert ile **9M–11M** aralığına kilitlenir, tam sayı koşu logunda). Sinüzoidal PE, causal mask, coin-ID embedding YOK, cross-asset `src_key_padding_mask` korunur. Girdi: günlük 16 feature (house_features), L=64 gün — tick feature'ları **kullanılmaz** (örneklem aylarıyla tam-dönem feature üretilemez; bkz. 14B).
- **Pretrain kalite teknikleri (zorunlu paket):** çok-hedefli Huber pretrain {1,3,7,14}g vol-normalized getiri (M9 ile aynı target'lar, purge-guard'lı) + auxiliary volatility/funding başlıkları; contiguous chunk sampling (16g + recent 60g replay), EMA (decay 0,999), warmup %5 + cosine LR, grad-clip 1,0, dropout 0,25 + stochastic loop-drop (p=0,1, loop başına), AdamW weight-decay internal-val'den {1e-2, 3e-2} ızgarasında (val'de seçilir, Selection'da asla), erken durdurma patience=6, **3 seed bagging** (20261221/22/23, sinyal ortalaması).
- **Pretrain kapısı (RL öncesi zorunlu):** internal Val Huber **< 0,362** (M9/M10 best ≈0,362–0,365, measured) **ve** train/val gap oranı M9'daki ~2,7×'in altında raporlanır (gap küçülmezse kalite iddiası düşer). Kapı geçilemezse aşama burada biter: **RL koşulmaz**, dürüst negatif kayıt.
- **SFT directa:** zero-init residual head ile M8 anchor'ı üzerine VolNorm L_log (step-0 paritesi Δ=0 assert). Kapı: SFT internal-val L_log ≤ −0,00080 (M10 ft best −0,00083..−0,00086 bandı, measured).
- **RL (koşullu):** PPO clipped (clip 0,20, γ=0,99, GAE λ=0,95, β_KL=0,05 frozen SFT ref'e, lr 5e-5, iter ≤12 — Modal bütçesi için; M10 ile aynı env ailesi, `risk_mult ∈ [0,50,1,50]`, actor logstd init −1,6). GRPO yalnızca PPO teknik olarak koşulamazsa (gerekçe loglanır). İter bazında val_score/Loss/KL raporlanır; best-iter seçimi internal val ile.
- **Hedef kapısı:** Selection OOS ≥+%10,0/ay bileşik + P30<%5 + taker_2x>0 + ex-SOL>0 + ex-2023-03>0 + −%30 şokta RUIN yok. Tutamazsa mesafe (%pp + log-growth katı) ve elendiği kapı raporlanır.

## 4. Varyant bütçesi (goal toplamı ≤20 traded satır)
| Blok | Traded satırlar | Adet |
|---|---|---:|
| Phase 13 meta | logreg/hgb × {1×,2×} | 4 |
| Phase 14B tick model | küçük model × {1×,2×} (koşullu) | 2 |
| Looped-10M SFT | {1×,2×} | 2 |
| Looped-10M RL | {1×,2×} (koşullu) | 2 |
| **Toplam maksimum** | | **10** |
14A hipotezleri traded varyant değildir; 6 hipotez + ufukları keşif ölçümü olarak ifşa edilir, ledger notuna girer.

## 5. Ortak kurallar
- Canonical split'ler değişmez; scaler/feature fit yalnızca geçmişte; `LIVE_ORDERS_DISABLED=True`; OI feature yok; maliyetler engine gerçeği (fee+spread+slip+funding).
- Modal koşuları: her koşu öncesi tahmin logu, sonrası kart/süre/maliyet kaydı; toplam ~$50 tavanı aşım tahmininde **dur ve sor**.
- Çıktılar: `research/phase14/run_phase14_eventstudy.py`, `run_phase14_looped.py`, Modal app dosyaları, sonuç JSON'ları, `phase14_report.md`, `verify_phase14.py`, `red_team_review.md`.
