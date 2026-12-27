# Phase 14 Report — Tick Event-Study (14A) & Koşullu Tick Model (14B)

**Verdict: 14A — tüm hipotezler KILL (maliyet kapısı). 14B — koşulsuz KILL (ADVANCE yok, model eğitilmedi).**
**Prereg:** `phase14_preregistration.md` + **Amendment 1** (veri erişilebilirliği: bookTicker aylık 2021/2023-03'te yok; aggTrades aylıklar 30MB–1,4GB/dosya → 1m klines taker akışı + bookTicker günlük alt-test). **Literatür:** `research/phase13/arxiv_literature_review.md` §§B–C.

## Kapsama
- 1m klines: 4 ay (2021-05, 2021-11, 2023-03, 2023-10) × top30_pit = **120/120 dosya** (eksik yok).
- bookTicker günlük alt-test: 2023-10-16/17/18 × {BTC, ETH, SOL} = 9 sembol-gün.
- IC: pooled Spearman, ufuklar {5dk, 15dk, 1sa, 4sa, 24sa}, gün-blok bootstrap CI (B=200, alt-örneklemeli). Maliyet: roundtrip 10bps fee + giriş/çıkış half-spread (panel tier proxy).

## Sonuçlar (IC / tercile net bps)
| Hipotez | 5dk | 15dk | 1sa | 4sa | 24sa | Karar |
|---|---|---|---|---|---|---|
| H1 OFI-15dk | −0,026 (−13,4) | −0,029 (−14,2) | −0,016 (−14,0) | +0,000 (−11,2) | +0,011 (−2,1) | **KILL** (kısa ufukta anlamlı negatif IC: 1dk taker akışı contemporaneous etki sonrası tersine dönüyor) |
| H1 OFI-1dk | −0,016 (−13,3) | −0,014 (−13,4) | −0,009 (−13,6) | +0,001 (−12,7) | +0,003 (−10,8) | **KILL** |
| H3 Kyle exhaustion | +0,025 (−12,7) | +0,034 (−11,9) | +0,020 (−11,6) | +0,009 (−12,1) | +0,003 (−15,3) | **KILL** (IC pozitif/ anlamlı ama brüt edge ≈ maliyetin altında) |
| H4 BTC cross-impact | −0,019 (−13,2) | −0,029 (−15,1) | −0,018 (−15,7) | −0,009 (−14,3) | +0,004 (−9,0) | **KILL** (negatif kısa-ufuk IC) |
| H5 Funding dislocation | −0,016 (−13,0) | −0,018 (−13,1) | −0,016 (−13,5) | −0,011 (−14,7) | −0,010 (−36,0) | **KILL** |
| H6 Burst exhaustion | +0,020 (−13,0) | +0,025 (−13,1) | +0,017 (−13,2) | +0,008 (−15,4) | +0,006 (−37,3) | **KILL** (IC+, net−) |
| H2 Queue imbalance (alt-test) | +0,036 (−10,0) | +0,032 (−10,4) | +0,025 (−9,6) | — | — | **KILL** (IC anlamlı pozitif fakat taker maliyet ≈ brüt edge) |

Parantezler tercile yönlü net bps (maliyet sonrası). Brüt edge (net + ~12bps maliyet) her hipotezde ≈ 0–2 bps/trade mertebesinde.

## Yorum
1. **Mikroyapı edge'i var ama taker maliyetinin altında.** Kyle/burst/queue IC'leri kısa ufuklarda istatistiksel olarak anlamlı pozitif; fakat 5–60dk ufukta roundtrip maliyet (~12bps) brüt kazancı aşıyor. Bu, literatürdeki (Gould-Bonart, Cont et al.) kısa-horizon etkilerin bizim execution'ımızda (taker, 5bp/side + spread) para etmediğini doğrular. Maker varsayımı yasak olduğu için bu kapı maker ile aşılamaz.
2. **OFI işareti 1dk agregasyonda ters.** Taker akışı contemporaneous fiyat hareketini zaten içerdiğinden (close etkisi), ileri getiri ortalamaya dönüyor. Bu, saatlik OFI feature'ımızın (Phase 13'te işe yaramayanlardan) neden zayıf olduğunu da açıklar nitelikte.
3. **24sa ufukta hiçbir şey kalmıyor** (IC ≈ 0, CI sıfırı içeriyor) → tick feature'ların günlük modele taşınması da kapıdan geçemezdi.
4. Phase 14B küçük modeli bu yüzden **koşulmadı** (ön-kayıt: ADVANCE yoksa model yok). Sinyal PNG'leri/projeksiyonları üretilmedi, traded satır sayısı 0.

## %10/ay hedefi mesafesi
Değişmedi (anchor Selection: 1× +%1,99/ay, 2× +%3,80/ay). Tick kolu, günlük çekirdeğe eklenecek ortogonal bilgi **üretmedi** — bilgi değeri: bu caddede (taker maliyetle) +%10/ay'a giden yol olmadığı ölçüldü.

## Looped ~10M Transformer + RL (prereg Bölüm 3) — Modal L40S koşuları

**Mimari (src):** `src/trade/signals/looped_transformer.py` — weight-shared temporal (3 unique × 3 loop) + cross (2 unique × 2 loop) stack'ler, d=384, d_ff=1664. Unique parametre: MH **9.376.390**, RL **9.425.796** (kodda assert, Modal'da doğrulandı).

**Pretrain kalite kapısı: GEÇTİ (3/3 seed).** Val Huber: 0,3437 / 0,3492 / 0,3429 (ort. 0,3453) — M9/M10 bandına (0,3619–0,3655) göre **−%4,6 göreli iyileşme**, best epoch 18–25 (M9'da epoch 1–2). EMA + warmup/cosine + loop-drop + aux hedefler farkı yarattı.

**SFT kapısı: GEÇTİ (3/3).** E6 anchor üzerinde VolNorm L_log val: −0,000933 / −0,000914 / −0,000831 (eşik ≤ −0,00080), step-0 paritesi Δ=0. *Sapma:* M8 checkpoint artefaktı repoda bulunmadığından anchor E6 alındı (prereg M8 diyordu).

**RL (PPO): kazanç ≈ 0.** Best-iter val: seed1 −0,0009330 (iter0 −0,0009329), seed2 iter0/seçilmedi, seed3 −0,000847 (iter0 −0,000831). KL küçük, risk_mult neredeyse oynamadı (ort. 1,001).

**Selection OOS backtest ($10k top30_pit, taker_1x, rebuilt panel):**

| Varyant | Net PnL | %/ay | Sharpe | MaxDD | P30 | ex-2023-03 LogG | K1'e göre |
|---|---:|---:|---:|---:|---:|---:|---:|
| K1 1× (anchor) | +$3,214.54 | +%1,99 | 1,81 | %8,8 | 0,000 | +0,249 | — |
| K1 2× (anchor) | +$6,967.85 | +%3,80 | 1,82 | %15,7 | 0,008 | +0,472 | — |
| Looped SFT 1× | +$2,296.52 | +%1,47 | 1,31 | %9,1 | 0,000 | +0,224 | **−%26 göreli (−0,52pp)** |
| Looped SFT 2× | +$5,089.27 | +%2,95 | 1,38 | %17,7 | 0,076 | +0,448 | −%22 göreli |
| Looped RL 1× | +$2,264.84 | +%1,45 | 1,30 | %9,2 | 0,001 | +0,223 | −%27 göreli |
| Looped RL 2× | +$4,957.29 | +%2,88 | 1,35 | %17,9 | 0,081 | +0,442 | −%24 göreli |

**Yorum:** Pretrain Huber iyileşmesi Selection portföy büyümesine **taşınmadı** — getiri-tahmini hedefi ile maliyet-sonrası log-growth hedefi ayrışıyor; kapasite/loop pretrain'i düzeltip edge'i düzeltmedi. RL, SFT üzerine hiçbir şey eklemedi (Phase 9/12 bulgularıyla tutarlı). +%10/ay güvenli kapı hiçbir varyantta geçmedi (en yakın güvenli hâlâ K1 2× +%3,80/ay).

**Modal harcaması:** toplam GPU süresi ~15 dk (pretrain 3×~165s + SFT 3×~70s + RL 3×~45s + smoke/src-check) + bir crash-loop olayı (dakikalar mertebesi). L40S saatlik ücreti varsayımıyla (`assumed` ~$1/saat) **<$2** — $50 tavanının çok altında. Kesin fatura workspace dashboard'unda.

## Sonraki adım
Bu hatta (bigger/looped/RL) +%10/ay'a giden kanıt yok. Kalan tek ön-kayıtsız kol: mühürlü Final dilimde **tek seferlik** dondurulmuş C3/K1 testi (sahip kararı) veya yeni ortogonal veri (örn. kitapta olmayan mikro-yapı). İkisi de bu goal'un dışında.

---

## Denetçi düzeltme eki (bağımsız denetim itirazlarına cevaben, 2026-12-26)

### RL iter geçmişleri (Modal loglarından birebir; tam diziler `modal_run_logs.json` + `looped_training_results.json:rl_histories_from_modal_logs`)
| Seed | iter1 loss / KL / val | iter12 loss / KL / val | Best iter (val L_log) | iter0 val |
|---|---|---|---|---|
| 20261221 | −0,00454 / 0,00613 / −0,000872 | +0,00227 / 0,02416 / −0,000933 | 12 (−0,0009330) | −0,0009329 |
| 20261222 | −0,01886 / 0,01400 / −0,000861 | +0,00740 / 0,13974 / −0,000882 | 0 (−0,0009135) | −0,0009135 |
| 20261223 | +0,00751 / 0,00208 / −0,000797 | +0,00316 / 0,00023 / −0,000831 | 6 (−0,0008471) | −0,0008310 |

PPO kazancı üç seedde de ≈0 (seed21 Δ=−1,4e−7, seed22 Δ=0 — iter0 seçildi, seed23 Δ=−1,6e−5).

### Pretrain train/val gap oranları (val Huber ÷ train combined; train = MH Huber + 0,25·aux terimi, val = MH-only EMA)
| Seed | @best epoch | Final |
|---|---|---|
| 20261221 | 0,3437/0,3427 = **1,003** | 0,3457/0,3164 = **1,093** |
| 20261222 | 0,3492/0,3023 = **1,155** | 1,155 (best=final ep25) |
| 20261223 | 0,3429/0,3195 = **1,073** | 0,3464/0,3017 = **1,148** |

M9'daki ~2,7× gap'in aksine gap küçük; buna rağmen Selection geride kaldı (bkz. red-team addendum: pretrain hedefi ≠ portföy hedefi).

### ex-SOL + −%30 şok bileşenleri (Phase 12 yöntemiyle; `run_phase14_looped_extras.py`)
| Varyant | ex-SOL ann LogG | Likidasyon | Correlated −30% | Adversarial −30% | Gate v2 |
|---|---:|---:|---|---|---|
| K1 1× | +0,2069 | 0 | OK | OK | FAIL (aylık <%10) |
| K1 2× | +0,3831 | 0 | OK | OK | FAIL (aylık <%10) |
| Looped SFT 1× | +0,1711 | 0 | OK | OK | FAIL |
| Looped SFT 2× | +0,3357 | 0 | OK | OK | FAIL (P30 %7,6 + aylık) |
| Looped RL 1× | +0,1684 | 0 | OK | OK | FAIL |
| Looped RL 2× | +0,3288 | 0 | OK | OK | FAIL (P30 %8,1 + aylık) |

Bağlayıcı kısıt aylık getiri ve (2× looped'da) P30; ex-SOL/şok/liquidation bileşenlerinin hiçbiri ek kayıp vermiyor.

### Weight-decay ızgarası (ek koşu)
Seed20261221, wd=0,01: best val Huber **0,34404** (ep17) vs wd=0,03: **0,34368** (ep18) — fark +0,00036, pratikte aynı; seçim (0,03) geriye dönük doğrulandı. Not: bu koşu Modal Volume'daki seed20261221 pretrain checkpoint'inin üzerine yazdı; `signals_phase14.npz` önceden indirildiği için sonuçlar etkilenmedi.

### aggTrades günlük alt-testi (Amendment-1 sapmasına kısmi kapatma)
2023-10-16/17/18 × {BTC,ETH,SOL} daily aggTrades (tick-seviyesi):
| Feature | 5dk IC | 15dk IC | 60dk IC | Tercile net (bps) | Karar |
|---|---|---|---|---|---|
| tick OFI | −0,010 | −0,008 | −0,030 | −10,7…−12,2 | KILL |
| large-trade imbalance (p99) | −0,005 | −0,008 | −0,028 | −10,8…−12,3 | KILL |
| large-share×sign | −0,003 | −0,005 | −0,028 | −10,5…−12,8 | KILL |

Trade-büyüklük dağılımı feature'ları da taker maliyetin altında kaldı; 1m vekilinin kaybı sonucu değiştirmedi (pencere dar, iddiası sınırlı).

### Ledger sayımı (Phase 13–14 gerçekleşen)
| Blok | Traded satır | Ekran/ölçüm (traded değil) |
|---|---:|---:|
| Phase 13 meta | 0 (kill, Selection yok) | 2 konfig pretrain val'de elendi |
| Phase 14A tick | 0 | 6 hipotez + H2 alt-test + 3 aggTrades feature |
| Looped SFT/RL | **4** (1×/2×) | — |

Phase 12 sonu `K_nominal=858` → **Phase 14 sonu 862** (traded). Ana `trials.parquet` bu checkout'ta mevcut olmadığından (veri gitignore'lu), 6 satırlık appendix fiilen oluşturuldu: `research/phase14/trials_phase13_14_appendix.parquet` (P13-8776/8777 killed_at_val + P14-8778..8781 evaluated_gate_fail, TRIALS_COLUMNS şemasında). Ana ledger'a merge, dosyanın mevcut olduğu makinede append ile yapılacaktır.

### Modal faturası (gerçek, tahmin değil)
`modal billing rates`: L40S **$1,99/saat** (measured). `modal billing report --for today` (2026-12-26): 13 trade app'inin L40S+CPU+Memory satırları toplamı **≈ $0,48 metered**; crash-loop app `ap-cGhqub0tdkBNX28WTtxwnv` maliyeti **$0,00** (0E−8 satırı). Workspace özeti: billed cost **$0,00** (kredi/ücretsiz katman mahsupları sonrası). Önceki "~$2 tahmini" ifadesi bu ölçümle değiştirildi.
