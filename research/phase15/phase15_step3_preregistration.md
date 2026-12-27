# Phase 15 Step 3 Pre-Registration — Band Genişletme, Parçalı Rebalance, Emir-Büyüklüğü Kayması

**Status:** LOCKED before any Step-3 run · **Lock date (UTC):** 2026-12-27
**Taban konfigürasyon:** Step 2 seçimi — 2×, CPPI kapalı (C_off: dd_start=0, dd_limit=0,99, floor=1,0), net_cap=1,5, K1 stopları (SL=10×ATR, cooldown 24h). Pretrain P30 %3,36 / Selection %1,07.

## Kilitli varyantlar (Pretrain ekranı, hepsi 2× taban)
- **V0** baz: kappa_b=4, exec_slice_frac=1,0, size_slip_coef=0 (Step 2 C_off_2x ile birebir)
- **V1** bant: kappa_b=12 (buffer mult ≈0,21 → ~0,40 tavanına; sizing clip'i 0,40'ta doyuma dikkat notu)
- **V2** bant+parça: kappa_b=12, exec_slice_frac=0,5 (zorunlu çıkışlar — hedef 0 veya işaret flip — tam uygulanır; aynı-yön ayarlar günde %50)
- **V3** bant+parça+kayma: V2 + size_slip_coef=1,0 (ref $100.000; slip_bps *= (1+coef·√(notional/ref)))

## Seçim kuralı (Selection'a bakmadan önce)
Pretrain'de V1–V3'ten, **P30<%5 koşuluyla ve maliyet payı (fees+spread+slip)/price_pnl < V0 maliyet payı olanlar arasından ann_log_growth'u maksimize eden** seçilir; hiçbiri koşulu sağlamazsa V0 kalır (açıklanarak). Seçilen konfigürasyon Selection'da **bir kez** (1 traded satır) + taker_2x maliyet stresi senaryosu (seçilen ve V0 için) koşulur.

## Bitti kriteri (Adım 3)
Seçilen konfigürasyonda Selection maliyet payı < V0 Selection maliyet payı **ve** taker_2x stresinde aylık getiri > 0.

## Varyant bütçesi
Selection traded satırları: bu adımda en fazla 1 (seçilen). Goal toplamı ≤8 korunur (Step 2'de 3 kullanıldı).
