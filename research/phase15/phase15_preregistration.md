# Phase 15 Pre-Registration — K1 v2 (Adım 2: kaldıraca göre CPPI freni)

**Status:** LOCKED before any Step-2 Selection evaluation executes · **Lock date (UTC):** 2026-12-27
**Bağlam:** Kullanıcı teşhisi — CPPI freni her kaldıraçta %8 düşüşte başlıyor; 5×'te Selection günlerinin %78'inde devrede, gerçekleşen vol hedefin (60) %74-90'ı bandında kalıyor, Sharpe 1,82→1,48. Pretrain'de aynı bozulma yok (Sharpe 1,72).

## Kilitli tasarım (Adım 2)
Sinyal K1 ile aynı (`k1_c3_house_static` family: C3 + SL10×ATR + net-cap). Yalnızca StopConfig CPPI parametreleri değişir:
- Lev kademeleri: **2× (σ=0,24), 2,5× (σ=0,30), 3× (σ=0,36)**; net_cap=1,5 (üçünde de).
- **A (sabit, mevcut K1):** dd_start=0,08, dd_limit=0,35, floor=0,35.
- **B (vola ölçekli):** dd_start=0,08×lev, dd_limit=min(0,35×lev, 0,95), floor=0,35.
- **C (fren kapalı):** dd_start=0,0, dd_limit=0,99, floor=1,0.
Diğer StopConfig alanları K1 ile aynı (sl_atr_mult=10, breakeven/trail=99, cooldown=24).

## Seçim kuralı (Selection'a bakmadan önce kilitli)
9 konfigürasyonun tamamı önce **Pretrain**'de koşulur. Her kaldıraçta seçilen kol: Pretrain P30<0,05 koşuluyla **ann_log_growth'u maksimize eden** kol; hiçbiri koşulu sağlamazsa en düşük P30'lu kol (açıklanarak). Seçilen 3 konfigürasyon **bir kez** Selection'da koşulur; sonuç sonrası fren varyantı araması YOKTUR (başarısızsa raporlanır, Adım 3/4'e geçilir — onlar fren parametresinden bağımsızdır).

## Ölçümler
- P30: engine MC (`p_dd30_12m`, skip_mc=False).
- Fren-günü oranı: equity curve'den türetilmiş proxy — günlük barlarda `dd_t > dd_start` olan günlerin oranı (dd_start kola göre değişir).
- Gerçekleşen vol: `std(hourly_net_r)·√8760` (yıllıklandırılmış %).
- Metrikler: Net PnL, %/ay, ann_log_growth, Net Sharpe, MaxDD, P30, turnover.

## Bitti kriteri (Adım 2)
Seçilen konfigürasyonlarda Pretrain **ve** Selection'da P30 < %5. Tutmazsa Adım 2 "kapı tutmadı" olarak raporlanır; daha fazla fren varyantı denenmez.

## Varyant bütçesi
Bu adımda Selection traded satırı: en fazla **3** (kadem başına seçilen kol). Goal toplamı ≤8 korunur (kalan: Adım 3/4 için ayrılmış paylar).
