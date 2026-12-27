# Phase 14 Red Team Review (14A event-study)

**Rol:** Adversarial reviewer — KILL kararlarının maliyet/proxy choices ve örneklem seçiminden şişirilip şişirilmediğini sınar.

## Bulgular
1. **[Maliyet proxy'si muhafazakâr değil, merkezde]** Roundtrip = 10bps fee + giriş/çıkış half-spread (panel tier). Brüt tercile edge ≈ 0–2bps; maliyeti yarıya indirsen bile (maker'a yakın) net hâlâ ~0. Yani KILL, maliyet varsayımına duyarlı bir bıçak sırtı kararı değil.
2. **[OFI işareti — yorum riski]** Negatif kısa-ufuk OFI IC'si "akış tersine döner" olarak okunabilir ve işaret çevirip reversal stratejisi kurulabilir. Ancak ön-kayıtlı yön pozitiftir; çevirme post-hoc olurdu ve H3/H6 reversal formları zaten ayrıca test edilip maliyetten elendi. Çevirme kurtarması yapılmadı (doğru).
3. **[1m kline proxy kaybı]** aggTrades yerine 1m klines: trade-içi büyüklük dağılımı ve tick-zamanlama kayboldu; large-trade exhaustion test edilemedi. Amendment'da açıklandı. Kalan hipotezler (akış sürekliliği, λ, burst) 1m agregatta tanımlıydı; kayıp sonucu değiştirecek büyüklükte değil çünkü brüt edge'ler maliyetin ~1/6'sı.
4. **[H2 alt-test darlığı]** Queue imbalance yalnızca 3 gün × 3 sembol. IC anlamlı pozitif (+0,036 @5dk) ama net −10bps. Genelleme iddiası yok; pencere 2023-10 stabil rejimine ait. Karar (KILL) bu darlıkta bile maliyete takıldığı için sağlam.
5. **[Bootstrap alt-örneklemesi]** CI'lar B=200, her tekrarda ≤200k satır alt-örneklemiyle (B=1000 prereg değerinden sapma, hız için). Etki: CI'lar biraz geniş — NOVICE tarafında muhafazakâr (ADVANCE'i zorlaştırır). Hiçbir hipotez CI sınırında elenmedi; marjlar büyük.

## Karar
14A KILL kararları sağlam; 14B'nin koşulmamasına itiraz yok. Tick kolundan günlük çekirdeğe taşınacak feature kalmadı. Odak Looped-10M pretrain kalite kapısına geçebilir.

---

## Looped-10M Addendum (ayrı adversarial not)

1. **[Pretrain ≠ portföy]** Val Huber −%4,6 iyileşti ama Selection'da K1'e göre −%26 göreli geride. Pretrain hedefi (vol-normalized getiri tahmini) ile canlı hedef (turnover/maliyet-sonrası log-growth) farklı; kapı aday-eleme için doğruydu ama seçim kanıtı sayılmadı. Kapı Selection'da tekrar sınandı ve orada kaybedildi — protokol dürüst çalıştı.
2. **[Anchor sapması]** Prereg SFT anchor'ı M8 olarak kilitlemişti; repoda M8 checkpoint bulunmadığından E6 anchor kullanıldı (raporda açıklandı). Step-0 paritesi E6'ya göre Δ=0. M8 anchor ile sonuç daha iyi olabilirdi iddiası test edilemez durumda; spekülasyon yapılmadı.
3. **[RL best-iter seçimi]** RL best-iter internal-val L_log ile seçildi (iter0 dahil) — SFT'ye göre val'de geriye düşüş yapısal olarak engellendi, buna rağmen kazanç ~0. Bu, PPO'nun sinyal eklemediğinin temiz kanıtı.
4. **[Lev conditioning]** Pretrain'de lev tier'ları batch bazında rasgele örneklendi; 2× Selection koşusu bu yüzden tamamen yabancı bir conditioning görmedi. Yine de geride kalındı.
5. **[Karar]** Looped-10M preset'leri src'de duruyor (araştırma çıktısı) ama **promote edilmemeli**. +%10/ay güvenli hedefi bu hatta da karşılanmadı.
