# Sunum (4 slayt, toplam 7–8 dk)

| Süre | Kim | İçerik |
|---|---|---|
| 2 dk | Öğrenci A | Slayt 1–2 |
| 2 dk | Öğrenci B | Slayt 3–4 |
| 3–4 dk | ikisi | Bireysel soru-cevap (kendi bölümünüzün dışından da soru gelebilir) |

> `[SONUÇ]` yerleri gerçek veriyle çalıştırılmış notebook'tan doldurulur. Slaytlar Google Slides / PowerPoint'e bu metinle aktarılabilir; her slaytta en fazla 1 şekil + 1 tablo.

---

## Slayt 1 — Doğru tahmin mi, kritik sınıfı kaçırmamak mı? (A)

**Başlık altı:** Aynı CNN, iki kayıp: standart CE vs sınıf ağırlıklı CE · Chest X-Ray (Kermany ve ark., 2018)

- Kaçırılan pnömoni (**FN**) ≠ yanlış alarm (**FP**): maliyetler farklı, accuracy yetmez.
- Veri: 4501 eğitim + 731 doğrulama, 624 test. **Eğitimde PNEUMONIA çoğunluk (%74.3)**, testte %62.5.
- Ayrım: test hiç dokunulmadı · train+val birleşti · varsayımsal hasta anahtarıyla gruplu-tabakalı %85/%15 · tohum 309.
- Referans (hep PNEUMONIA de): accuracy 0.625, FN 0, FP 234, macro-F1 0.385 → "yüksek recall" tek başına anlamsız.

**Şekil:** `results/figures/sinif_dagilimi.png`
**Konuşma notu:** Kritik sınıf burada azınlık değil çoğunluk. Bunu akılda tutun; ağırlıkların yönünü bu belirleyecek.

---

## Slayt 2 — Model ve bir matematik işlemi (A)

- `KucukCNN`: 4 × [Conv 3×3, p=1 → ReLU → MaxPool 2] → 2048 → 32 → 2 logit · **80 770 parametre** (%81'i fc1'de).
- Boyut: $n_\text{çıkış} = \lfloor (n + 2p - k)/s \rfloor + 1$ → 128 → 64 → 32 → 16 → 8.
- Parametre: Conv $C_{out}(C_{in}k^2 + 1)$, ör. conv2: $16(8\cdot 9 + 1) = 1168$.
- **Gerçek sayılarla:** conv1 filtresi $f$, konum $(i,j)$: $Z_0(24,104) = \sum K \odot X + b = 0.7945$ → ReLU 0.7945 → max-pool 0.8066 (NB M2 kod çıktısı; sunumda kendi elle hesabınızı gösterin).
- Ağırlık paylaşımı + yerel bağlantı → aynı desen her konumda aynı filtreyle algılanır.

**Şekil:** küçük mimari şeması veya 3×3 hesap kutusu

---

## Slayt 3 — Kayıp ve optimizasyon (B)

- CE: $\ell = -\log p_y$ · Ağırlıklı CE: $\ell_w = -w_y \log p_y$, $w_c = N/(2N_c)$ → $w_\text{NOR} = 1.942$, $w_\text{PNE} = 0.673$.
- **Gradyan:** $\partial \ell_w/\partial z_k = w_y(p_k - \mathbb 1[k=y])$ → NORMAL hataları ≈ 2.88 kat büyük güncelleme.
- PyTorch `mean` = ağırlıklı ortalama $\sum w\ell / \sum w$ → tek örnekte ağırlık etkisiz.
- Zincir kuralı $\partial \ell_w/\partial W_{kj} = w_y(p_k - \mathbb 1[k=y])\,h_j$: elle [SONUÇ: M4'ü $h_j>0$ olan bir $j$ ile yeniden çalıştırın] = autograd ✔
- Kontrollü düzen: aynı başlangıç ağırlıkları, aynı batch sırası, Adam η=1e-3, bs 64, 10 epoch; **değişen tek şey kayıp**.

**Şekil:** `results/figures/kayip_egrileri.png` (küçük)

---

## Slayt 4 — Sonuçlar (B)

| Test (eşik 0.5) | Acc | Macro-F1 | Recall PNE | FN | FP |
|---|---|---|---|---|---|
| Referans | 0.625 | 0.385 | 1.000 | 0 | 234 |
| Deney 1: CE | 0.748 | 0.667 | 0.995 | 2 | 155 |
| Deney 2: ağırlıklı CE | 0.768 | 0.701 | 0.992 | 3 | 142 |
| Deney 1, $t^* = 0.85$ | 0.811 | 0.771 | 0.982 | 7 | 111 |
| Deney 2, $t^* = 0.70$ | 0.792 | 0.742 | 0.985 | 6 | 124 |

- **Öngörü:** ağırlıklı CE → FN ↑, FP ↓ (kritik sınıf çoğunluk). **Ölçülen:** FN 2 → 3, FP 155 → 142, macro-F1 0.667 → 0.701 (yön tuttu, FN farkı 1 görüntü). **Yorum:** [YORUM]
- Eşik: $z_1 - z_0 \ge \log\frac{t}{1-t}$. Kural (val recall ≥ 0.95) eşiği **yükseltti**: FP 155 → 111, FN 2 → 7, test recall 0.98 ile hedef tuttu.
- Dikkat: doğrulamada NORMAL recall 0.96, testte 0.34–0.39 → genelleme sorunu.
- **Sonuç (1 cümle):** [YORUM] · Klinik yeterlilik iddiası yoktur.

**Şekil:** `results/figures/confusion_matrix_test.png` veya `esik_taramasi_val.png`

---

## Soru-cevap hazırlığı (her ikisi de çalışmalı)

| Soru | Kısa cevap iskeleti |
|---|---|
| Bir ağırlığı artırırsam seçilen girdinin kaybı ne yönde değişir? | İşaret $\partial L/\partial W$'ye bağlı: $g > 0$ ise kayıp artar; küçük adımda $\Delta L \approx g\,\Delta W$. |
| Sınıf ağırlığını veya eşiği değiştirince hangi hatalar etkilenir? | $w_\text{PNE}$ ↑ veya $t$ ↓ → FN ↓, FP ↑ (ve tersi). Ağırlık eğitimi değiştirir, eşik yalnızca kararı. |
| Neden ağırlıklı CE kritik sınıfı korumadı? | $w_c \propto 1/N_c$; PNEUMONIA çoğunluk olduğundan ağırlığı küçük (0.673). Ölçülen: FN 2 → 3, FP 155 → 142. |
| Stride 2 / padding 0 / 2 kat filtre olsa? | Boyut formülü; Conv parametresi $C_{out}(C_{in}k^2 + 1)$ doğrusal olarak $C_{out}$ ile, $C_{in}$ ile artar; fc1 girişi değişir. |
| Tek örnekte ağırlıklı CE neden `mean` ile ağırlıksızla aynı? | $w_y \ell / w_y = \ell$. |
| Neden eşik test kümesinde seçilmedi? | Test yalnızca son tahmin içindir; testte seçmek iyimser yanlı sonuç verir. Kural ön planda önceden yazıldı. |
| Softmax neden modelde yok? | `CrossEntropyLoss` log-softmax'ı kendisi uygular; sayısal olarak daha kararlı. |
| Neden Adam, ama elle GD adımı? | Adam güncellemesi $-\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$; elle izlemesi zor. GD adımı zincir kuralını göstermek için. |
