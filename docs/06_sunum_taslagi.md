# Sunum Taslağı (en fazla 4 slayt, toplam 7–8 dk)

| Süre | Kim | İçerik |
|---|---|---|
| 2 dk | Öğrenci A | Slayt 1–2 |
| 2 dk | Öğrenci B | Slayt 3–4 |
| 3–4 dk | ikisi | Bireysel soru-cevap (kendi bölümünüzün dışından da soru gelebilir) |

## Slayt 1 — Problem ve veri (A)
- Soru: kritik sınıfı (PNEUMONIA) kaçırmamak mı, genel doğruluk mu? FN ve FP neden farklı maliyetli?
- Sınıf dağılımı grafiği (`results/figures/sinif_dagilimi.png`), ayrım: test korundu, gruplu-tabakalı doğrulama, tohum.
- Sınırlılık: resmî hasta kimliği yok.

## Slayt 2 — Model ve bir matematik işlemi (A)
- Mimari şeması + parametre tablosu (toplam ≈ 80.8 bin).
- Gerçek sayılarla bir 3×3 çapraz korelasyon + ReLU + max-pool **veya** $z=\mathbf w^\top\mathbf h+b$.
- Boyut formülü $\lfloor (n+2p-k)/s \rfloor + 1$.

## Slayt 3 — Kayıp ve optimizasyon (B)
- CE ve ağırlıklı CE; $w_c = N/(2N_c)$ değerleri; $\partial L/\partial z = w_y(p - e_y)$.
- Zincir kuralı örneği ve autograd ile kontrol; tek GD adımı (Adam değil).
- Kontrollü düzen: aynı başlangıç ağırlıkları, aynı batch sırası, değişen tek şey kayıp.

## Slayt 4 — Karşılaştırma ve sonuçlar (B)
- Test tablosu: referans vs Deney 1 vs Deney 2 (Recall/Precision PNEUMONIA, FN, FP, macro-F1, Accuracy).
- Eşik taraması grafiği; öngörü – deney – sonuç tablosunun özeti.
- 1 cümle sonuç + "klinik iddia yok".

## Soru-cevap hazırlığı (her ikisi de çalışmalı)
- Bir ağırlığı değiştirirsem seçilen girdinin çıktısı/kaybı ne yönde değişir? (işaret: $\partial L/\partial W$)
- Sınıf ağırlığını veya karar eşiğini değiştirince hangi hata türleri etkilenir?
- Stride/padding/filtre sayısı değişirse boyut ve parametre sayısı?
- Tek örnekte ağırlıklı CE neden `mean` ile ağırlıksızla aynı?
- Neden test kümesi eşik seçiminde kullanılmadı?
