# Rapor Şablonu (en fazla 5 sayfa, PDF)

> Bireysel ekler bu 5 sayfaya dahil değildir. Her sayının notebook'taki kaynağını (bölüm/hücre başlığı) parantez içinde verin, örn. *(NB §5.2)*. Şekiller `results/figures/` klasöründen alınır.
> Önerilen dağılım: 1 + 1 + 1 + 1.5 + 0.5 sayfa.

**Başlık:** Chest X-Ray Pneumonia sınıflandırmasında standart ve sınıf ağırlıklı Cross-Entropy: kritik sınıfın kaçırılması
**Grup kodu / Öğrenciler:** TODO

## 1. Problem ve veri (~1 sayfa) — *A*
- Soru: Doğru tahmin oranı mı, kritik sınıfı kaçırmamak mı? Neden FN (kaçırılan pnömoni) ile FP aynı maliyette değildir?
- Veri kaynağı, görüntü sayıları, sınıf dağılımı tablosu (eğitim/doğrulama/test), örnek görüntüler.
- Ayrım: test korundu; resmî val neden kullanılmadı; gruplu-tabakalı ayrım; tohum; hasta kimliği sınırlılığı; eğitim–test ortak anahtar sayısı.
- Ön işleme: 128×128, normalizasyon yalnızca eğitimden (ort = …, std = …).

## 2. Matematik modeli (~1 sayfa) — *A*
- Mimari şeması ve katman/parametre tablosu (NB §3). Boyut formülü, parametre formülleri.
- Bir nöronda $z = \mathbf w^\top \mathbf x + b$ ve bir filtrede çapraz korelasyon + pooling örneği (gerçek sayılarla, NB M1–M2).
- CNN'in temsil ettiği fonksiyon ailesi: ağırlık paylaşımı, yerel bağlantı, uzamsal yapı.

## 3. Kayıp ve optimizasyon (~1 sayfa) — *B*
- CE, softmax; sınıf ağırlıklı CE; PyTorch'un ağırlıklı ortalama indirgemesi; ağırlıkların sayısal değerleri.
- Gradyan $\partial L/\partial z_k = w_y(p_k - \mathbb 1[k=y])$ ve zincir kuralı örneği; autograd/sayısal kontrol (NB M3–M4).
- Optimizer (Adam), LR, batch, epoch; düz GD adımı örneği ve neden Adam adımı olmadığı (NB M5).

## 4. Deneyler ve hata analizi (~1.5 sayfa) — *A + B*
- Kayıp eğrileri (her iki deney) ve epoch seçimi.
- Test sonuç tablosu: referans, Deney 1, Deney 2 (Accuracy, macro-F1, sınıf bazlı P/R/F1, FN/FP).
- Confusion matrix şekli.
- Küçük kontrol deneyi: eşik taraması grafiği ve test tablosu.
- **Öngörü – deney – sonuç tablosu (zorunlu):**

| Değişken / deney | Önceden beklenen etki ve neden | Ölçülen sonuç | Farkın yorumu |
|---|---|---|---|
| Ana karşılaştırma | | | |
| Küçük kontrol deneyi | | | |

- Hata analizi: en yüksek güvenli 3 yanlış (görsel + olasılık), olası nedenler **varsayım** olarak.
- Öğrenmenin izi (NB M6): aynı girdide eğitim öncesi/sonrası.

## 5. Sonuç, sınırlılıklar ve katkı beyanı (~0.5 sayfa)
- 3–4 cümlelik sonuç; referansla kıyas; hangi sınırlayıcı faktör (temsil kapasitesi, optimizasyon, veri kalitesi, genelleme) kanıtlarla en olası?
- Sınırlılıklar; **klinik yeterlilik iddiası yoktur**.
- Katkı beyanı: kim neyi yaptı (commit/PR bağlantılarıyla).
- Kaynak ve araç beyanı: `05_kaynak_ve_arac_beyani.md` özeti.

## Kaynaklar
- Kermany, D. S. ve ark. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.
- Mooney, P. Chest X-Ray Images (Pneumonia), Kaggle veri seti.
- PyTorch dokümantasyonu: `torch.nn.CrossEntropyLoss`, `torch.nn.Conv2d`.
- MYZ309 ders notları.
