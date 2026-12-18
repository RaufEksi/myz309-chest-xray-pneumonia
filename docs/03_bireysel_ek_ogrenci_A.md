# Bireysel Çalışma Eki — Öğrenci A (en fazla 1 sayfa)

**Ad Soyad / Numara:** Rauf Ekşi / 090230305
**Notebook'taki seçimim** (`SECIM["A"]`): doğrulama örneği # … , fc2 satırı k = … , fc1 nöronu j = … , conv1 filtresi f = … , konum (i, j) = (… , …)
**Kullandığım model:** `deney1_standart_CE` / `deney2_agirlikli_CE`
**Sabit tutulanlar:** (örn. girdi, diğer tüm ağırlıklar, $\mathbf h$ …)

> Öğrenci B'den **farklı** bir örnek ve bağlantı seçin. En az bir hesap **elle** yazılmalı (okunaklı tarama/fotoğraf veya satır satır işlem). Uydurma değer ya da yapay hata kaydı yazmayın.

## (i) İleri yayılım veya kayıp hesabı (gerçek girdi ve parametrelerle)
Önerilen: conv1 filtresi f'de (i, j) konumunda çapraz korelasyon, ReLU ve 2×2 max-pool (NB M2) **ve/veya** fc2'nin k nöronunda $z_k = \sum_j W_{kj}h_j + b_k$ ve softmax (NB M1).

| Adım | İşlem (sayılarla) | Sonuç | Kod çıktısı |
|---|---|---|---|
| | | | |

*(Elle hesap fotoğrafı / taraması buraya)*

## (ii) Seçilen bir parametre için zincir kuralı ve GD güncellemesi
$\dfrac{\partial L}{\partial W_{kj}} = \dfrac{\partial L}{\partial z_k}\cdot\dfrac{\partial z_k}{\partial W_{kj}} = \dots$
$W^{\text{yeni}} = W - \eta\,g = \dots$  (η = …; bu düz GD adımıdır, Adam adımı değildir)

## (iii) Kendi hesabımın kod çıktısıyla kontrolü
| Büyüklük | Elle | Kod (autograd/model) | Fark |
|---|---|---|---|
| | | | |

## (iv) Değişiklik senaryosu (Öğrenci B'den farklı)
Öneri (A için): stride/padding/filtre sayısı değişikliğinin boyut ve parametre sayısına etkisi **veya** tek bir conv/fc ağırlığının değişmesinin çıktıya etkisi.
- **Önceden tahmin (çalıştırmadan önce):** …
- **Çalıştırılan değişiklik ve sonuç:** …
- **Yorum (tahmin tuttu mu, neden?):** …

## Kişisel çalışma izi ve araç beyanı
- Yaptığım bir düzeltme / doğruladığım bir varsayım ve nasıl kontrol ettiğim: …
- Aldığım yardım (kişi/kaynak/YZ aracı), somut örnek, neyi kendim değiştirdim, nasıl doğruladım: …
