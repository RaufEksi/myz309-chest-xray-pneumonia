# Bireysel Çalışma Eki — Öğrenci A (en fazla 1 sayfa)

**Ad Soyad / Numara:** Rauf Ekşi / 090230305
**Notebook'taki seçimim** (`SECIM["A"]`): doğrulama örneği `#32` (`IM-0435-0001.jpeg`, gerçek sınıf `NORMAL`), `fc2` satırı `k = 1` (`PNEUMONIA`), `fc1` nöronu `j = 10`, `conv1` filtresi `f = 0`, konum `(i, j) = (24, 104)`
**Kullandığım model:** `deney1_standart_CE` (seçilen epoch 8)
**Sabit tutulanlar:** Girdi görüntüsü (#32), önceki katmanların ağırlıkları (ve $\mathbf h$ vektörü), `fc2` satırı $W_1$ ve bias $b_1$ (M1); `conv1` filtresi $K_0$ ve bias $b_0$ (M2).

> Öğrenci B'den **farklı** bir örnek ve bağlantı seçin. En az bir hesap **elle** yazılmalı (okunaklı tarama/fotoğraf veya satır satır işlem). Uydurma değer ya da yapay hata kaydı yazmayın.

## (i) İleri yayılım veya kayıp hesabı (gerçek girdi ve parametrelerle)
`fc2`'nin $k=1$ (`PNEUMONIA`) nöronu için $z_1 = \sum_{j=0}^{31} W_{1,j}h_j + b_1$ ve Softmax hesabı (NB M1). ReLU sonrası 32 gizli nörondan 27'si $0$ olduğundan yalnızca sıfırdan farklı 5 nöron ($j \in \{7, 10, 13, 16, 17\}$) katkı verir:

| Adım | İşlem (sayılarla) | Sonuç | Kod çıktısı |
|---|---|---|---|
| $j=7$ çarpımı | $3.54840 \times (-0.01326)$ | $-0.04705$ | $-0.04706$ |
| $j=10$ çarpımı | $2.82541 \times 0.20846$ | $+0.58898$ | $0.58899$ |
| $j=13$ çarpımı | $1.84810 \times 0.21410$ | $+0.39568$ | $0.39568$ |
| $j=16$ çarpımı | $2.74098 \times 0.00198$ | $+0.00543$ | $0.00542$ |
| $j=17$ çarpımı | $1.51181 \times 0.09035$ | $+0.13659$ | $0.13659$ |
| Logit $z_1$ | $1.07963 + b_1$ ($b_1 = -0.43812$) | $0.64151$ | $0.641511$ |
| Softmax $p_1$ | $e^{0.64151} / (e^{-1.45430} + e^{0.64151}) = 1.899347 / 2.132911$ | $0.890495$ | $0.890496$ |

![M1 elle hesap taraması](../results/figures/m1_elle_hesap_ogrenci_A.jpg)

## (ii) Seçilen bir parametre için zincir kuralı ve GD güncellemesi
$\dfrac{\partial L}{\partial W_{kj}} = \dfrac{\partial L}{\partial z_k}\cdot\dfrac{\partial z_k}{\partial W_{kj}} = \dots$
$W^{\text{yeni}} = W - \eta\,g = \dots$  (η = …; bu düz GD adımıdır, Adam adımı değildir)

## (iii) Kendi hesabımın kod çıktısıyla kontrolü
| Büyüklük | Elle | Kod (autograd/model) | Fark |
|---|---|---|---|
| $z_1$ (`fc2` PNEUMONIA logiti) | `0.641510` | `0.641511` | `1.20e-06` ✔ |
| $p_1$ (Softmax) | `0.890495` | `0.890496` | `8.37e-07` ✔ |

## (iv) Değişiklik senaryosu (Öğrenci B'den farklı)
Öneri (A için): stride/padding/filtre sayısı değişikliğinin boyut ve parametre sayısına etkisi **veya** tek bir conv/fc ağırlığının değişmesinin çıktıya etkisi.
- **Önceden tahmin (çalıştırmadan önce):** …
- **Çalıştırılan değişiklik ve sonuç:** …
- **Yorum (tahmin tuttu mu, neden?):** …

## Kişisel çalışma izi ve araç beyanı
- Yaptığım bir düzeltme / doğruladığım bir varsayım ve nasıl kontrol ettiğim: …
- Aldığım yardım (kişi/kaynak/YZ aracı), somut örnek, neyi kendim değiştirdim, nasıl doğruladım: …
