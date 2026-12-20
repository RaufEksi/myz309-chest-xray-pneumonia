# Bireysel Çalışma Eki — Öğrenci A (en fazla 1 sayfa)

**Ad Soyad / Numara:** Rauf Ekşi / 090230305 · **Grup:** 1  
**Notebook'taki seçimim** (`SECIM["A"]`): doğrulama örneği `#32` (`IM-0435-0001.jpeg`, gerçek sınıf `NORMAL`), `fc2` satırı `k = 1` (`PNEUMONIA`), `fc1` nöronu `j = 10`, `conv1` filtresi `f = 0`, konum `(i, j) = (24, 104)`  
**Kullandığım model:** `deney1_standart_CE` (seçilen epoch 8, ağırlıksız CE)  
**Sabit tutulanlar:** Girdi görüntüsü (#32), önceki katman ağırlıkları ($\mathbf{h}$ vektörü), `fc2` satırı $W_1$ ve $b_1$ (M1); `conv1` filtresi $K_0$ ve $b_0$ (M2); $\mathbf{h}$ ve diğer ağırlıklar (ii, iv).

## (i) İleri yayılım hesabı (NB M1 ve M2)
- **M1 (`fc2`, $k=1$):** ReLU sonrası 32 gizli nörondan 27'si `0` olduğundan yalnızca 5 nöron ($j \in \{7, 10, 13, 16, 17\}$) katkı verir:  
  $z_1 = 3.54840(-0.01326) + 2.82541(0.20846) + 1.84810(0.21410) + 2.74098(0.00198) + 1.51181(0.09035) - 0.43812 = 1.07963 - 0.43812 = \mathbf{0.64151}$  
  Softmax ($z_0 = -1.45430$): $p_1 = \dfrac{e^{0.64151}}{e^{-1.45430} + e^{0.64151}} = \dfrac{1.899347}{0.233564 + 1.899347} \approx \mathbf{0.890495}$
- **M2 (`conv1`, $f=0$, $(24,104)$):** $\sum (K_0 \odot X_{\text{yama}}) + b_0 = 0.477713 + 0.03220 = \mathbf{0.509913} \xrightarrow{\text{ReLU}} \mathbf{0.509913}$; 2×2 MaxPool `p1[0,12,52]` $= \max(0.5100, 0.4868, 0.5415, 0.5210) = \mathbf{0.5415}$.  
  Stride/padding/filtre sayısı kontrolü: `padding=0 → 126`, `stride=2, p=1 → 64`, `16 filtre → conv1: 160, conv2: 2320`.

| M1 Elle Hesap Taraması | M2 Elle Hesap Taraması |
| :---: | :---: |
| ![M1 elle hesap taraması](../results/figures/m1_elle_hesap_ogrenci_A.jpg) | ![M2 elle hesap taraması](../results/figures/m2_elle_hesap_ogrenci_A.jpg) |

## (ii) Seçilen parametre ($W_{1,10}$) için zincir kuralı ve düz GD güncellemesi
$L = -\log p_y$ ($y=0$, $w_y=1$) ve $z_1 = \sum_j W_{1,j}h_j + b_1$ için ($p_1 = 0.890496$, $h_{10} = 2.825405$, $\mathbb{1}[1=0]=0$):
$$\frac{\partial L}{\partial z_1} = p_1 - \mathbb{1}[1=0] = 0.890496, \qquad \frac{\partial z_1}{\partial W_{1,10}} = h_{10} = 2.825405 \implies g = \frac{\partial L}{\partial W_{1,10}} = 0.890496 \times 2.825405 = \mathbf{2.516012}$$
Düz GD adımı ($\eta = 0.5$, yalnızca $W_{1,10}$ güncellenir; bu **Adam adımı değildir**):  
$W_{1,10}^{\text{yeni}} = 0.208463 - 0.5 \times 2.516012 = \mathbf{-1.049543}$; kayıp $2.211793 \to 0.209102$ ($\Delta = -2.002691$; 1. mertebe tahmin $-\eta g^2 = -3.165157$).

## (iii) Kendi hesabımın kod çıktısıyla kontrolü
| Büyüklük | Elle | Kod (autograd / model) | Fark |
|---|---|---|---|
| $z_1$ (`fc2` PNEUMONIA logiti) / $p_1$ (Softmax) | `0.641510` / `0.890495` | `0.641511` / `0.890496` | `1.20e-06` / `8.37e-07` ✔ |
| $z_0^{(1)}(24,104)$ / $p_0^{(1)}(12,52)$ (`conv1` / `MaxPool`) | `0.509913` / `0.541500` | `0.509988` / `0.541507` | `7.52e-05` / `6.77e-06` ✔ |
| $\partial L / \partial W_{1,10}$ / $W_{1,10}^{\text{yeni}}$ ($\eta=0.5$) | `2.516012` / `-1.049543` | `2.516012` (sayısal `2.516011`) / `-1.049543` | `< 1e-06` ✔ |

## (iv) Değişiklik senaryosu (NB Hücre 50: $W_{1,10}$ ağırlığını $-0.25$ azaltma)
- **Önceden tahmin:** $h_{10} = 2.82541 > 0$ olduğu için $W_{1,10}$'u $-0.25$ azaltmak $z_1$'i $\Delta z_1 = -0.25 \times 2.825 = -0.706$ düşürür ($z_0 = -1.4543$ sabit kalır); böylece $P(\text{PNEUMONIA})$ düşer, doğru sınıf `NORMAL` olasılığı artar ve CE kaybı azalır.
- **Çalıştırılan sonuç:** $z: [-1.4543,\, 0.6415] \to [-1.4543,\, -0.0648]$; $p: [0.1095,\, 0.8905] \to [0.1995,\, 0.8005]$; CE $2.2118 \to 1.6120$.
- **Yorum:** Tahmin birebir tuttu; $z_1$ tam beklenen $0.7063$ kadar düştü, doğru sınıf `NORMAL` olasılığı %10.95'ten %19.95'e yükseldiği için CE kaybı `0.5998` azaldı.

## Kişisel çalışma izi ve araç beyanı
- **Doğruladığım varsayım ve kontrolü:** M1'de 32 `fc1` nöronundan 27'sinin ReLU nedeniyle sıfırlandığını doğrulamak için notebook'a tüm 32 nöronu ($u_j$ öncesi ve $h_j$ sonrası) ve iki logiti basan ara hücre (Hücre 34) ekledim; ayrıca M6 `conv1` filtre görselini güncel CPU ağırlıklarıyla yeniden üreterek raporla eşledim.
- **Araç beyanı:** Notebook iskeleti ve rapor şablonu için YZ aracı (Claude, Antigravity) kullanıldı; grup kodu/kimlik bilgileri, M1–M2 defter elle hesapları, ara inceleme hücresi ve değişiklik senaryosu bizzat yapılıp kod çıktılarıyla doğrulandı.
