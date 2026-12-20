# Bireysel Çalışma Eki — Öğrenci B (en fazla 1 sayfa)

**Ad Soyad / Numara:** Yusuf İsmail Kesikbaş / 090230348 · **Grup:** 1  
**Notebook'taki seçimim** (`SECIM["B"]`): doğrulama örneği `#202` (`person1051_virus_1750.jpeg`, gerçek sınıf `PNEUMONIA`), `fc2` satırı `k = 0` (`NORMAL`), `fc1` nöronu `j = 5`, `conv1` filtresi `f = 1`, konum `(i, j) = (30, 80)`  
**Kullandığım model ve kayıp:** `deney2_agirlikli_CE` (seçilen epoch 9) — ağırlıklı CE, `reduction="sum"` (tek örnek)  
**Sabit tutulanlar:** Girdi görüntüsü (#202), $\mathbf{h}$ vektörü, `fc2`'nin $W_{0,5}$ dışındaki bütün ağırlıkları ve bias'ları.

## (i) Kayıp hesabı (NB M3)
Sınıf ağırlıkları (eğitim kümesinden) $w = (1.939446,\ 0.673678)$; logitler $z = (-2.81940,\ 3.35153)$; $y = 1$.

| Adım | İşlem (sayılarla) | Elle | Kod çıktısı |
|---|---|---|---|
| Softmax | $p_1 = e^{3.35153} / (e^{-2.81940} + e^{3.35153}) = 28.546376 / 28.606018$ ; $p_0 = 0.059642 / 28.606018$ | `0.997915` ; `0.002085` | `0.997915` ; `0.002085` ✔ |
| Ağırlıksız CE | $\ell = -\ln(0.997915)$ | `0.002087` | `0.002087` ✔ |
| Ağırlıklı CE (`sum`) | $\ell_w = 0.673678 \times 0.002087$ | `0.001406` | `0.001406` ✔ |
| Batch, ağırlıksız `mean` | $0.7604 / 4$ | `0.190100` | `0.190103` ✔ |
| Batch, PyTorch `mean` | $\sum w\ell / \sum w = 1.471464 / 5.226248$ | `0.281553` | `0.281550` ✔ |
| Batch, düz ortalama | $\sum w\ell / B = 1.471464 / 4$ | `0.367866` | `0.367863` ✔ |

Tek örnekte ağırlıklı `mean` $= (w_1\ell)/w_1 = \ell$ olur: $w_1$ sadeleşir, ağırlık görünmez. 4 örneklik batch'te ($y=[0,0,1,1]$, $\ell=[0.3789, 0.3789, 0, 0.0026]$, NB M3'teki Deney 1 modeli) fark paydadandır: PyTorch $\sum w$'ye, düz ortalama $B$'ye böler.

| M3 Elle Hesap Taraması | M4–M5 Elle Hesap Taraması |
| :---: | :---: |
| ![M3 elle hesap taraması](../results/figures/m3_elle_hesap_ogrenci_B.jpg) | ![M4–M5 elle hesap taraması](../results/figures/m4_m5_elle_hesap_ogrenci_B.jpg) |

## (ii) Zincir kuralı ve düz GD güncellemesi ($W_{0,5}$, NB M4 ve M5)
$L = -w_y \ln p_y$ ve $\partial p_y/\partial z_k = p_y(\mathbb{1}[k=y] - p_k)$ olduğundan $p_y$'ler sadeleşir: $\partial L/\partial z_k = w_y(p_k - \mathbb{1}[k=y])$. Burada $k=0 \neq y=1$:
$$\frac{\partial L}{\partial z_0} = 0.673678\,(0.002085 - 0) = 0.0014046, \qquad \frac{\partial z_0}{\partial W_{0,5}} = h_5 = 1.621603 \implies g = 0.0014046 \times 1.621603 = \mathbf{0.002278}$$
Düz GD ($\eta = 0.5$; bu **Adam adımı değildir**): $W_{0,5}^{\text{yeni}} = 0.106898 - 0.5 \times 0.002278 = \mathbf{0.105759}$, $z_0^{\text{yeni}} = -2.821247$; kayıp $0.00140604 \to 0.00140345$ ($\Delta = -2.591\times10^{-6}$; birinci mertebe tahmin $-\eta g^2 = -2.59\times10^{-6}$).

## (iii) Kendi hesabımın kontrolü
| Büyüklük | Elle | autograd / model | sayısal türev | Fark |
|---|---|---|---|---|
| $\partial L/\partial z_0$ | `0.0014046` | `0.0014046` | — | `2.81e-08` ✔ |
| $g = \partial L/\partial W_{0,5}$ | `0.002278` | `0.00227766` | `0.00227766` | `3.42e-07` ✔ |
| $W_{0,5}^{\text{yeni}}$ ($\eta = 0.5$) | `0.105759` | `0.105759` | — | `1.88e-07` ✔ |

## (iv) Değişiklik senaryosu (NB Hücre 54: PNEUMONIA ağırlığı $w_1 \to 3w_1$)
- **Önceden tahmin:** $w_1 = 0.6737$ yerine $3w_1 = 2.0210$ kullanılırsa logitler ve olasılıklar değişmez; ağırlıklı CE ve $\partial L/\partial W_{0,5}$ tam 3 katına çıkar (elle: $\ell_w = 0.004218$, $g = 0.006833$).
- **Çalıştırılan sonuç:** ağırlıklı CE $0.001406 \to 0.004218$; $\partial L/\partial W_{0,5}$: $0.002278 \to 0.006833$ (oran `3.0000x`).
- **Yorum:** Sonuç tahminle uyumlu; $w_y$ hem kayıpta hem gradyanda çarpan olduğu için ikisi de aynı oranda büyüdü. Bu yalnızca tek örnekteki etkidir; model yeniden eğitilmediği için FN/FP üzerindeki etkisi hakkında bir şey söylemez.

## Kişisel çalışma izi ve araç beyanı
- **Doğruladığım varsayım ve kontrolü:** Tek örnekte ağırlıklı `mean` kaybının ağırlıksızla aynı çıkmasını defterde $w_1$'i sadeleştirerek gösterdim; notebook'ta da iki değer aynı çıktı (`0.002087`).
- **Araç beyanı:** M3–M5 hesaplarını defterde elle yaptım. Notebook iskeleti, kontrol kodu, değerlerin notebook'a ve bu eke aktarılması ve açıklama metinlerinin yazımında YZ aracından (Claude, Antigravity) yardım alındı. Elle bulduğum değerler notebook'taki `kontrol(...)` çıktılarıyla karşılaştırıldı.
