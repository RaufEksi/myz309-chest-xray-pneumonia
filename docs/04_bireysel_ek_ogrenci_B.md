# Bireysel Çalışma Eki — Öğrenci B (en fazla 1 sayfa)

**Ad Soyad / Numara:** Yusuf İsmail Kesikbaş / 090230348
**Notebook'taki seçimim** (`SECIM["B"]`): doğrulama örneği # … , fc2 satırı k = … , fc1 nöronu j = … , conv1 filtresi f = … , konum (i, j) = (… , …)
**Kullandığım model ve kayıp:** `deney2_agirlikli_CE` (öneri) — ağırlıklı CE, `reduction="sum"` (tek örnek)
**Sabit tutulanlar:** (örn. girdi, $\mathbf h$, fc2'nin diğer ağırlıkları …)

> Öğrenci A'dan **farklı** bir örnek ve bağlantı seçin. En az bir hesap **elle** yazılmalı. Uydurma değer ya da yapay hata kaydı yazmayın.

## (i) Kayıp hesabı (gerçek logitlerle)
$p = \mathrm{softmax}(z)$, $\ell = -\log p_y$, $\ell_w = -w_y\log p_y$; sınıf ağırlıkları $w = (\dots, \dots)$ (eğitim kümesinden).
Ayrıca: tek örnekte ağırlıklı `mean` indirgemesi neden ağırlıksızla aynı çıkar? 4 örneklik batch'te PyTorch'un ağırlıklı ortalaması ile $\frac1B\sum w\ell$ farkı (NB M3).

| Adım | İşlem (sayılarla) | Sonuç | Kod çıktısı |
|---|---|---|---|
| | | | |

*(Elle hesap fotoğrafı / taraması buraya)*

## (ii) Zincir kuralı ve GD güncellemesi
$\dfrac{\partial \ell_w}{\partial z_k} = w_y(p_k - \mathbb 1[k=y]) = \dots$, $\dfrac{\partial z_k}{\partial W_{kj}} = h_j = \dots$ ⇒ $g = \dots$
$W^{\text{yeni}} = W - \eta g = \dots$ ; kayıp $\dots \to \dots$ ; birinci mertebe tahmin $\Delta L \approx -\eta g^2 = \dots$

## (iii) Kendi hesabımın kontrolü
| Büyüklük | Elle | autograd | sayısal türev | Fark |
|---|---|---|---|---|
| | | | | |

## (iv) Değişiklik senaryosu (Öğrenci A'dan farklı)
Öneri (B için): PNEUMONIA sınıf ağırlığını ya da karar eşiğini değiştirmenin gradyana / FN–FP'ye etkisi, **veya** η'yı büyütünce GD adımında kaybın artması.
- **Önceden tahmin (çalıştırmadan önce):** …
- **Çalıştırılan değişiklik ve sonuç:** …
- **Yorum:** …

## Kişisel çalışma izi ve araç beyanı
- Yaptığım bir düzeltme / doğruladığım bir varsayım ve kontrolü: …
- Aldığım yardım, somut örnek, neyi kendim değiştirdim, nasıl doğruladım: …
