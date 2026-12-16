# Sayısal Görüntü İşlemede Kenar Tespiti: Teorik Altyapı, Algoritmalar ve Manuel Python İmplementasyonu

## 1. Proje Amacı ve Teknoloji Yığını

Bu çalışmanın temel amacı, dijital görüntülerde nesne sınırlarının belirlenmesini sağlayan **Gaussian Yumuşatma**, **Prewitt**, **Sobel** ve **Canny** kenar tespit algoritmalarının matematiksel temellerini incelemek ve bu algoritmaları hazır görüntü işleme filtreleri (`cv2.GaussianBlur`, `cv2.Sobel`, `cv2.Canny`) kullanmadan, yalnızca **Python** ve **NumPy** matris operasyonları ile sıfırdan geliştirmektir.

* **Programlama Dili:** Python 3
* **Matris ve Sayısal Hesaplama:** NumPy (2B konvolüsyon, gradyan vektörleri, açı kuantizasyonu ve yığın tabanlı histerezis)
* **Görüntü Giriş/Çıkış (I/O):** OpenCV (`cv2.imread`, `cv2.imwrite` — yalnızca okuma/yazma işlemleriyle sınırlı)
* **Görselleştirme:** Matplotlib

---

## 2. Ön Hazırlık: Gri Seviyeye Dönüştürme (Grayscale)

Renkli görüntüler her piksel için Kırmızı ($R$), Yeşil ($G$) ve Mavi ($B$) olmak üzere $3$ ayrı renk kanalı taşır. Kenar tespiti renk bilgisinden ziyade piksel parlaklığındaki (yeğinliğindeki) ani değişimlere odaklandığı için görüntü tek kanallı gri seviyeye ($0$: tam siyah, $255$: tam beyaz) indirgenir. İnsan gözünün yeşil dalga boyuna olan yüksek duyarlılığı nedeniyle ağırlıklı ortalama dönüşümü uygulanır:

$$I = 0.299R + 0.587G + 0.114B$$

* **Sayısal Örnek:** $(R = 100,\ G = 150,\ B = 50)$ bileşenlerine sahip bir pikselin gri seviye değeri:
  $$I = (0.299 \times 100) + (0.587 \times 150) + (0.114 \times 50) = 29.9 + 88.05 + 5.7 = 123.65 \approx \mathbf{124}$$

---

## 3. Uzamsal Filtreleme: 2B Konvolüsyon ve Kenar Dolgulama (Padding)

Uzamsal filtreleme işlemlerinin temeli **2 boyutlu konvolüsyon** mekanizmasına dayanır. **Çekirdek (kernel)** adı verilen küçük bir ağırlık matrisi görüntü üzerinde piksel piksel kaydırılır; her adımda çekirdek elemanları altında kalan görüntü bölgesiyle hücre hücre çarpılıp toplanarak merkez pikselin yeni değeri hesaplanır.

* **Kenar Dolgulama (Edge Padding):** $3 \times 3$ veya $5 \times 5$ boyutundaki bir çekirdek matrisi görüntünün en dış sınırındaki piksellere oturtulduğunda görüntü sınırlarının dışına taşar. Çıktı boyutunun küçülmesini ve sınır hatlarında yapay siyah çerçeve oluşmasını önlemek amacıyla görüntü kenarlarındaki pikseller dışa doğru kopyalanarak (`mode='edge'`) dolgu çerçevesi eklenir.

* **Sayısal Örnek:** Görüntüden kesilen $3 \times 3$'lük bir bölgenin ($B$) üzerine her elemanı $\frac{1}{9}$ olan bir ortalama filtresi ($K$) oturtulduğunda merkez pikselin yeni değeri:

$$B = \begin{bmatrix} 10 & 20 & 30 \\ 10 & \mathbf{20} & 30 \\ 10 & 20 & 30 \end{bmatrix}, \quad K = \frac{1}{9}\begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix} \implies \text{Yeni Merkez} = \frac{10+20+30+10+20+30+10+20+30}{9} = \mathbf{20}$$

---

## 4. Gürültü Bastırma: Gaussian Yumuşatma (Smoothing)

Kenar tespiti türev alma işlemine dayandığı için görüntüdeki yüksek frekanslı sensör gürültüleri sahte kenar olarak algılanır. Türev öncesinde yüksek frekanslı gürültüleri bastırmak amacıyla 2 boyutlu Gaussian filtresi uygulanır:

$$G(x, y) = \frac{1}{2\pi\sigma^2} e^{-\frac{x^2 + y^2}{2\sigma^2}}$$

Bu dağılım merkeze en yakın piksele en yüksek ağırlığı verirken uzaklaştıkça ağırlığı düşürür; böylece gürültü bastırılırken gerçek nesne sınırlarının aşırı bulanıklaşması önlenir. Çekirdek matrisinin toplam parlaklığı koruması için tüm elemanlar matris toplamına bölünerek $1$'e normalize edilir.

* **Sayısal Örnek:** $20$ parlaklığındaki düz bir yüzeyde tek piksellik bir gürültü sıçraması (`100`) bulunduğunda $3 \times 3$ ayrık Gaussian çekirdeğinin etkisi:

$$\text{Gürültülü Bölge} = \begin{bmatrix} 20 & 20 & 20 \\ 20 & \mathbf{100} & 20 \\ 20 & 20 & 20 \end{bmatrix}, \quad K_{\text{Gaussian}} = \frac{1}{16}\begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 1 \end{bmatrix}$$

$$\text{Yeni Merkez} = \frac{4(100) + 2(20+20+20+20) + 1(20+20+20+20)}{16} = \frac{400 + 160 + 80}{16} = \mathbf{40}$$

---

## 5. Birinci Derece Türev Operatörleri: Prewitt ve Sobel

Dijital görüntülerde en küçük adım $1$ piksel olduğu için birinci dereceden türev, komşu pikseller arasındaki parlaklık farkına eşittir. Parlaklığın sabit olduğu düz yüzeylerde türev $0$ çıkarken, keskin geçişlerde büyük değerler üretir. Hem dikey hem yatay sınırları yakalamak için iki dik eksende ayrı $3 \times 3$ türev maskesi kullanılır:

* **Prewitt Operatörleri (Komşulara eşit `1` ağırlığı verir):**
  $$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}, \qquad G_y = \begin{bmatrix} -1 & -1 & -1 \\ 0 & 0 & 0 \\ 1 & 1 & 1 \end{bmatrix}$$

* **Sobel Operatörleri (Merkez satır ve sütuna `2` ağırlığı vererek Gaussian benzeri yumuşatma sağlar):**
  $$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

### Bileşenlerin Anlamı ve Birleştirilmesi
* **$G_x$ (Yatay Gradyan):** Soldan sağa parlaklık değişimini ölçer ve **dikey kenarları** vurgular.
* **$G_y$ (Dikey Gradyan):** Yukarıdan aşağıya parlaklık değişimini ölçer ve **yatay kenarları** vurgular.
* **Gradyan Büyüklüğü ($M$):** Yatay ve dikey değişim bileşenleri vektörel olarak (Öklid normu ile) birleştirilerek yönden bağımsız toplam kenar şiddeti elde edilir:
  $$M(x, y) = \sqrt{G_x(x, y)^2 + G_y(x, y)^2}$$

* **Sayısal Örnek (Sobel Uygulaması):** Sol tarafı karanlık (`10`), sağ tarafı aydınlık (`90`) olan dikey bir kenar bölgesinde:

$$B = \begin{bmatrix} 10 & 10 & 90 \\ 10 & \mathbf{10} & 90 \\ 10 & 10 & 90 \end{bmatrix}$$

* $G_x = (90 + 2 \cdot 90 + 90) - (10 + 2 \cdot 10 + 10) = 360 - 40 = \mathbf{320}$
* $G_y = (10 + 2 \cdot 10 + 90) - (10 + 2 \cdot 10 + 90) = 120 - 120 = \mathbf{0}$
* $M = \sqrt{320^2 + 0^2} = \mathbf{320}$

> **Görselleştirme ve Normalizasyon:** Türev işlemleri sonucunda negatif değerler ve $255$'in üzerinde sayılar oluşur. Görüntü kaybını önlemek için hesaplamalar `float32` tipinde yapılır; görselleştirme aşamasında ise matrisin mutlak değeri alınarak en büyük değere bölünür ve $255$ ile çarpılarak $[0, 255]$ aralığında `uint8` formatına ölçeklenir.

---

## 6. Çok Aşamalı Kenar Tespiti: Canny Algoritması

Prewitt ve Sobel operatörleri kenarları birkaç piksel kalınlığında şeritler halinde üretir ve arka plan dokularındaki zayıf gürültüleri tamamen eleyemez. Canny kenar dedektörü, Gaussian yumuşatma ve Sobel gradyan hesaplamasının ardından aşağıdaki **4 adımı** uygulayarak $1$ piksel inceliğinde kesintisiz kenar haritası çıkarır:

### 6.1. Gradyan Yönünün ($\theta$) Hesaplanması ve Kuantizasyonu
Her pikseldeki kenar doğrultusunu bulmak için yatay ve dikey gradyanlardan yön açısı hesaplanır ve negatif açılara $180^\circ$ eklenerek tüm açılar $[0^\circ, 180^\circ)$ aralığına taşınır:

$$\theta(x, y) = \arctan2(G_y, G_x)$$

Bu açı kenar çizgisine **dik** olan parlaklık değişim yönünü gösterir ve $3 \times 3$ piksel ızgarasında en yakın $4$ ana doğrultuya yuvarlanır:
1. **$0^\circ$ ($[0^\circ, 22.5^\circ) \cup [157.5^\circ, 180^\circ]$):** Sağ ve sol komşular kıyaslanır.
2. **$45^\circ$ ($[22.5^\circ, 67.5^\circ)$):** Sağ-alt ve sol-üst çapraz komşular kıyaslanır.
3. **$90^\circ$ ($[67.5^\circ, 112.5^\circ)$):** Alt ve üst komşular kıyaslanır.
4. **$135^\circ$ ($[112.5^\circ, 157.5^\circ)$):** Sol-alt ve sağ-üst çapraz komşular kıyaslanır.

### 6.2. Non-Maximum Suppression (Maksimum Olmayanları Bastırma - NMS)
Kalın kenar şeridinin yalnızca merkez tepe noktasını korumak için her pikselin gradyan büyüklüğü, $\theta$ yönündeki iki komşusuyla ($q$ ve $r$) kıyaslanır:

$$M_{\text{NMS}}(i, j) = \begin{cases} M(i, j) & \text{eğer } M(i, j) \ge q \text{ ve } M(i, j) \ge r \\ 0 & \text{diğer durumlarda} \end{cases}$$

* **Sayısal Örnek:** Yatay değişim ($\theta = 0^\circ$) gösteren bir satırdaki kalın kenar kesitinin inceltilmesi:
  $$\text{Sobel Çıktısı: } [10,\ 50,\ \mathbf{120},\ 65,\ 10] \xrightarrow{\text{NMS}} [0,\ 0,\ \mathbf{120},\ 0,\ 0]$$

### 6.3. Çift Eşikleme (Double Thresholding)
Tek bir eşik değeri kullanıldığında gölgede kalan gerçek kenarlar kopar veya arka plan gürültüleri ekranda kalır. Bu nedenle görüntüdeki maksimum gradyan değerine oranlı **Yüksek Eşik ($T_{\text{high}}$)** ve **Düşük Eşik ($T_{\text{low}}$)** belirlenerek pikseller $3$ sınıfa ayrılır:
* $M_{\text{NMS}} \ge T_{\text{high}}$ $\rightarrow$ **Güçlü Kenar (`255`):** Kesin gerçek kenar pikseli.
* $T_{\text{low}} \le M_{\text{NMS}} < T_{\text{high}}$ $\rightarrow$ **Zayıf Kenar (`75`):** Şüpheli/ara kenar pikseli.
* $M_{\text{NMS}} < T_{\text{low}}$ $\rightarrow$ **Kenar Değil (`0`):** Doğrudan elenir.

### 6.4. Histerezis ile Kenar Takibi (Edge Tracking by Hysteresis)
`75` etiketli zayıf kenar piksellerinin korunup korunmayacağına **8-komşuluk ($N_8$)** bağlantılılığı ile karar verilir:
* Bir zayıf piksel (`75`), etrafındaki $8$ komşusundan en az biri **Güçlü Kenara (`255`)** temas ediyorsa (veya güçlü bir kenara bağlı zincirin parçasıysa) gerçek kenarın devamı kabul edilerek **`255`'e yükseltilir**.
* Hiçbir güçlü kenarla bağlantısı olmayan izole zayıf pikseller gürültü kabul edilerek **`0` yapılır**.

* **Sayısal Örnek:** $T_{\text{high}} = 80$, $T_{\text{low}} = 30$ seçildiğinde NMS sonrası oluşan $3 \times 4$'lük matrisin dönüşümü:

$$M_{\text{NMS}} = \begin{bmatrix} 0 & \mathbf{120} & 0 & 0 \\ 0 & \mathbf{45} & 0 & \mathbf{38} \\ 0 & 0 & 0 & 0 \end{bmatrix} \xrightarrow{\text{Çift Eşik}} \begin{bmatrix} 0 & \mathbf{255} & 0 & 0 \\ 0 & \mathbf{75} & 0 & \mathbf{75} \\ 0 & 0 & 0 & 0 \end{bmatrix} \xrightarrow{\text{Histerezis}} \begin{bmatrix} 0 & \mathbf{255} & 0 & 0 \\ 0 & \mathbf{255} & 0 & \mathbf{0} \\ 0 & 0 & 0 & 0 \end{bmatrix}$$

---

## 7. Algoritmaların Karşılaştırmalı Analizi

| Değerlendirme Kriteri | Prewitt Operatörü | Sobel Operatörü | Canny Kenar Dedektörü |
| :--- | :--- | :--- | :--- |
| **Matematiksel Yaklaşım** | Eşit ağırlıklı 1. derece türev (`[1, 1, 1]`) | Merkez ağırlıklı 1. derece türev (`[1, 2, 1]`) | Gaussian + Sobel + NMS + Histerezis |
| **Gürültü Bastırma Kapasitesi** | Düşük – Orta (tekil gürültülere duyarlı) | Orta – Yüksek (merkez katsayısı yumuşatma sağlar) | Çok Yüksek (ön yumuşatma + çift eşikleme) |
| **Kenar Kalınlığı** | Kalın (parlaklık geçişi boyunca çok pikselli) | Kalın (parlaklık geçişi boyunca çok pikselli) | İnce (NMS sayesinde tam $1$ piksel genişliğinde) |
| **Kenar Sürekliliği** | Aydınlanma değişimlerinde silikleşebilir | Prewitt'e göre daha belirgin kontrast sunar | Histerezis takibi sayesinde kesintisiz kontur üretir |
| **Çıktı Formatı** | Gri tonlamalı gradyan büyüklüğü haritası | Gri tonlamalı gradyan büyüklüğü haritası | Kesin ikili ($0$ ve $255$) kenar haritası |
| **Hesaplama Maliyeti** | Çok düşük (yalnızca toplama/çıkarma) | Düşük (merkez satır/sütunda $2$ çarpanı) | Yüksek (yön kuantizasyonu ve yığın taraması) |

---

## 8. Tam Python / NumPy Uygulama Kodu

Aşağıdaki kod, hazır filtre fonksiyonları kullanılmadan tüm aşamaları modüler olarak gerçekleştirmektedir:

```python
import matplotlib.pyplot as plt
import cv2
import numpy as np


def gaussian_cekirdegi_olustur(boyut, sigma):
    """Belirtilen boyut ve sigma değerine göre 2D Gaussian çekirdek matrisi üretir."""
    cekirdek = np.zeros((boyut, boyut))
    merkez = boyut // 2

    for i in range(boyut):
        for j in range(boyut):
            # Merkeze olan x ve y uzaklıkları
            x = i - merkez
            y = j - merkez

            # 2D Gaussian formülü
            hesaplama = (1 / (2 * np.pi * sigma ** 2)) * np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
            cekirdek[i, j] = hesaplama

    # Matrisin elemanları toplamı 1 olacak şekilde normalize et
    return cekirdek / np.sum(cekirdek)


def konvolusyon_uygula(goruntu, cekirdek):
    """Verilen görüntüye 2 boyutlu konvolüsyon uygular."""
    goruntu_yukseklik, goruntu_genislik = goruntu.shape
    cekirdek_yukseklik, cekirdek_genislik = cekirdek.shape

    # Çekirdeğin merkeze oturması için kenarlara eklenecek dolgu miktarı (padding)
    dolgu_yukseklik = cekirdek_yukseklik // 2
    dolgu_genislik = cekirdek_genislik // 2

    # Görüntünün kenarlarına orijinal kenar piksellerini kopyalayarak çerçeve ekle
    dolgulu_goruntu = np.pad(
        goruntu,
        ((dolgu_yukseklik, dolgu_yukseklik), (dolgu_genislik, dolgu_genislik)),
        mode='edge'
    )

    # Çıktı görüntüsü için boş bir matris oluştur
    cikti = np.zeros_like(goruntu, dtype=np.float32)

    # Kaydırmalı pencere işlemi
    for y in range(goruntu_yukseklik):
        for x in range(goruntu_genislik):
            bolge = dolgulu_goruntu[y:y + cekirdek_yukseklik, x:x + cekirdek_genislik]
            cikti[y, x] = np.sum(bolge * cekirdek)

    return cikti


def uint8_normallestir(matris):
    """Ondalıklı gradyan matrisini 0-255 görüntü aralığına ölçekler."""
    mutlak_matris = np.abs(matris)
    en_buyuk_deger = np.max(mutlak_matris)
    if en_buyuk_deger == 0:
        return np.zeros_like(matris, dtype=np.uint8)
    olceklenmis = (mutlak_matris / en_buyuk_deger) * 255.0
    return olceklenmis.astype(np.uint8)


def sobel_uygula(goruntu):
    """Sobel operatörü ile yatay (gx), dikey (gy) türevleri ve gradyan büyüklüğünü hesaplar."""
    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32)

    gx = konvolusyon_uygula(goruntu, sobel_x)
    gy = konvolusyon_uygula(goruntu, sobel_y)
    buyukluk = np.hypot(gx, gy)

    return gx, gy, buyukluk


def prewitt_uygula(goruntu):
    """Prewitt operatörü ile yatay (gx), dikey (gy) türevleri ve gradyan büyüklüğünü hesaplar."""
    prewitt_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float32)

    prewitt_y = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]
    ], dtype=np.float32)

    gx = konvolusyon_uygula(goruntu, prewitt_x)
    gy = konvolusyon_uygula(goruntu, prewitt_y)
    buyukluk = np.hypot(gx, gy)

    return gx, gy, buyukluk


def maksimum_olmayanlari_bastir(buyukluk, gx, gy):
    """
    Gradyan büyüklüğü ve gx, gy bileşenlerini kullanarak
    kalın kenarları 1 piksel inceliğine düşürür (Non-Maximum Suppression).
    """
    yukseklik, genislik = buyukluk.shape
    nms_cikti = np.zeros((yukseklik, genislik), dtype=np.float32)

    # Radyan cinsinden açıyı dereceye çevir ve [0, 180) aralığına taşı
    aci = np.rad2deg(np.arctan2(gy, gx))
    aci[aci < 0] += 180.0

    # Sınır pikselleri (1 piksel çerçeve) dışında tüm iç pikselleri tara
    for i in range(1, yukseklik - 1):
        for j in range(1, genislik - 1):
            teta = aci[i, j]
            mevcut_buyukluk = buyukluk[i, j]

            # 0 derece (Sağ ve Sol komşular)
            if (0 <= teta < 22.5) or (157.5 <= teta <= 180):
                komsu_1 = buyukluk[i, j + 1]
                komsu_2 = buyukluk[i, j - 1]
            # 45 derece (Sağ-Alt ve Sol-Üst komşular)
            elif 22.5 <= teta < 67.5:
                komsu_1 = buyukluk[i + 1, j + 1]
                komsu_2 = buyukluk[i - 1, j - 1]
            # 90 derece (Alt ve Üst komşular)
            elif 67.5 <= teta < 112.5:
                komsu_1 = buyukluk[i + 1, j]
                komsu_2 = buyukluk[i - 1, j]
            # 135 derece (Sol-Alt ve Sağ-Üst komşular)
            else:
                komsu_1 = buyukluk[i + 1, j - 1]
                komsu_2 = buyukluk[i - 1, j + 1]

            # Yerel maksimum kontrolü
            if mevcut_buyukluk >= komsu_1 and mevcut_buyukluk >= komsu_2:
                nms_cikti[i, j] = mevcut_buyukluk
            else:
                nms_cikti[i, j] = 0.0

    return nms_cikti


def histerezis_esikleme(nms_kenarlar, dusuk_oran=0.05, yuksek_oran=0.15):
    """
    Çift eşikleme ve 8-komşuluk tabanlı histerezis takibi ile
    zayıf kenarları filtreler ve kesin ikili kenar haritasını üretir.
    """
    yukseklik, genislik = nms_kenarlar.shape
    GUCLU = 255
    ZAYIF = 75

    # Görüntünün maksimum gradyanına göre dinamik eşik hesaplama
    yuksek_esik = np.max(nms_kenarlar) * yuksek_oran
    dusuk_esik = yuksek_esik * dusuk_oran

    sonuc = np.zeros((yukseklik, genislik), dtype=np.uint8)

    # Güçlü ve zayıf piksel koordinatlarını belirle
    guclu_satir, guclu_sutun = np.where(nms_kenarlar >= yuksek_esik)
    zayif_satir, zayif_sutun = np.where((nms_kenarlar >= dusuk_esik) & (nms_kenarlar < yuksek_esik))

    sonuc[guclu_satir, guclu_sutun] = GUCLU
    sonuc[zayif_satir, zayif_sutun] = ZAYIF

    # Tüm güçlü pikselleri başlangıç noktası olarak yığına (stack) ekle
    yigin = list(zip(guclu_satir, guclu_sutun))

    # 8-komşuluk yön vektörleri
    komsular = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    while yigin:
        satir, sutun = yigin.pop()
        for d_satir, d_sutun in komsular:
            komsu_satir, komsu_sutun = satir + d_satir, sutun + d_sutun
            if 0 <= komsu_satir < yukseklik and 0 <= komsu_sutun < genislik:
                if sonuc[komsu_satir, komsu_sutun] == ZAYIF:
                    sonuc[komsu_satir, komsu_sutun] = GUCLU
                    yigin.append((komsu_satir, komsu_sutun))

    # Güçlü kenarlara bağlanamayan tüm zayıf pikselleri temizle
    sonuc[sonuc != GUCLU] = 0

    return sonuc


def canny_kenar_tespiti(goruntu, cekirdek_boyutu=5, sigma=1.4, dusuk_oran=0.05, yuksek_oran=0.15):
    """4 aşamalı uçtan uca Canny kenar tespit hattı."""
    g_cekirdek = gaussian_cekirdegi_olustur(cekirdek_boyutu, sigma)
    yumusatilmis = konvolusyon_uygula(goruntu, g_cekirdek)
    gx, gy, buyukluk = sobel_uygula(yumusatilmis)
    nms = maksimum_olmayanlari_bastir(buyukluk, gx, gy)
    kenarlar = histerezis_esikleme(nms, dusuk_oran=dusuk_oran, yuksek_oran=yuksek_oran)

    return yumusatilmis, buyukluk, nms, kenarlar


# ==================== UYGULAMA VE GÖRSELLEŞTİRME ====================

gri_goruntu = cv2.imread(
    '/home/hasan/Projects/Image-processing---Edge-detection/images/images 2.jpeg',
    cv2.IMREAD_GRAYSCALE
)

if gri_goruntu is not None:
    yumusatilmis, sobel_buyukluk, nms_goruntu, canny_goruntu = canny_kenar_tespiti(
        gri_goruntu, cekirdek_boyutu=5, sigma=1.4, dusuk_oran=0.08, yuksek_oran=0.20
    )
    _, _, prewitt_buyukluk = prewitt_uygula(yumusatilmis)

    sekil, eksenler = plt.subplots(2, 2, figsize=(12, 10))

    eksenler[0, 0].imshow(yumusatilmis, cmap="gray")
    eksenler[0, 0].set_title("1. Gaussian Yumuşatılmış Görüntü")

    eksenler[0, 1].imshow(uint8_normallestir(prewitt_buyukluk), cmap="gray")
    eksenler[0, 1].set_title("2. Prewitt Kenar Tespiti")

    eksenler[1, 0].imshow(uint8_normallestir(sobel_buyukluk), cmap="gray")
    eksenler[1, 0].set_title("3. Sobel Kenar Tespiti")

    eksenler[1, 1].imshow(canny_goruntu, cmap="gray")
    eksenler[1, 1].set_title("4. Canny Kenar Tespiti (NMS + Histerezis)")

    for eksen in eksenler.flat:
        eksen.axis("off")

    plt.tight_layout()
    plt.savefig("karsilastirma_sonuc.png", dpi=200, bbox_inches="tight")
    plt.show()
else:
    print("Hata: Görüntü okunamadı, dosya yolunu kontrol edin.")
```