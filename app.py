import matplotlib.pyplot as plt
import cv2
import numpy as np
import time


def gaussian_cekirdegi_olustur(boyut, sigma):
    cekirdek = np.zeros((boyut, boyut))
    merkez = boyut // 2

    for i in range(boyut):
        for j in range(boyut):
            x = i - merkez
            y = j - merkez

            hesaplama = (1 / (2 * np.pi * sigma ** 2)) * np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
            cekirdek[i, j] = hesaplama

    return cekirdek / np.sum(cekirdek)


ornek_gaussian_filtre = gaussian_cekirdegi_olustur(5, 1.4)
print("5x5 Gaussian Çekirdeği:\n", np.round(ornek_gaussian_filtre, 3))


def konvolusyon_uygula(goruntu, cekirdek):

    goruntu_yukseklik, goruntu_genislik = goruntu.shape
    cekirdek_yukseklik, cekirdek_genislik = cekirdek.shape

    dolgu_yukseklik = cekirdek_yukseklik // 2
    dolgu_genislik = cekirdek_genislik // 2

    dolgulu_goruntu = np.pad(
        goruntu,
        ((dolgu_yukseklik, dolgu_yukseklik), (dolgu_genislik, dolgu_genislik)),
        mode='edge'
    )

    cikti = np.zeros_like(goruntu, dtype=np.float32)

    for y in range(goruntu_yukseklik):
        for x in range(goruntu_genislik):

            bolge = dolgulu_goruntu[y:y + cekirdek_yukseklik, x:x + cekirdek_genislik]

            cikti[y, x] = np.sum(bolge * cekirdek)

    return cikti


def uint8_normallestir(matris):
    mutlak_matris = np.abs(matris)
    en_buyuk_deger = np.max(mutlak_matris)
    if en_buyuk_deger == 0:
        return np.zeros_like(matris, dtype=np.uint8)
    olceklenmis = (mutlak_matris / en_buyuk_deger) * 255.0
    return olceklenmis.astype(np.uint8)


def sobel_uygula(goruntu):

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

    yukseklik, genislik = buyukluk.shape
    nms_cikti = np.zeros((yukseklik, genislik), dtype=np.float32)

    aci = np.rad2deg(np.arctan2(gy, gx))
    aci[aci < 0] += 180.0

    for i in range(1, yukseklik - 1):
        for j in range(1, genislik - 1):
            teta = aci[i, j]
            mevcut_buyukluk = buyukluk[i, j]

            if (0 <= teta < 22.5) or (157.5 <= teta <= 180):
                komsu_1 = buyukluk[i, j + 1]
                komsu_2 = buyukluk[i, j - 1]
            elif 22.5 <= teta < 67.5:
                komsu_1 = buyukluk[i + 1, j + 1]
                komsu_2 = buyukluk[i - 1, j - 1]
            elif 67.5 <= teta < 112.5:
                komsu_1 = buyukluk[i + 1, j]
                komsu_2 = buyukluk[i - 1, j]
            else:
                komsu_1 = buyukluk[i + 1, j - 1]
                komsu_2 = buyukluk[i - 1, j + 1]

            if mevcut_buyukluk >= komsu_1 and mevcut_buyukluk >= komsu_2:
                nms_cikti[i, j] = mevcut_buyukluk
            else:
                nms_cikti[i, j] = 0.0

    return nms_cikti


def histerezis_esikleme(nms_kenarlar, dusuk_oran=0.05, yuksek_oran=0.15):

    yukseklik, genislik = nms_kenarlar.shape
    GUCLU = 255
    ZAYIF = 75

    yuksek_esik = np.max(nms_kenarlar) * yuksek_oran
    dusuk_esik = yuksek_esik * dusuk_oran

    sonuc = np.zeros((yukseklik, genislik), dtype=np.uint8)

    guclu_satir, guclu_sutun = np.where(nms_kenarlar >= yuksek_esik)
    zayif_satir, zayif_sutun = np.where((nms_kenarlar >= dusuk_esik) & (nms_kenarlar < yuksek_esik))

    sonuc[guclu_satir, guclu_sutun] = GUCLU
    sonuc[zayif_satir, zayif_sutun] = ZAYIF

    yigin = list(zip(guclu_satir, guclu_sutun))

    komsular = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1)
    ]

    while yigin:
        satir, sutun = yigin.pop()
        for d_satir, d_sutun in komsular:
            komsu_satir, komsu_sutun = satir + d_satir, sutun + d_sutun
            if 0 <= komsu_satir < yukseklik and 0 <= komsu_sutun < genislik:
                if sonuc[komsu_satir, komsu_sutun] == ZAYIF:
                    sonuc[komsu_satir, komsu_sutun] = GUCLU
                    yigin.append((komsu_satir, komsu_sutun))

    sonuc[sonuc != GUCLU] = 0

    return sonuc


def canny_kenar_tespiti(goruntu, cekirdek_boyutu=5, sigma=1.4, dusuk_oran=0.05, yuksek_oran=0.15):
    # 1. Gaussian Gürültü Azaltma
    g_cekirdek = gaussian_cekirdegi_olustur(cekirdek_boyutu, sigma)
    yumusatilmis = konvolusyon_uygula(goruntu, g_cekirdek)

    # 2. Sobel Gradyan Büyüklüğü ve Yön Bileşenleri
    gx, gy, buyukluk = sobel_uygula(yumusatilmis)

    # 3. Non-Maximum Suppression (1 piksel inceltme)git
    nms = maksimum_olmayanlari_bastir(buyukluk, gx, gy)

    # 4. Çift Eşikleme ve Histerezis
    kenarlar = histerezis_esikleme(nms, dusuk_oran=dusuk_oran, yuksek_oran=yuksek_oran)

    return yumusatilmis, buyukluk, nms, kenarlar


# ==================== UYGULAMA VE GÖRSELLEŞTİRME ====================

gri_goruntu = cv2.imread(
    '/home/hasan/Projects/Image-processing---Edge-detection/images/images 4.jpeg',
    cv2.IMREAD_GRAYSCALE
)

if gri_goruntu is not None:
    cekirdek = gaussian_cekirdegi_olustur(boyut=9, sigma=1.4)
    yumusatilmis_goruntu = konvolusyon_uygula(gri_goruntu, cekirdek)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(gri_goruntu, cmap='gray')
    plt.title('Orijinal Görüntü')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(yumusatilmis_goruntu, cmap='gray')
    plt.title('Gaussian Filtresi Uygulanmış')
    plt.axis('off')
    plt.show()

    sobel_gx, sobel_gy, sobel_buyukluk = sobel_uygula(yumusatilmis_goruntu)
    prewitt_gx, prewitt_gy, prewitt_buyukluk = prewitt_uygula(yumusatilmis_goruntu)

    sekil, eksenler = plt.subplots(2, 3, figsize=(14, 8))

    eksenler[0, 0].imshow(uint8_normallestir(sobel_gx), cmap="gray")
    eksenler[0, 0].set_title("Sobel Gx (Dikey Kenarlar)")

    eksenler[0, 1].imshow(uint8_normallestir(sobel_gy), cmap="gray")
    eksenler[0, 1].set_title("Sobel Gy (Yatay Kenarlar)")

    eksenler[0, 2].imshow(uint8_normallestir(sobel_buyukluk), cmap="gray")
    eksenler[0, 2].set_title("Sobel Gradyan Büyüklüğü (M)")

    eksenler[1, 0].imshow(uint8_normallestir(prewitt_gx), cmap="gray")
    eksenler[1, 0].set_title("Prewitt Gx (Dikey Kenarlar)")

    eksenler[1, 1].imshow(uint8_normallestir(prewitt_gy), cmap="gray")
    eksenler[1, 1].set_title("Prewitt Gy (Yatay Kenarlar)")

    eksenler[1, 2].imshow(uint8_normallestir(prewitt_buyukluk), cmap="gray")
    eksenler[1, 2].set_title("Prewitt Gradyan Büyüklüğü (M)")

    for eksen in eksenler.flat:
        eksen.axis("off")

    plt.tight_layout()
    plt.show()

    nms_kenarlar = maksimum_olmayanlari_bastir(sobel_buyukluk, sobel_gx, sobel_gy)

    sekil, eksenler = plt.subplots(1, 2, figsize=(12, 5))
    eksenler[0].imshow(uint8_normallestir(sobel_buyukluk), cmap="gray")
    eksenler[0].set_title("Sobel Gradyan Büyüklüğü (Kalın Kenarlar)")
    eksenler[0].axis("off")

    eksenler[1].imshow(uint8_normallestir(nms_kenarlar), cmap="gray")
    eksenler[1].set_title("Non-Maximum Suppression (1 Piksel İnceltilmiş)")
    eksenler[1].axis("off")

    plt.tight_layout()
    plt.show()

    yumusatilmis, sobel_buyukluk, nms_goruntu, canny_goruntu = canny_kenar_tespiti(
        gri_goruntu, cekirdek_boyutu=5, sigma=2.4, dusuk_oran=0.08, yuksek_oran=0.20
    )
    _, _, prewitt_buyukluk = prewitt_uygula(yumusatilmis)

    sekil, eksenler = plt.subplots(2, 3, figsize=(12, 10))

    eksenler[0, 0].imshow(gri_goruntu, cmap="gray")
    eksenler[0, 0].set_title("1. Orijinal Görüntü")

    eksenler[0, 1].imshow(yumusatilmis, cmap="gray")
    eksenler[0, 1].set_title("2. Gaussian Yumuşatılmış Görüntü")

    eksenler[0, 2].imshow(uint8_normallestir(prewitt_buyukluk), cmap="gray")
    eksenler[0, 2].set_title("3. Prewitt Kenar Tespiti")

    eksenler[1, 0].imshow(uint8_normallestir(sobel_buyukluk), cmap="gray")
    eksenler[1, 0].set_title("4. Sobel Kenar Tespiti")

    eksenler[1, 1].imshow(uint8_normallestir(nms_kenarlar), cmap="gray")
    eksenler[1, 1].set_title("5. Non-Maximum Suppression")

    eksenler[1, 2].imshow(canny_goruntu, cmap="gray")
    eksenler[1, 2].set_title("6. Canny Kenar Tespiti (NMS + Histerezis)")

    for eksen in eksenler.flat:
        eksen.axis("off")

    plt.tight_layout()
    plt.savefig("karsilastirma_sonuc.png", dpi=200, bbox_inches="tight")
    plt.show()
else:
    print("Hata: Görüntü okunamadı, dosya yolunu kontrol edin.")

