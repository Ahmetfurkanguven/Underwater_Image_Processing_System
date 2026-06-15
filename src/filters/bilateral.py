import cv2
import numpy as np

def bilateral_filter(img, d=7, sigma_color=50, sigma_space=50):
    """
    Bilateral filter, geleneksel yumuşatma (Gauss vs.) yöntemlerinin aksine
    kenar çizgilerini ve objelerin form yapılarını koruyarak uzamsal 
    gürültüyü azaltan güçlü bir fonksiyondur.

    Parametreler:
        img         (np.ndarray): Orijinal 3 kanallı BGR görüntü matrisi.
        d           (int)       : Her piksel etrafında dikkate alınacak dairesel çap (komşuluk boyutu).
        sigma_color (float)     : Renk aralığı filtresi (Pikselin rengine ne kadar sadık kalınacağı).
        sigma_space (float)     : Koordinat uzayı filtresi (Uzak piksellerin ağırlığı).

    Dönüş:
        np.ndarray: Yumuşatılmış ve gürültüden arındırılmış temiz BGR görüntü.
    """
    if img is None:
        raise ValueError("bilateral_filter: Giriş görüntüsü (input image) bulunamadı.")

    # OpenCV kütüphanesinin sağladığı optimize edilmiş C++ tabanlı
    # cv2.bilateralFilter komutu çağrılarak iş yükü kütüphaneye devrediliyor.
    filtered = cv2.bilateralFilter(img, d, sigma_color, sigma_space)

    return filtered
