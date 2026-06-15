"""
uciqe.py
========
UCIQE — Underwater Color Image Quality Evaluation (Yang & Sowmya, 2015)
    UCIQE = c1*std(chroma) + c2*contrast(luminance) + c3*mean(saturation)

GÜNCEL/DÜZELTİLMİŞ (tez ucfix): doygunluk SINIRLI standart formülle
    sat = chroma / sqrt(chroma² + L²)   ∈ [0,1]
hesaplanır (Yang&Sowmya). Eski 'chroma/L' (sınırsız) sürüm karanlık
piksellerde patlayıp UCIQE'yi ~0.9'a şişiriyordu — tez/CSV/figür bu
sınırlı sürümü kullanır, değerler ~0.4-0.6 aralığında çıkar.
Doğrulandı: C111/770_img_ → UCIQE=0.499 (per_image_ucfix.csv ile birebir).

Girdi: uint8 BGR görüntü. YÜKSEK = DAHA İYİ.
"""

import cv2
import numpy as np


def compute_uciqe(img):
    c1, c2, c3 = 0.4680, 0.2745, 0.2576
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
    L = lab[:, :, 0] / 255.0                  # parlaklık [0,1]
    a = lab[:, :, 1] / 255.0
    b = lab[:, :, 2] / 255.0

    # 1) Kroma standart sapması
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std()

    # 2) Parlaklık kontrastı: en parlak %1 - en karanlık %1
    Lf = np.sort(L.ravel())
    n = len(Lf)
    k = max(int(0.01 * n), 1)
    con_l = Lf[-k:].mean() - Lf[:k].mean()

    # 3) Ortalama doygunluk — SINIRLI (standart): chroma / sqrt(chroma² + L²) ∈ [0,1]
    sat = chroma / np.sqrt(chroma ** 2 + L ** 2 + 1e-8)
    mu_s = sat.mean()

    return float(c1 * sigma_c + c2 * con_l + c3 * mu_s)
