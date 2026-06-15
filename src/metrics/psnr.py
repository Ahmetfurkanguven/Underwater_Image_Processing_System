"""
psnr.py
=======
PSNR — Peak Signal-to-Noise Ratio (dB), piksel-düzeyi sadakat.

Tezdeki kanonik referans (underwater_enhancer/metrics.py) skimage'in
peak_signal_noise_ratio fonksiyonunu kullanır. Burada skimage varsa o
kullanılır (birebir aynı sonuç); yoksa matematiksel olarak ÖZDEŞ olan
saf-numpy karşılığına düşer.

Argümanlar simetriktir (MSE simetrik). reference yoksa None döner.
"""

import cv2
import numpy as np

try:
    from skimage.metrics import peak_signal_noise_ratio as _sk_psnr
    _HAS_SK = True
except Exception:
    _HAS_SK = False


def compute_psnr(img_a, img_b):
    if img_a is None or img_b is None:
        return None

    # Boyut uyuşmazlığında ikinciyi birinciye ölçekle
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]))

    if _HAS_SK:
        return float(_sk_psnr(img_a, img_b, data_range=255))

    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))
