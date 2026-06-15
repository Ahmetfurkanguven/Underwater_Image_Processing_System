"""
ssim.py
=======
SSIM — Structural Similarity Index [0,1], yapısal benzerlik.

Tezdeki kanonik referans (underwater_enhancer/metrics.py) skimage'in
structural_similarity fonksiyonunu (channel_axis=2, data_range=255,
varsayılan 7x7 uniform pencere) kullanır. Burada skimage varsa o kullanılır
(birebir aynı sonuç); yoksa yaklaşık bir Gauss-pencereli karşılığa düşer.

Argümanlar simetriktir. reference yoksa None döner.
"""

import cv2
import numpy as np

try:
    from skimage.metrics import structural_similarity as _sk_ssim
    _HAS_SK = True
except Exception:
    _HAS_SK = False


def _gaussian_kernel(size=11, sigma=1.5):
    ax = np.linspace(-(size - 1) / 2.0, (size - 1) / 2.0, size)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sigma))
    kernel = np.outer(gauss, gauss)
    return kernel / np.sum(kernel)


def _fallback_ssim(img_a, img_b):
    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
        b = b[:, :, None]

    kernel = _gaussian_kernel(11, 1.5)
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    scores = []
    for ch in range(a.shape[2]):
        x = a[:, :, ch]
        y = b[:, :, ch]
        mu_x = cv2.filter2D(x, -1, kernel)
        mu_y = cv2.filter2D(y, -1, kernel)
        sigma_x = cv2.filter2D(x * x, -1, kernel) - mu_x ** 2
        sigma_y = cv2.filter2D(y * y, -1, kernel) - mu_y ** 2
        sigma_xy = cv2.filter2D(x * y, -1, kernel) - mu_x * mu_y
        num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        den = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
        scores.append(np.mean(num / (den + 1e-8)))
    return float(np.mean(scores))


def compute_ssim(img_a, img_b):
    if img_a is None or img_b is None:
        return None

    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]))

    if _HAS_SK:
        return float(_sk_ssim(img_a, img_b, channel_axis=2, data_range=255))

    return _fallback_ssim(img_a, img_b)
