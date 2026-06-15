"""
uiqm.py
=======
UIQM — Underwater Image Quality Measure (Panetta et al., 2016)
    UIQM = c1*UICM + c2*UISM + c3*UIConM

Bu implementasyon, tezdeki sonuçları üreten kanonik referans
(underwater_enhancer/metrics.py) ile BİREBİR aynıdır. Arayüz, grid-search
ve DL karşılaştırması aynı formülü kullanır → tutarlı sonuç.

Girdi: uint8 BGR görüntü. YÜKSEK = DAHA İYİ.
"""

import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Yardımcı: asimetrik alpha-trimmed mean (UICM için)
# ──────────────────────────────────────────────────────────────────────────────
def _asymmetric_alpha_trimmed_mean(x, alpha_l=0.1, alpha_r=0.1):
    x = np.sort(x.ravel())
    n = len(x)
    lo = int(np.floor(alpha_l * n))
    hi = int(np.ceil((1 - alpha_r) * n))
    trimmed = x[lo:hi]
    return trimmed.mean() if trimmed.size else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# 1) UICM — Underwater Image Colorfulness Measure
# ──────────────────────────────────────────────────────────────────────────────
def UICM(img):
    R = img[:, :, 2].astype(np.float64)
    G = img[:, :, 1].astype(np.float64)
    B = img[:, :, 0].astype(np.float64)
    RG = R - G
    YB = (R + G) / 2.0 - B

    mu_rg = _asymmetric_alpha_trimmed_mean(RG)
    mu_yb = _asymmetric_alpha_trimmed_mean(YB)
    var_rg = RG.var()
    var_yb = YB.var()

    mu_term = np.sqrt(mu_rg ** 2 + mu_yb ** 2)
    var_term = np.sqrt(var_rg + var_yb)
    return float(-0.0268 * mu_term + 0.1586 * var_term)


# ──────────────────────────────────────────────────────────────────────────────
# Yardımcı: EME (Enhancement Measure Estimation) — blok bazlı log-kontrast
# ──────────────────────────────────────────────────────────────────────────────
def _eme(channel, window=10):
    """Görüntüyü ~window x window bloğa böler, her blokta log(max/min) toplar."""
    h, w = channel.shape
    k1 = max(h // window, 1)
    k2 = max(w // window, 1)
    eme = 0.0
    blocks = 0
    for i in range(k1):
        for j in range(k2):
            blk = channel[i * window:(i + 1) * window,
                          j * window:(j + 1) * window]
            if blk.size == 0:
                continue
            mx = blk.max()
            mn = blk.min()
            if mn <= 0:
                mn = 1.0  # log(0) koruması
            if mx <= 0:
                continue
            eme += np.log(mx / mn)
            blocks += 1
    return (2.0 / max(blocks, 1)) * eme


# ──────────────────────────────────────────────────────────────────────────────
# 2) UISM — Underwater Image Sharpness Measure (Sobel kenar + EME, kanal ağırlıklı)
# ──────────────────────────────────────────────────────────────────────────────
def UISM(img):
    weights = {2: 0.299, 1: 0.587, 0: 0.114}  # R, G, B
    uism = 0.0
    for ch, lam in weights.items():
        c = img[:, :, ch].astype(np.float64)
        sob_x = cv2.Sobel(c, cv2.CV_64F, 1, 0, ksize=3)
        sob_y = cv2.Sobel(c, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.hypot(sob_x, sob_y)
        edge_map = c * (edges / (edges.max() + 1e-8))
        uism += lam * _eme(edge_map)
    return float(uism)


# ──────────────────────────────────────────────────────────────────────────────
# 3) UIConM — Underwater Image Contrast Measure (logAMEE, yoğunluk üzerinden)
# ──────────────────────────────────────────────────────────────────────────────
def UIConM(img, window=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    k1 = max(h // window, 1)
    k2 = max(w // window, 1)
    val = 0.0
    blocks = 0
    for i in range(k1):
        for j in range(k2):
            blk = gray[i * window:(i + 1) * window,
                       j * window:(j + 1) * window]
            if blk.size == 0:
                continue
            mx = blk.max()
            mn = blk.min()
            if (mx + mn) == 0:
                continue
            contrast = (mx - mn) / (mx + mn + 1e-8)
            if contrast > 0:
                val += contrast * np.log(contrast + 1e-8)
            blocks += 1
    return float((1.0 / max(blocks, 1)) * val)


# ──────────────────────────────────────────────────────────────────────────────
# Final UIQM
# ──────────────────────────────────────────────────────────────────────────────
def compute_uiqm(img):
    """UIQM = c1*UICM + c2*UISM + c3*UIConM (standart literatür ağırlıkları)."""
    c1, c2, c3 = 0.0282, 0.2953, 3.5753
    return float(c1 * UICM(img) + c2 * UISM(img) + c3 * UIConM(img))
