"""
uwenhance.metrics
=================
Sualtı görüntü kalite metrikleri — tezdeki ('Ours'/C111) değerleri BİREBİR
üreten kanonik implementasyonlar.

Referanslı (ground-truth gerekir):
    psnr(a, b)   — Peak Signal-to-Noise Ratio (dB)        ↑ daha iyi
    ssim(a, b)   — Structural Similarity Index [0,1]       ↑ daha iyi

Referanssız (yalnız iyileştirilmiş görüntü):
    uiqm(img)    — Underwater Image Quality Measure (Panetta 2016)   ↑ daha iyi
    uciqe(img)   — Underwater Color Image Quality Evaluation
                   (Yang & Sowmya 2015, SINIRLI doygunluk)           ↑ daha iyi

compute_all(img, reference=None) → tüm metrikleri tek sözlükte döner.

Girdi konvansiyonu: uint8 BGR (OpenCV).
"""

from __future__ import annotations

import cv2
import numpy as np

try:
    from skimage.metrics import peak_signal_noise_ratio as _sk_psnr
    from skimage.metrics import structural_similarity as _sk_ssim
    _HAS_SK = True
except Exception:  # pragma: no cover
    _HAS_SK = False


# ── PSNR ─────────────────────────────────────────────────────────────────────
def psnr(img_a, img_b):
    """PSNR (dB). skimage varsa onu kullanır; yoksa özdeş numpy karşılığı."""
    if img_a is None or img_b is None:
        return None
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


# ── SSIM ─────────────────────────────────────────────────────────────────────
def _gaussian_kernel(size=11, sigma=1.5):
    ax = np.linspace(-(size - 1) / 2.0, (size - 1) / 2.0, size)
    g = np.exp(-0.5 * np.square(ax) / np.square(sigma))
    k = np.outer(g, g)
    return k / np.sum(k)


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
        x, y = a[:, :, ch], b[:, :, ch]
        mu_x = cv2.filter2D(x, -1, kernel)
        mu_y = cv2.filter2D(y, -1, kernel)
        sigma_x = cv2.filter2D(x * x, -1, kernel) - mu_x ** 2
        sigma_y = cv2.filter2D(y * y, -1, kernel) - mu_y ** 2
        sigma_xy = cv2.filter2D(x * y, -1, kernel) - mu_x * mu_y
        num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        den = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
        scores.append(np.mean(num / (den + 1e-8)))
    return float(np.mean(scores))


def ssim(img_a, img_b):
    """SSIM [0,1]. skimage varsa onu kullanır (channel_axis=2, data_range=255)."""
    if img_a is None or img_b is None:
        return None
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]))
    if _HAS_SK:
        return float(_sk_ssim(img_a, img_b, channel_axis=2, data_range=255))
    return _fallback_ssim(img_a, img_b)


# ── UIQM (Panetta 2016) ───────────────────────────────────────────────────────
def _asymmetric_alpha_trimmed_mean(x, alpha_l=0.1, alpha_r=0.1):
    x = np.sort(x.ravel())
    n = len(x)
    lo = int(np.floor(alpha_l * n))
    hi = int(np.ceil((1 - alpha_r) * n))
    trimmed = x[lo:hi]
    return trimmed.mean() if trimmed.size else 0.0


def _uicm(img):
    R = img[:, :, 2].astype(np.float64)
    G = img[:, :, 1].astype(np.float64)
    B = img[:, :, 0].astype(np.float64)
    RG = R - G
    YB = (R + G) / 2.0 - B
    mu_rg = _asymmetric_alpha_trimmed_mean(RG)
    mu_yb = _asymmetric_alpha_trimmed_mean(YB)
    mu_term = np.sqrt(mu_rg ** 2 + mu_yb ** 2)
    var_term = np.sqrt(RG.var() + YB.var())
    return float(-0.0268 * mu_term + 0.1586 * var_term)


def _eme(channel, window=10):
    h, w = channel.shape
    k1, k2 = max(h // window, 1), max(w // window, 1)
    eme, blocks = 0.0, 0
    for i in range(k1):
        for j in range(k2):
            blk = channel[i * window:(i + 1) * window, j * window:(j + 1) * window]
            if blk.size == 0:
                continue
            mx, mn = blk.max(), blk.min()
            if mn <= 0:
                mn = 1.0
            if mx <= 0:
                continue
            eme += np.log(mx / mn)
            blocks += 1
    return (2.0 / max(blocks, 1)) * eme


def _uism(img):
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


def _uiconm(img, window=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    k1, k2 = max(h // window, 1), max(w // window, 1)
    val, blocks = 0.0, 0
    for i in range(k1):
        for j in range(k2):
            blk = gray[i * window:(i + 1) * window, j * window:(j + 1) * window]
            if blk.size == 0:
                continue
            mx, mn = blk.max(), blk.min()
            if (mx + mn) == 0:
                continue
            contrast = (mx - mn) / (mx + mn + 1e-8)
            if contrast > 0:
                val += contrast * np.log(contrast + 1e-8)
            blocks += 1
    return float((1.0 / max(blocks, 1)) * val)


def uiqm(img):
    """UIQM = c1*UICM + c2*UISM + c3*UIConM (Panetta et al., 2016)."""
    c1, c2, c3 = 0.0282, 0.2953, 3.5753
    return float(c1 * _uicm(img) + c2 * _uism(img) + c3 * _uiconm(img))


# ── UCIQE (Yang & Sowmya 2015) ─────────────────────────────────────────────────
def uciqe(img):
    """UCIQE = c1*std(chroma) + c2*contrast(L) + c3*mean(saturation).

    Doygunluk SINIRLI standart formülle: sat = chroma/√(chroma²+L²) ∈ [0,1].
    (Tezdeki figür/CSV değerlerini birebir üretir; değerler ~0.4-0.6.)
    """
    c1, c2, c3 = 0.4680, 0.2745, 0.2576
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
    L = lab[:, :, 0] / 255.0
    a = lab[:, :, 1] / 255.0
    b = lab[:, :, 2] / 255.0
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std()
    Lf = np.sort(L.ravel())
    k = max(int(0.01 * len(Lf)), 1)
    con_l = Lf[-k:].mean() - Lf[:k].mean()
    sat = chroma / np.sqrt(chroma ** 2 + L ** 2 + 1e-8)
    mu_s = sat.mean()
    return float(c1 * sigma_c + c2 * con_l + c3 * mu_s)


# ── Toplu ─────────────────────────────────────────────────────────────────────
def compute_all(img, reference=None):
    """Tüm metrikleri tek sözlükte döner. reference verilirse PSNR/SSIM dahil."""
    out = {"uiqm": uiqm(img), "uciqe": uciqe(img)}
    if reference is not None:
        out["psnr"] = psnr(reference, img)
        out["ssim"] = ssim(reference, img)
    return out


__all__ = ["psnr", "ssim", "uiqm", "uciqe", "compute_all"]
