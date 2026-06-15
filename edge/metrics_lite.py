"""
metrics_lite.py — Jetson canlı feed için referanssız metrikler (UIQM, UCIQE)
============================================================================
src/metrics ile BİREBİR aynı formül; torch gerektirmez (cv2 + numpy).
Canlı kamera akışında referans olmadığı için yalnızca UIQM/UCIQE hesaplanır.
"""

import cv2
import numpy as np


def _att_mean(x, a=0.1):
    x = np.sort(x.ravel())
    n = len(x)
    lo = int(np.floor(a * n))
    hi = int(np.ceil((1 - a) * n))
    t = x[lo:hi]
    return t.mean() if t.size else 0.0


def _uicm(img):
    R = img[:, :, 2].astype(np.float64); G = img[:, :, 1].astype(np.float64); B = img[:, :, 0].astype(np.float64)
    RG = R - G; YB = (R + G) / 2.0 - B
    mu = np.sqrt(_att_mean(RG) ** 2 + _att_mean(YB) ** 2)
    var = np.sqrt(RG.var() + YB.var())
    return -0.0268 * mu + 0.1586 * var


def _eme(ch, window=10):
    h, w = ch.shape
    k1 = max(h // window, 1); k2 = max(w // window, 1)
    s = 0.0; b = 0
    for i in range(k1):
        for j in range(k2):
            blk = ch[i * window:(i + 1) * window, j * window:(j + 1) * window]
            if blk.size == 0:
                continue
            mx = blk.max(); mn = blk.min()
            if mn <= 0:
                mn = 1.0
            if mx <= 0:
                continue
            s += np.log(mx / mn); b += 1
    return (2.0 / max(b, 1)) * s


def _uism(img):
    uism = 0.0
    for ch, lam in {2: 0.299, 1: 0.587, 0: 0.114}.items():
        c = img[:, :, ch].astype(np.float64)
        sx = cv2.Sobel(c, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(c, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.hypot(sx, sy)
        uism += lam * _eme(c * (edges / (edges.max() + 1e-8)))
    return uism


def _uiconm(img, window=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    k1 = max(h // window, 1); k2 = max(w // window, 1)
    val = 0.0; b = 0
    for i in range(k1):
        for j in range(k2):
            blk = gray[i * window:(i + 1) * window, j * window:(j + 1) * window]
            if blk.size == 0:
                continue
            mx = blk.max(); mn = blk.min()
            if (mx + mn) == 0:
                continue
            c = (mx - mn) / (mx + mn + 1e-8)
            if c > 0:
                val += c * np.log(c + 1e-8)
            b += 1
    return (1.0 / max(b, 1)) * val


def compute_uiqm(img):
    return float(0.0282 * _uicm(img) + 0.2953 * _uism(img) + 3.5753 * _uiconm(img))


def compute_uciqe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
    L = lab[:, :, 0] / 255.0; a = lab[:, :, 1] / 255.0; b = lab[:, :, 2] / 255.0
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std()
    Lf = np.sort(L.ravel()); n = len(Lf); k = max(int(0.01 * n), 1)
    con_l = Lf[-k:].mean() - Lf[:k].mean()
    # SINIRLI doygunluk (standart Yang&Sowmya): chroma/sqrt(chroma²+L²) ∈ [0,1]
    sat = chroma / np.sqrt(chroma ** 2 + L ** 2 + 1e-8)
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * sat.mean())
