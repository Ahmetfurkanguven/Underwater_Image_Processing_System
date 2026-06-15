"""
uwenhance.filters
=================
Klasik sualtı görüntü iyileştirme bloklarının bağımsız implementasyonu.
Tümü: uint8 BGR girdi → uint8 BGR çıktı (OpenCV konvansiyonu). Yalnız cv2 + numpy.

Bloklar:
    gray_world          — Gray-World renk dengesi (parametresiz)
    clahe               — CLAHE (LAB L kanalı), kontrast
    bilateral           — kenar koruyucu yumuşatma
    dark_channel_prior  — DCP + Guided Filter, saçılma/sis giderme
"""

from __future__ import annotations

import cv2
import numpy as np


def gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-World varsayımı: her kanalın ortalamasını global griye çeker."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    gains = gray / np.maximum(means, 1e-6)
    f = f * gains[None, None, :]
    return np.clip(f, 0, 255).astype(np.uint8)


def clahe(img: np.ndarray, clip_limit: float = 1.0, grid_size=(8, 8)) -> np.ndarray:
    """CLAHE — LAB uzayında yalnız L (parlaklık) kanalına uygulanır (renk bozmaz)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    op = cv2.createCLAHE(clipLimit=float(clip_limit),
                         tileGridSize=tuple(int(x) for x in grid_size))
    l = op.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def bilateral(img: np.ndarray, d: int = 5, sigma_color: float = 25,
              sigma_space: float = 25) -> np.ndarray:
    """Kenar koruyucu bilateral filtre (gürültü giderme)."""
    return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))


def guided_filter(guide: np.ndarray, src: np.ndarray,
                  radius: int = 40, eps: float = 1e-3) -> np.ndarray:
    """He et al. (2013) Guided Filter. guide, src: tek kanal float [0,1]."""
    guide = guide.astype(np.float32)
    src = src.astype(np.float32)
    r = int(radius)
    ksize = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.blur(guide, ksize)
    mean_p = cv2.blur(src, ksize)
    mean_Ip = cv2.blur(guide * src, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.blur(guide * guide, ksize)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.blur(a, ksize) * guide + cv2.blur(b, ksize)


def _dark_channel(img_norm: np.ndarray, patch_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                       (int(patch_size), int(patch_size)))
    return cv2.erode(np.min(img_norm, axis=2), kernel)


def dark_channel_prior(img: np.ndarray, patch_size: int = 15, omega: float = 0.95,
                       t0: float = 0.10, use_guided: bool = True,
                       gf_radius: int = 40, gf_eps: float = 1e-3) -> np.ndarray:
    """Dark Channel Prior + Guided Filter ile saçılma/sis giderme.

    Varsayılanlar (omega=0.95, t0=0.10) tezdeki 'Ours' pipeline'ının kullandığı
    değerlerdir.
    """
    norm = img.astype(np.float32) / 255.0
    dark = _dark_channel(norm, patch_size)
    h, w = dark.shape
    n = max(int(h * w * 0.001), 1)
    idx = np.argsort(dark.ravel())[-n:]
    A = norm.reshape(-1, 3)[idx].max(axis=0)
    transmission = 1.0 - omega * _dark_channel(norm / np.maximum(A, 1e-6), patch_size)
    if use_guided:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        transmission = guided_filter(gray, transmission, gf_radius, gf_eps)
    transmission = np.clip(transmission, t0, 1.0)[:, :, None]
    recovered = (norm - A) / transmission + A
    return (np.clip(recovered, 0, 1) * 255).astype(np.uint8)


# Kısa takma ad
dcp = dark_channel_prior

__all__ = ["gray_world", "clahe", "bilateral", "guided_filter",
           "dark_channel_prior", "dcp"]
