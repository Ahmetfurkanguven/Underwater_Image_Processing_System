"""
pipeline_c111.py — Tezdeki "Ours" (C111) pipeline'ının deploy-dostu kopyası
===========================================================================
Jetson Nano üzerinde torch GEREKTİRMEDEN çalışır; yalnızca cv2 + numpy.
Bu, PC'deki src/filters ile DOĞRULANMIŞ olarak aynı C111 konfigürasyonudur:

    Sıra      : GWA -> CLAHE -> BF -> DCP
    CLAHE     : clip_limit=1.0, grid=(8,8)
    BF        : d=5, sigma_color=25, sigma_space=25
    DCP       : patch_size=15, omega=0.95, t0=0.10, guided=True  (tezdeki figür değerleri)

Değerlendirme tutarlılığı için görüntü 256x256'da işlenir (tez ile birebir).
"""

import cv2
import numpy as np

EVAL_SIZE = 256

# C111 parametreleri (tezdeki "Ours")
C111 = {
    "order": ["GWA", "CLAHE", "BF", "DCP"],
    "CLAHE": {"clip_limit": 1.0, "grid_size": (8, 8)},
    "BF":    {"d": 5, "sigma_color": 25, "sigma_space": 25},
    "DCP":   {"patch_size": 15, "omega": 0.95, "t0": 0.10,
              "use_guided": True, "gf_radius": 40, "gf_eps": 1e-3},
}


# ── Filtreler (src/filters ile birebir) ─────────────────────────────────────
def bilateral_filter(img, d=5, sigma_color=25, sigma_space=25):
    return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))


def clahe(img, clip_limit=1.0, grid_size=(8, 8)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    op = cv2.createCLAHE(clipLimit=float(clip_limit),
                         tileGridSize=tuple(int(x) for x in grid_size))
    l = op.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def gray_world(img):
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    gains = gray / np.maximum(means, 1e-6)
    f = f * gains[None, None, :]
    return np.clip(f, 0, 255).astype(np.uint8)


def _guided_filter(guide, src, radius=40, eps=1e-3):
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
    mean_a = cv2.blur(a, ksize)
    mean_b = cv2.blur(b, ksize)
    return mean_a * guide + mean_b


def _dark_channel(img_norm, patch_size):
    min_channels = np.min(img_norm, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(patch_size), int(patch_size)))
    return cv2.erode(min_channels, kernel)


def dark_channel_prior(img, patch_size=15, omega=0.95, t0=0.10,
                       use_guided=True, gf_radius=40, gf_eps=1e-3):
    norm = img.astype(np.float32) / 255.0
    dark = _dark_channel(norm, patch_size)
    h, w = dark.shape
    n = max(int(h * w * 0.001), 1)
    idx = np.argsort(dark.ravel())[-n:]
    A = norm.reshape(-1, 3)[idx].max(axis=0)
    transmission = 1.0 - omega * _dark_channel(norm / np.maximum(A, 1e-6), patch_size)
    if use_guided:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        transmission = _guided_filter(gray, transmission, gf_radius, gf_eps)
    transmission = np.clip(transmission, t0, 1.0)[:, :, None]
    recovered = (norm - A) / transmission + A
    return (np.clip(recovered, 0, 1) * 255).astype(np.uint8)


# ── C111 pipeline ────────────────────────────────────────────────────────────
def apply_c111(img, resize=True, size=EVAL_SIZE):
    """BGR uint8 görüntüye tezdeki C111 pipeline'ını uygular.
    size: işleme çözünürlüğü (tez tutarlılığı için 256; canlı FPS için düşür)."""
    out = cv2.resize(img, (size, size)) if resize else img.copy()
    for block in C111["order"]:
        if block == "GWA":
            out = gray_world(out)
        elif block == "CLAHE":
            out = clahe(out, **C111["CLAHE"])
        elif block == "BF":
            out = bilateral_filter(out, **C111["BF"])
        elif block == "DCP":
            out = dark_channel_prior(out, **C111["DCP"])
    return out
