"""
uwenhance.pipeline
==================
Tezdeki "Ours" (C111) sualtı iyileştirme pipeline'ı — deploy-dostu, CPU-only.
torch GEREKTİRMEZ; yalnız cv2 + numpy. PC'deki src/filters ile DOĞRULANMIŞ
olarak aynı konfigürasyon:

    Sıra   : Gray-World → CLAHE → Bilateral → DCP(+Guided)
    CLAHE  : clip_limit=1.0, grid=(8,8)
    BF     : d=5, sigma_color=25, sigma_space=25
    DCP    : patch=15, omega=0.95, t0=0.10, guided=True

Değerlendirme tutarlılığı için görüntü varsayılan 256×256'da işlenir (tez ile
birebir). Canlı FPS için size düşürülebilir; orijinal çözünürlükte iyileştirme
için resize=False verilir.
"""

from __future__ import annotations

import cv2

from . import filters

EVAL_SIZE = 256

# C111 — tezdeki "Ours" konfigürasyonu
CONFIG = {
    "order": ["GWA", "CLAHE", "BF", "DCP"],
    "CLAHE": {"clip_limit": 1.0, "grid_size": (8, 8)},
    "BF":    {"d": 5, "sigma_color": 25, "sigma_space": 25},
    "DCP":   {"patch_size": 15, "omega": 0.95, "t0": 0.10,
              "use_guided": True, "gf_radius": 40, "gf_eps": 1e-3},
}

_BLOCKS = {
    "GWA":   lambda im, p: filters.gray_world(im),
    "CLAHE": lambda im, p: filters.clahe(im, **p),
    "BF":    lambda im, p: filters.bilateral(im, **p),
    "DCP":   lambda im, p: filters.dark_channel_prior(im, **p),
}


def enhance(img, resize: bool = True, size: int = EVAL_SIZE, config: dict | None = None):
    """BGR uint8 görüntüye C111 pipeline'ını uygular, BGR uint8 döner.

    Parametreler
    ------------
    img     : uint8 BGR görüntü (cv2.imread çıktısı).
    resize  : True → işlemeden önce `size`×`size`'a ölçekle (tez tutarlılığı).
              False → orijinal çözünürlükte işle.
    size    : işleme çözünürlüğü (varsayılan 256; tez değerlendirme boyutu).
    config  : C111 yerine özel konfigürasyon (CONFIG ile aynı şema).
    """
    cfg = config or CONFIG
    out = cv2.resize(img, (size, size)) if resize else img.copy()
    for block in cfg["order"]:
        out = _BLOCKS[block](out, cfg.get(block, {}))
    return out


def enhance_file(in_path: str, out_path: str, resize: bool = True,
                 size: int = EVAL_SIZE):
    """Diskten görüntü okur, iyileştirir, diske yazar. Çıktıyı (np.ndarray) döner."""
    img = cv2.imread(in_path)
    if img is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {in_path}")
    result = enhance(img, resize=resize, size=size)
    if not cv2.imwrite(out_path, result):
        raise IOError(f"Görüntü yazılamadı: {out_path}")
    return result


__all__ = ["enhance", "enhance_file", "CONFIG", "EVAL_SIZE"]
