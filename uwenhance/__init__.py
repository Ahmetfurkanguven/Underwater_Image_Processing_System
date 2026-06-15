"""
uwenhance — CPU-only sualtı görüntü iyileştirme (tezdeki "Ours"/C111 pipeline)
=============================================================================

Eskişehir Teknik Üniversitesi, EEE Bölümü — Sualtı Aracı için Görüntü İşleme
Sistemi (EEEPRJ28). GPU gerektirmeyen, ROV/AUV üzerinde çalışabilen klasik
iyileştirme hattı: Gray-World → CLAHE → Bilateral → DCP(+Guided).

Hızlı kullanım
--------------
    import cv2
    from uwenhance import enhance

    img = cv2.imread("girdi.jpg")        # BGR
    out = enhance(img)                   # iyileştirilmiş BGR
    cv2.imwrite("cikti.jpg", out)

Metrikler
---------
    from uwenhance.metrics import uiqm, uciqe, psnr, ssim, compute_all
    compute_all(out)                     # {'uiqm':..., 'uciqe':...}
    compute_all(out, reference=gt)       # + psnr, ssim

Tek tek filtreler
-----------------
    from uwenhance.filters import gray_world, clahe, bilateral, dcp

CLI
---
    uwenhance girdi.jpg -o cikti.jpg --metrics
"""

from . import filters, metrics
from .pipeline import CONFIG, EVAL_SIZE, enhance, enhance_file

__version__ = "1.0.0"

__all__ = [
    "enhance",
    "enhance_file",
    "filters",
    "metrics",
    "CONFIG",
    "EVAL_SIZE",
    "__version__",
]
