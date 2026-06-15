"""
uwenhance paketinin smoke + tez-doğrulama testleri.

Tez figür değerleri (UIEB 770_img_, C111): PSNR 25.90, SSIM 0.977,
UIQM 2.310, UCIQE 0.499. data/ varsa bu değerlere yakınlık kontrol edilir;
yoksa sentetik görüntüyle yalnız temel davranış test edilir.
"""

import os

import cv2
import numpy as np
import pytest

import uwenhance
from uwenhance import enhance
from uwenhance.filters import bilateral, clahe, dark_channel_prior, gray_world
from uwenhance.metrics import compute_all, psnr, ssim, uciqe, uiqm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RAW = os.path.join(_ROOT, "data", "UIEB", "raw", "770_img_.png")
_REF = os.path.join(_ROOT, "data", "UIEB", "reference", "770_img_.png")


def _synthetic():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 60, (128, 128, 3), dtype=np.uint8)
    img[:, :, 0] = rng.integers(120, 200, (128, 128))  # mavi baskın (sualtı)
    return img


def test_version():
    assert uwenhance.__version__ == "1.0.0"


def test_enhance_shape_and_dtype():
    out = enhance(_synthetic())
    assert out.shape == (256, 256, 3)
    assert out.dtype == np.uint8


def test_enhance_full_resolution():
    img = _synthetic()
    out = enhance(img, resize=False)
    assert out.shape == img.shape


def test_filters_roundtrip():
    img = _synthetic()
    for f in (gray_world, clahe, bilateral, dark_channel_prior):
        out = f(img)
        assert out.shape == img.shape
        assert out.dtype == np.uint8


def test_metrics_ranges():
    out = enhance(_synthetic())
    m = compute_all(out)
    assert "uiqm" in m and "uciqe" in m
    assert 0.0 <= m["uciqe"] <= 1.0          # SINIRLI UCIQE
    m2 = compute_all(out, reference=enhance(_synthetic()))
    assert m2["psnr"] is not None and m2["ssim"] is not None


@pytest.mark.skipif(not (os.path.exists(_RAW) and os.path.exists(_REF)),
                    reason="UIEB 770_img_ verisi yok")
def test_thesis_770_exact():
    raw = cv2.imread(_RAW)
    ref = cv2.resize(cv2.imread(_REF), (256, 256))
    out = enhance(raw)                       # 256x256
    assert psnr(ref, out) == pytest.approx(25.90, abs=0.15)
    assert ssim(ref, out) == pytest.approx(0.977, abs=0.01)
    assert uiqm(out) == pytest.approx(2.310, abs=0.05)
    assert uciqe(out) == pytest.approx(0.499, abs=0.01)
