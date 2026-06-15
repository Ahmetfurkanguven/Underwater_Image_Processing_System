import pytest
import numpy as np
from src.metrics.uiqm import compute_uiqm, UICM, UISM, UIConM
from src.metrics.uciqe import compute_uciqe

@pytest.fixture
def sample_image_cv2():
    # Dummy BGR image simulating cv2 output (Height=128, Width=128, Channels=3)
    # Values between 0 and 255
    return np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)

def test_uiqm_components(sample_image_cv2):
    uicm_val = UICM(sample_image_cv2)
    uism_val = UISM(sample_image_cv2)
    uiconm_val = UIConM(sample_image_cv2)
    
    assert isinstance(uicm_val, float)
    assert isinstance(uism_val, float)
    assert isinstance(uiconm_val, float)
    assert not np.isnan(uicm_val)

def test_compute_uiqm(sample_image_cv2):
    uiqm_val = compute_uiqm(sample_image_cv2)
    assert isinstance(uiqm_val, float)
    assert not np.isnan(uiqm_val)

def test_compute_uciqe(sample_image_cv2):
    uciqe_val = compute_uciqe(sample_image_cv2)
    assert isinstance(uciqe_val, float)
    assert not np.isnan(uciqe_val)
