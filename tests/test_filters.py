import pytest
import torch
from src.filters_gpu.bilateral import bilateral_filter_gpu
from src.filters_gpu.dcp import dcp_enhance_gpu
from src.filters_gpu.clahe import clahe_enhance_gpu
from src.filters_gpu.grayworld import gray_world_gpu

@pytest.fixture
def sample_tensor():
    # Create a dummy image tensor (Batch=2, Channels=3, Height=64, Width=64)
    # Values between 0 and 1
    return torch.rand((2, 3, 64, 64), dtype=torch.float32)

def test_bilateral_filter(sample_tensor):
    out = bilateral_filter_gpu(sample_tensor, d=5, sigma_color=0.1, sigma_space=1.0)
    assert out.shape == sample_tensor.shape
    assert out.dtype == sample_tensor.dtype
    assert not torch.isnan(out).any(), "Bilateral filter output contains NaNs"

def test_dcp_enhance(sample_tensor):
    out = dcp_enhance_gpu(sample_tensor)
    assert out.shape == sample_tensor.shape
    assert out.dtype == sample_tensor.dtype
    assert not torch.isnan(out).any(), "DCP filter output contains NaNs"

def test_clahe_enhance(sample_tensor):
    out = clahe_enhance_gpu(sample_tensor, clip_limit=2.0, grid_size=(8,8))
    assert out.shape == sample_tensor.shape
    assert out.dtype == sample_tensor.dtype
    assert not torch.isnan(out).any(), "CLAHE output contains NaNs"

def test_gray_world(sample_tensor):
    out = gray_world_gpu(sample_tensor)
    assert out.shape == sample_tensor.shape
    assert out.dtype == sample_tensor.dtype
    assert not torch.isnan(out).any(), "Gray World output contains NaNs"
