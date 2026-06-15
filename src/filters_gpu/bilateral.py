import torch
import kornia.filters as kf

def bilateral_filter_gpu(img_tensor: torch.Tensor, d: int, sigma_color: float, sigma_space: float) -> torch.Tensor:
    """
    Applies Bilateral Filter on a batch of GPU tensors.
    img_tensor: [B, C, H, W] in range [0, 1]
    """
    kernel_size = (d, d)
    return kf.bilateral_blur(img_tensor, kernel_size, sigma_color, (sigma_space, sigma_space))
