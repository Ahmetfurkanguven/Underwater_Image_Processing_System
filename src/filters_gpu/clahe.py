import torch
import kornia.enhance as ke

def clahe_enhance_gpu(img_tensor: torch.Tensor, clip_limit: float = 2.0, grid_size: tuple = (8, 8)) -> torch.Tensor:
    """
    Applies CLAHE on a batch of GPU tensors.
    img_tensor: [B, C, H, W] in range [0, 1]
    """
    return ke.equalize_clahe(img_tensor, clip_limit=clip_limit, grid_size=grid_size)
