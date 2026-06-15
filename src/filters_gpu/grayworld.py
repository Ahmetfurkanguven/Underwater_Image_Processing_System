import torch

def gray_world_gpu(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    Applies Gray-World Assumption on a batch of GPU tensors.
    img_tensor: [B, 3, H, W] in range [0, 1]
    """
    # mean over spatial dims: H (dim=2), W (dim=3)
    means = img_tensor.mean(dim=(2, 3), keepdim=True)
    # mean of all channels
    mean_gray = means.mean(dim=1, keepdim=True)
    
    # Scale each channel by (mean_gray / means)
    scaled = img_tensor * (mean_gray / (means + 1e-6))
    
    # Clip to [0, 1]
    return torch.clamp(scaled, 0.0, 1.0)
