import torch
import torch.nn.functional as F
import kornia.filters as kf

def dcp_enhance_gpu(img_tensor: torch.Tensor, window_size: int = 15, omega: float = 0.95, t0: float = 0.1) -> torch.Tensor:
    """
    Dark Channel Prior implementation for GPU batches.
    img_tensor: [B, 3, H, W] in range [0, 1]
    """
    B, C, H, W = img_tensor.shape
    
    # 1. Dark Channel calculation
    min_channel, _ = torch.min(img_tensor, dim=1, keepdim=True) # [B, 1, H, W]
    pad = window_size // 2
    dark_channel = -F.max_pool2d(-min_channel, kernel_size=window_size, stride=1, padding=pad)
    
    # 2. Atmospheric Light Estimation
    num_pixels = H * W
    num_top = max(int(num_pixels * 0.001), 1)
    
    dc_flat = dark_channel.view(B, -1)
    img_flat = img_tensor.view(B, 3, -1)
    
    _, indices = torch.topk(dc_flat, num_top, dim=1) # [B, num_top]
    indices_exp = indices.unsqueeze(1).expand(-1, 3, -1) # [B, 3, num_top]
    top_pixels = torch.gather(img_flat, 2, indices_exp) # [B, 3, num_top]
    
    A = top_pixels.mean(dim=2, keepdim=True).unsqueeze(-1) # [B, 3, 1, 1]
    
    # 3. Transmission Map
    norm_img = img_tensor / (A + 1e-6)
    min_norm, _ = torch.min(norm_img, dim=1, keepdim=True)
    t_raw = 1.0 - omega * (-F.max_pool2d(-min_norm, kernel_size=window_size, stride=1, padding=pad))
    
    # Refine t using Guided Filter
    t_refined = kf.guided_blur(img_tensor, t_raw, kernel_size=(window_size, window_size), eps=1e-3)
    t_refined = torch.clamp(t_refined, min=t0)
    
    # 4. Recover image
    J = (img_tensor - A) / t_refined + A
    
    return torch.clamp(J, 0.0, 1.0)
