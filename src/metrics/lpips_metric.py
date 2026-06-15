import lpips
import torch
import numpy as np

# Singleton instance to avoid reloading weights multiple times
_lpips_vgg = None

def compute_lpips(img1_np, img2_np, device='cpu'):
    """
    Computes LPIPS between two numpy images.
    Images should be in BGR (cv2 format).
    Converts BGR to RGB and scales to [-1, 1] tensor.
    img1_np, img2_np: np.ndarray, shape (H, W, 3), dtype uint8.
    """
    global _lpips_vgg
    if _lpips_vgg is None:
        _lpips_vgg = lpips.LPIPS(net='vgg').to(device)
        for param in _lpips_vgg.parameters():
            param.requires_grad = False
        _lpips_vgg.eval()

    # Convert BGR to RGB
    img1_rgb = img1_np[:, :, ::-1].copy()
    img2_rgb = img2_np[:, :, ::-1].copy()

    # Convert to Tensor, shape (1, 3, H, W), scale [-1, 1]
    def to_tensor(img):
        t = torch.from_numpy(img.transpose(2, 0, 1)).float()
        return (t / 127.5) - 1.0

    t1 = to_tensor(img1_rgb).unsqueeze(0).to(device)
    t2 = to_tensor(img2_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        dist = _lpips_vgg(t1, t2)
    
    return dist.item()
