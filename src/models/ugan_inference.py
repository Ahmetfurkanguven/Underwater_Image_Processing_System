"""
UGAN Inference Helper — pix2pix tabanlı sualtı renk düzeltme.
FUnIE-GAN ile aynı arayüz: enhance(bgr) → bgr.
"""

import os
import cv2
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.models.ugan import GeneratorUGAN

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_WEIGHT_CANDIDATES = [
    os.path.join(_PROJECT_ROOT, "weights", "ugan_net_G.pth"),
    os.path.join(_PROJECT_ROOT, "weights", "UGAN_G.pth"),
    os.path.join(_PROJECT_ROOT, "weights", "ugan.pth"),
]


def find_weights():
    for p in _WEIGHT_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


class UGANInference:
    INPUT_SIZE = (256, 256)

    def __init__(self, weight_path=None):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch yüklü değil.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = GeneratorUGAN()
        path = weight_path or find_weights()
        if path is None:
            raise FileNotFoundError(
                "UGAN ağırlık dosyası bulunamadı.\n"
                + "\n".join(f"  {p}" for p in _WEIGHT_CANDIDATES)
                + "\nİndirme: https://github.com/xahidbuffon/FUnIE-GAN"
            )
        state = torch.load(path, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.weight_path = path

    def enhance(self, bgr: np.ndarray) -> np.ndarray:
        h, w   = bgr.shape[:2]
        rgb    = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rsz    = cv2.resize(rgb, self.INPUT_SIZE)
        t      = torch.from_numpy(rsz.transpose(2, 0, 1)).float() / 255.0
        t      = (t.unsqueeze(0).to(self.device)) * 2.0 - 1.0
        with torch.no_grad():
            out = self.model(t)
        out = (out.squeeze(0).cpu().numpy().transpose(1, 2, 0) + 1.0) / 2.0
        out = np.clip(out * 255, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        if (h, w) != self.INPUT_SIZE[::-1]:
            out_bgr = cv2.resize(out_bgr, (w, h))
        return out_bgr


_instance = None
_load_error = None


def get_model():
    global _instance, _load_error
    if _instance is not None:
        return _instance
    if _load_error is not None:
        return None
    try:
        _instance = UGANInference()
        return _instance
    except Exception as e:
        _load_error = str(e)
        return None


def get_load_error():
    return _load_error
