"""
FUnIE-GAN Inference Helper
==========================
Ağırlık dosyasını yükler ve BGR uint8 görüntü üzerinde çıkarım yapar.

Kullanım:
    from src.models.funiegan_inference import FunieGANInference
    model = FunieGANInference("weights/funiegan_net_G.pth")
    enhanced = model.enhance(bgr_img)   # → BGR uint8
"""

import os
import cv2
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.models.funiegan import GeneratorFunieGAN

# Ağırlık arama yolları (proje kökünden)
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_WEIGHT_CANDIDATES = [
    os.path.join(_PROJECT_ROOT, "weights", "funiegan_net_G.pth"),
    os.path.join(_PROJECT_ROOT, "weights", "FunieGAN_G.pth"),
    os.path.join(_PROJECT_ROOT, "weights", "funiegan.pth"),
]


def find_weights() -> str | None:
    """Mevcut ağırlık dosyasını döndürür, yoksa None."""
    for path in _WEIGHT_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


class FunieGANInference:
    """FUnIE-GAN generator wrapper — yükle, çıkarım yap."""

    INPUT_SIZE = (256, 256)   # model eğitim boyutu

    def __init__(self, weight_path: str | None = None):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch yüklü değil. `pip install torch` çalıştırın.")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GeneratorFunieGAN()

        path = weight_path or find_weights()
        if path is None:
            raise FileNotFoundError(
                "FUnIE-GAN ağırlık dosyası bulunamadı.\n"
                "Şu yollardan birine koyun:\n"
                + "\n".join(f"  {p}" for p in _WEIGHT_CANDIDATES)
                + "\nİndirme: https://drive.google.com/drive/folders/1MoJMinFdh7xlz4DBZBN55Dpb-5YBj7gE"
            )

        state = torch.load(path, map_location=self.device)
        # Checkpoint formatı farklı olabilir
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict):
            # "module." prefix varsa kaldır (DataParallel ağırlıkları)
            state = {k.replace("module.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.weight_path = path

    def enhance(self, bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 → geliştirilmiş BGR uint8."""
        h, w = bgr.shape[:2]

        # BGR → RGB → float [0,1] → tensor [1,3,H,W]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.INPUT_SIZE)
        tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float() / 255.0
        tensor = tensor.unsqueeze(0).to(self.device)  # [0,1]
        tensor = tensor * 2.0 - 1.0                   # [-1,1]

        with torch.no_grad():
            out = self.model(tensor)                   # [-1,1]

        out = (out.squeeze(0).cpu().numpy().transpose(1, 2, 0) + 1.0) / 2.0
        out = np.clip(out * 255, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

        # Orijinal boyuta geri döndür
        if (h, w) != self.INPUT_SIZE[::-1]:
            out_bgr = cv2.resize(out_bgr, (w, h))

        return out_bgr


# Singleton — API her istekte yeniden yüklemez
_instance: FunieGANInference | None = None
_load_error: str | None = None


def get_model() -> FunieGANInference | None:
    """İlk çağrıda modeli yükler; başarısızsa None döner."""
    global _instance, _load_error
    if _instance is not None:
        return _instance
    if _load_error is not None:
        return None
    try:
        _instance = FunieGANInference()
        return _instance
    except Exception as e:
        _load_error = str(e)
        return None


def get_load_error() -> str | None:
    return _load_error


def reset():
    """Test veya yeniden yükleme için singleton'ı sıfırlar."""
    global _instance, _load_error
    _instance = None
    _load_error = None
