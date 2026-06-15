"""
run_ucolor_inference.py
=======================
UColor modelini EUVP ve UIEB datasetleri üzerinde çalıştırır,
çıktıları dl_comparison.py'nin beklediği formatta diske kaydeder.

Kurulum (tek seferlik):
  1. git clone https://github.com/Li-Chongyi/UColor  external/UColor
  2. Ağırlığı indir: https://drive.google.com/file/d/1dspfBFJlEJmqEaVbIHlbO9eQOhGKGWvy
     → weights/ucolor.pth olarak kaydet

Çalıştırma:
  conda activate <env>
  cd D:\\Underwater_Image_Processing_System
  python -m src.pipeline.run_ucolor_inference

Çıktılar:
  data/EUVP/eval_data/euvp_test/ucolor/ucolor/  (515 görüntü)
  data/UIEB/eval_data/ucolor/ucolor/             (890 görüntü)
"""

import os
import sys
import time
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

# ── Proje kökü ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# ── UColor repo yolu ──────────────────────────────────────────────────────────
UCOLOR_REPO = PROJECT_ROOT / "external" / "UColor"
WEIGHT_PATH = PROJECT_ROOT / "weights" / "ucolor.pth"

# ── Veri setleri ──────────────────────────────────────────────────────────────
DATASETS = {
    "EUVP": {
        "inp": PROJECT_ROOT / "data" / "EUVP" / "test_samples" / "Inp",
        "out": PROJECT_ROOT / "data" / "EUVP" / "eval_data" / "euvp_test" / "ucolor" / "ucolor",
    },
    "UIEB": {
        "inp": PROJECT_ROOT / "data" / "UIEB" / "raw",
        "out": PROJECT_ROOT / "data" / "UIEB" / "eval_data" / "ucolor" / "ucolor",
    },
}


# ── UColor model yükleyici ────────────────────────────────────────────────────

def _load_ucolor_model(weight_path: Path, device: torch.device):
    """
    UColor repo'sundan modeli import edip ağırlıkları yükler.
    Repo'nun external/UColor/ altında klonlanmış olması gerekir.
    """
    if not UCOLOR_REPO.exists():
        raise FileNotFoundError(
            f"UColor repo bulunamadı: {UCOLOR_REPO}\n"
            f"Çözüm:\n"
            f"  cd {PROJECT_ROOT}\n"
            f"  git clone https://github.com/Li-Chongyi/UColor external/UColor"
        )

    if not weight_path.exists():
        raise FileNotFoundError(
            f"UColor ağırlığı bulunamadı: {weight_path}\n"
            f"İndirme linki:\n"
            f"  https://drive.google.com/file/d/1dspfBFJlEJmqEaVbIHlbO9eQOhGKGWvy\n"
            f"  → {weight_path} olarak kaydet"
        )

    # UColor repo'sunu Python path'e ekle
    ucolor_src = UCOLOR_REPO / "src"
    if ucolor_src.exists():
        sys.path.insert(0, str(ucolor_src))
    sys.path.insert(0, str(UCOLOR_REPO))

    # Model class'ını import et
    try:
        from net import UColor           # Li-Chongyi/UColor standart dosya adı
    except ImportError:
        try:
            from model import UColor
        except ImportError:
            try:
                from UColor import UColor
            except ImportError as e:
                raise ImportError(
                    f"UColor model class import edilemedi ({e}).\n"
                    f"Repo yapısını kontrol et: {UCOLOR_REPO}"
                )

    model = UColor(num_c=3)
    state = torch.load(weight_path, map_location=device)

    # Checkpoint format farklılıklarını ele al
    if isinstance(state, dict):
        if "state_dict" in state:
            state = state["state_dict"]
        # "module." prefix (DataParallel)
        state = {k.replace("module.", ""): v for k, v in state.items()}

    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


# ── Transmission map (UColor girdisi) ────────────────────────────────────────

def _compute_medium_transmission(bgr: np.ndarray) -> np.ndarray:
    """
    UColor medium transmission map: sualtı bulanıklığının ters görüntüsü.
    DCP tabanlı transmission tahminiyle elde edilir.
    Tek kanal, [0,1], orijinal görüntüyle aynı boyut.
    """
    norm = bgr.astype(np.float32) / 255.0
    patch = 15
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))

    # Underwater DCP: sadece B ve G kanalı (kırmızı hariç)
    bg = norm[:, :, :2]
    dark = cv2.erode(np.min(bg, axis=2), kernel)

    # Atmospheric light
    n_top = max(int(dark.size * 0.001), 1)
    idx   = np.argsort(dark.ravel())[-n_top:]
    A     = norm.reshape(-1, 3)[idx].max(axis=0)

    # Transmission
    norm_A = norm / np.maximum(A, 1e-6)
    t = 1.0 - 0.95 * cv2.erode(np.min(norm_A[:, :, :2], axis=2), kernel)
    t = np.clip(t, 0.1, 1.0)
    return t.astype(np.float32)


# ── Tek görüntü inference ─────────────────────────────────────────────────────

def _enhance_one(model: torch.nn.Module, bgr: np.ndarray,
                 device: torch.device, input_size: int = 256) -> np.ndarray:
    """
    Tek BGR uint8 → geliştirilmiş BGR uint8.
    UColor: (img_tensor, medium_tensor) şeklinde iki giriş alır.
    """
    H, W = bgr.shape[:2]

    # BGR → RGB → [0,1] → resize
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_r = cv2.resize(rgb, (input_size, input_size))
    medium = _compute_medium_transmission(bgr)
    med_r  = cv2.resize(medium, (input_size, input_size))

    # Tensor formatı: [1, C, H, W]
    img_t = torch.from_numpy(rgb_r.transpose(2, 0, 1)).unsqueeze(0).to(device)
    med_t = torch.from_numpy(med_r).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        try:
            out = model(img_t, med_t)           # standart UColor çağrısı
        except TypeError:
            out = model(img_t)                  # bazı versiyonlar tek giriş alır

    out_np = out.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    out_np = np.clip(out_np, 0, 1)
    out_bgr = cv2.cvtColor((out_np * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    # Orijinal çözünürlüğe geri döndür
    if (H, W) != (input_size, input_size):
        out_bgr = cv2.resize(out_bgr, (W, H), interpolation=cv2.INTER_LINEAR)
    return out_bgr


# ── Ana fonksiyon ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("UColor Inference — EUVP + UIEB")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz : {device}")
    if device.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")

    # Model yükle
    print(f"\nModel yükleniyor: {WEIGHT_PATH}")
    try:
        model = _load_ucolor_model(WEIGHT_PATH, device)
        print("Model yüklendi ✓")
    except (FileNotFoundError, ImportError) as e:
        print(f"\n[HATA] {e}")
        return

    EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
    total_stats = []

    for ds_name, paths in DATASETS.items():
        inp_dir: Path = paths["inp"]
        out_dir: Path = paths["out"]

        if not inp_dir.exists():
            print(f"\n[SKIP] {ds_name}: giriş dizini bulunamadı → {inp_dir}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        images = sorted([f for f in inp_dir.iterdir()
                         if f.suffix.lower() in EXTS])
        print(f"\n[{ds_name}] {len(images)} görüntü → {out_dir}")

        times_ms = []
        errors   = 0

        for img_path in tqdm(images, desc=ds_name, unit="img"):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                errors += 1
                continue

            t0 = time.perf_counter()
            enhanced = _enhance_one(model, bgr, device)
            elapsed  = (time.perf_counter() - t0) * 1000
            times_ms.append(elapsed)

            # Orijinal uzantıyla kaydet
            cv2.imwrite(str(out_dir / img_path.name), enhanced)

        n = len(times_ms)
        if n:
            mean_t = np.mean(times_ms)
            print(f"  Tamamlandı: {n} görüntü | "
                  f"Ortalama: {mean_t:.1f} ms/img | "
                  f"Hata: {errors}")
            total_stats.append({
                "dataset": ds_name, "n": n,
                "mean_ms": mean_t, "errors": errors
            })

    # Özet
    print("\n" + "=" * 60)
    print("ÖZET")
    print("=" * 60)
    for s in total_stats:
        print(f"  {s['dataset']:6s}: {s['n']:4d} görüntü | "
              f"{s['mean_ms']:.1f} ms/img | {s['errors']} hata")
    print("\nSonraki adım:")
    print("  python -m src.pipeline.dl_comparison")


if __name__ == "__main__":
    main()
