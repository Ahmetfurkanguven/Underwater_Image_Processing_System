import cv2
import numpy as np
from pathlib import Path

# -------------------------------------------------------------
#  ensure_dir: klasör oluşturma
# -------------------------------------------------------------
def ensure_dir(path):
    """
    Verilen klasör yolunu oluşturur. Klasör varsa hata vermez.
    """
    if path is None or path == "":
        return

    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------------
#  load_image: görüntü yükleme
# -------------------------------------------------------------
def load_image(path, target_size=None, keep_aspect=True):
    """
    Belirtilen yolu okuyarak bir BGR OpenCV görüntüsü döndürür.
    target_size verilirse yeniden boyutlandırır.
    """
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"[IO] File not found: {p}")

    img = cv2.imread(str(p))

    if img is None:
        raise ValueError(f"[IO] Failed to read image: {p}")

    # Eğer yeniden boyutlandırma isteniyorsa
    if target_size:
        h, w = img.shape[:2]

        if keep_aspect:
            scale = target_size / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h))
        else:
            img = cv2.resize(img, (target_size, target_size))

    return img


# -------------------------------------------------------------
#  save_image: görüntü kaydetme
# -------------------------------------------------------------
def save_image(path, img):
    """
    Görüntüyü belirtilen yola kaydeder.
    path: string veya Path
    """
    p = Path(path)
    ensure_dir(p.parent)  # otomatik klasör oluştur
    cv2.imwrite(str(p), img)


# -------------------------------------------------------------
#  load_gray: opsiyonel gri görüntü yükleme fonksiyonu (ileride işine yarar)
# -------------------------------------------------------------
def load_gray(path):
    """
    Tek kanallı gri görüntü yükler.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"[IO] File not found: {p}")

    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"[IO] Failed to read grayscale image: {p}")

    return img


# -------------------------------------------------------------
#  exists: dosya kontrol fonksiyonu
# -------------------------------------------------------------
def exists(path):
    """
    Verilen yolun var olup olmadığını döndürür.
    """
    return Path(path).exists()
