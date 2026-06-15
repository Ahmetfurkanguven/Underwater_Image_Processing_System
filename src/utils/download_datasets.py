import os
from pathlib import Path
import urllib.request
import zipfile

from .config import DATA_DIR

# ---- UIEB ----
UIEB_URL = "https://li-chongyi.github.io/proj_benchmark/890raw_images.zip"
UIEB_GT_URL = "https://li-chongyi.github.io/proj_benchmark/890_reference_images.zip"

# ---- EUVP ----
# Burada en pratik yol Kaggle veya resmi link, ama direkt HTTP üzerinden yöntemi basit tutuyoruz.
# Kullanıcı daha sonra EUVP'yi manuel de indirebilir.
EUVP_INFO = """
EUVP dataset için resmi link:
http://irvlab.cs.umn.edu/resources/euvp-dataset

veya Kaggle:
https://www.kaggle.com/datasets/pamuduranasinghe/euvp-dataset

Bu dataset boyutu büyük olduğu için, tarayıcı üzerinden indirip
'aşağıdaki klasöre' çıkarman önerilir:

{euvp_dir}
"""


def download_file(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        print(f"[SKIP] Already exists: {dest}")
        return

    print(f"[DOWNLOAD] {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"[OK] Saved to {dest}")


def unzip_file(zip_path, dest_dir):
    zip_path = Path(zip_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"[UNZIP] {zip_path} -> {dest_dir}")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(dest_dir)
    print(f"[OK] Unzipped to {dest_dir}")


def setup_uieb():
    uieb_dir = DATA_DIR / "UIEB"
    uieb_raw_zip = uieb_dir / "890raw_images.zip"
    uieb_ref_zip = uieb_dir / "890_reference_images.zip"

    uieb_raw_dir = uieb_dir / "raw"
    uieb_ref_dir = uieb_dir / "reference"

    print("\n=== UIEB Download & Setup ===")
    download_file(UIEB_URL, uieb_raw_zip)
    download_file(UIEB_GT_URL, uieb_ref_zip)

    unzip_file(uieb_raw_zip, uieb_raw_dir)
    unzip_file(uieb_ref_zip, uieb_ref_dir)

    print("\n[UIEB] Dataset ready at:")
    print(f"  Raw images      : {uieb_raw_dir}")
    print(f"  Reference images: {uieb_ref_dir}")


def setup_euvp_message():
    euvp_dir = DATA_DIR / "EUVP"
    print("\n=== EUVP Download Info ===")
    print(EUVP_INFO.format(euvp_dir=euvp_dir))


def main():
    print(f"DATA_DIR = {DATA_DIR}")
    setup_uieb()
    setup_euvp_message()


if __name__ == "__main__":
    main()
