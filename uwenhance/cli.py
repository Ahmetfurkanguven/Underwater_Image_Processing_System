"""
uwenhance.cli — komut satırı arayüzü

    uwenhance girdi.jpg -o cikti.jpg            tek görüntü iyileştir
    uwenhance girdi.jpg -o cikti.jpg --metrics  + UIQM/UCIQE yazdır
    uwenhance in_dir/ -o out_dir/               klasördeki tüm görüntüler
    uwenhance girdi.jpg -o cikti.jpg --full     orijinal çözünürlükte işle
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2

from . import __version__
from .metrics import uciqe, uiqm
from .pipeline import EVAL_SIZE, enhance

_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _process(in_path, out_path, size, resize, show_metrics):
    img = cv2.imread(in_path)
    if img is None:
        print(f"  [skip] okunamadi: {in_path}", file=sys.stderr)
        return False
    out = enhance(img, resize=resize, size=size)
    cv2.imwrite(out_path, out)
    msg = f"  [ok] {os.path.basename(in_path)} -> {out_path}"
    if show_metrics:
        msg += f"   UIQM={uiqm(out):.3f}  UCIQE={uciqe(out):.3f}"
    print(msg)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="uwenhance",
        description="CPU-only sualtı görüntü iyileştirme (C111 pipeline).")
    p.add_argument("input", help="girdi görüntüsü veya klasörü")
    p.add_argument("-o", "--output", required=True,
                   help="çıktı görüntüsü veya klasörü")
    p.add_argument("--metrics", action="store_true",
                   help="çıktı için UIQM/UCIQE yazdır")
    p.add_argument("--full", action="store_true",
                   help="ölçeklemeden orijinal çözünürlükte işle")
    p.add_argument("--size", type=int, default=EVAL_SIZE,
                   help=f"işleme çözünürlüğü (varsayılan {EVAL_SIZE})")
    p.add_argument("--version", action="version",
                   version=f"uwenhance {__version__}")
    args = p.parse_args(argv)

    resize = not args.full

    if os.path.isdir(args.input):
        os.makedirs(args.output, exist_ok=True)
        files = [f for f in sorted(os.listdir(args.input))
                 if os.path.splitext(f)[1].lower() in _EXTS]
        if not files:
            print("Klasörde görüntü bulunamadı.", file=sys.stderr)
            return 1
        ok = 0
        for f in files:
            if _process(os.path.join(args.input, f),
                        os.path.join(args.output, f),
                        args.size, resize, args.metrics):
                ok += 1
        print(f"\n{ok}/{len(files)} görüntü işlendi → {args.output}")
        return 0 if ok else 1

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    return 0 if _process(args.input, args.output, args.size,
                         resize, args.metrics) else 1


if __name__ == "__main__":
    sys.exit(main())
