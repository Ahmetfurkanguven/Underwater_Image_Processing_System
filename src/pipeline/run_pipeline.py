import argparse
from pathlib import Path

from src.utils.io import load_image, save_image
from src.utils.config import PIPELINE_RESULTS
from src.pipeline.auto_match import auto_find_pair

from src.filters.bilateral import bilateral_filter as apply_bilateral
from src.filters.dark_channel import dcp_enhance as apply_dcp
from src.filters.clahe import clahe_enhance as apply_clahe
from src.filters.grayworld import gray_world

from src.metrics.psnr_ssim import compute_psnr_ssim
from src.metrics.uiqm import compute_uiqm
from src.metrics.uciqe import compute_uciqe


def run_pipeline(img, mode="default"):
    """ Klasik pipeline """
    if mode == "default":
        x = apply_bilateral(img)
        x = apply_dcp(x)
        x = apply_clahe(x)
        x = gray_world(x)

    elif mode == "no_bilat":
        x = apply_dcp(img)
        x = apply_clahe(x)
        x = gray_world(x)

    elif mode == "clahe_first":
        x = apply_clahe(img)
        x = apply_dcp(x)
        x = gray_world(x)

    elif mode == "minimal":
        x = apply_dcp(img)
        x = gray_world(x)

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--gt")
    parser.add_argument("--size", type=int)
    parser.add_argument("--keep_aspect", action="store_true")
    parser.add_argument("--mode", default="default")
    args = parser.parse_args()

    img = load_image(args.input, args.size, args.keep_aspect)

    # Ground truth eşleme
    if args.gt:
        gt_path = args.gt
    else:
        gt_path = auto_find_pair(args.input)
        if gt_path:
            print(f"[AUTO GT] {gt_path}")

    out = run_pipeline(img, mode=args.mode)

    name = Path(args.input).stem
    save_path = PIPELINE_RESULTS / f"{name}_enhanced.png"
    save_image(save_path, out)
    print("Saved →", save_path)

    # ---- UIQM & UCIQE ----
    uiqm = compute_uiqm(out)
    uciqe = compute_uciqe(out)

    print(f"UIQM={uiqm:.4f}")
    print(f"UCIQE={uciqe:.4f}")

    # ---- PSNR / SSIM ----
    if gt_path:
        gt = load_image(gt_path)
        psnr, ssim = compute_psnr_ssim(out, gt)
        if ssim is None:
            print(f"PSNR={psnr:.4f} | SSIM=N/A (image too small)")
        else:
            print(f"PSNR={psnr:.4f} | SSIM={ssim:.4f}")


if __name__ == "__main__":
    main()
