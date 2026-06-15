import time
from typing import List, Dict, Any

from src.utils.io import load_image, save_image
from src.utils.config import RESULTS_DIR

from src.filters.bilateral import auto_bilateral
from src.filters.dark_channel import apply_dcp
from src.filters.guided_filter import guided_filter
from src.filters.clahe import auto_clahe
from src.filters.grayworld import auto_gray_world

from src.metrics.psnr import compute_psnr
from src.metrics.ssim import compute_ssim
from src.metrics.uiqm import compute_uiqm
from src.metrics.uciqe import compute_uciqe


# İsim → fonksiyon haritalaması
FILTER_FUNCS = {
    "bilateral": auto_bilateral,
    "dcp": apply_dcp,
    "guided": lambda img: guided_filter(img),
    "clahe": auto_clahe,
    "grayworld": auto_gray_world,
}


def run_pipeline_on_image(
    img,
    sequence: List[str],
    record_intermediate: bool = False,
) -> Dict[str, Any]:
    """
    Apply a sequence of filters to an image.

    Args:
        img (np.ndarray): Input BGR image.
        sequence (list[str]): Filter names to apply in order.
        record_intermediate (bool): If True, keeps intermediate images.

    Returns:
        dict with:
            - "output": final enhanced image
            - "intermediate": list of (name, image) if record_intermediate=True
            - "timings": dict name->elapsed_time
    """
    current = img.copy()
    intermediates = []
    timings = {}

    for name in sequence:
        if name not in FILTER_FUNCS:
            raise ValueError(f"Unknown filter name in sequence: {name}")

        f = FILTER_FUNCS[name]

        start = time.time()
        current = f(current)
        elapsed = time.time() - start

        timings[name] = elapsed

        if record_intermediate:
            intermediates.append((name, current.copy()))

    return {
        "output": current,
        "intermediate": intermediates,
        "timings": timings,
    }


def evaluate_enhancement(
    enhanced,
    original=None,
    gt=None,
) -> Dict[str, Any]:
    """
    Compute quality metrics for the enhanced image.

    Args:
        enhanced: Enhanced BGR image.
        original: Original BGR image (for reference metrics like PSNR/SSIM).
        gt: Ground-truth BGR image (if available).

    Returns:
        dict with UIQM, UCIQE, PSNR, SSIM and sub-scores.
    """
    metrics = {}

    # Always compute underwater-specific metrics
    metrics["UIQM"]  = compute_uiqm(enhanced)
    metrics["UCIQE"] = compute_uciqe(enhanced)

    # If ground truth is provided, use that for PSNR/SSIM
    ref_for_full = gt if gt is not None else original

    if ref_for_full is not None:
        try:
            psnr = compute_psnr(ref_for_full, enhanced)
            ssim = compute_ssim(ref_for_full, enhanced)
        except Exception:
            psnr = None
            ssim = None
    else:
        psnr = None
        ssim = None

    metrics["PSNR"] = psnr
    metrics["SSIM"] = ssim

    return metrics


def save_pipeline_result(
    output_img,
    sequence: List[str],
    input_name: str,
    subdir: str = "pipelines",
) -> str:
    """
    Save enhanced result to results folder.

    Filename encodes the pipeline sequence and original name.

    Returns:
        Full path to saved image.
    """
    seq_tag = "_".join(sequence)
    safe_seq_tag = seq_tag.replace(" ", "").replace(",", "_")
    base_name = input_name.rsplit(".", 1)[0]

    out_name = f"{base_name}__{safe_seq_tag}.png"
    out_path = RESULTS_DIR / subdir / out_name

    save_image(out_path, output_img)
    return str(out_path)
