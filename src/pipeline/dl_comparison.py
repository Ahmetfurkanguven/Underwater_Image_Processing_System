"""
dl_comparison.py
================
Hedef 3: Klasik pipeline'ı DL yöntemleriyle karşılaştır.

DL model çıktıları zaten mevcut (EUVP eval_data):
  data/EUVP/eval_data/euvp_test/funie-gan/   (515 görüntü)
  data/EUVP/eval_data/euvp_test/ugan/        (515 görüntü)
  data/EUVP/eval_data/euvp_test/funie-gan-up/(515 görüntü)

Referans: data/EUVP/test_samples/GTr/ (515 görüntü)
Girdi:    data/EUVP/test_samples/Inp/ (515 görüntü)

Başarı kriteri: işlem süresi (ms), bellek (MB),
                PSNR/SSIM/UIQM/UCIQE (n ≥ 200 görüntü)

Çalıştırma:
  python -m src.pipeline.dl_comparison

Çıktılar:
  results/dl_comparison/dl_comparison_metrics.csv
  results/dl_comparison/dl_comparison_summary.csv
  results/dl_comparison/dl_comparison_summary.json
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.filters.bilateral    import bilateral_filter
from src.filters.dark_channel import dcp_enhance
from src.filters.clahe        import clahe_enhance
from src.filters.grayworld    import gray_world

from src.metrics.psnr  import compute_psnr
from src.metrics.ssim  import compute_ssim
from src.metrics.uiqm  import compute_uiqm
from src.metrics.uciqe import compute_uciqe

# ── Yapılandırma ──────────────────────────────────────────────────────────────
OUT_DIR  = Path("results/dl_comparison")
OUT_DIR.mkdir(parents=True, exist_ok=True)

INP_DIR  = Path("data/EUVP/test_samples/Inp")
GTR_DIR  = Path("data/EUVP/test_samples/GTr")

# DL model çıktı dizinleri (zaten hesaplanmış)
DL_DIRS = {
    "FUnIE-GAN":    Path("data/EUVP/eval_data/euvp_test/funie-gan/funie-gan"),
    "FUnIE-GAN-UP": Path("data/EUVP/eval_data/euvp_test/funie-gan-up/funie-gan-up"),
    "UGAN":         Path("data/EUVP/eval_data/euvp_test/ugan/ugan"),
    "UGAN-P":       Path("data/EUVP/eval_data/euvp_test/ugan-p/ugan-p"),
    # UColor — run_ucolor_inference.py çalıştırıldıktan sonra aktif olur
    "UColor":       Path("data/EUVP/eval_data/euvp_test/ucolor/ucolor"),
}

# ── UIEB veri seti (referanslı 890 görüntü) ──────────────────────────────────
UIEB_INP_DIR = Path("data/UIEB/raw")
UIEB_REF_DIR = Path("data/UIEB/reference")

UIEB_DL_DIRS = {
    # Water-Net çıktıları tezdeki orijinal TF koşusundan (890 UIEB görüntüsü tam kapsam)
    "Water-Net":    Path("data/UIEB/eval_data/waternet/waternet"),
    "UColor":       Path("data/UIEB/eval_data/ucolor/ucolor"),
    # İleride başka DL çıktıları da buraya eklenebilir
}

UIEB_OUT_DIR = Path("results/dl_comparison_uieb")
UIEB_OUT_DIR.mkdir(parents=True, exist_ok=True)

# Bizim optimal pipeline parametreleri (validate_optimal_pipeline sonucuna göre güncellenecek)
# Şimdilik Set 2 (dengeli) kullanılıyor; best_pipeline.json varsa oradan okunur
BEST_PIPELINE_JSON = Path("results/validation/best_pipeline.json")

def load_best_pipeline():
    """validate_optimal_pipeline sonucu varsa oku, yoksa varsayılanı kullan."""
    if BEST_PIPELINE_JSON.exists():
        with open(BEST_PIPELINE_JSON) as f:
            bp = json.load(f)
        combo  = tuple(bp["pipeline"].split("->"))
        params = bp["parameters"]
        print(f"[OK] Best pipeline JSON okundu: {bp['pipeline']}")
        return combo, params
    # Varsayılan: dengeli parametre seti ile bilateral->dcp->clahe->gray_world
    print("[INFO] best_pipeline.json bulunamadı -> varsayılan pipeline kullanılıyor")
    return (
        ("bilateral", "dcp", "clahe", "gray_world"),
        {
            "bilateral": {"d": 7, "sigma_color": 50, "sigma_space": 50},
            "dcp":       {"patch_size": 15, "omega": 0.95, "t0": 0.1},
            "clahe":     {"clip_limit": 2.0, "grid_size": (8, 8)},
            "gray_world":{},
        }
    )


def apply_filter(img, name, params):
    p = params.get(name, {})
    if name == "bilateral":  return bilateral_filter(img, **p)
    if name == "dcp":        return dcp_enhance(img, **p)
    if name == "clahe":      return clahe_enhance(img, **p)
    if name == "gray_world": return gray_world(img)
    raise ValueError(f"Bilinmeyen filtre: {name}")


def apply_pipeline(img, combo, params):
    out = img.copy()
    for name in combo:
        out = apply_filter(out, name, params)
    return out


def load_pairs(inp_dir: Path, gtr_dir: Path):
    pairs = []
    for rp in sorted(inp_dir.glob("*.*")):
        for ext in [rp.suffix, ".png", ".jpg", ".jpeg"]:
            refp = gtr_dir / (rp.stem + ext)
            if refp.exists():
                pairs.append((rp, refp))
                break
    return pairs


def eval_enhanced(enhanced: np.ndarray, ref: np.ndarray) -> dict:
    return {
        "psnr":  compute_psnr(enhanced, ref),
        "ssim":  compute_ssim(enhanced, ref),
        "uiqm":  compute_uiqm(enhanced),
        "uciqe": compute_uciqe(enhanced),
    }


def benchmark_pipeline(pairs: list, combo: tuple, params: dict,
                        n_timing: int = 50) -> tuple[float, float]:
    """
    Ortalama işlem süresi (ms) ve bellek kullanımını tahmin eder.
    n_timing görüntü üzerinde zamanlama yapar.
    """
    import tracemalloc
    times_ms = []
    peak_mb  = 0.0

    for raw_path, _ in pairs[:n_timing]:
        raw = cv2.imread(str(raw_path))
        if raw is None:
            continue
        tracemalloc.start()
        t0 = time.perf_counter()
        _ = apply_pipeline(raw, combo, params)
        elapsed = (time.perf_counter() - t0) * 1000
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times_ms.append(elapsed)
        peak_mb = max(peak_mb, peak / 1024 / 1024)

    return float(np.mean(times_ms)) if times_ms else 0.0, peak_mb


# ── Ana fonksiyon ─────────────────────────────────────────────────────────────
def main():
    pairs = load_pairs(INP_DIR, GTR_DIR)
    if not pairs:
        print(f"[HATA] EUVP görüntü çiftleri bulunamadı: {INP_DIR}")
        return
    print(f"[OK] {len(pairs)} EUVP görüntü çifti")

    combo, params = load_best_pipeline()
    records = []

    # ── 1. Bizim Hybrid Pipeline ──────────────────────────────────────────────
    method_name = "->".join(combo)
    print(f"\n[Hybrid] {method_name} değerlendiriliyor...")

    pipeline_times = []
    for raw_path, ref_path in tqdm(pairs, desc="Hybrid Pipeline"):
        raw = cv2.imread(str(raw_path))
        ref = cv2.imread(str(ref_path))
        if raw is None or ref is None:
            continue
        if raw.shape != ref.shape:
            ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]))

        t0 = time.perf_counter()
        enhanced = apply_pipeline(raw, combo, params)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        pipeline_times.append(elapsed_ms)

        m = eval_enhanced(enhanced, ref)
        records.append({"method": "Hybrid Pipeline", "image": raw_path.name,
                         "time_ms": elapsed_ms, **m})

    avg_time_ms, peak_mb = benchmark_pipeline(pairs, combo, params)
    print(f"  Ortalama süre: {avg_time_ms:.1f} ms  |  Peak bellek: {peak_mb:.1f} MB")

    # ── 2. Raw Baseline ───────────────────────────────────────────────────────
    print("\n[Raw Baseline] değerlendiriliyor...")
    for raw_path, ref_path in tqdm(pairs, desc="Raw Baseline"):
        raw = cv2.imread(str(raw_path))
        ref = cv2.imread(str(ref_path))
        if raw is None or ref is None:
            continue
        if raw.shape != ref.shape:
            ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]))
        m = eval_enhanced(raw, ref)
        records.append({"method": "Raw (no enhancement)", "image": raw_path.name,
                         "time_ms": 0.0, **m})

    # ── 3. DL Modelleri (hazır çıktılar) ─────────────────────────────────────
    for dl_name, dl_dir in DL_DIRS.items():
        if not dl_dir.exists():
            print(f"\n[SKIP] {dl_name}: dizin bulunamadı -> {dl_dir}")
            continue
        print(f"\n[{dl_name}] çıktıları değerlendiriliyor...")

        matched = 0
        for raw_path, ref_path in tqdm(pairs, desc=dl_name):
            # DL çıktısını bul (aynı isim)
            dl_out = None
            for ext in [raw_path.suffix, ".png", ".jpg", ".jpeg"]:
                cand = dl_dir / (raw_path.stem + ext)
                if cand.exists():
                    dl_out = cv2.imread(str(cand))
                    break
            if dl_out is None:
                continue

            ref = cv2.imread(str(ref_path))
            if ref is None:
                continue
            if dl_out.shape != ref.shape:
                ref = cv2.resize(ref, (dl_out.shape[1], dl_out.shape[0]))

            m = eval_enhanced(dl_out, ref)
            records.append({"method": dl_name, "image": raw_path.name,
                             "time_ms": float("nan"), **m})
            matched += 1

        print(f"  {matched} görüntü eşleşti")

    # ── UIEB değerlendirmesi ──────────────────────────────────────────────────
    uieb_records = []
    if UIEB_INP_DIR.exists() and UIEB_REF_DIR.exists():
        print("\n[UIEB] Raw baseline değerlendiriliyor...")
        uieb_pairs = load_pairs(UIEB_INP_DIR, UIEB_REF_DIR)
        print(f"  {len(uieb_pairs)} UIEB görüntü çifti bulundu")

        for raw_path, ref_path in tqdm(uieb_pairs, desc="UIEB Raw"):
            raw = cv2.imread(str(raw_path))
            ref = cv2.imread(str(ref_path))
            if raw is None or ref is None:
                continue
            if raw.shape != ref.shape:
                ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]))
            m = eval_enhanced(raw, ref)
            uieb_records.append({"dataset": "UIEB", "method": "Raw (no enhancement)",
                                  "image": raw_path.name, "time_ms": 0.0, **m})

        # Hybrid pipeline on UIEB
        print(f"\n[UIEB Hybrid] {method_name} değerlendiriliyor...")
        for raw_path, ref_path in tqdm(uieb_pairs, desc="UIEB Hybrid"):
            raw = cv2.imread(str(raw_path))
            ref = cv2.imread(str(ref_path))
            if raw is None or ref is None:
                continue
            if raw.shape != ref.shape:
                ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]))
            t0 = time.perf_counter()
            enhanced = apply_pipeline(raw, combo, params)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            m = eval_enhanced(enhanced, ref)
            uieb_records.append({"dataset": "UIEB", "method": "Hybrid Pipeline",
                                  "image": raw_path.name, "time_ms": elapsed_ms, **m})

        # UIEB DL modelleri
        for dl_name, dl_dir in UIEB_DL_DIRS.items():
            if not dl_dir.exists():
                print(f"\n[SKIP UIEB] {dl_name}: {dl_dir}")
                continue
            print(f"\n[UIEB {dl_name}] değerlendiriliyor...")
            matched = 0
            for raw_path, ref_path in tqdm(uieb_pairs, desc=f"UIEB {dl_name}"):
                dl_out = None
                for ext in [raw_path.suffix, ".png", ".jpg", ".jpeg"]:
                    cand = dl_dir / (raw_path.stem + ext)
                    if cand.exists():
                        dl_out = cv2.imread(str(cand))
                        break
                if dl_out is None:
                    continue
                ref = cv2.imread(str(ref_path))
                if ref is None:
                    continue
                if dl_out.shape != ref.shape:
                    ref = cv2.resize(ref, (dl_out.shape[1], dl_out.shape[0]))
                m = eval_enhanced(dl_out, ref)
                uieb_records.append({"dataset": "UIEB", "method": dl_name,
                                      "image": raw_path.name, "time_ms": float("nan"), **m})
                matched += 1
            print(f"  {matched} görüntü eşleşti")

    # UIEB kaydet
    if uieb_records:
        df_uieb = pd.DataFrame(uieb_records)
        df_uieb.to_csv(UIEB_OUT_DIR / "dl_comparison_uieb_metrics.csv", index=False)

        uieb_summary_rows = []
        for method, group in df_uieb.groupby("method"):
            row = {"method": method, "n": len(group)}
            for metric in ["psnr", "ssim", "uiqm", "uciqe"]:
                vals = group[metric].dropna().tolist()
                if vals:
                    row[f"{metric}_mean"] = round(float(np.mean(vals)), 4)
                    row[f"{metric}_std"]  = round(float(np.std(vals, ddof=1)), 4)
            uieb_summary_rows.append(row)

        uieb_summary = pd.DataFrame(uieb_summary_rows).sort_values("psnr_mean", ascending=False)
        uieb_summary.to_csv(UIEB_OUT_DIR / "dl_comparison_uieb_summary.csv", index=False)
        with open(UIEB_OUT_DIR / "dl_comparison_uieb_summary.json", "w", encoding="utf-8") as jf:
            import json as _json
            _json.dump(uieb_summary.set_index("method").to_dict(orient="index"),
                       jf, indent=2, ensure_ascii=False)

        print("\n-- UIEB ÖZET " + "-" * 40)
        cols = ["method", "n", "psnr_mean", "ssim_mean", "uiqm_mean", "uciqe_mean"]
        print(uieb_summary[[c for c in cols if c in uieb_summary.columns]].to_string(index=False))

    # ── Kaydet ────────────────────────────────────────────────────────────────
    # EUVP kayıtlarına dataset sütunu ekle
    for r in records:
        r.setdefault("dataset", "EUVP")
    df = pd.DataFrame(records)
    raw_csv = OUT_DIR / "dl_comparison_metrics.csv"
    df.to_csv(raw_csv, index=False)

    # Özet
    summary_rows = []
    for method, group in df.groupby("method"):
        row = {"method": method, "n": len(group)}
        for metric in ["psnr", "ssim", "uiqm", "uciqe", "time_ms"]:
            vals = group[metric].dropna().tolist()
            if vals:
                row[f"{metric}_mean"] = round(float(np.mean(vals)), 4)
                row[f"{metric}_std"]  = round(float(np.std(vals, ddof=1)), 4)
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).sort_values("psnr_mean", ascending=False)
    summary.to_csv(OUT_DIR / "dl_comparison_summary.csv", index=False)

    summary_dict = summary.set_index("method").to_dict(orient="index")
    with open(OUT_DIR / "dl_comparison_summary.json", "w", encoding="utf-8") as jf:
        json.dump(summary_dict, jf, indent=2, ensure_ascii=False)

    # ── Konsol çıktısı ────────────────────────────────────────────────────────
    print("\n-- DL KARSILASTIRMA OZETI (EUVP Test Set) " + "-" * 30)
    cols = ["method","n","psnr_mean","ssim_mean","uiqm_mean","uciqe_mean","time_ms_mean"]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))
    print(f"\n[OK] Sonuçlar: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
