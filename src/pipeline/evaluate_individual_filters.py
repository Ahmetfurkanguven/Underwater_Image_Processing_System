"""
evaluate_individual_filters.py
===============================
Hedef 1: Her filtrenin bireysel performansını UIEB ve EUVP üzerinde
değerlendirir, %95 güven aralığıyla raporlar.

Filtreler: bilateral, dcp, clahe, gray_world (tekil uygulamalar)

Metrikler: PSNR (↑), SSIM (↑), UIQM (↑), UCIQE (↑)
           Her metrik için: mean, std, %95 CI (lower, upper)

Başarı kriteri: PSNR, SSIM, UIQM, UCIQE değerlerinin
                %95 güven aralığında raporlanması (n ≥ 500 görüntü).

Çalıştırma:
  python -m src.pipeline.evaluate_individual_filters

Çıktılar:
  results/individual_filters/UIEB_individual_results.csv   -- ham metrikler
  results/individual_filters/EUVP_individual_results.csv
  results/individual_filters/summary_with_CI.csv           -- CI tablosu
  results/individual_filters/summary_with_CI.json
"""

import json
import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats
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
OUT_DIR = Path("results/individual_filters")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Her filtre için kullanılacak varsayılan parametreler (literatür önerisi)
FILTER_CONFIGS = {
    "bilateral":  {"d": 7,  "sigma_color": 50, "sigma_space": 50},
    "dcp":        {"patch_size": 15, "omega": 0.95, "t0": 0.1},
    "clahe":      {"clip_limit": 2.0, "grid_size": (8, 8)},
    "gray_world": {},
}

DATASETS = {
    "UIEB": {
        "raw": Path("data/UIEB/raw"),
        "ref": Path("data/UIEB/reference"),
    },
    "EUVP": {
        "raw": Path("data/EUVP/test_samples/Inp"),
        "ref": Path("data/EUVP/test_samples/GTr"),
    },
}


# ── Yardımcılar ───────────────────────────────────────────────────────────────
def apply_filter(img: np.ndarray, name: str) -> np.ndarray:
    p = FILTER_CONFIGS[name]
    if name == "bilateral":
        return bilateral_filter(img, **p)
    if name == "dcp":
        return dcp_enhance(img, **p)
    if name == "clahe":
        return clahe_enhance(img, **p)
    if name == "gray_world":
        return gray_world(img)


def confidence_interval_95(data: list) -> tuple[float, float]:
    """Ortalama için %95 t-dağılımı güven aralığı."""
    n = len(data)
    if n < 2:
        return float("nan"), float("nan")
    se = stats.sem(data)
    ci = stats.t.interval(0.95, df=n - 1, loc=np.mean(data), scale=se)
    return float(ci[0]), float(ci[1])


def load_pairs(raw_dir: Path, ref_dir: Path):
    pairs = []
    for rp in sorted(raw_dir.glob("*.*")):
        refp = ref_dir / rp.name
        if not refp.exists():
            # EUVP: uzantı farklı olabilir (.jpg/.png)
            for ext in [".png", ".jpg", ".jpeg"]:
                alt = ref_dir / (rp.stem + ext)
                if alt.exists():
                    refp = alt
                    break
        if refp.exists():
            pairs.append((rp, refp))
    return pairs


# ── Tek dataset değerlendirmesi ────────────────────────────────────────────────
def evaluate_dataset(dataset_name: str, raw_dir: Path, ref_dir: Path) -> pd.DataFrame:
    pairs = load_pairs(raw_dir, ref_dir)
    if not pairs:
        print(f"  [UYARI] {dataset_name}: görüntü çifti bulunamadı -> atlanıyor")
        return pd.DataFrame()

    print(f"\n[{dataset_name}] {len(pairs)} görüntü çifti")

    records = []
    for filter_name in FILTER_CONFIGS:
        print(f"  Değerlendiriliyor: {filter_name} ...", end=" ", flush=True)
        for raw_path, ref_path in tqdm(pairs, desc=filter_name, leave=False):
            raw = cv2.imread(str(raw_path))
            ref = cv2.imread(str(ref_path))
            if raw is None or ref is None:
                continue
            if raw.shape != ref.shape:
                ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]))

            try:
                enhanced = apply_filter(raw, filter_name)
            except Exception:
                continue

            records.append({
                "dataset":    dataset_name,
                "filter":     filter_name,
                "image":      raw_path.name,
                "psnr":       compute_psnr(enhanced, ref),
                "ssim":       compute_ssim(enhanced, ref),
                "uiqm":       compute_uiqm(enhanced),
                "uciqe":      compute_uciqe(enhanced),
            })
        print(f"OK ({len([r for r in records if r['filter']==filter_name])} görüntü)")

    # Aynı zamanda ham görüntünün metriklerini de al (baseline)
    print(f"  Değerlendiriliyor: raw_baseline ...", end=" ", flush=True)
    for raw_path, ref_path in tqdm(pairs, desc="raw", leave=False):
        raw = cv2.imread(str(raw_path))
        ref = cv2.imread(str(ref_path))
        if raw is None or ref is None:
            continue
        if raw.shape != ref.shape:
            ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]))
        records.append({
            "dataset":  dataset_name,
            "filter":   "raw_baseline",
            "image":    raw_path.name,
            "psnr":     compute_psnr(raw, ref),
            "ssim":     compute_ssim(raw, ref),
            "uiqm":     compute_uiqm(raw),
            "uciqe":    compute_uciqe(raw),
        })
    print("OK")

    return pd.DataFrame(records)


# ── CI Özet tablosu ────────────────────────────────────────────────────────────
def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, filter_name), group in df.groupby(["dataset", "filter"]):
        row = {"dataset": dataset, "filter": filter_name, "n": len(group)}
        for metric in ["psnr", "ssim", "uiqm", "uciqe"]:
            vals = group[metric].dropna().tolist()
            if not vals:
                continue
            mn  = np.mean(vals)
            std = np.std(vals, ddof=1)
            ci_lo, ci_hi = confidence_interval_95(vals)
            row[f"{metric}_mean"] = round(mn,    4)
            row[f"{metric}_std"]  = round(std,   4)
            row[f"{metric}_ci95_lo"] = round(ci_lo, 4)
            row[f"{metric}_ci95_hi"] = round(ci_hi, 4)
        rows.append(row)
    return pd.DataFrame(rows)


# ── Ana fonksiyon ─────────────────────────────────────────────────────────────
def main():
    all_dfs = []

    for ds_name, paths in DATASETS.items():
        raw_dir = paths["raw"]
        ref_dir = paths["ref"]

        if not raw_dir.exists():
            print(f"[UYARI] {ds_name} raw dizini bulunamadı: {raw_dir} -> atlanıyor")
            continue

        df = evaluate_dataset(ds_name, raw_dir, ref_dir)
        if df.empty:
            continue

        # Ham sonuçları kaydet
        out_csv = OUT_DIR / f"{ds_name}_individual_results.csv"
        df.to_csv(out_csv, index=False)
        print(f"  -> Kaydedildi: {out_csv}")
        all_dfs.append(df)

    if not all_dfs:
        print("[HATA] Hiçbir dataset değerlendirilemedi.")
        return

    df_all = pd.concat(all_dfs, ignore_index=True)

    # CI özet tablosu
    summary = build_summary(df_all)
    summary_csv  = OUT_DIR / "summary_with_CI.csv"
    summary_json = OUT_DIR / "summary_with_CI.json"
    summary.to_csv(summary_csv, index=False)

    # JSON için de kaydet
    summary_dict = {}
    for _, row in summary.iterrows():
        key = f"{row['dataset']}_{row['filter']}"
        summary_dict[key] = {
            k: v for k, v in row.items() if k not in ["dataset", "filter"]
        }
    with open(summary_json, "w", encoding="utf-8") as jf:
        json.dump(summary_dict, jf, indent=2, ensure_ascii=False)

    # ── Konsol çıktısı ────────────────────────────────────────────────────────
    print("\n-- BIREYSEL FILTRE PERFORMANSI (%95 CI) " + "-" * 40)
    for ds in summary["dataset"].unique():
        print(f"\n  [{ds}]")
        sub = summary[summary["dataset"] == ds].copy()
        print(f"  {'Filtre':<15} {'n':>5}  "
              f"{'PSNR mean':>10} {'CI':>16}  "
              f"{'SSIM mean':>10} {'CI':>16}  "
              f"{'UIQM mean':>10}  {'UCIQE mean':>10}")
        print("  " + "-"*100)
        for _, r in sub.iterrows():
            psnr_ci  = f"[{r.get('psnr_ci95_lo','?'):.2f}, {r.get('psnr_ci95_hi','?'):.2f}]"
            ssim_ci  = f"[{r.get('ssim_ci95_lo','?'):.3f}, {r.get('ssim_ci95_hi','?'):.3f}]"
            print(f"  {r['filter']:<15} {int(r['n']):>5}  "
                  f"{r.get('psnr_mean',0):>10.4f} {psnr_ci:>16}  "
                  f"{r.get('ssim_mean',0):>10.4f} {ssim_ci:>16}  "
                  f"{r.get('uiqm_mean',0):>10.4f}  {r.get('uciqe_mean',0):>10.4f}")

    print(f"\n[OK] Sonuçlar: {OUT_DIR.resolve()}")
    print(f"     {summary_csv.name}  --  CI tablosu")
    print(f"     {summary_json.name}  --  JSON formatı")


if __name__ == "__main__":
    main()
