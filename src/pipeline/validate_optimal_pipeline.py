"""
validate_optimal_pipeline.py
============================
Proje kapsamındaki 4 filtre ile tüm permütasyonları (4! = 24) UIEB + EUVP
veri setleri üzerinde test eder ve KESİN en iyi pipeline'ı belirler.

Filtreler (scope):
  dcp        — Dark Channel Prior + Guided Filter (transmission refinement dahil)
  bilateral  — Bilateral Filter
  clahe      — CLAHE (LAB L-kanalı)
  gray_world — Gray-World renk dengesi

Not: Guided Filter, DCP'nin iç adımıdır (refine_transmission).
     Standalone ayrı filtre DEĞİLDİR.

Arama uzayı:
  4! = 24 permütasyon  ×  5 parametre seti  =  120 konfigürasyon

Metrikler:
  PSNR (↑)  SSIM (↑)  UIQM (↑)  UCIQE (↑)  LPIPS (↓)

LPIPS: paralel worker'larda PyTorch crash'ini önlemek için
       ana süreçte sadece top-10 üzerinde ayrıca hesaplanır.

Çalıştırma:
  python -m src.pipeline.validate_optimal_pipeline

Çıktılar (per dataset):
  results/validation/UIEB_all_permutations.csv
  results/validation/EUVP_all_permutations.csv
Kombine:
  results/validation/all_datasets_raw.csv
  results/validation/top10_pipelines.csv
  results/validation/best_pipeline.json
"""

import csv
import itertools
import json
import os
import sys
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
# UIEB: 890 paired görüntü (tek dizin)
# EUVP: Paired alt kümelerinden rastgele 2000 görüntü (toplam ~11435 pair)
#   underwater_dark:       5550 pair
#   underwater_imagenet:   3700 pair
#   underwater_scenes:     2185 pair

DATASETS = {
    "UIEB": [
        {"raw": Path("data/UIEB/raw"),
         "ref": Path("data/UIEB/reference")},
    ],
    "EUVP": [
        {"raw": Path("data/EUVP/Paired/underwater_dark/trainA"),
         "ref": Path("data/EUVP/Paired/underwater_dark/trainB")},
        {"raw": Path("data/EUVP/Paired/underwater_imagenet/trainA"),
         "ref": Path("data/EUVP/Paired/underwater_imagenet/trainB")},
        {"raw": Path("data/EUVP/Paired/underwater_scenes/trainA"),
         "ref": Path("data/EUVP/Paired/underwater_scenes/trainB")},
    ],
}

# EUVP için maksimum görüntü sayısı (tezde "2000 görüntü alt kümesi")
EUVP_MAX = 2000

# Geriye dönük uyumluluk
RAW_DIR = DATASETS["UIEB"][0]["raw"]
REF_DIR = DATASETS["UIEB"][0]["ref"]

OUT_DIR = Path("results/validation")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_IMAGES = None   # None = tüm görüntüler (UIEB: 890, EUVP: 515)

# 4 bağımsız filtre
FILTERS = ["bilateral", "dcp", "clahe", "gray_world"]

# ── 5 Parametre Seti ──────────────────────────────────────────────────────────
# Her set tüm filtrelerin hiperparametrelerini birlikte tanımlar.
# Mantık: hafiften güçlüye doğru kademeli artış.
PARAM_SETS = [
    {   # Set 1 — hafif / referans (literatür defaults)
        "bilateral": {"d": 5,  "sigma_color": 35,  "sigma_space": 35},
        "dcp":       {"patch_size": 15, "omega": 0.95, "t0": 0.10},
        "clahe":     {"clip_limit": 1.5, "grid_size": (8,  8)},
        "gray_world":{},
    },
    {   # Set 2 — dengeli / orta
        "bilateral": {"d": 7,  "sigma_color": 50,  "sigma_space": 50},
        "dcp":       {"patch_size": 15, "omega": 0.95, "t0": 0.10},
        "clahe":     {"clip_limit": 2.0, "grid_size": (8,  8)},
        "gray_world":{},
    },
    {   # Set 3 — orta-güçlü
        "bilateral": {"d": 9,  "sigma_color": 75,  "sigma_space": 75},
        "dcp":       {"patch_size": 15, "omega": 0.90, "t0": 0.10},
        "clahe":     {"clip_limit": 3.0, "grid_size": (8,  8)},
        "gray_world":{},
    },
    {   # Set 4 — güçlü / küçük patch DCP
        "bilateral": {"d": 9,  "sigma_color": 75,  "sigma_space": 75},
        "dcp":       {"patch_size": 7,  "omega": 0.90, "t0": 0.05},
        "clahe":     {"clip_limit": 3.0, "grid_size": (16, 16)},
        "gray_world":{},
    },
    {   # Set 5 — agresif kontrast + derin bilateral
        "bilateral": {"d": 11, "sigma_color": 100, "sigma_space": 100},
        "dcp":       {"patch_size": 7,  "omega": 0.85, "t0": 0.05},
        "clahe":     {"clip_limit": 4.0, "grid_size": (16, 16)},
        "gray_world":{},
    },
]

FIELDS = [
    "combo", "param_set",
    "psnr_mean", "psnr_std",
    "ssim_mean", "ssim_std",
    "uiqm_mean", "uiqm_std",
    "uciqe_mean","uciqe_std",
    "n_images",
]


# ── Filtre uygulayıcı ─────────────────────────────────────────────────────────
def apply_filter(img: np.ndarray, name: str, params: dict) -> np.ndarray:
    p = params.get(name, {})
    if name == "bilateral":
        return bilateral_filter(img, **p)
    if name == "dcp":
        return dcp_enhance(img, **p)
    if name == "clahe":
        return clahe_enhance(img, **p)
    if name == "gray_world":
        return gray_world(img)
    raise ValueError(f"Bilinmeyen filtre: {name}")


def apply_pipeline(img: np.ndarray, combo: tuple, params: dict) -> np.ndarray:
    out = img.copy()
    for name in combo:
        out = apply_filter(out, name, params)
    return out


# ── Görüntü çiftlerini yükle ──────────────────────────────────────────────────
def _collect_pairs_from_dir(raw_dir: Path, ref_dir: Path) -> list:
    """Tek bir (raw_dir, ref_dir) çiftinden eşleşen dosyaları döndürür."""
    pairs = []
    if not raw_dir.exists() or not ref_dir.exists():
        return pairs
    for rp in sorted(raw_dir.glob("*.*")):
        refp = ref_dir / rp.name
        if not refp.exists():
            for ext in [".png", ".jpg", ".jpeg"]:
                alt = ref_dir / (rp.stem + ext)
                if alt.exists():
                    refp = alt
                    break
        if refp.exists():
            pairs.append((rp, refp))
    return pairs


def load_pairs_for_dataset(ds_name: str) -> list:
    """
    Dataset adına göre tüm alt dizinlerden pair'leri toplar.
    EUVP için EUVP_MAX kadar rastgele örnekler (seed=42).
    """
    all_pairs = []
    for entry in DATASETS[ds_name]:
        all_pairs.extend(_collect_pairs_from_dir(Path(entry["raw"]), Path(entry["ref"])))

    if not all_pairs:
        return []

    cap = EUVP_MAX if ds_name == "EUVP" else MAX_IMAGES
    if cap is not None and len(all_pairs) > cap:
        rng = np.random.default_rng(seed=42)
        idx = rng.choice(len(all_pairs), size=cap, replace=False)
        all_pairs = [all_pairs[i] for i in sorted(idx)]

    return all_pairs


def load_pairs_from(raw_dir: Path, ref_dir: Path, label: str = "") -> list:
    """Geriye dönük uyumluluk — tek dizin çifti yükler."""
    pairs = _collect_pairs_from_dir(raw_dir, ref_dir)
    if MAX_IMAGES is not None and len(pairs) > MAX_IMAGES:
        rng = np.random.default_rng(seed=42)
        idx = rng.choice(len(pairs), size=MAX_IMAGES, replace=False)
        pairs = [pairs[i] for i in sorted(idx)]
    if label:
        print(f"[OK] {label}: {len(pairs)} görüntü çifti")
    return pairs


def load_pairs():
    """Geriye dönük uyumluluk — sadece UIEB döndürür."""
    return load_pairs_for_dataset("UIEB")


# ── Tek konfigürasyonu değerlendir (seri, LPIPS YOK) ─────────────────────────
def eval_config(combo: tuple, p_idx: int, pairs: list) -> dict | None:
    params    = PARAM_SETS[p_idx]
    combo_str = "->".join(combo)
    psnrs, ssims, uiqms, uciqes = [], [], [], []

    for raw_path, ref_path in pairs:
        raw = cv2.imread(str(raw_path))
        ref = cv2.imread(str(ref_path))
        if raw is None or ref is None:
            continue
        if raw.shape != ref.shape:
            ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]))
        try:
            enhanced = apply_pipeline(raw, combo, params)
        except Exception:
            continue
        psnrs.append(compute_psnr(enhanced, ref))
        ssims.append(compute_ssim(enhanced, ref))
        uiqms.append(compute_uiqm(enhanced))
        uciqes.append(compute_uciqe(enhanced))

    if not psnrs:
        return None
    return {
        "combo":      combo_str,
        "param_set":  p_idx + 1,
        "psnr_mean":  round(float(np.mean(psnrs)),  4),
        "psnr_std":   round(float(np.std(psnrs)),   4),
        "ssim_mean":  round(float(np.mean(ssims)),  4),
        "ssim_std":   round(float(np.std(ssims)),   4),
        "uiqm_mean":  round(float(np.mean(uiqms)),  4),
        "uiqm_std":   round(float(np.std(uiqms)),   4),
        "uciqe_mean": round(float(np.mean(uciqes)), 4),
        "uciqe_std":  round(float(np.std(uciqes)),  4),
        "n_images":   len(psnrs),
    }


# ── LPIPS: sadece top-N için ana süreçte ─────────────────────────────────────
def compute_lpips_for_top(top_rows: list, pairs: list) -> dict:
    """
    top_rows: [{"combo": "...", "param_set": 1, ...}, ...]
    returns: {(combo_str, param_set): lpips_mean}
    """
    try:
        import torch
        import lpips as lpips_lib
        fn = lpips_lib.LPIPS(net="vgg", verbose=False)
        fn.eval()
    except Exception:
        print("[INFO] LPIPS paketi bulunamadı, atlanıyor.")
        return {}

    def to_tensor(img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)

    results = {}
    for row in tqdm(top_rows, desc="LPIPS (top-10)"):
        combo  = tuple(row["combo"].split("->"))
        p_idx  = int(row["param_set"]) - 1
        params = PARAM_SETS[p_idx]
        vals   = []
        for raw_path, ref_path in pairs:
            raw = cv2.imread(str(raw_path))
            ref = cv2.imread(str(ref_path))
            if raw is None or ref is None:
                continue
            if raw.shape != ref.shape:
                ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]))
            try:
                enhanced = apply_pipeline(raw, combo, params)
            except Exception:
                continue
            with torch.no_grad():
                v = fn(to_tensor(enhanced), to_tensor(ref)).item()
            vals.append(v)
        if vals:
            results[(row["combo"], row["param_set"])] = round(float(np.mean(vals)), 4)
    return results


# ── Tek dataset için 120 konfigürasyonu paralel değerlendir ──────────────────
def _run_dataset(ds_name: str, pairs: list) -> pd.DataFrame:
    """
    Verilen görüntü çiftleri üzerinde 120 konfigürasyonu değerlendirir.
    Sonuçları OUT_DIR/{ds_name}_all_permutations.csv dosyasına kaydeder.
    Checkpoint desteği: varsa mevcut kayıtları atlar.
    """
    all_perms = list(itertools.permutations(FILTERS))
    configs   = [(combo, p_idx)
                 for combo in all_perms
                 for p_idx in range(len(PARAM_SETS))]

    out_file = OUT_DIR / f"{ds_name}_all_permutations.csv"

    done_keys: set = set()
    if out_file.exists():
        try:
            df_prev = pd.read_csv(out_file)
            done_keys = set(zip(df_prev["combo"], df_prev["param_set"].astype(int)))
            print(f"  [RESUME] {ds_name}: {len(done_keys)} kayıt bulundu, devam ediliyor.")
        except Exception:
            pass

    todo = [(c, p) for c, p in configs
            if ("->".join(c), p + 1) not in done_keys]
    print(f"  [OK] {ds_name}: Yapılacak {len(todo)} konfigürasyon")

    N_JOBS = 4
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(
        delayed(eval_config)(combo, p_idx, pairs)
        for combo, p_idx in todo
    )

    header_written = out_file.exists() and bool(done_keys)
    with open(out_file, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if not header_written:
            writer.writeheader()
        for row in results:
            if row:
                writer.writerow(row)
        fh.flush()

    df = pd.read_csv(out_file)
    print(f"  [OK] {ds_name}: {len(df)} konfigürasyon tamamlandı -> {out_file.name}")
    return df


def _minmax(col: pd.Series) -> pd.Series:
    mn, mx = col.min(), col.max()
    return (col - mn) / (mx - mn + 1e-8)


# ── Ana döngü ─────────────────────────────────────────────────────────────────
def main():
    all_perms     = list(itertools.permutations(FILTERS))   # 4! = 24
    configs_count = len(all_perms) * len(PARAM_SETS)        # 24 × 5 = 120
    print(f"[OK] {len(all_perms)} permütasyon x {len(PARAM_SETS)} parametre seti "
          f"= {configs_count} konfigürasyon")
    print(f"[OK] Paralel isci: 4  |  MAX_IMAGES: {MAX_IMAGES}")

    # ── Her dataset için 120-config grid search ───────────────────────────────
    per_dataset: dict = {}   # ds_name -> DataFrame
    all_pairs:   dict = {}   # ds_name -> list of (raw_path, ref_path)

    for ds_name in DATASETS:
        print(f"\n-- {ds_name} " + "-" * 60)
        pairs = load_pairs_for_dataset(ds_name)
        print(f"[OK] {ds_name}: {len(pairs)} görüntü çifti yüklendi")
        if not pairs:
            print(f"  [UYARI] {ds_name}: görüntü çifti yok -> atlanıyor")
            continue
        all_pairs[ds_name]   = pairs
        per_dataset[ds_name] = _run_dataset(ds_name, pairs)

    if not per_dataset:
        print("[HATA] Hiçbir dataset degerlendirilemedi.")
        return

    # ── Dataset başına normalize skor ─────────────────────────────────────────
    # Her dataset kendi içinde min-max normalize → kombine average
    norm_dfs = []
    for ds_name, df in per_dataset.items():
        df = df.copy()
        df["ds"] = ds_name
        df["score_psnr"]  = _minmax(df["psnr_mean"])
        df["score_ssim"]  = _minmax(df["ssim_mean"])
        df["score_uiqm"]  = _minmax(df["uiqm_mean"])
        df["score_uciqe"] = _minmax(df["uciqe_mean"])
        df["ds_score"] = (df["score_psnr"] + df["score_ssim"] +
                          df["score_uiqm"] + df["score_uciqe"]) / 4.0
        norm_dfs.append(df)

    df_all = pd.concat(norm_dfs, ignore_index=True)
    df_all.to_csv(OUT_DIR / "all_datasets_raw.csv", index=False)
    print(f"\n[OK] Ham birlesik veri kaydedildi: all_datasets_raw.csv")

    # (combo, param_set) bazında tüm dataset skorlarını ortalama
    df_combined = (
        df_all.groupby(["combo", "param_set"], as_index=False)
        .agg(
            overall_score=("ds_score",   "mean"),
            psnr_mean    =("psnr_mean",  "mean"),
            ssim_mean    =("ssim_mean",  "mean"),
            uiqm_mean    =("uiqm_mean",  "mean"),
            uciqe_mean   =("uciqe_mean", "mean"),
            n_datasets   =("ds",         "count"),
        )
    )

    df_sorted = df_combined.sort_values("overall_score", ascending=False).reset_index(drop=True)
    df_sorted["rank"] = df_sorted.index + 1

    # ── LPIPS: sadece top-10 için ana süreçte ─────────────────────────────────
    # UIEB pairs tercih edilir (daha büyük dataset); yoksa ilkini al
    lpips_pairs = all_pairs.get("UIEB") or next(iter(all_pairs.values()))
    top10_rows  = df_sorted.head(10).to_dict("records")
    print("\n[LPIPS] Top-10 pipeline için LPIPS hesaplanıyor...")
    lpips_map = compute_lpips_for_top(top10_rows, lpips_pairs)

    df_sorted["lpips_mean"] = df_sorted.apply(
        lambda r: lpips_map.get((r["combo"], int(r["param_set"])), float("nan")),
        axis=1
    )

    # LPIPS varsa overall_score'u yeniden hesapla (sadece top-10 için anlamlı)
    has_lpips = df_sorted["lpips_mean"].notna()
    if has_lpips.any():
        df_sorted.loc[has_lpips, "score_lpips"] = 1.0 - _minmax(
            df_sorted.loc[has_lpips, "lpips_mean"]
        )
        df_sorted.loc[has_lpips, "overall_score_with_lpips"] = (
            df_sorted.loc[has_lpips, "overall_score"] * 4.0
            + df_sorted.loc[has_lpips, "score_lpips"]
        ) / 5.0

    # ── Top-10 kaydet ─────────────────────────────────────────────────────────
    top10_cols = ["rank", "combo", "param_set", "n_datasets", "overall_score",
                  "psnr_mean", "ssim_mean", "lpips_mean",
                  "uiqm_mean", "uciqe_mean"]
    available  = [c for c in top10_cols if c in df_sorted.columns]
    top10 = df_sorted[available].head(10)
    top10.to_csv(OUT_DIR / "top10_pipelines.csv", index=False)

    datasets_used = "+".join(per_dataset.keys())
    print(f"\n-- TOP 10 PIPELINE (kombine skor, {datasets_used}) " + "-" * 30)
    print(top10.to_string(index=False))

    # ── En iyi pipeline JSON ──────────────────────────────────────────────────
    best  = df_sorted.iloc[0]
    p_idx = int(best["param_set"]) - 1
    best_info = {
        "pipeline":      best["combo"],
        "param_set":     int(best["param_set"]),
        "parameters":    PARAM_SETS[p_idx],
        "datasets":      list(per_dataset.keys()),
        "overall_score": round(float(best["overall_score"]), 4),
        "metrics": {
            "psnr_mean":  round(float(best["psnr_mean"]),  4),
            "ssim_mean":  round(float(best["ssim_mean"]),  4),
            "lpips_mean": round(float(best.get("lpips_mean", float("nan"))), 4),
            "uiqm_mean":  round(float(best["uiqm_mean"]),  4),
            "uciqe_mean": round(float(best["uciqe_mean"]), 4),
        },
    }
    with open(OUT_DIR / "best_pipeline.json", "w", encoding="utf-8") as jf:
        json.dump(best_info, jf, indent=2, ensure_ascii=False)

    print("\n-- KESIN EN IYI PIPELINE " + "-" * 50)
    print(json.dumps(best_info, indent=2, ensure_ascii=False))
    print(f"\n[OK] Sonuçlar: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
