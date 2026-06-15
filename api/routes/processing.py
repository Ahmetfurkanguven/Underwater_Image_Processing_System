from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os, cv2, numpy as np, base64, random, sys

# ── sys.path: proje kökü ekle (src.* importları için) ────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ── Filter imports ────────────────────────────────────────────────────────────
from src.filters.clahe      import clahe_enhance
from src.filters.dark_channel import dcp_enhance, underwater_dark_channel_prior
from src.filters.bilateral  import bilateral_filter
from src.filters.grayworld  import gray_world

# ── Metric imports ────────────────────────────────────────────────────────────
from src.metrics.psnr   import compute_psnr
from src.metrics.ssim   import compute_ssim
from src.metrics.uiqm   import compute_uiqm
from src.metrics.uciqe  import compute_uciqe

# ── DL model imports (lazy singleton — yüklenmezse None döner) ────────────────
try:
    import src.models.funiegan_inference as _funiegan_mod
except Exception:
    _funiegan_mod = None

try:
    import src.models.waternet_inference as _waternet_mod
except Exception:
    _waternet_mod = None

router = APIRouter()

DATA_ROOT  = os.path.join(_PROJECT_ROOT, "data")
PUBLIC_DIR = os.path.join(_PROJECT_ROOT, "ui", "public")
os.makedirs(PUBLIC_DIR, exist_ok=True)

# Tezdeki grid_search ile BİREBİR tutarlılık için: tüm değerlendirme
# 256x256'da yapılır (raw + ref önce resize edilir, sonra pipeline/metrik).
# Bu olmadan blok-tabanlı UIQM/UCIQE çözünürlüğe bağlı farklı sonuç verir.
EVAL_SIZE = 256

# ── Water-Net: offline/önceden-hesaplanmış çıktılar ───────────────────────────
# Tezdeki orijinal TF Water-Net koşusundan üretilen çıktılar diske kopyalandı.
# Arayüz canlı TF çalıştırmaz; seçilen görüntünün hazır çıktısını diskten okur.
# Kapsam: UIEB raw (890) + EUVP underwater_imagenet trainA (3700).
WATERNET_OUT_DIRS = [
    os.path.join(DATA_ROOT, "UIEB", "eval_data", "waternet", "waternet"),
    os.path.join(DATA_ROOT, "EUVP", "eval_data", "euvp_imagenet", "waternet", "waternet"),
]

# U-Shape Transformer (UGAN'ın yerine — tez güncel). Hazır çıktılar diskten sunulur.
USHAPE_OUT_DIRS = [
    os.path.join(DATA_ROOT, "UIEB", "eval_data", "ushape", "ushape"),
    os.path.join(DATA_ROOT, "EUVP", "eval_data", "euvp_imagenet", "ushape", "ushape"),
]

# Hazır-çıktı (precomputed) DL yöntemleri: ad → dizinler + insan-okunur etiket
PRECOMPUTED_DL = {
    "Water-Net": {"dirs": WATERNET_OUT_DIRS, "scope": "UIEB raw + EUVP underwater_imagenet"},
    "U-Shape":   {"dirs": USHAPE_OUT_DIRS,   "scope": "UIEB raw + EUVP underwater_imagenet"},
}


def _find_precomputed(out_dirs, raw_path):
    """raw_path'in stem'iyle eşleşen önceden-hesaplanmış çıktıyı bulur."""
    stem = os.path.splitext(os.path.basename(raw_path))[0]
    for d in out_dirs:
        if not os.path.isdir(d):
            continue
        for ext in (".png", ".jpg", ".jpeg", ".bmp"):
            cand = os.path.join(d, stem + ext)
            if os.path.exists(cand):
                return cand
    return None

# ── Filter registry ───────────────────────────────────────────────────────────

FILTER_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "CLAHE":              {"clip_limit": 2.0, "tile_grid_size": [8, 8]},
    "DCP + Guided Filter":{"patch_size": 15, "omega": 0.95, "t0": 0.10},
    "UDCP":               {"patch_size": 15, "omega": 0.95, "t0": 0.10},
    "Bilateral Filter":   {"d": 7, "sigma_color": 50, "sigma_space": 50},
    "Gray World":         {},
    "None":               {},
}


def apply_filter(img: np.ndarray, name: str, params: dict) -> np.ndarray:
    if name == "CLAHE":
        tgs = tuple(params.get("tile_grid_size", [8, 8]))
        return clahe_enhance(img,
                             clip_limit=params.get("clip_limit", 2.0),
                             grid_size=tgs)
    if name == "DCP + Guided Filter":
        return dcp_enhance(img,
                           patch_size=int(params.get("patch_size", 15)),
                           omega=float(params.get("omega", 0.95)),
                           t0=float(params.get("t0", 0.10)))
    if name == "UDCP":
        return underwater_dark_channel_prior(img,
                           patch_size=int(params.get("patch_size", 15)),
                           omega=float(params.get("omega", 0.95)),
                           t0=float(params.get("t0", 0.10)))
    if name == "Bilateral Filter":
        return bilateral_filter(img,
                                d=int(params.get("d", 7)),
                                sigma_color=float(params.get("sigma_color", 50)),
                                sigma_space=float(params.get("sigma_space", 50)))
    if name == "Gray World":
        return gray_world(img)
    return img


def _img_to_b64(img: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _compute_metrics(enh: np.ndarray, ref: Optional[np.ndarray]) -> dict:
    psnr_val  = compute_psnr(ref, enh) if ref is not None else None
    ssim_val  = compute_ssim(ref, enh) if ref is not None else None
    uiqm_val  = compute_uiqm(enh)
    uciqe_val = compute_uciqe(enh)
    return {
        "psnr":  round(float(psnr_val),  2) if psnr_val  is not None and psnr_val != float("inf") else None,
        "ssim":  round(float(ssim_val),  4) if ssim_val  is not None else None,
        "uiqm":  round(float(uiqm_val),  3),
        "uciqe": round(float(uciqe_val), 3),
    }


# ── Dataset kaynakları (temiz, klasör-bazlı) ─────────────────────────────────
# Her kaynak: tek bir raw dizini + onun EŞLİ referans dizini.
# UIEB  = raw (890, referanslı)
# EUVP  = underwater_imagenet trainA (3700, trainB referanslı)
# Bu iki küme aynı zamanda Water-Net hazır çıktı kapsamıyla birebir örtüşür
# (toplam 4590). Karışıklık ve çapraz-dataset referans eşleşmesi engellenir.
DATASET_SOURCES = [
    {
        "dataset": "UIEB",
        "raw": os.path.join(DATA_ROOT, "UIEB", "raw"),
        "ref": os.path.join(DATA_ROOT, "UIEB", "reference"),
    },
    {
        "dataset": "EUVP",
        "raw": os.path.join(DATA_ROOT, "EUVP", "Paired", "underwater_imagenet", "trainA"),
        "ref": os.path.join(DATA_ROOT, "EUVP", "Paired", "underwater_imagenet", "trainB"),
    },
]

_IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

# Dataset gezgininde ÖNERİLEN (ilk sırada gösterilen) görüntüler — demo için seçilmiş.
# (770_img_ kasıtlı dışarıda: tezdeki örnek/figür ile tekrar olmasın diye.)
FEATURED = {
    "UIEB": ["846_img_.png", "4_img_.png", "651.png", "682_img_.png", "176_img_.png"],
    "EUVP": ["n01917289_4857.jpg", "n02607072_2353.jpg", "n02607072_14371.jpg",
             "n01914609_21108.jpg", "n02606052_8987.jpg"],
}


def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def resolve_source(raw_path: str) -> Optional[dict]:
    """raw_path'in HANGİ kaynağa ait olduğunu KLASÖR bazlı belirler.
    (stem-search değil → çapraz dataset karışması imkansız)."""
    rp = _norm(raw_path)
    for s in DATASET_SOURCES:
        base = _norm(s["raw"])
        if rp == base or rp.startswith(base + os.sep):
            return s
    return None


def find_reference_path(raw_path: str) -> Optional[str]:
    """Görüntünün KENDİ eşli referansını (aynı klasörün partneri) döndürür.
    Kaynak dışıysa veya referans yoksa None."""
    s = resolve_source(raw_path)
    if not s:
        return None
    stem = os.path.splitext(os.path.basename(raw_path))[0]
    for ext in _IMG_EXTS:
        cand = os.path.join(s["ref"], stem + ext)
        if os.path.exists(cand):
            return cand
    return None


@router.get("/dataset/images")
async def list_dataset_images(
    dataset: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    search: Optional[str] = None,
):
    """
    dataset : "EUVP" | "UIEB" | "random" | None  (None = random)
    limit   : kaç resim dön (max 500)
    offset  : sayfalama için atlanacak kayıt sayısı
    search  : dosya adında arama (büyük/küçük harf duyarsız, boşsa tüm dosyalar)
    """
    limit = min(limit, 500)

    # Hangi kaynak(lar) taranacak — dataset filtresi
    if dataset and dataset != "random":
        active_sources = [s for s in DATASET_SOURCES if s["dataset"] == dataset]
    else:
        active_sources = DATASET_SOURCES  # random = hepsi

    # Tüm adayları topla (search filtresi uygula)
    search_lc = search.lower().strip() if search else ""
    all_candidates = []   # (fname, raw_dir, ref_dir, ds_name)

    for s in active_sources:
        raw_dir, ref_dir, ds_name = s["raw"], s["ref"], s["dataset"]
        if not os.path.isdir(raw_dir):
            continue
        for fname in sorted(os.listdir(raw_dir)):   # sorted → tutarlı sıra
            if os.path.splitext(fname)[1].lower() not in _IMG_EXTS:
                continue
            if search_lc and search_lc not in fname.lower():
                continue
            all_candidates.append((fname, raw_dir, ref_dir, ds_name))

    # Arama yoksa karıştır; arama varsa sıralı tut (isim benzerliğine göre)
    if not search_lc:
        random.shuffle(all_candidates)
        # ÖNERİLEN görüntüleri başa al (FEATURED sırasıyla) — UIEB/EUVP sabit ilk sıra
        rank = {}
        for s in active_sources:
            for i, nm in enumerate(FEATURED.get(s["dataset"], [])):
                rank[(s["dataset"], nm)] = i
        if rank:
            feat = sorted((c for c in all_candidates if (c[3], c[0]) in rank),
                          key=lambda c: rank[(c[3], c[0])])
            rest = [c for c in all_candidates if (c[3], c[0]) not in rank]
            all_candidates = feat + rest

    # Sayfalama
    paged = all_candidates[offset: offset + limit]

    results = []
    for fname, raw_dir, ref_dir, ds_name in paged:
        raw_path = os.path.join(raw_dir, fname)

        # Referans ara — SADECE bu kaynağın eşli ref dizininde (çapraz eşleşme yok)
        ref_path = None
        stem = os.path.splitext(fname)[0]
        for ext in _IMG_EXTS:
            cand = os.path.join(ref_dir, stem + ext)
            if os.path.exists(cand):
                ref_path = cand
                break

        img = cv2.imread(raw_path)
        if img is None:
            continue

        h, w  = img.shape[:2]
        scale = min(160 / w, 120 / h)
        tn    = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))

        results.append({
            "name":      fname,
            "dataset":   ds_name,
            "raw_path":  raw_path,
            "ref_path":  ref_path,
            "has_ref":   ref_path is not None,
            "thumbnail": _img_to_b64(tn, quality=70),
        })

    return {
        "total":   len(all_candidates),   # filtreden geçen toplam sayı
        "offset":  offset,
        "limit":   limit,
        "results": results,
    }


# ── Pipeline run ──────────────────────────────────────────────────────────────

class SlotConfig(BaseModel):
    name: str
    params: Dict[str, Any] = {}


class PipelineRequest(BaseModel):
    image_path: Optional[str] = None
    filters: List[SlotConfig] = []
    run_dl_models: bool = False   # True → FUnIE-GAN canlı + Water-Net/U-Shape hazır çıktı


@router.post("/run")
async def run_pipeline(request: PipelineRequest):
    # 1. Görüntü yükle — seçilmediyse ilk kaynaktan varsayılan bir görüntü
    raw_path = request.image_path
    if not raw_path or not os.path.exists(raw_path):
        raw_dir = next((s["raw"] for s in DATASET_SOURCES if os.path.isdir(s["raw"])), None)
        files = [f for f in os.listdir(raw_dir)
                 if os.path.splitext(f)[1].lower() in _IMG_EXTS] if raw_dir else []
        if not files:
            return JSONResponse({"status": "error", "message": "Veri seti bulunamadı."}, status_code=400)
        raw_path = os.path.join(raw_dir, sorted(files)[0])

    img = cv2.imread(raw_path)
    if img is None:
        return JSONResponse({"status": "error", "message": f"Görüntü okunamadı: {raw_path}"}, status_code=400)

    # Tezdeki grid_search ile tutarlılık: önce 256x256'ya küçült
    img = cv2.resize(img, (EVAL_SIZE, EVAL_SIZE))

    # 2. Referans görüntü — SADECE görüntünün kendi eşli ref dizininden
    #    (klasör-bazlı çözümleme; çapraz dataset eşleşmesi imkansız)
    ref_img = None
    ref_candidate = find_reference_path(raw_path)
    if ref_candidate:
        ref_img = cv2.imread(ref_candidate)
        if ref_img is not None:
            ref_img = cv2.resize(ref_img, (EVAL_SIZE, EVAL_SIZE))

    # 3. Filtre pipeline
    pipeline_img = img.copy()
    applied = []
    for slot in request.filters:
        if slot.name and slot.name != "None":
            pipeline_img = apply_filter(pipeline_img, slot.name, slot.params)
            applied.append(slot.name)

    # 4. Metrikler
    raw_metrics      = _compute_metrics(img, ref_img)
    pipeline_metrics = _compute_metrics(pipeline_img, ref_img)

    # 5. DL model inference
    dl_results: dict = {}

    def _run_model(mod, name):
        if mod is None:
            return {"loaded": False, "image_b64": None, "metrics": None,
                    "error": "Modül yüklenemedi."}
        model = mod.get_model()
        if model is None:
            return {"loaded": False, "image_b64": None, "metrics": None,
                    "error": mod.get_load_error()}
        try:
            out  = model.enhance(img)
            mets = _compute_metrics(out, ref_img)
            return {"loaded": True, "image_b64": _img_to_b64(out), "metrics": mets, "error": None}
        except Exception as e:
            return {"loaded": True, "image_b64": None, "metrics": None, "error": str(e)}

    def _run_precomputed(name):
        """Precomputed DL (Water-Net / U-Shape): canlı inference yerine tezdeki
        hazır çıktıyı diskten oku. 256x256'ya küçültülüp aynı metriklerle puanlanır."""
        cfg = PRECOMPUTED_DL[name]
        cand = _find_precomputed(cfg["dirs"], raw_path)
        if cand is None:
            return {"loaded": False, "image_b64": None, "metrics": None,
                    "precomputed": True,
                    "error": "Bu görüntü için hazır %s çıktısı yok (kapsam: %s)."
                             % (name, cfg["scope"])}
        out = cv2.imread(cand)
        if out is None:
            return {"loaded": False, "image_b64": None, "metrics": None,
                    "precomputed": True, "error": "Çıktı okunamadı: %s" % cand}
        out = cv2.resize(out, (EVAL_SIZE, EVAL_SIZE))
        mets = _compute_metrics(out, ref_img)
        return {"loaded": True, "image_b64": _img_to_b64(out), "metrics": mets,
                "precomputed": True, "error": None}

    if request.run_dl_models:
        dl_results["FunIE-GAN"] = _run_model(_funiegan_mod, "FunIE-GAN")
        dl_results["Water-Net"] = _run_precomputed("Water-Net")
        dl_results["U-Shape"]   = _run_precomputed("U-Shape")
    else:
        err = _funiegan_mod.get_load_error() if _funiegan_mod else "Modül yüklenemedi."
        loaded = _funiegan_mod is not None and _funiegan_mod.get_model() is not None
        dl_results["FunIE-GAN"] = {"loaded": loaded, "image_b64": None, "metrics": None, "error": err}
        # Precomputed yöntemler: diskte hazır çıktı var mı?
        for name, cfg in PRECOMPUTED_DL.items():
            avail = _find_precomputed(cfg["dirs"], raw_path) is not None
            dl_results[name] = {"loaded": avail, "image_b64": None, "metrics": None,
                                "precomputed": True,
                                "error": None if avail else "Bu görüntü için hazır çıktı yok."}

    return {
        "status":          "success",
        "image_name":      os.path.basename(raw_path),
        "applied_filters": applied,
        "has_reference":   ref_img is not None,
        "images": {
            "original": _img_to_b64(img),
            "pipeline": _img_to_b64(pipeline_img),
        },
        "metrics": {
            "original": raw_metrics,
            "pipeline": pipeline_metrics,
        },
        "dl_models": dl_results,
    }


# ── Filter defaults ───────────────────────────────────────────────────────────

@router.get("/dataset/counts")
async def get_dataset_counts():
    """Her dataset'teki gerçek görüntü sayısını döndürür."""
    counts = {}
    for s in DATASET_SOURCES:
        ds = s["dataset"]
        n = 0
        if os.path.isdir(s["raw"]):
            n = sum(1 for f in os.listdir(s["raw"])
                    if os.path.splitext(f)[1].lower() in _IMG_EXTS)
        counts[ds] = counts.get(ds, 0) + n
    counts["random"] = sum(counts.values())
    return counts


@router.get("/dataset/identify")
async def identify_image(name: str, size: Optional[int] = None):
    """
    Sürükle-bırak akıllı tanıma:
    Bırakılan dosyayı DOSYA ADI + BOYUT eşleşmesiyle datasette arar.
    Sadece bilinen raw/paired serisindeki görüntüler kabul edilir.

    name : bırakılan dosyanın adı (örn. "766_img_.png")
    size : dosya boyutu (byte) — ad çakışmalarını ayırt etmek için

    Dönüş: eşleşirse seçilebilir görüntü nesnesi (dataset_images ile aynı şekil),
           eşleşmezse {matched: false, reason: ...}
    """
    base = os.path.basename(name)
    stem, ext = os.path.splitext(base)

    name_hits = []   # ad eşleşmeleri (boyut bağımsız)
    for s in DATASET_SOURCES:
        raw_dir = s["raw"]
        if not os.path.isdir(raw_dir):
            continue
        # Tam ad eşleşmesi; uzantı farkını da tolere et (aynı stem)
        candidates = [base] + [stem + e for e in _IMG_EXTS]
        for cand_name in dict.fromkeys(candidates):
            cand = os.path.join(raw_dir, cand_name)
            if os.path.exists(cand):
                fsize = os.path.getsize(cand)
                name_hits.append({"source": s, "path": cand,
                                  "fname": cand_name, "fsize": fsize})

    if not name_hits:
        return {"matched": False,
                "reason": f"'{base}' hiçbir dataset klasöründe bulunamadı. "
                          f"Yalnızca UIEB raw veya EUVP paired görüntüleri kabul edilir."}

    # Boyut verildiyse: tam boyut eşleşmesini tercih et (akıllı ayrım)
    chosen = None
    if size is not None:
        exact = [h for h in name_hits if h["fsize"] == size]
        if exact:
            chosen = exact[0]
        else:
            # Ad var ama boyut farklı → değiştirilmiş/farklı görüntü, reddet
            return {"matched": False,
                    "reason": f"'{base}' bulundu ama dosya boyutu eşleşmiyor "
                              f"(bırakılan: {size} B, datasette: "
                              f"{', '.join(str(h['fsize']) for h in name_hits)} B). "
                              f"Orijinal dataset görüntüsü olduğundan emin olun."}
    else:
        chosen = name_hits[0]

    s = chosen["source"]
    raw_path = chosen["path"]
    ref_path = find_reference_path(raw_path)

    img = cv2.imread(raw_path)
    if img is None:
        return {"matched": False, "reason": f"Görüntü okunamadı: {raw_path}"}

    h, w  = img.shape[:2]
    scale = min(160 / w, 120 / h)
    tn    = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))

    return {
        "matched":   True,
        "ambiguous": size is None and len(name_hits) > 1,
        "name":      chosen["fname"],
        "dataset":   s["dataset"],
        "raw_path":  raw_path,
        "ref_path":  ref_path,
        "has_ref":   ref_path is not None,
        "thumbnail": _img_to_b64(tn, quality=70),
    }


@router.get("/filter-defaults")
async def get_filter_defaults():
    return FILTER_DEFAULTS


# ── DL model status ───────────────────────────────────────────────────────────

@router.get("/ai-models/status")
async def get_ai_models_status():
    def _status(mod, install_hint, weights_url):
        if mod is None:
            return {"loaded": False, "device": None,
                    "install_hint": install_hint, "weights_url": weights_url,
                    "error": "Modül import edilemedi."}
        model = mod.get_model()
        loaded = model is not None
        device = None
        if loaded and hasattr(model, "device"):
            device = str(model.device)
        return {
            "loaded": loaded,
            "device": device,
            "install_hint": install_hint if not loaded else None,
            "weights_url":  weights_url  if not loaded else None,
            "error": mod.get_load_error() if not loaded else None,
        }

    return {
        "FunIE-GAN": _status(
            _funiegan_mod,
            install_hint="Ağırlığı weights/ klasörüne koyun: funiegan_net_G.pth",
            weights_url="https://drive.google.com/drive/folders/1MoJMinFdh7xlz4DBZBN55Dpb-5YBj7gE",
        ),
        # Water-Net & U-Shape: offline/önceden-hesaplanmış mod (canlı inference yok).
        # Tezdeki orijinal çıktılar diskten sunulur.
        "Water-Net": _precomputed_status(
            "Water-Net", "https://github.com/Li-Chongyi/Water-Net_Code"),
        "U-Shape": _precomputed_status(
            "U-Shape", "https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement"),
    }


def _precomputed_available(name) -> bool:
    """Verilen precomputed yöntem için en az bir çıktı dizini dolu mu?"""
    for d in PRECOMPUTED_DL[name]["dirs"]:
        if os.path.isdir(d) and any(
            f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
            for f in os.listdir(d)
        ):
            return True
    return False


def _precomputed_status(name, weights_url):
    avail = _precomputed_available(name)
    return {
        "loaded": avail,
        "device": "offline (precomputed)",
        "mode": "precomputed",
        "install_hint": None if avail else
            "%s çıktıları bulunamadı. Tezdeki sample çıktılarını ilgili "
            "eval_data/.../%s klasörlerine kopyalayın." % (name, name.lower().replace("-", "")),
        "weights_url": weights_url,
        "coverage": PRECOMPUTED_DL[name]["scope"],
        "error": None,
    }
