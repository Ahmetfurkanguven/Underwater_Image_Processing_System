# uwenhance

**CPU-only underwater image enhancement** — the metric-optimised classical
pipeline ("Ours" / C111) from the graduation project *Development of an Image
Processing System for an Underwater Vehicle* (EEEPRJ28, Eskişehir Technical
University, EEE Dept., supported by TÜBİTAK 2209-A).

No GPU and no PyTorch required — runs on a laptop, a Jetson Nano, or a Raspberry
Pi 4B. Only `numpy`, `opencv-python` and `scikit-image`.

```
Gray-World  →  CLAHE  →  Bilateral filter  →  Dark Channel Prior (+ Guided filter)
```

This is the configuration that scored the **highest UIQM and UCIQE** among all
classical and deep-learning methods compared in the thesis (vs. FUnIE-GAN,
Water-Net, U-Shape Transformer), at ~222 FPS on an Intel Core i7 CPU (256×256).

## Install

```bash
pip install uwenhance
```

Or directly from GitHub:

```bash
pip install "git+https://github.com/Ahmetfurkanguven/Underwater_Image_Processing_System.git"
```

## Quick start

```python
import cv2
from uwenhance import enhance

img = cv2.imread("input.jpg")      # BGR (OpenCV)
out = enhance(img)                 # enhanced BGR
cv2.imwrite("output.jpg", out)
```

By default the image is processed at 256×256 (the thesis evaluation size). For
the original resolution:

```python
out = enhance(img, resize=False)
```

## Metrics

```python
from uwenhance.metrics import uiqm, uciqe, psnr, ssim, compute_all

compute_all(out)                   # {'uiqm': ..., 'uciqe': ...}
compute_all(out, reference=gt)     # also 'psnr', 'ssim'
```

- **UIQM** — Underwater Image Quality Measure (Panetta et al., 2016)
- **UCIQE** — Underwater Color Image Quality Evaluation (Yang & Sowmya, 2015),
  bounded saturation `chroma/√(chroma²+L²)`
- **PSNR / SSIM** — reference-based (scikit-image)

All four reproduce the thesis figure values exactly (e.g. UIEB `770_img_` →
PSNR 25.90, SSIM 0.977, UIQM 2.310, UCIQE 0.499).

## Individual filters

```python
from uwenhance.filters import gray_world, clahe, bilateral, dcp

x = gray_world(img)
x = clahe(x, clip_limit=1.0)
x = bilateral(x, d=5, sigma_color=25, sigma_space=25)
x = dcp(x, omega=0.95, t0=0.10)
```

## Command line

```bash
uwenhance input.jpg -o output.jpg              # single image
uwenhance input.jpg -o output.jpg --metrics    # print UIQM / UCIQE
uwenhance in_dir/  -o out_dir/                 # whole folder
uwenhance input.jpg -o output.jpg --full       # original resolution
```

## Pipeline configuration

| Block | Parameters |
|-------|------------|
| Gray-World | (parameter-free) |
| CLAHE | `clip_limit=1.0`, `grid=(8,8)` (on LAB L channel) |
| Bilateral | `d=5`, `sigma_color=25`, `sigma_space=25` |
| DCP | `patch=15`, `omega=0.95`, `t0=0.10`, guided filter on |

The full config is exposed as `uwenhance.CONFIG` and can be overridden via
`enhance(img, config=...)`.

## License

MIT — see [LICENSE](../LICENSE).

## Citation

> A. F. Güven, B. Hafçı, Z. Doğan. *Development of an Image Processing System for
> an Underwater Vehicle (EEEPRJ28).* Eskişehir Technical University, Dept. of
> Electrical-Electronics Engineering, 2026. Supervisor: Asst. Prof. Hüseyin
> Ersin Erol. Supported by TÜBİTAK 2209-A.
