from pathlib import Path

# Proje kök dizini
ROOT_DIR = Path(__file__).resolve().parents[2]

# Ana klasörler
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

# Alt klasörler
PIPELINE_RESULTS = RESULTS_DIR / "pipelines"
OPTIMIZED_RESULTS = RESULTS_DIR / "optimized"
BATCH_RESULTS = RESULTS_DIR / "batch_runs"
METRIC_RESULTS = RESULTS_DIR / "metrics"

# Klasörleri otomatik oluştur
for d in [
    DATA_DIR,
    RESULTS_DIR,
    PIPELINE_RESULTS,
    OPTIMIZED_RESULTS,
    BATCH_RESULTS,
    METRIC_RESULTS
]:
    d.mkdir(parents=True, exist_ok=True)
