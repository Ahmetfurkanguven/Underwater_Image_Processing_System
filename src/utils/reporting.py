from pathlib import Path
import pandas as pd

from src.utils.config import METRIC_RESULTS


def save_metrics_csv(records, name="metrics_uieb"):
    """
    records: her satır bir dict
    """
    METRIC_RESULTS.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(records)
    out_path = METRIC_RESULTS / f"{name}.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[REPORT] Saved CSV → {out_path}")
    return out_path
