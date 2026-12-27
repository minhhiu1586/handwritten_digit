from pathlib import Path
from typing import Any


def compare_models(
    baseline_metrics_csv: Path,
    improved_metrics_csv: Path,
    output_dir: Path,
) -> dict[str, Any]:
    raise NotImplementedError("Chức năng so sánh mô hình chưa được cài đặt.")
