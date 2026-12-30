"""Run the complete fraud-risk analysis from one command.

Example:
    python run_all.py /path/to/creditcard.csv --output analysis_output

The input CSV is not copied or uploaded anywhere.
"""
import argparse
import json
from pathlib import Path

from real_data_risk import evaluate, read_data
from risk_dashboard import build_report
from calibration import run as calibrate
from error_audit import audit
from time_stability import run as time_stability
from sensitivity import evaluate as sensitivity_evaluate
import pandas as pd


def run_all(csv, output, bootstraps=400):
    csv = Path(csv)
    output = Path(output)
    if not csv.is_file():
        raise FileNotFoundError(f"Input file not found: {csv}")
    if output.resolve() == csv.resolve():
        raise ValueError("Output folder cannot be the input CSV")
    output.mkdir(parents=True, exist_ok=True)

    # Read once for the baseline and data quality checks.
    data = read_data(csv)
    base = output / "baseline"
    evaluate(data, base)
    build_report(base)

    # The following scripts use the same original CSV and chronological split.
    calibrate(csv, output / "calibration")
    audit(csv, output / "errors", bootstraps=bootstraps)
    time_stability(csv, output / "time")

    original, original_bins = sensitivity_evaluate(data, "original")
    clean = data.drop_duplicates().reset_index(drop=True)
    dedup, dedup_bins = sensitivity_evaluate(clean, "deduplicated")
    sensitivity_folder = output / "sensitivity"
    sensitivity_folder.mkdir(parents=True, exist_ok=True)
    (sensitivity_folder / "sensitivity_metrics.json").write_text(
        json.dumps({
            "original": original,
            "deduplicated": dedup,
            "duplicate_rows_removed": len(data) - len(clean)
        }, indent=2) + "\n"
    )
    pd.concat([original_bins, dedup_bins], ignore_index=True).to_csv(
        sensitivity_folder / "calibration_deciles.csv", index=False
    )

    base_metrics = json.loads((base / "metrics.json").read_text())
    calibrated = json.loads((output / "calibration/calibration_comparison.json").read_text())
    errors = json.loads((output / "errors/error_audit.json").read_text())
    windows = pd.read_csv(output / "time/time_windows.csv")

    # Stop rather than silently publishing inconsistent outputs.
    assert base_metrics["test_rows"] == errors["test_rows"] == calibrated[0]["test_rows"]
    assert base_metrics["test_fraud"] == errors["test_fraud"] == calibrated[0]["fraud"]
    assert int(windows.transactions.sum()) == base_metrics["test_rows"]
    assert int(windows.fraud.sum()) == base_metrics["test_fraud"]
    assert errors["true_positives"] + errors["false_positives"] == errors["alerts"]

    manifest = {
        "source": csv.name,
        "source_rows": len(data),
        "source_fraud": int(data.Class.sum()),
        "data_type": "user-provided CSV; results depend on the supplied data",
        "outputs": {
            "baseline_metrics": "baseline/metrics.json",
            "review_policies": "baseline/review_capacity.csv",
            "hypothetical_costs": "baseline/hypothetical_cost_scenario.csv",
            "dashboard": "baseline/risk_dashboard.html",
            "calibration": "calibration/calibration_comparison.json",
            "errors": "errors/error_audit.json",
            "amount_bands": "errors/amount_band_audit.csv",
            "time_windows": "time/time_windows.csv",
            "deduplication": "sensitivity/sensitivity_metrics.json",
            "calibration_deciles": "sensitivity/calibration_deciles.csv"
        },
        "notes": [
            "All results are retrospective and require out-of-time validation.",
            "The cost scenarios are hypothetical, not measured financial savings.",
            "Bootstrap intervals assume independent test transactions.",
            "Synthetic fixtures are only for software testing."
        ]
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"All analysis outputs saved to {output.resolve()}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, help="Original ULB / Worldline creditcard.csv")
    parser.add_argument("--output", type=Path, default=Path("analysis_output"))
    parser.add_argument("--bootstraps", type=int, default=400)
    args = parser.parse_args()
    if args.bootstraps < 10:
        parser.error("--bootstraps must be at least 10")
    run_all(args.csv, args.output, bootstraps=args.bootstraps)
