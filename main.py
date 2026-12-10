"""One-command reproducible experiment pipeline for BB84 and E91 Under Attack.

Running ``python main.py`` executes the complete end-to-end pipeline using
settings and random seeds from ``config.yaml``:
1. Generate BB84 and E91 Qiskit Aer time-series datasets + applicability manifest.
2. Split complete streams reproducibly into train / validation / test sets.
3. Train ML detectors (Random Forest, Small LSTM) and calibrate all four detectors.
4. Evaluate all detectors on held-out test streams.
5. Save evaluation CSV tables to results/tables/ and regenerate all 7 figures in results/figures/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from src.dataset import generate_and_save_datasets
from src.evaluation import ProtocolEvaluationResult, run_stage6_evaluation


def run_pipeline(
    config_path: str | Path = "config.yaml",
) -> tuple[ProtocolEvaluationResult, ProtocolEvaluationResult]:
    """Execute the full QKD simulation, training, calibration, evaluation, and plotting pipeline."""
    t0 = time.perf_counter()
    print(f"[1/3] Generating BB84 and E91 Qiskit Aer datasets from {config_path} ...")
    bb84_df, e91_df, app_df, data_paths = generate_and_save_datasets(config_path=config_path)
    print(
        f"      Saved BB84 ({len(bb84_df)} rows) -> {data_paths.bb84_csv}, "
        f"E91 ({len(e91_df)} rows) -> {data_paths.e91_csv}, "
        f"manifest ({len(app_df)} rows) -> {data_paths.applicability_csv}"
    )

    print("[2/3] Splitting streams, training ML detectors, calibrating, and evaluating ...")
    bb84_res, e91_res = run_stage6_evaluation(config_path=config_path, save_outputs=True)

    print("[3/3] Saved evaluation CSV tables and regenerated all 7 figures.")
    print("\n=== BB84 Overall Test Summary ===")
    print(
        bb84_res.overall_df[
            [
                "detector",
                "val_calibrated_far",
                "false_alarm_rate",
                "stream_detection_probability",
                "session_detection_rate_mean",
                "detection_delay_censored_mean",
                "normal_operational_key_rate_mean",
                "attack_unflagged_key_rate_mean",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\n=== E91 Overall Test Summary ===")
    print(
        e91_res.overall_df[
            [
                "detector",
                "val_calibrated_far",
                "false_alarm_rate",
                "stream_detection_probability",
                "session_detection_rate_mean",
                "detection_delay_censored_mean",
                "normal_operational_key_rate_mean",
                "attack_unflagged_key_rate_mean",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    elapsed = time.perf_counter() - t0
    print(f"\nPipeline complete in {elapsed:.2f} s.")
    return bb84_res, e91_res


def main() -> None:
    """CLI entry point for single-command reproducible execution."""
    parser = argparse.ArgumentParser(
        description="Run the complete BB84 and E91 Under Attack QKD simulation and ML evaluation pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    args = parser.parse_args()
    run_pipeline(config_path=args.config)


if __name__ == "__main__":
    main()
