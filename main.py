"""Staged and one-command reproducible pipeline for BB84 and E91 Under Attack.

Supports independent execution stages and configurable dataset modes:
- Modes: ``development`` (10 streams/cond), ``reduced`` (40), ``full`` (100)
- Stages: ``all``, ``data``, ``train``, ``evaluate``, ``figures``

Configuration-aware SHA-256 caching ensures unchanged datasets, trained models,
and evaluation outputs are reused safely, while any parameter change triggers
clean regeneration.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

from src.dataset import generate_and_save_datasets
from src.evaluation import (
    ProtocolEvaluationResult,
    generate_all_figures,
    run_stage6_evaluation,
    run_train_stage,
    save_evaluation_tables,
)
from src.utils import load_config, resolve_dataset_mode_streams


def _print_overall_summary(res: ProtocolEvaluationResult) -> None:
    cols = [
        "detector",
        "val_calibrated_far",
        "false_alarm_rate",
        "stream_detection_probability",
        "session_detection_rate_mean",
        "detection_delay_censored_mean",
        "normal_operational_key_rate_mean",
        "attack_unflagged_key_rate_mean",
        "train_time_s",
        "predict_time_s",
    ]
    print(f"\n=== {res.protocol.upper()} Overall Test Summary ===")
    print(res.overall_df[cols].round(4).to_string(index=False))
    print(f"Calibration note: {res.overall_df['far_calibration_note'].iloc[0]}")


def run_pipeline(
    config_path: str | Path = "config.yaml",
    mode: str | None = None,
    stage: str = "all",
    force_regenerate: bool = False,
    parallel: bool | None = None,
) -> tuple[ProtocolEvaluationResult, ProtocolEvaluationResult] | dict[str, Any]:
    """Execute the requested pipeline stage(s) using config.yaml settings and seeds."""
    t_total = time.perf_counter()
    cfg = load_config(config_path)
    selected_mode, n_streams = resolve_dataset_mode_streams(cfg, mode=mode)
    n_sessions = int(cfg["dataset"]["sessions_per_stream"])
    paths_cfg = cfg["paths"]

    print(
        f"Mode: {selected_mode.upper()} ({n_streams} streams/condition x {n_sessions} sessions/stream) "
        f"| Stage: {stage}"
    )

    if stage == "data":
        t0 = time.perf_counter()
        bb84_df, e91_df, app_df, data_paths = generate_and_save_datasets(
            config_path=config_path,
            mode=selected_mode,
            force_regenerate=force_regenerate,
            parallel=parallel,
        )
        print(
            f"[data] Completed in {time.perf_counter() - t0:.2f} s | "
            f"BB84={len(bb84_df)} rows ({data_paths.bb84_csv}), "
            f"E91={len(e91_df)} rows ({data_paths.e91_csv}), "
            f"manifest={len(app_df)} rows ({data_paths.applicability_csv})"
        )
        return {"bb84_rows": len(bb84_df), "e91_rows": len(e91_df), "paths": data_paths}

    if stage == "train":
        t0 = time.perf_counter()
        generate_and_save_datasets(
            config_path=config_path,
            mode=selected_mode,
            force_regenerate=False,
            parallel=parallel,
        )
        bundles = run_train_stage(
            config_path=config_path,
            mode=selected_mode,
            force_retrain=force_regenerate,
        )
        print(
            f"[train] Completed in {time.perf_counter() - t0:.2f} s | "
            f"BB84 cache_hit={bundles['bb84']['cache_hit']}, "
            f"E91 cache_hit={bundles['e91']['cache_hit']}"
        )
        return bundles

    if stage == "evaluate":
        t0 = time.perf_counter()
        generate_and_save_datasets(
            config_path=config_path,
            mode=selected_mode,
            force_regenerate=False,
            parallel=parallel,
        )
        bb84_res, e91_res = run_stage6_evaluation(
            config_path=config_path,
            save_outputs=False,
            mode=selected_mode,
            force_retrain=False,
            force_reevaluate=force_regenerate,
        )
        save_evaluation_tables(bb84_res, e91_res, Path(paths_cfg["tables_dir"]))
        _print_overall_summary(bb84_res)
        _print_overall_summary(e91_res)
        print(f"\n[evaluate] Completed in {time.perf_counter() - t0:.2f} s.")
        return bb84_res, e91_res

    if stage == "figures":
        t0 = time.perf_counter()
        generate_and_save_datasets(
            config_path=config_path,
            mode=selected_mode,
            force_regenerate=False,
            parallel=parallel,
        )
        bb84_res, e91_res = run_stage6_evaluation(
            config_path=config_path,
            save_outputs=False,
            mode=selected_mode,
            force_retrain=False,
            force_reevaluate=False,
        )
        fig_paths = generate_all_figures(bb84_res, e91_res, Path(paths_cfg["figures_dir"]))
        print(
            f"[figures] Regenerated {len(fig_paths)} figures in {time.perf_counter() - t0:.2f} s "
            f"-> {paths_cfg['figures_dir']}"
        )
        return bb84_res, e91_res

    if stage == "all":
        t_data = time.perf_counter()
        bb84_df, e91_df, app_df, data_paths = generate_and_save_datasets(
            config_path=config_path,
            mode=selected_mode,
            force_regenerate=force_regenerate,
            parallel=parallel,
        )
        dt_data = time.perf_counter() - t_data
        print(
            f"[1/4] Dataset generation/load: {dt_data:.2f} s | "
            f"BB84={len(bb84_df)} rows, E91={len(e91_df)} rows ({data_paths.applicability_csv})"
        )

        t_train = time.perf_counter()
        run_train_stage(
            config_path=config_path,
            mode=selected_mode,
            force_retrain=force_regenerate,
        )
        dt_train = time.perf_counter() - t_train
        print(f"[2/4] Detector training & validation calibration: {dt_train:.2f} s")

        t_eval = time.perf_counter()
        bb84_res, e91_res = run_stage6_evaluation(
            config_path=config_path,
            save_outputs=False,
            mode=selected_mode,
            force_retrain=False,
            force_reevaluate=force_regenerate,
        )
        save_evaluation_tables(bb84_res, e91_res, Path(paths_cfg["tables_dir"]))
        dt_eval = time.perf_counter() - t_eval
        print(f"[3/4] Held-out test evaluation & CSV tables: {dt_eval:.2f} s")

        t_fig = time.perf_counter()
        fig_paths = generate_all_figures(bb84_res, e91_res, Path(paths_cfg["figures_dir"]))
        dt_fig = time.perf_counter() - t_fig
        print(f"[4/4] Figure regeneration ({len(fig_paths)} PNGs): {dt_fig:.2f} s")

        _print_overall_summary(bb84_res)
        _print_overall_summary(e91_res)
        print(f"\nComplete pipeline finished in {time.perf_counter() - t_total:.2f} s.")
        return bb84_res, e91_res

    raise ValueError(f"Unknown stage {stage!r}; expected one of ('all', 'data', 'train', 'evaluate', 'figures').")


def main() -> None:
    """CLI entry point supporting dataset modes, individual stages, and cache control."""
    parser = argparse.ArgumentParser(
        description="Run the BB84 and E91 Under Attack QKD simulation and ML evaluation pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("development", "reduced", "full"),
        default=None,
        help="Dataset size mode: development (10), reduced (40), or full (100) streams/condition.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=("all", "data", "train", "evaluate", "figures"),
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Bypass configuration-aware cache and force regeneration of selected stage(s).",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Disable multi-process Aer simulation and run dataset generation sequentially.",
    )
    args = parser.parse_args()
    parallel_override = False if args.sequential else None
    run_pipeline(
        config_path=args.config,
        mode=args.mode,
        stage=args.stage,
        force_regenerate=args.force_regenerate,
        parallel=parallel_override,
    )


if __name__ == "__main__":
    main()
