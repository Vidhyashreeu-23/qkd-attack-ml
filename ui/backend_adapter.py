"""Safe, isolated adapter connecting the Streamlit frontend to the existing QKD backend.

Design principles:
- Strictly read-only access to ``data/``, ``results/``, and ``config.yaml``.
- Never modifies or duplicates quantum circuit, attack, dataset, or ML detector logic.
- All UI-triggered simulation outputs are routed to ``ui_outputs/``.
- Enforces single-execution locking to prevent concurrent pipeline runs.
- Gracefully handles missing, empty, or schema-incompatible files.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import pickle
import threading
import time
from typing import Any
import yaml

import numpy as np
import pandas as pd

from main import run_pipeline
from src.attacks import (
    ALL_CONDITIONS,
    BB84_CONDITIONS,
    CONDITION_NORMAL,
    E91_BIAS_EXCLUSION_REASON,
    E91_CONDITIONS,
    get_condition_applicability,
    is_condition_applicable,
    run_bb84_with_condition,
    run_e91_with_condition,
)
from src.dataset import (
    BB84_DETECTOR_FEATURES,
    DIAGNOSTIC_COLUMNS,
    E91_DETECTOR_FEATURES,
    LABEL_AND_ID_COLUMNS,
)
from src.detectors import (
    FORBIDDEN_DETECTOR_COLUMNS,
    PRIMARY_ML_FEATURES,
    PRIMARY_QBER_FEATURE,
    StreamSplit,
    validate_detector_feature_columns,
)
from src.evaluation import ProtocolEvaluationResult, evaluate_fitted_protocol
from src.utils import VALID_DATASET_MODES, load_config, read_json_if_exists, resolve_dataset_mode_streams, write_json


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
UI_OUTPUTS_DIR = PROJECT_ROOT / "ui_outputs"
UI_CONFIG_PATH = UI_OUTPUTS_DIR / "ui_config.yaml"
UI_RUN_META_PATH = UI_OUTPUTS_DIR / "last_run_meta.json"
UI_PROBES_DIR = UI_OUTPUTS_DIR / "probes"
PIPELINE_LOCK_PATH = UI_OUTPUTS_DIR / ".pipeline.lock"

_IN_PROCESS_PIPELINE_LOCK = threading.Lock()

DETECTOR_DISPLAY_NAMES: dict[str, str] = {
    "fixed_threshold": "Fixed Threshold",
    "cusum": "CUSUM",
    "random_forest": "Random Forest",
    "lstm": "Small LSTM",
}

CONDITION_DISPLAY_NAMES: dict[str, str] = {
    "normal": "Normal (Baseline Noise)",
    "full_intercept_resend": "Attack 1: Full Intercept-Resend (100%)",
    "partial_intercept_resend": "Attack 2: Partial Intercept-Resend (20%)",
    "strong_depolarizing": "Attack 3: Strong Depolarizing (p=0.10)",
    "basis_biased_intercept_resend": "Attack 4: Basis-Biased Intercept-Resend (BB84 Only)",
}

EXPECTED_FIGURES: tuple[tuple[str, str, str], ...] = (
    (
        "qber_timeseries.png",
        "QBER Time Series",
        "Mean ± 1 SD test-stream QBER trajectories across conditions with attack onset at session 20.",
    ),
    (
        "detector_response_example.png",
        "Detector Response Example",
        "Session-level QBER and binary alarm tracks across all four detectors on a test partial-attack stream.",
    ),
    (
        "cusum_statistic_over_time.png",
        "CUSUM Statistic Over Time",
        "One-sided upper CUSUM statistic S_t averaged across test streams against calibrated threshold h.",
    ),
    (
        "detection_delay_comparison.png",
        "Detection Delay Comparison",
        "Censored post-onset detection delay (missed streams censored at 30 sessions) across conditions.",
    ),
    (
        "false_alarm_rate_comparison.png",
        "False-Alarm Rate Comparison",
        "Validation calibrated FAR vs held-out normal test session FAR against the 1% target.",
    ),
    (
        "detection_probability_comparison.png",
        "Detection Probability Comparison",
        "Stream-level detection probability and post-onset session detection rate across attack conditions.",
    ),
    (
        "operational_key_rate_comparison.png",
        "Operational Key-Rate Comparison",
        "Detector-gated normal throughput vs post-onset unflagged key rate and static protocol rule.",
    ),
)

REQUIRED_OVERALL_COLS: frozenset[str] = frozenset(
    {
        "protocol",
        "detector",
        "false_alarm_rate",
        "stream_detection_probability",
        "detection_delay_censored_mean",
        "num_missed_streams",
        "normal_operational_key_rate_mean",
        "attack_unflagged_key_rate_mean",
    }
)

REQUIRED_BY_COND_COLS: frozenset[str] = frozenset(
    {
        "protocol",
        "detector",
        "stream_condition",
        "stream_detection_probability",
        "detection_delay_censored_mean",
    }
)

REQUIRED_DATASET_COLS: frozenset[str] = frozenset(
    {
        "protocol",
        "stream_condition",
        "session_condition",
        "stream_id",
        "session_idx",
        "attack_active",
        "attack_onset",
        "qber",
    }
)


@dataclass(frozen=True)
class SourcePaths:
    """Resolved filesystem paths for either original project outputs or UI-isolated outputs."""

    source: str
    label: str
    bb84_csv: Path
    e91_csv: Path
    applicability_csv: Path
    tables_dir: Path
    figures_dir: Path
    cache_dir: Path
    config_path: Path


@dataclass
class SafeLoadResult:
    """Standardized safe loader container with error/availability metadata."""

    ok: bool
    data: Any = None
    error: str | None = None
    path: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _resolve_project_path(raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def load_project_config(config_path: Path = DEFAULT_CONFIG_PATH) -> SafeLoadResult:
    """Safely load config.yaml without altering it."""
    try:
        if not config_path.exists():
            return SafeLoadResult(ok=False, error=f"Configuration file not found: {config_path}", path=config_path)
        cfg = load_config(config_path)
        if not isinstance(cfg, dict):
            return SafeLoadResult(ok=False, error="Configuration YAML did not parse to a dictionary.", path=config_path)
        return SafeLoadResult(ok=True, data=cfg, path=config_path)
    except Exception as exc:
        return SafeLoadResult(ok=False, error=f"Failed to load configuration: {exc}", path=config_path)


def get_source_paths(source: str = "original") -> SourcePaths:
    """Return read-only paths for 'original' baseline outputs or 'ui_outputs' isolated runs."""
    if source == "ui_outputs":
        data_dir = UI_OUTPUTS_DIR / "data"
        results_dir = UI_OUTPUTS_DIR / "results"
        cfg_path = UI_CONFIG_PATH if UI_CONFIG_PATH.exists() else DEFAULT_CONFIG_PATH
        return SourcePaths(
            source="ui_outputs",
            label="UI Isolated Outputs (ui_outputs/)",
            bb84_csv=data_dir / "bb84_dataset.csv",
            e91_csv=data_dir / "e91_dataset.csv",
            applicability_csv=data_dir / "dataset_applicability.csv",
            tables_dir=results_dir / "tables",
            figures_dir=results_dir / "figures",
            cache_dir=results_dir / "cache",
            config_path=cfg_path,
        )

    cfg_res = load_project_config()
    if cfg_res.ok:
        cfg = cfg_res.data
        ds_cfg = cfg.get("dataset", {})
        paths_cfg = cfg.get("paths", {})
        exec_cfg = cfg.get("execution", {})
        return SourcePaths(
            source="original",
            label="Original Project Outputs (data/ & results/)",
            bb84_csv=_resolve_project_path(ds_cfg.get("bb84_csv", "data/bb84_dataset.csv")),
            e91_csv=_resolve_project_path(ds_cfg.get("e91_csv", "data/e91_dataset.csv")),
            applicability_csv=_resolve_project_path(ds_cfg.get("applicability_csv", "data/dataset_applicability.csv")),
            tables_dir=_resolve_project_path(paths_cfg.get("tables_dir", "results/tables")),
            figures_dir=_resolve_project_path(paths_cfg.get("figures_dir", "results/figures")),
            cache_dir=_resolve_project_path(exec_cfg.get("cache_dir", "results/cache")),
            config_path=DEFAULT_CONFIG_PATH,
        )

    return SourcePaths(
        source="original",
        label="Original Project Outputs (data/ & results/)",
        bb84_csv=PROJECT_ROOT / "data" / "bb84_dataset.csv",
        e91_csv=PROJECT_ROOT / "data" / "e91_dataset.csv",
        applicability_csv=PROJECT_ROOT / "data" / "dataset_applicability.csv",
        tables_dir=PROJECT_ROOT / "results" / "tables",
        figures_dir=PROJECT_ROOT / "results" / "figures",
        cache_dir=PROJECT_ROOT / "results" / "cache",
        config_path=DEFAULT_CONFIG_PATH,
    )


def ui_outputs_exist() -> bool:
    """Return True if any UI-generated data, tables, figures, or cache files exist."""
    paths = get_source_paths("ui_outputs")
    checks = [
        paths.bb84_csv,
        paths.e91_csv,
        paths.tables_dir / "bb84_overall_metrics.csv",
        paths.tables_dir / "e91_overall_metrics.csv",
        paths.cache_dir / "evaluation_cache.pkl",
    ]
    return any(p.exists() for p in checks)


def safe_read_csv(
    csv_path: Path,
    required_columns: frozenset[str] | None = None,
) -> SafeLoadResult:
    """Safely read a CSV file, handling missing, empty, or schema-incompatible files."""
    if not csv_path.exists():
        return SafeLoadResult(ok=False, error=f"File not found: {csv_path.name}", path=csv_path)
    if csv_path.stat().st_size == 0:
        return SafeLoadResult(ok=False, error=f"CSV file is empty: {csv_path.name}", path=csv_path)
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return SafeLoadResult(ok=False, error=f"CSV file contains no rows or headers: {csv_path.name}", path=csv_path)
    except Exception as exc:
        return SafeLoadResult(ok=False, error=f"Failed to parse {csv_path.name}: {exc}", path=csv_path)

    if len(df) == 0:
        return SafeLoadResult(ok=False, error=f"CSV file has headers but zero rows: {csv_path.name}", path=csv_path)

    if required_columns is not None:
        missing = sorted(required_columns - set(df.columns))
        if missing:
            return SafeLoadResult(
                ok=False,
                error=f"Incompatible CSV schema in {csv_path.name}; missing columns: {', '.join(missing)}",
                path=csv_path,
            )

    return SafeLoadResult(
        ok=True,
        data=df,
        path=csv_path,
        meta={"rows": int(len(df)), "cols": int(len(df.columns)), "size_bytes": int(csv_path.stat().st_size)},
    )


def load_applicability_manifest(source: str = "original") -> SafeLoadResult:
    """Load dataset_applicability.csv safely."""
    paths = get_source_paths(source)
    return safe_read_csv(
        paths.applicability_csv,
        required_columns=frozenset({"protocol", "condition", "applicable", "reason"}),
    )


def load_metrics_tables(source: str = "original") -> dict[str, SafeLoadResult]:
    """Load the four evaluation CSV tables safely with schema verification."""
    paths = get_source_paths(source)
    return {
        "bb84_overall": safe_read_csv(paths.tables_dir / "bb84_overall_metrics.csv", REQUIRED_OVERALL_COLS),
        "bb84_by_condition": safe_read_csv(paths.tables_dir / "bb84_by_condition_metrics.csv", REQUIRED_BY_COND_COLS),
        "e91_overall": safe_read_csv(paths.tables_dir / "e91_overall_metrics.csv", REQUIRED_OVERALL_COLS),
        "e91_by_condition": safe_read_csv(paths.tables_dir / "e91_by_condition_metrics.csv", REQUIRED_BY_COND_COLS),
    }


def load_dataset_dataframe(protocol: str, source: str = "original") -> SafeLoadResult:
    """Read-only load of BB84 or E91 dataset CSV plus metadata sidecar if present."""
    paths = get_source_paths(source)
    proto = protocol.lower()
    if proto == "bb84":
        csv_path = paths.bb84_csv
    elif proto == "e91":
        csv_path = paths.e91_csv
    else:
        return SafeLoadResult(ok=False, error=f"Unsupported protocol {protocol!r}.")

    res = safe_read_csv(csv_path, REQUIRED_DATASET_COLS)
    meta_sidecar = read_json_if_exists(csv_path.with_suffix(".meta.json")) or {}
    if res.ok:
        df: pd.DataFrame = res.data
        res.meta.update(
            {
                "num_streams": int(df["stream_id"].nunique()),
                "sessions_per_stream": (
                    int(df.groupby("stream_id")["session_idx"].count().median())
                    if len(df) > 0
                    else 0
                ),
                "conditions": sorted(df["stream_condition"].unique().tolist()),
                "sidecar": meta_sidecar,
            }
        )
    return res


def list_figures(source: str = "original") -> list[dict[str, Any]]:
    """Inspect expected evaluation PNG figures without modifying them."""
    paths = get_source_paths(source)
    items: list[dict[str, Any]] = []
    for filename, title, description in EXPECTED_FIGURES:
        fpath = paths.figures_dir / filename
        exists = fpath.exists() and fpath.is_file() and fpath.stat().st_size > 0
        items.append(
            {
                "filename": filename,
                "title": title,
                "description": description,
                "path": fpath,
                "exists": exists,
                "size_kb": round(fpath.stat().st_size / 1024.0, 1) if exists else 0.0,
            }
        )
    return items


def inspect_project_inventory(source: str = "original") -> dict[str, Any]:
    """Collect availability and summary metadata for Overview KPI and status cards."""
    paths = get_source_paths(source)
    cfg_res = load_project_config(paths.config_path)
    tables = load_metrics_tables(source)
    figures = list_figures(source)
    app_res = load_applicability_manifest(source)

    bb84_meta = read_json_if_exists(paths.bb84_csv.with_suffix(".meta.json"))
    e91_meta = read_json_if_exists(paths.e91_csv.with_suffix(".meta.json"))
    bb84_det_meta = read_json_if_exists(paths.cache_dir / "bb84_detectors.meta.json")
    e91_det_meta = read_json_if_exists(paths.cache_dir / "e91_detectors.meta.json")
    eval_meta = read_json_if_exists(paths.cache_dir / "evaluation_cache.meta.json")

    return {
        "source": source,
        "source_label": paths.label,
        "config_ok": cfg_res.ok,
        "config": cfg_res.data if cfg_res.ok else None,
        "bb84_dataset_exists": paths.bb84_csv.exists() and paths.bb84_csv.stat().st_size > 0,
        "e91_dataset_exists": paths.e91_csv.exists() and paths.e91_csv.stat().st_size > 0,
        "bb84_meta": bb84_meta,
        "e91_meta": e91_meta,
        "applicability_ok": app_res.ok,
        "applicability_df": app_res.data if app_res.ok else None,
        "tables": tables,
        "figures": figures,
        "figures_available": sum(1 for f in figures if f["exists"]),
        "figures_total": len(figures),
        "bb84_detectors_cached": (paths.cache_dir / "bb84_detectors.pkl").exists(),
        "e91_detectors_cached": (paths.cache_dir / "e91_detectors.pkl").exists(),
        "bb84_det_meta": bb84_det_meta,
        "e91_det_meta": e91_det_meta,
        "eval_cache_exists": (paths.cache_dir / "evaluation_cache.pkl").exists(),
        "eval_meta": eval_meta,
        "ui_last_run": read_json_if_exists(UI_RUN_META_PATH),
    }


def _reconstruct_protocol_eval_from_detector_cache(
    protocol: str,
    paths: SourcePaths,
    cfg: dict[str, Any],
) -> ProtocolEvaluationResult | None:
    """Fallback: if evaluation_cache.pkl is absent but detector cache + dataset exist,
    evaluate ONLY the saved held-out test_streams without retraining or touching disk."""
    proto = protocol.lower()
    pkl_path = paths.cache_dir / f"{proto}_detectors.pkl"
    csv_path = paths.bb84_csv if proto == "bb84" else paths.e91_csv
    if not pkl_path.exists() or not csv_path.exists():
        return None
    try:
        with pkl_path.open("rb") as f:
            bundle = pickle.load(f)
        df = pd.read_csv(csv_path)
        train_ids = set(bundle["train_streams"])
        val_ids = set(bundle["val_streams"])
        test_ids = set(bundle["test_streams"])
        if not test_ids.issubset(set(df["stream_id"].unique())):
            return None
        split = StreamSplit(
            train_df=df[df["stream_id"].isin(train_ids)].sort_values(["stream_id", "session_idx"]).reset_index(drop=True),
            val_df=df[df["stream_id"].isin(val_ids)].sort_values(["stream_id", "session_idx"]).reset_index(drop=True),
            test_df=df[df["stream_id"].isin(test_ids)].sort_values(["stream_id", "session_idx"]).reset_index(drop=True),
            train_streams=tuple(bundle["train_streams"]),
            val_streams=tuple(bundle["val_streams"]),
            test_streams=tuple(bundle["test_streams"]),
        )
        target_far = float(cfg.get("detectors", {}).get("target_far", 0.01))
        return evaluate_fitted_protocol(
            protocol=proto,
            split=split,
            detectors=bundle["detectors"],
            val_calibrated_far=bundle["val_calibrated_far"],
            target_far=target_far,
        )
    except Exception:
        return None


def load_evaluation_predictions(source: str = "original") -> SafeLoadResult:
    """Safely load genuine held-out test predictions & fitted detector metadata.

    Priority:
    1. Read-only load of ``evaluation_cache.pkl`` if valid.
    2. Read-only fallback from ``{protocol}_detectors.pkl`` + saved dataset CSVs
       evaluated strictly on the saved ``test_streams``.
    3. Otherwise return ``ok=False`` (never fabricates predictions).
    """
    paths = get_source_paths(source)
    eval_pkl = paths.cache_dir / "evaluation_cache.pkl"

    if eval_pkl.exists() and eval_pkl.stat().st_size > 0:
        try:
            with eval_pkl.open("rb") as f:
                payload = pickle.load(f)
            bb84_res = payload.get("bb84_res")
            e91_res = payload.get("e91_res")
            if (
                isinstance(bb84_res, ProtocolEvaluationResult)
                and isinstance(e91_res, ProtocolEvaluationResult)
                and hasattr(bb84_res, "test_predictions_df")
                and hasattr(e91_res, "test_predictions_df")
            ):
                return SafeLoadResult(
                    ok=True,
                    data={"bb84": bb84_res, "e91": e91_res},
                    path=eval_pkl,
                    meta={"origin": "evaluation_cache.pkl", "eval_hash": payload.get("eval_hash", "")},
                )
        except Exception as exc:
            return SafeLoadResult(
                ok=False,
                error=f"Unable to read cached evaluation bundle ({eval_pkl.name}): {exc}",
                path=eval_pkl,
            )

    cfg_res = load_project_config(paths.config_path)
    cfg = cfg_res.data if cfg_res.ok else {}
    bb84_res = _reconstruct_protocol_eval_from_detector_cache("bb84", paths, cfg)
    e91_res = _reconstruct_protocol_eval_from_detector_cache("e91", paths, cfg)
    if bb84_res is not None and e91_res is not None:
        return SafeLoadResult(
            ok=True,
            data={"bb84": bb84_res, "e91": e91_res},
            path=paths.cache_dir,
            meta={"origin": "detector_cache_test_eval"},
        )

    return SafeLoadResult(
        ok=False,
        error=(
            "Individual per-session predictions are not persisted as CSVs by the project, and no valid "
            f"evaluation/detector cache was found in {paths.cache_dir}."
        ),
        path=paths.cache_dir,
    )


def get_detector_calibration_summary(det_name: str, detector: Any) -> dict[str, Any]:
    """Extract non-leaking calibration & model metadata from a fitted detector object."""
    info: dict[str, Any] = {
        "detector": det_name,
        "display_name": DETECTOR_DISPLAY_NAMES.get(det_name, det_name),
        "target_far": getattr(detector, "target_far", None),
        "train_time_s": getattr(detector, "last_train_time_s", None),
        "predict_time_s": getattr(detector, "last_predict_time_s", None),
    }
    if det_name == "fixed_threshold":
        info["features"] = [getattr(detector, "feature_col", PRIMARY_QBER_FEATURE)]
        info["threshold_label"] = "QBER Threshold"
        info["threshold_value"] = getattr(detector, "threshold", None)
    elif det_name == "cusum":
        info["features"] = [getattr(detector, "feature_col", PRIMARY_QBER_FEATURE)]
        info["threshold_label"] = "CUSUM Threshold h"
        info["threshold_value"] = getattr(detector, "threshold_h", None)
        info["reference_k"] = getattr(detector, "reference_k", None)
        info["baseline_mean"] = getattr(detector, "baseline_mean", None)
        info["baseline_std"] = getattr(detector, "baseline_std", None)
    elif det_name == "random_forest":
        info["features"] = list(getattr(detector, "feature_columns", PRIMARY_ML_FEATURES))
        info["threshold_label"] = "Probability Threshold"
        info["threshold_value"] = getattr(detector, "prob_threshold", None)
        info["best_params"] = getattr(detector, "best_params", {})
        info["window"] = getattr(detector, "window", None)
        info["n_estimators"] = getattr(detector, "n_estimators", None)
    elif det_name == "lstm":
        info["features"] = list(getattr(detector, "feature_columns", PRIMARY_ML_FEATURES))
        info["threshold_label"] = "Probability Threshold"
        info["threshold_value"] = getattr(detector, "prob_threshold", None)
        info["hidden_size"] = getattr(detector, "hidden_size", None)
        info["epochs_trained"] = getattr(detector, "epochs_trained", None)
        info["best_val_loss"] = getattr(detector, "best_val_loss", None)
    return info


def compute_binary_confusion_summary(
    pred_df: pd.DataFrame,
    detector_key: str,
) -> dict[str, Any]:
    """Compute genuine binary confusion metrics on held-out test rows (attack_active vs alarm)."""
    alarm_col = f"alarm_{detector_key}"
    if alarm_col not in pred_df.columns or "attack_active" not in pred_df.columns:
        return {"available": False}
    y_true = pred_df["attack_active"].to_numpy(dtype=int)
    y_pred = pred_df[alarm_col].to_numpy(dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "available": True,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
    }


def run_leakage_audit(eval_bundle: dict[str, ProtocolEvaluationResult] | None = None) -> dict[str, Any]:
    """Verify zero label/diagnostic/CHSH leakage in primary detector features and splits."""
    checks: list[dict[str, Any]] = []

    try:
        validate_detector_feature_columns(PRIMARY_ML_FEATURES, allow_chsh=False)
        checks.append(
            {
                "check": "Primary ML feature whitelist",
                "passed": True,
                "detail": f"Features {list(PRIMARY_ML_FEATURES)} exclude all labels, IDs, diagnostics, and CHSH.",
            }
        )
    except Exception as exc:
        checks.append({"check": "Primary ML feature whitelist", "passed": False, "detail": str(exc)})

    overlap = sorted(FORBIDDEN_DETECTOR_COLUMNS.intersection(PRIMARY_ML_FEATURES))
    checks.append(
        {
            "check": "Forbidden column separation",
            "passed": len(overlap) == 0,
            "detail": (
                f"0 forbidden columns in detector inputs ({len(LABEL_AND_ID_COLUMNS)} label/ID + "
                f"{len(DIAGNOSTIC_COLUMNS)} diagnostic + 3 protocol-rule columns excluded)."
                if not overlap
                else f"Overlap found: {overlap}"
            ),
        }
    )

    if eval_bundle:
        for proto, res in eval_bundle.items():
            split = res.split
            tr, va, te = set(split.train_streams), set(split.val_streams), set(split.test_streams)
            disjoint = tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
            checks.append(
                {
                    "check": f"{proto.upper()} stream split disjointness",
                    "passed": disjoint,
                    "detail": f"train={len(tr)}, val={len(va)}, test={len(te)} streams (0 stream overlap).",
                }
            )
            det_ok = True
            bad_cols: list[str] = []
            for det_name, det in res.detectors.items():
                cols = (
                    list(det.feature_columns)
                    if hasattr(det, "feature_columns")
                    else [getattr(det, "feature_col", PRIMARY_QBER_FEATURE)]
                )
                try:
                    validate_detector_feature_columns(cols, allow_chsh=False)
                except Exception:
                    det_ok = False
                    bad_cols.append(f"{det_name}: {cols}")
            checks.append(
                {
                    "check": f"{proto.upper()} fitted detector inputs",
                    "passed": det_ok,
                    "detail": (
                        "All 4 fitted detectors verified free of labels, diagnostics, and CHSH."
                        if det_ok
                        else f"Violations: {bad_cols}"
                    ),
                }
            )

    return {"all_passed": all(c["passed"] for c in checks), "checks": checks}


def _acquire_pipeline_lock(stage: str) -> tuple[bool, str | None]:
    """Acquire both in-process and file-based locks to block concurrent pipeline runs."""
    if not _IN_PROCESS_PIPELINE_LOCK.acquire(blocking=False):
        return False, "Another simulation pipeline run is already executing in this process."

    UI_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(PIPELINE_LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "pid": os.getpid(),
                    "stage": stage,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                },
                f,
            )
        return True, None
    except FileExistsError:
        _IN_PROCESS_PIPELINE_LOCK.release()
        existing = read_json_if_exists(PIPELINE_LOCK_PATH) or {}
        return (
            False,
            f"Pipeline lock active ({PIPELINE_LOCK_PATH.name}, started={existing.get('started_at', 'unknown')}, "
            f"pid={existing.get('pid', 'unknown')}). Wait for it to finish or clear stale lock if crashed.",
        )
    except Exception as exc:
        _IN_PROCESS_PIPELINE_LOCK.release()
        return False, f"Could not acquire pipeline lock: {exc}"


def _release_pipeline_lock() -> None:
    try:
        if PIPELINE_LOCK_PATH.exists():
            PIPELINE_LOCK_PATH.unlink()
    finally:
        if _IN_PROCESS_PIPELINE_LOCK.locked():
            _IN_PROCESS_PIPELINE_LOCK.release()


def clear_stale_pipeline_lock() -> bool:
    """Explicit user action to remove a stale lock file left by an interrupted process."""
    if _IN_PROCESS_PIPELINE_LOCK.locked():
        return False
    if PIPELINE_LOCK_PATH.exists():
        PIPELINE_LOCK_PATH.unlink()
        return True
    return False


def is_pipeline_locked() -> bool:
    """Return True if a pipeline run lock currently exists."""
    return _IN_PROCESS_PIPELINE_LOCK.locked() or PIPELINE_LOCK_PATH.exists()


def build_isolated_ui_config(
    mode: str = "development",
    seed: int | None = None,
    num_signals: int | None = None,
    baseline_depolarizing_prob: float | None = None,
    strong_depolarizing_prob: float | None = None,
    partial_intercept_prob: float | None = None,
    basis_biased_z_prob: float | None = None,
    target_far: float | None = None,
    parallel: bool | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Create ``ui_outputs/ui_config.yaml`` copying config.yaml and isolating all output paths."""
    cfg = load_config(DEFAULT_CONFIG_PATH)

    selected_mode, _ = resolve_dataset_mode_streams(cfg, mode=mode)
    cfg["dataset"]["mode"] = selected_mode

    if seed is not None:
        cfg["project"]["seed"] = int(seed)
        cfg["detectors"]["ml"]["random_state"] = int(seed)
    if num_signals is not None:
        cfg["simulation"]["num_qubits_per_session"] = int(num_signals)
        cfg["protocols"]["bb84"]["num_pulses"] = int(num_signals)
        cfg["protocols"]["e91"]["num_pairs"] = int(num_signals)
    if baseline_depolarizing_prob is not None:
        cfg["channel"]["depolarizing_prob"] = float(baseline_depolarizing_prob)
        cfg["channel"]["baseline_depolarizing_prob"] = float(baseline_depolarizing_prob)
    if strong_depolarizing_prob is not None:
        cfg["channel"]["strong_depolarizing_prob"] = float(strong_depolarizing_prob)
    if partial_intercept_prob is not None:
        cfg["attacks"]["partial_intercept_prob"] = float(partial_intercept_prob)
    if basis_biased_z_prob is not None:
        cfg["attacks"]["basis_biased_z_prob"] = float(basis_biased_z_prob)
        cfg["attacks"]["basis_biased_x_prob"] = round(1.0 - float(basis_biased_z_prob), 6)
    if target_far is not None:
        cfg["detectors"]["target_far"] = float(target_far)
    if parallel is not None:
        cfg["execution"]["parallel"] = bool(parallel)

    data_dir = UI_OUTPUTS_DIR / "data"
    results_dir = UI_OUTPUTS_DIR / "results"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    cache_dir = results_dir / "cache"

    for d in (UI_OUTPUTS_DIR, data_dir, tables_dir, figures_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg["dataset"]["bb84_csv"] = str(data_dir / "bb84_dataset.csv")
    cfg["dataset"]["e91_csv"] = str(data_dir / "e91_dataset.csv")
    cfg["dataset"]["applicability_csv"] = str(data_dir / "dataset_applicability.csv")
    cfg["paths"]["data_dir"] = str(data_dir)
    cfg["paths"]["tables_dir"] = str(tables_dir)
    cfg["paths"]["figures_dir"] = str(figures_dir)
    cfg["execution"]["cache_dir"] = str(cache_dir)

    with UI_CONFIG_PATH.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    return UI_CONFIG_PATH, cfg


def run_isolated_pipeline(
    mode: str = "development",
    stage: str = "all",
    force_regenerate: bool = False,
    parallel: bool | None = None,
    seed: int | None = None,
    num_signals: int | None = None,
    baseline_depolarizing_prob: float | None = None,
    strong_depolarizing_prob: float | None = None,
    partial_intercept_prob: float | None = None,
    basis_biased_z_prob: float | None = None,
    target_far: float | None = None,
) -> dict[str, Any]:
    """Execute ``main.run_pipeline`` safely into ``ui_outputs/`` under an exclusive lock."""
    if mode not in VALID_DATASET_MODES:
        return {"ok": False, "error": f"Invalid mode {mode!r}; expected one of {VALID_DATASET_MODES}."}
    if stage not in ("all", "data", "train", "evaluate", "figures"):
        return {"ok": False, "error": f"Invalid stage {stage!r}."}

    acquired, lock_err = _acquire_pipeline_lock(stage)
    if not acquired:
        return {"ok": False, "error": lock_err}

    t0 = time.perf_counter()
    log_buf = io.StringIO()
    try:
        ui_cfg_path, resolved_cfg = build_isolated_ui_config(
            mode=mode,
            seed=seed,
            num_signals=num_signals,
            baseline_depolarizing_prob=baseline_depolarizing_prob,
            strong_depolarizing_prob=strong_depolarizing_prob,
            partial_intercept_prob=partial_intercept_prob,
            basis_biased_z_prob=basis_biased_z_prob,
            target_far=target_far,
            parallel=parallel,
        )
        with redirect_stdout(log_buf), redirect_stderr(log_buf):
            result = run_pipeline(
                config_path=ui_cfg_path,
                mode=mode,
                stage=stage,
                force_regenerate=force_regenerate,
                parallel=parallel,
            )
        elapsed_s = round(time.perf_counter() - t0, 2)
        run_meta = {
            "ok": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "stage": stage,
            "force_regenerate": force_regenerate,
            "parallel": resolved_cfg["execution"]["parallel"],
            "elapsed_s": elapsed_s,
            "seed": resolved_cfg["project"]["seed"],
            "num_signals": resolved_cfg["protocols"]["bb84"]["num_pulses"],
            "target_far": resolved_cfg["detectors"]["target_far"],
            "output_dir": str(UI_OUTPUTS_DIR),
        }
        write_json(UI_RUN_META_PATH, run_meta)
        return {
            "ok": True,
            "elapsed_s": elapsed_s,
            "logs": log_buf.getvalue(),
            "run_meta": run_meta,
            "result_type": type(result).__name__,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "logs": log_buf.getvalue(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        _release_pipeline_lock()


def run_single_session_probe(
    protocol: str,
    condition: str,
    detector_key: str = "fixed_threshold",
    source_for_detector: str = "original",
    num_signals: int | None = None,
    baseline_depolarizing_prob: float | None = None,
    strong_depolarizing_prob: float | None = None,
    partial_intercept_prob: float | None = None,
    basis_biased_z_prob: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one real Qiskit Aer session via ``src/attacks.py`` for the chosen protocol/condition.

    Explicitly enforces ``is_condition_applicable`` (e.g. blocks E91 + basis_biased_intercept_resend)
    and optionally scores the single session using an existing cached detector (read-only).
    """
    proto = protocol.lower()
    if proto not in ("bb84", "e91"):
        return {"ok": False, "error": f"Unknown protocol {protocol!r}; expected 'bb84' or 'e91'."}

    if not is_condition_applicable(proto, condition):
        return {
            "ok": False,
            "not_applicable": True,
            "error": E91_BIAS_EXCLUSION_REASON,
            "applicability": get_condition_applicability(proto, condition),
        }

    cfg_res = load_project_config()
    if not cfg_res.ok:
        return {"ok": False, "error": cfg_res.error}
    cfg = cfg_res.data

    chan_cfg = cfg["channel"]
    atk_cfg = cfg["attacks"]
    b_depol = float(
        baseline_depolarizing_prob if baseline_depolarizing_prob is not None else chan_cfg["baseline_depolarizing_prob"]
    )
    s_depol = float(
        strong_depolarizing_prob if strong_depolarizing_prob is not None else chan_cfg["strong_depolarizing_prob"]
    )
    p_int = float(partial_intercept_prob if partial_intercept_prob is not None else atk_cfg["partial_intercept_prob"])
    z_prob = float(basis_biased_z_prob if basis_biased_z_prob is not None else atk_cfg["basis_biased_z_prob"])

    t0 = time.perf_counter()
    try:
        if proto == "bb84":
            bb84_cfg = cfg["protocols"]["bb84"]
            n_sig = int(num_signals if num_signals is not None else bb84_cfg["num_pulses"])
            res = run_bb84_with_condition(
                condition=condition,
                num_pulses=n_sig,
                qber_sample_fraction=float(bb84_cfg["qber_sample_fraction"]),
                qber_abort_threshold=float(bb84_cfg["qber_abort_threshold"]),
                baseline_depolarizing_prob=b_depol,
                strong_depolarizing_prob=s_depol,
                partial_intercept_prob=p_int,
                basis_biased_z_prob=z_prob,
                seed=int(seed),
            )
            stats_dict = res.stats.to_feature_dict()
            session_row = {
                "protocol": "bb84",
                "stream_condition": condition,
                "session_condition": condition,
                "stream_id": f"ui_probe__bb84__{condition}",
                "session_idx": 0,
                "num_pulses": res.stats.num_pulses,
                "num_sifted_bits": res.stats.num_sifted_bits,
                "num_sampled_bits": res.stats.num_sampled_bits,
                "num_operational_bits": res.stats.num_operational_bits,
                "qber": res.stats.qber,
                "sifted_key_rate": res.stats.sifted_key_rate,
                "raw_key_rate": res.stats.raw_key_rate,
                "operational_key_rate": res.stats.operational_key_rate,
                "sampled_z_qber": res.attack_diagnostics.sampled_z_qber,
                "sampled_x_qber": res.attack_diagnostics.sampled_x_qber,
            }
        else:
            e91_cfg = cfg["protocols"]["e91"]
            n_sig = int(num_signals if num_signals is not None else e91_cfg["num_pairs"])
            res = run_e91_with_condition(
                condition=condition,
                num_pairs=n_sig,
                qber_sample_fraction=float(e91_cfg["qber_sample_fraction"]),
                chsh_threshold=float(e91_cfg["chsh_threshold"]),
                baseline_depolarizing_prob=b_depol,
                strong_depolarizing_prob=s_depol,
                partial_intercept_prob=p_int,
                seed=int(seed),
            )
            stats_dict = res.stats.to_feature_dict()
            session_row = {
                "protocol": "e91",
                "stream_condition": condition,
                "session_condition": condition,
                "stream_id": f"ui_probe__e91__{condition}",
                "session_idx": 0,
                "num_pairs": res.stats.num_pairs,
                "num_sifted_bits": res.stats.num_sifted_bits,
                "num_sampled_bits": res.stats.num_sampled_bits,
                "num_operational_bits": res.stats.num_operational_bits,
                "num_chsh_pairs": res.stats.num_chsh_pairs,
                "qber": res.stats.qber,
                "chsh_s": res.stats.chsh_s,
                "sifted_key_rate": res.stats.sifted_key_rate,
                "raw_key_rate": res.stats.raw_key_rate,
                "operational_key_rate": res.stats.operational_key_rate,
            }

        detector_eval: dict[str, Any] = {"available": False, "reason": "No cached trained detector loaded."}
        paths = get_source_paths(source_for_detector)
        det_pkl = paths.cache_dir / f"{proto}_detectors.pkl"
        if det_pkl.exists():
            try:
                with det_pkl.open("rb") as f:
                    bundle = pickle.load(f)
                detectors = bundle.get("detectors", {})
                if detector_key in detectors:
                    det = detectors[detector_key]
                    # Pass strictly detector-safe observable columns (never labels or diag_*)
                    safe_cols = ["stream_id", "session_idx"] + list(PRIMARY_ML_FEATURES)
                    probe_df = pd.DataFrame([{k: session_row[k] for k in safe_cols}])
                    score = float(det.predict_scores(probe_df)[0])
                    alarm = int(det.alarms_from_scores(np.array([score]))[0])
                    detector_eval = {
                        "available": True,
                        "detector": detector_key,
                        "detector_display": DETECTOR_DISPLAY_NAMES.get(detector_key, detector_key),
                        "score": score,
                        "alarm": alarm,
                        "predicted_label": "Attack Detected" if alarm == 1 else "Normal",
                        "actual_label": "Normal" if condition == CONDITION_NORMAL else f"Attack ({condition})",
                        "note": (
                            "Single-session probe (session_idx=0). Note: CUSUM, Random Forest, and LSTM "
                            "are calibrated on 50-session streams; single-session evaluation has no prior history."
                        ),
                    }
            except Exception as exc:
                detector_eval = {"available": False, "reason": f"Could not load cached detector: {exc}"}

        elapsed_s = round(time.perf_counter() - t0, 3)
        probe_record = {
            "ok": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": proto,
            "condition": condition,
            "elapsed_s": elapsed_s,
            "stats": stats_dict,
            "diagnostics": {
                "is_attack": bool(res.attack_diagnostics.is_attack),
                "depolarizing_prob": float(res.attack_diagnostics.depolarizing_prob),
                "intercept_prob": float(res.attack_diagnostics.intercept_prob),
                "num_intercepted": int(res.attack_diagnostics.num_intercepted),
                "full_sifted_qber": float(res.protocol_diagnostics.full_sifted_qber),
                "operational_key_error_rate": float(res.protocol_diagnostics.operational_key_error_rate),
                "sampled_z_qber": res.attack_diagnostics.sampled_z_qber,
                "sampled_x_qber": res.attack_diagnostics.sampled_x_qber,
            },
            "detector_eval": detector_eval,
        }
        UI_PROBES_DIR.mkdir(parents=True, exist_ok=True)
        write_json(UI_PROBES_DIR / "last_probe.json", probe_record)
        return probe_record
    except Exception as exc:
        return {"ok": False, "error": f"Single-session Aer simulation failed: {exc}"}
