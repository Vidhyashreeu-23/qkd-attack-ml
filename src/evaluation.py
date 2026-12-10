"""Evaluation module comparing all four QKD attack detectors on held-out test streams.

Supports independent staged execution and config-aware caching:
- train_and_calibrate_protocol(): stream splitting, ML training, normal-val calibration.
- evaluate_fitted_protocol(): test-set evaluation (delay, FAR, detection prob, key rate).
- generate_all_figures(): regenerates the 7 required Matplotlib figures.
- run_stage6_evaluation(): end-to-end training + evaluation + figure export.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.attacks import CONDITION_NORMAL
from src.dataset import compute_dataset_cache_hash
from src.detectors import (
    CUSUMDetector,
    FixedThresholdDetector,
    LSTMDetector,
    RandomForestDetector,
    StreamSplit,
    compute_model_cache_hash,
    load_cached_detectors,
    save_cached_detectors,
    split_streams,
)
from src.utils import compute_config_hash, load_config, read_json_if_exists, resolve_dataset_mode_streams, write_json


@dataclass
class ProtocolEvaluationResult:
    """Container for one protocol's fitted detectors, test predictions, and metric tables."""

    protocol: str
    split: StreamSplit
    detectors: dict[str, Any]
    overall_df: pd.DataFrame
    by_condition_df: pd.DataFrame
    test_predictions_df: pd.DataFrame


def build_far_calibration_note(num_val_streams: int, num_val_sessions: int) -> str:
    """Return transparent statistical resolution note for 1% FAR calibration."""
    if num_val_sessions < 1000:
        return (
            f"Reduced calibration sample ({num_val_streams} streams / {num_val_sessions} sessions): "
            f"session FAR step={1.0/max(1, num_val_sessions):.4f}, stream FAR step={1.0/max(1, num_val_streams):.3f}; "
            "1% FAR is statistically noisy and stream-level 1% FAR cannot be established."
        )
    return (
        f"Calibrated over {num_val_streams} normal validation streams ({num_val_sessions} sessions; "
        f"session resolution={1.0/num_val_sessions:.4f}, stream resolution={1.0/num_val_streams:.3f})."
    )


def evaluate_normal_streams(
    normal_df: pd.DataFrame,
    alarms: np.ndarray,
) -> dict[str, float | int]:
    """Compute false-alarm and operational key-rate metrics on normal test streams."""
    if len(normal_df) == 0:
        raise ValueError("normal_df cannot be empty.")

    work = normal_df[["stream_id", "session_idx", "raw_key_rate", "operational_key_rate"]].copy()
    work["alarm"] = alarms.astype(np.int8)
    work["gated_key_rate"] = np.where(work["alarm"] == 0, work["raw_key_rate"], 0.0)

    per_stream = work.groupby("stream_id", sort=True).agg(
        stream_far=("alarm", "mean"),
        stream_any_alarm=("alarm", lambda s: float(np.any(s > 0))),
        stream_gated_key_rate=("gated_key_rate", "mean"),
        stream_protocol_key_rate=("operational_key_rate", "mean"),
    )

    return {
        "num_normal_streams": int(len(per_stream)),
        "num_normal_sessions": int(len(work)),
        "false_alarm_rate": float(work["alarm"].mean()),
        "false_alarm_rate_stream_std": (
            float(per_stream["stream_far"].std(ddof=1)) if len(per_stream) > 1 else 0.0
        ),
        "stream_false_alarm_rate": float(per_stream["stream_any_alarm"].mean()),
        "normal_operational_key_rate_mean": float(per_stream["stream_gated_key_rate"].mean()),
        "normal_operational_key_rate_std": (
            float(per_stream["stream_gated_key_rate"].std(ddof=1)) if len(per_stream) > 1 else 0.0
        ),
        "protocol_normal_key_rate_mean": float(per_stream["stream_protocol_key_rate"].mean()),
    }


def evaluate_attack_streams(
    attack_df: pd.DataFrame,
    alarms: np.ndarray,
    default_onset: int = 20,
) -> dict[str, float | int]:
    """Compute detection probability, detection delay, and key-rate metrics on attacked streams.

    Vectorized across uniform-length streams with identical onset; falls back to
    per-stream loop for irregular stream lengths or mixed onset values.
    """
    if len(attack_df) == 0:
        raise ValueError("attack_df cannot be empty.")

    work = attack_df[
        ["stream_id", "session_idx", "attack_onset", "raw_key_rate", "operational_key_rate"]
    ].copy()
    work["alarm"] = alarms.astype(np.int8)
    work["gated_key_rate"] = np.where(work["alarm"] == 0, work["raw_key_rate"], 0.0)

    counts = work.groupby("stream_id", sort=False)["session_idx"].count()
    unique_lengths = counts.unique()
    unique_onsets = work["attack_onset"].unique()

    if len(unique_lengths) == 1 and len(unique_onsets) == 1:
        seq_len = int(unique_lengths[0])
        n_streams = len(counts)
        onset_val = int(unique_onsets[0])
        onset = onset_val if onset_val >= 0 else default_onset
        ordered = work.sort_values(["stream_id", "session_idx"])
        sess_grid = ordered["session_idx"].to_numpy().reshape(n_streams, seq_len)[0]
        pre_mask = sess_grid < onset
        post_mask = sess_grid >= onset
        post_horizon = int(np.sum(post_mask))

        alarm_mat = ordered["alarm"].to_numpy(dtype=np.int8).reshape(n_streams, seq_len)
        gated_mat = ordered["gated_key_rate"].to_numpy(dtype=float).reshape(n_streams, seq_len)
        proto_mat = ordered["operational_key_rate"].to_numpy(dtype=float).reshape(n_streams, seq_len)

        pre_fars = np.mean(alarm_mat[:, pre_mask], axis=1) if np.any(pre_mask) else np.zeros(n_streams)
        post_alarms = alarm_mat[:, post_mask]
        post_recalls = np.mean(post_alarms, axis=1) if post_horizon > 0 else np.zeros(n_streams)
        post_gated_rates = (
            np.mean(gated_mat[:, post_mask], axis=1) if post_horizon > 0 else np.zeros(n_streams)
        )
        post_protocol_rates = (
            np.mean(proto_mat[:, post_mask], axis=1) if post_horizon > 0 else np.zeros(n_streams)
        )

        any_detected = np.any(post_alarms == 1, axis=1)
        first_post_idx = np.argmax(post_alarms == 1, axis=1)
        detected_delays = first_post_idx[any_detected].astype(float)
        censored_delays = np.where(any_detected, first_post_idx.astype(float), float(post_horizon))

        num_detected = int(np.sum(any_detected))
        num_missed = n_streams - num_detected

        return {
            "num_attack_streams": int(n_streams),
            "num_detected_streams": num_detected,
            "num_missed_streams": int(num_missed),
            "missed_detection_rate": float(num_missed / n_streams),
            "stream_detection_probability": float(num_detected / n_streams),
            "session_detection_rate_mean": float(np.mean(post_recalls)),
            "session_detection_rate_std": (
                float(np.std(post_recalls, ddof=1)) if n_streams > 1 else 0.0
            ),
            "pre_onset_far_mean": float(np.mean(pre_fars)),
            "pre_onset_far_std": float(np.std(pre_fars, ddof=1)) if n_streams > 1 else 0.0,
            "detection_delay_detected_mean": (
                float(np.mean(detected_delays)) if num_detected > 0 else float("nan")
            ),
            "detection_delay_detected_std": (
                float(np.std(detected_delays, ddof=1))
                if num_detected > 1
                else (0.0 if num_detected == 1 else float("nan"))
            ),
            "detection_delay_censored_mean": float(np.mean(censored_delays)),
            "detection_delay_censored_std": (
                float(np.std(censored_delays, ddof=1)) if n_streams > 1 else 0.0
            ),
            "attack_unflagged_key_rate_mean": float(np.mean(post_gated_rates)),
            "attack_unflagged_key_rate_std": (
                float(np.std(post_gated_rates, ddof=1)) if n_streams > 1 else 0.0
            ),
            "protocol_attack_key_rate_mean": float(np.mean(post_protocol_rates)),
        }

    detected_delays_list: list[float] = []
    censored_delays_list: list[float] = []
    detected_flags: list[float] = []
    post_recalls_list: list[float] = []
    pre_fars_list: list[float] = []
    post_gated_list: list[float] = []
    post_proto_list: list[float] = []

    for _, group in work.groupby("stream_id", sort=True):
        ordered = group.sort_values("session_idx")
        onset_val = int(ordered["attack_onset"].iloc[0])
        onset = onset_val if onset_val >= 0 else default_onset

        pre = ordered[ordered["session_idx"] < onset]
        post = ordered[ordered["session_idx"] >= onset]
        post_horizon = len(post)

        pre_fars_list.append(float(pre["alarm"].mean()) if len(pre) > 0 else 0.0)
        post_recalls_list.append(float(post["alarm"].mean()) if post_horizon > 0 else 0.0)
        post_gated_list.append(float(post["gated_key_rate"].mean()) if post_horizon > 0 else 0.0)
        post_proto_list.append(float(post["operational_key_rate"].mean()) if post_horizon > 0 else 0.0)

        alarmed_post = post[post["alarm"] == 1]
        if len(alarmed_post) > 0:
            delay = float(int(alarmed_post["session_idx"].iloc[0]) - onset)
            detected_delays_list.append(delay)
            censored_delays_list.append(delay)
            detected_flags.append(1.0)
        else:
            censored_delays_list.append(float(post_horizon))
            detected_flags.append(0.0)

    num_streams = len(detected_flags)
    num_detected = len(detected_delays_list)
    num_missed = num_streams - num_detected

    return {
        "num_attack_streams": int(num_streams),
        "num_detected_streams": int(num_detected),
        "num_missed_streams": int(num_missed),
        "missed_detection_rate": float(num_missed / num_streams),
        "stream_detection_probability": float(num_detected / num_streams),
        "session_detection_rate_mean": float(np.mean(post_recalls_list)),
        "session_detection_rate_std": (
            float(np.std(post_recalls_list, ddof=1)) if num_streams > 1 else 0.0
        ),
        "pre_onset_far_mean": float(np.mean(pre_fars_list)),
        "pre_onset_far_std": float(np.std(pre_fars_list, ddof=1)) if num_streams > 1 else 0.0,
        "detection_delay_detected_mean": (
            float(np.mean(detected_delays_list)) if num_detected > 0 else float("nan")
        ),
        "detection_delay_detected_std": (
            float(np.std(detected_delays_list, ddof=1))
            if num_detected > 1
            else (0.0 if num_detected == 1 else float("nan"))
        ),
        "detection_delay_censored_mean": float(np.mean(censored_delays_list)),
        "detection_delay_censored_std": (
            float(np.std(censored_delays_list, ddof=1)) if num_streams > 1 else 0.0
        ),
        "attack_unflagged_key_rate_mean": float(np.mean(post_gated_list)),
        "attack_unflagged_key_rate_std": (
            float(np.std(post_gated_list, ddof=1)) if num_streams > 1 else 0.0
        ),
        "protocol_attack_key_rate_mean": float(np.mean(post_proto_list)),
    }


def train_and_calibrate_detectors(
    split: StreamSplit,
    target_far: float = 0.01,
    cusum_sigma_multiplier: float = 1.0,
    rf_window: int = 5,
    rf_n_estimators: int = 120,
    lstm_hidden_size: int = 24,
    lstm_num_layers: int = 1,
    lstm_epochs: int = 40,
    lstm_patience: int = 8,
    lstm_min_delta: float = 1e-4,
    lstm_learning_rate: float = 3e-3,
    lstm_batch_size: int = 32,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Train ML detectors on train/val and calibrate all four detectors on normal val streams."""
    detectors = {
        "fixed_threshold": FixedThresholdDetector(target_far=target_far).fit(split.val_df),
        "cusum": CUSUMDetector(
            target_far=target_far,
            sigma_multiplier=cusum_sigma_multiplier,
        ).fit(split.val_df),
        "random_forest": RandomForestDetector(
            window=rf_window,
            n_estimators=rf_n_estimators,
            target_far=target_far,
            random_state=seed,
        ).fit(split.train_df, split.val_df),
        "lstm": LSTMDetector(
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            epochs=lstm_epochs,
            patience=lstm_patience,
            min_delta=lstm_min_delta,
            learning_rate=lstm_learning_rate,
            batch_size=lstm_batch_size,
            target_far=target_far,
            random_state=seed,
        ).fit(split.train_df, split.val_df),
    }

    normal_val = split.val_df[split.val_df["stream_condition"] == CONDITION_NORMAL]
    val_calibrated_far = {
        det_name: float(np.mean(det.predict(normal_val))) for det_name, det in detectors.items()
    }
    return detectors, val_calibrated_far


def evaluate_fitted_protocol(
    protocol: str,
    split: StreamSplit,
    detectors: dict[str, Any],
    val_calibrated_far: dict[str, float],
    target_far: float = 0.01,
) -> ProtocolEvaluationResult:
    """Evaluate fitted detectors exclusively on held-out test streams."""
    proto = protocol.lower()
    normal_val = split.val_df[split.val_df["stream_condition"] == CONDITION_NORMAL]
    num_val_streams = int(normal_val["stream_id"].nunique())
    num_val_sessions = int(len(normal_val))
    cal_note = build_far_calibration_note(num_val_streams, num_val_sessions)

    test_df = split.test_df.copy()
    normal_test_mask = (test_df["stream_condition"] == CONDITION_NORMAL).to_numpy()
    attack_test_mask = (test_df["is_attack_stream"] == 1).to_numpy()

    overall_rows: list[dict[str, Any]] = []
    by_cond_rows: list[dict[str, Any]] = []

    for det_name, det in detectors.items():
        val_far = float(val_calibrated_far[det_name])
        test_scores = det.predict_scores(test_df)
        test_alarms = det.alarms_from_scores(test_scores)
        test_df[f"score_{det_name}"] = test_scores
        test_df[f"alarm_{det_name}"] = test_alarms

        norm_metrics = evaluate_normal_streams(
            test_df.iloc[normal_test_mask],
            test_alarms[normal_test_mask],
        )
        atk_metrics = evaluate_attack_streams(
            test_df.iloc[attack_test_mask],
            test_alarms[attack_test_mask],
        )

        overall_rows.append(
            {
                "protocol": proto,
                "detector": det_name,
                "target_far": target_far,
                "val_calibrated_far": val_far,
                "num_normal_val_streams": num_val_streams,
                "num_normal_val_sessions": num_val_sessions,
                "train_time_s": float(getattr(det, "last_train_time_s", 0.0)),
                "predict_time_s": float(getattr(det, "last_predict_time_s", 0.0)),
                "far_calibration_note": cal_note,
                **norm_metrics,
                **atk_metrics,
            }
        )

        for cond, cond_group in test_df.groupby("stream_condition", sort=True):
            cond_pos = test_df.index.get_indexer(cond_group.index)
            cond_alarms = test_alarms[cond_pos]
            if cond == CONDITION_NORMAL:
                m = evaluate_normal_streams(cond_group, cond_alarms)
                by_cond_rows.append(
                    {
                        "protocol": proto,
                        "detector": det_name,
                        "stream_condition": cond,
                        "val_calibrated_far": val_far,
                        **m,
                    }
                )
            else:
                m = evaluate_attack_streams(cond_group, cond_alarms)
                by_cond_rows.append(
                    {
                        "protocol": proto,
                        "detector": det_name,
                        "stream_condition": cond,
                        "val_calibrated_far": val_far,
                        "false_alarm_rate": norm_metrics["false_alarm_rate"],
                        **m,
                    }
                )

    return ProtocolEvaluationResult(
        protocol=proto,
        split=split,
        detectors=detectors,
        overall_df=pd.DataFrame(overall_rows),
        by_condition_df=pd.DataFrame(by_cond_rows),
        test_predictions_df=test_df,
    )


def evaluate_protocol_detectors(
    df: pd.DataFrame,
    protocol: str,
    target_far: float = 0.01,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    cusum_sigma_multiplier: float = 1.0,
    rf_window: int = 5,
    rf_n_estimators: int = 120,
    lstm_hidden_size: int = 24,
    lstm_num_layers: int = 1,
    lstm_epochs: int = 40,
    lstm_patience: int = 8,
    lstm_min_delta: float = 1e-4,
    lstm_learning_rate: float = 3e-3,
    lstm_batch_size: int = 32,
    seed: int = 42,
) -> ProtocolEvaluationResult:
    """Fit all four detectors on train/val streams and evaluate on held-out test streams."""
    split = split_streams(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    detectors, val_calibrated_far = train_and_calibrate_detectors(
        split=split,
        target_far=target_far,
        cusum_sigma_multiplier=cusum_sigma_multiplier,
        rf_window=rf_window,
        rf_n_estimators=rf_n_estimators,
        lstm_hidden_size=lstm_hidden_size,
        lstm_num_layers=lstm_num_layers,
        lstm_epochs=lstm_epochs,
        lstm_patience=lstm_patience,
        lstm_min_delta=lstm_min_delta,
        lstm_learning_rate=lstm_learning_rate,
        lstm_batch_size=lstm_batch_size,
        seed=seed,
    )
    return evaluate_fitted_protocol(
        protocol=protocol,
        split=split,
        detectors=detectors,
        val_calibrated_far=val_calibrated_far,
        target_far=target_far,
    )


def _plot_qber_timeseries(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    output_path: Path,
) -> None:
    """Figure 1: QBER time series showing normal vs attacked behaviour across sessions."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    cond_styles = {
        "normal": ("#1f77b4", "-", "Normal (p=0.02)"),
        "partial_intercept_resend": ("#ff7f0e", "-", "Attack 2: Partial Intercept-Resend (20%)"),
        "strong_depolarizing": ("#2ca02c", "--", "Attack 3: Strong Depolarizing (p=0.10)"),
        "full_intercept_resend": ("#d62728", "-", "Attack 1: Full Intercept-Resend"),
        "basis_biased_intercept_resend": ("#9467bd", ":", "Attack 4: Basis-Biased (BB84 only)"),
    }

    for ax, res in zip(axes, (bb84_res, e91_res)):
        df = res.test_predictions_df
        for cond, group in df.groupby("stream_condition", sort=True):
            color, ls, label = cond_styles.get(cond, ("gray", "-", cond))
            stats_by_t = group.groupby("session_idx")["qber"].agg(["mean", "std"]).sort_index()
            t = stats_by_t.index.to_numpy()
            mean = stats_by_t["mean"].to_numpy()
            std = stats_by_t["std"].fillna(0.0).to_numpy()
            ax.plot(t, mean, color=color, linestyle=ls, linewidth=1.8, label=label)
            ax.fill_between(
                t, np.clip(mean - std, 0.0, 1.0), np.clip(mean + std, 0.0, 1.0), color=color, alpha=0.12
            )

        ax.axvline(20, color="black", linestyle="--", linewidth=1.2, label="Attack onset (session 20)")
        ax.set_title(f"{res.protocol.upper()} Test-Stream QBER Time Series (Mean ± 1 SD)")
        ax.set_ylabel("Estimated QBER")
        ax.set_ylim(-0.01, 0.35)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", ncol=2, fontsize=8)

    axes[-1].set_xlabel("Session Index")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_detector_response_example(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    output_path: Path,
) -> None:
    """Figure 2: Example detector response (QBER and alarms) over sessions on a test stream."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    det_meta = [
        ("fixed_threshold", "Fixed Threshold", "o", -0.010, "#1f77b4"),
        ("cusum", "CUSUM", "s", -0.016, "#ff7f0e"),
        ("random_forest", "Random Forest", "^", -0.022, "#2ca02c"),
        ("lstm", "Small LSTM", "D", -0.028, "#9467bd"),
    ]

    for ax, res in zip(axes, (bb84_res, e91_res)):
        pred_df = res.test_predictions_df
        sub = pred_df[pred_df["stream_condition"] == "partial_intercept_resend"]
        first_sid = sorted(sub["stream_id"].unique())[0]
        stream = sub[sub["stream_id"] == first_sid].sort_values("session_idx")

        ax.plot(stream["session_idx"], stream["qber"], color="black", linewidth=1.6, label="Observed QBER")
        ax.axvline(20, color="crimson", linestyle="--", linewidth=1.2, label="Attack onset (t=20)")

        for det_name, label, marker, y_off, color in det_meta:
            alarmed = stream[stream[f"alarm_{det_name}"] == 1]
            if len(alarmed) > 0:
                ax.scatter(
                    alarmed["session_idx"],
                    np.full(len(alarmed), y_off),
                    marker=marker,
                    color=color,
                    s=28,
                    label=f"{label} alarm",
                )

        ax.set_title(
            f"{res.protocol.upper()} Example Detector Response — Partial Intercept-Resend ({first_sid})"
        )
        ax.set_ylabel("QBER / Alarm Track")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", ncol=3, fontsize=8)

    axes[-1].set_xlabel("Session Index")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_cusum_statistic_over_time(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    output_path: Path,
) -> None:
    """Figure 3: One-sided CUSUM statistic S_t over sessions for normal vs attacked streams."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    cond_styles = {
        "normal": ("#1f77b4", "-", "Normal"),
        "partial_intercept_resend": ("#ff7f0e", "-", "Partial Intercept-Resend (20%)"),
        "strong_depolarizing": ("#2ca02c", "--", "Strong Depolarizing (p=0.10)"),
        "full_intercept_resend": ("#d62728", "-", "Full Intercept-Resend"),
        "basis_biased_intercept_resend": ("#9467bd", ":", "Basis-Biased (BB84 only)"),
    }

    for ax, res in zip(axes, (bb84_res, e91_res)):
        df = res.test_predictions_df
        cusum_det = res.detectors["cusum"]
        for cond, group in df.groupby("stream_condition", sort=True):
            color, ls, label = cond_styles.get(cond, ("gray", "-", cond))
            mean_s = group.groupby("session_idx")["score_cusum"].mean().sort_index()
            ax.plot(mean_s.index, mean_s.values, color=color, linestyle=ls, linewidth=1.8, label=label)

        if cusum_det.threshold_h is not None:
            ax.axhline(
                cusum_det.threshold_h,
                color="black",
                linestyle=":",
                linewidth=1.3,
                label=f"Calibrated threshold h={cusum_det.threshold_h:.4f}",
            )
        ax.axvline(20, color="crimson", linestyle="--", linewidth=1.2, label="Attack onset (t=20)")
        ax.set_title(f"{res.protocol.upper()} Mean CUSUM Statistic Over Sessions")
        ax.set_ylabel("CUSUM Statistic $S_t$")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", ncol=2, fontsize=8)

    axes[-1].set_xlabel("Session Index")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_detection_delay_comparison(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    output_path: Path,
) -> None:
    """Figure 4: Detector comparison by censored detection delay across conditions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    detectors = ["fixed_threshold", "cusum", "random_forest", "lstm"]
    det_labels = ["Fixed Threshold", "CUSUM", "Random Forest", "Small LSTM"]
    width = 0.19

    for ax, res in zip(axes, (bb84_res, e91_res)):
        atk = res.by_condition_df[res.by_condition_df["stream_condition"] != CONDITION_NORMAL]
        conditions = sorted(atk["stream_condition"].unique())
        x = np.arange(len(conditions))
        for idx, (det, label) in enumerate(zip(detectors, det_labels)):
            sub = atk[atk["detector"] == det].set_index("stream_condition").reindex(conditions)
            ax.bar(
                x + (idx - 1.5) * width,
                sub["detection_delay_censored_mean"],
                width,
                yerr=sub["detection_delay_censored_std"],
                capsize=2,
                label=label,
            )
        ax.set_title(f"{res.protocol.upper()} Detection Delay (Missed = 30)")
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", "\n") for c in conditions], fontsize=8)
        ax.set_ylabel("Detection Delay (sessions)")
        ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_false_alarm_rate_comparison(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    output_path: Path,
) -> None:
    """Figure 5: Calibrated validation FAR vs normal test session FAR against 1% target."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    detectors = ["fixed_threshold", "cusum", "random_forest", "lstm"]
    det_labels = ["Fixed\nThreshold", "CUSUM", "Random\nForest", "Small\nLSTM"]
    x = np.arange(len(detectors))
    width = 0.34

    for ax, res in zip(axes, (bb84_res, e91_res)):
        overall = res.overall_df.set_index("detector").reindex(detectors)
        ax.bar(x - width / 2, overall["val_calibrated_far"], width, label="Validation Calibrated FAR")
        ax.bar(x + width / 2, overall["false_alarm_rate"], width, label="Test Session FAR")
        ax.axhline(0.01, color="crimson", linestyle="--", linewidth=1.2, label="1% Target FAR")
        ax.set_title(f"{res.protocol.upper()} False-Alarm Rate Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(det_labels, fontsize=9)
        ax.set_ylabel("Session False-Alarm Rate")
        ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_detection_probability_comparison(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    output_path: Path,
) -> None:
    """Figure 6: Post-onset session detection rate and stream detection probability comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    detectors = ["fixed_threshold", "cusum", "random_forest", "lstm"]
    det_labels = ["Fixed Threshold", "CUSUM", "Random Forest", "Small LSTM"]
    width = 0.19

    for col_idx, res in enumerate((bb84_res, e91_res)):
        atk = res.by_condition_df[res.by_condition_df["stream_condition"] != CONDITION_NORMAL]
        conditions = sorted(atk["stream_condition"].unique())
        x = np.arange(len(conditions))

        for row_idx, (metric_col, title_suffix) in enumerate(
            [
                ("stream_detection_probability", "Stream Detection Probability"),
                ("session_detection_rate_mean", "Post-Onset Session Detection Rate"),
            ]
        ):
            ax = axes[row_idx, col_idx]
            for idx, (det, label) in enumerate(zip(detectors, det_labels)):
                sub = atk[atk["detector"] == det].set_index("stream_condition").reindex(conditions)
                yerr = (
                    sub["session_detection_rate_std"]
                    if metric_col == "session_detection_rate_mean"
                    else None
                )
                ax.bar(
                    x + (idx - 1.5) * width, sub[metric_col], width, yerr=yerr, capsize=2, label=label
                )
            ax.set_title(f"{res.protocol.upper()} — {title_suffix}")
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("_", "\n") for c in conditions], fontsize=8)
            ax.set_ylim(0.0, 1.08)
            if col_idx == 0:
                ax.set_ylabel("Probability / Rate")
            ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_operational_key_rate_comparison(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    output_path: Path,
) -> None:
    """Figure 7: Operational key-rate comparison (normal throughput vs unflagged attack leakage)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    detectors = ["fixed_threshold", "cusum", "random_forest", "lstm"]
    det_labels = ["Fixed\nThreshold", "CUSUM", "Random\nForest", "Small\nLSTM"]
    x = np.arange(len(detectors))
    width = 0.27

    for ax, res in zip(axes, (bb84_res, e91_res)):
        overall = res.overall_df.set_index("detector").reindex(detectors)
        ax.bar(
            x - width,
            overall["normal_operational_key_rate_mean"],
            width,
            yerr=overall["normal_operational_key_rate_std"],
            capsize=2,
            label="Normal Detector-Gated Key Rate (higher better)",
        )
        ax.bar(
            x,
            overall["attack_unflagged_key_rate_mean"],
            width,
            yerr=overall["attack_unflagged_key_rate_std"],
            capsize=2,
            label="Post-Onset Unflagged Key Rate (lower safer)",
        )
        ax.bar(
            x + width,
            overall["protocol_attack_key_rate_mean"],
            width,
            label="Static Protocol Rule Attack Key Rate",
        )
        ax.set_title(f"{res.protocol.upper()} Operational Key-Rate Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(det_labels, fontsize=9)
        ax.set_ylabel("Key Rate (bits / signal)")
        ax.grid(axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_all_figures(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    figures_dir: Path,
) -> list[Path]:
    """Generate all seven required Stage 7 evaluation figures into ``figures_dir``."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        figures_dir / "qber_timeseries.png",
        figures_dir / "detector_response_example.png",
        figures_dir / "cusum_statistic_over_time.png",
        figures_dir / "detection_delay_comparison.png",
        figures_dir / "false_alarm_rate_comparison.png",
        figures_dir / "detection_probability_comparison.png",
        figures_dir / "operational_key_rate_comparison.png",
    ]
    _plot_qber_timeseries(bb84_res, e91_res, paths[0])
    _plot_detector_response_example(bb84_res, e91_res, paths[1])
    _plot_cusum_statistic_over_time(bb84_res, e91_res, paths[2])
    _plot_detection_delay_comparison(bb84_res, e91_res, paths[3])
    _plot_false_alarm_rate_comparison(bb84_res, e91_res, paths[4])
    _plot_detection_probability_comparison(bb84_res, e91_res, paths[5])
    _plot_operational_key_rate_comparison(bb84_res, e91_res, paths[6])
    return paths


def save_evaluation_tables(
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
    tables_dir: Path,
) -> None:
    """Persist BB84 and E91 overall and per-condition metric CSVs."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    bb84_res.overall_df.to_csv(tables_dir / "bb84_overall_metrics.csv", index=False)
    bb84_res.by_condition_df.to_csv(tables_dir / "bb84_by_condition_metrics.csv", index=False)
    e91_res.overall_df.to_csv(tables_dir / "e91_overall_metrics.csv", index=False)
    e91_res.by_condition_df.to_csv(tables_dir / "e91_by_condition_metrics.csv", index=False)


def _save_eval_cache(
    cache_dir: Path,
    eval_hash: str,
    bb84_res: ProtocolEvaluationResult,
    e91_res: ProtocolEvaluationResult,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = cache_dir / "evaluation_cache.pkl"
    meta_path = cache_dir / "evaluation_cache.meta.json"
    with pkl_path.open("wb") as f:
        pickle.dump({"eval_hash": eval_hash, "bb84_res": bb84_res, "e91_res": e91_res}, f)
    write_json(meta_path, {"eval_hash": eval_hash})


def _load_eval_cache(
    cache_dir: Path,
    expected_hash: str,
) -> tuple[ProtocolEvaluationResult, ProtocolEvaluationResult] | None:
    pkl_path = cache_dir / "evaluation_cache.pkl"
    meta_path = cache_dir / "evaluation_cache.meta.json"
    if not pkl_path.exists():
        return None
    meta = read_json_if_exists(meta_path)
    if meta is None or meta.get("eval_hash") != expected_hash:
        return None
    try:
        with pkl_path.open("rb") as f:
            payload = pickle.load(f)
        if payload.get("eval_hash") != expected_hash:
            return None
        return payload["bb84_res"], payload["e91_res"]
    except Exception:
        return None


def run_train_stage(
    config_path: str | Path = "config.yaml",
    mode: str | None = None,
    num_streams: int | None = None,
    force_retrain: bool = False,
) -> dict[str, dict[str, Any]]:
    """Train and calibrate detectors for BB84 and E91 with configuration-aware caching."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    ds_cfg = cfg["dataset"]
    det_cfg = cfg["detectors"]
    split_cfg = det_cfg["split"]
    exec_cfg = cfg.get("execution", {})
    cache_dir = Path(exec_cfg.get("cache_dir", "results/cache"))

    _, n_streams = resolve_dataset_mode_streams(cfg, mode=mode, num_streams_override=num_streams)
    n_sessions = int(ds_cfg["sessions_per_stream"])
    bb84_pulses = int(cfg["protocols"]["bb84"]["num_pulses"])
    e91_pairs = int(cfg["protocols"]["e91"]["num_pairs"])

    bb84_df = pd.read_csv(ds_cfg["bb84_csv"])
    e91_df = pd.read_csv(ds_cfg["e91_csv"])

    datasets = {"bb84": (bb84_df, bb84_pulses), "e91": (e91_df, e91_pairs)}
    bundles: dict[str, dict[str, Any]] = {}

    for proto, (df, n_sig) in datasets.items():
        ds_hash = compute_dataset_cache_hash(proto, cfg, n_streams, n_sessions, n_sig)
        model_hash = compute_model_cache_hash(proto, ds_hash, cfg)
        split = split_streams(
            df,
            train_ratio=float(split_cfg["train_ratio"]),
            val_ratio=float(split_cfg["val_ratio"]),
            test_ratio=float(split_cfg["test_ratio"]),
            seed=seed,
        )

        cached = None if force_retrain else load_cached_detectors(cache_dir, proto, model_hash)
        if cached is not None:
            bundles[proto] = {
                "detectors": cached["detectors"],
                "val_calibrated_far": cached["val_calibrated_far"],
                "split": split,
                "model_hash": model_hash,
                "cache_hit": True,
            }
            continue

        detectors, val_far = train_and_calibrate_detectors(
            split=split,
            target_far=float(det_cfg["target_far"]),
            cusum_sigma_multiplier=float(det_cfg["cusum"]["sigma_multiplier"]),
            rf_window=int(det_cfg["random_forest"]["window_size"]),
            rf_n_estimators=int(det_cfg["random_forest"]["n_estimators"]),
            lstm_hidden_size=int(det_cfg["lstm"]["hidden_size"]),
            lstm_num_layers=int(det_cfg["lstm"]["num_layers"]),
            lstm_epochs=int(det_cfg["lstm"]["epochs"]),
            lstm_patience=int(det_cfg["lstm"].get("patience", 8)),
            lstm_min_delta=float(det_cfg["lstm"].get("min_delta", 1e-4)),
            lstm_learning_rate=float(det_cfg["lstm"]["learning_rate"]),
            lstm_batch_size=int(det_cfg["lstm"]["batch_size"]),
            seed=seed,
        )
        save_cached_detectors(cache_dir, proto, model_hash, detectors, val_far, split)
        bundles[proto] = {
            "detectors": detectors,
            "val_calibrated_far": val_far,
            "split": split,
            "model_hash": model_hash,
            "cache_hit": False,
        }

    return bundles


def run_stage6_evaluation(
    config_path: str | Path = "config.yaml",
    save_outputs: bool = True,
    mode: str | None = None,
    num_streams: int | None = None,
    force_retrain: bool = False,
    force_reevaluate: bool = False,
) -> tuple[ProtocolEvaluationResult, ProtocolEvaluationResult]:
    """Run complete evaluation on saved BB84 and E91 datasets using cached detectors when valid."""
    cfg = load_config(config_path)
    det_cfg = cfg["detectors"]
    paths_cfg = cfg["paths"]
    exec_cfg = cfg.get("execution", {})
    cache_dir = Path(exec_cfg.get("cache_dir", "results/cache"))

    bundles = run_train_stage(
        config_path=config_path,
        mode=mode,
        num_streams=num_streams,
        force_retrain=force_retrain,
    )
    eval_hash = compute_config_hash(
        {
            "bb84_model_hash": bundles["bb84"]["model_hash"],
            "e91_model_hash": bundles["e91"]["model_hash"],
            "target_far": float(det_cfg["target_far"]),
        }
    )

    cached_eval = None if (force_retrain or force_reevaluate) else _load_eval_cache(cache_dir, eval_hash)
    if cached_eval is not None:
        bb84_res, e91_res = cached_eval
    else:
        target_far = float(det_cfg["target_far"])
        bb84_res = evaluate_fitted_protocol(
            protocol="bb84",
            split=bundles["bb84"]["split"],
            detectors=bundles["bb84"]["detectors"],
            val_calibrated_far=bundles["bb84"]["val_calibrated_far"],
            target_far=target_far,
        )
        e91_res = evaluate_fitted_protocol(
            protocol="e91",
            split=bundles["e91"]["split"],
            detectors=bundles["e91"]["detectors"],
            val_calibrated_far=bundles["e91"]["val_calibrated_far"],
            target_far=target_far,
        )
        _save_eval_cache(cache_dir, eval_hash, bb84_res, e91_res)

    if save_outputs:
        save_evaluation_tables(bb84_res, e91_res, Path(paths_cfg["tables_dir"]))
        generate_all_figures(bb84_res, e91_res, Path(paths_cfg["figures_dir"]))

    return bb84_res, e91_res


def run_figures_only_stage(
    config_path: str | Path = "config.yaml",
    mode: str | None = None,
    num_streams: int | None = None,
) -> list[Path]:
    """Regenerate all 7 Matplotlib figures from valid cached evaluation outputs."""
    cfg = load_config(config_path)
    paths_cfg = cfg["paths"]
    bb84_res, e91_res = run_stage6_evaluation(
        config_path=config_path,
        save_outputs=False,
        mode=mode,
        num_streams=num_streams,
    )
    return generate_all_figures(bb84_res, e91_res, Path(paths_cfg["figures_dir"]))
