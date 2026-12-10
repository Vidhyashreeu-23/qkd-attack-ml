"""Evaluation module comparing all four QKD attack detectors on held-out test streams.

Computes detection delay (relative to attack onset at session 20, explicitly
accounting for missed detections), false-alarm rate (on normal test streams),
detection probability (on attacked test streams), and operational key rates,
separately for BB84 and E91.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.attacks import CONDITION_NORMAL
from src.detectors import (
    CUSUMDetector,
    FixedThresholdDetector,
    LSTMDetector,
    RandomForestDetector,
    StreamSplit,
    split_streams,
)
from src.utils import load_config


@dataclass
class ProtocolEvaluationResult:
    """Container for one protocol's fitted detectors, test predictions, and metric tables."""

    protocol: str
    split: StreamSplit
    detectors: dict[str, Any]
    overall_df: pd.DataFrame
    by_condition_df: pd.DataFrame
    test_predictions_df: pd.DataFrame


def evaluate_normal_streams(
    normal_df: pd.DataFrame,
    alarms: np.ndarray,
) -> dict[str, float | int]:
    """Compute false-alarm and operational key-rate metrics on normal test streams.

    Definitions:
    - false_alarm_rate: mean fraction of normal sessions raising an alarm.
    - stream_false_alarm_rate: fraction of normal streams with >= 1 alarm.
    - normal_operational_key_rate_mean: mean detector-gated operational key rate
      (raw_key_rate when alarm == 0, 0.0 when alarm == 1) across normal streams.
    """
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
        "false_alarm_rate_stream_std": float(per_stream["stream_far"].std(ddof=1)) if len(per_stream) > 1 else 0.0,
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

    Detection delay is measured in sessions relative to attack_onset (session 20).
    Streams where no post-onset alarm occurs are explicitly counted in
    ``num_missed_streams`` and assigned the full post-onset horizon (e.g., 30 sessions)
    in ``detection_delay_censored_mean``, rather than being silently omitted.
    """
    if len(attack_df) == 0:
        raise ValueError("attack_df cannot be empty.")

    work = attack_df[
        ["stream_id", "session_idx", "attack_onset", "raw_key_rate", "operational_key_rate"]
    ].copy()
    work["alarm"] = alarms.astype(np.int8)
    work["gated_key_rate"] = np.where(work["alarm"] == 0, work["raw_key_rate"], 0.0)

    detected_delays: list[float] = []
    censored_delays: list[float] = []
    detected_flags: list[float] = []
    post_recalls: list[float] = []
    pre_fars: list[float] = []
    post_gated_rates: list[float] = []
    post_protocol_rates: list[float] = []

    for _, group in work.groupby("stream_id", sort=True):
        ordered = group.sort_values("session_idx")
        onset_val = int(ordered["attack_onset"].iloc[0])
        onset = onset_val if onset_val >= 0 else default_onset

        pre = ordered[ordered["session_idx"] < onset]
        post = ordered[ordered["session_idx"] >= onset]
        post_horizon = len(post)

        pre_fars.append(float(pre["alarm"].mean()) if len(pre) > 0 else 0.0)
        post_recalls.append(float(post["alarm"].mean()) if post_horizon > 0 else 0.0)
        post_gated_rates.append(float(post["gated_key_rate"].mean()) if post_horizon > 0 else 0.0)
        post_protocol_rates.append(float(post["operational_key_rate"].mean()) if post_horizon > 0 else 0.0)

        alarmed_post = post[post["alarm"] == 1]
        if len(alarmed_post) > 0:
            first_alarm_session = int(alarmed_post["session_idx"].iloc[0])
            delay = float(first_alarm_session - onset)
            detected_delays.append(delay)
            censored_delays.append(delay)
            detected_flags.append(1.0)
        else:
            # Explicit right-censored delay when an attacked stream is missed completely
            censored_delays.append(float(post_horizon))
            detected_flags.append(0.0)

    num_streams = len(detected_flags)
    num_detected = len(detected_delays)
    num_missed = num_streams - num_detected

    return {
        "num_attack_streams": int(num_streams),
        "num_detected_streams": int(num_detected),
        "num_missed_streams": int(num_missed),
        "missed_detection_rate": float(num_missed / num_streams),
        "stream_detection_probability": float(num_detected / num_streams),
        "session_detection_rate_mean": float(np.mean(post_recalls)),
        "session_detection_rate_std": float(np.std(post_recalls, ddof=1)) if num_streams > 1 else 0.0,
        "pre_onset_far_mean": float(np.mean(pre_fars)),
        "pre_onset_far_std": float(np.std(pre_fars, ddof=1)) if num_streams > 1 else 0.0,
        "detection_delay_detected_mean": float(np.mean(detected_delays)) if num_detected > 0 else float("nan"),
        "detection_delay_detected_std": (
            float(np.std(detected_delays, ddof=1)) if num_detected > 1 else (0.0 if num_detected == 1 else float("nan"))
        ),
        "detection_delay_censored_mean": float(np.mean(censored_delays)),
        "detection_delay_censored_std": (
            float(np.std(censored_delays, ddof=1)) if num_streams > 1 else 0.0
        ),
        "attack_unflagged_key_rate_mean": float(np.mean(post_gated_rates)),
        "attack_unflagged_key_rate_std": (
            float(np.std(post_gated_rates, ddof=1)) if num_streams > 1 else 0.0
        ),
        "protocol_attack_key_rate_mean": float(np.mean(post_protocol_rates)),
    }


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
    lstm_learning_rate: float = 3e-3,
    lstm_batch_size: int = 32,
    seed: int = 42,
) -> ProtocolEvaluationResult:
    """Fit all four detectors on train/val streams and evaluate on held-out test streams."""
    proto = protocol.lower()
    split = split_streams(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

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
            learning_rate=lstm_learning_rate,
            batch_size=lstm_batch_size,
            target_far=target_far,
            random_state=seed,
        ).fit(split.train_df, split.val_df),
    }

    normal_val = split.val_df[split.val_df["stream_condition"] == CONDITION_NORMAL]
    test_df = split.test_df.copy()
    normal_test_mask = (test_df["stream_condition"] == CONDITION_NORMAL).to_numpy()
    attack_test_mask = (test_df["is_attack_stream"] == 1).to_numpy()

    overall_rows: list[dict[str, Any]] = []
    by_cond_rows: list[dict[str, Any]] = []

    for det_name, det in detectors.items():
        val_alarms = det.predict(normal_val)
        val_calibrated_far = float(np.mean(val_alarms))

        test_scores = det.predict_scores(test_df)
        test_alarms = det.predict(test_df)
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
                "val_calibrated_far": val_calibrated_far,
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
                        "val_calibrated_far": val_calibrated_far,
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
                        "val_calibrated_far": val_calibrated_far,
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
            ax.fill_between(t, np.clip(mean - std, 0.0, 1.0), np.clip(mean + std, 0.0, 1.0), color=color, alpha=0.12)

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

        ax.set_title(f"{res.protocol.upper()} Example Detector Response — Partial Intercept-Resend ({first_sid})")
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
        ax.bar(
            x + width / 2,
            overall["false_alarm_rate"],
            width,
            label="Test Session FAR",
        )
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
                yerr = sub["session_detection_rate_std"] if metric_col == "session_detection_rate_mean" else None
                ax.bar(x + (idx - 1.5) * width, sub[metric_col], width, yerr=yerr, capsize=2, label=label)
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
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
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
        ax.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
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


def run_stage6_evaluation(
    config_path: str | Path = "config.yaml",
    save_outputs: bool = True,
) -> tuple[ProtocolEvaluationResult, ProtocolEvaluationResult]:
    """Run complete Stage 6 evaluation on saved BB84 and E91 datasets."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    ds_cfg = cfg["dataset"]
    det_cfg = cfg["detectors"]
    split_cfg = det_cfg["split"]
    paths_cfg = cfg["paths"]

    bb84_df = pd.read_csv(ds_cfg["bb84_csv"])
    e91_df = pd.read_csv(ds_cfg["e91_csv"])

    common_kwargs = {
        "target_far": float(det_cfg["target_far"]),
        "train_ratio": float(split_cfg["train_ratio"]),
        "val_ratio": float(split_cfg["val_ratio"]),
        "test_ratio": float(split_cfg["test_ratio"]),
        "cusum_sigma_multiplier": float(det_cfg["cusum"]["sigma_multiplier"]),
        "rf_window": int(det_cfg["random_forest"]["window_size"]),
        "rf_n_estimators": int(det_cfg["random_forest"]["n_estimators"]),
        "lstm_hidden_size": int(det_cfg["lstm"]["hidden_size"]),
        "lstm_num_layers": int(det_cfg["lstm"]["num_layers"]),
        "lstm_epochs": int(det_cfg["lstm"]["epochs"]),
        "lstm_learning_rate": float(det_cfg["lstm"]["learning_rate"]),
        "lstm_batch_size": int(det_cfg["lstm"]["batch_size"]),
        "seed": seed,
    }

    bb84_res = evaluate_protocol_detectors(bb84_df, protocol="bb84", **common_kwargs)
    e91_res = evaluate_protocol_detectors(e91_df, protocol="e91", **common_kwargs)

    if save_outputs:
        tables_dir = Path(paths_cfg["tables_dir"])
        figures_dir = Path(paths_cfg["figures_dir"])
        tables_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        bb84_res.overall_df.to_csv(tables_dir / "bb84_overall_metrics.csv", index=False)
        bb84_res.by_condition_df.to_csv(tables_dir / "bb84_by_condition_metrics.csv", index=False)
        e91_res.overall_df.to_csv(tables_dir / "e91_overall_metrics.csv", index=False)
        e91_res.by_condition_df.to_csv(tables_dir / "e91_by_condition_metrics.csv", index=False)

        generate_all_figures(bb84_res, e91_res, figures_dir)

    return bb84_res, e91_res
