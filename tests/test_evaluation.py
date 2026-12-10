"""Unit tests for Stage 6 evaluation metrics, missed-detection handling, and outputs."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from main import run_pipeline
from src.attacks import CONDITION_NORMAL, CONDITION_PARTIAL_INTERCEPT_RESEND
from src.evaluation import (
    evaluate_attack_streams,
    evaluate_normal_streams,
    evaluate_protocol_detectors,
    generate_all_figures,
)
from src.utils import load_config


def _make_eval_streams(num_per_cond: int = 15, seed: int = 17) -> pd.DataFrame:
    """Create compact synthetic streams for end-to-end evaluation unit testing."""
    rng = np.random.default_rng(seed)
    rows = []
    for cond, is_atk in ((CONDITION_NORMAL, 0), (CONDITION_PARTIAL_INTERCEPT_RESEND, 1)):
        for s_idx in range(num_per_cond):
            sid = f"eval__{cond}__{s_idx:02d}"
            onset = 20 if is_atk else -1
            for t in range(50):
                active = int(is_atk and t >= 20)
                qber = float(np.clip(rng.normal(0.065 if active else 0.01, 0.006), 0.0, 0.5))
                sifted = int(rng.integers(495, 530))
                sampled = sifted // 2
                rows.append(
                    {
                        "protocol": "bb84",
                        "stream_condition": cond,
                        "stream_id": sid,
                        "session_idx": t,
                        "is_attack_stream": is_atk,
                        "attack_active": active,
                        "attack_onset": onset,
                        "num_sifted_bits": sifted,
                        "num_sampled_bits": sampled,
                        "qber": qber,
                        "sifted_key_rate": sifted / 1024.0,
                        "raw_key_rate": (sifted - sampled) / 1024.0,
                        "operational_key_rate": (sifted - sampled) / 1024.0 if qber <= 0.11 else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def test_evaluate_normal_streams_metrics() -> None:
    """Verify session FAR, stream FAR, std, and detector-gated normal key rate."""
    df = pd.DataFrame(
        [
            {"stream_id": "s1", "session_idx": 0, "raw_key_rate": 0.25, "operational_key_rate": 0.25},
            {"stream_id": "s1", "session_idx": 1, "raw_key_rate": 0.25, "operational_key_rate": 0.25},
            {"stream_id": "s2", "session_idx": 0, "raw_key_rate": 0.20, "operational_key_rate": 0.20},
            {"stream_id": "s2", "session_idx": 1, "raw_key_rate": 0.20, "operational_key_rate": 0.20},
        ]
    )
    # s1 has 1 false alarm (FAR=0.5, gated_key=0.125), s2 has 0 (FAR=0.0, gated_key=0.20)
    alarms = np.array([1, 0, 0, 0], dtype=np.int8)
    metrics = evaluate_normal_streams(df, alarms)

    assert metrics["num_normal_streams"] == 2
    assert metrics["num_normal_sessions"] == 4
    assert math.isclose(metrics["false_alarm_rate"], 0.25)
    assert math.isclose(metrics["stream_false_alarm_rate"], 0.50)
    assert math.isclose(metrics["normal_operational_key_rate_mean"], (0.125 + 0.20) / 2.0)


def test_evaluate_attack_streams_explicit_missed_detections_and_delay() -> None:
    """Missed streams must be counted explicitly and right-censored at post-onset horizon."""
    rows = []
    # Stream A: onset=20, 30 post sessions (20..49), first alarm at 23 -> delay = 3
    # Stream B: onset=20, 30 post sessions (20..49), never alarms -> missed, censored delay = 30
    for sid in ("atk_a", "atk_b"):
        for t in range(50):
            rows.append(
                {
                    "stream_id": sid,
                    "session_idx": t,
                    "attack_onset": 20,
                    "raw_key_rate": 0.25,
                    "operational_key_rate": 0.25,
                }
            )
    df = pd.DataFrame(rows)
    alarms = np.zeros(len(df), dtype=np.int8)
    # Alarm on atk_a at sessions 23..49
    atk_a_post = (df["stream_id"] == "atk_a") & (df["session_idx"] >= 23)
    alarms[atk_a_post.to_numpy()] = 1

    metrics = evaluate_attack_streams(df, alarms, default_onset=20)
    assert metrics["num_attack_streams"] == 2
    assert metrics["num_detected_streams"] == 1
    assert metrics["num_missed_streams"] == 1
    assert math.isclose(metrics["missed_detection_rate"], 0.5)
    assert math.isclose(metrics["stream_detection_probability"], 0.5)
    assert math.isclose(metrics["detection_delay_detected_mean"], 3.0)
    assert math.isclose(metrics["detection_delay_censored_mean"], (3.0 + 30.0) / 2.0)
    assert math.isclose(metrics["pre_onset_far_mean"], 0.0)
    # atk_a has 3 unflagged post sessions out of 30 (3/30 * 0.25 = 0.025); atk_b has 30/30 * 0.25 = 0.25
    assert math.isclose(metrics["attack_unflagged_key_rate_mean"], (0.025 + 0.25) / 2.0)


def test_evaluate_attack_streams_all_missed_returns_nan_detected_delay() -> None:
    """When 0 attacked streams are detected, detected delay is NaN and censored delay is horizon."""
    df = pd.DataFrame(
        [
            {
                "stream_id": "atk_only",
                "session_idx": t,
                "attack_onset": 20,
                "raw_key_rate": 0.20,
                "operational_key_rate": 0.20,
            }
            for t in range(50)
        ]
    )
    alarms = np.zeros(len(df), dtype=np.int8)
    metrics = evaluate_attack_streams(df, alarms, default_onset=20)

    assert metrics["num_detected_streams"] == 0
    assert metrics["num_missed_streams"] == 1
    assert math.isnan(metrics["detection_delay_detected_mean"])
    assert math.isclose(metrics["detection_delay_censored_mean"], 30.0)


def test_evaluate_protocol_detectors_end_to_end_on_synthetic(tmp_path: Path) -> None:
    """Verify full evaluation table structure and 7 generated figures."""
    df = _make_eval_streams(num_per_cond=15, seed=17)
    res = evaluate_protocol_detectors(
        df=df,
        protocol="bb84",
        target_far=0.01,
        rf_n_estimators=40,
        lstm_hidden_size=16,
        lstm_epochs=15,
        lstm_batch_size=16,
        seed=17,
    )

    assert set(res.overall_df["detector"]) == {"fixed_threshold", "cusum", "random_forest", "lstm"}
    assert len(res.overall_df) == 4
    assert set(res.by_condition_df["stream_condition"]) == {
        CONDITION_NORMAL,
        CONDITION_PARTIAL_INTERCEPT_RESEND,
    }
    assert (res.overall_df["val_calibrated_far"] >= 0.0).all()
    assert (res.overall_df["stream_detection_probability"] >= 0.75).all()

    fig_paths = generate_all_figures(res, res, tmp_path / "figures")
    assert len(fig_paths) == 7
    for p in fig_paths:
        assert p.exists() and p.stat().st_size > 0


def test_one_command_pipeline_with_compact_config(tmp_path: Path) -> None:
    """Verify main.run_pipeline executes end-to-end from a YAML config file."""
    cfg = load_config("config.yaml")
    cfg["dataset"]["num_streams"] = 5
    cfg["dataset"]["sessions_per_stream"] = 30
    cfg["dataset"]["attack_onset_session"] = 12
    cfg["protocols"]["bb84"]["num_pulses"] = 64
    cfg["protocols"]["e91"]["num_pairs"] = 64
    cfg["detectors"]["random_forest"]["n_estimators"] = 20
    cfg["detectors"]["lstm"]["hidden_size"] = 8
    cfg["detectors"]["lstm"]["epochs"] = 5
    cfg["detectors"]["lstm"]["batch_size"] = 8

    cfg["dataset"]["bb84_csv"] = str(tmp_path / "data" / "bb84_dataset.csv")
    cfg["dataset"]["e91_csv"] = str(tmp_path / "data" / "e91_dataset.csv")
    cfg["dataset"]["applicability_csv"] = str(tmp_path / "data" / "dataset_applicability.csv")
    cfg["paths"]["tables_dir"] = str(tmp_path / "results" / "tables")
    cfg["paths"]["figures_dir"] = str(tmp_path / "results" / "figures")

    cfg_file = tmp_path / "test_config.yaml"
    with cfg_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    bb84_res, e91_res = run_pipeline(cfg_file)
    assert len(bb84_res.overall_df) == 4
    assert len(e91_res.overall_df) == 4
    assert len(list((tmp_path / "results" / "tables").glob("*.csv"))) == 4
    assert len(list((tmp_path / "results" / "figures").glob("*.png"))) == 7
