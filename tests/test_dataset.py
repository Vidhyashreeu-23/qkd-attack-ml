"""Unit tests for Stage 4 labelled time-series dataset generation."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.attacks import (
    BB84_CONDITIONS,
    CONDITION_BASIS_BIASED_INTERCEPT_RESEND,
    CONDITION_FULL_INTERCEPT_RESEND,
    CONDITION_NORMAL,
    E91_CONDITIONS,
)
from src.dataset import (
    BB84_DETECTOR_FEATURES,
    DIAGNOSTIC_COLUMNS,
    E91_DETECTOR_FEATURES,
    LABEL_AND_ID_COLUMNS,
    build_applicability_manifest,
    extract_detector_features,
    generate_and_save_datasets,
    generate_bb84_dataset,
    generate_e91_dataset,
)
from src.utils import load_config, resolve_dataset_mode_streams


def test_applicability_manifest_explicitly_excludes_e91_basis_biased() -> None:
    """E91 basis_biased_intercept_resend must be explicitly marked not applicable."""
    manifest = build_applicability_manifest(num_streams=100, sessions_per_stream=50)
    assert len(manifest) == 10

    e91_biased = manifest[
        (manifest["protocol"] == "e91")
        & (manifest["condition"] == CONDITION_BASIS_BIASED_INTERCEPT_RESEND)
    ].iloc[0]
    assert bool(e91_biased["applicable"]) is False
    assert int(e91_biased["num_streams"]) == 0
    assert int(e91_biased["total_sessions"]) == 0
    assert "E91" in str(e91_biased["reason"])


def test_small_dataset_structure_timing_and_reproducibility(tmp_path: Path) -> None:
    """Verify stream/session counts, 0-19 vs 20-49 attack timing, CSV saving, and seeds."""
    bb84_df, e91_df, app_df, paths = generate_and_save_datasets(
        config_path="config.yaml",
        num_streams=2,
        sessions_per_stream=50,
        num_signals=128,
        output_dir=tmp_path,
    )

    # Expected sizes: 2*50*5 = 500 BB84 rows; 2*50*4 = 400 E91 rows
    assert len(bb84_df) == 500
    assert len(e91_df) == 400
    assert set(bb84_df["stream_condition"].unique()) == set(BB84_CONDITIONS)
    assert set(e91_df["stream_condition"].unique()) == set(E91_CONDITIONS)
    assert CONDITION_BASIS_BIASED_INTERCEPT_RESEND not in set(e91_df["stream_condition"].unique())

    # Normal streams: all 50 sessions remain normal
    bb84_normal = bb84_df[bb84_df["stream_condition"] == CONDITION_NORMAL]
    assert (bb84_normal["attack_active"] == 0).all()
    assert (bb84_normal["attack_onset"] == -1).all()
    assert (bb84_normal["diag_num_intercepted"] == 0).all()

    # Attacked streams: sessions 0-19 normal, sessions 20-49 active attack
    bb84_full = bb84_df[bb84_df["stream_condition"] == CONDITION_FULL_INTERCEPT_RESEND]
    pre_onset = bb84_full[bb84_full["session_idx"] < 20]
    post_onset = bb84_full[bb84_full["session_idx"] >= 20]
    assert (pre_onset["attack_active"] == 0).all()
    assert (pre_onset["session_condition"] == CONDITION_NORMAL).all()
    assert (pre_onset["diag_num_intercepted"] == 0).all()
    assert (post_onset["attack_active"] == 1).all()
    assert (post_onset["session_condition"] == CONDITION_FULL_INTERCEPT_RESEND).all()
    assert (post_onset["diag_num_intercepted"] == 128).all()
    assert (bb84_full["attack_onset"] == 20).all()

    e91_full = e91_df[e91_df["stream_condition"] == CONDITION_FULL_INTERCEPT_RESEND]
    assert (e91_full[e91_full["session_idx"] < 20]["attack_active"] == 0).all()
    assert (e91_full[e91_full["session_idx"] >= 20]["attack_active"] == 1).all()
    assert set(E91_DETECTOR_FEATURES).issubset(e91_df.columns)
    assert "chsh_s" in e91_df.columns and "e_a1_b1" in e91_df.columns

    # Verify CSV files saved cleanly
    assert paths.bb84_csv.exists() and paths.e91_csv.exists() and paths.applicability_csv.exists()
    reloaded_bb84 = pd.read_csv(paths.bb84_csv)
    assert len(reloaded_bb84) == 500
    assert len(app_df) == 10

    # Reproducibility check with identical seed
    bb84_repeat = generate_bb84_dataset(
        num_streams=2, sessions_per_stream=50, num_pulses=128, seed=42
    )
    pd.testing.assert_frame_equal(bb84_df, bb84_repeat)

    e91_repeat = generate_e91_dataset(
        num_streams=2, sessions_per_stream=50, num_pairs=128, seed=42
    )
    pd.testing.assert_frame_equal(e91_df, e91_repeat)


def test_detector_feature_extraction_excludes_labels_and_diagnostics() -> None:
    """extract_detector_features must strip all labels, IDs, and diag_* columns."""
    bb84_df = generate_bb84_dataset(
        num_streams=1,
        sessions_per_stream=25,
        num_pulses=64,
        conditions=(CONDITION_NORMAL,),
        seed=9,
    )
    e91_df = generate_e91_dataset(
        num_streams=1,
        sessions_per_stream=25,
        num_pairs=64,
        conditions=(CONDITION_NORMAL,),
        seed=9,
    )

    x_bb84 = extract_detector_features(bb84_df, "bb84")
    x_e91 = extract_detector_features(e91_df, "e91")

    assert tuple(x_bb84.columns) == BB84_DETECTOR_FEATURES
    assert tuple(x_e91.columns) == E91_DETECTOR_FEATURES

    forbidden = set(LABEL_AND_ID_COLUMNS) | set(DIAGNOSTIC_COLUMNS)
    assert forbidden.isdisjoint(x_bb84.columns)
    assert forbidden.isdisjoint(x_e91.columns)


def test_dataset_modes_and_config_aware_caching(tmp_path: Path) -> None:
    """Verify development/reduced/full mode resolution and cache invalidation on config change."""
    cfg = load_config("config.yaml")
    assert resolve_dataset_mode_streams(cfg, mode="development") == ("development", 10)
    assert resolve_dataset_mode_streams(cfg, mode="reduced") == ("reduced", 40)
    assert resolve_dataset_mode_streams(cfg, mode="full") == ("full", 100)
    with pytest.raises(ValueError):
        resolve_dataset_mode_streams(cfg, mode="invalid_mode")

    # Configure compact mode inside tmp_path to test cache hit & invalidation
    cfg["dataset"]["mode"] = "development"
    cfg["dataset"]["modes"]["development"] = 2
    cfg["dataset"]["sessions_per_stream"] = 25
    cfg["dataset"]["attack_onset_session"] = 10
    cfg["protocols"]["bb84"]["num_pulses"] = 64
    cfg["protocols"]["e91"]["num_pairs"] = 64
    cfg["dataset"]["bb84_csv"] = str(tmp_path / "bb84.csv")
    cfg["dataset"]["e91_csv"] = str(tmp_path / "e91.csv")
    cfg["dataset"]["applicability_csv"] = str(tmp_path / "app.csv")

    cfg_path = tmp_path / "cfg.yaml"
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    b1, _, _, paths = generate_and_save_datasets(cfg_path, parallel=False)
    mtime_first = paths.bb84_csv.stat().st_mtime_ns

    # Second run with unchanged config should hit cache (file not rewritten)
    b2, _, _, _ = generate_and_save_datasets(cfg_path, parallel=False)
    assert paths.bb84_csv.stat().st_mtime_ns == mtime_first
    pd.testing.assert_frame_equal(b1, b2)

    # Changing random seed must invalidate cache and regenerate
    cfg["project"]["seed"] = 99
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    b3, _, _, _ = generate_and_save_datasets(cfg_path, parallel=False)
    assert not b3["qber"].equals(b1["qber"])
