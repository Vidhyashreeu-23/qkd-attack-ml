"""Unit tests for Stage 5 detection algorithms (Fixed Threshold, CUSUM, RF, LSTM)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.attacks import CONDITION_NORMAL, CONDITION_PARTIAL_INTERCEPT_RESEND
from src.detectors import (
    CUSUMDetector,
    FixedThresholdDetector,
    LSTMDetector,
    PRIMARY_ML_FEATURES,
    RandomForestDetector,
    build_causal_rf_features,
    compute_model_cache_hash,
    load_cached_detectors,
    save_cached_detectors,
    split_streams,
    validate_detector_feature_columns,
)
from src.utils import load_config


def _make_synthetic_streams(
    num_normal_streams: int = 20,
    num_attack_streams: int = 20,
    sessions_per_stream: int = 50,
    onset: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Create lightweight synthetic BB84-like streams for fast unit tests."""
    rng = np.random.default_rng(seed)
    rows = []

    for s_idx in range(num_normal_streams):
        sid = f"syn__normal__stream_{s_idx:03d}"
        for t in range(sessions_per_stream):
            qber = float(np.clip(rng.normal(0.010, 0.005), 0.0, 0.5))
            sifted = int(rng.integers(490, 535))
            sampled = sifted // 2
            rows.append(
                {
                    "protocol": "bb84",
                    "stream_condition": CONDITION_NORMAL,
                    "session_condition": CONDITION_NORMAL,
                    "stream_id": sid,
                    "stream_index": s_idx,
                    "session_idx": t,
                    "is_attack_stream": 0,
                    "attack_active": 0,
                    "attack_onset": -1,
                    "num_sifted_bits": sifted,
                    "num_sampled_bits": sampled,
                    "qber": qber,
                    "sifted_key_rate": sifted / 1024.0,
                    "raw_key_rate": (sifted - sampled) / 1024.0,
                }
            )

    for s_idx in range(num_attack_streams):
        sid = f"syn__partial__stream_{s_idx:03d}"
        for t in range(sessions_per_stream):
            active = int(t >= onset)
            mean_q = 0.065 if active else 0.010
            qber = float(np.clip(rng.normal(mean_q, 0.008), 0.0, 0.5))
            sifted = int(rng.integers(490, 535))
            sampled = sifted // 2
            rows.append(
                {
                    "protocol": "bb84",
                    "stream_condition": CONDITION_PARTIAL_INTERCEPT_RESEND,
                    "session_condition": CONDITION_PARTIAL_INTERCEPT_RESEND if active else CONDITION_NORMAL,
                    "stream_id": sid,
                    "stream_index": s_idx,
                    "session_idx": t,
                    "is_attack_stream": 1,
                    "attack_active": active,
                    "attack_onset": onset,
                    "num_sifted_bits": sifted,
                    "num_sampled_bits": sampled,
                    "qber": qber,
                    "sifted_key_rate": sifted / 1024.0,
                    "raw_key_rate": (sifted - sampled) / 1024.0,
                }
            )
    return pd.DataFrame(rows)


def test_stream_split_no_leakage_and_reproducible() -> None:
    """Verify split_streams keeps complete streams disjoint and reproducible."""
    df = _make_synthetic_streams(num_normal_streams=15, num_attack_streams=15, seed=1)
    split1 = split_streams(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    split2 = split_streams(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)

    assert set(split1.train_streams).isdisjoint(split1.val_streams)
    assert set(split1.train_streams).isdisjoint(split1.test_streams)
    assert set(split1.val_streams).isdisjoint(split1.test_streams)
    assert len(split1.train_streams) == 18
    assert len(split1.val_streams) == 6
    assert len(split1.test_streams) == 6
    assert split1.train_streams == split2.train_streams
    assert split1.val_streams == split2.val_streams
    assert split1.test_streams == split2.test_streams


def test_feature_validation_blocks_labels_diagnostics_and_chsh() -> None:
    """Primary detectors must reject labels, IDs, diagnostics, and CHSH features."""
    assert validate_detector_feature_columns(PRIMARY_ML_FEATURES) == PRIMARY_ML_FEATURES

    for bad_col in (
        "attack_active",
        "stream_condition",
        "stream_id",
        "attack_onset",
        "diag_num_intercepted",
        "operational_key_rate",
        "chsh_s",
        "e_a1_b1",
    ):
        with pytest.raises(ValueError):
            validate_detector_feature_columns(["qber", bad_col], allow_chsh=False)

    # CHSH allowed only when explicitly flagged as supplementary
    assert "chsh_s" in validate_detector_feature_columns(["qber", "chsh_s"], allow_chsh=True)


def test_fixed_threshold_and_cusum_calibration_and_detection() -> None:
    """FixedThreshold and CUSUM calibrate ~1% FAR on normal val and detect shifted streams."""
    df = _make_synthetic_streams(num_normal_streams=30, num_attack_streams=30, seed=7)
    split = split_streams(df, seed=7)

    ft = FixedThresholdDetector(target_far=0.01).fit(split.val_df)
    assert ft.threshold is not None and 0.015 < ft.threshold < 0.040

    cusum = CUSUMDetector(target_far=0.01, sigma_multiplier=1.0).fit(split.val_df)
    assert cusum.reference_k is not None and cusum.threshold_h is not None

    norm_test = split.test_df[split.test_df["stream_condition"] == CONDITION_NORMAL]
    atk_test = split.test_df[split.test_df["attack_active"] == 1]

    ft_far = float(np.mean(ft.predict(norm_test)))
    cusum_far = float(np.mean(cusum.predict(norm_test)))
    assert ft_far <= 0.05
    assert cusum_far <= 0.05

    assert float(np.mean(ft.predict(atk_test))) > 0.85
    assert float(np.mean(cusum.predict(atk_test))) > 0.90


def test_random_forest_causal_features_and_detection() -> None:
    """RandomForestDetector uses causal features and detects attacks without test leakage."""
    df = _make_synthetic_streams(num_normal_streams=25, num_attack_streams=25, seed=11)
    split = split_streams(df, seed=11)

    # Causality check: modifying future sessions (>= 25) must not alter features at <= 24
    sample_stream = split.test_df[split.test_df["stream_id"] == split.test_streams[0]].copy()
    modified_stream = sample_stream.copy()
    modified_stream.loc[modified_stream["session_idx"] >= 25, "qber"] = 0.45

    feat_orig = build_causal_rf_features(sample_stream, PRIMARY_ML_FEATURES, window=5)
    feat_mod = build_causal_rf_features(modified_stream, PRIMARY_ML_FEATURES, window=5)
    pd.testing.assert_frame_equal(
        feat_orig[sample_stream["session_idx"] < 25],
        feat_mod[modified_stream["session_idx"] < 25],
    )

    rf = RandomForestDetector(n_estimators=50, target_far=0.01, random_state=42).fit(
        split.train_df, split.val_df
    )
    assert rf.prob_threshold is not None
    assert rf.best_params["val_auc"] > 0.90

    norm_test = split.test_df[split.test_df["stream_condition"] == CONDITION_NORMAL]
    atk_test = split.test_df[split.test_df["attack_active"] == 1]
    assert float(np.mean(rf.predict(norm_test))) <= 0.05
    assert float(np.mean(rf.predict(atk_test))) > 0.85


def test_lstm_small_architecture_causal_and_detection() -> None:
    """LSTMDetector is lightweight, strictly causal, and detects attacks."""
    df = _make_synthetic_streams(num_normal_streams=25, num_attack_streams=25, seed=21)
    split = split_streams(df, seed=21)

    lstm = LSTMDetector(
        hidden_size=16,
        epochs=20,
        batch_size=16,
        target_far=0.01,
        random_state=42,
    ).fit(split.train_df, split.val_df)

    assert lstm.model is not None and lstm.prob_threshold is not None
    param_count = sum(p.numel() for p in lstm.model.parameters())
    assert param_count < 5000

    # Causality check: altering future sessions (>= 25) must not alter scores at < 25
    sample_stream = split.test_df[split.test_df["stream_id"] == split.test_streams[0]].copy()
    modified_stream = sample_stream.copy()
    modified_stream.loc[modified_stream["session_idx"] >= 25, "qber"] = 0.45

    s_orig = lstm.predict_scores(sample_stream)
    s_mod = lstm.predict_scores(modified_stream)
    early_mask = (sample_stream["session_idx"] < 25).to_numpy()
    assert np.allclose(s_orig[early_mask], s_mod[early_mask], atol=1e-6)

    norm_test = split.test_df[split.test_df["stream_condition"] == CONDITION_NORMAL]
    atk_test = split.test_df[split.test_df["attack_active"] == 1]
    assert float(np.mean(lstm.predict(norm_test))) <= 0.05
    assert float(np.mean(lstm.predict(atk_test))) > 0.80


def test_all_four_detectors_on_saved_bb84_and_e91_datasets() -> None:
    """Verify all 4 detectors fit cleanly on saved Stage 4 CSVs with stream-level splits."""
    for proto, csv_path in [("bb84", "data/bb84_dataset.csv"), ("e91", "data/e91_dataset.csv")]:
        df = pd.read_csv(csv_path)
        split = split_streams(df, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, seed=42)

        ft = FixedThresholdDetector(target_far=0.01).fit(split.val_df)
        cusum = CUSUMDetector(target_far=0.01).fit(split.val_df)
        rf = RandomForestDetector(n_estimators=60, target_far=0.01, random_state=42).fit(
            split.train_df, split.val_df
        )
        lstm = LSTMDetector(
            hidden_size=24, epochs=25, batch_size=32, target_far=0.01, random_state=42
        ).fit(split.train_df, split.val_df)

        norm_test = split.test_df[split.test_df["stream_condition"] == CONDITION_NORMAL]
        atk_test = split.test_df[split.test_df["attack_active"] == 1]

        for det in (ft, cusum, rf, lstm):
            norm_preds = det.predict(norm_test)
            atk_preds = det.predict(atk_test)
            far = float(np.mean(norm_preds))
            det_rate = float(np.mean(atk_preds))
            assert 0.0 <= far <= 0.04, f"{proto} {det.name} FAR too high: {far}"
            assert det_rate > 0.50, f"{proto} {det.name} detection rate too low: {det_rate}"


def test_vectorized_rf_and_cusum_match_irregular_fallback() -> None:
    """Vectorized 2D paths must match variable-length stream fallback numerically."""
    df = _make_synthetic_streams(num_normal_streams=4, num_attack_streams=4, seed=31)
    # Remove one row from one stream to force irregular-length fallback
    df_irreg = df.iloc[:-1].copy()

    feat_vec = build_causal_rf_features(df, PRIMARY_ML_FEATURES, window=5)
    feat_irreg = build_causal_rf_features(df_irreg, PRIMARY_ML_FEATURES, window=5)
    pd.testing.assert_frame_equal(feat_vec.iloc[:-1], feat_irreg)

    cusum = CUSUMDetector(target_far=0.01).fit(df)
    scores_vec = cusum.predict_scores(df)
    scores_irreg = cusum.predict_scores(df_irreg)
    assert np.allclose(scores_vec[:-1], scores_irreg, atol=1e-12)


def test_detector_cache_hit_and_invalidation(tmp_path: Path) -> None:
    """Detector cache must hit on matching config and miss when detector params change."""
    df = _make_synthetic_streams(num_normal_streams=10, num_attack_streams=10, seed=19)
    split = split_streams(df, seed=19)
    cfg = load_config("config.yaml")
    h1 = compute_model_cache_hash("bb84", "dummy_ds_hash", cfg)

    ft = FixedThresholdDetector(target_far=0.01).fit(split.val_df)
    save_cached_detectors(tmp_path, "bb84", h1, {"fixed_threshold": ft}, {"fixed_threshold": 0.01}, split)

    loaded = load_cached_detectors(tmp_path, "bb84", h1)
    assert loaded is not None and loaded["model_hash"] == h1

    cfg["detectors"]["target_far"] = 0.05
    h2 = compute_model_cache_hash("bb84", "dummy_ds_hash", cfg)
    assert h2 != h1
    assert load_cached_detectors(tmp_path, "bb84", h2) is None
