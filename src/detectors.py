"""Attack detection algorithms for BB84 and E91 QKD time-series streams.

Implements exactly four detectors using a common primary observable (QBER)
and strictly stream-level train/validation/test splits:
1. FixedThresholdDetector: Calibrated on normal validation streams (1% FAR target).
2. CUSUMDetector: One-sided upper CUSUM on QBER calibrated on normal validation data.
3. RandomForestDetector: Scikit-learn classifier over vectorized causal QBER and
   sifted-key time-series features, tuned using train/validation streams only.
4. LSTMDetector: Small unidirectional PyTorch LSTM over observable QBER and
   sifted-key sequences with validation early stopping and batched inference.

Fairness & leakage rules:
- Primary comparison uses identical observable features across BB84 and E91
  without giving ML an exclusive CHSH-feature advantage.
- Attack labels, condition names, stream IDs, attack onset/timing, and diag_*
  fields are never used as detector features.
- Test streams are never used for calibration, feature scaling, early stopping, or tuning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.attacks import CONDITION_NORMAL
from src.dataset import DIAGNOSTIC_COLUMNS, LABEL_AND_ID_COLUMNS
from src.utils import compute_config_hash, read_json_if_exists, write_json


PRIMARY_QBER_FEATURE = "qber"

# Identical observable feature set across BB84 and E91 (excludes operational_key_rate
# and protocol_accepted to prevent leaking E91's CHSH > 2.0 abort rule into ML).
PRIMARY_ML_FEATURES: tuple[str, ...] = (
    "qber",
    "num_sifted_bits",
    "num_sampled_bits",
    "sifted_key_rate",
    "raw_key_rate",
)

# Strictly for clearly labelled supplementary E91 experiments, NOT primary comparison.
E91_SUPPLEMENTARY_CHSH_FEATURES: tuple[str, ...] = PRIMARY_ML_FEATURES + (
    "chsh_s",
    "e_a1_b1",
    "e_a1_b3",
    "e_a3_b1",
    "e_a3_b3",
)

FORBIDDEN_DETECTOR_COLUMNS: frozenset[str] = (
    frozenset(LABEL_AND_ID_COLUMNS)
    | frozenset(DIAGNOSTIC_COLUMNS)
    | frozenset({"operational_key_rate", "protocol_accepted", "protocol_status"})
)


@dataclass(frozen=True)
class StreamSplit:
    """Disjoint stream-level train/validation/test split."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_streams: tuple[str, ...]
    val_streams: tuple[str, ...]
    test_streams: tuple[str, ...]


def validate_detector_feature_columns(
    columns: Sequence[str],
    allow_chsh: bool = False,
) -> tuple[str, ...]:
    """Validate that detector input columns contain no labels, IDs, or diagnostics."""
    cols = tuple(columns)
    if not cols:
        raise ValueError("Feature column list cannot be empty.")

    overlap = FORBIDDEN_DETECTOR_COLUMNS.intersection(cols)
    if overlap:
        raise ValueError(f"Forbidden label/ID/diagnostic columns in features: {sorted(overlap)}")

    if not allow_chsh:
        chsh_cols = {
            "chsh_s",
            "chsh_signed",
            "e_a1_b1",
            "e_a1_b3",
            "e_a3_b1",
            "e_a3_b3",
            "num_chsh_pairs",
        }
        chsh_overlap = chsh_cols.intersection(cols)
        if chsh_overlap:
            raise ValueError(
                f"CHSH/correlator columns {sorted(chsh_overlap)} are disallowed in primary "
                "detector comparison; set allow_chsh=True only for supplementary experiments."
            )
    return cols


def split_streams(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> StreamSplit:
    """Split dataset by complete streams, stratified by ``stream_condition``.

    No stream_id can appear in more than one of train, validation, or test sets.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")
    if "stream_id" not in df.columns or "stream_condition" not in df.columns:
        raise ValueError("DataFrame must include 'stream_id' and 'stream_condition'.")

    rng = np.random.default_rng(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    for _, group in df.groupby("stream_condition", sort=True):
        stream_ids = np.sort(group["stream_id"].unique())
        rng.shuffle(stream_ids)
        n_total = len(stream_ids)
        n_train = max(1, int(round(n_total * train_ratio)))
        n_val = max(1, int(round(n_total * val_ratio)))
        if n_train + n_val >= n_total:
            n_train = max(1, n_total - 2)
            n_val = 1

        train_ids.extend(stream_ids[:n_train].tolist())
        val_ids.extend(stream_ids[n_train : n_train + n_val].tolist())
        test_ids.extend(stream_ids[n_train + n_val :].tolist())

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise RuntimeError("Stream leakage detected across split partitions.")

    train_df = (
        df[df["stream_id"].isin(train_set)]
        .sort_values(["stream_id", "session_idx"])
        .reset_index(drop=True)
    )
    val_df = (
        df[df["stream_id"].isin(val_set)]
        .sort_values(["stream_id", "session_idx"])
        .reset_index(drop=True)
    )
    test_df = (
        df[df["stream_id"].isin(test_set)]
        .sort_values(["stream_id", "session_idx"])
        .reset_index(drop=True)
    )

    return StreamSplit(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_streams=tuple(sorted(train_ids)),
        val_streams=tuple(sorted(val_ids)),
        test_streams=tuple(sorted(test_ids)),
    )


def _calibrate_quantile_threshold(normal_scores: np.ndarray, target_far: float) -> float:
    """Compute upper-tail threshold targeting false-alarm rate ``target_far`` on normal scores."""
    if not 0.0 < target_far < 1.0:
        raise ValueError("target_far must be strictly between 0.0 and 1.0.")
    if len(normal_scores) == 0:
        raise ValueError("Cannot calibrate threshold on empty normal validation scores.")
    return float(np.quantile(normal_scores, 1.0 - target_far))


def _get_normal_validation_df(val_df: pd.DataFrame) -> pd.DataFrame:
    """Select normal validation streams."""
    normal_streams = val_df[val_df["stream_condition"] == CONDITION_NORMAL]
    if len(normal_streams) == 0:
        raise ValueError("Validation DataFrame must contain normal validation streams.")
    return normal_streams


class FixedThresholdDetector:
    """Detector 1: Single-session fixed threshold calibrated on normal validation QBER."""

    name: str = "fixed_threshold"

    def __init__(self, target_far: float = 0.01, feature_col: str = PRIMARY_QBER_FEATURE) -> None:
        validate_detector_feature_columns([feature_col])
        self.target_far = target_far
        self.feature_col = feature_col
        self.threshold: float | None = None
        self.last_train_time_s: float = 0.0
        self.last_predict_time_s: float = 0.0

    def fit(self, val_df: pd.DataFrame) -> FixedThresholdDetector:
        """Calibrate QBER alarm threshold on normal validation streams."""
        t0 = time.perf_counter()
        normal_val = _get_normal_validation_df(val_df)
        normal_scores = normal_val[self.feature_col].to_numpy(dtype=float)
        self.threshold = _calibrate_quantile_threshold(normal_scores, self.target_far)
        self.last_train_time_s = time.perf_counter() - t0
        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw QBER scores aligned with ``df`` rows."""
        t0 = time.perf_counter()
        scores = df[self.feature_col].to_numpy(dtype=float)
        self.last_predict_time_s = time.perf_counter() - t0
        return scores

    def alarms_from_scores(self, scores: np.ndarray) -> np.ndarray:
        """Convert pre-computed scores to binary alarms."""
        if self.threshold is None:
            raise RuntimeError("FixedThresholdDetector must be fitted before thresholding.")
        return (scores > self.threshold).astype(np.int8)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary alarms (1 if QBER > calibrated threshold, else 0)."""
        return self.alarms_from_scores(self.predict_scores(df))


class CUSUMDetector:
    """Detector 2: One-sided upper CUSUM detector on QBER calibrated on normal validation data.

    Recurrence per stream:
        S_t = max(0.0, S_{t-1} + (qber_t - k))
    where k = mu_0 + sigma_multiplier * sigma_0 is set from normal validation QBER
    and decision threshold h is calibrated to achieve ``target_far`` on normal validation data.
    """

    name: str = "cusum"

    def __init__(
        self,
        target_far: float = 0.01,
        sigma_multiplier: float = 1.0,
        feature_col: str = PRIMARY_QBER_FEATURE,
    ) -> None:
        validate_detector_feature_columns([feature_col])
        self.target_far = target_far
        self.sigma_multiplier = sigma_multiplier
        self.feature_col = feature_col
        self.baseline_mean: float | None = None
        self.baseline_std: float | None = None
        self.reference_k: float | None = None
        self.threshold_h: float | None = None
        self.last_train_time_s: float = 0.0
        self.last_predict_time_s: float = 0.0

    def fit(self, val_df: pd.DataFrame) -> CUSUMDetector:
        """Configure reference k and threshold h using normal validation streams."""
        t0 = time.perf_counter()
        normal_val = _get_normal_validation_df(val_df)
        qber_vals = normal_val[self.feature_col].to_numpy(dtype=float)
        self.baseline_mean = float(np.mean(qber_vals))
        self.baseline_std = float(np.std(qber_vals, ddof=1)) if len(qber_vals) > 1 else 0.0
        self.reference_k = self.baseline_mean + self.sigma_multiplier * self.baseline_std

        normal_cusum_scores = self.predict_scores(normal_val)
        self.threshold_h = _calibrate_quantile_threshold(normal_cusum_scores, self.target_far)
        self.last_train_time_s = time.perf_counter() - t0
        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Compute causal one-sided CUSUM statistic S_t independently per stream."""
        if self.reference_k is None:
            raise RuntimeError("CUSUMDetector must be fitted before computing scores.")
        t0 = time.perf_counter()
        k = self.reference_k

        # Fast vectorized path when streams all share the same length
        counts = df.groupby("stream_id", sort=False)["session_idx"].count()
        unique_lengths = counts.unique()
        if len(unique_lengths) == 1 and df.index.is_unique:
            seq_len = int(unique_lengths[0])
            n_streams = len(counts)
            ordered = df.sort_values(["stream_id", "session_idx"])
            q_mat = ordered[self.feature_col].to_numpy(dtype=float).reshape(n_streams, seq_len)
            s_mat = np.empty_like(q_mat)
            s_curr = np.zeros(n_streams, dtype=float)
            for t in range(seq_len):
                s_curr = np.maximum(0.0, s_curr + (q_mat[:, t] - k))
                s_mat[:, t] = s_curr
            pos = df.index.get_indexer(ordered.index)
            scores = np.empty(len(df), dtype=float)
            scores[pos] = s_mat.ravel()
            self.last_predict_time_s = time.perf_counter() - t0
            return scores

        # General fallback for variable-length streams
        scores = np.empty(len(df), dtype=float)
        for _, group in df.groupby("stream_id", sort=False):
            ordered = group.sort_values("session_idx")
            s_val = 0.0
            stream_scores = np.empty(len(ordered), dtype=float)
            qber_arr = ordered[self.feature_col].to_numpy(dtype=float)
            for idx, q in enumerate(qber_arr):
                s_val = max(0.0, s_val + (q - k))
                stream_scores[idx] = s_val
            pos_indices = df.index.get_indexer(ordered.index)
            scores[pos_indices] = stream_scores
        self.last_predict_time_s = time.perf_counter() - t0
        return scores

    def alarms_from_scores(self, scores: np.ndarray) -> np.ndarray:
        """Convert pre-computed CUSUM scores to binary alarms."""
        if self.threshold_h is None:
            raise RuntimeError("CUSUMDetector must be fitted before thresholding.")
        return (scores > self.threshold_h).astype(np.int8)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary alarms (1 if CUSUM statistic S_t > threshold_h, else 0)."""
        return self.alarms_from_scores(self.predict_scores(df))


def _causal_rolling_stats_2d(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal rolling mean, population std (ddof=0), and max along axis=1."""
    n_streams, seq_len = arr.shape
    roll_mean = np.empty((n_streams, seq_len), dtype=np.float64)
    roll_std = np.empty((n_streams, seq_len), dtype=np.float64)
    roll_max = np.empty((n_streams, seq_len), dtype=np.float64)

    for t in range(seq_len):
        start = max(0, t - window + 1)
        slice_w = arr[:, start : t + 1]
        roll_mean[:, t] = np.mean(slice_w, axis=1)
        roll_std[:, t] = np.std(slice_w, axis=1, ddof=0)
        roll_max[:, t] = np.max(slice_w, axis=1)
    return roll_mean, roll_std, roll_max


def _causal_rolling_min_2d(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute causal rolling min along axis=1."""
    n_streams, seq_len = arr.shape
    roll_min = np.empty((n_streams, seq_len), dtype=np.float64)
    for t in range(seq_len):
        start = max(0, t - window + 1)
        roll_min[:, t] = np.min(arr[:, start : t + 1], axis=1)
    return roll_min


def build_causal_rf_features(
    df: pd.DataFrame,
    base_features: Sequence[str] = PRIMARY_ML_FEATURES,
    window: int = 5,
    allow_chsh: bool = False,
) -> pd.DataFrame:
    """Build strictly causal per-stream time-series features for Random Forest.

    Uses a fast vectorized 2D NumPy implementation when all streams share uniform length,
    falling back to per-stream pandas computation for irregular stream lengths.
    """
    cols = validate_detector_feature_columns(base_features, allow_chsh=allow_chsh)
    if window < 2:
        raise ValueError("window must be at least 2.")

    counts = df.groupby("stream_id", sort=False)["session_idx"].count()
    unique_lengths = counts.unique()
    if len(unique_lengths) == 1 and df.index.is_unique:
        seq_len = int(unique_lengths[0])
        n_streams = len(counts)
        ordered = df.sort_values(["stream_id", "session_idx"])
        feat = ordered[list(cols)].copy()

        q_mat = ordered["qber"].to_numpy(dtype=np.float64).reshape(n_streams, seq_len)
        r_mean, r_std, r_max = _causal_rolling_stats_2d(q_mat, window)

        q_diff = np.zeros_like(q_mat)
        if seq_len > 1:
            q_diff[:, 1:] = q_mat[:, 1:] - q_mat[:, :-1]

        alpha = 2.0 / (window + 1.0)
        ema_mat = np.empty_like(q_mat)
        ema_mat[:, 0] = q_mat[:, 0]
        for t in range(1, seq_len):
            ema_mat[:, t] = alpha * q_mat[:, t] + (1.0 - alpha) * ema_mat[:, t - 1]

        feat["qber_roll_mean"] = r_mean.ravel()
        feat["qber_roll_std"] = r_std.ravel()
        feat["qber_roll_max"] = r_max.ravel()
        feat["qber_diff_1"] = q_diff.ravel()
        feat["qber_ema"] = ema_mat.ravel()

        if "sifted_key_rate" in cols:
            skr_mat = ordered["sifted_key_rate"].to_numpy(dtype=np.float64).reshape(n_streams, seq_len)
            skr_mean, _, _ = _causal_rolling_stats_2d(skr_mat, window)
            feat["sifted_key_rate_roll_mean"] = skr_mean.ravel()

        if allow_chsh and "chsh_s" in cols:
            c_mat = ordered["chsh_s"].to_numpy(dtype=np.float64).reshape(n_streams, seq_len)
            c_mean, _, _ = _causal_rolling_stats_2d(c_mat, window)
            c_min = _causal_rolling_min_2d(c_mat, window)
            feat["chsh_s_roll_mean"] = c_mean.ravel()
            feat["chsh_s_roll_min"] = c_min.ravel()

        return feat.loc[df.index]

    feature_frames: list[pd.DataFrame] = []
    for _, group in df.groupby("stream_id", sort=False):
        ordered = group.sort_values("session_idx")
        feat = ordered[list(cols)].copy()

        qber_s = ordered["qber"]
        feat["qber_roll_mean"] = qber_s.rolling(window=window, min_periods=1).mean()
        feat["qber_roll_std"] = qber_s.rolling(window=window, min_periods=1).std(ddof=0).fillna(0.0)
        feat["qber_roll_max"] = qber_s.rolling(window=window, min_periods=1).max()
        feat["qber_diff_1"] = qber_s.diff().fillna(0.0)
        feat["qber_ema"] = qber_s.ewm(span=window, adjust=False).mean()

        if "sifted_key_rate" in cols:
            feat["sifted_key_rate_roll_mean"] = (
                ordered["sifted_key_rate"].rolling(window=window, min_periods=1).mean()
            )
        if allow_chsh and "chsh_s" in cols:
            feat["chsh_s_roll_mean"] = ordered["chsh_s"].rolling(window=window, min_periods=1).mean()
            feat["chsh_s_roll_min"] = ordered["chsh_s"].rolling(window=window, min_periods=1).min()

        feature_frames.append(feat)

    combined = pd.concat(feature_frames, axis=0)
    return combined.loc[df.index]


class RandomForestDetector:
    """Detector 3: Scikit-learn Random Forest over causal QBER and sifted-key time-series features."""

    name: str = "random_forest"

    def __init__(
        self,
        feature_columns: Sequence[str] = PRIMARY_ML_FEATURES,
        window: int = 5,
        n_estimators: int = 120,
        target_far: float = 0.01,
        random_state: int = 42,
        allow_chsh: bool = False,
    ) -> None:
        self.feature_columns = validate_detector_feature_columns(
            feature_columns, allow_chsh=allow_chsh
        )
        self.window = window
        self.n_estimators = n_estimators
        self.target_far = target_far
        self.random_state = random_state
        self.allow_chsh = allow_chsh
        self.model: RandomForestClassifier | None = None
        self.best_params: dict[str, Any] = {}
        self.prob_threshold: float | None = None
        self.last_train_time_s: float = 0.0
        self.last_predict_time_s: float = 0.0

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> RandomForestDetector:
        """Train Random Forest on train streams and tune/calibrate on validation streams."""
        t0 = time.perf_counter()
        x_train = build_causal_rf_features(
            train_df, self.feature_columns, window=self.window, allow_chsh=self.allow_chsh
        )
        y_train = train_df["attack_active"].to_numpy(dtype=np.int8)

        x_val = build_causal_rf_features(
            val_df, self.feature_columns, window=self.window, allow_chsh=self.allow_chsh
        )
        y_val = val_df["attack_active"].to_numpy(dtype=np.int8)

        candidate_configs = [
            {"max_depth": 6, "min_samples_leaf": 5},
            {"max_depth": 10, "min_samples_leaf": 3},
        ]
        best_auc = -1.0
        best_model: RandomForestClassifier | None = None
        best_cfg: dict[str, Any] = {}
        best_val_probs: np.ndarray | None = None

        for cfg in candidate_configs:
            clf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=-1,
            )
            clf.fit(x_train, y_train)
            val_probs = clf.predict_proba(x_val)[:, 1]
            auc = float(roc_auc_score(y_val, val_probs))
            if auc > best_auc:
                best_auc = auc
                best_model = clf
                best_cfg = cfg
                best_val_probs = val_probs

        self.model = best_model
        self.best_params = {**best_cfg, "val_auc": best_auc}

        # Reuse pre-computed validation probabilities on normal validation streams
        assert best_val_probs is not None
        normal_mask = (val_df["stream_condition"] == CONDITION_NORMAL).to_numpy()
        if not np.any(normal_mask):
            raise ValueError("Validation DataFrame must contain normal validation streams.")
        self.prob_threshold = _calibrate_quantile_threshold(best_val_probs[normal_mask], self.target_far)
        self.last_train_time_s = time.perf_counter() - t0
        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return predicted attack probability aligned with ``df`` rows."""
        if self.model is None:
            raise RuntimeError("RandomForestDetector must be fitted before prediction.")
        t0 = time.perf_counter()
        x_feat = build_causal_rf_features(
            df, self.feature_columns, window=self.window, allow_chsh=self.allow_chsh
        )
        probs = self.model.predict_proba(x_feat)[:, 1]
        self.last_predict_time_s = time.perf_counter() - t0
        return probs

    def alarms_from_scores(self, scores: np.ndarray) -> np.ndarray:
        """Convert predicted probabilities to binary alarms."""
        if self.prob_threshold is None:
            raise RuntimeError("RandomForestDetector must be fitted before thresholding.")
        return (scores > self.prob_threshold).astype(np.int8)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary alarms (1 if P(attack) > calibrated threshold, else 0)."""
        return self.alarms_from_scores(self.predict_scores(df))


class _SmallCausalLSTMNet(nn.Module):
    """Lightweight unidirectional LSTM sequence classifier."""

    def __init__(self, input_size: int, hidden_size: int = 24, num_layers: int = 1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out).squeeze(-1)


class LSTMDetector:
    """Detector 4: Small causal PyTorch LSTM over observable QBER and sifted-key sequences."""

    name: str = "lstm"

    def __init__(
        self,
        feature_columns: Sequence[str] = PRIMARY_ML_FEATURES,
        hidden_size: int = 24,
        num_layers: int = 1,
        epochs: int = 40,
        patience: int = 8,
        min_delta: float = 1e-4,
        learning_rate: float = 3e-3,
        batch_size: int = 32,
        target_far: float = 0.01,
        random_state: int = 42,
        allow_chsh: bool = False,
    ) -> None:
        self.feature_columns = validate_detector_feature_columns(
            feature_columns, allow_chsh=allow_chsh
        )
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.patience = patience
        self.min_delta = min_delta
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.target_far = target_far
        self.random_state = random_state
        self.allow_chsh = allow_chsh

        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None
        self.model: _SmallCausalLSTMNet | None = None
        self.prob_threshold: float | None = None
        self.best_val_loss: float | None = None
        self.epochs_trained: int = 0
        self.last_train_time_s: float = 0.0
        self.last_predict_time_s: float = 0.0

    def _df_to_stream_sequences(
        self,
        df: pd.DataFrame,
        include_labels: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
        """Convert uniform-length streams into 3D sequence tensors and row-mapping indices."""
        cols = list(self.feature_columns)
        counts = df.groupby("stream_id", sort=False)["session_idx"].count()
        unique_lengths = counts.unique()
        if len(unique_lengths) != 1:
            raise ValueError(
                f"All streams in a batch must have uniform length, got lengths {sorted(unique_lengths)}."
            )
        seq_len = int(unique_lengths[0])
        n_streams = len(counts)
        ordered = df.sort_values(["stream_id", "session_idx"])
        x_tensor = ordered[cols].to_numpy(dtype=np.float32).reshape(n_streams, seq_len, len(cols))
        y_tensor = (
            ordered["attack_active"].to_numpy(dtype=np.float32).reshape(n_streams, seq_len)
            if include_labels
            else None
        )
        normal_stream_mask = (
            ordered["stream_condition"].to_numpy().reshape(n_streams, seq_len)[:, 0] == CONDITION_NORMAL
        )
        pos_indices = df.index.get_indexer(ordered.index)
        return x_tensor, y_tensor, normal_stream_mask, pos_indices

    def _standardize(self, x_arr: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("Scaler parameters not fitted.")
        return (x_arr - self.feature_mean) / self.feature_std

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> LSTMDetector:
        """Train small LSTM on train streams with validation early stopping and calibration."""
        t0 = time.perf_counter()
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        x_train_raw, y_train, _, _ = self._df_to_stream_sequences(train_df, include_labels=True)
        x_val_raw, y_val, val_normal_mask, _ = self._df_to_stream_sequences(val_df, include_labels=True)
        assert y_train is not None and y_val is not None and val_normal_mask is not None
        if not np.any(val_normal_mask):
            raise ValueError("Validation DataFrame must contain normal validation streams.")

        flat_train = x_train_raw.reshape(-1, x_train_raw.shape[-1])
        self.feature_mean = np.mean(flat_train, axis=0, dtype=np.float64).astype(np.float32)
        raw_std = np.std(flat_train, axis=0, dtype=np.float64).astype(np.float32)
        self.feature_std = np.where(raw_std < 1e-6, 1.0, raw_std)

        x_train = self._standardize(x_train_raw)
        x_val = self._standardize(x_val_raw)

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
            batch_size=self.batch_size,
            shuffle=True,
        )
        x_val_t = torch.from_numpy(x_val)
        y_val_t = torch.from_numpy(y_val)

        pos_count = float(np.sum(y_train == 1.0))
        neg_count = float(np.sum(y_train == 0.0))
        pos_weight_val = (neg_count / pos_count) if pos_count > 0 else 1.0
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32)
        )

        model = _SmallCausalLSTMNet(
            input_size=len(self.feature_columns),
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_val_logits: torch.Tensor | None = None
        epochs_no_improve = 0
        epochs_ran = 0

        for epoch in range(self.epochs):
            epochs_ran = epoch + 1
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(x_val_t)
                val_loss = float(criterion(val_logits, y_val_t).item())

            if val_loss < best_val_loss - self.min_delta:
                best_val_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_val_logits = val_logits.detach().clone()
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if self.patience > 0 and epochs_no_improve >= self.patience and epoch >= 9:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        self.model = model
        self.best_val_loss = best_val_loss
        self.epochs_trained = epochs_ran

        # Calibrate threshold using pre-computed logits from the best checkpoint on normal val streams
        assert best_val_logits is not None
        normal_probs = torch.sigmoid(best_val_logits[val_normal_mask]).numpy().ravel().astype(float)
        self.prob_threshold = _calibrate_quantile_threshold(normal_probs, self.target_far)
        self.last_train_time_s = time.perf_counter() - t0
        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return causal per-session predicted attack probabilities aligned with ``df``."""
        if self.model is None:
            raise RuntimeError("LSTMDetector must be fitted before prediction.")
        t0 = time.perf_counter()
        self.model.eval()

        counts = df.groupby("stream_id", sort=False)["session_idx"].count()
        if len(counts.unique()) == 1 and df.index.is_unique:
            x_raw, _, _, pos_indices = self._df_to_stream_sequences(df, include_labels=False)
            x_std = self._standardize(x_raw)
            with torch.no_grad():
                logits = self.model(torch.from_numpy(x_std))
                probs = torch.sigmoid(logits).numpy().astype(float).ravel()
            scores = np.empty(len(df), dtype=float)
            scores[pos_indices] = probs
            self.last_predict_time_s = time.perf_counter() - t0
            return scores

        scores = np.empty(len(df), dtype=float)
        cols = list(self.feature_columns)
        with torch.no_grad():
            for _, group in df.groupby("stream_id", sort=False):
                ordered = group.sort_values("session_idx")
                x_arr = ordered[cols].to_numpy(dtype=np.float32)
                x_std = self._standardize(x_arr)[np.newaxis, :, :]
                logits = self.model(torch.from_numpy(x_std)).squeeze(0)
                probs = torch.sigmoid(logits).numpy().astype(float)
                pos_indices = df.index.get_indexer(ordered.index)
                scores[pos_indices] = probs
        self.last_predict_time_s = time.perf_counter() - t0
        return scores

    def alarms_from_scores(self, scores: np.ndarray) -> np.ndarray:
        """Convert predicted probabilities to binary alarms."""
        if self.prob_threshold is None:
            raise RuntimeError("LSTMDetector must be fitted before thresholding.")
        return (scores > self.prob_threshold).astype(np.int8)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary alarms (1 if P(attack) > calibrated threshold, else 0)."""
        return self.alarms_from_scores(self.predict_scores(df))


def compute_model_cache_hash(
    protocol: str,
    dataset_hash: str,
    cfg: dict[str, Any],
) -> str:
    """Compute SHA-256 fingerprint covering dataset, split, feature, and detector configs."""
    det_cfg = cfg["detectors"]
    payload = {
        "protocol": protocol.lower(),
        "dataset_hash": dataset_hash,
        "seed": int(cfg["project"]["seed"]),
        "target_far": float(det_cfg["target_far"]),
        "split": det_cfg["split"],
        "cusum": det_cfg["cusum"],
        "random_forest": det_cfg["random_forest"],
        "lstm": det_cfg["lstm"],
        "primary_features": list(PRIMARY_ML_FEATURES),
    }
    return compute_config_hash(payload)


def save_cached_detectors(
    cache_dir: str | Path,
    protocol: str,
    model_hash: str,
    detectors: dict[str, Any],
    val_calibrated_far: dict[str, float],
    split: StreamSplit,
) -> Path:
    """Persist fitted detectors (never test predictions) with config-aware metadata."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    proto = protocol.lower()
    pkl_path = cdir / f"{proto}_detectors.pkl"
    meta_path = cdir / f"{proto}_detectors.meta.json"

    bundle = {
        "model_hash": model_hash,
        "detectors": detectors,
        "val_calibrated_far": val_calibrated_far,
        "train_streams": split.train_streams,
        "val_streams": split.val_streams,
        "test_streams": split.test_streams,
    }
    with pkl_path.open("wb") as f:
        pickle.dump(bundle, f)

    write_json(
        meta_path,
        {
            "protocol": proto,
            "model_hash": model_hash,
            "val_calibrated_far": val_calibrated_far,
            "num_train_streams": len(split.train_streams),
            "num_val_streams": len(split.val_streams),
            "num_test_streams": len(split.test_streams),
        },
    )
    return pkl_path


def load_cached_detectors(
    cache_dir: str | Path,
    protocol: str,
    expected_hash: str,
) -> dict[str, Any] | None:
    """Load cached fitted detectors if config hash matches; return None otherwise."""
    cdir = Path(cache_dir)
    proto = protocol.lower()
    pkl_path = cdir / f"{proto}_detectors.pkl"
    meta_path = cdir / f"{proto}_detectors.meta.json"

    if not pkl_path.exists():
        return None
    meta = read_json_if_exists(meta_path)
    if meta is None or meta.get("model_hash") != expected_hash:
        return None
    try:
        with pkl_path.open("rb") as f:
            bundle = pickle.load(f)
        if bundle.get("model_hash") != expected_hash:
            return None
        return bundle
    except Exception:
        return None
