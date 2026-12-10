"""Attack detection algorithms for BB84 and E91 QKD time-series streams.

Implements exactly four detectors using a common primary observable (QBER)
and strictly stream-level train/validation/test splits:
1. FixedThresholdDetector: Calibrated on normal validation streams (1% FAR target).
2. CUSUMDetector: One-sided upper CUSUM on QBER calibrated on normal validation data.
3. RandomForestDetector: Scikit-learn classifier over causal QBER and sifted-key
   time-series features, tuned using train/validation streams only.
4. LSTMDetector: Small unidirectional PyTorch LSTM over observable QBER and
   sifted-key sequences, tuned using validation streams only.

Fairness & leakage rules:
- Primary comparison uses identical observable features across BB84 and E91
  without giving ML an exclusive CHSH-feature advantage.
- Attack labels, condition names, stream IDs, attack onset/timing, and diag_*
  fields are never used as detector features.
- Test streams are never used for calibration, feature scaling, or hyperparameter tuning.
"""

from __future__ import annotations

from dataclasses import dataclass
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
        chsh_cols = {"chsh_s", "chsh_signed", "e_a1_b1", "e_a1_b3", "e_a3_b1", "e_a3_b3", "num_chsh_pairs"}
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

    train_df = df[df["stream_id"].isin(train_set)].sort_values(["stream_id", "session_idx"]).reset_index(drop=True)
    val_df = df[df["stream_id"].isin(val_set)].sort_values(["stream_id", "session_idx"]).reset_index(drop=True)
    test_df = df[df["stream_id"].isin(test_set)].sort_values(["stream_id", "session_idx"]).reset_index(drop=True)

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
    """Select normal validation streams (or attack_active == 0 if no normal stream exists)."""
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

    def fit(self, val_df: pd.DataFrame) -> FixedThresholdDetector:
        """Calibrate QBER alarm threshold on normal validation streams."""
        normal_val = _get_normal_validation_df(val_df)
        normal_scores = normal_val[self.feature_col].to_numpy(dtype=float)
        self.threshold = _calibrate_quantile_threshold(normal_scores, self.target_far)
        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw QBER scores aligned with ``df`` rows."""
        return df[self.feature_col].to_numpy(dtype=float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary alarms (1 if QBER > calibrated threshold, else 0)."""
        if self.threshold is None:
            raise RuntimeError("FixedThresholdDetector must be fitted before calling predict.")
        scores = self.predict_scores(df)
        return (scores > self.threshold).astype(np.int8)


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

    def fit(self, val_df: pd.DataFrame) -> CUSUMDetector:
        """Configure reference k and threshold h using normal validation streams."""
        normal_val = _get_normal_validation_df(val_df)
        qber_vals = normal_val[self.feature_col].to_numpy(dtype=float)
        self.baseline_mean = float(np.mean(qber_vals))
        self.baseline_std = float(np.std(qber_vals, ddof=1)) if len(qber_vals) > 1 else 0.0
        self.reference_k = self.baseline_mean + self.sigma_multiplier * self.baseline_std

        normal_cusum_scores = self.predict_scores(normal_val)
        self.threshold_h = _calibrate_quantile_threshold(normal_cusum_scores, self.target_far)
        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Compute causal one-sided CUSUM statistic S_t independently per stream."""
        if self.reference_k is None:
            raise RuntimeError("CUSUMDetector must be fitted before computing scores.")

        scores = np.empty(len(df), dtype=float)
        k = self.reference_k
        for _, group in df.groupby("stream_id", sort=False):
            ordered = group.sort_values("session_idx")
            s_val = 0.0
            stream_scores = np.empty(len(ordered), dtype=float)
            qber_arr = ordered[self.feature_col].to_numpy(dtype=float)
            for idx, q in enumerate(qber_arr):
                s_val = max(0.0, s_val + (q - k))
                stream_scores[idx] = s_val
            # Map back using positional indices inside df
            pos_indices = df.index.get_indexer(ordered.index)
            scores[pos_indices] = stream_scores
        return scores

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary alarms (1 if CUSUM statistic S_t > threshold_h, else 0)."""
        if self.threshold_h is None:
            raise RuntimeError("CUSUMDetector must be fitted before calling predict.")
        scores = self.predict_scores(df)
        return (scores > self.threshold_h).astype(np.int8)


def build_causal_rf_features(
    df: pd.DataFrame,
    base_features: Sequence[str] = PRIMARY_ML_FEATURES,
    window: int = 5,
    allow_chsh: bool = False,
) -> pd.DataFrame:
    """Build strictly causal per-stream time-series features for Random Forest.

    For each session t inside a stream, features depend only on sessions <= t:
    - Raw observable features at session t
    - Causal rolling mean, std, and max of QBER over the past ``window`` sessions
    - First-order QBER difference (qber_t - qber_{t-1}) and causal EMA of QBER
    - Causal rolling mean of sifted_key_rate (and chsh_s if allow_chsh=True)
    """
    cols = validate_detector_feature_columns(base_features, allow_chsh=allow_chsh)
    if window < 2:
        raise ValueError("window must be at least 2.")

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

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> RandomForestDetector:
        """Train Random Forest on train streams and tune/calibrate on validation streams."""
        x_train = build_causal_rf_features(
            train_df, self.feature_columns, window=self.window, allow_chsh=self.allow_chsh
        )
        y_train = train_df["attack_active"].to_numpy(dtype=np.int8)

        x_val = build_causal_rf_features(
            val_df, self.feature_columns, window=self.window, allow_chsh=self.allow_chsh
        )
        y_val = val_df["attack_active"].to_numpy(dtype=np.int8)

        # Tune depth and leaf size strictly on validation ROC-AUC
        candidate_configs = [
            {"max_depth": 6, "min_samples_leaf": 5},
            {"max_depth": 10, "min_samples_leaf": 3},
            {"max_depth": None, "min_samples_leaf": 5},
        ]
        best_auc = -1.0
        best_model: RandomForestClassifier | None = None
        best_cfg: dict[str, Any] = {}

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

        self.model = best_model
        self.best_params = {**best_cfg, "val_auc": best_auc}

        normal_val = _get_normal_validation_df(val_df)
        normal_probs = self.predict_scores(normal_val)
        self.prob_threshold = _calibrate_quantile_threshold(normal_probs, self.target_far)
        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return predicted attack probability aligned with ``df`` rows."""
        if self.model is None:
            raise RuntimeError("RandomForestDetector must be fitted before prediction.")
        x_feat = build_causal_rf_features(
            df, self.feature_columns, window=self.window, allow_chsh=self.allow_chsh
        )
        return self.model.predict_proba(x_feat)[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary alarms (1 if P(attack) > calibrated threshold, else 0)."""
        if self.prob_threshold is None:
            raise RuntimeError("RandomForestDetector must be fitted before calling predict.")
        probs = self.predict_scores(df)
        return (probs > self.prob_threshold).astype(np.int8)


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

    def _df_to_stream_sequences(
        self,
        df: pd.DataFrame,
        include_labels: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, list[np.ndarray]]:
        """Group rows into per-stream sequences ordered by ``session_idx``."""
        x_seqs: list[np.ndarray] = []
        y_seqs: list[np.ndarray] = []
        row_positions: list[np.ndarray] = []
        cols = list(self.feature_columns)

        for _, group in df.groupby("stream_id", sort=False):
            ordered = group.sort_values("session_idx")
            x_arr = ordered[cols].to_numpy(dtype=np.float32)
            x_seqs.append(x_arr)
            row_positions.append(df.index.get_indexer(ordered.index))
            if include_labels:
                y_seqs.append(ordered["attack_active"].to_numpy(dtype=np.float32))

        lengths = {len(seq) for seq in x_seqs}
        if len(lengths) != 1:
            raise ValueError(
                f"All streams in a batch must have uniform length, got lengths {sorted(lengths)}."
            )

        x_tensor = np.stack(x_seqs, axis=0)
        y_tensor = np.stack(y_seqs, axis=0) if include_labels else None
        return x_tensor, y_tensor, row_positions

    def _standardize(self, x_arr: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("Scaler parameters not fitted.")
        return (x_arr - self.feature_mean) / self.feature_std

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> LSTMDetector:
        """Train the small LSTM on train streams and tune/calibrate on validation streams."""
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        x_train_raw, y_train, _ = self._df_to_stream_sequences(train_df, include_labels=True)
        x_val_raw, y_val, _ = self._df_to_stream_sequences(val_df, include_labels=True)
        assert y_train is not None and y_val is not None

        # Fit feature standardization strictly on training data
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

        # Balance positive vs negative steps cleanly from training labels
        pos_count = float(np.sum(y_train == 1.0))
        neg_count = float(np.sum(y_train == 0.0))
        pos_weight_val = (neg_count / pos_count) if pos_count > 0 else 1.0
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))

        model = _SmallCausalLSTMNet(
            input_size=len(self.feature_columns),
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None

        for _ in range(self.epochs):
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
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        self.model = model
        self.best_val_loss = best_val_loss

        normal_val = _get_normal_validation_df(val_df)
        normal_probs = self.predict_scores(normal_val)
        self.prob_threshold = _calibrate_quantile_threshold(normal_probs, self.target_far)
        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return causal per-session predicted attack probabilities aligned with ``df``."""
        if self.model is None:
            raise RuntimeError("LSTMDetector must be fitted before prediction.")

        self.model.eval()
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
        return scores

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary alarms (1 if P(attack) > calibrated threshold, else 0)."""
        if self.prob_threshold is None:
            raise RuntimeError("LSTMDetector must be fitted before calling predict.")
        probs = self.predict_scores(df)
        return (probs > self.prob_threshold).astype(np.int8)
