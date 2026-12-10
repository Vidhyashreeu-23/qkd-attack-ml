"""Labelled session-wise time-series dataset generator for BB84 and E91.

Generates configurable streams (development=10, reduced=40, full=100) x 50
sessions per stream for each applicable protocol-condition using Qiskit Aer:
- Normal streams: sessions 0..49 are normal (p=0.02, no Eve).
- Attacked streams: sessions 0..19 are normal, sessions 20..49 have the attack active.
- Attack 4 (basis_biased_intercept_resend) is BB84-only and explicitly recorded
  as not applicable to E91 in the applicability manifest.

Optimizations:
- Pre-transpiled unique circuit templates (optimization_level=0) reused across sessions.
- Vectorized NumPy template grouping and fixed-width ASCII shot decoding.
- Optional ProcessPoolExecutor across independent condition/stream slices.
- Configuration-aware SHA-256 caching to skip redundant regeneration safely.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from qiskit_aer import AerSimulator

from src.attacks import (
    ALL_CONDITIONS,
    BB84_CONDITIONS,
    CONDITION_NORMAL,
    E91_CONDITIONS,
    NotApplicableAttackError,
    build_bb84_attack_circuit,
    build_e91_attack_circuit,
    get_condition_applicability,
    resolve_attack_spec,
    sample_intercept_plan,
)
from src.bb84 import (
    estimate_qber_and_extract_key,
    generate_random_bases,
    generate_random_bits,
    sift_keys,
)
from src.channel import build_depolarizing_noise_model
from src.e91 import (
    CHSH_TEST_PAIRS,
    DEFAULT_ALICE_ANGLES_RAD,
    DEFAULT_BOB_ANGLES_RAD,
    compute_chsh,
    compute_correlators,
    generate_random_settings,
    sift_e91_keys,
)
from src.utils import (
    compute_config_hash,
    load_config,
    read_json_if_exists,
    resolve_dataset_mode_streams,
    write_json,
)


# Detector-safe observable features ONLY (never include labels, IDs, or diag_* fields).
BB84_DETECTOR_FEATURES: tuple[str, ...] = (
    "num_pulses",
    "num_sifted_bits",
    "num_sampled_bits",
    "num_operational_bits",
    "qber",
    "sampled_z_qber",
    "sampled_x_qber",
    "basis_qber_diff",
    "sifted_key_rate",
    "operational_key_rate",
    "raw_key_rate",
)

E91_DETECTOR_FEATURES: tuple[str, ...] = (
    "num_pairs",
    "num_sifted_bits",
    "num_sampled_bits",
    "num_operational_bits",
    "num_chsh_pairs",
    "qber",
    "chsh_s",
    "chsh_signed",
    "e_a1_b1",
    "e_a1_b3",
    "e_a3_b1",
    "e_a3_b3",
    "sifted_key_rate",
    "operational_key_rate",
    "raw_key_rate",
)

LABEL_AND_ID_COLUMNS: tuple[str, ...] = (
    "protocol",
    "stream_condition",
    "session_condition",
    "stream_id",
    "stream_index",
    "session_idx",
    "is_attack_stream",
    "attack_active",
    "attack_onset",
    "protocol_accepted",
    "protocol_status",
)

DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "diag_depolarizing_prob",
    "diag_intercept_prob",
    "diag_num_intercepted",
    "diag_full_sifted_qber",
    "diag_operational_key_error_rate",
)

_EVE_MODES = ("none", "Z", "X")


@dataclass(frozen=True)
class DatasetPaths:
    """Output CSV paths for generated datasets and applicability manifest."""

    bb84_csv: Path
    e91_csv: Path
    applicability_csv: Path


def get_detector_feature_columns(protocol: str) -> tuple[str, ...]:
    """Return the detector-safe observable feature columns for ``protocol``."""
    proto = protocol.lower()
    if proto == "bb84":
        return BB84_DETECTOR_FEATURES
    if proto == "e91":
        return E91_DETECTOR_FEATURES
    raise ValueError(f"Unknown protocol {protocol!r}; expected 'bb84' or 'e91'.")


def extract_detector_features(df: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """Return a clean DataFrame of detector input features without labels or diagnostics."""
    feature_cols = list(get_detector_feature_columns(protocol))
    forbidden = set(LABEL_AND_ID_COLUMNS) | set(DIAGNOSTIC_COLUMNS)
    overlap = forbidden.intersection(feature_cols)
    if overlap:
        raise RuntimeError(f"Detector features overlapped forbidden columns: {overlap}")
    return df[feature_cols].copy()


def _safe_sampled_basis_qber(
    alice_sampled: np.ndarray,
    bob_sampled: np.ndarray,
    sampled_bases: np.ndarray,
    target_basis: str,
    fallback_qber: float,
) -> float:
    mask = sampled_bases == target_basis
    if not np.any(mask):
        return fallback_qber
    return float(np.mean(alice_sampled[mask] != bob_sampled[mask]))


def _build_bb84_template_circuits() -> dict[tuple[int, str, str, str], Any]:
    """Pre-build all 24 unique BB84 pulse circuits keyed by (bit, a_basis, b_basis, eve_mode)."""
    templates = {}
    for a_bit in (0, 1):
        for a_basis in ("Z", "X"):
            for b_basis in ("Z", "X"):
                templates[(a_bit, a_basis, b_basis, "none")] = build_bb84_attack_circuit(
                    a_bit, a_basis, b_basis, intercept=False, eve_basis=None
                )
                for e_basis in ("Z", "X"):
                    templates[(a_bit, a_basis, b_basis, e_basis)] = build_bb84_attack_circuit(
                        a_bit, a_basis, b_basis, intercept=True, eve_basis=e_basis
                    )
    return templates


def _build_e91_template_circuits(
    alice_angles_rad: tuple[float, float, float],
    bob_angles_rad: tuple[float, float, float],
) -> dict[tuple[int, int, str], Any]:
    """Pre-build all 27 unique E91 Bell-pair circuits keyed by (a_idx, b_idx, eve_mode)."""
    templates = {}
    for a_idx in range(3):
        for b_idx in range(3):
            templates[(a_idx, b_idx, "none")] = build_e91_attack_circuit(
                alice_angles_rad[a_idx], bob_angles_rad[b_idx], intercept=False, eve_basis=None
            )
            for e_basis in ("Z", "X"):
                templates[(a_idx, b_idx, e_basis)] = build_e91_attack_circuit(
                    alice_angles_rad[a_idx],
                    bob_angles_rad[b_idx],
                    intercept=True,
                    eve_basis=e_basis,
                )
    return templates


def _transpile_template_dict(
    templates: dict[Any, Any],
    simulator: AerSimulator,
) -> dict[Any, Any]:
    """Return Aer-native template circuits directly (avoids decomposing h/ry into 3-gate rz-sx-rz)."""
    _ = simulator
    return templates


def _bb84_code_to_key(code: int) -> tuple[int, str, str, str]:
    a_bit = code // 12
    rem = code % 12
    a_b = "Z" if (rem // 6) == 0 else "X"
    rem2 = rem % 6
    b_b = "Z" if (rem2 // 3) == 0 else "X"
    e_mode = _EVE_MODES[rem2 % 3]
    return (a_bit, a_b, b_b, e_mode)


def _e91_code_to_key(code: int) -> tuple[int, int, str]:
    a_idx = code // 9
    rem = code % 9
    b_idx = rem // 3
    e_mode = _EVE_MODES[rem % 3]
    return (a_idx, b_idx, e_mode)


def _simulate_bb84_condition_slice(
    condition: str,
    stream_start: int,
    stream_end: int,
    sessions_per_stream: int,
    attack_onset: int,
    num_pulses: int,
    qber_sample_fraction: float,
    qber_abort_threshold: float,
    baseline_depolarizing_prob: float,
    strong_depolarizing_prob: float,
    partial_intercept_prob: float,
    basis_biased_z_prob: float,
    seed: int,
    transpiled_by_prob: dict[float, dict[tuple[int, str, str, str], Any]],
    simulators: dict[float, AerSimulator],
) -> list[dict[str, Any]]:
    """Simulate a contiguous slice of BB84 streams for one condition with vectorized grouping."""
    is_attack_stream = condition != CONDITION_NORMAL
    effective_onset = attack_onset if is_attack_stream else -1
    cond_offset = BB84_CONDITIONS.index(condition) * 100_000

    n_slice_streams = stream_end - stream_start
    total_sessions = n_slice_streams * sessions_per_stream
    total_pulses = total_sessions * num_pulses

    alice_bits_all = np.empty((total_sessions, num_pulses), dtype=np.int8)
    alice_bases_all = np.empty((total_sessions, num_pulses), dtype="<U1")
    bob_bases_all = np.empty((total_sessions, num_pulses), dtype="<U1")
    bob_bits_all = np.empty((total_sessions, num_pulses), dtype=np.int8)
    intercept_counts = np.empty(total_sessions, dtype=np.int32)
    session_meta: list[dict[str, Any]] = []

    # Encode (depol_idx, template_code) per pulse across the entire slice in NumPy
    depol_probs = sorted(simulators.keys())
    prob_to_idx = {p: i for i, p in enumerate(depol_probs)}
    global_codes = np.empty(total_pulses, dtype=np.int32)

    s_cursor = 0
    for stream_idx in range(stream_start, stream_end):
        stream_id = f"bb84__{condition}__stream_{stream_idx:03d}"
        for session_idx in range(sessions_per_stream):
            attack_active = is_attack_stream and (session_idx >= attack_onset)
            session_cond = condition if attack_active else CONDITION_NORMAL
            spec = resolve_attack_spec(
                protocol="bb84",
                condition=session_cond,
                baseline_depolarizing_prob=baseline_depolarizing_prob,
                strong_depolarizing_prob=strong_depolarizing_prob,
                partial_intercept_prob=partial_intercept_prob,
                basis_biased_z_prob=basis_biased_z_prob,
            )

            session_seed = seed + cond_offset + stream_idx * 1000 + session_idx
            rng = np.random.default_rng(session_seed)
            a_bits = generate_random_bits(num_pulses, rng)
            a_bases = generate_random_bases(num_pulses, rng)
            b_bases = generate_random_bases(num_pulses, rng)
            intercept_mask, eve_bases = sample_intercept_plan(
                num_pulses, spec.intercept_prob, spec.eve_z_basis_prob, rng
            )

            alice_bits_all[s_cursor] = a_bits
            alice_bases_all[s_cursor] = a_bases
            bob_bases_all[s_cursor] = b_bases
            intercept_counts[s_cursor] = int(np.sum(intercept_mask))

            a_b_int = (a_bases == "X").astype(np.int32)
            b_b_int = (b_bases == "X").astype(np.int32)
            e_int = np.zeros(num_pulses, dtype=np.int32)
            if np.any(intercept_mask):
                e_int[intercept_mask] = np.where(eve_bases[intercept_mask] == "Z", 1, 2)
            t_codes = a_bits.astype(np.int32) * 12 + a_b_int * 6 + b_b_int * 3 + e_int
            d_idx = prob_to_idx[spec.depolarizing_prob]
            start_p = s_cursor * num_pulses
            global_codes[start_p : start_p + num_pulses] = d_idx * 24 + t_codes

            session_meta.append(
                {
                    "stream_id": stream_id,
                    "stream_idx": stream_idx,
                    "session_idx": session_idx,
                    "attack_active": int(attack_active),
                    "session_cond": session_cond,
                    "spec": spec,
                    "rng": rng,
                }
            )
            s_cursor += 1

    # Vectorized grouping via argsort across the slice
    order = np.argsort(global_codes, kind="mergesort")
    sorted_codes = global_codes[order]
    unique_codes, split_starts, counts = np.unique(
        sorted_codes, return_index=True, return_counts=True
    )

    flat_bob = bob_bits_all.ravel()
    for code_val, start_pos, shot_count in zip(unique_codes, split_starts, counts):
        d_idx = int(code_val) // 24
        t_code = int(code_val) % 24
        depol_prob = depol_probs[d_idx]
        tkey = _bb84_code_to_key(t_code)
        sim = simulators[depol_prob]
        qc_t = transpiled_by_prob[depol_prob][tkey]
        memory = sim.run(qc_t, shots=int(shot_count), memory=True).result().get_memory()
        # Fixed-width "<eve> <bob>" (3 ASCII bytes) -> byte 2 is Bob's bit
        raw_bytes = np.asarray(memory, dtype="S3").view(np.uint8).reshape(-1, 3)
        bob_outcomes = (raw_bytes[:, 2] - 48).astype(np.int8)
        flat_bob[order[start_pos : start_pos + shot_count]] = bob_outcomes

    rows: list[dict[str, Any]] = []
    for idx_s, meta in enumerate(session_meta):
        spec = meta["spec"]
        rng = meta["rng"]
        a_bits = alice_bits_all[idx_s]
        a_bases = alice_bases_all[idx_s]
        b_bases = bob_bases_all[idx_s]
        b_bits = bob_bits_all[idx_s]

        sifted_indices, alice_sifted, bob_sifted = sift_keys(a_bits, a_bases, b_bits, b_bases)
        num_sifted = len(sifted_indices)
        sifted_bases = a_bases[sifted_indices]

        qber, sampled_pos, op_pos, alice_op, bob_op = estimate_qber_and_extract_key(
            alice_sifted=alice_sifted,
            bob_sifted=bob_sifted,
            sample_fraction=qber_sample_fraction,
            rng=rng,
        )

        num_sampled = len(sampled_pos)
        num_remaining = len(op_pos)
        accepted = bool(num_sampled > 0 and num_remaining > 0 and qber <= qber_abort_threshold)
        sifted_key_rate = num_sifted / num_pulses
        raw_key_rate = num_remaining / num_pulses
        num_operational_bits = num_remaining if accepted else 0
        operational_key_rate = raw_key_rate if accepted else 0.0

        if num_sampled > 0:
            a_samp = alice_sifted[sampled_pos]
            b_samp = bob_sifted[sampled_pos]
            b_samp_bases = sifted_bases[sampled_pos]
            sampled_z_qber = _safe_sampled_basis_qber(a_samp, b_samp, b_samp_bases, "Z", qber)
            sampled_x_qber = _safe_sampled_basis_qber(a_samp, b_samp, b_samp_bases, "X", qber)
        else:
            sampled_z_qber = qber
            sampled_x_qber = qber

        full_sifted_qber = float(np.mean(alice_sifted != bob_sifted)) if num_sifted > 0 else 0.0
        op_key_err = float(np.mean(alice_op != bob_op)) if num_remaining > 0 else 0.0

        rows.append(
            {
                "protocol": "bb84",
                "stream_condition": condition,
                "session_condition": meta["session_cond"],
                "stream_id": meta["stream_id"],
                "stream_index": meta["stream_idx"],
                "session_idx": meta["session_idx"],
                "is_attack_stream": int(is_attack_stream),
                "attack_active": meta["attack_active"],
                "attack_onset": effective_onset,
                "protocol_accepted": int(accepted),
                "protocol_status": "accepted" if accepted else "rejected",
                "num_pulses": num_pulses,
                "num_sifted_bits": num_sifted,
                "num_sampled_bits": num_sampled,
                "num_operational_bits": num_operational_bits,
                "qber": qber,
                "sampled_z_qber": sampled_z_qber,
                "sampled_x_qber": sampled_x_qber,
                "basis_qber_diff": abs(sampled_x_qber - sampled_z_qber),
                "sifted_key_rate": sifted_key_rate,
                "operational_key_rate": operational_key_rate,
                "raw_key_rate": raw_key_rate,
                "diag_depolarizing_prob": spec.depolarizing_prob,
                "diag_intercept_prob": spec.intercept_prob,
                "diag_num_intercepted": int(intercept_counts[idx_s]),
                "diag_full_sifted_qber": full_sifted_qber,
                "diag_operational_key_error_rate": op_key_err,
            }
        )
    return rows


def _simulate_e91_condition_slice(
    condition: str,
    stream_start: int,
    stream_end: int,
    sessions_per_stream: int,
    attack_onset: int,
    num_pairs: int,
    qber_sample_fraction: float,
    chsh_threshold: float,
    baseline_depolarizing_prob: float,
    strong_depolarizing_prob: float,
    partial_intercept_prob: float,
    seed: int,
    transpiled_by_prob: dict[float, dict[tuple[int, int, str], Any]],
    simulators: dict[float, AerSimulator],
) -> list[dict[str, Any]]:
    """Simulate a contiguous slice of E91 streams for one condition with vectorized grouping."""
    if condition not in E91_CONDITIONS:
        raise NotApplicableAttackError(f"Condition {condition!r} is not applicable to E91.")

    is_attack_stream = condition != CONDITION_NORMAL
    effective_onset = attack_onset if is_attack_stream else -1
    cond_offset = 500_000 + E91_CONDITIONS.index(condition) * 100_000

    n_slice_streams = stream_end - stream_start
    total_sessions = n_slice_streams * sessions_per_stream
    total_pairs = total_sessions * num_pairs

    alice_settings_all = np.empty((total_sessions, num_pairs), dtype=np.int8)
    bob_settings_all = np.empty((total_sessions, num_pairs), dtype=np.int8)
    alice_bits_all = np.empty((total_sessions, num_pairs), dtype=np.int8)
    bob_bits_all = np.empty((total_sessions, num_pairs), dtype=np.int8)
    intercept_counts = np.empty(total_sessions, dtype=np.int32)
    session_meta: list[dict[str, Any]] = []

    depol_probs = sorted(simulators.keys())
    prob_to_idx = {p: i for i, p in enumerate(depol_probs)}
    global_codes = np.empty(total_pairs, dtype=np.int32)

    s_cursor = 0
    for stream_idx in range(stream_start, stream_end):
        stream_id = f"e91__{condition}__stream_{stream_idx:03d}"
        for session_idx in range(sessions_per_stream):
            attack_active = is_attack_stream and (session_idx >= attack_onset)
            session_cond = condition if attack_active else CONDITION_NORMAL
            spec = resolve_attack_spec(
                protocol="e91",
                condition=session_cond,
                baseline_depolarizing_prob=baseline_depolarizing_prob,
                strong_depolarizing_prob=strong_depolarizing_prob,
                partial_intercept_prob=partial_intercept_prob,
            )

            session_seed = seed + cond_offset + stream_idx * 1000 + session_idx
            rng = np.random.default_rng(session_seed)
            a_set = generate_random_settings(num_pairs, rng, num_settings=3)
            b_set = generate_random_settings(num_pairs, rng, num_settings=3)
            intercept_mask, eve_bases = sample_intercept_plan(
                num_pairs, spec.intercept_prob, spec.eve_z_basis_prob, rng
            )

            alice_settings_all[s_cursor] = a_set
            bob_settings_all[s_cursor] = b_set
            intercept_counts[s_cursor] = int(np.sum(intercept_mask))

            e_int = np.zeros(num_pairs, dtype=np.int32)
            if np.any(intercept_mask):
                e_int[intercept_mask] = np.where(eve_bases[intercept_mask] == "Z", 1, 2)
            t_codes = a_set.astype(np.int32) * 9 + b_set.astype(np.int32) * 3 + e_int
            d_idx = prob_to_idx[spec.depolarizing_prob]
            start_p = s_cursor * num_pairs
            global_codes[start_p : start_p + num_pairs] = d_idx * 27 + t_codes

            session_meta.append(
                {
                    "stream_id": stream_id,
                    "stream_idx": stream_idx,
                    "session_idx": session_idx,
                    "attack_active": int(attack_active),
                    "session_cond": session_cond,
                    "spec": spec,
                    "rng": rng,
                }
            )
            s_cursor += 1

    order = np.argsort(global_codes, kind="mergesort")
    sorted_codes = global_codes[order]
    unique_codes, split_starts, counts = np.unique(
        sorted_codes, return_index=True, return_counts=True
    )

    flat_alice = alice_bits_all.ravel()
    flat_bob = bob_bits_all.ravel()
    for code_val, start_pos, shot_count in zip(unique_codes, split_starts, counts):
        d_idx = int(code_val) // 27
        t_code = int(code_val) % 27
        depol_prob = depol_probs[d_idx]
        tkey = _e91_code_to_key(t_code)
        sim = simulators[depol_prob]
        qc_t = transpiled_by_prob[depol_prob][tkey]
        memory = sim.run(qc_t, shots=int(shot_count), memory=True).result().get_memory()
        # Fixed-width "<eve> <bob> <alice>" (5 ASCII bytes)
        raw_bytes = np.asarray(memory, dtype="S5").view(np.uint8).reshape(-1, 5)
        bob_outcomes = (raw_bytes[:, 2] - 48).astype(np.int8)
        alice_outcomes = (raw_bytes[:, 4] - 48).astype(np.int8)
        target_idx = order[start_pos : start_pos + shot_count]
        flat_bob[target_idx] = bob_outcomes
        flat_alice[target_idx] = alice_outcomes

    rows: list[dict[str, Any]] = []
    for idx_s, meta in enumerate(session_meta):
        spec = meta["spec"]
        rng = meta["rng"]
        a_set = alice_settings_all[idx_s]
        b_set = bob_settings_all[idx_s]
        a_bits = alice_bits_all[idx_s]
        b_bits = bob_bits_all[idx_s]

        correlators, pair_counts = compute_correlators(a_set, b_set, a_bits, b_bits)
        chsh_s, chsh_signed = compute_chsh(correlators)
        num_chsh_pairs = sum(pair_counts[pair] for pair in CHSH_TEST_PAIRS)

        sifted_indices, alice_sifted, bob_sifted = sift_e91_keys(a_set, b_set, a_bits, b_bits)
        num_sifted = len(sifted_indices)

        qber, sampled_pos, op_pos, alice_op, bob_op = estimate_qber_and_extract_key(
            alice_sifted=alice_sifted,
            bob_sifted=bob_sifted,
            sample_fraction=qber_sample_fraction,
            rng=rng,
        )

        num_sampled = len(sampled_pos)
        num_remaining = len(op_pos)
        accepted = bool(num_remaining > 0 and chsh_s > chsh_threshold)
        sifted_key_rate = num_sifted / num_pairs
        raw_key_rate = num_remaining / num_pairs
        num_operational_bits = num_remaining if accepted else 0
        operational_key_rate = raw_key_rate if accepted else 0.0

        full_sifted_qber = float(np.mean(alice_sifted != bob_sifted)) if num_sifted > 0 else 0.0
        op_key_err = float(np.mean(alice_op != bob_op)) if num_remaining > 0 else 0.0

        rows.append(
            {
                "protocol": "e91",
                "stream_condition": condition,
                "session_condition": meta["session_cond"],
                "stream_id": meta["stream_id"],
                "stream_index": meta["stream_idx"],
                "session_idx": meta["session_idx"],
                "is_attack_stream": int(is_attack_stream),
                "attack_active": meta["attack_active"],
                "attack_onset": effective_onset,
                "protocol_accepted": int(accepted),
                "protocol_status": "accepted" if accepted else "rejected",
                "num_pairs": num_pairs,
                "num_sifted_bits": num_sifted,
                "num_sampled_bits": num_sampled,
                "num_operational_bits": num_operational_bits,
                "num_chsh_pairs": num_chsh_pairs,
                "qber": qber,
                "chsh_s": chsh_s,
                "chsh_signed": chsh_signed,
                "e_a1_b1": correlators[(0, 0)],
                "e_a1_b3": correlators[(0, 2)],
                "e_a3_b1": correlators[(2, 0)],
                "e_a3_b3": correlators[(2, 2)],
                "sifted_key_rate": sifted_key_rate,
                "operational_key_rate": operational_key_rate,
                "raw_key_rate": raw_key_rate,
                "diag_depolarizing_prob": spec.depolarizing_prob,
                "diag_intercept_prob": spec.intercept_prob,
                "diag_num_intercepted": int(intercept_counts[idx_s]),
                "diag_full_sifted_qber": full_sifted_qber,
                "diag_operational_key_error_rate": op_key_err,
            }
        )
    return rows


def _bb84_worker(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Top-level picklable worker executing one BB84 (condition, stream_slice)."""
    seed = int(params["seed"])
    threads = int(params["aer_threads"])
    p_base = float(params["baseline_depolarizing_prob"])
    p_strong = float(params["strong_depolarizing_prob"])
    task_offset = int(params["task_offset"])

    simulators = {
        p_base: AerSimulator(
            noise_model=build_depolarizing_noise_model(p_base),
            seed_simulator=seed + task_offset,
            max_parallel_threads=threads,
            max_parallel_shots=threads,
        ),
        p_strong: AerSimulator(
            noise_model=build_depolarizing_noise_model(p_strong),
            seed_simulator=seed + task_offset + 1,
            max_parallel_threads=threads,
            max_parallel_shots=threads,
        ),
    }
    raw_templates = _build_bb84_template_circuits()
    transpiled_by_prob = {
        prob: _transpile_template_dict(raw_templates, sim) for prob, sim in simulators.items()
    }
    return _simulate_bb84_condition_slice(
        condition=params["condition"],
        stream_start=params["stream_start"],
        stream_end=params["stream_end"],
        sessions_per_stream=params["sessions_per_stream"],
        attack_onset=params["attack_onset"],
        num_pulses=params["num_pulses"],
        qber_sample_fraction=params["qber_sample_fraction"],
        qber_abort_threshold=params["qber_abort_threshold"],
        baseline_depolarizing_prob=p_base,
        strong_depolarizing_prob=p_strong,
        partial_intercept_prob=params["partial_intercept_prob"],
        basis_biased_z_prob=params["basis_biased_z_prob"],
        seed=seed,
        transpiled_by_prob=transpiled_by_prob,
        simulators=simulators,
    )


def _e91_worker(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Top-level picklable worker executing one E91 (condition, stream_slice)."""
    seed = int(params["seed"])
    threads = int(params["aer_threads"])
    p_base = float(params["baseline_depolarizing_prob"])
    p_strong = float(params["strong_depolarizing_prob"])
    task_offset = int(params["task_offset"])

    simulators = {
        p_base: AerSimulator(
            noise_model=build_depolarizing_noise_model(p_base),
            seed_simulator=seed + task_offset,
            max_parallel_threads=threads,
            max_parallel_shots=threads,
        ),
        p_strong: AerSimulator(
            noise_model=build_depolarizing_noise_model(p_strong),
            seed_simulator=seed + task_offset + 1,
            max_parallel_threads=threads,
            max_parallel_shots=threads,
        ),
    }
    raw_templates = _build_e91_template_circuits(
        params["alice_angles_rad"], params["bob_angles_rad"]
    )
    transpiled_by_prob = {
        prob: _transpile_template_dict(raw_templates, sim) for prob, sim in simulators.items()
    }
    return _simulate_e91_condition_slice(
        condition=params["condition"],
        stream_start=params["stream_start"],
        stream_end=params["stream_end"],
        sessions_per_stream=params["sessions_per_stream"],
        attack_onset=params["attack_onset"],
        num_pairs=params["num_pairs"],
        qber_sample_fraction=params["qber_sample_fraction"],
        chsh_threshold=params["chsh_threshold"],
        baseline_depolarizing_prob=p_base,
        strong_depolarizing_prob=p_strong,
        partial_intercept_prob=params["partial_intercept_prob"],
        seed=seed,
        transpiled_by_prob=transpiled_by_prob,
        simulators=simulators,
    )


def _plan_stream_slices(num_streams: int, max_slice: int) -> list[tuple[int, int]]:
    return [(start, min(num_streams, start + max_slice)) for start in range(0, num_streams, max_slice)]


def build_applicability_manifest(
    num_streams: int,
    sessions_per_stream: int,
) -> pd.DataFrame:
    """Create explicit dataset applicability table documenting E91 Attack 4 exclusion."""
    records = []
    for protocol in ("bb84", "e91"):
        for condition in ALL_CONDITIONS:
            info = get_condition_applicability(protocol, condition)
            applicable = bool(info["applicable"])
            records.append(
                {
                    "protocol": protocol,
                    "condition": condition,
                    "applicable": applicable,
                    "num_streams": num_streams if applicable else 0,
                    "sessions_per_stream": sessions_per_stream if applicable else 0,
                    "total_sessions": (num_streams * sessions_per_stream) if applicable else 0,
                    "reason": info["reason"],
                }
            )
    return pd.DataFrame(records)


def generate_bb84_dataset(
    num_streams: int = 100,
    sessions_per_stream: int = 50,
    attack_onset: int = 20,
    num_pulses: int = 1024,
    qber_sample_fraction: float = 0.5,
    qber_abort_threshold: float = 0.11,
    baseline_depolarizing_prob: float = 0.02,
    strong_depolarizing_prob: float = 0.10,
    partial_intercept_prob: float = 0.20,
    basis_biased_z_prob: float = 0.80,
    seed: int = 42,
    conditions: tuple[str, ...] = BB84_CONDITIONS,
    parallel: bool = True,
    max_workers: int = 6,
    aer_threads_per_worker: int = 2,
) -> pd.DataFrame:
    """Generate the labelled BB84 time-series dataset across all applicable conditions."""
    slice_size = 25 if num_streams >= 25 else num_streams
    tasks: list[dict[str, Any]] = []
    for cond in conditions:
        cond_idx = BB84_CONDITIONS.index(cond)
        for s_start, s_end in _plan_stream_slices(num_streams, slice_size):
            tasks.append(
                {
                    "condition": cond,
                    "stream_start": s_start,
                    "stream_end": s_end,
                    "sessions_per_stream": sessions_per_stream,
                    "attack_onset": attack_onset,
                    "num_pulses": num_pulses,
                    "qber_sample_fraction": qber_sample_fraction,
                    "qber_abort_threshold": qber_abort_threshold,
                    "baseline_depolarizing_prob": baseline_depolarizing_prob,
                    "strong_depolarizing_prob": strong_depolarizing_prob,
                    "partial_intercept_prob": partial_intercept_prob,
                    "basis_biased_z_prob": basis_biased_z_prob,
                    "seed": seed,
                    "aer_threads": aer_threads_per_worker if parallel else 0,
                    "task_offset": cond_idx * 1000 + s_start * 10,
                }
            )

    all_rows: list[dict[str, Any]] = []
    if parallel and max_workers > 1 and len(tasks) > 1 and num_streams >= 4:
        with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            for chunk_rows in pool.map(_bb84_worker, tasks):
                all_rows.extend(chunk_rows)
    else:
        for task in tasks:
            all_rows.extend(_bb84_worker(task))

    return pd.DataFrame(all_rows)


def generate_e91_dataset(
    num_streams: int = 100,
    sessions_per_stream: int = 50,
    attack_onset: int = 20,
    num_pairs: int = 1024,
    qber_sample_fraction: float = 0.5,
    chsh_threshold: float = 2.0,
    baseline_depolarizing_prob: float = 0.02,
    strong_depolarizing_prob: float = 0.10,
    partial_intercept_prob: float = 0.20,
    alice_angles_rad: tuple[float, float, float] = DEFAULT_ALICE_ANGLES_RAD,
    bob_angles_rad: tuple[float, float, float] = DEFAULT_BOB_ANGLES_RAD,
    seed: int = 42,
    conditions: tuple[str, ...] = E91_CONDITIONS,
    parallel: bool = True,
    max_workers: int = 6,
    aer_threads_per_worker: int = 2,
) -> pd.DataFrame:
    """Generate the labelled E91 time-series dataset across applicable conditions."""
    slice_size = 25 if num_streams >= 25 else num_streams
    tasks: list[dict[str, Any]] = []
    for cond in conditions:
        cond_idx = E91_CONDITIONS.index(cond)
        for s_start, s_end in _plan_stream_slices(num_streams, slice_size):
            tasks.append(
                {
                    "condition": cond,
                    "stream_start": s_start,
                    "stream_end": s_end,
                    "sessions_per_stream": sessions_per_stream,
                    "attack_onset": attack_onset,
                    "num_pairs": num_pairs,
                    "qber_sample_fraction": qber_sample_fraction,
                    "chsh_threshold": chsh_threshold,
                    "baseline_depolarizing_prob": baseline_depolarizing_prob,
                    "strong_depolarizing_prob": strong_depolarizing_prob,
                    "partial_intercept_prob": partial_intercept_prob,
                    "alice_angles_rad": alice_angles_rad,
                    "bob_angles_rad": bob_angles_rad,
                    "seed": seed,
                    "aer_threads": aer_threads_per_worker if parallel else 0,
                    "task_offset": 50_000 + cond_idx * 1000 + s_start * 10,
                }
            )

    all_rows: list[dict[str, Any]] = []
    if parallel and max_workers > 1 and len(tasks) > 1 and num_streams >= 4:
        with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            for chunk_rows in pool.map(_e91_worker, tasks):
                all_rows.extend(chunk_rows)
    else:
        for task in tasks:
            all_rows.extend(_e91_worker(task))

    return pd.DataFrame(all_rows)


def compute_dataset_cache_hash(
    protocol: str,
    cfg: dict[str, Any],
    num_streams: int,
    sessions_per_stream: int,
    num_signals: int,
) -> str:
    """Compute configuration-aware SHA-256 hash for BB84 or E91 dataset caching."""
    ds_cfg = cfg["dataset"]
    chan_cfg = cfg["channel"]
    atk_cfg = cfg["attacks"]
    proto = protocol.lower()

    payload: dict[str, Any] = {
        "protocol": proto,
        "seed": int(cfg["project"]["seed"]),
        "num_streams": int(num_streams),
        "sessions_per_stream": int(sessions_per_stream),
        "attack_onset_session": int(ds_cfg["attack_onset_session"]),
        "num_signals": int(num_signals),
        "baseline_depolarizing_prob": float(chan_cfg["baseline_depolarizing_prob"]),
        "strong_depolarizing_prob": float(chan_cfg["strong_depolarizing_prob"]),
        "partial_intercept_prob": float(atk_cfg["partial_intercept_prob"]),
    }
    if proto == "bb84":
        bb84_cfg = cfg["protocols"]["bb84"]
        payload.update(
            {
                "conditions": list(BB84_CONDITIONS),
                "qber_sample_fraction": float(bb84_cfg["qber_sample_fraction"]),
                "qber_abort_threshold": float(bb84_cfg["qber_abort_threshold"]),
                "basis_biased_z_prob": float(atk_cfg["basis_biased_z_prob"]),
                "basis_biased_x_prob": float(atk_cfg.get("basis_biased_x_prob", 0.20)),
            }
        )
    elif proto == "e91":
        e91_cfg = cfg["protocols"]["e91"]
        payload.update(
            {
                "conditions": list(E91_CONDITIONS),
                "qber_sample_fraction": float(e91_cfg["qber_sample_fraction"]),
                "chsh_threshold": float(e91_cfg["chsh_threshold"]),
                "alice_angles_deg": list(e91_cfg["alice_angles_deg"]),
                "bob_angles_deg": list(e91_cfg["bob_angles_deg"]),
            }
        )
    else:
        raise ValueError(f"Unknown protocol: {protocol!r}")
    return compute_config_hash(payload)


def _load_cached_csv_if_valid(
    csv_path: Path,
    expected_hash: str,
    expected_rows: int,
) -> pd.DataFrame | None:
    meta_path = csv_path.with_suffix(".meta.json")
    if not csv_path.exists():
        return None
    meta = read_json_if_exists(meta_path)
    if meta is None or meta.get("config_hash") != expected_hash:
        return None
    if int(meta.get("row_count", -1)) != expected_rows:
        return None
    df = pd.read_csv(csv_path)
    if len(df) != expected_rows:
        return None
    return df


def generate_and_save_datasets(
    config_path: str | Path = "config.yaml",
    mode: str | None = None,
    num_streams: int | None = None,
    sessions_per_stream: int | None = None,
    num_signals: int | None = None,
    output_dir: str | Path | None = None,
    force_regenerate: bool = False,
    parallel: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DatasetPaths]:
    """Generate (or load valid cached) BB84, E91, and applicability CSV datasets."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    ds_cfg = cfg["dataset"]
    bb84_cfg = cfg["protocols"]["bb84"]
    e91_cfg = cfg["protocols"]["e91"]
    chan_cfg = cfg["channel"]
    atk_cfg = cfg["attacks"]
    exec_cfg = cfg.get("execution", {})

    _, n_streams = resolve_dataset_mode_streams(cfg, mode=mode, num_streams_override=num_streams)
    n_sessions = int(
        sessions_per_stream if sessions_per_stream is not None else ds_cfg["sessions_per_stream"]
    )
    onset = int(ds_cfg["attack_onset_session"])

    bb84_pulses = int(num_signals if num_signals is not None else bb84_cfg["num_pulses"])
    e91_pairs = int(num_signals if num_signals is not None else e91_cfg["num_pairs"])

    use_parallel = bool(exec_cfg.get("parallel", True) if parallel is None else parallel)
    max_workers = int(exec_cfg.get("max_workers", 6))
    aer_threads = int(exec_cfg.get("aer_threads_per_worker", 2))

    if output_dir is not None:
        base = Path(output_dir)
        paths = DatasetPaths(
            bb84_csv=base / "bb84_dataset.csv",
            e91_csv=base / "e91_dataset.csv",
            applicability_csv=base / "dataset_applicability.csv",
        )
    else:
        paths = DatasetPaths(
            bb84_csv=Path(ds_cfg["bb84_csv"]),
            e91_csv=Path(ds_cfg["e91_csv"]),
            applicability_csv=Path(ds_cfg["applicability_csv"]),
        )

    bb84_hash = compute_dataset_cache_hash("bb84", cfg, n_streams, n_sessions, bb84_pulses)
    e91_hash = compute_dataset_cache_hash("e91", cfg, n_streams, n_sessions, e91_pairs)
    expected_bb84_rows = len(BB84_CONDITIONS) * n_streams * n_sessions
    expected_e91_rows = len(E91_CONDITIONS) * n_streams * n_sessions

    bb84_df = (
        None
        if force_regenerate
        else _load_cached_csv_if_valid(paths.bb84_csv, bb84_hash, expected_bb84_rows)
    )
    e91_df = (
        None
        if force_regenerate
        else _load_cached_csv_if_valid(paths.e91_csv, e91_hash, expected_e91_rows)
    )

    alice_rad = tuple(math.radians(a) for a in e91_cfg["alice_angles_deg"])
    bob_rad = tuple(math.radians(b) for b in e91_cfg["bob_angles_deg"])

    # If parallel is enabled and both BB84 and E91 need generation, combine all slice tasks
    # into a single ProcessPoolExecutor so all workers stay busy across both protocols!
    if bb84_df is None and e91_df is None and use_parallel and max_workers > 1 and n_streams >= 4:
        slice_size = 25 if n_streams >= 25 else n_streams
        bb84_tasks: list[dict[str, Any]] = []
        for cond in BB84_CONDITIONS:
            cond_idx = BB84_CONDITIONS.index(cond)
            for s_start, s_end in _plan_stream_slices(n_streams, slice_size):
                bb84_tasks.append(
                    {
                        "condition": cond,
                        "stream_start": s_start,
                        "stream_end": s_end,
                        "sessions_per_stream": n_sessions,
                        "attack_onset": onset,
                        "num_pulses": bb84_pulses,
                        "qber_sample_fraction": float(bb84_cfg["qber_sample_fraction"]),
                        "qber_abort_threshold": float(bb84_cfg["qber_abort_threshold"]),
                        "baseline_depolarizing_prob": float(chan_cfg["baseline_depolarizing_prob"]),
                        "strong_depolarizing_prob": float(chan_cfg["strong_depolarizing_prob"]),
                        "partial_intercept_prob": float(atk_cfg["partial_intercept_prob"]),
                        "basis_biased_z_prob": float(atk_cfg["basis_biased_z_prob"]),
                        "seed": seed,
                        "aer_threads": aer_threads,
                        "task_offset": cond_idx * 1000 + s_start * 10,
                    }
                )
        e91_tasks: list[dict[str, Any]] = []
        for cond in E91_CONDITIONS:
            cond_idx = E91_CONDITIONS.index(cond)
            for s_start, s_end in _plan_stream_slices(n_streams, slice_size):
                e91_tasks.append(
                    {
                        "condition": cond,
                        "stream_start": s_start,
                        "stream_end": s_end,
                        "sessions_per_stream": n_sessions,
                        "attack_onset": onset,
                        "num_pairs": e91_pairs,
                        "qber_sample_fraction": float(e91_cfg["qber_sample_fraction"]),
                        "chsh_threshold": float(e91_cfg["chsh_threshold"]),
                        "baseline_depolarizing_prob": float(chan_cfg["baseline_depolarizing_prob"]),
                        "strong_depolarizing_prob": float(chan_cfg["strong_depolarizing_prob"]),
                        "partial_intercept_prob": float(atk_cfg["partial_intercept_prob"]),
                        "alice_angles_rad": alice_rad,
                        "bob_angles_rad": bob_rad,
                        "seed": seed,
                        "aer_threads": aer_threads,
                        "task_offset": 50_000 + cond_idx * 1000 + s_start * 10,
                    }
                )

        # Submit heaviest conditions first (full / basis_biased) so workers stay balanced
        priority = {
            "full_intercept_resend": 0,
            "basis_biased_intercept_resend": 1,
            "partial_intercept_resend": 2,
            "strong_depolarizing": 3,
            "normal": 4,
        }
        combined: list[tuple[int, str, int, dict[str, Any]]] = []
        for idx, t in enumerate(bb84_tasks):
            combined.append((priority.get(t["condition"], 5), "bb84", idx, t))
        for idx, t in enumerate(e91_tasks):
            combined.append((priority.get(t["condition"], 5), "e91", idx, t))
        combined.sort(key=lambda item: item[0])

        bb84_results: list[list[dict[str, Any]] | None] = [None] * len(bb84_tasks)
        e91_results: list[list[dict[str, Any]] | None] = [None] * len(e91_tasks)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            submitted = [
                (
                    proto,
                    idx,
                    pool.submit(_bb84_worker if proto == "bb84" else _e91_worker, task),
                )
                for _, proto, idx, task in combined
            ]
            for proto, idx, fut in submitted:
                if proto == "bb84":
                    bb84_results[idx] = fut.result()
                else:
                    e91_results[idx] = fut.result()

        bb84_rows: list[dict[str, Any]] = []
        for chunk in bb84_results:
            assert chunk is not None
            bb84_rows.extend(chunk)
        e91_rows: list[dict[str, Any]] = []
        for chunk in e91_results:
            assert chunk is not None
            e91_rows.extend(chunk)
        bb84_df = pd.DataFrame(bb84_rows)
        e91_df = pd.DataFrame(e91_rows)
    else:
        if bb84_df is None:
            bb84_df = generate_bb84_dataset(
                num_streams=n_streams,
                sessions_per_stream=n_sessions,
                attack_onset=onset,
                num_pulses=bb84_pulses,
                qber_sample_fraction=float(bb84_cfg["qber_sample_fraction"]),
                qber_abort_threshold=float(bb84_cfg["qber_abort_threshold"]),
                baseline_depolarizing_prob=float(chan_cfg["baseline_depolarizing_prob"]),
                strong_depolarizing_prob=float(chan_cfg["strong_depolarizing_prob"]),
                partial_intercept_prob=float(atk_cfg["partial_intercept_prob"]),
                basis_biased_z_prob=float(atk_cfg["basis_biased_z_prob"]),
                seed=seed,
                parallel=use_parallel,
                max_workers=max_workers,
                aer_threads_per_worker=aer_threads,
            )
        if e91_df is None:
            e91_df = generate_e91_dataset(
                num_streams=n_streams,
                sessions_per_stream=n_sessions,
                attack_onset=onset,
                num_pairs=e91_pairs,
                qber_sample_fraction=float(e91_cfg["qber_sample_fraction"]),
                chsh_threshold=float(e91_cfg["chsh_threshold"]),
                baseline_depolarizing_prob=float(chan_cfg["baseline_depolarizing_prob"]),
                strong_depolarizing_prob=float(chan_cfg["strong_depolarizing_prob"]),
                partial_intercept_prob=float(atk_cfg["partial_intercept_prob"]),
                alice_angles_rad=alice_rad,  # type: ignore[arg-type]
                bob_angles_rad=bob_rad,  # type: ignore[arg-type]
                seed=seed,
                parallel=use_parallel,
                max_workers=max_workers,
                aer_threads_per_worker=aer_threads,
            )

    applicability_df = build_applicability_manifest(
        num_streams=n_streams,
        sessions_per_stream=n_sessions,
    )

    for csv_path in (paths.bb84_csv, paths.e91_csv, paths.applicability_csv):
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Only rewrite CSVs when newly generated or missing
    if force_regenerate or _load_cached_csv_if_valid(paths.bb84_csv, bb84_hash, expected_bb84_rows) is None:
        bb84_df.to_csv(paths.bb84_csv, index=False)
        write_json(
            paths.bb84_csv.with_suffix(".meta.json"),
            {"config_hash": bb84_hash, "row_count": len(bb84_df), "num_streams": n_streams},
        )
    if force_regenerate or _load_cached_csv_if_valid(paths.e91_csv, e91_hash, expected_e91_rows) is None:
        e91_df.to_csv(paths.e91_csv, index=False)
        write_json(
            paths.e91_csv.with_suffix(".meta.json"),
            {"config_hash": e91_hash, "row_count": len(e91_df), "num_streams": n_streams},
        )
    applicability_df.to_csv(paths.applicability_csv, index=False)

    return bb84_df, e91_df, applicability_df, paths
