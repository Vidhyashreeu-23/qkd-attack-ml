"""Labelled session-wise time-series dataset generator for BB84 and E91.

Generates 100 independent streams x 50 sessions per stream for each applicable
protocol-condition using Qiskit Aer simulations:
- Normal streams: sessions 0..49 are normal (p=0.02, no Eve).
- Attacked streams: sessions 0..19 are normal, sessions 20..49 have the attack active.
- Attack 4 (basis_biased_intercept_resend) is BB84-only and explicitly recorded
  as not applicable to E91 in the applicability manifest.

Observable detector features are strictly separated from labels, stream
identifiers, and diagnostic ground-truth fields.
"""

from __future__ import annotations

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
from src.utils import load_config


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


def _simulate_bb84_condition_streams(
    condition: str,
    num_streams: int,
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
    templates: dict[tuple[int, str, str, str], Any],
    simulators: dict[float, AerSimulator],
    chunk_streams: int = 20,
) -> list[dict[str, Any]]:
    """Simulate all streams for one BB84 condition using template-grouped Aer execution."""
    is_attack_stream = condition != CONDITION_NORMAL
    effective_onset = attack_onset if is_attack_stream else -1
    rows: list[dict[str, Any]] = []

    cond_offset = BB84_CONDITIONS.index(condition) * 100_000

    for chunk_start in range(0, num_streams, chunk_streams):
        chunk_end = min(num_streams, chunk_start + chunk_streams)
        session_inputs: list[dict[str, Any]] = []
        # Map (depol_prob, template_key) -> list of (local_session_idx, pulse_indices_array)
        grouped_positions: dict[tuple[float, tuple[int, str, str, str]], list[tuple[int, np.ndarray]]] = {}

        for stream_idx in range(chunk_start, chunk_end):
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
                alice_bits = generate_random_bits(num_pulses, rng)
                alice_bases = generate_random_bases(num_pulses, rng)
                bob_bases = generate_random_bases(num_pulses, rng)
                intercept_mask, eve_bases = sample_intercept_plan(
                    num_pulses, spec.intercept_prob, spec.eve_z_basis_prob, rng
                )
                eve_modes = np.where(intercept_mask, eve_bases, "none")

                local_idx = len(session_inputs)
                session_inputs.append(
                    {
                        "stream_id": stream_id,
                        "stream_idx": stream_idx,
                        "session_idx": session_idx,
                        "attack_active": int(attack_active),
                        "session_cond": session_cond,
                        "spec": spec,
                        "rng": rng,
                        "alice_bits": alice_bits,
                        "alice_bases": alice_bases,
                        "bob_bases": bob_bases,
                        "intercept_mask": intercept_mask,
                        "bob_bits": np.empty(num_pulses, dtype=np.int8),
                    }
                )

                # Group pulse indices by template key inside this session
                for a_bit in (0, 1):
                    m_bit = alice_bits == a_bit
                    if not np.any(m_bit):
                        continue
                    for a_basis in ("Z", "X"):
                        m_ab = m_bit & (alice_bases == a_basis)
                        if not np.any(m_ab):
                            continue
                        for b_basis in ("Z", "X"):
                            m_abb = m_ab & (bob_bases == b_basis)
                            if not np.any(m_abb):
                                continue
                            for e_mode in ("none", "Z", "X"):
                                m_final = m_abb & (eve_modes == e_mode)
                                if np.any(m_final):
                                    tkey = (a_bit, a_basis, b_basis, e_mode)
                                    gkey = (spec.depolarizing_prob, tkey)
                                    grouped_positions.setdefault(gkey, []).append(
                                        (local_idx, np.flatnonzero(m_final))
                                    )

        # Execute each (depol_prob, template) once on AerSimulator with memory=True
        for (depol_prob, tkey), placements in grouped_positions.items():
            total_shots = sum(len(pos) for _, pos in placements)
            sim = simulators[depol_prob]
            qc = templates[tkey]
            memory = sim.run(qc, shots=total_shots, memory=True).result().get_memory()
            # Format "<eve> <bob>" -> bob bit is parts[1]
            bob_outcomes = np.fromiter(
                (int(entry.split()[1]) for entry in memory),
                dtype=np.int8,
                count=total_shots,
            )
            cursor = 0
            for local_idx, pos in placements:
                count = len(pos)
                session_inputs[local_idx]["bob_bits"][pos] = bob_outcomes[cursor : cursor + count]
                cursor += count

        # Post-process every session in the chunk
        for item in session_inputs:
            spec = item["spec"]
            rng = item["rng"]
            alice_bits = item["alice_bits"]
            alice_bases = item["alice_bases"]
            bob_bases = item["bob_bases"]
            bob_bits = item["bob_bits"]
            intercept_mask = item["intercept_mask"]

            sifted_indices, alice_sifted, bob_sifted = sift_keys(
                alice_bits, alice_bases, bob_bits, bob_bases
            )
            num_sifted = len(sifted_indices)
            sifted_bases = alice_bases[sifted_indices]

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
                    "session_condition": item["session_cond"],
                    "stream_id": item["stream_id"],
                    "stream_index": item["stream_idx"],
                    "session_idx": item["session_idx"],
                    "is_attack_stream": int(is_attack_stream),
                    "attack_active": item["attack_active"],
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
                    "diag_num_intercepted": int(np.sum(intercept_mask)),
                    "diag_full_sifted_qber": full_sifted_qber,
                    "diag_operational_key_error_rate": op_key_err,
                }
            )
    return rows


def _simulate_e91_condition_streams(
    condition: str,
    num_streams: int,
    sessions_per_stream: int,
    attack_onset: int,
    num_pairs: int,
    qber_sample_fraction: float,
    chsh_threshold: float,
    baseline_depolarizing_prob: float,
    strong_depolarizing_prob: float,
    partial_intercept_prob: float,
    seed: int,
    templates: dict[tuple[int, int, str], Any],
    simulators: dict[float, AerSimulator],
    chunk_streams: int = 20,
) -> list[dict[str, Any]]:
    """Simulate all streams for one E91 condition using template-grouped Aer execution."""
    if condition not in E91_CONDITIONS:
        raise NotApplicableAttackError(f"Condition {condition!r} is not applicable to E91.")

    is_attack_stream = condition != CONDITION_NORMAL
    effective_onset = attack_onset if is_attack_stream else -1
    rows: list[dict[str, Any]] = []

    cond_offset = 500_000 + E91_CONDITIONS.index(condition) * 100_000

    for chunk_start in range(0, num_streams, chunk_streams):
        chunk_end = min(num_streams, chunk_start + chunk_streams)
        session_inputs: list[dict[str, Any]] = []
        grouped_positions: dict[tuple[float, tuple[int, int, str]], list[tuple[int, np.ndarray]]] = {}

        for stream_idx in range(chunk_start, chunk_end):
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
                alice_settings = generate_random_settings(num_pairs, rng, num_settings=3)
                bob_settings = generate_random_settings(num_pairs, rng, num_settings=3)
                intercept_mask, eve_bases = sample_intercept_plan(
                    num_pairs, spec.intercept_prob, spec.eve_z_basis_prob, rng
                )
                eve_modes = np.where(intercept_mask, eve_bases, "none")

                local_idx = len(session_inputs)
                session_inputs.append(
                    {
                        "stream_id": stream_id,
                        "stream_idx": stream_idx,
                        "session_idx": session_idx,
                        "attack_active": int(attack_active),
                        "session_cond": session_cond,
                        "spec": spec,
                        "rng": rng,
                        "alice_settings": alice_settings,
                        "bob_settings": bob_settings,
                        "intercept_mask": intercept_mask,
                        "alice_bits": np.empty(num_pairs, dtype=np.int8),
                        "bob_bits": np.empty(num_pairs, dtype=np.int8),
                    }
                )

                for a_idx in range(3):
                    m_a = alice_settings == a_idx
                    if not np.any(m_a):
                        continue
                    for b_idx in range(3):
                        m_ab = m_a & (bob_settings == b_idx)
                        if not np.any(m_ab):
                            continue
                        for e_mode in ("none", "Z", "X"):
                            m_final = m_ab & (eve_modes == e_mode)
                            if np.any(m_final):
                                tkey = (a_idx, b_idx, e_mode)
                                gkey = (spec.depolarizing_prob, tkey)
                                grouped_positions.setdefault(gkey, []).append(
                                    (local_idx, np.flatnonzero(m_final))
                                )

        for (depol_prob, tkey), placements in grouped_positions.items():
            total_shots = sum(len(pos) for _, pos in placements)
            sim = simulators[depol_prob]
            qc = templates[tkey]
            memory = sim.run(qc, shots=total_shots, memory=True).result().get_memory()
            # Format "<eve> <bob> <alice>" -> parts[2]=alice, parts[1]=bob
            alice_outcomes = np.empty(total_shots, dtype=np.int8)
            bob_outcomes = np.empty(total_shots, dtype=np.int8)
            for idx_shot, entry in enumerate(memory):
                parts = entry.split()
                bob_outcomes[idx_shot] = int(parts[1])
                alice_outcomes[idx_shot] = int(parts[2])

            cursor = 0
            for local_idx, pos in placements:
                count = len(pos)
                session_inputs[local_idx]["alice_bits"][pos] = alice_outcomes[cursor : cursor + count]
                session_inputs[local_idx]["bob_bits"][pos] = bob_outcomes[cursor : cursor + count]
                cursor += count

        for item in session_inputs:
            spec = item["spec"]
            rng = item["rng"]
            alice_settings = item["alice_settings"]
            bob_settings = item["bob_settings"]
            alice_bits = item["alice_bits"]
            bob_bits = item["bob_bits"]
            intercept_mask = item["intercept_mask"]

            correlators, pair_counts = compute_correlators(
                alice_settings, bob_settings, alice_bits, bob_bits
            )
            chsh_s, chsh_signed = compute_chsh(correlators)
            num_chsh_pairs = sum(pair_counts[pair] for pair in CHSH_TEST_PAIRS)

            sifted_indices, alice_sifted, bob_sifted = sift_e91_keys(
                alice_settings, bob_settings, alice_bits, bob_bits
            )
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
                    "session_condition": item["session_cond"],
                    "stream_id": item["stream_id"],
                    "stream_index": item["stream_idx"],
                    "session_idx": item["session_idx"],
                    "is_attack_stream": int(is_attack_stream),
                    "attack_active": item["attack_active"],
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
                    "diag_num_intercepted": int(np.sum(intercept_mask)),
                    "diag_full_sifted_qber": full_sifted_qber,
                    "diag_operational_key_error_rate": op_key_err,
                }
            )
    return rows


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
) -> pd.DataFrame:
    """Generate the labelled BB84 time-series dataset across all applicable conditions."""
    templates = _build_bb84_template_circuits()
    simulators = {
        baseline_depolarizing_prob: AerSimulator(
            noise_model=build_depolarizing_noise_model(baseline_depolarizing_prob),
            seed_simulator=seed,
        ),
        strong_depolarizing_prob: AerSimulator(
            noise_model=build_depolarizing_noise_model(strong_depolarizing_prob),
            seed_simulator=seed + 1,
        ),
    }

    all_rows: list[dict[str, Any]] = []
    for condition in conditions:
        all_rows.extend(
            _simulate_bb84_condition_streams(
                condition=condition,
                num_streams=num_streams,
                sessions_per_stream=sessions_per_stream,
                attack_onset=attack_onset,
                num_pulses=num_pulses,
                qber_sample_fraction=qber_sample_fraction,
                qber_abort_threshold=qber_abort_threshold,
                baseline_depolarizing_prob=baseline_depolarizing_prob,
                strong_depolarizing_prob=strong_depolarizing_prob,
                partial_intercept_prob=partial_intercept_prob,
                basis_biased_z_prob=basis_biased_z_prob,
                seed=seed,
                templates=templates,
                simulators=simulators,
            )
        )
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
) -> pd.DataFrame:
    """Generate the labelled E91 time-series dataset across applicable conditions."""
    templates = _build_e91_template_circuits(alice_angles_rad, bob_angles_rad)
    simulators = {
        baseline_depolarizing_prob: AerSimulator(
            noise_model=build_depolarizing_noise_model(baseline_depolarizing_prob),
            seed_simulator=seed + 10,
        ),
        strong_depolarizing_prob: AerSimulator(
            noise_model=build_depolarizing_noise_model(strong_depolarizing_prob),
            seed_simulator=seed + 11,
        ),
    }

    all_rows: list[dict[str, Any]] = []
    for condition in conditions:
        all_rows.extend(
            _simulate_e91_condition_streams(
                condition=condition,
                num_streams=num_streams,
                sessions_per_stream=sessions_per_stream,
                attack_onset=attack_onset,
                num_pairs=num_pairs,
                qber_sample_fraction=qber_sample_fraction,
                chsh_threshold=chsh_threshold,
                baseline_depolarizing_prob=baseline_depolarizing_prob,
                strong_depolarizing_prob=strong_depolarizing_prob,
                partial_intercept_prob=partial_intercept_prob,
                seed=seed,
                templates=templates,
                simulators=simulators,
            )
        )
    return pd.DataFrame(all_rows)


def generate_and_save_datasets(
    config_path: str | Path = "config.yaml",
    num_streams: int | None = None,
    sessions_per_stream: int | None = None,
    num_signals: int | None = None,
    output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DatasetPaths]:
    """Generate BB84, E91, and applicability CSV datasets using config.yaml parameters."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    ds_cfg = cfg["dataset"]
    bb84_cfg = cfg["protocols"]["bb84"]
    e91_cfg = cfg["protocols"]["e91"]
    chan_cfg = cfg["channel"]
    atk_cfg = cfg["attacks"]

    n_streams = int(num_streams if num_streams is not None else ds_cfg["num_streams"])
    n_sessions = int(
        sessions_per_stream if sessions_per_stream is not None else ds_cfg["sessions_per_stream"]
    )
    onset = int(ds_cfg["attack_onset_session"])

    bb84_pulses = int(num_signals if num_signals is not None else bb84_cfg["num_pulses"])
    e91_pairs = int(num_signals if num_signals is not None else e91_cfg["num_pairs"])

    alice_rad = tuple(math.radians(a) for a in e91_cfg["alice_angles_deg"])
    bob_rad = tuple(math.radians(b) for b in e91_cfg["bob_angles_deg"])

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
    )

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
    )

    applicability_df = build_applicability_manifest(
        num_streams=n_streams,
        sessions_per_stream=n_sessions,
    )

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

    for csv_path in (paths.bb84_csv, paths.e91_csv, paths.applicability_csv):
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    bb84_df.to_csv(paths.bb84_csv, index=False)
    e91_df.to_csv(paths.e91_csv, index=False)
    applicability_df.to_csv(paths.applicability_csv, index=False)

    return bb84_df, e91_df, applicability_df, paths
