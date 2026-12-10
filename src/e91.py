"""E91 entanglement-based QKD protocol implemented with Qiskit Aer.

This module prepares Bell pairs |Phi+> = (|00> + |11>)/sqrt(2), applies
Alice's and Bob's independent Ry measurement rotations, executes circuits on
Qiskit AerSimulator, computes setting-pair correlations and the CHSH parameter S,
sifts equal-angle outcomes for key generation, estimates E91 QBER separately
from CHSH, and keeps observable statistics separate from ground-truth fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from src.bb84 import estimate_qber_and_extract_key


# Default E91 measurement angles in radians:
# Alice: a1 = 0, a2 = pi/4, a3 = pi/2
# Bob:   b1 = pi/4, b2 = pi/2, b3 = 3*pi/4
DEFAULT_ALICE_ANGLES_RAD: tuple[float, float, float] = (0.0, math.pi / 4.0, math.pi / 2.0)
DEFAULT_BOB_ANGLES_RAD: tuple[float, float, float] = (math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0)

# Setting index pairs (alice_idx, bob_idx) where angles are equal:
# (a2, b1) = (pi/4, pi/4) and (a3, b2) = (pi/2, pi/2)
KEY_GENERATION_PAIRS: tuple[tuple[int, int], ...] = ((1, 0), (2, 1))

# Setting index pairs (alice_idx, bob_idx) used in the CHSH Bell test:
# (a1, b1), (a1, b3), (a3, b1), (a3, b3)
CHSH_TEST_PAIRS: tuple[tuple[int, int], ...] = ((0, 0), (0, 2), (2, 0), (2, 2))


@dataclass(frozen=True)
class E91SessionStats:
    """Observable E91 session statistics (safe for detector inputs).

    Note: ``accepted`` uses the assumed simulation threshold ``chsh_s > chsh_threshold``
    (default 2.0) as a simulation acceptance rule, not as a rigorous
    finite-statistics security certificate. QBER and CHSH are kept separate.
    """

    num_pairs: int
    num_sifted_bits: int
    num_sampled_bits: int
    num_operational_bits: int
    num_chsh_pairs: int
    qber: float
    chsh_s: float
    chsh_signed: float
    e_a1_b1: float
    e_a1_b3: float
    e_a3_b1: float
    e_a3_b3: float
    sifted_key_rate: float
    operational_key_rate: float
    raw_key_rate: float
    accepted: bool
    status: str

    def to_feature_dict(self) -> dict[str, float | int | bool | str]:
        """Return a flat dictionary of observable session statistics."""
        return {
            "num_pairs": self.num_pairs,
            "num_sifted_bits": self.num_sifted_bits,
            "num_sampled_bits": self.num_sampled_bits,
            "num_operational_bits": self.num_operational_bits,
            "num_chsh_pairs": self.num_chsh_pairs,
            "qber": self.qber,
            "chsh_s": self.chsh_s,
            "chsh_signed": self.chsh_signed,
            "e_a1_b1": self.e_a1_b1,
            "e_a1_b3": self.e_a1_b3,
            "e_a3_b1": self.e_a3_b1,
            "e_a3_b3": self.e_a3_b3,
            "sifted_key_rate": self.sifted_key_rate,
            "operational_key_rate": self.operational_key_rate,
            "raw_key_rate": self.raw_key_rate,
            "accepted": self.accepted,
            "status": self.status,
        }


@dataclass
class E91Diagnostics:
    """Ground-truth and internal diagnostic fields (kept separate from detector features)."""

    alice_setting_indices: np.ndarray
    bob_setting_indices: np.ndarray
    alice_bits: np.ndarray
    bob_bits: np.ndarray
    sifted_indices: np.ndarray
    sampled_positions_in_sifted: np.ndarray
    operational_positions_in_sifted: np.ndarray
    alice_operational_key: np.ndarray
    bob_operational_key: np.ndarray
    full_sifted_qber: float
    operational_key_error_rate: float
    correlators: dict[tuple[int, int], float]
    pair_counts: dict[tuple[int, int], int]
    depolarizing_prob: float
    chsh_threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class E91SessionResult:
    """Combined E91 session output separating observable stats from diagnostics."""

    stats: E91SessionStats
    diagnostics: E91Diagnostics


def generate_random_settings(num_pairs: int, rng: np.random.Generator, num_settings: int = 3) -> np.ndarray:
    """Generate uniformly random measurement setting indices in {0, ..., num_settings - 1}."""
    if num_pairs <= 0:
        raise ValueError("num_pairs must be a positive integer.")
    if num_settings <= 0:
        raise ValueError("num_settings must be a positive integer.")
    return rng.integers(0, num_settings, size=num_pairs, dtype=np.int8)


def build_bell_pair_circuit() -> QuantumCircuit:
    """Build a 2-qubit Qiskit circuit preparing the Bell state |Phi+> = (|00> + |11>)/sqrt(2)."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def append_e91_measurement(
    circuit: QuantumCircuit,
    alice_angle: float,
    bob_angle: float,
) -> QuantumCircuit:
    """Rotate Alice's qubit (0) and Bob's qubit (1) by -angle via Ry and measure in Z.

    Measuring observable cos(theta) Z + sin(theta) X maps its eigenstates
    Ry(theta)|0> and Ry(theta)|1> onto |0> and |1> via Ry(-theta) before Z measurement.
    """
    if alice_angle != 0.0:
        circuit.ry(-alice_angle, 0)
    if bob_angle != 0.0:
        circuit.ry(-bob_angle, 1)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    return circuit


def build_e91_circuit(
    alice_angle: float,
    bob_angle: float,
    include_channel_id: bool = True,
) -> QuantumCircuit:
    """Construct one complete E91 Bell-pair distribution and measurement circuit.

    When ``include_channel_id`` is True, explicit ``id`` gates bounded by barriers
    are placed on Alice's (0) and Bob's (1) qubits between Bell-pair generation
    and measurement so Aer channel noise models target quantum transmission.
    """
    qc = build_bell_pair_circuit()
    if include_channel_id:
        qc.barrier()
        qc.id(0)
        qc.id(1)
        qc.barrier()
    append_e91_measurement(qc, alice_angle, bob_angle)
    return qc


def build_e91_noise_model(depolarizing_prob: float = 0.0) -> NoiseModel | None:
    """Create an Aer NoiseModel applying 1-qubit depolarizing error on channel id gates."""
    if not 0.0 <= depolarizing_prob <= 1.0:
        raise ValueError("depolarizing_prob must be between 0.0 and 1.0.")
    if depolarizing_prob == 0.0:
        return None

    noise_model = NoiseModel()
    error = depolarizing_error(depolarizing_prob, 1)
    noise_model.add_all_qubit_quantum_error(error, ["id"])
    return noise_model


def run_e91_circuits(
    circuits: list[QuantumCircuit],
    noise_model: NoiseModel | None = None,
    seed_simulator: int | None = None,
    simulator: AerSimulator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute E91 single-shot circuits on AerSimulator and return (alice_bits, bob_bits)."""
    if not circuits:
        empty = np.array([], dtype=np.int8)
        return empty, empty

    if simulator is None:
        sim_kwargs: dict[str, Any] = {}
        if noise_model is not None:
            sim_kwargs["noise_model"] = noise_model
        if seed_simulator is not None:
            sim_kwargs["seed_simulator"] = seed_simulator
        simulator = AerSimulator(**sim_kwargs)

    run_options: dict[str, Any] = {"shots": 1}
    if seed_simulator is not None:
        run_options["seed_simulator"] = seed_simulator

    result = simulator.run(circuits, **run_options).result()

    alice_bits = np.empty(len(circuits), dtype=np.int8)
    bob_bits = np.empty(len(circuits), dtype=np.int8)
    for idx in range(len(circuits)):
        counts = result.get_counts(idx)
        # Qiskit bitstring order is c[1]c[0] where c[0]=Alice, c[1]=Bob.
        bitstring = next(iter(counts.keys()))
        bob_bits[idx] = int(bitstring[0])
        alice_bits[idx] = int(bitstring[1])
    return alice_bits, bob_bits


def compute_correlators(
    alice_settings: np.ndarray,
    bob_settings: np.ndarray,
    alice_bits: np.ndarray,
    bob_bits: np.ndarray,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], int]]:
    """Calculate empirical correlation E(a_i, b_j) for all 9 (i, j) setting pairs.

    Mapping bit 0 -> +1 and bit 1 -> -1, the product outcome is +1 when Alice and
    Bob obtain identical bits and -1 when they obtain opposite bits.
    """
    if not (len(alice_settings) == len(bob_settings) == len(alice_bits) == len(bob_bits)):
        raise ValueError("All setting and bit arrays must have equal length.")

    # +1 when outcomes match (00 or 11), -1 when outcomes differ (01 or 10).
    products = np.where(alice_bits == bob_bits, 1.0, -1.0)

    correlators: dict[tuple[int, int], float] = {}
    counts: dict[tuple[int, int], int] = {}
    for a_idx in range(3):
        for b_idx in range(3):
            mask = (alice_settings == a_idx) & (bob_settings == b_idx)
            count = int(np.sum(mask))
            counts[(a_idx, b_idx)] = count
            correlators[(a_idx, b_idx)] = float(np.mean(products[mask])) if count > 0 else 0.0
    return correlators, counts


def compute_chsh(correlators: dict[tuple[int, int], float]) -> tuple[float, float]:
    """Compute the CHSH parameter S from E(a1,b1), E(a1,b3), E(a3,b1), E(a3,b3).

    With angles a=(0, pi/4, pi/2) and b=(pi/4, pi/2, 3*pi/4) on |Phi+>,
    E(a1, b1) = +1/sqrt(2), E(a1, b3) = -1/sqrt(2),
    E(a3, b1) = +1/sqrt(2), E(a3, b3) = +1/sqrt(2), so
    S_signed = E(a1,b1) - E(a1,b3) + E(a3,b1) + E(a3,b3) -> +2*sqrt(2).
    """
    e_a1_b1 = correlators[(0, 0)]
    e_a1_b3 = correlators[(0, 2)]
    e_a3_b1 = correlators[(2, 0)]
    e_a3_b3 = correlators[(2, 2)]

    chsh_signed = float(e_a1_b1 - e_a1_b3 + e_a3_b1 + e_a3_b3)
    chsh_s = abs(chsh_signed)
    return chsh_s, chsh_signed


def sift_e91_keys(
    alice_settings: np.ndarray,
    bob_settings: np.ndarray,
    alice_bits: np.ndarray,
    bob_bits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retain outcomes from the two equal-angle settings (a2, b1) and (a3, b2)."""
    if not (len(alice_settings) == len(bob_settings) == len(alice_bits) == len(bob_bits)):
        raise ValueError("All setting and bit arrays must have equal length.")

    matching_mask = np.zeros(len(alice_settings), dtype=bool)
    for a_idx, b_idx in KEY_GENERATION_PAIRS:
        matching_mask |= (alice_settings == a_idx) & (bob_settings == b_idx)

    sifted_indices = np.flatnonzero(matching_mask)
    return sifted_indices, alice_bits[sifted_indices], bob_bits[sifted_indices]


def run_e91_session(
    num_pairs: int = 1024,
    qber_sample_fraction: float = 0.5,
    depolarizing_prob: float = 0.02,
    chsh_threshold: float = 2.0,
    alice_angles_rad: tuple[float, float, float] = DEFAULT_ALICE_ANGLES_RAD,
    bob_angles_rad: tuple[float, float, float] = DEFAULT_BOB_ANGLES_RAD,
    noise_model: NoiseModel | None = None,
    seed: int | None = None,
    simulator: AerSimulator | None = None,
) -> E91SessionResult:
    """Run one complete E91 QKD session using Qiskit Aer.

    Parameters:
        num_pairs: Number of entangled Bell pairs generated per session (default 1,024).
        qber_sample_fraction: Fraction of equal-angle sifted bits sampled for QBER
            estimation (kept separate from CHSH).
        depolarizing_prob: Baseline 1-qubit depolarizing channel parameter applied to
            the distributed qubits when ``noise_model`` is not provided (default 0.02).
        chsh_threshold: Assumed simulation acceptance threshold (default 2.0).
            Sessions with ``chsh_s <= chsh_threshold`` are rejected and yield 0
            operational key rate.
        alice_angles_rad: Alice's 3 measurement angles in radians.
        bob_angles_rad: Bob's 3 measurement angles in radians.
        noise_model: Optional pre-built Qiskit Aer NoiseModel.
        seed: Optional integer RNG and simulator seed.
        simulator: Optional pre-instantiated AerSimulator.
    """
    if num_pairs <= 0:
        raise ValueError("num_pairs must be positive.")
    if len(alice_angles_rad) != 3 or len(bob_angles_rad) != 3:
        raise ValueError("E91 requires exactly 3 measurement angles for Alice and 3 for Bob.")
    if not 0.0 <= chsh_threshold < 2.0 * math.sqrt(2.0):
        raise ValueError("chsh_threshold must be in [0.0, 2*sqrt(2)).")

    rng = np.random.default_rng(seed)

    alice_settings = generate_random_settings(num_pairs, rng, num_settings=3)
    bob_settings = generate_random_settings(num_pairs, rng, num_settings=3)

    effective_noise = noise_model if noise_model is not None else build_e91_noise_model(depolarizing_prob)
    if simulator is None:
        sim_kwargs: dict[str, Any] = {}
        if effective_noise is not None:
            sim_kwargs["noise_model"] = effective_noise
        if seed is not None:
            sim_kwargs["seed_simulator"] = seed
        simulator = AerSimulator(**sim_kwargs)

    # Reuse the <= 9 unique E91 circuit templates (already native to AerSimulator)
    unique_keys: list[tuple[int, int]] = []
    key_to_positions: dict[tuple[int, int], list[int]] = {}
    for idx, (a_idx, b_idx) in enumerate(zip(alice_settings, bob_settings)):
        key = (int(a_idx), int(b_idx))
        if key not in key_to_positions:
            unique_keys.append(key)
            key_to_positions[key] = []
        key_to_positions[key].append(idx)

    alice_bits = np.empty(num_pairs, dtype=np.int8)
    bob_bits = np.empty(num_pairs, dtype=np.int8)
    for idx_t, key in enumerate(unique_keys):
        a_idx, b_idx = key
        qc_t = build_e91_circuit(
            alice_angle=alice_angles_rad[a_idx],
            bob_angle=bob_angles_rad[b_idx],
            include_channel_id=True,
        )
        positions = key_to_positions[key]
        run_options: dict[str, Any] = {"shots": len(positions), "memory": True}
        if seed is not None:
            run_options["seed_simulator"] = seed + idx_t
        memory = simulator.run(qc_t, **run_options).result().get_memory()
        # Qiskit bitstring order is "c1c0" where c[0]=Alice, c[1]=Bob (2-char ASCII)
        raw_bytes = np.asarray(memory, dtype="S2").view(np.uint8).reshape(-1, 2)
        bob_bits[positions] = (raw_bytes[:, 0] - 48).astype(np.int8)
        alice_bits[positions] = (raw_bytes[:, 1] - 48).astype(np.int8)

    correlators, pair_counts = compute_correlators(
        alice_settings, bob_settings, alice_bits, bob_bits
    )
    chsh_s, chsh_signed = compute_chsh(correlators)
    num_chsh_pairs = sum(pair_counts[pair] for pair in CHSH_TEST_PAIRS)

    sifted_indices, alice_sifted, bob_sifted = sift_e91_keys(
        alice_settings, bob_settings, alice_bits, bob_bits
    )
    num_sifted = len(sifted_indices)

    qber, sampled_pos, operational_pos, alice_op, bob_op = estimate_qber_and_extract_key(
        alice_sifted=alice_sifted,
        bob_sifted=bob_sifted,
        sample_fraction=qber_sample_fraction,
        rng=rng,
    )

    num_sampled = len(sampled_pos)
    num_remaining = len(operational_pos)
    accepted = bool(num_remaining > 0 and chsh_s > chsh_threshold)
    status = "accepted" if accepted else "rejected"

    sifted_key_rate = num_sifted / num_pairs
    raw_key_rate = num_remaining / num_pairs
    num_operational_bits = num_remaining if accepted else 0
    operational_key_rate = raw_key_rate if accepted else 0.0

    full_sifted_qber = float(np.mean(alice_sifted != bob_sifted)) if num_sifted > 0 else 0.0
    operational_key_error_rate = float(np.mean(alice_op != bob_op)) if num_remaining > 0 else 0.0

    stats = E91SessionStats(
        num_pairs=num_pairs,
        num_sifted_bits=num_sifted,
        num_sampled_bits=num_sampled,
        num_operational_bits=num_operational_bits,
        num_chsh_pairs=num_chsh_pairs,
        qber=qber,
        chsh_s=chsh_s,
        chsh_signed=chsh_signed,
        e_a1_b1=correlators[(0, 0)],
        e_a1_b3=correlators[(0, 2)],
        e_a3_b1=correlators[(2, 0)],
        e_a3_b3=correlators[(2, 2)],
        sifted_key_rate=sifted_key_rate,
        operational_key_rate=operational_key_rate,
        raw_key_rate=raw_key_rate,
        accepted=accepted,
        status=status,
    )

    diagnostics = E91Diagnostics(
        alice_setting_indices=alice_settings,
        bob_setting_indices=bob_settings,
        alice_bits=alice_bits,
        bob_bits=bob_bits,
        sifted_indices=sifted_indices,
        sampled_positions_in_sifted=sampled_pos,
        operational_positions_in_sifted=operational_pos,
        alice_operational_key=alice_op,
        bob_operational_key=bob_op,
        full_sifted_qber=full_sifted_qber,
        operational_key_error_rate=operational_key_error_rate,
        correlators=correlators,
        pair_counts=pair_counts,
        depolarizing_prob=depolarizing_prob,
        chsh_threshold=chsh_threshold,
    )

    return E91SessionResult(stats=stats, diagnostics=diagnostics)
