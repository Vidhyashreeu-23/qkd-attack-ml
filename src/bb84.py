"""BB84 quantum key distribution protocol implemented with Qiskit Aer.

This module prepares single-qubit BB84 states, executes quantum circuits on
Qiskit AerSimulator, performs classical basis reconciliation (sifting),
estimates QBER on a random sample of sifted bits, extracts the remaining
operational key, and separates observable session statistics from diagnostic
ground-truth fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error


VALID_BASES = ("Z", "X")


@dataclass(frozen=True)
class BB84SessionStats:
    """Observable BB84 session statistics (safe for detector inputs).

    Note: ``accepted`` uses the assumed simulation threshold
    (``qber <= qber_abort_threshold``, default 0.11) as a protocol rule,
    not as a universal real-world security guarantee.
    """

    num_pulses: int
    num_sifted_bits: int
    num_sampled_bits: int
    num_operational_bits: int
    qber: float
    sifted_key_rate: float
    operational_key_rate: float
    raw_key_rate: float
    accepted: bool
    status: str

    def to_feature_dict(self) -> dict[str, float | int | bool | str]:
        """Return a flat dictionary of observable session statistics."""
        return {
            "num_pulses": self.num_pulses,
            "num_sifted_bits": self.num_sifted_bits,
            "num_sampled_bits": self.num_sampled_bits,
            "num_operational_bits": self.num_operational_bits,
            "qber": self.qber,
            "sifted_key_rate": self.sifted_key_rate,
            "operational_key_rate": self.operational_key_rate,
            "raw_key_rate": self.raw_key_rate,
            "accepted": self.accepted,
            "status": self.status,
        }


@dataclass
class BB84Diagnostics:
    """Ground-truth and internal diagnostic fields (kept separate from detector features)."""

    alice_bits: np.ndarray
    alice_bases: np.ndarray
    bob_bases: np.ndarray
    bob_bits: np.ndarray
    sifted_indices: np.ndarray
    sampled_positions_in_sifted: np.ndarray
    operational_positions_in_sifted: np.ndarray
    alice_operational_key: np.ndarray
    bob_operational_key: np.ndarray
    full_sifted_qber: float
    operational_key_error_rate: float
    depolarizing_prob: float
    qber_abort_threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BB84SessionResult:
    """Combined BB84 session output separating observable stats from diagnostics."""

    stats: BB84SessionStats
    diagnostics: BB84Diagnostics


def generate_random_bits(num_bits: int, rng: np.random.Generator) -> np.ndarray:
    """Generate an array of uniformly random binary bits (0 or 1)."""
    if num_bits <= 0:
        raise ValueError("num_bits must be a positive integer.")
    return rng.integers(0, 2, size=num_bits, dtype=np.int8)


def generate_random_bases(
    num_bits: int,
    rng: np.random.Generator,
    bases: tuple[str, str] = VALID_BASES,
) -> np.ndarray:
    """Generate an array of uniformly random measurement/preparation bases."""
    if num_bits <= 0:
        raise ValueError("num_bits must be a positive integer.")
    indices = rng.integers(0, len(bases), size=num_bits)
    return np.array([bases[idx] for idx in indices], dtype="<U1")


def build_bb84_preparation_circuit(bit: int, basis: str) -> QuantumCircuit:
    """Build a 1-qubit Qiskit circuit preparing Alice's BB84 state.

    State preparation mapping:
    - Basis Z, bit 0 -> |0> (default initial state)
    - Basis Z, bit 1 -> |1> = X|0>
    - Basis X, bit 0 -> |+> = H|0>
    - Basis X, bit 1 -> |-> = H(X|0>)
    """
    if bit not in (0, 1):
        raise ValueError(f"bit must be 0 or 1, got {bit!r}")
    if basis not in VALID_BASES:
        raise ValueError(f"basis must be one of {VALID_BASES}, got {basis!r}")

    qc = QuantumCircuit(1, 1)
    if bit == 1:
        # Flip |0> -> |1> before optional basis rotation.
        qc.x(0)
    if basis == "X":
        # Rotate Z-basis eigenstate into the X (Hadamard) basis: |0>->|+>, |1>->|->.
        qc.h(0)
    return qc


def append_bb84_measurement(circuit: QuantumCircuit, bob_basis: str) -> QuantumCircuit:
    """Append Bob's basis rotation (if X) and Z-basis measurement to a circuit."""
    if bob_basis not in VALID_BASES:
        raise ValueError(f"bob_basis must be one of {VALID_BASES}, got {bob_basis!r}")

    if bob_basis == "X":
        # Rotate X-basis states back to computational Z basis before measurement.
        circuit.h(0)
    circuit.measure(0, 0)
    return circuit


def build_bb84_circuit(
    alice_bit: int,
    alice_basis: str,
    bob_basis: str,
    include_channel_id: bool = True,
) -> QuantumCircuit:
    """Construct a complete single-pulse BB84 circuit from Alice to Bob.

    When ``include_channel_id`` is True, an explicit identity gate ``id(0)``
    bounded by barriers is inserted between Alice's state preparation and Bob's
    measurement so Qiskit Aer noise models can target channel transmission
    independently of state-preparation and measurement gates.
    """
    qc = build_bb84_preparation_circuit(alice_bit, alice_basis)
    if include_channel_id:
        qc.barrier()
        qc.id(0)
        qc.barrier()
    append_bb84_measurement(qc, bob_basis)
    return qc


def build_bb84_noise_model(depolarizing_prob: float = 0.0) -> NoiseModel | None:
    """Create a Qiskit Aer NoiseModel with 1-qubit depolarizing channel noise.

    Returns ``None`` when ``depolarizing_prob == 0.0`` so Aer runs noiselessly.
    The error is attached to the channel ``id`` gate inserted between
    preparation and measurement.
    """
    if not 0.0 <= depolarizing_prob <= 1.0:
        raise ValueError("depolarizing_prob must be between 0.0 and 1.0.")
    if depolarizing_prob == 0.0:
        return None

    noise_model = NoiseModel()
    error = depolarizing_error(depolarizing_prob, 1)
    noise_model.add_all_qubit_quantum_error(error, ["id"])
    return noise_model


def sift_keys(
    alice_bits: np.ndarray,
    alice_bases: np.ndarray,
    bob_bits: np.ndarray,
    bob_bases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform BB84 basis reconciliation, keeping only matching-basis indices."""
    if not (len(alice_bits) == len(alice_bases) == len(bob_bits) == len(bob_bases)):
        raise ValueError("All bit and basis arrays must have the same length.")

    matching_mask = alice_bases == bob_bases
    sifted_indices = np.flatnonzero(matching_mask)
    return sifted_indices, alice_bits[sifted_indices], bob_bits[sifted_indices]


def estimate_qber_and_extract_key(
    alice_sifted: np.ndarray,
    bob_sifted: np.ndarray,
    sample_fraction: float,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate QBER from a random subset of sifted bits and exclude sampled bits.

    Returns:
        (qber, sampled_positions, operational_positions, alice_operational, bob_operational)
    """
    if len(alice_sifted) != len(bob_sifted):
        raise ValueError("Sifted bit arrays for Alice and Bob must match in length.")
    if not 0.0 < sample_fraction < 1.0:
        raise ValueError("sample_fraction must be strictly between 0.0 and 1.0.")

    num_sifted = len(alice_sifted)
    if num_sifted == 0:
        empty = np.array([], dtype=np.int64)
        empty_bits = np.array([], dtype=np.int8)
        return 0.0, empty, empty, empty_bits, empty_bits

    if num_sifted == 1:
        sampled_pos = np.array([0], dtype=np.int64)
        operational_pos = np.array([], dtype=np.int64)
        qber = float(alice_sifted[0] != bob_sifted[0])
        empty_bits = np.array([], dtype=np.int8)
        return qber, sampled_pos, operational_pos, empty_bits, empty_bits

    num_sampled = int(round(num_sifted * sample_fraction))
    num_sampled = max(1, min(num_sifted - 1, num_sampled))

    sampled_pos = np.sort(rng.choice(num_sifted, size=num_sampled, replace=False))
    mask = np.ones(num_sifted, dtype=bool)
    mask[sampled_pos] = False
    operational_pos = np.flatnonzero(mask)

    qber = float(np.mean(alice_sifted[sampled_pos] != bob_sifted[sampled_pos]))
    alice_operational = alice_sifted[operational_pos]
    bob_operational = bob_sifted[operational_pos]
    return qber, sampled_pos, operational_pos, alice_operational, bob_operational


def run_bb84_circuits(
    circuits: list[QuantumCircuit],
    noise_model: NoiseModel | None = None,
    seed_simulator: int | None = None,
    simulator: AerSimulator | None = None,
) -> np.ndarray:
    """Execute BB84 single-shot circuits on Qiskit AerSimulator and return measured bits."""
    if not circuits:
        return np.array([], dtype=np.int8)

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

    job = simulator.run(circuits, **run_options)
    result = job.result()

    measured_bits = np.empty(len(circuits), dtype=np.int8)
    for idx in range(len(circuits)):
        counts = result.get_counts(idx)
        # Single-qubit circuit with shots=1 yields one outcome key: "0" or "1".
        outcome_bit = next(iter(counts.keys()))
        measured_bits[idx] = int(outcome_bit)
    return measured_bits


def run_bb84_session(
    num_pulses: int = 1024,
    qber_sample_fraction: float = 0.5,
    depolarizing_prob: float = 0.02,
    qber_abort_threshold: float = 0.11,
    noise_model: NoiseModel | None = None,
    seed: int | None = None,
    simulator: AerSimulator | None = None,
) -> BB84SessionResult:
    """Run one complete BB84 QKD session using Qiskit Aer.

    Parameters:
        num_pulses: Number of quantum pulses Alice transmits (default 1,024).
        qber_sample_fraction: Fraction of sifted bits sacrificed for QBER check (default 0.5).
        depolarizing_prob: Baseline 1-qubit depolarizing channel parameter when
            ``noise_model`` is not explicitly provided (default 0.02).
        qber_abort_threshold: Assumed simulation acceptance threshold (default 0.11).
            Sessions with ``qber > qber_abort_threshold`` abort and yield 0
            operational key rate.
        noise_model: Optional pre-built Qiskit Aer NoiseModel.
        seed: Optional integer RNG and simulator seed for reproducibility.
        simulator: Optional pre-instantiated AerSimulator.
    """
    if num_pulses <= 0:
        raise ValueError("num_pulses must be positive.")
    if not 0.0 < qber_abort_threshold <= 1.0:
        raise ValueError("qber_abort_threshold must be in (0.0, 1.0].")

    rng = np.random.default_rng(seed)

    alice_bits = generate_random_bits(num_pulses, rng)
    alice_bases = generate_random_bases(num_pulses, rng)
    bob_bases = generate_random_bases(num_pulses, rng)

    effective_noise = noise_model if noise_model is not None else build_bb84_noise_model(depolarizing_prob)
    if simulator is None:
        sim_kwargs: dict[str, Any] = {}
        if effective_noise is not None:
            sim_kwargs["noise_model"] = effective_noise
        if seed is not None:
            sim_kwargs["seed_simulator"] = seed
        simulator = AerSimulator(**sim_kwargs)

    # Reuse the <= 8 unique BB84 circuit templates (already native to AerSimulator)
    unique_keys: list[tuple[int, str, str]] = []
    key_to_positions: dict[tuple[int, str, str], list[int]] = {}
    for idx, (bit, a_basis, b_basis) in enumerate(zip(alice_bits, alice_bases, bob_bases)):
        key = (int(bit), str(a_basis), str(b_basis))
        if key not in key_to_positions:
            unique_keys.append(key)
            key_to_positions[key] = []
        key_to_positions[key].append(idx)

    bob_bits = np.empty(num_pulses, dtype=np.int8)
    for idx_t, key in enumerate(unique_keys):
        bit, a_basis, b_basis = key
        qc_t = build_bb84_circuit(bit, a_basis, b_basis, include_channel_id=True)
        positions = key_to_positions[key]
        run_options: dict[str, Any] = {"shots": len(positions), "memory": True}
        if seed is not None:
            run_options["seed_simulator"] = seed + idx_t
        memory = simulator.run(qc_t, **run_options).result().get_memory()
        outcomes = np.fromiter((int(entry) for entry in memory), dtype=np.int8, count=len(positions))
        bob_bits[positions] = outcomes

    sifted_indices, alice_sifted, bob_sifted = sift_keys(
        alice_bits, alice_bases, bob_bits, bob_bases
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
    accepted = bool(num_sampled > 0 and num_remaining > 0 and qber <= qber_abort_threshold)
    status = "accepted" if accepted else "rejected"

    sifted_key_rate = num_sifted / num_pulses
    raw_key_rate = num_remaining / num_pulses
    num_operational_bits = num_remaining if accepted else 0
    operational_key_rate = raw_key_rate if accepted else 0.0

    full_sifted_qber = (
        float(np.mean(alice_sifted != bob_sifted)) if num_sifted > 0 else 0.0
    )
    operational_key_error_rate = (
        float(np.mean(alice_op != bob_op)) if num_remaining > 0 else 0.0
    )

    stats = BB84SessionStats(
        num_pulses=num_pulses,
        num_sifted_bits=num_sifted,
        num_sampled_bits=num_sampled,
        num_operational_bits=num_operational_bits,
        qber=qber,
        sifted_key_rate=sifted_key_rate,
        operational_key_rate=operational_key_rate,
        raw_key_rate=raw_key_rate,
        accepted=accepted,
        status=status,
    )

    diagnostics = BB84Diagnostics(
        alice_bits=alice_bits,
        alice_bases=alice_bases,
        bob_bases=bob_bases,
        bob_bits=bob_bits,
        sifted_indices=sifted_indices,
        sampled_positions_in_sifted=sampled_pos,
        operational_positions_in_sifted=operational_pos,
        alice_operational_key=alice_op,
        bob_operational_key=bob_op,
        full_sifted_qber=full_sifted_qber,
        operational_key_error_rate=operational_key_error_rate,
        depolarizing_prob=depolarizing_prob,
        qber_abort_threshold=qber_abort_threshold,
    )

    return BB84SessionResult(stats=stats, diagnostics=diagnostics)
