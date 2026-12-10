"""Channel-and-eavesdropping condition runners for BB84 and E91 in Qiskit Aer.

Supported conditions:
1. ``normal``: baseline depolarizing noise (p=0.02), no Eve intervention.
2. ``full_intercept_resend``: Attack 1 — Eve intercepts 100% of signals with random Z/X basis.
3. ``partial_intercept_resend``: Attack 2 — Eve intercepts each signal with probability 0.20.
4. ``strong_depolarizing``: Attack 3 — stronger depolarizing channel (p=0.10), no Eve measurement.
5. ``basis_biased_intercept_resend``: Attack 4 (BB84 only) — Eve intercepts 100% with
   80% Z basis and 20% X basis. Not applicable to E91 in this project.

All intercept-resend actions are executed inside Qiskit Aer circuits after
channel depolarizing noise using mid-circuit measurement, reset, and conditional
state re-preparation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator

from src.bb84 import (
    BB84Diagnostics,
    BB84SessionStats,
    estimate_qber_and_extract_key,
    generate_random_bases,
    generate_random_bits,
    sift_keys,
)
from src.channel import append_channel_transmission, build_depolarizing_noise_model, get_condition_depolarizing_prob
from src.e91 import (
    CHSH_TEST_PAIRS,
    DEFAULT_ALICE_ANGLES_RAD,
    DEFAULT_BOB_ANGLES_RAD,
    E91Diagnostics,
    E91SessionStats,
    compute_chsh,
    compute_correlators,
    generate_random_settings,
    sift_e91_keys,
)


CONDITION_NORMAL = "normal"
CONDITION_FULL_INTERCEPT_RESEND = "full_intercept_resend"
CONDITION_PARTIAL_INTERCEPT_RESEND = "partial_intercept_resend"
CONDITION_STRONG_DEPOLARIZING = "strong_depolarizing"
CONDITION_BASIS_BIASED_INTERCEPT_RESEND = "basis_biased_intercept_resend"

ALL_CONDITIONS: tuple[str, ...] = (
    CONDITION_NORMAL,
    CONDITION_FULL_INTERCEPT_RESEND,
    CONDITION_PARTIAL_INTERCEPT_RESEND,
    CONDITION_STRONG_DEPOLARIZING,
    CONDITION_BASIS_BIASED_INTERCEPT_RESEND,
)

BB84_CONDITIONS: tuple[str, ...] = ALL_CONDITIONS
E91_CONDITIONS: tuple[str, ...] = (
    CONDITION_NORMAL,
    CONDITION_FULL_INTERCEPT_RESEND,
    CONDITION_PARTIAL_INTERCEPT_RESEND,
    CONDITION_STRONG_DEPOLARIZING,
)

E91_BIAS_EXCLUSION_REASON = (
    "Basis-biased intercept-resend (80% Z / 20% X) targets BB84's two "
    "single-qubit preparation bases (Z, X) to induce basis-dependent QBER "
    "asymmetry. In E91, Alice and Bob share entangled Bell pairs and measure "
    "along three planar angles (a=(0, pi/4, pi/2), b=(pi/4, pi/2, 3*pi/4)) "
    "rather than preparing Z/X eigenstates, so this attack has no direct "
    "protocol-equivalent in E91 and is marked not applicable."
)


class NotApplicableAttackError(ValueError):
    """Raised when an attack condition is not applicable to the target protocol."""


@dataclass(frozen=True)
class AttackSpec:
    """Resolved simulation parameters for a condition."""

    condition: str
    is_attack: bool
    depolarizing_prob: float
    intercept_prob: float
    eve_z_basis_prob: float


@dataclass
class AttackDiagnostics:
    """Ground-truth attack labels and intercept telemetry kept separate from detector features."""

    protocol: str
    condition: str
    is_attack: bool
    depolarizing_prob: float
    intercept_prob: float
    num_intercepted: int
    intercept_mask: np.ndarray
    eve_bases: np.ndarray
    eve_bits: np.ndarray
    sampled_z_qber: float | None = None
    sampled_x_qber: float | None = None
    sifted_z_qber: float | None = None
    sifted_x_qber: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BB84AttackResult:
    """Combined BB84 session output under a channel/attack condition."""

    stats: BB84SessionStats
    protocol_diagnostics: BB84Diagnostics
    attack_diagnostics: AttackDiagnostics


@dataclass
class E91AttackResult:
    """Combined E91 session output under a channel/attack condition."""

    stats: E91SessionStats
    protocol_diagnostics: E91Diagnostics
    attack_diagnostics: AttackDiagnostics


def is_condition_applicable(protocol: str, condition: str) -> bool:
    """Return True if ``condition`` applies to ``protocol`` ('bb84' or 'e91')."""
    proto = protocol.lower()
    if condition not in ALL_CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {ALL_CONDITIONS}.")
    if proto == "bb84":
        return condition in BB84_CONDITIONS
    if proto == "e91":
        return condition in E91_CONDITIONS
    raise ValueError(f"Unknown protocol {protocol!r}; expected 'bb84' or 'e91'.")


def get_condition_applicability(protocol: str, condition: str) -> dict[str, Any]:
    """Return explicit applicability metadata for dataset and reporting layers."""
    applicable = is_condition_applicable(protocol, condition)
    reason = "Applicable" if applicable else E91_BIAS_EXCLUSION_REASON
    return {
        "protocol": protocol.lower(),
        "condition": condition,
        "applicable": applicable,
        "reason": reason,
    }


def resolve_attack_spec(
    protocol: str,
    condition: str,
    baseline_depolarizing_prob: float = 0.02,
    strong_depolarizing_prob: float = 0.10,
    partial_intercept_prob: float = 0.20,
    basis_biased_z_prob: float = 0.80,
    depolarizing_prob_override: float | None = None,
) -> AttackSpec:
    """Resolve channel noise and Eve intercept parameters for a given protocol and condition."""
    if not is_condition_applicable(protocol, condition):
        raise NotApplicableAttackError(
            f"Condition {condition!r} is not applicable to protocol {protocol!r}. "
            f"{E91_BIAS_EXCLUSION_REASON}"
        )
    if not 0.0 <= partial_intercept_prob <= 1.0:
        raise ValueError("partial_intercept_prob must be between 0.0 and 1.0.")
    if not 0.0 <= basis_biased_z_prob <= 1.0:
        raise ValueError("basis_biased_z_prob must be between 0.0 and 1.0.")

    depol_prob = (
        depolarizing_prob_override
        if depolarizing_prob_override is not None
        else get_condition_depolarizing_prob(
            condition,
            baseline_prob=baseline_depolarizing_prob,
            strong_prob=strong_depolarizing_prob,
        )
    )
    if not 0.0 <= depol_prob <= 1.0:
        raise ValueError("depolarizing_prob must be between 0.0 and 1.0.")

    if condition == CONDITION_NORMAL:
        return AttackSpec(condition, False, depol_prob, 0.0, 0.5)
    if condition == CONDITION_FULL_INTERCEPT_RESEND:
        return AttackSpec(condition, True, depol_prob, 1.0, 0.5)
    if condition == CONDITION_PARTIAL_INTERCEPT_RESEND:
        return AttackSpec(condition, True, depol_prob, partial_intercept_prob, 0.5)
    if condition == CONDITION_STRONG_DEPOLARIZING:
        return AttackSpec(condition, True, depol_prob, 0.0, 0.5)
    if condition == CONDITION_BASIS_BIASED_INTERCEPT_RESEND:
        return AttackSpec(condition, True, depol_prob, 1.0, basis_biased_z_prob)

    raise ValueError(f"Unhandled condition: {condition!r}")


def sample_intercept_plan(
    num_signals: int,
    intercept_prob: float,
    eve_z_basis_prob: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample per-signal intercept mask and Eve measurement bases ('Z' or 'X')."""
    if intercept_prob == 0.0:
        intercept_mask = np.zeros(num_signals, dtype=bool)
        eve_bases = np.full(num_signals, "", dtype="<U1")
        return intercept_mask, eve_bases

    if intercept_prob == 1.0:
        intercept_mask = np.ones(num_signals, dtype=bool)
    else:
        intercept_mask = rng.random(num_signals) < intercept_prob

    eve_bases = np.full(num_signals, "", dtype="<U1")
    num_intercepted = int(np.sum(intercept_mask))
    if num_intercepted > 0:
        z_draws = rng.random(num_intercepted) < eve_z_basis_prob
        eve_bases[intercept_mask] = np.where(z_draws, "Z", "X")
    return intercept_mask, eve_bases


def append_eve_intercept_resend(
    circuit: QuantumCircuit,
    target_qubit: int,
    eve_creg: ClassicalRegister,
    eve_basis: str,
) -> QuantumCircuit:
    """Append Eve's mid-circuit measurement and state resend onto ``target_qubit``.

    Circuit sequence:
    1. If ``eve_basis == 'X'``, apply H to measure in the X basis.
    2. Measure ``target_qubit`` into ``eve_creg[0]``.
    3. Reset ``target_qubit`` to |0> and conditionally apply X if ``eve_creg == 1``.
    4. If ``eve_basis == 'X'``, apply H to resend |+> (0) or |-> (1).
    """
    if eve_basis not in ("Z", "X"):
        raise ValueError(f"eve_basis must be 'Z' or 'X', got {eve_basis!r}")

    if eve_basis == "X":
        circuit.h(target_qubit)
    circuit.measure(target_qubit, eve_creg[0])
    circuit.reset(target_qubit)
    with circuit.if_test((eve_creg, 1)):
        circuit.x(target_qubit)
    if eve_basis == "X":
        circuit.h(target_qubit)
    return circuit


def build_bb84_attack_circuit(
    alice_bit: int,
    alice_basis: str,
    bob_basis: str,
    intercept: bool = False,
    eve_basis: str | None = None,
) -> QuantumCircuit:
    """Construct a BB84 single-pulse circuit with channel noise before Eve's action."""
    if alice_bit not in (0, 1):
        raise ValueError(f"alice_bit must be 0 or 1, got {alice_bit!r}")
    if alice_basis not in ("Z", "X") or bob_basis not in ("Z", "X"):
        raise ValueError("alice_basis and bob_basis must be 'Z' or 'X'.")

    qr = QuantumRegister(1, "q")
    cb = ClassicalRegister(1, "bob")
    ce = ClassicalRegister(1, "eve")
    qc = QuantumCircuit(qr, cb, ce)

    # 1. Alice state preparation
    if alice_bit == 1:
        qc.x(qr[0])
    if alice_basis == "X":
        qc.h(qr[0])

    # 2. Channel transmission (Aer depolarizing NoiseModel targets 'id')
    append_channel_transmission(qc, [0])

    # 3. Eve intercept-resend AFTER channel noise
    if intercept:
        if eve_basis is None:
            raise ValueError("eve_basis must be provided when intercept=True.")
        append_eve_intercept_resend(qc, target_qubit=0, eve_creg=ce, eve_basis=eve_basis)
        qc.barrier()

    # 4. Bob measurement
    if bob_basis == "X":
        qc.h(qr[0])
    qc.measure(qr[0], cb[0])
    return qc


def build_e91_attack_circuit(
    alice_angle: float,
    bob_angle: float,
    intercept: bool = False,
    eve_basis: str | None = None,
) -> QuantumCircuit:
    """Construct an E91 Bell-pair circuit with channel noise before Eve acts on Bob's qubit."""
    qr = QuantumRegister(2, "q")
    ca = ClassicalRegister(1, "alice")
    cb = ClassicalRegister(1, "bob")
    ce = ClassicalRegister(1, "eve")
    qc = QuantumCircuit(qr, ca, cb, ce)

    # 1. Entangled Bell pair |Phi+> = (|00> + |11>)/sqrt(2)
    qc.h(qr[0])
    qc.cx(qr[0], qr[1])

    # 2. Channel transmission on both qubits (Aer NoiseModel targets 'id')
    append_channel_transmission(qc, [0, 1])

    # 3. Eve intercepts and resends Bob's qubit (qubit 1) AFTER channel noise
    if intercept:
        if eve_basis is None:
            raise ValueError("eve_basis must be provided when intercept=True.")
        append_eve_intercept_resend(qc, target_qubit=1, eve_creg=ce, eve_basis=eve_basis)
        qc.barrier()

    # 4. Alice and Bob measurement rotations and Z-basis measurements
    if alice_angle != 0.0:
        qc.ry(-alice_angle, qr[0])
    if bob_angle != 0.0:
        qc.ry(-bob_angle, qr[1])
    qc.measure(qr[0], ca[0])
    qc.measure(qr[1], cb[0])
    return qc


def _compute_basis_qber(
    alice_values: np.ndarray,
    bob_values: np.ndarray,
    bases: np.ndarray,
    target_basis: str,
) -> float | None:
    """Compute error rate restricted to positions prepared/measured in ``target_basis``."""
    mask = bases == target_basis
    if not np.any(mask):
        return None
    return float(np.mean(alice_values[mask] != bob_values[mask]))


def run_bb84_with_condition(
    condition: str = CONDITION_NORMAL,
    num_pulses: int = 1024,
    qber_sample_fraction: float = 0.5,
    qber_abort_threshold: float = 0.11,
    baseline_depolarizing_prob: float = 0.02,
    strong_depolarizing_prob: float = 0.10,
    partial_intercept_prob: float = 0.20,
    basis_biased_z_prob: float = 0.80,
    depolarizing_prob_override: float | None = None,
    seed: int | None = None,
    simulator: AerSimulator | None = None,
) -> BB84AttackResult:
    """Run one BB84 session under the specified channel/attack condition on Qiskit Aer."""
    if num_pulses <= 0:
        raise ValueError("num_pulses must be positive.")

    spec = resolve_attack_spec(
        protocol="bb84",
        condition=condition,
        baseline_depolarizing_prob=baseline_depolarizing_prob,
        strong_depolarizing_prob=strong_depolarizing_prob,
        partial_intercept_prob=partial_intercept_prob,
        basis_biased_z_prob=basis_biased_z_prob,
        depolarizing_prob_override=depolarizing_prob_override,
    )

    rng = np.random.default_rng(seed)
    alice_bits = generate_random_bits(num_pulses, rng)
    alice_bases = generate_random_bases(num_pulses, rng)
    bob_bases = generate_random_bases(num_pulses, rng)

    intercept_mask, eve_bases = sample_intercept_plan(
        num_pulses, spec.intercept_prob, spec.eve_z_basis_prob, rng
    )

    noise_model = build_depolarizing_noise_model(spec.depolarizing_prob)
    if simulator is None:
        sim_kwargs: dict[str, Any] = {}
        if noise_model is not None:
            sim_kwargs["noise_model"] = noise_model
        if seed is not None:
            sim_kwargs["seed_simulator"] = seed
        simulator = AerSimulator(**sim_kwargs)

    # Group by <= 24 unique (alice_bit, alice_basis, bob_basis, eve_mode) templates
    unique_keys: list[tuple[int, str, str, str]] = []
    key_to_positions: dict[tuple[int, str, str, str], list[int]] = {}
    for idx, (a_bit, a_basis, b_basis, is_int, e_basis) in enumerate(
        zip(alice_bits, alice_bases, bob_bases, intercept_mask, eve_bases)
    ):
        e_mode = str(e_basis) if is_int else "none"
        key = (int(a_bit), str(a_basis), str(b_basis), e_mode)
        if key not in key_to_positions:
            unique_keys.append(key)
            key_to_positions[key] = []
        key_to_positions[key].append(idx)

    bob_bits = np.empty(num_pulses, dtype=np.int8)
    eve_bits = np.full(num_pulses, -1, dtype=np.int8)
    for idx_t, key in enumerate(unique_keys):
        a_bit, a_basis, b_basis, e_mode = key
        qc_t = build_bb84_attack_circuit(
            alice_bit=a_bit,
            alice_basis=a_basis,
            bob_basis=b_basis,
            intercept=(e_mode != "none"),
            eve_basis=e_mode if e_mode != "none" else None,
        )
        positions = key_to_positions[key]
        run_options: dict[str, Any] = {"shots": len(positions), "memory": True}
        if seed is not None:
            run_options["seed_simulator"] = seed + idx_t
        memory = simulator.run(qc_t, **run_options).result().get_memory()
        # Format "<eve> <bob>" (3 ASCII bytes)
        raw_bytes = np.asarray(memory, dtype="S3").view(np.uint8).reshape(-1, 3)
        bob_bits[positions] = (raw_bytes[:, 2] - 48).astype(np.int8)
        if e_mode != "none":
            eve_bits[positions] = (raw_bytes[:, 0] - 48).astype(np.int8)

    sifted_indices, alice_sifted, bob_sifted = sift_keys(
        alice_bits, alice_bases, bob_bits, bob_bases
    )
    num_sifted = len(sifted_indices)
    sifted_bases = alice_bases[sifted_indices]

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

    full_sifted_qber = float(np.mean(alice_sifted != bob_sifted)) if num_sifted > 0 else 0.0
    operational_key_error_rate = float(np.mean(alice_op != bob_op)) if num_remaining > 0 else 0.0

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

    protocol_diag = BB84Diagnostics(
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
        depolarizing_prob=spec.depolarizing_prob,
        qber_abort_threshold=qber_abort_threshold,
    )

    sampled_bases = sifted_bases[sampled_pos] if num_sampled > 0 else np.array([], dtype="<U1")
    attack_diag = AttackDiagnostics(
        protocol="bb84",
        condition=condition,
        is_attack=spec.is_attack,
        depolarizing_prob=spec.depolarizing_prob,
        intercept_prob=spec.intercept_prob,
        num_intercepted=int(np.sum(intercept_mask)),
        intercept_mask=intercept_mask,
        eve_bases=eve_bases,
        eve_bits=eve_bits,
        sampled_z_qber=(
            _compute_basis_qber(alice_sifted[sampled_pos], bob_sifted[sampled_pos], sampled_bases, "Z")
            if num_sampled > 0
            else None
        ),
        sampled_x_qber=(
            _compute_basis_qber(alice_sifted[sampled_pos], bob_sifted[sampled_pos], sampled_bases, "X")
            if num_sampled > 0
            else None
        ),
        sifted_z_qber=_compute_basis_qber(alice_sifted, bob_sifted, sifted_bases, "Z"),
        sifted_x_qber=_compute_basis_qber(alice_sifted, bob_sifted, sifted_bases, "X"),
    )

    return BB84AttackResult(
        stats=stats,
        protocol_diagnostics=protocol_diag,
        attack_diagnostics=attack_diag,
    )


def run_e91_with_condition(
    condition: str = CONDITION_NORMAL,
    num_pairs: int = 1024,
    qber_sample_fraction: float = 0.5,
    chsh_threshold: float = 2.0,
    baseline_depolarizing_prob: float = 0.02,
    strong_depolarizing_prob: float = 0.10,
    partial_intercept_prob: float = 0.20,
    depolarizing_prob_override: float | None = None,
    alice_angles_rad: tuple[float, float, float] = DEFAULT_ALICE_ANGLES_RAD,
    bob_angles_rad: tuple[float, float, float] = DEFAULT_BOB_ANGLES_RAD,
    seed: int | None = None,
    simulator: AerSimulator | None = None,
) -> E91AttackResult:
    """Run one E91 session under the specified channel/attack condition on Qiskit Aer."""
    if num_pairs <= 0:
        raise ValueError("num_pairs must be positive.")
    if not 0.0 <= chsh_threshold < 2.0 * math.sqrt(2.0):
        raise ValueError("chsh_threshold must be in [0.0, 2*sqrt(2)).")

    spec = resolve_attack_spec(
        protocol="e91",
        condition=condition,
        baseline_depolarizing_prob=baseline_depolarizing_prob,
        strong_depolarizing_prob=strong_depolarizing_prob,
        partial_intercept_prob=partial_intercept_prob,
        depolarizing_prob_override=depolarizing_prob_override,
    )

    rng = np.random.default_rng(seed)
    alice_settings = generate_random_settings(num_pairs, rng, num_settings=3)
    bob_settings = generate_random_settings(num_pairs, rng, num_settings=3)

    intercept_mask, eve_bases = sample_intercept_plan(
        num_pairs, spec.intercept_prob, spec.eve_z_basis_prob, rng
    )

    noise_model = build_depolarizing_noise_model(spec.depolarizing_prob)
    if simulator is None:
        sim_kwargs: dict[str, Any] = {}
        if noise_model is not None:
            sim_kwargs["noise_model"] = noise_model
        if seed is not None:
            sim_kwargs["seed_simulator"] = seed
        simulator = AerSimulator(**sim_kwargs)

    # Group by <= 27 unique (alice_setting, bob_setting, eve_mode) templates
    unique_keys: list[tuple[int, int, str]] = []
    key_to_positions: dict[tuple[int, int, str], list[int]] = {}
    for idx, (a_idx, b_idx, is_int, e_basis) in enumerate(
        zip(alice_settings, bob_settings, intercept_mask, eve_bases)
    ):
        e_mode = str(e_basis) if is_int else "none"
        key = (int(a_idx), int(b_idx), e_mode)
        if key not in key_to_positions:
            unique_keys.append(key)
            key_to_positions[key] = []
        key_to_positions[key].append(idx)

    alice_bits = np.empty(num_pairs, dtype=np.int8)
    bob_bits = np.empty(num_pairs, dtype=np.int8)
    eve_bits = np.full(num_pairs, -1, dtype=np.int8)
    for idx_t, key in enumerate(unique_keys):
        a_idx, b_idx, e_mode = key
        qc_t = build_e91_attack_circuit(
            alice_angle=alice_angles_rad[a_idx],
            bob_angle=bob_angles_rad[b_idx],
            intercept=(e_mode != "none"),
            eve_basis=e_mode if e_mode != "none" else None,
        )
        positions = key_to_positions[key]
        run_options: dict[str, Any] = {"shots": len(positions), "memory": True}
        if seed is not None:
            run_options["seed_simulator"] = seed + idx_t
        memory = simulator.run(qc_t, **run_options).result().get_memory()
        # Format "<eve> <bob> <alice>" (5 ASCII bytes)
        raw_bytes = np.asarray(memory, dtype="S5").view(np.uint8).reshape(-1, 5)
        eve_outcomes = (raw_bytes[:, 0] - 48).astype(np.int8)
        bob_bits[positions] = (raw_bytes[:, 2] - 48).astype(np.int8)
        alice_bits[positions] = (raw_bytes[:, 4] - 48).astype(np.int8)
        if e_mode != "none":
            eve_bits[positions] = eve_outcomes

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

    protocol_diag = E91Diagnostics(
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
        depolarizing_prob=spec.depolarizing_prob,
        chsh_threshold=chsh_threshold,
    )

    attack_diag = AttackDiagnostics(
        protocol="e91",
        condition=condition,
        is_attack=spec.is_attack,
        depolarizing_prob=spec.depolarizing_prob,
        intercept_prob=spec.intercept_prob,
        num_intercepted=int(np.sum(intercept_mask)),
        intercept_mask=intercept_mask,
        eve_bases=eve_bases,
        eve_bits=eve_bits,
    )

    return E91AttackResult(
        stats=stats,
        protocol_diagnostics=protocol_diag,
        attack_diagnostics=attack_diag,
    )
