"""Unit tests for Stage 1 BB84 protocol implementation using Qiskit Aer."""

import numpy as np
from qiskit_aer import AerSimulator

from src.bb84 import (
    BB84Diagnostics,
    BB84SessionStats,
    build_bb84_circuit,
    build_bb84_preparation_circuit,
    estimate_qber_and_extract_key,
    run_bb84_circuits,
    run_bb84_session,
    sift_keys,
)
from src.utils import load_config


def test_circuit_preparation_gates() -> None:
    """Verify Qiskit gate sequences for |0>, |1>, |+>, and |-> preparation."""
    qc_0z = build_bb84_preparation_circuit(0, "Z")
    qc_1z = build_bb84_preparation_circuit(1, "Z")
    qc_0x = build_bb84_preparation_circuit(0, "X")
    qc_1x = build_bb84_preparation_circuit(1, "X")

    assert [inst.operation.name for inst in qc_0z.data] == []
    assert [inst.operation.name for inst in qc_1z.data] == ["x"]
    assert [inst.operation.name for inst in qc_0x.data] == ["h"]
    assert [inst.operation.name for inst in qc_1x.data] == ["x", "h"]


def test_z_and_x_basis_measurements_on_aer() -> None:
    """Verify matching Z/X bases recover exact bits and mismatched bases randomize."""
    simulator = AerSimulator()

    # Matching bases across all 4 (bit, basis) combinations
    matching_cases = [
        (0, "Z", "Z"),
        (1, "Z", "Z"),
        (0, "X", "X"),
        (1, "X", "X"),
    ]
    matching_circuits = [
        build_bb84_circuit(bit, a_basis, b_basis, include_channel_id=False)
        for bit, a_basis, b_basis in matching_cases
    ]
    outcomes = run_bb84_circuits(matching_circuits, seed_simulator=123, simulator=simulator)
    assert list(outcomes) == [0, 1, 0, 1]

    # Verify Bob applies H before measurement when using X basis
    qc_bob_x = build_bb84_circuit(0, "Z", "X", include_channel_id=False)
    assert [inst.operation.name for inst in qc_bob_x.data] == ["h", "measure"]

    # Mismatched bases (prepare |0> in Z, measure in X) should produce ~50% 0s and ~50% 1s
    mismatch_circuits = [
        build_bb84_circuit(0, "Z", "X", include_channel_id=False) for _ in range(200)
    ]
    mismatch_outcomes = run_bb84_circuits(
        mismatch_circuits, seed_simulator=99, simulator=simulator
    )
    ones_fraction = float(np.mean(mismatch_outcomes))
    assert 0.35 < ones_fraction < 0.65


def test_basis_reconciliation_sifting() -> None:
    """Verify sift_keys retains only indices where Alice and Bob chose matching bases."""
    alice_bits = np.array([0, 1, 1, 0, 1, 0], dtype=np.int8)
    alice_bases = np.array(["Z", "Z", "X", "X", "Z", "X"], dtype="<U1")
    bob_bits = np.array([0, 0, 1, 1, 1, 0], dtype=np.int8)
    bob_bases = np.array(["Z", "X", "X", "Z", "Z", "X"], dtype="<U1")

    sifted_idx, a_sifted, b_sifted = sift_keys(alice_bits, alice_bases, bob_bits, bob_bases)

    assert np.array_equal(sifted_idx, np.array([0, 2, 4, 5]))
    assert np.array_equal(a_sifted, np.array([0, 1, 1, 0], dtype=np.int8))
    assert np.array_equal(b_sifted, np.array([0, 1, 1, 0], dtype=np.int8))


def test_qber_estimation_and_sample_exclusion() -> None:
    """Verify QBER calculation and exclusion of sampled bits from operational key."""
    rng = np.random.default_rng(7)
    alice_sifted = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
    # Introduce 2 errors at indices 1 and 6 -> true error rate = 0.2
    bob_sifted = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 1], dtype=np.int8)

    qber, sampled_pos, op_pos, a_op, b_op = estimate_qber_and_extract_key(
        alice_sifted=alice_sifted,
        bob_sifted=bob_sifted,
        sample_fraction=0.5,
        rng=rng,
    )

    assert len(sampled_pos) == 5
    assert len(op_pos) == 5
    assert set(sampled_pos).isdisjoint(set(op_pos))
    assert sorted(list(sampled_pos) + list(op_pos)) == list(range(10))

    expected_qber = float(np.mean(alice_sifted[sampled_pos] != bob_sifted[sampled_pos]))
    assert qber == expected_qber
    assert np.array_equal(a_op, alice_sifted[op_pos])
    assert np.array_equal(b_op, bob_sifted[op_pos])


def test_bb84_noiseless_session() -> None:
    """Noiseless BB84 session with 1,024 pulses must yield zero QBER and valid rates."""
    result = run_bb84_session(
        num_pulses=1024,
        qber_sample_fraction=0.5,
        depolarizing_prob=0.0,
        qber_abort_threshold=0.11,
        seed=42,
    )
    stats = result.stats
    diag = result.diagnostics

    assert isinstance(stats, BB84SessionStats)
    assert isinstance(diag, BB84Diagnostics)
    assert stats.num_pulses == 1024
    assert 400 < stats.num_sifted_bits < 624
    assert stats.num_sampled_bits == int(round(stats.num_sifted_bits * 0.5))
    assert stats.num_operational_bits == stats.num_sifted_bits - stats.num_sampled_bits
    assert stats.qber == 0.0
    assert stats.accepted is True
    assert stats.status == "accepted"
    assert stats.sifted_key_rate == stats.num_sifted_bits / 1024
    assert stats.operational_key_rate == stats.num_operational_bits / 1024
    assert np.array_equal(diag.alice_operational_key, diag.bob_operational_key)
    assert diag.full_sifted_qber == 0.0
    assert diag.operational_key_error_rate == 0.0


def test_bb84_baseline_noisy_session() -> None:
    """Baseline noisy BB84 session (depolarizing_prob=0.02) stays below 0.11 QBER."""
    config = load_config("config.yaml")
    bb84_cfg = config["protocols"]["bb84"]
    channel_cfg = config["channel"]

    result = run_bb84_session(
        num_pulses=bb84_cfg["num_pulses"],
        qber_sample_fraction=bb84_cfg["qber_sample_fraction"],
        depolarizing_prob=channel_cfg["depolarizing_prob"],
        qber_abort_threshold=bb84_cfg["qber_abort_threshold"],
        seed=config["project"]["seed"],
    )
    stats = result.stats

    assert stats.num_pulses == 1024
    assert 0.0 < stats.qber <= 0.11
    assert stats.accepted is True
    assert stats.status == "accepted"
    assert 0.15 < stats.operational_key_rate < 0.35


def test_bb84_high_noise_aborts_above_threshold() -> None:
    """High depolarizing noise drives QBER above 0.11 and aborts the session."""
    result = run_bb84_session(
        num_pulses=1024,
        qber_sample_fraction=0.5,
        depolarizing_prob=0.40,
        qber_abort_threshold=0.11,
        seed=42,
    )
    stats = result.stats

    assert stats.qber > 0.11
    assert stats.accepted is False
    assert stats.status == "rejected"
    assert stats.num_operational_bits == 0
    assert stats.operational_key_rate == 0.0
    assert stats.raw_key_rate > 0.0


def test_diagnostic_ground_truth_separated_from_features() -> None:
    """Observable feature dictionary must not leak ground-truth or secret key fields."""
    result = run_bb84_session(num_pulses=256, depolarizing_prob=0.02, seed=7)
    features = result.stats.to_feature_dict()

    forbidden_keys = {
        "alice_bits",
        "alice_bases",
        "bob_bases",
        "bob_bits",
        "alice_operational_key",
        "bob_operational_key",
        "full_sifted_qber",
        "operational_key_error_rate",
    }
    assert forbidden_keys.isdisjoint(features.keys())
