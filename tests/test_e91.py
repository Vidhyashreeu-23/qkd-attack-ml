"""Unit tests for Stage 2 E91 entanglement-based QKD protocol using Qiskit Aer."""

import math

import numpy as np
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from src.e91 import (
    DEFAULT_ALICE_ANGLES_RAD,
    DEFAULT_BOB_ANGLES_RAD,
    E91Diagnostics,
    E91SessionStats,
    build_bell_pair_circuit,
    build_e91_circuit,
    compute_chsh,
    compute_correlators,
    run_e91_circuits,
    run_e91_session,
    sift_e91_keys,
)
from src.utils import load_config


def test_bell_pair_generation() -> None:
    """Verify Bell-pair circuit uses H and CNOT and prepares |Phi+> = (|00>+|11>)/sqrt(2)."""
    qc = build_bell_pair_circuit()
    gate_names = [inst.operation.name for inst in qc.data]
    assert gate_names == ["h", "cx"]

    sv = Statevector.from_instruction(qc)
    expected = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0)
    assert np.allclose(sv.data, expected)


def test_measurement_rotations_use_ry() -> None:
    """Verify E91 circuit applies Ry(-angle) before Z measurement for non-zero angles."""
    qc = build_e91_circuit(
        alice_angle=math.pi / 4.0,
        bob_angle=3.0 * math.pi / 4.0,
        include_channel_id=False,
    )
    ops = [(inst.operation.name, list(inst.operation.params)) for inst in qc.data]
    assert ops[0][0] == "h"
    assert ops[1][0] == "cx"
    assert ops[2][0] == "ry" and math.isclose(ops[2][1][0], -math.pi / 4.0)
    assert ops[3][0] == "ry" and math.isclose(ops[3][1][0], -3.0 * math.pi / 4.0)
    assert ops[4][0] == "measure"
    assert ops[5][0] == "measure"


def test_equal_angle_perfect_correlation_on_aer() -> None:
    """Verify equal-angle pairs (a2,b1)=(pi/4,pi/4) and (a3,b2)=(pi/2,pi/2) match perfectly."""
    sim = AerSimulator()
    circuits = [
        build_e91_circuit(math.pi / 4.0, math.pi / 4.0, include_channel_id=False)
        for _ in range(50)
    ] + [
        build_e91_circuit(math.pi / 2.0, math.pi / 2.0, include_channel_id=False)
        for _ in range(50)
    ]
    alice_bits, bob_bits = run_e91_circuits(circuits, seed_simulator=42, simulator=sim)
    assert np.array_equal(alice_bits, bob_bits)


def test_correlator_and_chsh_calculation() -> None:
    """Verify deterministic correlator and CHSH S computation."""
    alice_settings = np.array([0, 0, 0, 0, 2, 2, 2, 2], dtype=np.int8)
    bob_settings = np.array([0, 0, 2, 2, 0, 0, 2, 2], dtype=np.int8)
    # Force exact correlators: E(0,0)=+1, E(0,2)=-1, E(2,0)=+1, E(2,2)=0
    alice_bits = np.array([0, 1, 0, 1, 0, 1, 0, 0], dtype=np.int8)
    bob_bits = np.array([0, 1, 1, 0, 0, 1, 0, 1], dtype=np.int8)

    correlators, counts = compute_correlators(
        alice_settings, bob_settings, alice_bits, bob_bits
    )
    assert counts[(0, 0)] == 2 and correlators[(0, 0)] == 1.0
    assert counts[(0, 2)] == 2 and correlators[(0, 2)] == -1.0
    assert counts[(2, 0)] == 2 and correlators[(2, 0)] == 1.0
    assert counts[(2, 2)] == 2 and correlators[(2, 2)] == 0.0

    chsh_s, chsh_signed = compute_chsh(correlators)
    # 1.0 - (-1.0) + 1.0 + 0.0 = 3.0
    assert math.isclose(chsh_signed, 3.0)
    assert math.isclose(chsh_s, 3.0)


def test_sift_e91_keys_retains_only_equal_angle_pairs() -> None:
    """Verify sifting keeps only (a2, b1) -> (1, 0) and (a3, b2) -> (2, 1)."""
    alice_settings = np.array([0, 1, 2, 1, 2, 0], dtype=np.int8)
    bob_settings = np.array([0, 0, 1, 2, 0, 1], dtype=np.int8)
    alice_bits = np.array([0, 1, 0, 1, 1, 0], dtype=np.int8)
    bob_bits = np.array([0, 1, 0, 0, 0, 1], dtype=np.int8)

    sifted_idx, a_sifted, b_sifted = sift_e91_keys(
        alice_settings, bob_settings, alice_bits, bob_bits
    )
    assert np.array_equal(sifted_idx, np.array([1, 2]))
    assert np.array_equal(a_sifted, np.array([1, 0], dtype=np.int8))
    assert np.array_equal(b_sifted, np.array([1, 0], dtype=np.int8))


def test_e91_noiseless_session_approaches_tsirelson_bound() -> None:
    """Ideal Bell-pair E91 session approaches CHSH ~ 2*sqrt(2) with zero QBER."""
    result = run_e91_session(
        num_pairs=1024,
        qber_sample_fraction=0.5,
        depolarizing_prob=0.0,
        chsh_threshold=2.0,
        seed=42,
    )
    stats = result.stats
    diag = result.diagnostics

    assert isinstance(stats, E91SessionStats)
    assert isinstance(diag, E91Diagnostics)
    assert stats.num_pairs == 1024
    # Expected sifted fraction is 2/9 (~227 bits); allow wide statistical margin.
    assert 150 < stats.num_sifted_bits < 300
    assert stats.num_sampled_bits == int(round(stats.num_sifted_bits * 0.5))
    assert stats.num_operational_bits == stats.num_sifted_bits - stats.num_sampled_bits
    assert stats.qber == 0.0
    # Finite-sample 1,024-pair estimate can fluctuate slightly around 2*sqrt(2) (~2.828)
    assert 2.50 < stats.chsh_s <= 4.0
    assert stats.accepted is True
    assert stats.status == "accepted"
    assert math.isclose(stats.sifted_key_rate, stats.num_sifted_bits / 1024)
    assert math.isclose(stats.operational_key_rate, stats.num_operational_bits / 1024)
    assert np.array_equal(diag.alice_operational_key, diag.bob_operational_key)
    assert diag.full_sifted_qber == 0.0

    # With a larger sample (4,096 pairs), empirical S converges closer to 2*sqrt(2)
    large_result = run_e91_session(num_pairs=4096, depolarizing_prob=0.0, seed=101)
    assert abs(large_result.stats.chsh_s - 2.0 * math.sqrt(2.0)) < 0.15


def test_e91_baseline_noisy_session() -> None:
    """Baseline noisy E91 session (depolarizing_prob=0.02) violates CHSH > 2.0."""
    config = load_config("config.yaml")
    e91_cfg = config["protocols"]["e91"]
    channel_cfg = config["channel"]

    alice_rad = tuple(math.radians(a) for a in e91_cfg["alice_angles_deg"])
    bob_rad = tuple(math.radians(b) for b in e91_cfg["bob_angles_deg"])
    assert np.allclose(alice_rad, DEFAULT_ALICE_ANGLES_RAD)
    assert np.allclose(bob_rad, DEFAULT_BOB_ANGLES_RAD)

    result = run_e91_session(
        num_pairs=e91_cfg["num_pairs"],
        qber_sample_fraction=e91_cfg["qber_sample_fraction"],
        depolarizing_prob=channel_cfg["depolarizing_prob"],
        chsh_threshold=e91_cfg["chsh_threshold"],
        alice_angles_rad=alice_rad,  # type: ignore[arg-type]
        bob_angles_rad=bob_rad,  # type: ignore[arg-type]
        seed=config["project"]["seed"],
    )
    stats = result.stats

    assert stats.num_pairs == 1024
    assert stats.chsh_s > 2.0
    assert 0.0 <= stats.qber < 0.11
    assert stats.accepted is True
    assert stats.status == "accepted"
    assert 0.05 < stats.operational_key_rate < 0.20


def test_e91_high_noise_fails_chsh_and_aborts() -> None:
    """Heavy depolarizing noise reduces CHSH <= 2.0 and yields zero operational key rate."""
    result = run_e91_session(
        num_pairs=1024,
        qber_sample_fraction=0.5,
        depolarizing_prob=0.35,
        chsh_threshold=2.0,
        seed=42,
    )
    stats = result.stats

    assert stats.chsh_s <= 2.0
    assert stats.accepted is False
    assert stats.status == "rejected"
    assert stats.num_operational_bits == 0
    assert stats.operational_key_rate == 0.0
    assert stats.raw_key_rate > 0.0


def test_e91_diagnostics_separated_from_features() -> None:
    """Observable feature dictionary keeps QBER and CHSH separate from ground truth."""
    result = run_e91_session(num_pairs=256, depolarizing_prob=0.02, seed=7)
    features = result.stats.to_feature_dict()

    assert "qber" in features
    assert "chsh_s" in features
    forbidden_keys = {
        "alice_bits",
        "bob_bits",
        "alice_setting_indices",
        "bob_setting_indices",
        "alice_operational_key",
        "bob_operational_key",
        "full_sifted_qber",
        "operational_key_error_rate",
    }
    assert forbidden_keys.isdisjoint(features.keys())
