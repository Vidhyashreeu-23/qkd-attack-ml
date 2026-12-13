"""Unit tests for Stage 3 channel noise and four eavesdropping attack conditions."""

import numpy as np
import pytest
from qiskit_aer import AerSimulator

from src.attacks import (
    CONDITION_BASIS_BIASED_INTERCEPT_RESEND,
    CONDITION_FULL_INTERCEPT_RESEND,
    CONDITION_NORMAL,
    CONDITION_PARTIAL_INTERCEPT_RESEND,
    CONDITION_STRONG_DEPOLARIZING,
    NotApplicableAttackError,
    build_bb84_attack_circuit,
    build_e91_attack_circuit,
    get_condition_applicability,
    run_bb84_with_condition,
    run_e91_with_condition,
)
from src.channel import build_depolarizing_noise_model, get_condition_depolarizing_prob


def test_channel_noise_model_and_condition_probs() -> None:
    """Verify channel noise model creation and condition depolarizing probabilities."""
    assert build_depolarizing_noise_model(0.0) is None
    nm = build_depolarizing_noise_model(0.02)
    assert nm is not None and "id" in nm.noise_instructions

    assert get_condition_depolarizing_prob(CONDITION_NORMAL) == 0.02
    assert get_condition_depolarizing_prob(CONDITION_STRONG_DEPOLARIZING) == 0.10


def test_circuit_ordering_channel_before_eve_before_bob() -> None:
    """Verify Eve's mid-circuit measure/reset/if_test occurs after channel id and before Bob."""
    qc_bb84 = build_bb84_attack_circuit(
        alice_bit=1, alice_basis="X", bob_basis="X", intercept=True, eve_basis="X"
    )
    op_names_bb84 = [inst.operation.name for inst in qc_bb84.data]
    id_idx = op_names_bb84.index("id")
    eve_measure_idx = op_names_bb84.index("measure")
    reset_idx = op_names_bb84.index("reset")
    if_idx = op_names_bb84.index("if_else")
    bob_measure_idx = len(op_names_bb84) - 1 - op_names_bb84[::-1].index("measure")
    assert id_idx < eve_measure_idx < reset_idx < if_idx < bob_measure_idx

    qc_e91 = build_e91_attack_circuit(
        alice_angle=0.0, bob_angle=0.785398, intercept=True, eve_basis="Z"
    )
    op_names_e91 = [inst.operation.name for inst in qc_e91.data]
    last_id_idx = len(op_names_e91) - 1 - op_names_e91[::-1].index("id")
    first_measure_idx = op_names_e91.index("measure")
    e91_reset_idx = op_names_e91.index("reset")
    assert last_id_idx < first_measure_idx < e91_reset_idx


def test_eve_x_basis_measure_and_resend_exact_on_aer() -> None:
    """When Alice, Eve, and Bob all use X basis without noise, Bob recovers Alice's bit."""
    sim = AerSimulator(seed_simulator=12)
    circuits = [
        build_bb84_attack_circuit(0, "X", "X", intercept=True, eve_basis="X"),
        build_bb84_attack_circuit(1, "X", "X", intercept=True, eve_basis="X"),
    ]
    res = sim.run(circuits, shots=1, seed_simulator=12).result()

    # Format: "<eve> <bob>"
    assert next(iter(res.get_counts(0).keys())) == "0 0"
    assert next(iter(res.get_counts(1).keys())) == "1 1"


def test_bb84_zero_noise_full_intercept_resend_qber_approx_25_percent() -> None:
    """Attack 1 at zero channel noise yields ~25% BB84 QBER and 100% interception."""
    res = run_bb84_with_condition(
        condition=CONDITION_FULL_INTERCEPT_RESEND,
        num_pulses=1024,
        depolarizing_prob_override=0.0,
        seed=42,
    )
    assert res.attack_diagnostics.is_attack is True
    assert res.attack_diagnostics.num_intercepted == 1024
    assert 0.18 <= res.stats.qber <= 0.32
    assert 0.18 <= res.protocol_diagnostics.full_sifted_qber <= 0.32
    assert res.stats.accepted is False
    assert res.stats.operational_key_rate == 0.0


def test_bb84_zero_noise_partial_intercept_resend_lower_qber() -> None:
    """Attack 2 at zero noise intercepts ~20% of pulses and yields lower QBER (~5%)."""
    res = run_bb84_with_condition(
        condition=CONDITION_PARTIAL_INTERCEPT_RESEND,
        num_pulses=1024,
        partial_intercept_prob=0.20,
        depolarizing_prob_override=0.0,
        seed=42,
    )
    assert res.attack_diagnostics.is_attack is True
    assert 150 <= res.attack_diagnostics.num_intercepted <= 260
    assert 0.01 <= res.stats.qber <= 0.11
    assert res.stats.qber < 0.15


def test_bb84_strong_depolarizing_no_eve_interception() -> None:
    """Attack 3 applies p=0.10 depolarizing noise with zero Eve measurements."""
    res = run_bb84_with_condition(
        condition=CONDITION_STRONG_DEPOLARIZING,
        num_pulses=1024,
        seed=42,
    )
    assert res.attack_diagnostics.is_attack is True
    assert res.attack_diagnostics.depolarizing_prob == 0.10
    assert res.attack_diagnostics.num_intercepted == 0
    assert np.all(res.attack_diagnostics.eve_bits == -1)
    assert 0.02 <= res.stats.qber <= 0.10


def test_bb84_zero_noise_basis_biased_intercept_resend_asymmetry() -> None:
    """Attack 4 (80% Z / 20% X) exhibits ~10% Z-basis error vs ~40% X-basis error."""
    res = run_bb84_with_condition(
        condition=CONDITION_BASIS_BIASED_INTERCEPT_RESEND,
        num_pulses=1024,
        basis_biased_z_prob=0.80,
        depolarizing_prob_override=0.0,
        seed=42,
    )
    diag = res.attack_diagnostics
    z_fraction = float(np.mean(diag.eve_bases == "Z"))

    assert diag.num_intercepted == 1024
    assert 0.74 <= z_fraction <= 0.86
    assert diag.sifted_z_qber is not None and diag.sifted_x_qber is not None
    assert 0.05 <= diag.sifted_z_qber <= 0.18
    assert 0.30 <= diag.sifted_x_qber <= 0.50
    assert diag.sifted_x_qber - diag.sifted_z_qber > 0.15


def test_e91_full_intercept_resend_destroys_chsh_violation() -> None:
    """Attack 1 on Bob's qubit in E91 reduces CHSH below the Bell bound (S <= 2.0)."""
    normal = run_e91_with_condition(
        condition=CONDITION_NORMAL,
        num_pairs=1024,
        depolarizing_prob_override=0.0,
        seed=42,
    )
    attack = run_e91_with_condition(
        condition=CONDITION_FULL_INTERCEPT_RESEND,
        num_pairs=1024,
        depolarizing_prob_override=0.0,
        seed=42,
    )
    assert normal.attack_diagnostics.is_attack is False
    assert normal.attack_diagnostics.num_intercepted == 0
    assert normal.stats.chsh_s > 2.5

    assert attack.attack_diagnostics.is_attack is True
    assert attack.attack_diagnostics.num_intercepted == 1024
    assert attack.stats.chsh_s <= 2.0
    assert attack.stats.accepted is False
    assert attack.stats.operational_key_rate == 0.0
    assert 0.15 <= attack.stats.qber <= 0.35


def test_e91_partial_intercept_and_strong_depolarizing() -> None:
    """Verify E91 Attack 2 (20% intercept) and Attack 3 (p=0.10 depolarizing)."""
    partial = run_e91_with_condition(
        condition=CONDITION_PARTIAL_INTERCEPT_RESEND,
        num_pairs=1024,
        partial_intercept_prob=0.20,
        depolarizing_prob_override=0.0,
        seed=42,
    )
    assert partial.attack_diagnostics.is_attack is True
    assert 150 <= partial.attack_diagnostics.num_intercepted <= 260
    assert partial.stats.chsh_s < 2.75
    assert partial.stats.chsh_s > 1.8

    strong = run_e91_with_condition(
        condition=CONDITION_STRONG_DEPOLARIZING,
        num_pairs=1024,
        seed=42,
    )
    assert strong.attack_diagnostics.is_attack is True
    assert strong.attack_diagnostics.depolarizing_prob == 0.10
    assert strong.attack_diagnostics.num_intercepted == 0
    assert 0.04 <= strong.stats.qber <= 0.16


def test_basis_biased_attack_not_applicable_to_e91() -> None:
    """Attack 4 must be explicitly non-applicable to E91 and raise NotApplicableAttackError."""
    app = get_condition_applicability("e91", CONDITION_BASIS_BIASED_INTERCEPT_RESEND)
    assert app["applicable"] is False
    assert "E91" in app["reason"]

    with pytest.raises(NotApplicableAttackError):
        run_e91_with_condition(condition=CONDITION_BASIS_BIASED_INTERCEPT_RESEND, num_pairs=128)


def test_attack_labels_and_diagnostics_separated_from_features() -> None:
    """Verify detector-safe feature dicts exclude attack labels and intercept telemetry."""
    bb84_res = run_bb84_with_condition(CONDITION_FULL_INTERCEPT_RESEND, num_pulses=256, seed=5)
    e91_res = run_e91_with_condition(CONDITION_FULL_INTERCEPT_RESEND, num_pairs=256, seed=5)

    forbidden = {"condition", "is_attack", "num_intercepted", "intercept_mask", "eve_bases", "eve_bits"}
    assert forbidden.isdisjoint(bb84_res.stats.to_feature_dict().keys())
    assert forbidden.isdisjoint(e91_res.stats.to_feature_dict().keys())



@pytest.mark.parametrize("invalid_basis", ["Y", "A", ""])
def test_invalid_eve_basis_rejected(invalid_basis):
    """Verify that invalid Eve measurement bases are rejected."""
    with pytest.raises(ValueError, match="eve_basis"):
        build_bb84_attack_circuit(
            alice_bit=0,
            alice_basis="Z",
            bob_basis="Z",
            intercept=True,
            eve_basis=invalid_basis,
        )