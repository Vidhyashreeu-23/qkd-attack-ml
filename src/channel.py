"""Quantum channel noise modeling for BB84 and E91 simulations in Qiskit Aer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from qiskit import QuantumCircuit
from qiskit_aer.noise import NoiseModel, depolarizing_error


@dataclass(frozen=True)
class ChannelConfig:
    """Configuration for single-qubit depolarizing quantum channel noise."""

    depolarizing_prob: float = 0.02

    def __post_init__(self) -> None:
        if not 0.0 <= self.depolarizing_prob <= 1.0:
            raise ValueError("depolarizing_prob must be between 0.0 and 1.0.")


def build_depolarizing_noise_model(
    depolarizing_prob: float = 0.02,
    target_gate: str = "id",
) -> NoiseModel | None:
    """Build a Qiskit Aer NoiseModel applying 1-qubit depolarizing error to channel gates.

    Returns ``None`` when ``depolarizing_prob == 0.0`` so simulations execute noiselessly.
    """
    if not 0.0 <= depolarizing_prob <= 1.0:
        raise ValueError("depolarizing_prob must be between 0.0 and 1.0.")
    if depolarizing_prob == 0.0:
        return None

    noise_model = NoiseModel()
    error = depolarizing_error(depolarizing_prob, 1)
    noise_model.add_all_qubit_quantum_error(error, [target_gate])
    return noise_model


def append_channel_transmission(
    circuit: QuantumCircuit,
    qubits: int | Sequence[int],
) -> QuantumCircuit:
    """Insert channel transmission identity gates bounded by barriers.

    Placing explicit ``id`` gates before Eve's operations ensures Qiskit Aer
    applies channel depolarizing noise prior to any eavesdropping measurement.
    """
    qubit_list = [qubits] if isinstance(qubits, int) else list(qubits)
    if not qubit_list:
        raise ValueError("At least one target qubit must be provided.")

    circuit.barrier()
    for qubit in qubit_list:
        circuit.id(qubit)
    circuit.barrier()
    return circuit


def get_condition_depolarizing_prob(
    condition: str,
    baseline_prob: float = 0.02,
    strong_prob: float = 0.10,
) -> float:
    """Return the channel depolarizing probability for a given simulation condition."""
    if not (0.0 <= baseline_prob <= 1.0 and 0.0 <= strong_prob <= 1.0):
        raise ValueError("Depolarizing probabilities must be between 0.0 and 1.0.")
    if condition == "strong_depolarizing":
        return strong_prob
    return baseline_prob
