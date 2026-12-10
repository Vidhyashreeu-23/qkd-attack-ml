"""Stage 0 environment, dependency, and structure verification tests."""

from pathlib import Path
import importlib
import sys

from src.utils import load_config


def test_python_version() -> None:
    """Verify Python 3.11 is active."""
    assert sys.version_info.major == 3
    assert sys.version_info.minor == 11


def test_required_packages_importable() -> None:
    """Verify all required libraries can be imported."""
    required_modules = [
        "qiskit",
        "qiskit_aer",
        "numpy",
        "pandas",
        "sklearn",
        "torch",
        "matplotlib",
        "pytest",
        "yaml",
    ]
    for module_name in required_modules:
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_qiskit_aer_simulator_initializes() -> None:
    """Verify Qiskit AerSimulator can be imported and instantiated."""
    from qiskit_aer import AerSimulator

    simulator = AerSimulator()
    assert simulator.name == "aer_simulator"


def test_project_structure_exists() -> None:
    """Verify the Stage 0 directory and file layout exists."""
    expected_paths = [
        Path("src/__init__.py"),
        Path("src/bb84.py"),
        Path("src/e91.py"),
        Path("src/channel.py"),
        Path("src/attacks.py"),
        Path("src/dataset.py"),
        Path("src/detectors.py"),
        Path("src/evaluation.py"),
        Path("src/utils.py"),
        Path("tests"),
        Path("data"),
        Path("results/figures"),
        Path("results/tables"),
        Path("config.yaml"),
        Path("requirements.txt"),
        Path("main.py"),
        Path("README.md"),
    ]
    for path in expected_paths:
        assert path.exists(), f"Missing expected path: {path}"


def test_config_loads() -> None:
    """Verify config.yaml parses cleanly and includes core sections."""
    config = load_config("config.yaml")
    assert "simulation" in config
    assert "protocols" in config
    assert "channel" in config
    assert "attacks" in config
    assert "detectors" in config
