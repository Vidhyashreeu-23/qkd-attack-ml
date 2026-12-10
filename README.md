# BB84 and E91 Under Attack: Simulating Eavesdropping in Qiskit Aer and Detecting It with Machine Learning

An undergraduate-level intermediate mini-project simulating **BB84** and **E91** Quantum Key Distribution (QKD) protocols under quantum channel noise and four eavesdropping conditions using **Qiskit Aer**, and comparing classical statistical detectors against machine-learning detectors on labelled session-wise time-series datasets.

## Project Objectives

1. Implement **BB84** and **E91** QKD protocols using real quantum circuits in **Qiskit Aer**.
2. Simulate baseline channel noise and four eavesdropping/channel attack conditions.
3. Generate reproducible, labelled session-wise time-series datasets (`100` streams × `50` sessions × `1,024` pulses/pairs per applicable condition).
4. Compare four detectors—**Fixed Threshold**, **CUSUM**, **Random Forest**, and **Small LSTM**—under a matched **1% false-alarm target** without giving ML an exclusive CHSH-feature advantage.
5. Evaluate **detection delay**, **false-alarm rate**, **detection probability**, and **operational key rate** separately for BB84 and E91.

---

## Protocol Overview

### BB84 (Prepare-and-Measure)
Implemented in [src/bb84.py](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/src/bb84.py):
- Alice generates `1,024` random binary bits (`0`, `1`) and independent random preparation bases (`Z`, `X`), preparing `|0>`, `X|0> = |1>`, `H|0> = |+>`, or `HX|0> = |->` in Qiskit circuits.
- Bob independently chooses random measurement bases (`Z`, `X`), applying `H` before Z-basis measurement when using `X`.
- Circuits execute on `AerSimulator`. After classical basis reconciliation (sifting matching bases, ~50% of pulses), a random **50%** sample of sifted bits is publicly compared to estimate QBER and excluded from the operational key (~25% operational key rate).
- Assumed simulation acceptance rule: abort (`accepted = False`, operational key rate `0.0`) when `QBER > 0.11`.

### E91 (Entanglement-Based)
Implemented in [src/e91.py](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/src/e91.py):
- An entangled source generates `1,024` Bell pairs $|\Phi^+\rangle = (|00\rangle + |11\rangle)/\sqrt{2}$ using `H` and `CNOT` gates.
- Alice independently selects from measurement angles `(0, π/4, π/2)` and Bob independently selects from `(π/4, π/2, 3π/4)`, implemented via `Ry(-angle)` rotations before Z-basis measurement.
- Four setting pairs—`E(a1, b1)`, `E(a1, b3)`, `E(a3, b1)`, `E(a3, b3)`—compute the CHSH parameter $S = |E(a_1,b_1) - E(a_1,b_3) + E(a_3,b_1) + E(a_3,b_3)|$ (approaching $2\sqrt{2} \approx 2.828$ ideally).
- The two equal-angle pairs `(a2, b1) = (π/4, π/4)` and `(a3, b2) = (π/2, π/2)` (~2/9 = 22.2% of pairs) are sifted for key generation; a random 50% sample estimates QBER separately from CHSH (~11.1% operational key rate).
- Assumed simulation acceptance rule: accept when `S > 2.0` (operational key rate `0.0` otherwise).
- **Structural Key-Rate Difference:** BB84's higher operational key rate (~25% vs. ~11.1%) reflects how measurement settings are allocated (`2/4` matching bases in BB84 vs. `2/9` equal-angle key pairs and `4/9` CHSH test pairs in E91), not a performance ranking or claim of inherent security superiority.

---

## Channel Noise & Four Attack Conditions

Implemented in [src/channel.py](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/src/channel.py) and [src/attacks.py](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/src/attacks.py). All Eve intercept-resend actions execute **inside Qiskit Aer circuits** (`measure`, `reset`, conditional `if_test` resend) **after** channel depolarizing noise:

| Condition | Protocol Scope | Channel Noise (`p`) | Eve Action |
|---|---|---|---|
| `normal` | BB84, E91 | `0.02` | None |
| `full_intercept_resend` (Attack 1) | BB84, E91 | `0.02` | Intercepts 100% of signals (random `Z`/`X`; acts on Bob's qubit in E91) |
| `partial_intercept_resend` (Attack 2) | BB84, E91 | `0.02` | Intercepts each signal independently with probability `0.20` |
| `strong_depolarizing` (Attack 3) | BB84, E91 | `0.10` | None (replaces baseline `0.02` channel noise) |
| `basis_biased_intercept_resend` (Attack 4) | BB84 only | `0.02` | Intercepts 100% of pulses with `0.80` `Z` basis and `0.20` `X` basis |

### Why Attack 4 (`basis_biased_intercept_resend`) Is Not Applicable to E91
In BB84, Alice prepares single qubits in `Z` or `X`, so Eve biasing toward `Z` (`0.80`) vs. `X` (`0.20`) creates a sharp basis-dependent QBER asymmetry (`~10%` in `Z` vs. `~40%` in `X` at zero channel noise). In our E91 setup, Bell pairs are distributed symmetrically without `Z`/`X` state preparation by Alice, and key generation uses `(π/4, π/4)` and `(π/2, π/2)`. Because no BB84 `Z`/`X` preparation-basis pair exists in E91, Attack 4 has no direct equivalent and is explicitly marked `applicable = False` in [data/dataset_applicability.csv](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/data/dataset_applicability.csv) rather than simulated artificially.

---

## Dataset Structure & Generation

Implemented in [src/dataset.py](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/src/dataset.py):
- **Scale:** `100` independent streams × `50` sessions/stream = `5,000` sessions per applicable condition (`25,000` BB84 rows; `20,000` E91 rows), simulated with `1,024` pulses/pairs per session using template-grouped Qiskit Aer `memory=True` execution and reproducible seed `42` from [config.yaml](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/config.yaml).
- **Attack Timing:** Normal streams stay normal for all sessions `0–49` (`attack_active = 0`, `attack_onset = -1`). Attacked streams run normal operation in sessions `0–19` and activate the attack in sessions `20–49` (`attack_active = 1`, `attack_onset = 20`).
- **Leakage Separation:** Observable features (`qber`, `num_sifted_bits`, `num_sampled_bits`, `sifted_key_rate`, `raw_key_rate`, etc.) are strictly separated from labels/identifiers (`protocol`, `stream_condition`, `session_condition`, `stream_id`, `session_idx`, `attack_active`, `attack_onset`) and ground-truth diagnostics (`diag_depolarizing_prob`, `diag_intercept_prob`, `diag_num_intercepted`, `diag_full_sifted_qber`, `diag_operational_key_error_rate`).

---

## Detection Methods

Implemented in [src/detectors.py](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/src/detectors.py). Streams are split reproducibly **by complete `stream_id`** (`60%` train / `20%` validation / `20%` test, stratified by condition) with zero stream overlap and no test data used for calibration or tuning:

1. **Fixed Threshold (`FixedThresholdDetector`)**: Single-session threshold on overall `qber`, calibrated on normal validation streams for a `1%` session-level false-alarm target.
2. **CUSUM (`CUSUMDetector`)**: One-sided upper CUSUM on overall `qber`, $S_t = \max(0, S_{t-1} + (\text{qber}_t - k))$ reset per stream, with reference $k = \mu_0 + \sigma_0$ and threshold $h$ calibrated on normal validation streams for the `1%` false-alarm target.
3. **Random Forest (`RandomForestDetector`)**: Scikit-learn `RandomForestClassifier` trained on strictly causal per-stream rolling/diff/EMA features derived solely from the common primary observable set (`qber`, `num_sifted_bits`, `num_sampled_bits`, `sifted_key_rate`, `raw_key_rate`), tuned by validation ROC-AUC and calibrated on normal validation streams for `1%` FAR.
4. **Small LSTM (`LSTMDetector`)**: Lightweight unidirectional PyTorch `LSTM` (`hidden_size=24`, `1` layer) processing causal sequences of the same 5 standardized primary observables, checkpointed by validation loss and calibrated on normal validation streams for `1%` FAR.

**Fairness Rule:** Primary comparison excludes `chsh_s`, correlators, `operational_key_rate`, and `protocol_accepted` so ML receives no exclusive CHSH-feature advantage.

---

## Evaluation Metrics

Implemented in [src/evaluation.py](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/src/evaluation.py), evaluated separately for BB84 and E91 on held-out test streams (`basis_biased_intercept_resend` reported for BB84 only):

- **Calibrated Validation FAR (`val_calibrated_far`)**: Actual session-level FAR achieved on normal validation streams (`1,000` sessions) at the calibrated threshold.
- **False-Alarm Rate (`false_alarm_rate`)**: Mean session-level alarm rate across **normal test streams** (with cross-stream SD `false_alarm_rate_stream_std` and stream-level FAR `stream_false_alarm_rate`, the fraction of normal test streams with $\ge 1$ alarm).
- **Detection Probability (`stream_detection_probability`)**: Fraction of **attacked test streams** triggering $\ge 1$ alarm during `session_idx >= 20`, alongside per-stream post-onset session detection rate (`session_detection_rate_mean` / `std`) and pre-onset FAR (`pre_onset_far_mean`, sessions `0–19`).
- **Detection Delay (`detection_delay_*`)**: Sessions elapsed from attack onset (`session 20`) to the first post-onset alarm. Missed streams (`num_missed_streams`) are never dropped silently: `detection_delay_detected_mean` / `std` averages over detected streams (`NaN` if 0 detected), while `detection_delay_censored_mean` / `std` assigns the full post-onset horizon (`30` sessions) to missed streams.
- **Operational Key Rate**:
  - `normal_operational_key_rate_mean` / `std`: Detector-gated operational key rate on normal test streams (`raw_key_rate` if `alarm == 0`, `0.0` if aborted).
  - `attack_unflagged_key_rate_mean` / `std`: Detector-gated key rate slipping through unflagged during active attacks (`session_idx >= 20`; lower is safer), compared against the static protocol rule (`protocol_attack_key_rate_mean`).

---

## Directory Structure

```text
quantumproject/
├── src/
│   ├── __init__.py       # Package marker
│   ├── bb84.py           # BB84 protocol implementation
│   ├── e91.py            # E91 protocol implementation
│   ├── channel.py        # Depolarizing channel noise model
│   ├── attacks.py        # Four attack conditions via Aer circuits
│   ├── dataset.py        # Session-wise time-series dataset generator
│   ├── detectors.py      # Fixed Threshold, CUSUM, Random Forest, Small LSTM
│   ├── evaluation.py     # Test-stream metrics and Matplotlib figures
│   └── utils.py          # YAML configuration loader
├── tests/                # Pytest unit and integration tests
├── data/                 # Generated CSV datasets and applicability manifest
├── results/
│   ├── figures/          # 7 evaluation PNG figures
│   └── tables/           # 4 evaluation CSV tables
├── config.yaml           # Central experiment configuration and seeds
├── requirements.txt      # Python dependencies
├── main.py               # One-command reproducible pipeline
└── README.md             # Project documentation
```

---

## Installation & Execution

Requires **Python 3.11**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run Unit Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

### Run Complete Reproducible Pipeline (One Command)
Executes dataset generation, stream splitting, model training, validation calibration, test evaluation, CSV export, and regeneration of all 7 figures using [config.yaml](file:///c:/Users/vidhy/OneDrive/Desktop/quantumproject/config.yaml):

```powershell
.\.venv\Scripts\python.exe main.py
```

### Expected Output Locations
- **Datasets (`data/`)**: `bb84_dataset.csv`, `e91_dataset.csv`, `dataset_applicability.csv`
- **Evaluation Tables (`results/tables/`)**: `bb84_overall_metrics.csv`, `bb84_by_condition_metrics.csv`, `e91_overall_metrics.csv`, `e91_by_condition_metrics.csv`
- **Figures (`results/figures/`)**:
  1. `qber_timeseries.png`
  2. `detector_response_example.png`
  3. `cusum_statistic_over_time.png`
  4. `detection_delay_comparison.png`
  5. `false_alarm_rate_comparison.png`
  6. `detection_probability_comparison.png`
  7. `operational_key_rate_comparison.png`

---

## Assumptions and Limitations

### Protocol & Statistical Assumptions
- **Simulation Acceptance Rules:** BB84's `QBER <= 0.11` and E91's `S > 2.0` are treated strictly as assumed simulation acceptance rules, not universal finite-statistics security guarantees or rigorous security certificates.
- **No Post-Processing Stack:** Error correction (information reconciliation) and privacy amplification are not modelled; operational key rates measure raw remaining sifted bits after QBER sampling and acceptance/detector gating.
- **Finite-Sample Calibration:** Detectors are calibrated to a `1%` session-level FAR on `1,000` normal validation sessions (`20` streams × `50` sessions). Finite-sample variance causes test session FAR to fluctuate around `0.01`, and familywise stream-level FAR over 50-session normal streams is naturally higher than `1%`.
- **No Fabricated Significance:** Evaluation reports observed means and cross-stream standard deviations without fabricated confidence intervals or p-values.

### Known Limitations of Idealised Quantum Simulation
- **Single-Qubit Depolarizing Noise Only:** Channel noise uses an idealised single-qubit depolarizing gate (`id` targeted by `AerSimulator` `NoiseModel`) without optical fiber attenuation/photon loss, detector dark counts, afterpulsing, dead time, or polarization drift.
- **Single-Photon Idealism:** Simulations assume ideal single-photon sources and perfect Bell-pair generation without multi-photon emission (so photon-number-splitting attacks are excluded).
- **Individual Intercept-Resend Scope:** Eve performs independent single-pulse/single-qubit `Z`/`X` projective measurement and resend; collective/coherent ancilla attacks and classical-network routing delays are outside scope.
