# Streamlit Frontend — BB84 and E91 Under Attack

This directory contains an isolated, read-only-first Streamlit dashboard for:

**"BB84 and E91 Under Attack: Simulating Eavesdropping in Qiskit Aer and Detecting It with Machine Learning"**

All quantum circuits, noise models, dataset generation, train/validation/test splitting, detector calibration, and evaluation logic remain strictly in `src/` and `main.py` without modification.

---

## 1. Installation

From the repository root using Python 3.11:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` includes `streamlit` alongside all existing backend dependencies (`qiskit`, `qiskit-aer`, `numpy`, `pandas`, `scikit-learn`, `torch`, `matplotlib`, `pytest`, `pyyaml`).

---

## 2. Launching the Frontend

Run from the repository root:

```powershell
.\.venv\Scripts\streamlit.exe run ui/app.py
```

The command-line pipeline continues to work independently:

```powershell
.\.venv\Scripts\python.exe main.py
```

---

## 3. Architecture & Backend Wiring

| File | Role |
|---|---|
| `ui/__init__.py` | Frontend package marker |
| `ui/backend_adapter.py` | Safe adapter calling existing backend functions & reading existing artifacts |
| `ui/components.py` | Reusable KPI cards, status badges, and dark-themed Altair charts |
| `ui/styles.css` | Dark navy/charcoal scientific dashboard styling |
| `ui/app.py` | Streamlit application with sections **A–G** |
| `.streamlit/config.toml` | Streamlit dark theme defaults |

### Functions & Files Supplying Displayed Data

- **Configuration & Modes**: `src.utils.load_config`, `src.utils.resolve_dataset_mode_streams` reading `config.yaml`.
- **Protocol & Attack Applicability**: `src.attacks.is_condition_applicable`, `src.attacks.get_condition_applicability`, `data/dataset_applicability.csv`.
- **Single-Session Aer Probe**: `src.attacks.run_bb84_with_condition`, `src.attacks.run_e91_with_condition`.
- **Isolated Full Pipeline Execution**: `main.run_pipeline` invoked with an isolated `ui_outputs/ui_config.yaml`.
- **Metrics & Comparison Charts**:
  - `results/tables/bb84_overall_metrics.csv`
  - `results/tables/bb84_by_condition_metrics.csv`
  - `results/tables/e91_overall_metrics.csv`
  - `results/tables/e91_by_condition_metrics.csv`
- **Held-Out Test Predictions & Confusion Summary**:
  - Read-only load of `results/cache/evaluation_cache.pkl` (`ProtocolEvaluationResult.test_predictions_df`, `detectors`, `split`).
  - Fallback reconstruction strictly on saved `test_streams` via `src.evaluation.evaluate_fitted_protocol` if `evaluation_cache.pkl` is absent while `{protocol}_detectors.pkl` and datasets exist.
- **Leakage Verification**: `src.detectors.validate_detector_feature_columns`, `src.detectors.PRIMARY_ML_FEATURES`, `src.detectors.FORBIDDEN_DETECTOR_COLUMNS`, `src.dataset.LABEL_AND_ID_COLUMNS`, `src.dataset.DIAGNOSTIC_COLUMNS`.
- **Datasets**: Read-only access to `data/bb84_dataset.csv`, `data/e91_dataset.csv`, and `.meta.json` sidecars.
- **Generated Figures**: `results/figures/*.png` (all 7 evaluation PNGs).

---

## 4. UI-Specific Output Directory (`ui_outputs/`)

Original `data/`, `results/`, and `config.yaml` are never overwritten by the frontend.
Any pipeline run triggered from the UI generates `ui_outputs/ui_config.yaml` and writes all outputs under:

- `ui_outputs/data/` (`bb84_dataset.csv`, `e91_dataset.csv`, `dataset_applicability.csv`, `*.meta.json`)
- `ui_outputs/results/tables/` (evaluation metric CSVs)
- `ui_outputs/results/figures/` (7 evaluation PNGs)
- `ui_outputs/results/cache/` (model & evaluation cache)
- `ui_outputs/probes/last_probe.json` (latest single-session probe summary)
- `ui_outputs/last_run_meta.json` (latest pipeline run metadata)
- `ui_outputs/.pipeline.lock` (process/file concurrency lock during active runs)

---

## 5. Functional Features & Current Backend Limitations

### Fully Functional Features
- **A. Overview**: Real artifact inventory, protocol/detector summaries, and verified KPI cards.
- **B. Simulation Configuration**: Real controls for protocol, condition, detector focus, dataset mode (`development`, `reduced`, `full`), pipeline stage (`all`, `data`, `train`, `evaluate`, `figures`), cache/parallel flags, and supported `config.yaml` simulation/noise/attack/FAR parameters.
- **C. Run Simulation**: Single-run locked execution into `ui_outputs/` via `main.run_pipeline`, plus single-session Qiskit Aer probes via `run_bb84_with_condition` / `run_e91_with_condition` with E91 Attack-4 exclusion enforced.
- **D. ML Prediction Display**: Held-out test prediction explorer (`actual` vs `predicted`, QBER, score, threshold, stream ID, session index, attack onset), binary confusion summary, and live zero-leakage audit.
- **E. Results & Metrics**: Interactive detector comparisons, BB84 vs E91 comparisons, per-condition breakdowns, QBER across sessions, CUSUM response, and operational key-rate charts.
- **F. Existing Dataset Explorer**: Read-only dimensions, condition distributions, column leakage-role inspection, and row filtering.
- **G. Existing Graph Viewer**: Single-figure and gallery inspection of all 7 backend Matplotlib PNGs with graceful missing-file handling.

### Backend Limitations Reflected Transparently in the UI
1. **Joint Pipeline Execution**: `main.run_pipeline` runs BB84 and E91 across all applicable conditions and all 4 detectors together (required for stratified stream splits, matched 1% FAR calibration, and cross-protocol figures). Use the **Single-Session Qiskit Aer Probe** mode when you want to execute only one selected protocol and condition.
2. **Binary Anomaly Detection vs Attack Classification**: The four detectors predict binary `alarm` (`0` = Normal, `1` = Attack Detected) rather than classifying which of the four attack types occurred.
3. **Individual Predictions Not Saved as CSVs**: `results/tables/` stores aggregate metrics only. Individual held-out test predictions are read from `results/cache/evaluation_cache.pkl` (or reconstructed in memory on `test_streams` from `*_detectors.pkl`). If those caches are removed, the UI falls back to displaying aggregate CSV metrics without fabricating row-level predictions.
4. **E91 Attack-4 Applicability**: `basis_biased_intercept_resend` is BB84-only and intentionally blocked for E91 in both dataset generation and single-session probes.
5. **Streamlit `AppTest` in Socket-Restricted Sandboxes**: On Windows, Streamlit's `AppTest` (`LocalScriptRunner`) calls `asyncio.new_event_loop()`, which relies on `socket.socketpair()` and blocks indefinitely if loopback socket binding is restricted by a sandbox. Accordingly, `tests/test_ui_adapter.py` verifies all backend adapter functions, isolated pipeline runs, Altair chart serialization, and all 7 UI section renderers directly without needing loopback sockets, while live `streamlit run ui/app.py` launch is verified separately with loopback port binding enabled.
