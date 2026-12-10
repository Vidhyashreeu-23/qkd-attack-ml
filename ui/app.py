"""Streamlit Scientific Dashboard for BB84 and E91 Under Attack.

Isolated presentation layer built over ``ui/backend_adapter.py``.
Never modifies existing backend simulations, datasets, models, or baseline outputs.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path whether launched via `streamlit run ui/app.py` or module
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.attacks import ALL_CONDITIONS, BB84_CONDITIONS, E91_CONDITIONS, is_condition_applicable
from src.dataset import (
    BB84_DETECTOR_FEATURES,
    DIAGNOSTIC_COLUMNS,
    E91_DETECTOR_FEATURES,
    LABEL_AND_ID_COLUMNS,
)
from src.detectors import PRIMARY_ML_FEATURES, PRIMARY_QBER_FEATURE
from src.utils import VALID_DATASET_MODES
from ui.backend_adapter import (
    CONDITION_DISPLAY_NAMES,
    DETECTOR_DISPLAY_NAMES,
    UI_OUTPUTS_DIR,
    clear_stale_pipeline_lock,
    compute_binary_confusion_summary,
    get_detector_calibration_summary,
    get_source_paths,
    inspect_project_inventory,
    is_pipeline_locked,
    list_figures,
    load_applicability_manifest,
    load_dataset_dataframe,
    load_evaluation_predictions,
    load_metrics_tables,
    load_project_config,
    run_isolated_pipeline,
    run_leakage_audit,
    run_single_session_probe,
    ui_outputs_exist,
)
from ui.components import (
    chart_bb84_vs_e91_comparison,
    chart_by_condition_comparison,
    chart_cusum_response,
    chart_detector_metric_comparison,
    chart_operational_key_rate_breakdown,
    chart_qber_across_sessions,
    chart_stream_prediction_trajectory,
    render_callout,
    render_kpi_card,
    render_section_header,
    render_status_pill,
)


st.set_page_config(
    page_title="BB84 & E91 Under Attack — QKD Eavesdropping Observatory",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    css_path = Path(__file__).resolve().parent / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _init_session_state(cfg: dict[str, Any] | None) -> None:
    defaults_cfg = cfg or {}
    ds_cfg = defaults_cfg.get("dataset", {})
    sim_cfg = defaults_cfg.get("simulation", {})
    chan_cfg = defaults_cfg.get("channel", {})
    atk_cfg = defaults_cfg.get("attacks", {})
    det_cfg = defaults_cfg.get("detectors", {})
    proj_cfg = defaults_cfg.get("project", {})

    config_defaults: dict[str, Any] = {
        "protocol": "BB84",
        "condition": "partial_intercept_resend",
        "detector": "cusum",
        "exec_type": "Full Staged Pipeline (ui_outputs/)",
        "mode": str(ds_cfg.get("mode", "development")),
        "stage": "all",
        "force_regenerate": False,
        "parallel": True,
        "use_custom_params": False,
        "seed": int(proj_cfg.get("seed", 42)),
        "num_signals": int(sim_cfg.get("num_qubits_per_session", 1024)),
        "baseline_depol": float(chan_cfg.get("baseline_depolarizing_prob", 0.02)),
        "strong_depol": float(chan_cfg.get("strong_depolarizing_prob", 0.10)),
        "partial_prob": float(atk_cfg.get("partial_intercept_prob", 0.20)),
        "biased_z_prob": float(atk_cfg.get("basis_biased_z_prob", 0.80)),
        "target_far": float(det_cfg.get("target_far", 0.01)),
    }
    if "sim_config" not in st.session_state or not isinstance(st.session_state["sim_config"], dict):
        st.session_state["sim_config"] = dict(config_defaults)
    else:
        for k, v in config_defaults.items():
            st.session_state["sim_config"].setdefault(k, v)

    top_defaults: dict[str, Any] = {
        "data_source": "original",
        "sim_running": False,
        "last_pipeline_result": None,
        "last_probe_result": None,
    }
    for key, val in top_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.cache_data(show_spinner=False)
def _cached_dataset(protocol: str, source: str, mtime_ns: int) -> tuple[bool, pd.DataFrame | None, dict[str, Any], str | None]:
    _ = mtime_ns
    res = load_dataset_dataframe(protocol, source=source)
    return res.ok, res.data, res.meta, res.error


@st.cache_resource(show_spinner=False)
def _cached_eval_predictions(source: str, cache_sig: str) -> tuple[bool, Any, dict[str, Any], str | None]:
    _ = cache_sig
    res = load_evaluation_predictions(source=source)
    return res.ok, res.data, res.meta, res.error


def _get_file_sig(path: Path) -> str:
    if not path.exists():
        return "missing"
    stat = path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _fmt_metric(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "Not available"
    try:
        f = float(val)
        if np.isnan(f):
            return "Not available"
        return format(f, fmt)
    except (TypeError, ValueError):
        return "Not available"


def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Qiskit Aer Quantum Security &bull; ML Eavesdropping Detection</div>
            <h1 class="hero-title">BB84 and E91 Under Attack: Simulating Eavesdropping in Qiskit Aer and Detecting It with Machine Learning</h1>
            <p class="hero-subtitle">
                Interactive scientific observatory over the existing Qiskit Aer QKD simulation, labelled session-wise
                time-series datasets, and matched 1% false-alarm detector benchmark. Original backend logic, splits,
                datasets, and baseline results remain strictly preserved.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> tuple[str, str]:
    with st.sidebar:
        st.markdown("### Navigation")
        section = st.radio(
            "Dashboard Section",
            options=[
                "A. Overview",
                "B. Simulation Configuration",
                "C. Run Simulation",
                "D. ML Prediction Display",
                "E. Results & Metrics",
                "F. Existing Dataset Explorer",
                "G. Existing Graph Viewer",
            ],
            label_visibility="collapsed",
        )

        st.markdown('<hr class="sci-divider">', unsafe_allow_html=True)
        st.markdown("### Active Data Source")
        has_ui = ui_outputs_exist()
        source_options = ["original", "ui_outputs"] if has_ui else ["original"]
        source_labels = {
            "original": "Original Baseline (data/ & results/)",
            "ui_outputs": "UI Run Outputs (ui_outputs/)",
        }
        if st.session_state["data_source"] not in source_options:
            st.session_state["data_source"] = "original"

        selected_source = st.radio(
            "Data & Results Source",
            options=source_options,
            format_func=lambda s: source_labels[s],
            key="data_source",
        )
        if not has_ui:
            st.caption("No UI-generated runs in `ui_outputs/` yet. Run a pipeline simulation in Section C to inspect isolated UI outputs.")

        st.markdown('<hr class="sci-divider">', unsafe_allow_html=True)
        st.markdown("### Selected Experiment Context")
        sc = st.session_state["sim_config"]
        st.markdown(
            f"- **Protocol:** `{sc['protocol']}`\n"
            f"- **Condition:** `{sc['condition']}`\n"
            f"- **Detector:** `{DETECTOR_DISPLAY_NAMES.get(sc['detector'], sc['detector'])}`\n"
            f"- **Mode:** `{sc['mode']}`"
        )

    return section, selected_source


# ---------------------------------------------------------------------------
# A. OVERVIEW
# ---------------------------------------------------------------------------
def render_overview_section(source: str) -> None:
    render_section_header(
        "A. Project Overview & System Inventory",
        "Scientific summary of BB84 vs E91, benchmarked detectors, and verified artifact availability.",
    )

    inv = inspect_project_inventory(source)
    cfg = inv.get("config") or {}
    tables = inv["tables"]

    # Availability Pills Row
    st.markdown("#### Artifact & Dataset Availability")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        bb84_pill = render_status_pill(
            f"Available ({inv['bb84_meta'].get('row_count', '?')} rows)" if inv["bb84_dataset_exists"] and inv["bb84_meta"] else ("Available" if inv["bb84_dataset_exists"] else "Missing"),
            "ok" if inv["bb84_dataset_exists"] else "err",
        )
        st.markdown(f'<div class="info-card"><div class="info-card-title">BB84 Dataset {bb84_pill}</div><div class="info-card-body">5 conditions (normal + 4 attacks)</div></div>', unsafe_allow_html=True)
    with c2:
        e91_pill = render_status_pill(
            f"Available ({inv['e91_meta'].get('row_count', '?')} rows)" if inv["e91_dataset_exists"] and inv["e91_meta"] else ("Available" if inv["e91_dataset_exists"] else "Missing"),
            "ok" if inv["e91_dataset_exists"] else "err",
        )
        st.markdown(f'<div class="info-card"><div class="info-card-title">E91 Dataset {e91_pill}</div><div class="info-card-body">4 applicable conditions (Attack 4 excluded)</div></div>', unsafe_allow_html=True)
    with c3:
        tables_ok = sum(1 for r in tables.values() if r.ok)
        tbl_pill = render_status_pill(f"{tables_ok}/4 CSVs Ready" if tables_ok == 4 else f"{tables_ok}/4 Partial", "ok" if tables_ok == 4 else ("warn" if tables_ok > 0 else "err"))
        st.markdown(f'<div class="info-card"><div class="info-card-title">Evaluation Tables {tbl_pill}</div><div class="info-card-body">Overall &amp; by-condition held-out metrics</div></div>', unsafe_allow_html=True)
    with c4:
        fig_ok = inv["figures_available"]
        fig_tot = inv["figures_total"]
        fig_pill = render_status_pill(f"{fig_ok}/{fig_tot} PNGs" if fig_ok == fig_tot else f"{fig_ok}/{fig_tot} Partial", "ok" if fig_ok == fig_tot else ("warn" if fig_ok > 0 else "err"))
        st.markdown(f'<div class="info-card"><div class="info-card-title">Generated Figures {fig_pill}</div><div class="info-card-body">Cached eval bundle: {"Yes" if inv["eval_cache_exists"] else "No"}</div></div>', unsafe_allow_html=True)

    # Verified KPI cards ONLY from actual saved tables
    st.markdown("#### Verified Benchmark Highlights (Held-Out Test Set)")
    bb84_ov = tables["bb84_overall"].data if tables["bb84_overall"].ok else None
    e91_ov = tables["e91_overall"].data if tables["e91_overall"].ok else None

    if bb84_ov is None and e91_ov is None:
        st.info("No saved evaluation metric CSVs were found for this source. Run the pipeline or select the Original Baseline source to view verified KPIs.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            if bb84_ov is not None and len(bb84_ov) > 0:
                best_row = bb84_ov.sort_values(["detection_delay_censored_mean", "false_alarm_rate"]).iloc[0]
                render_kpi_card(
                    "BB84 Fastest Detector",
                    DETECTOR_DISPLAY_NAMES.get(best_row["detector"], str(best_row["detector"])),
                    delta=f"Mean delay: {_fmt_metric(best_row['detection_delay_censored_mean'], '.3f')} sessions",
                    muted=f"Stream det prob: {_fmt_metric(best_row['stream_detection_probability'], '.1%')} | Test FAR: {_fmt_metric(best_row['false_alarm_rate'], '.3f')}",
                )
            else:
                render_kpi_card("BB84 Fastest Detector", "Not available", muted="BB84 metrics CSV missing")

        with k2:
            if e91_ov is not None and len(e91_ov) > 0:
                best_e91 = e91_ov.sort_values(["detection_delay_censored_mean", "false_alarm_rate"]).iloc[0]
                render_kpi_card(
                    "E91 Lowest Mean Delay",
                    DETECTOR_DISPLAY_NAMES.get(best_e91["detector"], str(best_e91["detector"])),
                    delta=f"Mean delay: {_fmt_metric(best_e91['detection_delay_censored_mean'], '.3f')} sessions",
                    muted=f"Stream det prob: {_fmt_metric(best_e91['stream_detection_probability'], '.1%')} | Test FAR: {_fmt_metric(best_e91['false_alarm_rate'], '.3f')}",
                )
            else:
                render_kpi_card("E91 Lowest Mean Delay", "Not available", muted="E91 metrics CSV missing")

        with k3:
            if bb84_ov is not None and len(bb84_ov) > 0:
                missed_bb84 = int(bb84_ov["num_missed_streams"].sum())
                val_sessions = int(bb84_ov["num_normal_val_sessions"].iloc[0]) if "num_normal_val_sessions" in bb84_ov.columns else None
                render_kpi_card(
                    "BB84 Missed Attack Streams",
                    f"{missed_bb84}",
                    delta="Across all 4 detectors (80 test attack streams each)",
                    muted=f"Target FAR: {_fmt_metric(bb84_ov['target_far'].iloc[0], '.1%')} | Val normal sessions: {val_sessions if val_sessions is not None else 'Not available'}",
                )
            else:
                render_kpi_card("BB84 Missed Attack Streams", "Not available")

        with k4:
            if e91_ov is not None and len(e91_ov) > 0:
                missed_e91 = int(e91_ov["num_missed_streams"].sum())
                val_sessions_e = int(e91_ov["num_normal_val_sessions"].iloc[0]) if "num_normal_val_sessions" in e91_ov.columns else None
                render_kpi_card(
                    "E91 Missed Attack Streams",
                    f"{missed_e91}",
                    delta="Across all 4 detectors (60 test attack streams each)",
                    muted=f"Target FAR: {_fmt_metric(e91_ov['target_far'].iloc[0], '.1%')} | Val normal sessions: {val_sessions_e if val_sessions_e is not None else 'Not available'}",
                )
            else:
                render_kpi_card("E91 Missed Attack Streams", "Not available")

    # Protocol & Detector Overviews
    st.markdown("#### Protocol & Detector Architecture")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">BB84 (Prepare-and-Measure) <span class="status-pill pill-info">5 Conditions</span></div>
                <div class="info-card-body">
                    Alice prepares single-qubit states in random <code>Z</code> or <code>X</code> bases across
                    <code>1,024</code> pulses/session on Qiskit <code>AerSimulator</code>. Bob measures in random
                    <code>Z</code>/<code>X</code> bases, sifts matching bases (~50%), and publicly compares 50% of sifted
                    bits for QBER estimation (~25% operational key rate). Assumed simulation acceptance rule:
                    abort when <code>QBER &gt; 0.11</code>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_p2:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-title">E91 (Entanglement-Based) <span class="status-pill pill-violet">4 Conditions</span></div>
                <div class="info-card-body">
                    Source distributes Bell pairs <code>|&Phi;+&gt;</code> across <code>1,024</code> pairs/session.
                    Alice chooses angles <code>(0, &pi;/4, &pi;/2)</code> and Bob <code>(&pi;/4, &pi;/2, 3&pi;/4)</code>.
                    Four pairs estimate CHSH <code>S</code> (ideal <code>2&radic;2 &approx; 2.828</code>; accept when
                    <code>S &gt; 2.0</code>), while two equal-angle pairs sift keys (~11.1% operational key rate).
                    Attack 4 (basis-biased Z/X) is explicitly marked not applicable to E91.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Detection Algorithms & Existing Experiment Summary")
    d1, d2, d3, d4 = st.columns(4)
    det_cards = [
        ("Fixed Threshold", "Single-session upper quantile threshold on observed QBER calibrated on normal validation streams for 1% FAR."),
        ("CUSUM", "Causal one-sided upper CUSUM S_t = max(0, S_{t-1} + qber_t - k) with k = mu_0 + sigma_0 and h calibrated for 1% FAR."),
        ("Random Forest", "120-tree scikit-learn classifier over causal rolling/diff/EMA features from the 5 shared primary observables."),
        ("Small LSTM", "Unidirectional PyTorch LSTM (hidden=24, 1 layer) with validation early stopping & 1% normal-val FAR calibration."),
    ]
    for col, (name, desc) in zip((d1, d2, d3, d4), det_cards):
        with col:
            st.markdown(
                f'<div class="info-card"><div class="info-card-title">{name}</div><div class="info-card-body">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    if cfg:
        ds_cfg = cfg.get("dataset", {})
        chan_cfg = cfg.get("channel", {})
        atk_cfg = cfg.get("attacks", {})
        det_cfg = cfg.get("detectors", {})
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-card-title">Active Configuration Summary ({source})</div>
                <div class="info-card-body">
                    <strong>Seed:</strong> {cfg.get('project', {}).get('seed', 'N/A')} &bull;
                    <strong>Dataset Mode:</strong> {ds_cfg.get('mode', 'N/A')} ({ds_cfg.get('num_streams', 'N/A')} streams/condition &times; {ds_cfg.get('sessions_per_stream', 'N/A')} sessions, attack onset at session {ds_cfg.get('attack_onset_session', 'N/A')}) &bull;
                    <strong>Split:</strong> {int(det_cfg.get('split', {}).get('train_ratio', 0.6)*100)}% train / {int(det_cfg.get('split', {}).get('val_ratio', 0.2)*100)}% val / {int(det_cfg.get('split', {}).get('test_ratio', 0.2)*100)}% test by complete <code>stream_id</code> &bull;
                    <strong>Channel Noise:</strong> baseline p={chan_cfg.get('baseline_depolarizing_prob', 'N/A')}, strong p={chan_cfg.get('strong_depolarizing_prob', 'N/A')} &bull;
                    <strong>Partial Intercept:</strong> {atk_cfg.get('partial_intercept_prob', 'N/A')} &bull;
                    <strong>Basis-Biased Z/X:</strong> {atk_cfg.get('basis_biased_z_prob', 'N/A')} / {atk_cfg.get('basis_biased_x_prob', 'N/A')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if inv["applicability_ok"] and inv["applicability_df"] is not None:
        with st.expander("Condition Applicability Manifest (dataset_applicability.csv)", expanded=False):
            st.dataframe(inv["applicability_df"], width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# B. SIMULATION CONFIGURATION
# ---------------------------------------------------------------------------
def render_simulation_config_section(cfg: dict[str, Any] | None) -> None:
    render_section_header(
        "B. Simulation Configuration",
        "Configure genuinely supported backend parameters for either isolated pipeline execution or a single-session Qiskit Aer probe.",
    )

    if cfg is None:
        st.error("Unable to load `config.yaml`. Check that `config.yaml` exists in the project root.")
        return

    sc = st.session_state["sim_config"]
    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        st.markdown("#### Experiment & Detector Selection")
        protocol_opts = ["BB84", "E91"]
        protocol = st.radio(
            "Protocol",
            options=protocol_opts,
            index=protocol_opts.index(sc["protocol"]) if sc["protocol"] in protocol_opts else 0,
            horizontal=True,
            key="w_cfg_protocol",
            help="Select BB84 (prepare-and-measure) or E91 (entanglement-based Bell pairs).",
        )
        sc["protocol"] = protocol

        cond_opts = list(ALL_CONDITIONS)
        condition = st.selectbox(
            "Attack / Channel Condition",
            options=cond_opts,
            index=cond_opts.index(sc["condition"]) if sc["condition"] in cond_opts else 0,
            format_func=lambda c: CONDITION_DISPLAY_NAMES.get(c, c),
            key="w_cfg_condition",
            help="Attack 4 (basis_biased_intercept_resend) applies to BB84 only and is explicitly excluded for E91.",
        )
        sc["condition"] = condition

        applicable = is_condition_applicable(protocol.lower(), condition)
        if not applicable:
            st.warning(
                f"**Condition Not Applicable to {protocol}:** `basis_biased_intercept_resend` targets BB84's Z/X "
                "single-qubit preparation bases and has no direct equivalent in E91. Single-session E91 probes "
                "for this condition are blocked by `src.attacks.resolve_attack_spec`, and full pipeline runs "
                "automatically exclude it from E91."
            )

        det_opts = list(DETECTOR_DISPLAY_NAMES.keys())
        detector_key = st.selectbox(
            "Primary Detector Focus",
            options=det_opts,
            index=det_opts.index(sc["detector"]) if sc["detector"] in det_opts else 0,
            format_func=lambda k: DETECTOR_DISPLAY_NAMES[k],
            key="w_cfg_detector",
            help="Selects the detector highlighted in live probes, ML prediction inspection, and metric views.",
        )
        sc["detector"] = detector_key

        st.markdown("#### Backend Execution Mode")
        exec_opts = [
            "Full Staged Pipeline (ui_outputs/)",
            "Single-Session Qiskit Aer Probe",
        ]
        exec_type = st.radio(
            "Execution Mode",
            options=exec_opts,
            index=exec_opts.index(sc["exec_type"]) if sc["exec_type"] in exec_opts else 0,
            key="w_cfg_exec_type",
            help=(
                "Full Staged Pipeline invokes main.run_pipeline() into ui_outputs/ (jointly running BB84 & E91, "
                "all applicable conditions, and all 4 detectors). Single-Session Probe executes one Qiskit Aer session "
                "exclusively for the selected protocol and condition."
            ),
        )
        sc["exec_type"] = exec_type

        if exec_type == "Full Staged Pipeline (ui_outputs/)":
            c_m, c_s = st.columns(2)
            with c_m:
                mode_opts = list(VALID_DATASET_MODES)
                sc["mode"] = st.selectbox(
                    "Dataset Simulation Mode",
                    options=mode_opts,
                    index=mode_opts.index(sc["mode"]) if sc["mode"] in mode_opts else 0,
                    format_func=lambda m: f"{m} ({cfg['dataset']['modes'][m]} streams/cond)",
                    key="w_cfg_mode",
                    help="Configured in config.yaml -> dataset.modes.",
                )
            with c_s:
                stage_opts = ["all", "data", "train", "evaluate", "figures"]
                sc["stage"] = st.selectbox(
                    "Pipeline Stage",
                    options=stage_opts,
                    index=stage_opts.index(sc["stage"]) if sc["stage"] in stage_opts else 0,
                    key="w_cfg_stage",
                    help="Maps directly to main.run_pipeline(..., stage=...).",
                )
            c_f, c_p = st.columns(2)
            with c_f:
                sc["force_regenerate"] = st.checkbox(
                    "Force Regenerate (Bypass SHA-256 Cache)",
                    value=bool(sc["force_regenerate"]),
                    key="w_cfg_force_regenerate",
                )
            with c_p:
                sc["parallel"] = st.checkbox(
                    "Parallel Aer Execution",
                    value=bool(sc["parallel"]),
                    key="w_cfg_parallel",
                )

        st.markdown("#### Supported Backend Parameters")
        use_custom = st.checkbox(
            "Customize supported simulation parameters (otherwise exact config.yaml defaults are used)",
            value=bool(sc["use_custom_params"]),
            key="w_cfg_use_custom_params",
        )
        sc["use_custom_params"] = use_custom
        if use_custom:
            p1, p2 = st.columns(2)
            with p1:
                sc["seed"] = int(
                    st.number_input("Random Seed", min_value=0, max_value=999999, value=int(sc["seed"]), step=1, key="w_cfg_seed")
                )
                sig_opts = [64, 128, 256, 512, 1024, 2048]
                sc["num_signals"] = int(
                    st.select_slider(
                        "Pulses / Pairs per Session",
                        options=sig_opts,
                        value=int(sc["num_signals"]) if int(sc["num_signals"]) in sig_opts else 1024,
                        key="w_cfg_num_signals",
                    )
                )
                sc["baseline_depol"] = float(
                    st.slider(
                        "Baseline Depolarizing Noise (p)",
                        min_value=0.0,
                        max_value=0.25,
                        value=float(sc["baseline_depol"]),
                        step=0.005,
                        format="%.3f",
                        key="w_cfg_baseline_depol",
                    )
                )
            with p2:
                sc["strong_depol"] = float(
                    st.slider(
                        "Strong Depolarizing Noise (Attack 3)",
                        min_value=0.02,
                        max_value=0.40,
                        value=float(sc["strong_depol"]),
                        step=0.01,
                        format="%.2f",
                        key="w_cfg_strong_depol",
                    )
                )
                sc["partial_prob"] = float(
                    st.slider(
                        "Partial Intercept Probability (Attack 2)",
                        min_value=0.05,
                        max_value=1.0,
                        value=float(sc["partial_prob"]),
                        step=0.05,
                        format="%.2f",
                        key="w_cfg_partial_prob",
                    )
                )
                sc["biased_z_prob"] = float(
                    st.slider(
                        "Basis-Biased Z Probability (Attack 4, BB84)",
                        min_value=0.50,
                        max_value=0.95,
                        value=float(sc["biased_z_prob"]),
                        step=0.05,
                        format="%.2f",
                        key="w_cfg_biased_z_prob",
                    )
                )
            if exec_type == "Full Staged Pipeline (ui_outputs/)":
                sc["target_far"] = float(
                    st.slider(
                        "Calibration Target FAR",
                        min_value=0.005,
                        max_value=0.10,
                        value=float(sc["target_far"]),
                        step=0.005,
                        format="%.3f",
                        key="w_cfg_target_far",
                    )
                )
        else:
            st.caption(
                "Using exact `config.yaml` defaults: "
                f"seed={cfg['project']['seed']}, pulses/pairs={cfg['simulation']['num_qubits_per_session']}, "
                f"baseline p={cfg['channel']['baseline_depolarizing_prob']}, strong p={cfg['channel']['strong_depolarizing_prob']}, "
                f"partial intercept={cfg['attacks']['partial_intercept_prob']}, biased Z={cfg['attacks']['basis_biased_z_prob']}, "
                f"target FAR={cfg['detectors']['target_far']}."
            )

    with col_right:
        st.markdown("#### Current Selected Configuration")
        active_seed = sc["seed"] if use_custom else cfg["project"]["seed"]
        active_signals = sc["num_signals"] if use_custom else cfg["simulation"]["num_qubits_per_session"]
        active_b_depol = sc["baseline_depol"] if use_custom else cfg["channel"]["baseline_depolarizing_prob"]
        active_s_depol = sc["strong_depol"] if use_custom else cfg["channel"]["strong_depolarizing_prob"]
        active_part = sc["partial_prob"] if use_custom else cfg["attacks"]["partial_intercept_prob"]
        active_z = sc["biased_z_prob"] if use_custom else cfg["attacks"]["basis_biased_z_prob"]
        active_far = sc["target_far"] if use_custom else cfg["detectors"]["target_far"]

        summary_rows = [
            ("Protocol Focus", protocol),
            ("Condition Focus", f"{condition} ({'Applicable' if applicable else 'Not Applicable'})"),
            ("Detector Focus", DETECTOR_DISPLAY_NAMES[detector_key]),
            ("Execution Mode", exec_type),
            ("Parameter Source", "Custom UI Overrides (isolated)" if use_custom else "Exact config.yaml Defaults"),
            ("Seed", str(active_seed)),
            ("Pulses / Bell Pairs per Session", str(active_signals)),
            ("Baseline Channel Noise (p)", f"{active_b_depol:.3f}"),
            ("Strong Depolarizing Noise (p)", f"{active_s_depol:.2f}"),
            ("Partial Intercept Prob", f"{active_part:.2f}"),
            ("Basis-Biased Z Prob (BB84)", f"{active_z:.2f}"),
            ("Target False-Alarm Rate", f"{active_far:.3f}"),
        ]
        if exec_type == "Full Staged Pipeline (ui_outputs/)":
            m = sc["mode"]
            summary_rows.extend(
                [
                    ("Dataset Mode", f"{m} ({cfg['dataset']['modes'][m]} streams/condition)"),
                    ("Pipeline Stage", sc["stage"]),
                    ("Force Regenerate", str(sc["force_regenerate"])),
                    ("Parallel Aer", str(sc["parallel"])),
                    ("Isolated Output Directory", "ui_outputs/"),
                ]
            )
        st.dataframe(
            pd.DataFrame(summary_rows, columns=["Parameter", "Selected Value"]),
            width="stretch",
            hide_index=True,
        )

        render_callout(
            "Pipeline Scope Note: main.run_pipeline() executes BB84 and E91 across all applicable conditions "
            "and trains/calibrates all 4 detectors together to preserve stratified stream splits and matched 1% FAR "
            "calibration. Use Single-Session Qiskit Aer Probe when you want to execute only the selected protocol and condition.",
            variant="violet",
        )


# ---------------------------------------------------------------------------
# C. RUN SIMULATION
# ---------------------------------------------------------------------------
def render_run_simulation_section(cfg: dict[str, Any] | None) -> None:
    render_section_header(
        "C. Run Simulation",
        "Safely execute the existing backend into isolated UI output paths without altering data/ or results/.",
    )

    if cfg is None:
        st.error("Cannot run simulation because `config.yaml` failed to load.")
        return

    sc = st.session_state["sim_config"]
    exec_type = sc["exec_type"]
    protocol = sc["protocol"]
    condition = sc["condition"]
    detector_key = sc["detector"]
    use_custom = sc["use_custom_params"]

    c_info1, c_info2 = st.columns([1.4, 1.0])
    with c_info1:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-card-title">Ready to Execute: {exec_type}</div>
                <div class="info-card-body">
                    <strong>Selected Protocol:</strong> <code>{protocol}</code> &bull;
                    <strong>Condition:</strong> <code>{condition}</code> &bull;
                    <strong>Detector Focus:</strong> <code>{DETECTOR_DISPLAY_NAMES[detector_key]}</code><br>
                    <strong>Output Isolation:</strong> Original <code>data/</code>, <code>results/</code>, and <code>config.yaml</code> remain untouched.
                    Pipeline runs save exclusively to <code>ui_outputs/</code>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_info2:
        if exec_type == "Full Staged Pipeline (ui_outputs/)":
            mode = sc["mode"]
            n_streams = cfg["dataset"]["modes"].get(mode, "?")
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">Pipeline Scope Notice</div>
                    <div class="info-card-body">
                        Mode <code>{mode}</code> ({n_streams} streams/condition), stage <code>{sc['stage']}</code>.
                        Both protocols, all applicable conditions, and all 4 detectors run together via <code>main.run_pipeline</code>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="info-card">
                    <div class="info-card-title">Single-Session Probe Scope</div>
                    <div class="info-card-body">
                        Runs 1 Qiskit Aer session via <code>src.attacks.run_*_with_condition</code> for the selected
                        protocol and condition, and scores it with the cached detector if available.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    locked = is_pipeline_locked()
    if locked and not st.session_state["sim_running"]:
        st.warning("A pipeline lock file (`ui_outputs/.pipeline.lock`) is currently active. Simultaneous pipeline runs are blocked.")
        if st.button("Clear Stale Lock (only if previous run was interrupted)"):
            if clear_stale_pipeline_lock():
                st.success("Stale lock cleared.")
                st.rerun()
            else:
                st.error("Pipeline is actively running in this process and cannot be cleared.")

    disabled_run = st.session_state["sim_running"] or (
        exec_type == "Full Staged Pipeline (ui_outputs/)" and locked
    )

    param_kwargs: dict[str, Any] = {}
    if use_custom:
        param_kwargs = {
            "seed": int(sc["seed"]),
            "num_signals": int(sc["num_signals"]),
            "baseline_depolarizing_prob": float(sc["baseline_depol"]),
            "strong_depolarizing_prob": float(sc["strong_depol"]),
            "partial_intercept_prob": float(sc["partial_prob"]),
            "basis_biased_z_prob": float(sc["biased_z_prob"]),
        }

    run_clicked = st.button(
        "Run Simulation",
        type="primary",
        disabled=disabled_run,
        width="stretch",
    )

    if run_clicked:
        st.session_state["sim_running"] = True
        try:
            if exec_type == "Full Staged Pipeline (ui_outputs/)":
                with st.status("Executing isolated QKD & ML pipeline into ui_outputs/...", expanded=True) as status:
                    st.write(
                        f"Invoking `main.run_pipeline(mode={sc['mode']!r}, "
                        f"stage={sc['stage']!r})` with isolated `ui_outputs/ui_config.yaml`..."
                    )
                    res = run_isolated_pipeline(
                        mode=sc["mode"],
                        stage=sc["stage"],
                        force_regenerate=bool(sc["force_regenerate"]),
                        parallel=bool(sc["parallel"]),
                        target_far=float(sc["target_far"]) if use_custom else None,
                        **param_kwargs,
                    )
                    st.session_state["last_pipeline_result"] = res
                    if res.get("ok"):
                        _cached_dataset.clear()
                        _cached_eval_predictions.clear()
                        st.session_state["data_source"] = "ui_outputs"
                        status.update(
                            label=f"Pipeline completed in {res['elapsed_s']} s (saved to ui_outputs/)",
                            state="complete",
                        )
                    else:
                        status.update(label="Pipeline execution failed", state="error")
            else:
                with st.status(f"Running {protocol} single-session Qiskit Aer simulation...", expanded=True) as status:
                    probe_kwargs = dict(param_kwargs)
                    probe_kwargs.setdefault("seed", int(cfg["project"]["seed"]))
                    res = run_single_session_probe(
                        protocol=protocol.lower(),
                        condition=condition,
                        detector_key=detector_key,
                        source_for_detector=st.session_state.get("data_source", "original"),
                        **probe_kwargs,
                    )
                    st.session_state["last_probe_result"] = res
                    if res.get("ok"):
                        status.update(
                            label=f"Single-session {protocol} simulation completed in {res['elapsed_s']} s",
                            state="complete",
                        )
                    else:
                        status.update(label="Single-session probe blocked or failed", state="error")
        finally:
            st.session_state["sim_running"] = False

    # Display last run outputs cleanly
    last_pipe = st.session_state.get("last_pipeline_result")
    if last_pipe is not None:
        st.markdown("#### Latest Isolated Pipeline Run")
        if last_pipe.get("ok"):
            meta = last_pipe["run_meta"]
            st.success(
                f"Pipeline succeeded in {last_pipe['elapsed_s']} s | Mode: `{meta['mode']}` | "
                f"Stage: `{meta['stage']}` | Outputs saved under `ui_outputs/`. "
                "Active data source switched to **UI Run Outputs (`ui_outputs/`)**."
            )
            if last_pipe.get("logs"):
                with st.expander("Pipeline Execution Output Log", expanded=True):
                    st.code(last_pipe["logs"], language="text")
        else:
            st.error(f"Pipeline error: {last_pipe.get('error', 'Unknown error')}")
            if last_pipe.get("logs"):
                with st.expander("Execution Log", expanded=False):
                    st.code(last_pipe["logs"], language="text")

    last_probe = st.session_state.get("last_probe_result")
    if last_probe is not None:
        st.markdown("#### Latest Single-Session Qiskit Aer Probe")
        if not last_probe.get("ok"):
            if last_probe.get("not_applicable"):
                st.warning(last_probe["error"])
            else:
                st.error(last_probe.get("error", "Probe failed."))
        else:
            stats = last_probe["stats"]
            diag = last_probe["diagnostics"]
            det_eval = last_probe["detector_eval"]

            p1, p2, p3, p4 = st.columns(4)
            with p1:
                render_kpi_card("Estimated QBER", f"{stats['qber']:.4f}", delta=f"Full sifted QBER: {diag['full_sifted_qber']:.4f}")
            with p2:
                if last_probe["protocol"] == "e91":
                    render_kpi_card("CHSH Parameter S", f"{stats['chsh_s']:.4f}", delta=f"Protocol rule: {stats['status']}")
                else:
                    render_kpi_card("Sifted Bits", f"{stats['num_sifted_bits']}", delta=f"Protocol rule: {stats['status']}")
            with p3:
                render_kpi_card("Operational Key Rate", f"{stats['operational_key_rate']:.4f}", delta=f"Raw rate: {stats['raw_key_rate']:.4f}")
            with p4:
                render_kpi_card("Eve Intercepted Signals", f"{diag['num_intercepted']}", delta=f"Channel depol p={diag['depolarizing_prob']:.3f}")

            if det_eval.get("available"):
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="info-card-title">
                            Cached Detector Score ({det_eval['detector_display']})
                            {render_status_pill(det_eval['predicted_label'], 'err' if det_eval['alarm'] == 1 else 'ok')}
                        </div>
                        <div class="info-card-body">
                            <strong>Actual Condition:</strong> <code>{det_eval['actual_label']}</code> &bull;
                            <strong>Predicted Label:</strong> <code>{det_eval['predicted_label']}</code> &bull;
                            <strong>Score:</strong> <code>{det_eval['score']:.5f}</code><br>
                            <span style="color:#94a3b8;">{det_eval['note']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.info(det_eval.get("reason", "No cached detector available for single-session scoring."))


# ---------------------------------------------------------------------------
# D. ML PREDICTION DISPLAY
# ---------------------------------------------------------------------------
def render_ml_predictions_section(source: str) -> None:
    render_section_header(
        "D. ML & Statistical Detector Predictions (Held-Out Test Streams)",
        "Inspect genuine model predictions vs ground-truth labels on the held-out 20% test partition with zero data leakage.",
    )

    paths = get_source_paths(source)
    eval_sig = "|".join(
        [
            _get_file_sig(paths.cache_dir / "evaluation_cache.pkl"),
            _get_file_sig(paths.cache_dir / "bb84_detectors.pkl"),
            _get_file_sig(paths.cache_dir / "e91_detectors.pkl"),
        ]
    )
    ok, eval_bundle, meta, err = _cached_eval_predictions(source, eval_sig)

    if not ok or eval_bundle is None:
        st.warning(
            err
            or "Individual per-session predictions are not persisted as CSVs and no cached evaluation bundle was found."
        )
        tables = load_metrics_tables(source)
        st.markdown("#### Available Aggregate Test Metrics")
        for key, label in (("bb84_overall", "BB84 Overall Metrics"), ("e91_overall", "E91 Overall Metrics")):
            if tables[key].ok:
                st.markdown(f"**{label}**")
                st.dataframe(tables[key].data, width="stretch", hide_index=True)
            else:
                st.info(f"{label}: {tables[key].error}")
        return

    # Leakage Audit Panel
    audit = run_leakage_audit(eval_bundle)
    with st.expander(
        f"Zero-Leakage & Split Integrity Verification ({'PASSED' if audit['all_passed'] else 'WARNING'})",
        expanded=False,
    ):
        for chk in audit["checks"]:
            icon = "✅" if chk["passed"] else "❌"
            st.markdown(f"- {icon} **{chk['check']}**: {chk['detail']}")

    render_callout(
        f"Prediction Origin: Loaded genuine held-out test evaluations via `{meta.get('origin', 'cache')}`. "
        "Detectors perform binary anomaly/attack detection (`alarm = 1` -> Attack Detected, `alarm = 0` -> Normal) "
        "from observable QBER and key-rate features only; actual attack categories (`stream_condition`) and `attack_active` "
        "are displayed strictly for post-hoc evaluation and never passed as model inputs."
    )

    c_p, c_d = st.columns(2)
    with c_p:
        proto = st.radio("Protocol", ["BB84", "E91"], horizontal=True, key="pred_proto").lower()
    with c_d:
        det_key = st.selectbox(
            "Detector",
            options=list(DETECTOR_DISPLAY_NAMES.keys()),
            index=list(DETECTOR_DISPLAY_NAMES.keys()).index(st.session_state["sim_config"]["detector"]),
            format_func=lambda k: DETECTOR_DISPLAY_NAMES[k],
            key="pred_det",
        )

    res = eval_bundle[proto]
    pred_df: pd.DataFrame = res.test_predictions_df
    detector_obj = res.detectors[det_key]
    cal = get_detector_calibration_summary(det_key, detector_obj)
    thresh_val = cal.get("threshold_value")

    # Calibration & Confusion Summary
    cm = compute_binary_confusion_summary(pred_df, det_key)
    st.markdown(f"#### {proto.upper()} — {DETECTOR_DISPLAY_NAMES[det_key]} Held-Out Test Summary")
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        render_kpi_card(
            cal.get("threshold_label", "Threshold"),
            _fmt_metric(thresh_val, ".5f"),
            delta=f"Target FAR: {_fmt_metric(cal.get('target_far'), '.1%')}",
            muted=f"Inputs: {', '.join(cal.get('features', []))}",
        )
    with col_m2:
        render_kpi_card(
            "Held-Out Test Rows",
            f"{cm.get('total', len(pred_df)):,}",
            delta=f"{len(res.split.test_streams)} test streams (20% split)",
            muted=f"Train: {len(res.split.train_streams)} | Val: {len(res.split.val_streams)} streams",
        )
    with col_m3:
        render_kpi_card(
            "Session-Level Recall (TPR)",
            _fmt_metric(cm.get("recall"), ".2%"),
            delta=f"TP={cm.get('tp', 0):,} | FN={cm.get('fn', 0):,}",
            muted="Across active attack sessions (t >= onset)",
        )
    with col_m4:
        render_kpi_card(
            "Session-Level Precision",
            _fmt_metric(cm.get("precision"), ".2%"),
            delta=f"FP={cm.get('fp', 0):,} | TN={cm.get('tn', 0):,}",
            muted=f"Overall session accuracy: {_fmt_metric(cm.get('accuracy'), '.2%')}",
        )

    # Stream Trajectory Inspector
    st.markdown("#### Interactive Test-Stream Trajectory Inspector")
    conditions_avail = sorted(pred_df["stream_condition"].unique().tolist())
    default_cond_idx = (
        conditions_avail.index("partial_intercept_resend")
        if "partial_intercept_resend" in conditions_avail
        else 0
    )
    f1, f2 = st.columns(2)
    with f1:
        sel_cond = st.selectbox(
            "Filter by Actual Stream Condition",
            options=conditions_avail,
            index=default_cond_idx,
            format_func=lambda c: CONDITION_DISPLAY_NAMES.get(c, c),
            key="pred_stream_cond",
        )
    cond_streams = sorted(pred_df[pred_df["stream_condition"] == sel_cond]["stream_id"].unique().tolist())
    with f2:
        sel_stream = st.selectbox("Select Held-Out Stream ID", options=cond_streams, key="pred_stream_id")

    stream_df = pred_df[pred_df["stream_id"] == sel_stream].sort_values("session_idx").copy()
    traj_chart = chart_stream_prediction_trajectory(stream_df, det_key, threshold_value=thresh_val)
    if traj_chart is not None:
        st.altair_chart(traj_chart, width="stretch", theme=None)

    # Tabular Actual vs Predicted view
    st.markdown("#### Session-Level Actual vs Predicted Records")
    score_col = f"score_{det_key}"
    alarm_col = f"alarm_{det_key}"
    view_scope = st.radio(
        "Table Scope",
        options=["Selected Stream (50 sessions)", "All Held-Out Test Rows (Filtered by Condition)"],
        horizontal=True,
        key="pred_table_scope",
    )
    src_df = stream_df if view_scope.startswith("Selected") else pred_df[pred_df["stream_condition"] == sel_cond].copy()

    display_df = pd.DataFrame(
        {
            "Stream ID": src_df["stream_id"],
            "Session Index": src_df["session_idx"],
            "Attack Onset": src_df["attack_onset"],
            "Observed QBER": src_df["qber"].round(5),
            "Actual Stream Condition": src_df["stream_condition"],
            "Actual Session Condition": src_df["session_condition"],
            "Actual Label (attack_active)": np.where(src_df["attack_active"] == 1, "Attack (1)", "Normal (0)"),
            "Detector Used": DETECTOR_DISPLAY_NAMES[det_key],
            "Detector Score": src_df[score_col].round(5),
            "Predicted Label": np.where(src_df[alarm_col] == 1, "Attack Detected (1)", "Normal (0)"),
            "Match": np.where(src_df["attack_active"] == src_df[alarm_col], "Correct", "Mismatch"),
        }
    )
    st.dataframe(display_df.head(500), width="stretch", hide_index=True)
    if len(display_df) > 500:
        st.caption(f"Showing first 500 of {len(display_df):,} held-out test rows for the selected condition.")


# ---------------------------------------------------------------------------
# E. RESULTS AND METRICS
# ---------------------------------------------------------------------------
def render_results_metrics_section(source: str) -> None:
    render_section_header(
        "E. Evaluation Results & Comparative Metrics",
        "Held-out test metrics and interactive comparisons computed from saved CSV tables and evaluation results.",
    )

    tables = load_metrics_tables(source)
    bb84_ov = tables["bb84_overall"].data if tables["bb84_overall"].ok else None
    bb84_cond = tables["bb84_by_condition"].data if tables["bb84_by_condition"].ok else None
    e91_ov = tables["e91_overall"].data if tables["e91_overall"].ok else None
    e91_cond = tables["e91_by_condition"].data if tables["e91_by_condition"].ok else None

    if all(x is None for x in (bb84_ov, bb84_cond, e91_ov, e91_cond)):
        st.warning("No valid evaluation metric CSV files were found in this source.")
        return

    tab_ov, tab_cond, tab_cross, tab_ts = st.tabs(
        [
            "Detector Comparison (Overall)",
            "Per-Condition Breakdown",
            "BB84 vs E91 Comparison",
            "QBER & CUSUM Dynamics",
        ]
    )

    with tab_ov:
        proto_choice = st.radio("Select Protocol", ["BB84", "E91"], horizontal=True, key="res_ov_proto")
        ov_df = bb84_ov if proto_choice == "BB84" else e91_ov
        if ov_df is None:
            err_msg = tables[f"{proto_choice.lower()}_overall"].error
            st.warning(f"{proto_choice} overall metrics not available: {err_msg}")
        else:
            cal_note = ov_df["far_calibration_note"].iloc[0] if "far_calibration_note" in ov_df.columns else ""
            if cal_note:
                st.caption(f"Calibration Note: {cal_note}")

            c1, c2 = st.columns(2)
            with c1:
                ch1 = chart_detector_metric_comparison(
                    ov_df,
                    "false_alarm_rate",
                    "Test Session FAR",
                    f"{proto_choice} — False-Alarm Rate (Target = 0.01)",
                    target_line=float(ov_df["target_far"].iloc[0]) if "target_far" in ov_df.columns else 0.01,
                )
                if ch1 is not None:
                    st.altair_chart(ch1, width="stretch", theme=None)
            with c2:
                ch2 = chart_detector_metric_comparison(
                    ov_df,
                    "stream_detection_probability",
                    "Stream Detection Probability",
                    f"{proto_choice} — Stream Detection Probability",
                    y_domain=[0.0, 1.05],
                )
                if ch2 is not None:
                    st.altair_chart(ch2, width="stretch", theme=None)

            c3, c4 = st.columns(2)
            with c3:
                ch3 = chart_detector_metric_comparison(
                    ov_df,
                    "detection_delay_censored_mean",
                    "Mean Censored Delay (sessions)",
                    f"{proto_choice} — Mean Detection Delay (Missed = 30)",
                )
                if ch3 is not None:
                    st.altair_chart(ch3, width="stretch", theme=None)
            with c4:
                ch4 = chart_operational_key_rate_breakdown(ov_df, proto_choice)
                if ch4 is not None:
                    st.altair_chart(ch4, width="stretch", theme=None)

            st.markdown(f"#### {proto_choice} Overall Metrics Table")
            formatted = pd.DataFrame(
                {
                    "Detector": ov_df["detector"].map(lambda d: DETECTOR_DISPLAY_NAMES.get(d, d)),
                    "Val Calibrated FAR": ov_df["val_calibrated_far"].map(lambda v: _fmt_metric(v, ".4f")) if "val_calibrated_far" in ov_df else "Not available",
                    "Test Session FAR": ov_df["false_alarm_rate"].map(lambda v: _fmt_metric(v, ".4f")),
                    "Stream FAR": ov_df["stream_false_alarm_rate"].map(lambda v: _fmt_metric(v, ".3f")) if "stream_false_alarm_rate" in ov_df else "Not available",
                    "Detection Probability": ov_df["stream_detection_probability"].map(lambda v: _fmt_metric(v, ".4f")),
                    "Session Detection Rate": ov_df["session_detection_rate_mean"].map(lambda v: _fmt_metric(v, ".4f")) if "session_detection_rate_mean" in ov_df else "Not available",
                    "Censored Delay (sessions)": ov_df["detection_delay_censored_mean"].map(lambda v: _fmt_metric(v, ".3f")),
                    "Missed Attack Streams": ov_df["num_missed_streams"].astype(int),
                    "Normal Key Rate": ov_df["normal_operational_key_rate_mean"].map(lambda v: _fmt_metric(v, ".4f")),
                    "Attack Unflagged Key Rate": ov_df["attack_unflagged_key_rate_mean"].map(lambda v: _fmt_metric(v, ".5f")),
                }
            )
            st.dataframe(formatted, width="stretch", hide_index=True)

    with tab_cond:
        proto_cond = st.radio("Select Protocol", ["BB84", "E91"], horizontal=True, key="res_cond_proto")
        cond_df = bb84_cond if proto_cond == "BB84" else e91_cond
        if cond_df is None:
            st.warning(f"{proto_cond} per-condition metrics not available: {tables[f'{proto_cond.lower()}_by_condition'].error}")
        else:
            c1, c2 = st.columns(2)
            with c1:
                ch_d = chart_by_condition_comparison(
                    cond_df,
                    "detection_delay_censored_mean",
                    "Mean Censored Delay (sessions)",
                    f"{proto_cond} — Detection Delay by Attack Condition",
                )
                if ch_d is not None:
                    st.altair_chart(ch_d, width="stretch", theme=None)
            with c2:
                ch_p = chart_by_condition_comparison(
                    cond_df,
                    "session_detection_rate_mean",
                    "Post-Onset Session Detection Rate",
                    f"{proto_cond} — Post-Onset Session Detection Rate by Condition",
                )
                if ch_p is not None:
                    st.altair_chart(ch_p, width="stretch", theme=None)

            ch_k = chart_by_condition_comparison(
                cond_df,
                "attack_unflagged_key_rate_mean",
                "Unflagged Attack Key Rate (bits/signal)",
                f"{proto_cond} — Post-Onset Unflagged Key Rate by Condition (Lower is Safer)",
            )
            if ch_k is not None:
                st.altair_chart(ch_k, width="stretch", theme=None)

            st.markdown(f"#### {proto_cond} Per-Condition Table")
            st.dataframe(cond_df, width="stretch", hide_index=True)

    with tab_cross:
        render_callout(
            "Structural Key-Rate Note: BB84's higher operational key rate (~25% vs ~11.1% in E91) reflects basis/setting "
            "allocation (2/4 matching bases in BB84 vs 2/9 equal-angle key pairs and 4/9 CHSH test pairs in E91), not inherent security superiority."
        )
        c1, c2 = st.columns(2)
        with c1:
            ch_c1 = chart_bb84_vs_e91_comparison(
                bb84_ov,
                e91_ov,
                "detection_delay_censored_mean",
                "Mean Censored Delay (sessions)",
                "BB84 vs E91 — Censored Detection Delay",
            )
            if ch_c1 is not None:
                st.altair_chart(ch_c1, width="stretch", theme=None)
        with c2:
            ch_c2 = chart_bb84_vs_e91_comparison(
                bb84_ov,
                e91_ov,
                "false_alarm_rate",
                "Test Session FAR",
                "BB84 vs E91 — Held-Out Test FAR (Target = 0.01)",
                target_line=0.01,
            )
            if ch_c2 is not None:
                st.altair_chart(ch_c2, width="stretch", theme=None)

        c3, c4 = st.columns(2)
        with c3:
            ch_c3 = chart_bb84_vs_e91_comparison(
                bb84_ov,
                e91_ov,
                "session_detection_rate_mean",
                "Post-Onset Session Detection Rate",
                "BB84 vs E91 — Post-Onset Session Detection Rate",
            )
            if ch_c3 is not None:
                st.altair_chart(ch_c3, width="stretch", theme=None)
        with c4:
            ch_c4 = chart_bb84_vs_e91_comparison(
                bb84_ov,
                e91_ov,
                "normal_operational_key_rate_mean",
                "Normal Gated Key Rate (bits/signal)",
                "BB84 vs E91 — Normal Detector-Gated Key Rate",
            )
            if ch_c4 is not None:
                st.altair_chart(ch_c4, width="stretch", theme=None)

    with tab_ts:
        paths = get_source_paths(source)
        eval_sig = "|".join(
            [
                _get_file_sig(paths.cache_dir / "evaluation_cache.pkl"),
                _get_file_sig(paths.cache_dir / "bb84_detectors.pkl"),
                _get_file_sig(paths.cache_dir / "e91_detectors.pkl"),
            ]
        )
        ok_eval, eval_bundle, _, _ = _cached_eval_predictions(source, eval_sig)
        if ok_eval and eval_bundle is not None:
            for proto_key, proto_title in (("bb84", "BB84"), ("e91", "E91")):
                res = eval_bundle[proto_key]
                c_q, c_c = st.columns(2)
                with c_q:
                    q_chart = chart_qber_across_sessions(res.test_predictions_df, proto_title, title_suffix="Held-Out Test Mean ± 1 SD")
                    if q_chart is not None:
                        st.altair_chart(q_chart, width="stretch", theme=None)
                with c_c:
                    h_val = getattr(res.detectors.get("cusum"), "threshold_h", None)
                    c_chart = chart_cusum_response(res.test_predictions_df, proto_title, threshold_h=h_val)
                    if c_chart is not None:
                        st.altair_chart(c_chart, width="stretch", theme=None)
        else:
            st.info("Cached test evaluation trajectories are not available; trying saved datasets for QBER across sessions...")
            for proto_key, proto_title, csv_p in (("bb84", "BB84", paths.bb84_csv), ("e91", "E91", paths.e91_csv)):
                sig = _get_file_sig(csv_p)
                if sig != "missing":
                    d_ok, df_ds, _, _ = _cached_dataset(proto_key, source, csv_p.stat().st_mtime_ns)
                    if d_ok and df_ds is not None:
                        q_chart = chart_qber_across_sessions(df_ds, proto_title, title_suffix="Full Dataset Mean ± 1 SD")
                        if q_chart is not None:
                            st.altair_chart(q_chart, width="stretch", theme=None)


# ---------------------------------------------------------------------------
# F. EXISTING DATASET EXPLORER
# ---------------------------------------------------------------------------
def render_dataset_explorer_section(source: str) -> None:
    render_section_header(
        "F. Existing Dataset Explorer (Read-Only)",
        "Inspect BB84 and E91 session-wise datasets, dimensions, condition distributions, stream counts, and leakage separation.",
    )

    paths = get_source_paths(source)
    proto_tab = st.radio("Dataset", ["BB84", "E91", "Applicability Manifest"], horizontal=True, key="ds_tab")

    if proto_tab == "Applicability Manifest":
        app_res = load_applicability_manifest(source)
        if not app_res.ok:
            st.warning(f"Applicability manifest unavailable: {app_res.error}")
            return
        st.dataframe(app_res.data, width="stretch", hide_index=True)
        return

    proto_key = proto_tab.lower()
    csv_path = paths.bb84_csv if proto_key == "bb84" else paths.e91_csv
    if not csv_path.exists():
        st.warning(f"Dataset file not found: `{csv_path}`")
        return

    ok, df, meta, err = _cached_dataset(proto_key, source, csv_path.stat().st_mtime_ns)
    if not ok or df is None:
        st.error(err or "Could not load dataset.")
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Dimensions", f"{meta['rows']:,} × {meta['cols']}", delta=f"File size: {meta['size_bytes']/1e6:.2f} MB")
    with k2:
        render_kpi_card("Unique Streams", f"{meta['num_streams']:,}", delta=f"~{meta['sessions_per_stream']} sessions / stream")
    with k3:
        conds = meta.get("conditions", [])
        render_kpi_card("Conditions", f"{len(conds)}", delta=", ".join(conds[:2]) + ("..." if len(conds) > 2 else ""))
    with k4:
        sidecar = meta.get("sidecar") or {}
        cfg_hash = sidecar.get("config_hash", "")
        render_kpi_card("Config Cache Hash", cfg_hash[:10] + "..." if cfg_hash else "Not available", muted="SHA-256 verified sidecar")

    # Condition distribution & column schema
    c_dist, c_cols = st.columns([1.0, 1.1])
    with c_dist:
        st.markdown("#### Condition Distribution")
        dist_df = (
            df.groupby("stream_condition", as_index=False)
            .agg(
                streams=("stream_id", "nunique"),
                sessions=("session_idx", "count"),
                mean_qber=("qber", "mean"),
                attack_sessions=("attack_active", "sum"),
            )
        )
        dist_df["mean_qber"] = dist_df["mean_qber"].round(4)
        st.dataframe(dist_df, width="stretch", hide_index=True)

    with c_cols:
        st.markdown("#### Column Groups (Leakage Separation)")
        obs_cols = BB84_DETECTOR_FEATURES if proto_key == "bb84" else E91_DETECTOR_FEATURES
        col_rows = []
        for col_name in df.columns:
            if col_name in PRIMARY_ML_FEATURES:
                role = "Primary ML & Detector Observable"
            elif col_name in obs_cols:
                role = "Protocol Observable (excluded from primary ML)"
            elif col_name in LABEL_AND_ID_COLUMNS:
                role = "Label / Identifier (forbidden to detectors)"
            elif col_name in DIAGNOSTIC_COLUMNS:
                role = "Ground-Truth Diagnostic (forbidden to detectors)"
            else:
                role = "Other"
            col_rows.append({"Column": col_name, "Dtype": str(df[col_name].dtype), "Role": role})
        st.dataframe(pd.DataFrame(col_rows), width="stretch", hide_index=True, height=245)

    # Row Preview with filters
    st.markdown("#### Actual Row Preview (Read-Only)")
    f1, f2, f3 = st.columns(3)
    with f1:
        cond_opts = ["All"] + sorted(df["stream_condition"].unique().tolist())
        sel_cond = st.selectbox("Filter Condition", cond_opts, key=f"ds_cond_{proto_key}")
    sub = df if sel_cond == "All" else df[df["stream_condition"] == sel_cond]
    with f2:
        stream_opts = ["All"] + sorted(sub["stream_id"].unique().tolist())
        sel_sid = st.selectbox("Filter Stream ID", stream_opts, key=f"ds_sid_{proto_key}")
    if sel_sid != "All":
        sub = sub[sub["stream_id"] == sel_sid]
    with f3:
        n_preview = st.slider("Preview Rows", min_value=10, max_value=200, value=50, step=10, key=f"ds_rows_{proto_key}")

    st.dataframe(sub.head(n_preview), width="stretch", hide_index=True)
    st.caption(f"Displaying {min(n_preview, len(sub)):,} of {len(sub):,} matching rows from `{csv_path.name}`.")


# ---------------------------------------------------------------------------
# G. EXISTING GRAPH VIEWER
# ---------------------------------------------------------------------------
def render_graph_viewer_section(source: str) -> None:
    render_section_header(
        "G. Existing Graph Viewer",
        "Inspect the actual Matplotlib evaluation figures generated by the backend pipeline.",
    )

    figs = list_figures(source)
    avail_figs = [f for f in figs if f["exists"]]
    missing_figs = [f for f in figs if not f["exists"]]

    if missing_figs:
        st.info(
            "Missing figures in this source: "
            + ", ".join(f"`{f['filename']}`" for f in missing_figs)
            + ". Run stage `figures` or `all` to generate them."
        )

    if not avail_figs:
        st.warning("No generated PNG figures found for the selected source.")
        return

    view_mode = st.radio(
        "Viewer Layout",
        options=["Single Figure Focus", "Gallery (All Available)"],
        horizontal=True,
        key="fig_view_mode",
    )

    if view_mode == "Single Figure Focus":
        sel_title = st.selectbox(
            "Select Figure",
            options=[f["title"] for f in avail_figs],
            key="fig_single_select",
        )
        fig_item = next(f for f in avail_figs if f["title"] == sel_title)
        st.markdown(f"**{fig_item['title']}** (`{fig_item['filename']}`, {fig_item['size_kb']} KB)")
        st.caption(fig_item["description"])
        st.image(str(fig_item["path"]), width="stretch")
    else:
        for i in range(0, len(avail_figs), 2):
            cols = st.columns(2)
            for col, fig_item in zip(cols, avail_figs[i : i + 2]):
                with col:
                    st.markdown(f"**{fig_item['title']}** (`{fig_item['filename']}`, {fig_item['size_kb']} KB)")
                    st.caption(fig_item["description"])
                    st.image(str(fig_item["path"]), width="stretch")


# ---------------------------------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------------------------------
def main() -> None:
    _inject_styles()
    cfg_res = load_project_config()
    cfg = cfg_res.data if cfg_res.ok else None
    _init_session_state(cfg)

    _render_hero()
    section, source = _render_sidebar()

    if not cfg_res.ok:
        st.error(cfg_res.error or "Failed to load configuration.")

    if section == "A. Overview":
        render_overview_section(source)
    elif section == "B. Simulation Configuration":
        render_simulation_config_section(cfg)
    elif section == "C. Run Simulation":
        render_run_simulation_section(cfg)
    elif section == "D. ML Prediction Display":
        render_ml_predictions_section(source)
    elif section == "E. Results & Metrics":
        render_results_metrics_section(source)
    elif section == "F. Existing Dataset Explorer":
        render_dataset_explorer_section(source)
    elif section == "G. Existing Graph Viewer":
        render_graph_viewer_section(source)


if __name__ == "__main__":
    main()
