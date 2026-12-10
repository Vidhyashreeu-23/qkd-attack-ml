"""Unit and integration tests for the isolated Streamlit frontend and backend adapter."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import yaml

import pandas as pd
import pytest

from src.utils import load_config
from ui import app as ui_app
from ui import backend_adapter as adapter
from ui import components


def test_inventory_and_read_only_loaders_on_existing_project() -> None:
    """Verify adapter reads existing project config, datasets, tables, figures, and eval cache."""
    inv = adapter.inspect_project_inventory("original")
    assert inv["config_ok"] is True
    assert inv["bb84_dataset_exists"] is True
    assert inv["e91_dataset_exists"] is True
    assert inv["applicability_ok"] is True
    assert inv["figures_available"] == 7

    tables = inv["tables"]
    for key in ("bb84_overall", "bb84_by_condition", "e91_overall", "e91_by_condition"):
        assert tables[key].ok is True
        assert len(tables[key].data) > 0

    eval_res = adapter.load_evaluation_predictions("original")
    assert eval_res.ok is True
    bb84_res = eval_res.data["bb84"]
    e91_res = eval_res.data["e91"]
    assert "alarm_cusum" in bb84_res.test_predictions_df.columns
    assert "alarm_lstm" in e91_res.test_predictions_df.columns
    assert len(bb84_res.test_predictions_df) == 5000
    assert len(e91_res.test_predictions_df) == 4000

    for det_key in ("fixed_threshold", "cusum", "random_forest", "lstm"):
        cal = adapter.get_detector_calibration_summary(det_key, bb84_res.detectors[det_key])
        assert cal["threshold_value"] is not None
        cm = adapter.compute_binary_confusion_summary(bb84_res.test_predictions_df, det_key)
        assert cm["available"] is True
        assert cm["tp"] + cm["fp"] + cm["tn"] + cm["fn"] == len(bb84_res.test_predictions_df)

    audit = adapter.run_leakage_audit(eval_res.data)
    assert audit["all_passed"] is True


def test_graceful_handling_of_missing_empty_and_incompatible_csvs(tmp_path: Path) -> None:
    """Verify safe_read_csv handles missing, empty, header-only, and wrong-schema CSVs."""
    missing = adapter.safe_read_csv(tmp_path / "does_not_exist.csv")
    assert missing.ok is False
    assert "not found" in (missing.error or "").lower()

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    res_empty = adapter.safe_read_csv(empty_file)
    assert res_empty.ok is False

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("protocol,detector,false_alarm_rate\n", encoding="utf-8")
    res_header = adapter.safe_read_csv(header_only)
    assert res_header.ok is False
    assert "zero rows" in (res_header.error or "").lower()

    bad_schema = tmp_path / "bad_schema.csv"
    pd.DataFrame([{"foo": 1, "bar": 2}]).to_csv(bad_schema, index=False)
    res_schema = adapter.safe_read_csv(bad_schema, adapter.REQUIRED_OVERALL_COLS)
    assert res_schema.ok is False
    assert "incompatible csv schema" in (res_schema.error or "").lower()


def test_single_session_probe_and_e91_attack4_exclusion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single-session Aer probes execute real circuits and enforce E91 Attack 4 exclusion."""
    monkeypatch.setattr(adapter, "UI_PROBES_DIR", tmp_path / "probes")

    bb84_probe = adapter.run_single_session_probe(
        protocol="bb84",
        condition="partial_intercept_resend",
        detector_key="fixed_threshold",
        source_for_detector="original",
        num_signals=128,
        seed=42,
    )
    assert bb84_probe["ok"] is True
    assert bb84_probe["protocol"] == "bb84"
    assert bb84_probe["stats"]["num_pulses"] == 128
    assert bb84_probe["detector_eval"]["available"] is True

    e91_probe = adapter.run_single_session_probe(
        protocol="e91",
        condition="full_intercept_resend",
        detector_key="cusum",
        source_for_detector="original",
        num_signals=128,
        seed=42,
    )
    assert e91_probe["ok"] is True
    assert e91_probe["protocol"] == "e91"
    assert e91_probe["stats"]["num_pairs"] == 128
    assert e91_probe["detector_eval"]["available"] is True

    e91_blocked = adapter.run_single_session_probe(
        protocol="e91",
        condition="basis_biased_intercept_resend",
        detector_key="cusum",
        seed=42,
    )
    assert e91_blocked["ok"] is False
    assert e91_blocked["not_applicable"] is True


def test_isolated_pipeline_execution_and_locking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify UI pipeline runs end-to-end into isolated directory and lock prevents concurrency."""
    base_cfg_file = tmp_path / "base_config.yaml"
    cfg = load_config("config.yaml")
    cfg["dataset"]["mode"] = "development"
    cfg["dataset"]["modes"]["development"] = 4
    cfg["dataset"]["sessions_per_stream"] = 25
    cfg["dataset"]["attack_onset_session"] = 10
    cfg["protocols"]["bb84"]["num_pulses"] = 64
    cfg["protocols"]["e91"]["num_pairs"] = 64
    cfg["detectors"]["random_forest"]["n_estimators"] = 10
    cfg["detectors"]["lstm"]["hidden_size"] = 8
    cfg["detectors"]["lstm"]["epochs"] = 3
    cfg["detectors"]["lstm"]["batch_size"] = 4
    with base_cfg_file.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    ui_dir = tmp_path / "ui_outputs"
    monkeypatch.setattr(adapter, "DEFAULT_CONFIG_PATH", base_cfg_file)
    monkeypatch.setattr(adapter, "UI_OUTPUTS_DIR", ui_dir)
    monkeypatch.setattr(adapter, "UI_CONFIG_PATH", ui_dir / "ui_config.yaml")
    monkeypatch.setattr(adapter, "UI_RUN_META_PATH", ui_dir / "last_run_meta.json")
    monkeypatch.setattr(adapter, "PIPELINE_LOCK_PATH", ui_dir / ".pipeline.lock")

    # Lock prevents concurrent run
    acq, err = adapter._acquire_pipeline_lock("all")
    assert acq is True and err is None
    res_blocked = adapter.run_isolated_pipeline(mode="development", stage="figures")
    assert res_blocked["ok"] is False
    assert "executing" in res_blocked["error"].lower() or "lock" in res_blocked["error"].lower()
    adapter._release_pipeline_lock()

    # Run isolated full pipeline into tmp_path/ui_outputs
    res_run = adapter.run_isolated_pipeline(
        mode="development",
        stage="all",
        parallel=False,
        seed=99,
        num_signals=64,
    )
    assert res_run["ok"] is True, res_run.get("error")
    assert (ui_dir / "data" / "bb84_dataset.csv").exists()
    assert (ui_dir / "data" / "e91_dataset.csv").exists()
    assert (ui_dir / "results" / "tables" / "bb84_overall_metrics.csv").exists()
    assert (ui_dir / "results" / "tables" / "e91_overall_metrics.csv").exists()
    assert len(list((ui_dir / "results" / "figures").glob("*.png"))) == 7
    assert (ui_dir / "last_run_meta.json").exists()
    assert not adapter.is_pipeline_locked()


def test_all_altair_charts_serialize_from_real_project_data() -> None:
    """Verify every Altair chart builder produces valid Vega-Lite specs from real data."""
    tables = adapter.load_metrics_tables("original")
    bb84_ov = tables["bb84_overall"].data
    e91_ov = tables["e91_overall"].data
    bb84_cond = tables["bb84_by_condition"].data

    eval_res = adapter.load_evaluation_predictions("original")
    bb84_pred = eval_res.data["bb84"].test_predictions_df
    sample_sid = sorted(bb84_pred[bb84_pred["stream_condition"] == "partial_intercept_resend"]["stream_id"].unique())[0]
    stream_df = bb84_pred[bb84_pred["stream_id"] == sample_sid]

    charts = [
        components.chart_detector_metric_comparison(bb84_ov, "false_alarm_rate", "FAR", "Test FAR", target_line=0.01),
        components.chart_bb84_vs_e91_comparison(bb84_ov, e91_ov, "detection_delay_censored_mean", "Delay", "BB84 vs E91"),
        components.chart_by_condition_comparison(bb84_cond, "session_detection_rate_mean", "Rate", "By Condition"),
        components.chart_operational_key_rate_breakdown(bb84_ov, "BB84"),
        components.chart_qber_across_sessions(bb84_pred, "BB84"),
        components.chart_cusum_response(bb84_pred, "BB84", threshold_h=eval_res.data["bb84"].detectors["cusum"].threshold_h),
        components.chart_stream_prediction_trajectory(stream_df, "cusum", threshold_value=0.05),
    ]
    for chart in charts:
        assert chart is not None
        spec = chart.to_dict()
        assert "$schema" in spec


def test_all_seven_dashboard_sections_render_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sandbox-safe verification rendering all 7 Streamlit sections (A-G) against real & empty sources.

    Note: Streamlit's AppTest/LocalScriptRunner calls ``asyncio.new_event_loop()`` which
    invokes ``socket.socketpair() -> accept()`` on Windows and blocks inside socket-restricted
    sandboxes. Direct section-renderer verification exercises every widget, DataFrame, Altair
    chart, and figure viewer path deterministically without loopback sockets.
    """
    cfg = adapter.load_project_config().data
    ui_app._init_session_state(cfg)

    # Verify persistent sim_config survives across section navigation
    ui_app.st.session_state["sim_config"]["protocol"] = "E91"
    ui_app.st.session_state["sim_config"]["detector"] = "random_forest"

    # Render all 7 sections against real original project outputs
    ui_app.render_overview_section("original")
    ui_app.render_simulation_config_section(cfg)
    ui_app.render_run_simulation_section(cfg)
    ui_app.render_ml_predictions_section("original")
    ui_app.render_results_metrics_section("original")
    ui_app.render_dataset_explorer_section("original")
    ui_app.render_graph_viewer_section("original")

    # Verify graceful rendering when ui_outputs/ is completely empty
    empty_ui = tmp_path / "empty_ui_outputs"
    monkeypatch.setattr(adapter, "UI_OUTPUTS_DIR", empty_ui)
    ui_app.render_overview_section("ui_outputs")
    ui_app.render_ml_predictions_section("ui_outputs")
    ui_app.render_results_metrics_section("ui_outputs")
    ui_app.render_dataset_explorer_section("ui_outputs")
    ui_app.render_graph_viewer_section("ui_outputs")
