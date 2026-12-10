"""Reusable scientific UI components and interactive dark-themed Altair charts."""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ui.backend_adapter import CONDITION_DISPLAY_NAMES, DETECTOR_DISPLAY_NAMES


DETECTOR_COLOR_SCALE = alt.Scale(
    domain=["Fixed Threshold", "CUSUM", "Random Forest", "Small LSTM"],
    range=["#38bdf8", "#fbbf24", "#34d399", "#a78bfa"],
)

CONDITION_COLOR_SCALE = alt.Scale(
    domain=[
        "normal",
        "partial_intercept_resend",
        "strong_depolarizing",
        "full_intercept_resend",
        "basis_biased_intercept_resend",
    ],
    range=["#38bdf8", "#fbbf24", "#34d399", "#fb7185", "#a78bfa"],
)


def _style_chart(chart: alt.Chart | alt.LayerChart | alt.HConcatChart | alt.VConcatChart) -> Any:
    """Apply dark-navy scientific styling consistently to any Altair chart."""
    return (
        chart.configure(background="#111827")
        .configure_view(stroke="rgba(148,163,184,0.16)", strokeWidth=1)
        .configure_axis(
            gridColor="rgba(148,163,184,0.12)",
            domainColor="rgba(148,163,184,0.28)",
            tickColor="rgba(148,163,184,0.28)",
            labelColor="#cbd5e1",
            titleColor="#e2e8f0",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor="#cbd5e1",
            titleColor="#e2e8f0",
            orient="top",
            direction="horizontal",
            columns=4,
            labelLimit=240,
        )
        .configure_title(color="#f1f5f9", fontSize=14, anchor="start")
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    sub_html = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="section-header">
            <h2>{html.escape(title)}</h2>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str | None = None,
    muted: str | None = None,
) -> None:
    delta_html = f'<div class="kpi-delta">{html.escape(delta)}</div>' if delta else ""
    muted_html = f'<div class="kpi-muted">{html.escape(muted)}</div>' if muted else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {delta_html}
            {muted_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_pill(text: str, kind: str = "info") -> str:
    cls = {
        "ok": "pill-ok",
        "warn": "pill-warn",
        "err": "pill-err",
        "violet": "pill-violet",
    }.get(kind, "pill-info")
    return f'<span class="status-pill {cls}">{html.escape(text)}</span>'


def render_callout(text: str, variant: str = "cyan") -> None:
    extra = " callout-violet" if variant == "violet" else ""
    st.markdown(
        f'<div class="callout-box{extra}">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def chart_detector_metric_comparison(
    overall_df: pd.DataFrame,
    metric_col: str,
    y_title: str,
    title: str,
    target_line: float | None = None,
    y_domain: list[float] | None = None,
) -> Any | None:
    """Bar chart comparing all 4 detectors for a chosen overall metric."""
    if overall_df is None or len(overall_df) == 0 or metric_col not in overall_df.columns:
        return None

    work = overall_df.copy()
    work["Detector"] = work["detector"].map(lambda d: DETECTOR_DISPLAY_NAMES.get(d, d))
    work["Protocol"] = work["protocol"].str.upper()

    y_scale = alt.Scale(domain=y_domain) if y_domain is not None else alt.Undefined
    bars = (
        alt.Chart(work)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
        .encode(
            x=alt.X("Detector:N", sort=["Fixed Threshold", "CUSUM", "Random Forest", "Small LSTM"], title=None),
            y=alt.Y(f"{metric_col}:Q", title=y_title, scale=y_scale),
            color=alt.Color("Detector:N", scale=DETECTOR_COLOR_SCALE, legend=None),
            tooltip=[
                alt.Tooltip("Protocol:N", title="Protocol"),
                alt.Tooltip("Detector:N", title="Detector"),
                alt.Tooltip(f"{metric_col}:Q", title=y_title, format=".4f"),
            ],
        )
    )

    layers: list[Any] = [bars]
    if target_line is not None:
        rule = (
            alt.Chart(pd.DataFrame({"y": [target_line]}))
            .mark_rule(color="#fb7185", strokeDash=[5, 4], strokeWidth=2)
            .encode(y="y:Q")
        )
        layers.append(rule)

    chart = alt.layer(*layers).properties(title=title, height=290)
    return _style_chart(chart)


def chart_bb84_vs_e91_comparison(
    bb84_overall: pd.DataFrame | None,
    e91_overall: pd.DataFrame | None,
    metric_col: str,
    y_title: str,
    title: str,
    target_line: float | None = None,
) -> Any | None:
    """Grouped bar chart comparing BB84 vs E91 side-by-side across detectors."""
    frames = []
    for df in (bb84_overall, e91_overall):
        if df is not None and len(df) > 0 and metric_col in df.columns:
            frames.append(df)
    if not frames:
        return None

    combined = pd.concat(frames, ignore_index=True)
    combined["Detector"] = combined["detector"].map(lambda d: DETECTOR_DISPLAY_NAMES.get(d, d))
    combined["Protocol"] = combined["protocol"].str.upper()

    bars = (
        alt.Chart(combined)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Detector:N", sort=["Fixed Threshold", "CUSUM", "Random Forest", "Small LSTM"], title=None),
            xOffset="Protocol:N",
            y=alt.Y(f"{metric_col}:Q", title=y_title),
            color=alt.Color(
                "Protocol:N",
                scale=alt.Scale(domain=["BB84", "E91"], range=["#38bdf8", "#a78bfa"]),
                title="Protocol",
            ),
            tooltip=[
                alt.Tooltip("Protocol:N"),
                alt.Tooltip("Detector:N"),
                alt.Tooltip(f"{metric_col}:Q", title=y_title, format=".4f"),
            ],
        )
    )

    layers: list[Any] = [bars]
    if target_line is not None:
        rule = (
            alt.Chart(pd.DataFrame({"y": [target_line]}))
            .mark_rule(color="#fb7185", strokeDash=[5, 4], strokeWidth=2)
            .encode(y="y:Q")
        )
        layers.append(rule)

    return _style_chart(alt.layer(*layers).properties(title=title, height=300))


def chart_by_condition_comparison(
    by_cond_df: pd.DataFrame,
    metric_col: str,
    y_title: str,
    title: str,
    exclude_normal: bool = True,
) -> Any | None:
    """Grouped bar chart of a per-condition metric across detectors."""
    if by_cond_df is None or len(by_cond_df) == 0 or metric_col not in by_cond_df.columns:
        return None

    work = by_cond_df.copy()
    if exclude_normal:
        work = work[work["stream_condition"] != "normal"]
    if len(work) == 0:
        return None

    work["Detector"] = work["detector"].map(lambda d: DETECTOR_DISPLAY_NAMES.get(d, d))
    work["Condition"] = work["stream_condition"].map(lambda c: c.replace("_", " ").title())

    chart = (
        alt.Chart(work)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Condition:N", title="Attack Condition", axis=alt.Axis(labelAngle=-15)),
            xOffset="Detector:N",
            y=alt.Y(f"{metric_col}:Q", title=y_title),
            color=alt.Color("Detector:N", scale=DETECTOR_COLOR_SCALE, title="Detector"),
            tooltip=[
                alt.Tooltip("Condition:N"),
                alt.Tooltip("Detector:N"),
                alt.Tooltip(f"{metric_col}:Q", title=y_title, format=".4f"),
            ],
        )
        .properties(title=title, height=310)
    )
    return _style_chart(chart)


def chart_operational_key_rate_breakdown(
    overall_df: pd.DataFrame,
    protocol_label: str,
) -> Any | None:
    """Compare Normal Detector-Gated vs Attack Unflagged vs Static Protocol Attack key rates."""
    needed = {
        "detector",
        "normal_operational_key_rate_mean",
        "attack_unflagged_key_rate_mean",
        "protocol_attack_key_rate_mean",
    }
    if overall_df is None or len(overall_df) == 0 or not needed.issubset(overall_df.columns):
        return None

    melted = overall_df.melt(
        id_vars=["detector"],
        value_vars=[
            "normal_operational_key_rate_mean",
            "attack_unflagged_key_rate_mean",
            "protocol_attack_key_rate_mean",
        ],
        var_name="KeyRateType",
        value_name="KeyRate",
    )
    label_map = {
        "normal_operational_key_rate_mean": "Normal Gated Key Rate (higher better)",
        "attack_unflagged_key_rate_mean": "Attack Unflagged Key Rate (lower safer)",
        "protocol_attack_key_rate_mean": "Static Protocol Rule Attack Key Rate",
    }
    melted["Detector"] = melted["detector"].map(lambda d: DETECTOR_DISPLAY_NAMES.get(d, d))
    melted["Category"] = melted["KeyRateType"].map(label_map)

    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Detector:N", sort=["Fixed Threshold", "CUSUM", "Random Forest", "Small LSTM"], title=None),
            xOffset="Category:N",
            y=alt.Y("KeyRate:Q", title="Operational Key Rate (bits / signal)"),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=list(label_map.values()),
                    range=["#34d399", "#fb7185", "#fbbf24"],
                ),
                title="Metric",
            ),
            tooltip=[
                alt.Tooltip("Detector:N"),
                alt.Tooltip("Category:N"),
                alt.Tooltip("KeyRate:Q", format=".4f"),
            ],
        )
        .properties(title=f"{protocol_label} Operational Key-Rate Breakdown", height=310)
    )
    return _style_chart(chart)


def chart_qber_across_sessions(
    df: pd.DataFrame,
    protocol_label: str,
    onset_session: int = 20,
    title_suffix: str = "Mean ± 1 SD",
) -> Any | None:
    """Plot QBER mean +/- 1 SD across sessions grouped by stream_condition."""
    if df is None or len(df) == 0 or not {"stream_condition", "session_idx", "qber"}.issubset(df.columns):
        return None

    agg = (
        df.groupby(["stream_condition", "session_idx"], as_index=False)["qber"]
        .agg(mean="mean", std="std")
        .fillna({"std": 0.0})
    )
    agg["lower"] = np.clip(agg["mean"] - agg["std"], 0.0, 1.0)
    agg["upper"] = np.clip(agg["mean"] + agg["std"], 0.0, 1.0)
    agg["ConditionLabel"] = agg["stream_condition"].map(lambda c: CONDITION_DISPLAY_NAMES.get(c, c))

    band = (
        alt.Chart(agg)
        .mark_area(opacity=0.14)
        .encode(
            x=alt.X("session_idx:Q", title="Session Index"),
            y=alt.Y("lower:Q", title="Estimated QBER"),
            y2="upper:Q",
            color=alt.Color("stream_condition:N", scale=CONDITION_COLOR_SCALE, legend=None),
        )
    )
    line = (
        alt.Chart(agg)
        .mark_line(strokeWidth=2.3)
        .encode(
            x=alt.X("session_idx:Q", title="Session Index"),
            y=alt.Y("mean:Q", title="Estimated QBER"),
            color=alt.Color("stream_condition:N", scale=CONDITION_COLOR_SCALE, title="Condition"),
            tooltip=[
                alt.Tooltip("ConditionLabel:N", title="Condition"),
                alt.Tooltip("session_idx:Q", title="Session"),
                alt.Tooltip("mean:Q", title="Mean QBER", format=".4f"),
                alt.Tooltip("std:Q", title="SD", format=".4f"),
            ],
        )
    )
    onset_rule = (
        alt.Chart(pd.DataFrame({"x": [onset_session]}))
        .mark_rule(color="#f87171", strokeDash=[5, 4], strokeWidth=1.8)
        .encode(x="x:Q")
    )

    chart = alt.layer(band, line, onset_rule).properties(
        title=f"{protocol_label} QBER Across Sessions ({title_suffix})",
        height=330,
    )
    return _style_chart(chart)


def chart_cusum_response(
    test_pred_df: pd.DataFrame,
    protocol_label: str,
    threshold_h: float | None = None,
    onset_session: int = 20,
) -> Any | None:
    """Plot mean CUSUM statistic S_t across test sessions by condition."""
    if (
        test_pred_df is None
        or len(test_pred_df) == 0
        or not {"stream_condition", "session_idx", "score_cusum"}.issubset(test_pred_df.columns)
    ):
        return None

    agg = test_pred_df.groupby(["stream_condition", "session_idx"], as_index=False)["score_cusum"].mean()
    agg["ConditionLabel"] = agg["stream_condition"].map(lambda c: CONDITION_DISPLAY_NAMES.get(c, c))

    line = (
        alt.Chart(agg)
        .mark_line(strokeWidth=2.3)
        .encode(
            x=alt.X("session_idx:Q", title="Session Index"),
            y=alt.Y("score_cusum:Q", title="Mean CUSUM Statistic S_t"),
            color=alt.Color("stream_condition:N", scale=CONDITION_COLOR_SCALE, title="Condition"),
            tooltip=[
                alt.Tooltip("ConditionLabel:N", title="Condition"),
                alt.Tooltip("session_idx:Q", title="Session"),
                alt.Tooltip("score_cusum:Q", title="Mean S_t", format=".4f"),
            ],
        )
    )
    layers: list[Any] = [
        line,
        alt.Chart(pd.DataFrame({"x": [onset_session]}))
        .mark_rule(color="#f87171", strokeDash=[5, 4], strokeWidth=1.8)
        .encode(x="x:Q"),
    ]
    if threshold_h is not None:
        layers.append(
            alt.Chart(pd.DataFrame({"y": [threshold_h]}))
            .mark_rule(color="#e2e8f0", strokeDash=[3, 3], strokeWidth=1.6)
            .encode(y="y:Q")
        )

    return _style_chart(
        alt.layer(*layers).properties(
            title=f"{protocol_label} Mean CUSUM Response Over Sessions"
            + (f" (Threshold h={threshold_h:.4f})" if threshold_h is not None else ""),
            height=330,
        )
    )


def chart_stream_prediction_trajectory(
    stream_df: pd.DataFrame,
    detector_key: str,
    threshold_value: float | None = None,
) -> Any | None:
    """Interactive trajectory showing QBER, detector score, threshold, and actual vs predicted attack."""
    score_col = f"score_{detector_key}"
    alarm_col = f"alarm_{detector_key}"
    if (
        stream_df is None
        or len(stream_df) == 0
        or not {"session_idx", "qber", "attack_active", score_col, alarm_col}.issubset(stream_df.columns)
    ):
        return None

    work = stream_df.sort_values("session_idx").copy()
    work["Predicted"] = np.where(work[alarm_col] == 1, "Alarm (Attack Detected)", "Normal")
    work["Actual"] = np.where(work["attack_active"] == 1, "Attack Active", "Normal")
    det_label = DETECTOR_DISPLAY_NAMES.get(detector_key, detector_key)

    # Top panel: Observed QBER + Actual Attack region
    qber_line = (
        alt.Chart(work)
        .mark_line(color="#38bdf8", strokeWidth=2.2)
        .encode(
            x=alt.X("session_idx:Q", title=None),
            y=alt.Y("qber:Q", title="Observed QBER"),
            tooltip=[
                alt.Tooltip("session_idx:Q", title="Session"),
                alt.Tooltip("qber:Q", title="QBER", format=".4f"),
                alt.Tooltip("Actual:N", title="Actual Label"),
                alt.Tooltip("Predicted:N", title="Detector Prediction"),
            ],
        )
    )
    qber_alarms = (
        alt.Chart(work[work[alarm_col] == 1])
        .mark_point(color="#fb7185", size=65, filled=True)
        .encode(x="session_idx:Q", y="qber:Q")
    )

    top_layers: list[Any] = [qber_line, qber_alarms]
    onset_vals = work["attack_onset"].unique()
    if len(onset_vals) > 0 and int(onset_vals[0]) >= 0:
        top_layers.append(
            alt.Chart(pd.DataFrame({"x": [int(onset_vals[0])]}))
            .mark_rule(color="#fbbf24", strokeDash=[5, 4], strokeWidth=1.8)
            .encode(x="x:Q")
        )

    top = alt.layer(*top_layers).properties(title="Observed Session QBER (Red Dots = Detector Alarms)", height=210)

    # Bottom panel: Detector score vs threshold
    score_line = (
        alt.Chart(work)
        .mark_line(color="#a78bfa", strokeWidth=2.2)
        .encode(
            x=alt.X("session_idx:Q", title="Session Index"),
            y=alt.Y(f"{score_col}:Q", title=f"{det_label} Score"),
            tooltip=[
                alt.Tooltip("session_idx:Q", title="Session"),
                alt.Tooltip(f"{score_col}:Q", title=f"{det_label} Score", format=".5f"),
                alt.Tooltip("Predicted:N", title="Predicted"),
                alt.Tooltip("Actual:N", title="Actual"),
            ],
        )
    )
    bot_layers: list[Any] = [score_line]
    if threshold_value is not None:
        bot_layers.append(
            alt.Chart(pd.DataFrame({"y": [threshold_value]}))
            .mark_rule(color="#34d399", strokeDash=[4, 4], strokeWidth=1.6)
            .encode(y="y:Q")
        )
    if len(onset_vals) > 0 and int(onset_vals[0]) >= 0:
        bot_layers.append(
            alt.Chart(pd.DataFrame({"x": [int(onset_vals[0])]}))
            .mark_rule(color="#fbbf24", strokeDash=[5, 4], strokeWidth=1.8)
            .encode(x="x:Q")
        )

    bot = alt.layer(*bot_layers).properties(
        title=f"{det_label} Decision Score Trajectory"
        + (f" (Calibrated Threshold = {threshold_value:.5f})" if threshold_value is not None else ""),
        height=210,
    )

    return _style_chart(alt.vconcat(top, bot))
