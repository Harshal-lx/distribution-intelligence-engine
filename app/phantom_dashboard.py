"""Standalone Streamlit + Plotly audit queue and SHAP explainability console.

Run with::

    uv run streamlit run app/phantom_dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phantom_detection.config import build_paths, currency_symbol, load_config  # noqa: E402
from src.phantom_detection.survival_features import FEATURE_COLUMNS  # noqa: E402

st.set_page_config(page_title="Phantom Inventory Audit Console", page_icon=":material/radar:", layout="wide")

CONFIG_PATH = ROOT / "config.yaml"


@st.cache_data(show_spinner=False)
def load_configuration(config_path: str) -> dict:
    return load_config(config_path)


@st.cache_data(show_spinner=False)
def load_artifacts(processed_dir: str, output_dir: str) -> dict[str, pd.DataFrame]:
    processed = Path(processed_dir)
    output = Path(output_dir)
    return {
        "risk": pd.read_parquet(output / "phantom_risk.parquet"),
        "queue": pd.read_parquet(output / "cycle_count_queue.parquet"),
        "benchmark": pd.read_parquet(output / "phantom_benchmark.parquet"),
        "shap": pd.read_parquet(processed / "bin_shap_values.parquet"),
        "details": pd.read_parquet(processed / "benchmark_details.parquet")
        if (processed / "benchmark_details.parquet").exists()
        else pd.DataFrame(),
    }


config = load_configuration(str(CONFIG_PATH))
paths = build_paths(config)
symbol = currency_symbol(config)
k_default = int(config["phantom_detection"]["daily_audit_capacity_k"])
threshold = float(config["phantom_detection"]["audit_hold_threshold"])

st.title("Phantom Inventory & Misplacement Detection")
st.caption(
    "Camera-free phantom stock detection: Poisson zero-sale survival, calibrated LightGBM, "
    "SHAP reasons, revenue-at-risk audit queue and AUDIT_HOLD flags."
)

try:
    artifacts = load_artifacts(str(paths["processed_dir"]), str(paths["output_dir"]))
except (FileNotFoundError, OSError):
    st.error(
        "Pipeline outputs not found. Run `uv run python -m src.phantom_detection.run_pipeline` first."
    )
    st.stop()

risk = artifacts["risk"]
queue = artifacts["queue"]
benchmark = artifacts["benchmark"]
shap_values = artifacts["shap"]

latest_date = pd.Timestamp(risk["date"].max())
stores = ["All stores"] + sorted(risk["store_id"].unique())

sidebar = st.sidebar
sidebar.header("Controls")
selected_store = sidebar.selectbox("Store", stores)
audit_capacity = sidebar.slider("Daily audit capacity (K)", 5, 40, k_default)
hold_threshold = sidebar.slider("AUDIT_HOLD threshold", 0.50, 0.99, threshold, step=0.01)
history_days = sidebar.slider("History window (days)", 7, 60, 21)

if selected_store == "All stores":
    store_risk = risk
    store_queue = queue
else:
    store_risk = risk[risk["store_id"] == selected_store]
    store_queue = queue[queue["store_id"] == selected_store]

latest_risk = store_risk[store_risk["date"] == latest_date]
queue_view = store_queue.head(audit_capacity).copy()

total_revenue_at_risk = float(queue_view["revenue_at_risk"].sum())
held_bins = int((latest_risk["phantom_risk_score"] >= hold_threshold).sum())
primary = benchmark[benchmark["model_name"].str.startswith("LightGBM")].iloc[0]
blind = benchmark[benchmark["model_name"].str.startswith("Blind")].iloc[0]

metric_columns = st.columns(5)
metric_columns[0].metric("Active bins today", f"{len(latest_risk):,}")
metric_columns[1].metric("Bins on AUDIT_HOLD", f"{held_bins:,}")
metric_columns[2].metric(f"Revenue at risk ({symbol}/day)", f"{total_revenue_at_risk:,.0f}")
metric_columns[3].metric("Precision@K (hold-out)", f"{primary['precision_at_k']:.2f}")
metric_columns[4].metric("MTTD (operating h)", f"{primary['mttd_hours']:.1f}")

left, right = st.columns([3, 2])

with left:
    st.subheader(f"Prioritised cycle-count queue - {latest_date.date()}")
    if queue_view.empty:
        st.info("No bins in the audit queue for this selection.")
    else:
        chart_data = queue_view.sort_values("revenue_at_risk")
        figure = px.bar(
            chart_data,
            x="revenue_at_risk",
            y="bin_id",
            orientation="h",
            color="phantom_risk_score",
            color_continuous_scale="Reds",
            hover_data=["sku_id", "top_reason", "flag_audit_hold"],
            labels={"revenue_at_risk": f"Revenue at risk ({symbol}/day)", "bin_id": "Bin"},
        )
        figure.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
        st.plotly_chart(figure, width="stretch")

        table = queue_view[
            [
                "priority_rank",
                "store_id",
                "bin_id",
                "sku_id",
                "phantom_risk_score",
                "revenue_at_risk",
                "flag_audit_hold",
                "top_reason",
            ]
        ].copy()
        table["revenue_at_risk"] = table["revenue_at_risk"].map(lambda value: f"{symbol}{value:,.2f}")
        table["phantom_risk_score"] = table["phantom_risk_score"].map(lambda value: f"{value:.3f}")
        st.dataframe(table, width="stretch", hide_index=True)

with right:
    st.subheader("Risk trend")
    window_start = latest_date - pd.Timedelta(days=history_days - 1)
    trend_source = store_risk[store_risk["date"] >= window_start]
    trend = (
        trend_source.groupby("date", sort=True)
        .agg(mean_risk=("phantom_risk_score", "mean"), held=("phantom_risk_score", lambda s: int((s >= hold_threshold).sum())))
        .reset_index()
    )
    trend_figure = go.Figure()
    trend_figure.add_trace(
        go.Scatter(x=trend["date"], y=trend["mean_risk"], mode="lines", name="Mean phantom risk", line=dict(color="#c0392b"))
    )
    trend_figure.add_trace(
        go.Bar(x=trend["date"], y=trend["held"], name="Bins on hold", yaxis="y2", marker_color="#f39c12", opacity=0.45)
    )
    trend_figure.update_layout(
        height=250,
        margin=dict(l=0, r=0, t=10, b=0),
        yaxis=dict(title="Mean risk"),
        yaxis2=dict(title="On hold", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.15),
    )
    st.plotly_chart(trend_figure, width="stretch")

    st.subheader("Why is this bin flagged?")
    candidate_bins = queue_view["bin_id"].tolist() or latest_risk["bin_id"].tolist()
    if candidate_bins:
        selected_bin = st.selectbox("Bin", candidate_bins)
        shap_columns = [f"shap_{feature}" for feature in FEATURE_COLUMNS if f"shap_{feature}" in shap_values.columns]
        bin_rows = shap_values[(shap_values["bin_id"] == selected_bin) & (shap_values["date"] == latest_date)]
        if bin_rows.empty:
            bin_rows = shap_values[shap_values["bin_id"] == selected_bin].tail(1)
        if not bin_rows.empty and shap_columns:
            contributions = pd.DataFrame(
                {
                    "feature": [column.replace("shap_", "") for column in shap_columns],
                    "shap": bin_rows[shap_columns].to_numpy(dtype="float64").reshape(-1),
                }
            )
            contributions = contributions.reindex(
                contributions["shap"].abs().sort_values(ascending=False).index
            ).head(8)
            contributions = contributions.sort_values("shap")
            shap_figure = px.bar(
                contributions,
                x="shap",
                y="feature",
                orientation="h",
                color="shap",
                color_continuous_scale="RdBu",
                labels={"shap": "SHAP contribution (log-odds)", "feature": ""},
            )
            shap_figure.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
            st.plotly_chart(shap_figure, width="stretch")
            reason_row = latest_risk[latest_risk["bin_id"] == selected_bin]
            if not reason_row.empty:
                st.info(str(reason_row.iloc[0]["top_reason"]))

st.divider()
st.subheader("Model benchmark - hold-out window")
comparison = benchmark.rename(
    columns={
        "model_name": "Model",
        "precision_at_k": "Precision@K",
        "recall_at_k": "Recall@K",
        "pr_auc": "PR-AUC",
        "mttd_hours": "MTTD (h)",
        "audit_effort_reduction_pct": "Audit effort reduction (%)",
    }
)
st.dataframe(comparison, width="stretch", hide_index=True)
st.caption(
    f"Blind sequential auditing: precision {blind['precision_at_k']:.2f}, recall {blind['recall_at_k']:.2f}, "
    f"MTTD {blind['mttd_hours']:.1f} h. AUDIT_HOLD threshold: {hold_threshold:.2f}."
)
