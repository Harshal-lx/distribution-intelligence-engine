"""Executive What-If Simulator dashboard.

Run from the project root with::

    streamlit run app/dashboard.py

The app loads the project parquet files once (cached), lets an executive flex the
network in the sidebar, and compares the FEFO LP against the naive baseline
across four tabs: KPIs, dispatch plan, risk/forecast explorer and a scenario
comparison table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.baseline import load_config, resolve_path
from src.optimization.risk_engine import (
    compute_store_risk,
    compute_warehouse_expiry_risk,
)
from src.simulation.what_if import cost_breakdown, run_scenario

RAW_FILES = (
    "sales_history",
    "warehouse_inventory",
    "transport_matrix",
    "store_inventory",
)

LP_COLOR = "#0F766E"
BASELINE_COLOR = "#D97706"
PLAN_COLORS = {"FEFO LP": LP_COLOR, "Naive Baseline": BASELINE_COLOR}

# kpi -> (is_currency, is_percent)
KPI_DISPLAY = {
    "total_objective_cost": (True, False),
    "total_transport_cost": (True, False),
    "fill_rate_pct": (False, True),
    "total_shortage_units": (False, False),
    "total_expiry_waste_units": (False, False),
    "expired_in_transit_units": (False, False),
}

st.set_page_config(
    page_title="Distribution Intelligence · What-If Simulator",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {padding-top: 2.2rem; padding-bottom: 3rem;}
        [data-testid="stMetricValue"] {font-size: 1.55rem;}
        [data-testid="stMetricDelta"] {font-size: 0.85rem;}
        div[data-testid="stMetric"] {padding: 0.9rem 1rem;}
        .scenario-chip {
            display: inline-block; padding: 0.2rem 0.65rem; margin: 0 0.35rem 0.35rem 0;
            border-radius: 999px; background: #F0FDFA; color: #115E59;
            border: 1px solid #99F6E4; font-size: 0.82rem; font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data access
# ---------------------------------------------------------------------------
def _resolve_dirs(config: dict) -> tuple[Path, Path]:
    return (
        resolve_path(config["paths"]["raw_dir"]),
        resolve_path(config["paths"]["processed_dir"]),
    )


def _data_signature(config: dict) -> float:
    """Cheap cache-buster that changes whenever an input parquet changes."""
    raw_dir, processed_dir = _resolve_dirs(config)
    candidates = [PROJECT_ROOT / "config.yaml"]
    candidates += [raw_dir / f"{name}.parquet" for name in RAW_FILES]
    candidates += [processed_dir / name for name in ("forecasts.parquet",)]
    mtimes = [path.stat().st_mtime for path in candidates if path.exists()]
    return max(mtimes, default=0.0)


@st.cache_data(show_spinner=False)
def load_project_data(
    raw_dir: str, processed_dir: str, signature: float
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    """Load the raw parquet inputs and the forecast contract frame."""
    raw = {
        name: pd.read_parquet(Path(raw_dir) / f"{name}.parquet")
        for name in RAW_FILES
    }
    forecast_path = Path(processed_dir) / "forecasts.parquet"
    forecasts = (
        pd.read_parquet(forecast_path) if forecast_path.exists() else None
    )
    return raw, forecasts


@st.cache_data(show_spinner="Scoring store and warehouse risk…")
def load_risk(
    raw_dir: str,
    processed_dir: str,
    signature: float,
    demand_multiplier: float = 1.0,
    disabled_warehouses: tuple[str, ...] = (),
) -> dict[str, pd.DataFrame]:
    config = load_config()
    raw_data, forecasts_df = load_project_data(raw_dir, processed_dir, signature)
    if forecasts_df is None:
        raise FileNotFoundError("forecasts.parquet is required to compute risk alerts")

    scenario_forecasts = forecasts_df.copy()
    for col in ("p10", "p50", "p90"):
        if col in scenario_forecasts.columns:
            scenario_forecasts[col] = (
                scenario_forecasts[col].astype("float64") * float(demand_multiplier)
            )

    reference_date = pd.to_datetime(scenario_forecasts["date"]).min() - pd.Timedelta(
        days=1
    )
    planning_horizon = int(config["optimization"]["planning_horizon_days"])

    transport_df = raw_data["transport_matrix"]
    warehouse_inv = raw_data["warehouse_inventory"].copy()
    if disabled_warehouses:
        disabled_set = set(disabled_warehouses)
        outage_mask = warehouse_inv["warehouse_id"].astype(str).isin(disabled_set)
        warehouse_inv.loc[outage_mask, "quantity_on_hand"] = 0
        online_transport = transport_df[
            ~transport_df["warehouse_id"].astype(str).isin(disabled_set)
        ]
        transport_df = (
            online_transport
            if not online_transport.empty
            else transport_df.assign(lead_time_days=planning_horizon)
        )

    return {
        "store_risk": compute_store_risk(
            forecasts_df=scenario_forecasts,
            store_inventory_df=raw_data["store_inventory"],
            transport_df=transport_df,
        ),
        "warehouse_risk": compute_warehouse_expiry_risk(
            warehouse_inventory_df=warehouse_inv,
            planning_horizon_days=planning_horizon,
            reference_date=reference_date,
        ),
    }


@st.cache_data(show_spinner="Solving the FEFO LP and naive baseline…")
def run_scenario_cached(
    raw_dir: str,
    processed_dir: str,
    signature: float,
    demand_multiplier: float,
    disabled_warehouses: tuple[str, ...],
    transport_cost_multiplier: float,
    shortage_penalty_alpha: float | None,
    expiry_penalty_beta: float | None,
) -> dict:
    config = load_config()
    raw_data, forecasts = load_project_data(raw_dir, processed_dir, signature)
    return run_scenario(
        raw_data,
        forecasts,
        config,
        demand_multiplier=demand_multiplier,
        disabled_warehouses=list(disabled_warehouses),
        transport_cost_multiplier=transport_cost_multiplier,
        shortage_penalty_alpha=shortage_penalty_alpha,
        expiry_penalty_beta=expiry_penalty_beta,
    )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def format_value(kpi: str, value: float) -> str:
    is_currency, is_percent = KPI_DISPLAY.get(kpi, (False, False))
    if is_percent:
        return f"{value:,.1f}%"
    if is_currency:
        return f"${value:,.0f}"
    return f"{value:,.0f}"


def format_delta(kpi: str, delta: float) -> str:
    is_currency, is_percent = KPI_DISPLAY.get(kpi, (False, False))
    threshold = 0.05 if is_percent else 0.5
    if abs(delta) < threshold:
        return "—"
    prefix = "+" if delta > 0 else "-"
    magnitude = f"{abs(delta):,.0f}"
    if is_percent:
        return f"{prefix}{abs(delta):,.1f} pts"
    if is_currency:
        return f"{prefix}${magnitude}"
    return f"{prefix}{magnitude}"


def _base_layout(figure: go.Figure, *, height: int = 420) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="white"),
    )
    return figure


# ---------------------------------------------------------------------------
# Bootstrap data
# ---------------------------------------------------------------------------
config = load_config()
raw_dir, processed_dir = _resolve_dirs(config)
signature = _data_signature(config)

raw_data, forecasts = load_project_data(
    str(raw_dir), str(processed_dir), signature
)
if forecasts is None:
    st.error(
        "`forecasts.parquet` was not found in the processed directory. "
        "Run `python -m src.forecasting.xgboost_model` first, then reload."
    )
    st.stop()

warehouse_ids = sorted(
    raw_data["warehouse_inventory"]["warehouse_id"].astype(str).unique()
)
optimization_config = config["optimization"]

# ---------------------------------------------------------------------------
# Sidebar — what-if controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🎛️ What-If Controls")
    st.caption("Flex the network, then re-optimize both plans on the same scenario.")

    demand_multiplier = st.slider(
        "Demand Multiplier",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Scales every forecast quantile. 1.3 simulates a +30% demand spike.",
    )
    disabled_warehouses = st.multiselect(
        "Simulate Warehouse Outage",
        options=warehouse_ids,
        default=[],
        placeholder="All warehouses online",
        help="Selected warehouses are forced to zero on-hand stock.",
    )
    transport_cost_multiplier = st.slider(
        "Transport Cost Multiplier",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Scales every lane's cost per unit. 1.2 simulates +20% freight.",
    )

    with st.expander("Advanced penalty weights"):
        override_alpha = st.checkbox("Override shortage penalty α", value=False)
        alpha_value = st.number_input(
            "Shortage penalty α ($/unit)",
            min_value=0.0,
            value=float(optimization_config["shortage_penalty_alpha"]),
            step=5.0,
            disabled=not override_alpha,
        )
        override_beta = st.checkbox("Override expiry penalty β", value=False)
        beta_value = st.number_input(
            "Expiry penalty β ($/unit)",
            min_value=0.0,
            value=float(optimization_config["expiry_penalty_beta"]),
            step=5.0,
            disabled=not override_beta,
        )

    shortage_penalty_alpha = alpha_value if override_alpha else None
    expiry_penalty_beta = beta_value if override_beta else None

    st.divider()
    run_clicked = st.button(
        "Run Optimization",
        type="primary",
        width="stretch",
        help="Re-solve the FEFO LP and naive baseline for this scenario.",
    )

    controls = (
        round(float(demand_multiplier), 2),
        tuple(disabled_warehouses),
        round(float(transport_cost_multiplier), 2),
        shortage_penalty_alpha,
        expiry_penalty_beta,
    )

    st.divider()
    st.caption("Active scenario")

if run_clicked or "scenario" not in st.session_state:
    try:
        st.session_state["scenario"] = run_scenario_cached(
            str(raw_dir),
            str(processed_dir),
            signature,
            *controls,
        )
        st.session_state["scenario_controls"] = controls
    except Exception as exc:  # pragma: no cover - defensive UI path
        if "scenario" in st.session_state:
            st.sidebar.error(f"Scenario failed: {exc}")
        else:
            st.error(f"Could not run the scenario: {exc}")
            st.stop()

scenario = st.session_state["scenario"]
scenario_stale = st.session_state.get("scenario_controls") != controls
active_overrides = scenario["overrides"]

with st.sidebar:
    outage_label = (
        ", ".join(active_overrides["disabled_warehouses"])
        if active_overrides["disabled_warehouses"]
        else "None"
    )
    st.markdown(
        f"""
        <span class="scenario-chip">Demand ×{active_overrides["demand_multiplier"]:.1f}</span>
        <span class="scenario-chip">Freight ×{active_overrides["transport_cost_multiplier"]:.1f}</span>
        <span class="scenario-chip">Outages: {outage_label}</span>
        """
        ,
        unsafe_allow_html=True,
    )
    st.caption(
        f"α = ${active_overrides['shortage_penalty_alpha']:,.0f}/unit · "
        f"β = ${active_overrides['expiry_penalty_beta']:,.0f}/unit"
    )

if scenario_stale:
    st.info(
        "Sidebar controls changed. Click **Run Optimization** to refresh the "
        "results (the tables below still show the last solved scenario)."
    )

lp_kpis = scenario["lp_kpis"]
baseline_kpis = scenario["baseline_kpis"]
comparison_df = scenario["comparison_df"]
lp_dispatch = scenario["lp_dispatch"]
baseline_dispatch = scenario["baseline_dispatch"]
reference_date = pd.Timestamp(scenario["reference_date"])

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📦 Distribution Intelligence Engine")
st.caption(
    "FEFO dispatch optimization vs. naive allocation · "
    f"reference date {reference_date:%d %b %Y} · "
    f"{len(lp_dispatch):,} LP shipment rows"
)

tab_kpi, tab_dispatch, tab_risk, tab_compare = st.tabs(
    [
        "📊 Executive KPIs",
        "🚚 Dispatch Plan (FEFO)",
        "🚨 Risk & Forecast Explorer",
        "🧮 Scenario Comparison",
    ]
)


# ---------------------------------------------------------------------------
# Tab 1 — Executive KPIs
# ---------------------------------------------------------------------------
with tab_kpi:
    st.subheader("Executive KPIs")
    st.caption(
        "Values are FEFO LP outcomes. Deltas compare against the naive baseline "
        "on the identical scenario (green is better)."
    )

    metric_specs = [
        ("Total Objective Cost", "total_objective_cost", True, "inverse"),
        ("Fill Rate", "fill_rate_pct", False, "normal"),
        ("Expiry Waste Units", "total_expiry_waste_units", True, "inverse"),
        ("Expired in Transit Units", "expired_in_transit_units", True, "inverse"),
    ]
    metric_columns = st.columns(4)
    for column, (label, kpi, lower_is_better, delta_color) in zip(
        metric_columns, metric_specs, strict=True
    ):
        lp_value = float(lp_kpis[kpi])
        baseline_value = float(baseline_kpis[kpi])
        delta_label = format_delta(kpi, lp_value - baseline_value)
        column.metric(
            label,
            format_value(kpi, lp_value),
            delta=None if delta_label == "—" else delta_label,
            delta_color=delta_color,
            help=f"Naive baseline: {format_value(kpi, baseline_value)}",
            border=True,
        )

    st.caption(
        "Delta = FEFO LP − Naive Baseline. Lower is better for cost and unit "
        "metrics; higher is better for fill rate."
    )

    st.divider()
    left, right = st.columns(2)

    with left:
        st.markdown("**Cost breakdown**")
        breakdown_rows = []
        for plan_name, kpis in (
            ("FEFO LP", lp_kpis),
            ("Naive Baseline", baseline_kpis),
        ):
            for component, value in cost_breakdown(kpis, scenario["config"]).items():
                breakdown_rows.append(
                    {"Plan": plan_name, "Cost component": component, "Cost": value}
                )
        cost_fig = px.bar(
            pd.DataFrame(breakdown_rows),
            x="Cost component",
            y="Cost",
            color="Plan",
            barmode="group",
            color_discrete_map=PLAN_COLORS,
            text_auto=".3s",
        )
        cost_fig.update_traces(textposition="outside", cliponaxis=False)
        cost_fig.update_layout(
            yaxis_title="Cost ($)", xaxis_title="", showlegend=True
        )
        st.plotly_chart(_base_layout(cost_fig), width="stretch")

    with right:
        st.markdown("**Waste & shortage units**")
        unit_rows = []
        for plan_name, kpis in (
            ("FEFO LP", lp_kpis),
            ("Naive Baseline", baseline_kpis),
        ):
            for metric_label, kpi in (
                ("Shortage units", "total_shortage_units"),
                ("Expiry waste units", "total_expiry_waste_units"),
                ("Expired in transit", "expired_in_transit_units"),
            ):
                unit_rows.append(
                    {"Plan": plan_name, "Metric": metric_label, "Units": kpis[kpi]}
                )
        units_fig = px.bar(
            pd.DataFrame(unit_rows),
            x="Metric",
            y="Units",
            color="Plan",
            barmode="group",
            color_discrete_map=PLAN_COLORS,
            text_auto=".3s",
        )
        units_fig.update_traces(textposition="outside", cliponaxis=False)
        units_fig.update_layout(yaxis_title="Units", xaxis_title="")
        st.plotly_chart(_base_layout(units_fig), width="stretch")


# ---------------------------------------------------------------------------
# Tab 2 — Dispatch plan
# ---------------------------------------------------------------------------
with tab_dispatch:
    st.subheader("FEFO Dispatch Plan")
    st.caption(
        "Shipments honour batch shelf life, route capacity and store headroom. "
        "Filter the plan, then download it as CSV."
    )

    filter_a, filter_b, filter_c = st.columns(3)
    selected_warehouses = filter_a.multiselect(
        "Warehouse",
        sorted(lp_dispatch["warehouse_id"].astype(str).unique()),
        placeholder="All warehouses",
        key="dispatch_warehouse_filter",
    )
    selected_stores = filter_b.multiselect(
        "Store",
        sorted(lp_dispatch["store_id"].astype(str).unique()),
        placeholder="All stores",
        key="dispatch_store_filter",
    )
    selected_skus = filter_c.multiselect(
        "SKU",
        sorted(lp_dispatch["sku_id"].astype(str).unique()),
        placeholder="All SKUs",
        key="dispatch_sku_filter",
    )

    filtered_dispatch = lp_dispatch.copy()
    if selected_warehouses:
        filtered_dispatch = filtered_dispatch[
            filtered_dispatch["warehouse_id"].astype(str).isin(selected_warehouses)
        ]
    if selected_stores:
        filtered_dispatch = filtered_dispatch[
            filtered_dispatch["store_id"].astype(str).isin(selected_stores)
        ]
    if selected_skus:
        filtered_dispatch = filtered_dispatch[
            filtered_dispatch["sku_id"].astype(str).isin(selected_skus)
        ]

    summary_a, summary_b, summary_c = st.columns(3)
    summary_a.metric("Shipment Rows", f"{len(filtered_dispatch):,}", border=True)
    summary_b.metric(
        "Shipped Units",
        f"{filtered_dispatch['ship_qty'].sum():,.0f}" if not filtered_dispatch.empty else "0",
        border=True,
    )
    summary_c.metric(
        "Active Warehouses",
        f"{filtered_dispatch['warehouse_id'].nunique():,}" if not filtered_dispatch.empty else "0",
        border=True,
    )

    st.dataframe(
        filtered_dispatch.reset_index(drop=True),
        width="stretch",
        hide_index=True,
        column_config={
            "ship_qty": st.column_config.NumberColumn("Ship Qty", format="%.0f"),
        },
    )
    st.download_button(
        "⬇️ Download dispatch plan (CSV)",
        data=filtered_dispatch.to_csv(index=False).encode("utf-8"),
        file_name="fefo_dispatch_plan.csv",
        mime="text/csv",
        width="stretch",
    )

    st.divider()
    st.markdown("**Total shipped units by warehouse**")
    by_warehouse = (
        lp_dispatch.groupby("warehouse_id", as_index=False)["ship_qty"]
        .sum()
        .sort_values("ship_qty", ascending=False)
    )
    if by_warehouse.empty:
        st.info("No shipments scheduled in the current scenario.")
    else:
        warehouse_fig = px.bar(
            by_warehouse,
            x="warehouse_id",
            y="ship_qty",
            text_auto=".3s",
            color_discrete_sequence=[LP_COLOR],
        )
        warehouse_fig.update_traces(textposition="outside", cliponaxis=False)
        warehouse_fig.update_layout(
            xaxis_title="Warehouse", yaxis_title="Shipped units", showlegend=False
        )
        st.plotly_chart(_base_layout(warehouse_fig, height=380), width="stretch")


# ---------------------------------------------------------------------------
# Tab 3 — Risk alerts & forecast explorer
# ---------------------------------------------------------------------------
with tab_risk:
    st.subheader("Risk Alerts")
    scenario_forecasts = scenario["forecasts"]
    try:
        risk = load_risk(
            str(raw_dir),
            str(processed_dir),
            signature,
            demand_multiplier=active_overrides["demand_multiplier"],
            disabled_warehouses=tuple(active_overrides["disabled_warehouses"]),
        )
        store_risk = risk["store_risk"]
        warehouse_risk = risk["warehouse_risk"]
    except Exception as exc:  # pragma: no cover - defensive UI path
        st.warning(f"Risk engine could not run: {exc}")
        store_risk = None
        warehouse_risk = None

    if store_risk is not None and warehouse_risk is not None:
        stockout_count = int(store_risk["stockout_risk"].sum())
        expiry_risk_count = int(warehouse_risk["expiry_risk"].sum())
        expiry_units = float(
            warehouse_risk.loc[
                warehouse_risk["expiry_risk"], "quantity_on_hand"
            ].sum()
        )

        risk_a, risk_b, risk_c = st.columns(3)
        risk_a.metric(
            "Stockout-Risk Store/SKU Pairs",
            f"{stockout_count:,}",
            help=f"Out of {len(store_risk):,} store/SKU pairs. "
            "Cover is shorter than the fastest inbound lead time.",
            border=True,
        )
        risk_b.metric(
            "Expiring Warehouse Batches",
            f"{expiry_risk_count:,}",
            help=f"Out of {len(warehouse_risk):,} batches. "
            "Batches expire within the planning horizon.",
            border=True,
        )
        risk_c.metric(
            "Units Expiring in Horizon",
            f"{expiry_units:,.0f}",
            help="On-hand units in batches flagged for expiry risk.",
            border=True,
        )

        st.markdown("**Store stockout alerts**")
        store_col, toggle_col = st.columns([3, 1])
        store_filter = store_col.multiselect(
            "Filter stores",
            sorted(store_risk["store_id"].astype(str).unique()),
            placeholder="All stores",
            key="risk_store_filter",
        )
        only_stockout = toggle_col.toggle(
            "Only at-risk rows", value=True, key="risk_only_stockout"
        )
        store_alert = store_risk.copy()
        if store_filter:
            store_alert = store_alert[
                store_alert["store_id"].astype(str).isin(store_filter)
            ]
        if only_stockout:
            store_alert = store_alert[store_alert["stockout_risk"]]
        st.dataframe(
            store_alert.sort_values("days_of_cover").reset_index(drop=True),
            width="stretch",
            hide_index=True,
            column_config={
                "current_stock": st.column_config.NumberColumn(
                    "Current Stock", format="%.0f"
                ),
                "avg_daily_demand": st.column_config.NumberColumn(
                    "Avg Daily Demand", format="%.1f"
                ),
                "days_of_cover": st.column_config.NumberColumn(
                    "Days of Cover", format="%.1f"
                ),
                "stockout_risk": st.column_config.CheckboxColumn("Stockout Risk"),
            },
        )

        st.markdown("**Warehouse expiry alerts**")
        expiry_col, expiry_toggle_col = st.columns([3, 1])
        warehouse_filter = expiry_col.multiselect(
            "Filter warehouses",
            sorted(warehouse_risk["warehouse_id"].astype(str).unique()),
            placeholder="All warehouses",
            key="risk_warehouse_filter",
        )
        only_expiry = expiry_toggle_col.toggle(
            "Only at-risk rows", value=True, key="risk_only_expiry"
        )
        expiry_alert = warehouse_risk.copy()
        if warehouse_filter:
            expiry_alert = expiry_alert[
                expiry_alert["warehouse_id"].astype(str).isin(warehouse_filter)
            ]
        if only_expiry:
            expiry_alert = expiry_alert[expiry_alert["expiry_risk"]]
        st.dataframe(
            expiry_alert.sort_values("days_to_expiry").reset_index(drop=True),
            width="stretch",
            hide_index=True,
            column_config={
                "quantity_on_hand": st.column_config.NumberColumn(
                    "On Hand", format="%.0f"
                ),
                "days_to_expiry": st.column_config.NumberColumn(
                    "Days to Expiry", format="%d"
                ),
                "expiry_risk": st.column_config.CheckboxColumn("Expiry Risk"),
            },
        )

    st.divider()
    st.subheader("Forecast Explorer")
    st.caption(
        "Last 30 days of observed sales plus the 7-day scenario forecast. "
        "The shaded band spans p10–p90; the solid line is p50."
    )

    forecast_store_col, forecast_sku_col = st.columns(2)
    forecast_store = forecast_store_col.selectbox(
        "Store",
        sorted(scenario_forecasts["store_id"].astype(str).unique()),
        key="forecast_store",
    )
    forecast_sku = forecast_sku_col.selectbox(
        "SKU",
        sorted(scenario_forecasts["sku_id"].astype(str).unique()),
        key="forecast_sku",
    )

    sales = raw_data["sales_history"]
    history = (
        sales[
            (sales["store_id"].astype(str) == forecast_store)
            & (sales["sku_id"].astype(str) == forecast_sku)
        ]
        .sort_values("date")
        .tail(30)
    )
    pair_forecast = (
        scenario_forecasts[
            (scenario_forecasts["store_id"].astype(str) == forecast_store)
            & (scenario_forecasts["sku_id"].astype(str) == forecast_sku)
        ]
        .sort_values("date")
        .copy()
    )

    if pair_forecast.empty:
        st.info("No forecast rows exist for this store/SKU pair.")
    else:
        forecast_fig = go.Figure()
        if not history.empty:
            forecast_fig.add_trace(
                go.Scatter(
                    x=history["date"],
                    y=history["units_sold"],
                    mode="lines+markers",
                    name="Historical units sold",
                    line=dict(color="#475569", width=2),
                    marker=dict(size=4),
                )
            )
        forecast_fig.add_trace(
            go.Scatter(
                x=pair_forecast["date"],
                y=pair_forecast["p10"],
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        forecast_fig.add_trace(
            go.Scatter(
                x=pair_forecast["date"],
                y=pair_forecast["p90"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(15, 118, 110, 0.18)",
                name="p10–p90 range",
                hoverinfo="skip",
            )
        )
        forecast_fig.add_trace(
            go.Scatter(
                x=pair_forecast["date"],
                y=pair_forecast["p50"],
                mode="lines+markers",
                name="Forecast p50",
                line=dict(color=LP_COLOR, width=2.5),
                marker=dict(size=5),
            )
        )
        forecast_fig.add_vline(
            x=pair_forecast["date"].min(),
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text="Forecast window",
            annotation_position="top left",
        )
        forecast_fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Units",
            hovermode="x unified",
        )
        st.plotly_chart(_base_layout(forecast_fig, height=430), width="stretch")

        if pair_forecast["p10"].equals(pair_forecast["p90"]):
            st.caption(
                "This point forecaster sets p10 = p50 = p90, so the uncertainty "
                "band collapses onto the p50 line."
            )


# ---------------------------------------------------------------------------
# Tab 4 — Scenario comparison table
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("Scenario Comparison")
    st.caption(
        "All six KPIs side by side. Delta = FEFO LP − Naive Baseline; "
        "a negative delta is an improvement for cost and unit metrics."
    )

    comparison_rows = []
    for row in comparison_df.itertuples(index=False):
        delta_pct = (
            "—" if pd.isna(row.delta_pct) else f"{row.delta_pct:+.1f}%"
        )
        comparison_rows.append(
            {
                "KPI": row.label,
                "FEFO LP": format_value(row.kpi, row.fefo_lp),
                "Naive Baseline": format_value(row.kpi, row.naive_baseline),
                "Delta": format_delta(row.kpi, row.delta),
                "Delta %": delta_pct,
                "Better Plan": row.preferred,
            }
        )
    comparison_table = pd.DataFrame(comparison_rows)

    st.dataframe(
        comparison_table,
        width="stretch",
        hide_index=True,
    )

    lp_wins = int((comparison_df["preferred"] == "FEFO LP").sum())
    objective_gap = float(
        baseline_kpis["total_objective_cost"] - lp_kpis["total_objective_cost"]
    )
    if objective_gap > 0:
        st.success(
            f"FEFO LP is preferred on **{lp_wins} of "
            f"{len(comparison_df)} KPIs**, saving "
            f"**${objective_gap:,.0f}** in total objective cost for this scenario."
        )
    elif abs(objective_gap) <= 1e-6:
        st.info(
            f"FEFO LP and the naive baseline tie on total objective cost "
            f"(**{lp_wins} of {len(comparison_df)} KPIs** preferred for FEFO LP)."
        )
    else:
        st.warning(
            f"FEFO LP is preferred on **{lp_wins} of "
            f"{len(comparison_df)} KPIs**, with total objective cost "
            f"**${abs(objective_gap):,.0f}** higher than the baseline."
        )

    st.download_button(
        "⬇️ Download scenario comparison (CSV)",
        data=comparison_df.to_csv(index=False).encode("utf-8"),
        file_name="scenario_comparison.csv",
        mime="text/csv",
        width="stretch",
    )

    st.divider()
    st.markdown("**Scenario definition**")
    st.json(
        {
            "demand_multiplier": active_overrides["demand_multiplier"],
            "disabled_warehouses": active_overrides["disabled_warehouses"],
            "transport_cost_multiplier": active_overrides[
                "transport_cost_multiplier"
            ],
            "shortage_penalty_alpha": active_overrides[
                "shortage_penalty_alpha"
            ],
            "expiry_penalty_beta": active_overrides["expiry_penalty_beta"],
            "reference_date": f"{reference_date:%Y-%m-%d}",
        }
    )
