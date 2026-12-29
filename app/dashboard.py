"""Belagavi Quick-Commerce Operations Control Tower.

Run from the project root with::

    streamlit run app/dashboard.py

The app loads the project parquet files once (cached), maps the opaque simulation
IDs onto real Belagavi hubs, dark stores and Indian FMCG products, and lets an
executive flex the network from the top-right What-If Simulator popover. Results
are organized into five sidebar-navigated pages:

1. System Overview — executive landing page and closed-loop architecture,
2. Belagavi Network — live network map, KPIs and FEFO dispatch plan,
3. 2.5D Dark Store Twin — rack elevation / 3D isometric slotting view +
   put-away simulator (Module 1),
4. Phantom Radar — Phantom Inventory Radar + cycle-count audit queue (Module 2),
5. Forecasts & Benchmarks — risk alerts, forecast explorer and scenario table.

Modules 1 and 2 read their four parquet contracts from ``paths.outputs_dir`` when
present and otherwise fall back to a deterministic, schema-matched preview
(``mfc_preview``), so the pages never render empty while the engines land.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _path in (APP_DIR, PROJECT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from belagavi_metadata import (
    CONTROL_TOWER_NAME,
    map_products,
    map_stores,
    map_warehouses,
    product_name,
    store_name,
    warehouse_name,
)
from mfc_preview import (
    AUDIT_RISK_THRESHOLD,
    MODULE_FILES,
    MFCModuleData,
    load_module_data,
    route_putaway,
)

# Per-module provenance is tracked by mfc_preview; Module 1 and Module 2 can be
# live independently.
from isometric_twin import render_isometric_twin
from rack_views import isometric_figure, rack_elevation_html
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

LP_COLOR = "#14B8A6"
BASELINE_COLOR = "#F59E0B"
PLAN_COLORS = {"FEFO LP": LP_COLOR, "Naive Baseline": BASELINE_COLOR}

# Belagavi Control Tower palette
ROUTE_COLOR = "#14B8A6"
HUB_ONLINE_COLOR = "#22D3EE"
HUB_OFFLINE_COLOR = "#B45353"
STORE_HEALTHY_COLOR = "#22C55E"
STORE_RISK_COLOR = "#EF4444"
MAP_CENTER = {"lat": 15.862, "lon": 74.515}
MAP_ZOOM = 12.1
# Display heuristic: an MFC is red once this share of its assortment is flagged.
STORE_RISK_SKU_SHARE = 0.4

#: Session-state key shared by the rack views and Module 2 audit controls.
AUDIT_STATE_KEY = "audit_hold_locks"

#: Session-state key holding simulated put-away writes per store and bin:
#: ``{store_id: {bin_id: {assigned_qty, fill_rate_pct, sku_id?}}}``.
LIVE_SLOTTING_KEY = "live_slotting_overrides"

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
    page_title="Belagavi Operations Control Tower",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    """Load the Operations Control Tower stylesheet exactly once per rerun."""

    styles_path = APP_DIR / "styles.css"
    css = styles_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


inject_styles()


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
    outputs_dir = resolve_path(config["paths"]["outputs_dir"])
    candidates = [PROJECT_ROOT / "config.yaml"]
    candidates += [raw_dir / f"{name}.parquet" for name in RAW_FILES]
    candidates += [processed_dir / name for name in ("forecasts.parquet",)]
    candidates += [outputs_dir / name for name in MODULE_FILES]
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


@st.cache_data(show_spinner="Compiling dark-store slotting & phantom radar…")
def load_mfc_module_data(
    outputs_dir: str,
    signature: float,
    store_ids: tuple[str, ...],
    sku_ids: tuple[str, ...],
    forecasts_df: pd.DataFrame,
    dispatch_df: pd.DataFrame,
    sales_df: pd.DataFrame,
) -> MFCModuleData:
    """Load live Module 1/2 outputs, or build the seeded preview bundle."""

    # outputs_dir and signature are cache keys: the loader re-resolves both from
    # config.yaml, while the signature busts the cache when a parquet appears.
    del outputs_dir, signature
    return load_module_data(
        load_config(),
        store_ids=store_ids,
        sku_ids=sku_ids,
        forecasts=forecasts_df,
        lp_dispatch=dispatch_df,
        sales_history=sales_df,
    )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def format_value(kpi: str, value: float) -> str:
    is_currency, is_percent = KPI_DISPLAY.get(kpi, (False, False))
    if is_percent:
        return f"{value:,.1f}%"
    if is_currency:
        return f"₹{value:,.0f}"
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
        return f"{prefix}₹{magnitude}"
    return f"{prefix}{magnitude}"


def _base_layout(figure: go.Figure, *, height: int = 420) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB", family="Inter, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            bgcolor="rgba(11,15,25,0.55)",
            bordercolor="rgba(255,255,255,0.08)",
            borderwidth=1,
            font=dict(color="#CBD5E1"),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="rgba(20,184,166,0.45)",
            font=dict(color="#E5E7EB"),
        ),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)"),
    )
    return figure


def _short_place(name: str) -> str:
    """Trim long industrial-estate suffixes for the dense map labels."""

    for suffix in (" Industrial Hub", " Industrial Area", " Logistics Park"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _format_cover(days: float) -> str:
    """Render Days of Cover, including the risk engine's infinite sentinel."""

    if not math.isfinite(days) or days >= 999:
        return "∞ (no forecast demand)"
    return f"{days:.1f} days"


def _helper_caption() -> str:
    """Small HTML helper line under the Control Tower title."""

    return (
        '<div class="tower-subtitle">'
        "FEFO batch dispatch vs. naive allocation across the "
        "<strong>Belagavi cluster</strong> — three regional hubs feeding ten "
        "dark-store MFCs. Use the <strong>What-If Simulator</strong> in the "
        "top header to stress-test demand, freight and hub outages."
        "</div>"
    )


def _page_header(
    eyebrow: str,
    title_html: str,
    subtitle: str,
    caption: str | None = None,
) -> None:
    """Render a consistent page title block across all five pages."""

    st.markdown(
        f'<div class="tower-eyebrow">{eyebrow}</div>', unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="tower-title">{title_html}</div>', unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="tower-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.caption(caption)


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
store_ids = sorted(
    raw_data["store_inventory"]["store_id"].astype(str).unique()
)
sku_ids = sorted(
    raw_data["store_inventory"]["sku_id"].astype(str).unique()
)

# Presentation-only lookups: sorted IDs -> Belagavi hubs / zones / FMCG names.
WAREHOUSE_LOOKUP = map_warehouses(warehouse_ids)
STORE_LOOKUP = map_stores(store_ids)
PRODUCT_LOOKUP = map_products(sku_ids)


def hub_label(warehouse_id: str) -> str:
    return warehouse_name(WAREHOUSE_LOOKUP, warehouse_id)


def zone_label(store_id: str) -> str:
    return store_name(STORE_LOOKUP, store_id)


def product_label(sku_id: str) -> str:
    label = product_name(PRODUCT_LOOKUP, sku_id)
    sku_text = str(sku_id)
    if label == f"SKU {sku_text}":
        return f"Unmapped · {sku_text}"
    return label


optimization_config = config["optimization"]

# ---------------------------------------------------------------------------
# Top header bar — What-If Simulator popover + active scenario chips
# ---------------------------------------------------------------------------
header_left, header_right = st.columns(
    [4.8, 1.45], vertical_alignment="center"
)

with header_right:
    with st.popover(
        "What-If Simulator",
        icon=":material/tune:",
        use_container_width=False,
    ):
        st.markdown("**What-If Controls**")
        st.caption(
            "Belagavi cluster · 3 regional hubs · 10 MFCs. "
            "Flex the network, then re-optimize both plans."
        )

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
            format_func=lambda warehouse_id: f"{hub_label(warehouse_id)} · {warehouse_id}",
            placeholder="All 3 regional hubs online",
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
            override_alpha = st.checkbox(
                "Override shortage penalty α", value=False
            )
            alpha_value = st.number_input(
                "Shortage penalty α (₹/unit)",
                min_value=0.0,
                value=float(optimization_config["shortage_penalty_alpha"]),
                step=5.0,
                disabled=not override_alpha,
            )
            override_beta = st.checkbox(
                "Override expiry penalty β", value=False
            )
            beta_value = st.number_input(
                "Expiry penalty β (₹/unit)",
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
            icon=":material/play_arrow:",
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
            st.error(f"Scenario failed: {exc}")
        else:
            st.error(f"Could not run the scenario: {exc}")
            st.stop()

scenario = st.session_state["scenario"]
scenario_stale = st.session_state.get("scenario_controls") != controls
active_overrides = scenario["overrides"]

outage_label = (
    ", ".join(
        f"{hub_label(warehouse_id)} ({warehouse_id})"
        for warehouse_id in active_overrides["disabled_warehouses"]
    )
    if active_overrides["disabled_warehouses"]
    else "All hubs online"
)
active_scenario_chips = (
    f'<span class="scenario-chip">Demand ×{active_overrides["demand_multiplier"]:.1f}</span>'
    f'<span class="scenario-chip">Freight ×{active_overrides["transport_cost_multiplier"]:.1f}</span>'
    f'<span class="scenario-chip">Outage: {outage_label}</span>'
)

with header_left:
    st.markdown(
        '<div class="tower-banner">'
        '<div class="banner-left">'
        '<span class="pulse-dot"></span>'
        '<span class="banner-text">LIVE · BELAGAVI CLUSTER</span>'
        "</div>"
        '<div class="banner-right">'
        f"{active_scenario_chips}"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

if scenario_stale:
    st.info(
        "What-If controls changed. Click **Run Optimization** in the What-If "
        "Simulator to refresh the results (the pages still show the last solved "
        "scenario)."
    )

lp_kpis = scenario["lp_kpis"]
baseline_kpis = scenario["baseline_kpis"]
comparison_df = scenario["comparison_df"]
lp_dispatch = scenario["lp_dispatch"]
baseline_dispatch = scenario["baseline_dispatch"]
reference_date = pd.Timestamp(scenario["reference_date"])

# Risk powers both the network map markers and the forecast explorer, so score
# it once per scenario instead of recomputing it inside a single page.
risk_bundle: dict[str, pd.DataFrame] | None = None
risk_error: str | None = None
try:
    risk_bundle = load_risk(
        str(raw_dir),
        str(processed_dir),
        signature,
        demand_multiplier=active_overrides["demand_multiplier"],
        disabled_warehouses=tuple(active_overrides["disabled_warehouses"]),
    )
except Exception as exc:  # pragma: no cover - defensive UI path
    risk_error = str(exc)

store_risk = risk_bundle["store_risk"] if risk_bundle is not None else None
warehouse_risk = risk_bundle["warehouse_risk"] if risk_bundle is not None else None

# Module 1 (3D slotting) and Module 2 (phantom radar) plug into the same run.
# The helper uses live outputs when all four contracts exist, otherwise it
# deterministically generates the seeded Belagavi preview.
outputs_dir = resolve_path(config["paths"]["outputs_dir"])
mfc_data: MFCModuleData | None = None
mfc_error: str | None = None
try:
    mfc_data = load_mfc_module_data(
        str(outputs_dir),
        signature,
        tuple(store_ids),
        tuple(sku_ids),
        forecasts,
        lp_dispatch,
        raw_data["sales_history"],
    )
except Exception as exc:  # pragma: no cover - defensive UI path
    mfc_error = str(exc)

# AUDIT_HOLD is a single session-wide source of truth shared by the slotting
# heatmap and the phantom radar. Seed every bin from the Module 2 flags exactly
# once; manual lock/clear actions then persist across reruns.
if mfc_data is not None:
    _audit_state = st.session_state.setdefault(AUDIT_STATE_KEY, {})
    for _row in mfc_data.phantom_risk.itertuples(index=False):
        _audit_state.setdefault(str(_row.bin_id), bool(_row.flag_audit_hold))


def _store_network_view(risk: pd.DataFrame | None) -> pd.DataFrame:
    """Aggregate stock, inbound FEFO volume and cover to one row per MFC."""

    stock = (
        raw_data["store_inventory"]
        .groupby("store_id", as_index=True)["current_stock"]
        .sum()
    )
    incoming = (
        lp_dispatch.groupby("store_id", as_index=True)["ship_qty"].sum()
        if not lp_dispatch.empty
        else pd.Series(dtype="float64")
    )

    risk_index = None
    if risk is not None and not risk.empty:
        risk_index = risk.groupby("store_id").agg(
            demand=("avg_daily_demand", "sum"),
            risk_skus=("stockout_risk", "sum"),
        )

    rows: list[dict[str, object]] = []
    for store_id in store_ids:
        place = STORE_LOOKUP.get(store_id)
        current_stock = float(stock.get(store_id, 0.0))
        inbound_units = (
            float(incoming.get(store_id, 0.0)) if not incoming.empty else 0.0
        )
        if risk_index is not None and store_id in risk_index.index:
            demand = float(risk_index.at[store_id, "demand"])
            risk_skus = int(risk_index.at[store_id, "risk_skus"])
        else:
            demand, risk_skus = 0.0, 0

        # Store-level overlay: flag an MFC when a material share of its
        # assortment is at stockout risk. The underlying per-SKU flags still
        # come straight from the risk engine and are shown in the hover card.
        at_risk = bool(sku_ids) and (
            risk_skus / len(sku_ids)
        ) >= STORE_RISK_SKU_SHARE

        rows.append(
            {
                "store_id": store_id,
                "zone": place.name if place is not None else f"MFC {store_id}",
                "lat": place.latitude if place is not None else MAP_CENTER["lat"],
                "lon": place.longitude if place is not None else MAP_CENTER["lon"],
                "current_stock": current_stock,
                "incoming": inbound_units,
                "days_of_cover": (
                    current_stock / demand if demand > 0 else float("inf")
                ),
                "at_risk": at_risk,
                "risk_skus": risk_skus,
                "sku_count": len(sku_ids),
            }
        )
    return pd.DataFrame(rows)


def _enrich_dispatch(frame: pd.DataFrame) -> pd.DataFrame:
    """Add Belagavi hub/zone and Indian FMCG names alongside the raw IDs."""

    enriched = frame.copy()
    warehouse_series = enriched["warehouse_id"].astype(str)
    store_series = enriched["store_id"].astype(str)
    sku_series = enriched["sku_id"].astype(str)

    enriched["Regional Hub"] = warehouse_series.map(hub_label)
    enriched["Dark Store (MFC)"] = store_series.map(zone_label)
    enriched["Product"] = sku_series.map(product_label)
    enriched["Category"] = sku_series.map(
        lambda sku_id: (
            PRODUCT_LOOKUP[sku_id].category
            if sku_id in PRODUCT_LOOKUP
            else "Assorted"
        )
    )
    return enriched[
        [
            "Regional Hub",
            "warehouse_id",
            "Dark Store (MFC)",
            "store_id",
            "Product",
            "Category",
            "sku_id",
            "batch_id",
            "ship_qty",
        ]
    ]


def _build_belagavi_map(
    dispatch: pd.DataFrame,
    store_view: pd.DataFrame,
    disabled: tuple[str, ...],
    hub_focus: str | None = None,
) -> go.Figure:
    """Build the Belagavi control-tower map with FEFO lanes and risk markers.

    ``hub_focus`` isolates the outbound FEFO lanes of one regional hub while
    every hub and dark store stays visible on the canvas.
    """

    figure = go.Figure()

    outbound = (
        dispatch.groupby("warehouse_id")["ship_qty"].sum()
        if not dispatch.empty
        else pd.Series(dtype="float64")
    )

    online_rows: list[dict[str, object]] = []
    offline_rows: list[dict[str, object]] = []
    for warehouse_id in warehouse_ids:
        place = WAREHOUSE_LOOKUP.get(warehouse_id)
        if place is None:
            continue
        is_offline = warehouse_id in disabled
        outbound_units = (
            float(outbound.get(warehouse_id, 0.0)) if not outbound.empty else 0.0
        )
        row = {
            "lat": place.latitude,
            "lon": place.longitude,
            "short": _short_place(place.name),
            "hover": (
                f"<b>{place.name}</b> · {warehouse_id}<br>"
                f"Status: {'OFFLINE · what-if outage' if is_offline else 'ONLINE'}<br>"
                f"Outbound FEFO: {outbound_units:,.0f} units"
            ),
        }
        (offline_rows if is_offline else online_rows).append(row)

    lanes = (
        dispatch.assign(
            warehouse_id=dispatch["warehouse_id"].astype(str),
            store_id=dispatch["store_id"].astype(str),
        )
        .groupby(["warehouse_id", "store_id"], as_index=False)["ship_qty"]
        .sum()
    )
    if hub_focus is not None:
        lanes = lanes[lanes["warehouse_id"] == str(hub_focus)]
    max_lane = float(lanes["ship_qty"].max()) if not lanes.empty else 1.0

    for lane in lanes.itertuples(index=False):
        hub = WAREHOUSE_LOOKUP.get(str(lane.warehouse_id))
        store = STORE_LOOKUP.get(str(lane.store_id))
        if hub is None or store is None:
            continue
        quantity = float(lane.ship_qty)
        ratio = quantity / max_lane if max_lane > 0 else 0.0
        width = 0.8 + 4.4 * math.sqrt(max(ratio, 0.0))
        alpha = 0.35 + 0.45 * min(max(ratio, 0.0), 1.0)
        hover = (
            f"<b>{hub.name}</b> → <b>{store.name}</b><br>"
            f"FEFO volume: {quantity:,.0f} units<br>"
            f"Lane: {lane.warehouse_id} → {lane.store_id}"
        )
        figure.add_trace(
            go.Scattermap(
                lat=[hub.latitude, store.latitude],
                lon=[hub.longitude, store.longitude],
                mode="lines",
                line=dict(color=f"rgba(20, 184, 166, {alpha:.2f})", width=width),
                hovertext=[hover, hover],
                hovertemplate="%{hovertext}<extra></extra>",
                showlegend=False,
                name="",
            )
        )

    # Legend proxy so the teal lane treatment is documented even with zero lanes.
    figure.add_trace(
        go.Scattermap(
            lat=[],
            lon=[],
            mode="lines",
            line=dict(color=ROUTE_COLOR, width=3),
            name=f"Active FEFO lane ({len(lanes)})",
            showlegend=True,
            hoverinfo="skip",
        )
    )

    def _add_hubs(
        rows: list[dict[str, object]], name: str, color: str
    ) -> None:
        """Two-layer hub marker: soft halo underneath a bright core."""

        if rows:
            figure.add_trace(
                go.Scattermap(
                    lat=[row["lat"] for row in rows],
                    lon=[row["lon"] for row in rows],
                    mode="markers",
                    marker=dict(
                        size=32, color=color, symbol="circle", opacity=0.25
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                    name="",
                )
            )
        figure.add_trace(
            go.Scattermap(
                lat=[row["lat"] for row in rows],
                lon=[row["lon"] for row in rows],
                mode="markers+text",
                marker=dict(
                    size=18,
                    color=color,
                    symbol="circle",
                    opacity=0.98,
                ),
                text=[row["short"] for row in rows],
                textposition="top center",
                textfont=dict(size=11, color="#E5E7EB"),
                hovertext=[row["hover"] for row in rows],
                hovertemplate="%{hovertext}<extra></extra>",
                name=name,
                showlegend=True,
            )
        )

    _add_hubs(
        online_rows,
        f"Regional hub · online ({len(online_rows)})",
        HUB_ONLINE_COLOR,
    )
    _add_hubs(
        offline_rows,
        f"Regional hub · outage ({len(offline_rows)})",
        HUB_OFFLINE_COLOR,
    )

    def _store_rows(frame: pd.DataFrame) -> list[dict[str, object]]:
        return [
            {
                "lat": row.lat,
                "lon": row.lon,
                "hover": (
                    f"<b>{row.zone}</b> · {row.store_id}<br>"
                    f"Current stock: {row.current_stock:,.0f} units<br>"
                    f"Incoming FEFO: {row.incoming:,.0f} units<br>"
                    f"Days of cover: {_format_cover(row.days_of_cover)}<br>"
                    f"Stockout-risk SKUs: {int(row.risk_skus)} of {int(row.sku_count)}"
                ),
            }
            for row in frame.itertuples(index=False)
        ]

    healthy_rows = _store_rows(store_view[~store_view["at_risk"]])
    risk_rows = _store_rows(store_view[store_view["at_risk"]])

    for rows, name, color in (
        (healthy_rows, f"Dark store · healthy ({len(healthy_rows)})", STORE_HEALTHY_COLOR),
        (risk_rows, f"Dark store · stockout risk ({len(risk_rows)})", STORE_RISK_COLOR),
    ):
        figure.add_trace(
            go.Scattermap(
                lat=[row["lat"] for row in rows],
                lon=[row["lon"] for row in rows],
                mode="markers",
                marker=dict(size=15, color=color, symbol="circle", opacity=0.95),
                hovertext=[row["hover"] for row in rows],
                hovertemplate="%{hovertext}<extra></extra>",
                name=name,
                showlegend=True,
            )
        )

    figure.update_layout(
        map_style="carto-darkmatter",
        map=dict(
            center=dict(lat=MAP_CENTER["lat"], lon=MAP_CENTER["lon"]),
            zoom=MAP_ZOOM,
        ),
        height=590,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(11,15,25,0)",
        plot_bgcolor="rgba(11,15,25,0)",
        font=dict(color="#E5E7EB", family="Inter, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            x=0.01,
            bgcolor="rgba(11,15,25,0.78)",
            bordercolor="rgba(255,255,255,0.08)",
            borderwidth=1,
            font=dict(color="#CBD5E1", size=11),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="rgba(20,184,166,0.5)",
            font=dict(color="#E5E7EB"),
        ),
        uirevision="belagavi-network",
    )
    return figure


store_view = _store_network_view(store_risk)


# ---------------------------------------------------------------------------
# Module 1 & Module 2 presentation helpers
# ---------------------------------------------------------------------------
RISK_BAND_LABELS: tuple[str, ...] = (
    "Healthy (<0.50)",
    "Watch (0.50–0.85)",
    "AUDIT_HOLD (≥0.85)",
)
RISK_BAND_COLORS = {
    "AUDIT_HOLD (≥0.85)": "#EF4444",
    "Watch (0.50–0.85)": "#F59E0B",
    "Healthy (<0.50)": "#14B8A6",
}


def _active_audit_locks() -> set[str]:
    return {
        str(bin_id)
        for bin_id, locked in st.session_state.get(AUDIT_STATE_KEY, {}).items()
        if locked
    }


def _sync_audit_locks(bin_ids: tuple[str, ...], widget_key: str) -> None:
    """Push a multiselect change into the shared AUDIT_HOLD session state."""

    selected = {
        str(item) for item in st.session_state.get(widget_key, []) or []
    }
    locks = st.session_state.setdefault(AUDIT_STATE_KEY, {})
    for bin_id in bin_ids:
        locks[bin_id] = bin_id in selected


def _apply_live_slotting(frame: pd.DataFrame, store_id: str) -> pd.DataFrame:
    """Overlay simulated put-away writes on a single store's slotting frame."""

    overrides = st.session_state.get(LIVE_SLOTTING_KEY, {}).get(
        str(store_id), {}
    )
    if not overrides:
        return frame

    live = frame.copy()
    for bin_id, values in overrides.items():
        mask = live["bin_id"].astype(str) == str(bin_id)
        if not mask.any():
            continue
        for column, value in values.items():
            if column in live.columns:
                live.loc[mask, column] = value
    return live


def _record_live_putaway(
    store_id: str,
    live_slotting: pd.DataFrame,
    sku_id: str,
    result: dict,
) -> None:
    """Persist a routed put-away as absolute per-bin override values."""

    overrides = st.session_state.setdefault(LIVE_SLOTTING_KEY, {})
    store_overrides = overrides.setdefault(str(store_id), {})

    planned: list[tuple[str, dict[str, object]]] = []
    for bin_key, qty_key in (
        ("primary_bin_id", "primary_qty"),
        ("overflow_bin_id", "overflow_qty"),
    ):
        bin_id = str(result.get(bin_key) or "")
        quantity = int(result.get(qty_key) or 0)
        if not bin_id or quantity <= 0:
            continue
        row = live_slotting[live_slotting["bin_id"].astype(str) == bin_id]
        if row.empty:
            continue
        capacity = max(int(row.iloc[0]["max_unit_capacity"]), 1)
        assigned = int(row.iloc[0]["assigned_qty"]) + quantity
        values: dict[str, object] = {
            "assigned_qty": assigned,
            "fill_rate_pct": min(100.0, 100.0 * assigned / capacity),
        }
        if qty_key == "overflow_qty":
            values["sku_id"] = str(sku_id)
        planned.append((bin_id, values))

    for bin_id, values in planned:
        store_overrides.setdefault(bin_id, {}).update(values)


def _phantom_scatter(frame: pd.DataFrame) -> go.Figure:
    """Days-since-last-pick vs risk score, bubble-scaled by revenue at risk."""

    plot = frame.copy()
    plot["risk_band"] = pd.cut(
        plot["phantom_risk_score"],
        bins=[-0.1, 0.5, AUDIT_RISK_THRESHOLD, 1.1],
        labels=list(RISK_BAND_LABELS),
        right=False,
    ).astype(str)
    plot["product"] = plot["sku_id"].astype(str).map(product_label)
    plot["bubble"] = plot["revenue_at_risk"].clip(lower=0.6)

    figure = px.scatter(
        plot,
        x="days_since_last_pick",
        y="phantom_risk_score",
        size="bubble",
        color="risk_band",
        color_discrete_map=RISK_BAND_COLORS,
        size_max=46,
        custom_data=[
            "bin_id",
            "product",
            "book_stock",
            "zero_sale_prob",
            "inf_count_24h",
            "revenue_at_risk",
            "top_reason",
        ],
        labels={
            "days_since_last_pick": "Days since last pick",
            "phantom_risk_score": "Phantom risk score",
            "risk_band": "Risk band",
        },
    )
    figure.update_traces(
        marker=dict(
            line=dict(width=1.2, color="rgba(8, 12, 20, 0.85)"),
            opacity=0.9,
        ),
        hovertemplate=(
            "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
            "Days since last pick: %{x:.1f}<br>"
            "Risk score: %{y:.3f}<br>"
            "Book stock: %{customdata[2]:,.0f}<br>"
            "Zero-sale prob: %{customdata[3]:.3e}<br>"
            "INF flags (24h): %{customdata[4]:,.0f}<br>"
            "Revenue at risk: ₹%{customdata[5]:,.0f}/day<br>"
            "Top reason: %{customdata[6]}"
            "<extra></extra>"
        ),
    )
    figure.add_hline(
        y=AUDIT_RISK_THRESHOLD,
        line_dash="dash",
        line_color="#EF4444",
        line_width=1.6,
        annotation_text=f"AUDIT_HOLD threshold · {AUDIT_RISK_THRESHOLD:.2f}",
        annotation_position="top left",
        annotation_font=dict(color="#FCA5A5", size=11),
    )
    figure.update_layout(
        height=460,
        legend=dict(title="Risk band"),
        xaxis=dict(range=[0, max(float(plot["days_since_last_pick"].max()) + 0.8, 3.0)]),
        yaxis=dict(range=[-0.05, 1.15]),
    )
    _base_layout(figure, height=460)
    figure.update_layout(
        xaxis=dict(range=[0, max(float(plot["days_since_last_pick"].max()) + 0.8, 3.0)]),
        yaxis=dict(range=[-0.05, 1.15]),
    )
    return figure


def _cycle_count_view(
    store_id: str,
    queue: pd.DataFrame,
    locked_bins: set[str],
) -> pd.DataFrame:
    frame = queue[queue["store_id"].astype(str) == store_id].copy()
    frame = frame.sort_values(
        ["revenue_at_risk", "phantom_risk_score"], ascending=False
    ).reset_index(drop=True)
    return pd.DataFrame(
        {
            "Priority Rank": range(1, len(frame) + 1),
            "Bin ID": frame["bin_id"].astype(str),
            "Product": frame["sku_id"].astype(str).map(product_label),
            "Book Stock": frame["book_stock"].astype(int),
            "Zero-Sale Prob (e^-λt)": frame["zero_sale_prob"].map(
                lambda value: f"{float(value):.2e}"
            ),
            "INF (24h)": frame["inf_count_24h"].astype(int),
            "Risk Score": frame["phantom_risk_score"].astype(float),
            "Revenue at Risk (₹/day)": frame["revenue_at_risk"].astype(float),
            "SHAP Top Reason": frame["top_reason"].astype(str),
            "AUDIT_HOLD": frame["bin_id"].astype(str).isin(locked_bins),
        }
    )


def _putaway_card(result: dict) -> str:
    """Crisp, html result card for the put-away simulator."""

    product = product_label(result["sku_id"])
    primary = result["primary_bin_id"] or "—"
    overflow = result["overflow_bin_id"] or "None required"
    blocked = bool(result["overflow_blocked_flag"])
    flag_class = "warn" if blocked else "ok"
    flag_text = "TRIGGERED" if blocked else "Clear"
    unplaced = int(result["unplaced_qty"])
    overflow_line = (
        f"{result['overflow_qty']:,} / {result['overflow_capacity']:,} units"
        if result["overflow_bin_id"]
        else "—"
    )
    unplaced_row = (
        f'<div class="putaway-stat"><span>Unplaced / dock queue</span>'
        f"<strong>{unplaced:,} units</strong></div>"
        if unplaced > 0
        else ""
    )
    return "".join(
        [
            '<div class="putaway-card">',
            '<div class="putaway-head">',
            '<span class="putaway-title">Put-Away Routed</span>',
            f'<span class="putaway-flag {flag_class}">Overflow {flag_text}</span>',
            "</div>",
            f'<div class="putaway-sub">{product} · {result["sku_id"]} · '
            f'{int(result["incoming_qty"]):,} units inbound</div>',
            '<div class="putaway-grid">',
            '<div class="putaway-stat"><span>Primary bin assigned</span>'
            f"<strong>{primary}</strong></div>",
            '<div class="putaway-stat"><span>Primary quantity</span>'
            f"<strong>{int(result['primary_qty']):,} units</strong></div>",
            '<div class="putaway-stat"><span>Empty overflow bin</span>'
            f"<strong>{overflow}</strong></div>",
            '<div class="putaway-stat"><span>Overflow quantity</span>'
            f"<strong>{overflow_line}</strong></div>",
            '<div class="putaway-stat"><span>Single-SKU purity</span>'
            f"<strong>{'Preserved' if result['single_sku_purity'] else 'Mixed'}</strong></div>",
            unplaced_row,
            "</div>",
            f'<div class="putaway-note">{result["message"]}</div>',
            "</div>",
        ]
    )


# ---------------------------------------------------------------------------
# Page functions & sidebar-navigated multipage app
# ---------------------------------------------------------------------------
def page_belagavi_network() -> None:
    """Belagavi Network — map, hub filter, KPIs, charts and dispatch plan."""

    _page_header(
        "MODULE 00 · MACRO DISTRIBUTION",
        'Belagavi <span class="accent">Network</span>',
        "Dark-map visibility across the Belagavi cluster, the one-click hub "
        "filter, executive KPIs and cost/waste charts, plus the batch-level "
        "FEFO dispatch plan with CSV export.",
        f"{CONTROL_TOWER_NAME} · reference date {reference_date:%d %b %Y} · "
        f"{len(lp_dispatch):,} FEFO shipment rows · "
        f"{len(warehouse_ids)} hubs · {len(store_ids)} MFCs · {len(sku_ids)} SKUs",
    )
    st.subheader("Belagavi Distribution Network")
    st.caption(
        "Glowing cyan circles are the 3 regional hubs (muted red during a "
        "what-if outage). Teal lanes are the active FEFO shipments scaled by "
        "volume; dark-store circles are green when healthy and red when a "
        "material share of the assortment is at stockout risk. Focus a hub "
        "below to isolate its outbound lanes, then hover any marker for "
        "Belagavi zone, stock, inbound FEFO units and Days of Cover."
    )
    if risk_error:
        st.warning(
            "The stockout-risk overlay could not be scored for this scenario, so "
            f"all MFCs are shown as healthy. Reason: {risk_error}"
        )
    hub_options = [
        "All Hubs", *[hub_label(warehouse_id) for warehouse_id in warehouse_ids]
    ]
    hub_focus = st.segmented_control(
        "Focus outbound FEFO lanes by regional hub",
        hub_options,
        default="All Hubs",
        key="map_hub_focus",
        help="All 3 hubs and 10 dark stores stay visible; only the selected "
        "hub's outbound lanes are drawn.",
    )
    hub_focus_id = None
    if hub_focus and hub_focus != "All Hubs":
        hub_focus_id = next(
            (
                warehouse_id
                for warehouse_id in warehouse_ids
                if hub_label(warehouse_id) == hub_focus
            ),
            None,
        )
    st.plotly_chart(
        _build_belagavi_map(
            lp_dispatch,
            store_view,
            tuple(active_overrides["disabled_warehouses"]),
            hub_focus=hub_focus_id,
        ),
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": True},
    )

    st.divider()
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
            yaxis_title="Cost (₹)", xaxis_title="", showlegend=True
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


    st.divider()
    st.subheader("FEFO Dispatch Plan")
    st.caption(
        "Shipments honour batch shelf life, route capacity and store headroom. "
        "Filter the plan, then download it as CSV."
    )

    filter_a, filter_b, filter_c = st.columns(3)
    selected_warehouses = filter_a.multiselect(
        "Regional Hub",
        sorted(lp_dispatch["warehouse_id"].astype(str).unique()),
        format_func=lambda warehouse_id: f"{hub_label(warehouse_id)} · {warehouse_id}",
        placeholder="All regional hubs",
        key="dispatch_warehouse_filter",
    )
    selected_stores = filter_b.multiselect(
        "Dark Store (MFC)",
        sorted(lp_dispatch["store_id"].astype(str).unique()),
        format_func=lambda store_id: f"{zone_label(store_id)} · {store_id}",
        placeholder="All MFCs",
        key="dispatch_store_filter",
    )
    selected_skus = filter_c.multiselect(
        "FMCG Product",
        sorted(lp_dispatch["sku_id"].astype(str).unique()),
        format_func=lambda sku_id: f"{product_label(sku_id)} · {sku_id}",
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

    filtered_display = _enrich_dispatch(filtered_dispatch).reset_index(drop=True)

    summary_a, summary_b, summary_c = st.columns(3)
    summary_a.metric("Shipment Rows", f"{len(filtered_dispatch):,}", border=True)
    summary_b.metric(
        "Shipped Units",
        f"{filtered_dispatch['ship_qty'].sum():,.0f}" if not filtered_dispatch.empty else "0",
        border=True,
    )
    summary_c.metric(
        "Active Hubs",
        f"{filtered_dispatch['warehouse_id'].nunique():,}" if not filtered_dispatch.empty else "0",
        border=True,
    )

    st.markdown("**FEFO shipments by hub, MFC and Indian FMCG product**")
    st.dataframe(
        filtered_display,
        width="stretch",
        hide_index=True,
        column_config={
            "ship_qty": st.column_config.NumberColumn("Ship Qty", format="%.0f"),
            "warehouse_id": st.column_config.TextColumn("Hub ID"),
            "store_id": st.column_config.TextColumn("MFC ID"),
            "sku_id": st.column_config.TextColumn("SKU ID"),
            "Regional Hub": st.column_config.TextColumn("Regional Hub", width="medium"),
            "Dark Store (MFC)": st.column_config.TextColumn(
                "Dark Store (MFC)", width="medium"
            ),
            "Product": st.column_config.TextColumn("Product", width="medium"),
            "Category": st.column_config.TextColumn("Category"),
            "batch_id": st.column_config.TextColumn("Batch (FEFO)"),
        },
    )
    st.download_button(
        "Download dispatch plan (CSV)",
        data=filtered_display.to_csv(index=False).encode("utf-8"),
        file_name="belagavi_fefo_dispatch_plan.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )

    st.divider()
    st.markdown("**Total shipped units by regional hub**")
    by_warehouse = (
        lp_dispatch.groupby("warehouse_id", as_index=False)["ship_qty"]
        .sum()
        .sort_values("ship_qty", ascending=False)
    )
    if by_warehouse.empty:
        st.info("No shipments scheduled in the current scenario.")
    else:
        by_warehouse["Regional Hub"] = by_warehouse["warehouse_id"].astype(str).map(
            hub_label
        )
        warehouse_fig = px.bar(
            by_warehouse,
            x="ship_qty",
            y="Regional Hub",
            orientation="h",
            text_auto=".3s",
            color_discrete_sequence=[LP_COLOR],
        )
        warehouse_fig.update_traces(textposition="outside", cliponaxis=False)
        warehouse_fig.update_layout(
            xaxis_title="Shipped units",
            yaxis_title="",
            showlegend=False,
            yaxis=dict(categoryorder="total ascending"),
        )
        st.plotly_chart(_base_layout(warehouse_fig, height=380), width="stretch")


def page_dark_store_twin() -> None:
    """2.5D Dark Store Twin — rack elevation/3D view + live put-away."""

    _page_header(
        "MODULE 01 · MESO SLOTTING",
        '2.5D <span class="accent">Dark Store Twin</span>',
        "A capacity-aware physical twin of every Belagavi dark-store MFC: "
        "4 racks × 6 tiers × 2 bays, heavy-item floor rules, single-SKU purity, "
        "look-alike separation and overflow-safe put-away.",
        f"{CONTROL_TOWER_NAME} · reference date {reference_date:%d %b %Y} · "
        f"{len(warehouse_ids)} hubs · {len(store_ids)} MFCs · {len(sku_ids)} SKUs",
    )
    st.subheader("Dark Store 3D Slotting & Put-Away")
    st.caption(
        "Every MFC is modelled as 4 racks × 6 tiers × 2 bays = 48 physical "
        "bins. Heavy FMCG stays on the JUMBO_FLOOR and GROUND_PICK tiers, "
        "lightweight Lay's goes to UPPER_REACH, and look-alike pairs (Parle-G, "
        "Maggi, Tata Salt) are never adjacent. Tier 6 is reserved for "
        "TOP_OVERFLOW. Switch between the 2.5D isometric floorplan twin, the "
        "4-rack front elevation and the interactive 3D isometric scene, then "
        "inspect or lock any bin."
    )

    if mfc_data is None:
        st.error(f"Module 1 slotting data could not be loaded: {mfc_error}")
    else:
        selector_col, badge_col = st.columns([3, 1], vertical_alignment="bottom")
        slotting_store = selector_col.selectbox(
            "Dark Store (MFC)",
            store_ids,
            format_func=lambda store_id: f"{zone_label(store_id)} · {store_id}",
            key="slotting_store",
        )
        badge_class = "live" if mfc_data.module1_is_live else "preview"
        badge_col.markdown(
            f'<span class="source-badge {badge_class}">{mfc_data.module1_badge}</span>',
            unsafe_allow_html=True,
        )
        st.caption(mfc_data.module1_detail or mfc_data.detail)

        store_slotting = _apply_live_slotting(
            mfc_data.slotting_plan[
                mfc_data.slotting_plan["store_id"].astype(str) == slotting_store
            ],
            slotting_store,
        )
        store_phantom = mfc_data.phantom_risk[
            mfc_data.phantom_risk["store_id"].astype(str) == str(slotting_store)
        ]
        store_cycle_queue = mfc_data.cycle_count_queue[
            mfc_data.cycle_count_queue["store_id"].astype(str)
            == str(slotting_store)
        ]
        locked_bins = _active_audit_locks()
        putaway_result = st.session_state.get(
            f"putaway_result_{slotting_store}"
        )
        occupied_bins = store_slotting[
            store_slotting["sku_id"].astype(str).str.len() > 0
        ]
        store_locks = locked_bins & set(store_slotting["bin_id"].astype(str))
        high_fill = int((occupied_bins["fill_rate_pct"] >= 85).sum())
        near_expiry = int(
            (occupied_bins["days_to_expiry"].fillna(999) < 5).sum()
        )

        overview_a, overview_b, overview_c, overview_d = st.columns(4)
        overview_a.metric("Physical 3D Bins", f"{len(store_slotting)}", border=True)
        overview_b.metric("Occupied Bins", f"{len(occupied_bins)}", border=True)
        overview_c.metric(
            "High Fill >85%",
            f"{high_fill}",
            help="Bins at or above 85% of their 3D unit capacity.",
            border=True,
        )
        overview_d.metric(
            "AUDIT_HOLD Locks",
            f"{len(store_locks)}",
            help="Locked bins in this MFC. Shared live with the Phantom "
            "Radar page through session state.",
            border=True,
        )
        st.caption(
            f"{near_expiry} occupied bin(s) are under 5 days to expiry. "
            "Bright red bins are locked for audit and cannot receive put-away."
        )

        rack_view = st.segmented_control(
            "Rack Visualization",
            ["2.5D Floorplan Twin", "Rack Elevation View", "3D Isometric View"],
            default="2.5D Floorplan Twin",
            key="rack_view_mode",
        ) or "2.5D Floorplan Twin"

        if rack_view == "2.5D Floorplan Twin":
            components.html(
                render_isometric_twin(
                    slotting_store,
                    zone_label(slotting_store),
                    store_slotting,
                    locked_bins=locked_bins,
                    phantom_risk=store_phantom,
                    cycle_count_queue=store_cycle_queue,
                    product_namer=product_label,
                    last_putaway=putaway_result,
                ),
                height=690,
                scrolling=False,
            )
            st.caption(
                "2.5D isometric floorplan · inbound dock, 4 steel racks × 6 "
                "tiers × 2 bays (48 clickable bins) and packing desk. Use the "
                "layer pills to inspect fill, expiry risk, AUDIT_HOLD, picker "
                "paths and the animated put-away route."
            )
        elif rack_view == "3D Isometric View":
            st.plotly_chart(
                isometric_figure(
                    slotting_store, store_slotting, locked_bins, product_label
                ),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.caption(
                "Drag to orbit the 4-rack scene. Hover any bin for its full 3D "
                "slotting card; bright red cuboids are locked for audit."
            )
        else:
            st.markdown(
                rack_elevation_html(
                    slotting_store, store_slotting, locked_bins, product_label
                ),
                unsafe_allow_html=True,
            )
            st.caption(
                "Physical front elevation · 4 separated racks × 6 tiers × 2 "
                "bays. Teal bars are healthy fill, amber is >85% full, orange "
                "is under 5 days to expiry and bright red is AUDIT_HOLD."
            )

        st.divider()
        st.subheader("Simulate Incoming Put-Away")
        st.caption(
            "Route a real inbound shipment to its single primary bin. If the "
            "shipment exceeds the remaining 3D capacity — or the primary bin is "
            "on AUDIT_HOLD — the overflow goes to an *empty* TOP_OVERFLOW bin. "
            "A bin never holds two SKUs."
        )

        store_dispatch = lp_dispatch[
            lp_dispatch["store_id"].astype(str) == slotting_store
        ]
        incoming_by_sku = (
            store_dispatch.groupby("sku_id")["ship_qty"].sum().sort_values(
                ascending=False
            )
            if not store_dispatch.empty
            else pd.Series(dtype="float64")
        )
        slotted_skus = sorted(
            occupied_bins["sku_id"].astype(str).unique().tolist()
        )
        if incoming_by_sku.empty or not slotted_skus:
            default_sku = slotted_skus[0] if slotted_skus else sku_ids[0]
            default_qty = 24
            default_note = "No FEFO shipment for this MFC; using a 24-unit demo drop."
        else:
            default_sku = str(incoming_by_sku.index[0])
            if default_sku not in slotted_skus:
                default_sku = slotted_skus[0]
            default_qty = max(int(round(float(incoming_by_sku.iloc[0]))), 1)
            default_note = (
                f"Defaulted to the largest FEFO shipment into this MFC: "
                f"**{default_qty:,} units** of **{product_label(default_sku)}**."
            )

        pick_col, qty_col, button_col, reset_col = st.columns(
            [2.2, 0.9, 1.05, 0.85], vertical_alignment="bottom"
        )
        putaway_sku = pick_col.selectbox(
            "Incoming FMCG product",
            slotted_skus,
            index=slotted_skus.index(default_sku),
            format_func=lambda sku_id: f"{product_label(sku_id)} · {sku_id}",
            key=f"putaway_sku_{slotting_store}",
        )
        putaway_qty = qty_col.number_input(
            "Incoming quantity",
            min_value=1,
            max_value=5000,
            value=min(default_qty, 5000),
            step=10,
            key=f"putaway_qty_{slotting_store}",
        )
        route_clicked = button_col.button(
            "Route Put-Away",
            type="primary",
            width="stretch",
            key=f"route_putaway_{slotting_store}",
        )
        reset_clicked = reset_col.button(
            "Reset Rack",
            width="stretch",
            key=f"reset_rack_{slotting_store}",
            help="Clear this MFC's simulated put-away writes and restore the "
            "engine's original slotting.",
        )
        st.caption(default_note)

        if reset_clicked:
            st.session_state.get(LIVE_SLOTTING_KEY, {}).pop(
                str(slotting_store), None
            )
            st.session_state.pop(f"putaway_result_{slotting_store}", None)
            st.rerun()

        if route_clicked:
            result = route_putaway(
                store_slotting,
                slotting_store,
                putaway_sku,
                putaway_qty,
                locked_bins=_active_audit_locks(),
            )
            st.session_state[f"putaway_result_{slotting_store}"] = result
            _record_live_putaway(
                slotting_store, store_slotting, putaway_sku, result
            )
            st.rerun()

        if putaway_result:
            st.markdown(
                _putaway_card(putaway_result), unsafe_allow_html=True
            )

        with st.expander("Inbound put-away queue from the FEFO dispatch plan"):
            instructions = mfc_data.putaway_instructions
            store_instructions = (
                instructions[
                    instructions["store_id"].astype(str) == slotting_store
                ].copy()
                if not instructions.empty
                and "store_id" in instructions.columns
                else pd.DataFrame()
            )
            if store_instructions.empty:
                st.info("No inbound put-away instructions for this MFC.")
            else:
                store_instructions["Product"] = store_instructions[
                    "sku_id"
                ].astype(str).map(product_label)
                display_columns = [
                    column
                    for column in (
                        "Product",
                        "sku_id",
                        "incoming_qty",
                        "primary_bin_id",
                        "primary_qty",
                        "overflow_blocked_flag",
                        "overflow_bin_id",
                        "overflow_qty",
                        "unplaced_qty",
                        "single_sku_purity",
                    )
                    if column in store_instructions.columns
                ]
                st.dataframe(
                    store_instructions[display_columns],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Product": st.column_config.TextColumn(
                            "Product", width="medium"
                        ),
                        "sku_id": st.column_config.TextColumn("SKU ID"),
                        "incoming_qty": st.column_config.NumberColumn(
                            "Incoming", format="%d"
                        ),
                        "primary_qty": st.column_config.NumberColumn(
                            "Primary Qty", format="%d"
                        ),
                        "overflow_qty": st.column_config.NumberColumn(
                            "Overflow Qty", format="%d"
                        ),
                        "unplaced_qty": st.column_config.NumberColumn(
                            "Unplaced", format="%d"
                        ),
                        "overflow_blocked_flag": st.column_config.CheckboxColumn(
                            "Overflow Flag"
                        ),
                        "single_sku_purity": st.column_config.CheckboxColumn(
                            "Single-SKU Purity"
                        ),
                    },
                )


def page_phantom_radar() -> None:
    """Phantom Radar — camera-free phantom detection + AUDIT_HOLD queue."""

    _page_header(
        "MODULE 02 · MICRO PHANTOM INVENTORY",
        'Phantom <span class="accent">Radar</span>',
        "Camera-free ghost-stock detection from Poisson zero-sale survival "
        "and LightGBM + SHAP risk scoring, ranked into a revenue-at-risk audit "
        "queue with closed-loop AUDIT_HOLD bin locks.",
        f"{CONTROL_TOWER_NAME} · reference date {reference_date:%d %b %Y} · "
        f"{len(store_ids)} MFCs · {len(sku_ids)} SKUs · threshold {AUDIT_RISK_THRESHOLD:.2f}",
    )
    st.subheader("Phantom Inventory Radar & Audit Queue")
    st.caption(
        "Ghost stock = book stock with no picks. The Poisson zero-sale "
        "probability is exact (P₀ = e^(−λt)); risk also weighs INF scan flags "
        "and adjacent look-alike swap risk. The queue is ranked by ₹ at risk, "
        "not bin number."
    )

    if mfc_data is None:
        st.error(f"Module 2 phantom data could not be loaded: {mfc_error}")
    else:
        phantom_default = st.session_state.get("slotting_store", store_ids[0])
        phantom_index = (
            store_ids.index(phantom_default)
            if phantom_default in store_ids
            else 0
        )
        selector_col, badge_col = st.columns([3, 1], vertical_alignment="bottom")
        phantom_store = selector_col.selectbox(
            "Dark Store (MFC)",
            store_ids,
            index=phantom_index,
            format_func=lambda store_id: f"{zone_label(store_id)} · {store_id}",
            key="phantom_store",
        )
        badge_class = "live" if mfc_data.module2_is_live else "preview"
        badge_col.markdown(
            f'<span class="source-badge {badge_class}">{mfc_data.module2_badge}</span>',
            unsafe_allow_html=True,
        )
        st.caption(mfc_data.module2_detail or mfc_data.detail)

        store_phantom = mfc_data.phantom_risk[
            mfc_data.phantom_risk["store_id"].astype(str) == phantom_store
        ].copy()
        phantom_slotting = _apply_live_slotting(
            mfc_data.slotting_plan[
                mfc_data.slotting_plan["store_id"].astype(str)
                == str(phantom_store)
            ],
            phantom_store,
        )
        if not phantom_slotting.empty and "sku_id" in phantom_slotting.columns:
            occupied_count = int(
                (
                    phantom_slotting["sku_id"].astype(str).str.len() > 0
                ).sum()
            )
            total_bins = int(len(phantom_slotting))
        else:
            occupied_count = int(len(store_phantom))
            total_bins = 48
        locked_now = _active_audit_locks()
        store_bin_ids = sorted(store_phantom["bin_id"].astype(str).tolist())
        store_locks = locked_now & set(store_bin_ids)
        flagged = store_phantom[
            store_phantom["phantom_risk_score"] >= AUDIT_RISK_THRESHOLD
        ]
        flagged_count = len(flagged)
        revenue_at_risk = float(flagged["revenue_at_risk"].sum())
        benchmark_effort = getattr(
            mfc_data, "audit_effort_reduction_pct", None
        )
        if benchmark_effort is None:
            benchmark_effort = mfc_data.metadata.get(
                "audit_effort_reduction_pct"
            )
        if benchmark_effort is not None:
            effort_reduction = float(benchmark_effort)
            effort_help = (
                "Calibrated LightGBM hold-out audit-effort reduction from "
                "phantom_benchmark.parquet."
            )
            effort_label = "Audit Effort Reduction"
        else:
            effort_reduction = (
                100.0 * (1.0 - flagged_count / occupied_count)
                if occupied_count
                else 0.0
            )
            effort_help = (
                "Share of occupied bins that do not need a manual count "
                "because they fall below the AUDIT_HOLD threshold."
            )
            effort_label = "Audit Effort Reduction"

        kpi_a, kpi_b, kpi_c, kpi_d = st.columns(4)
        kpi_a.metric(
            "Flagged Phantom Bins",
            f"{flagged_count}",
            help=f"Risk score ≥ {AUDIT_RISK_THRESHOLD:.2f} out of "
            f"{occupied_count} occupied bins.",
            border=True,
        )
        kpi_b.metric(
            "Active AUDIT_HOLD Locks",
            f"{len(store_locks)}",
            help="Session-synced locks. Locked bins are blocked from put-away.",
            border=True,
        )
        kpi_c.metric(
            "Daily Revenue at Risk (₹)",
            f"₹{revenue_at_risk:,.0f}",
            help="Σ p̂ · λ · unit price per day across flagged bins.",
            border=True,
        )
        kpi_d.metric(
            effort_label,
            f"{effort_reduction:.1f}%",
            help=effort_help,
            border=True,
        )

        st.divider()
        st.markdown("**Phantom risk vs. days since last pick**")
        st.caption(
            "Bubble size is daily ₹ at risk. The dashed line is the 0.85 "
            "AUDIT_HOLD threshold; anything above it is an immediate count."
        )
        if store_phantom.empty:
            st.info("No occupied bins to score for this MFC.")
        else:
            st.plotly_chart(
                _phantom_scatter(store_phantom),
                width="stretch",
                config={"displayModeBar": False},
            )

        st.divider()
        st.markdown("**Prioritized cycle count queue**")
        st.caption(
            "Sorted descending by revenue at risk. Count top-down to burn down "
            "the largest financial exposure first."
        )
        queue_view = _cycle_count_view(
            phantom_store, mfc_data.cycle_count_queue, locked_now
        )
        st.dataframe(
            queue_view,
            width="stretch",
            hide_index=True,
            column_config={
                "Priority Rank": st.column_config.NumberColumn(
                    "Priority", format="%d", width="small"
                ),
                "Bin ID": st.column_config.TextColumn("Bin ID", width="medium"),
                "Product": st.column_config.TextColumn(
                    "Product", width="medium"
                ),
                "Book Stock": st.column_config.NumberColumn(
                    "Book Stock", format="%d"
                ),
                "Zero-Sale Prob (e^-λt)": st.column_config.TextColumn(
                    "Zero-Sale Prob (e^-λt)"
                ),
                "INF (24h)": st.column_config.NumberColumn(
                    "INF (24h)", format="%d", width="small"
                ),
                "Risk Score": st.column_config.ProgressColumn(
                    "Risk Score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                ),
                "Revenue at Risk (₹/day)": st.column_config.NumberColumn(
                    "Revenue at Risk (₹/day)", format="%.0f"
                ),
                "SHAP Top Reason": st.column_config.TextColumn(
                    "SHAP Top Reason", width="large"
                ),
                "AUDIT_HOLD": st.column_config.CheckboxColumn("AUDIT_HOLD"),
            },
        )

        st.divider()
        st.markdown("**Closed-loop AUDIT_HOLD control**")
        st.caption(
            "Lock or clear any bin. Locked bins turn bright red in the "
            "2.5D Dark Store Twin page and are immediately blocked from "
            "receiving put-away — the two modules share one session state."
        )
        bin_products = dict(
            zip(
                store_phantom["bin_id"].astype(str),
                store_phantom["sku_id"].astype(str).map(product_label),
                strict=True,
            )
        )
        current_locks = [
            bin_id for bin_id in store_bin_ids if bin_id in store_locks
        ]
        lock_widget_key = f"phantom_lock_{phantom_store}"
        st.multiselect(
            "AUDIT_HOLD bins (locked = blocked from put-away)",
            store_bin_ids,
            default=current_locks,
            format_func=lambda bin_id: (
                f"{bin_id} · {bin_products.get(bin_id, 'FMCG')}"
            ),
            key=lock_widget_key,
            on_change=_sync_audit_locks,
            args=(tuple(store_bin_ids), lock_widget_key),
            placeholder="No bins locked for this MFC",
        )
        st.caption(
            f"{len(current_locks)} of {occupied_count} occupied bins "
            f"({total_bins} total) are currently locked in "
            f"**{zone_label(phantom_store)}**."
        )


def page_forecasts_benchmarks() -> None:
    """Forecasts & Benchmarks — risk alerts, forecast explorer, comparison."""

    _page_header(
        "DEMAND INTELLIGENCE · BENCHMARKS",
        'Forecasts &amp; <span class="accent">Benchmarks</span>',
        "Operational risk alerts, a 30-day sales history paired with the "
        "7-day XGBoost scenario forecast, and the full six-KPI FEFO LP vs. "
        "Naive Baseline comparison.",
        f"{CONTROL_TOWER_NAME} · reference date {reference_date:%d %b %Y} · "
        f"{len(warehouse_ids)} hubs · {len(store_ids)} MFCs · {len(sku_ids)} SKUs",
    )
    st.subheader("Risk Alerts")
    scenario_forecasts = scenario["forecasts"]
    if risk_bundle is None:
        st.warning(f"Risk engine could not run: {risk_error}")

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

        st.markdown("**Dark-store stockout alerts**")
        store_col, toggle_col = st.columns([3, 1])
        store_filter = store_col.multiselect(
            "Filter MFCs",
            sorted(store_risk["store_id"].astype(str).unique()),
            format_func=lambda store_id: f"{zone_label(store_id)} · {store_id}",
            placeholder="All MFCs",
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

        store_sorted = store_alert.sort_values("days_of_cover")
        store_display = store_sorted.assign(
            **{
                "Belagavi Zone": store_sorted["store_id"].astype(str).map(zone_label),
                "Store ID": store_sorted["store_id"].astype(str),
                "FMCG Product": store_sorted["sku_id"].astype(str).map(product_label),
                "SKU ID": store_sorted["sku_id"].astype(str),
            }
        )
        store_display = store_display[
            [
                "Belagavi Zone",
                "Store ID",
                "FMCG Product",
                "SKU ID",
                "current_stock",
                "avg_daily_demand",
                "days_of_cover",
                "min_lead_time",
                "stockout_risk",
            ]
        ].reset_index(drop=True)

        st.dataframe(
            store_display,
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
                "min_lead_time": st.column_config.NumberColumn(
                    "Min Lead Time (days)", format="%d"
                ),
                "stockout_risk": st.column_config.CheckboxColumn("Stockout Risk"),
            },
        )

        st.markdown("**Warehouse expiry alerts**")
        expiry_col, expiry_toggle_col = st.columns([3, 1])
        warehouse_filter = expiry_col.multiselect(
            "Filter regional hubs",
            sorted(warehouse_risk["warehouse_id"].astype(str).unique()),
            format_func=lambda warehouse_id: f"{hub_label(warehouse_id)} · {warehouse_id}",
            placeholder="All regional hubs",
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

        expiry_sorted = expiry_alert.sort_values("days_to_expiry")
        expiry_display = expiry_sorted.assign(
            **{
                "Regional Hub": expiry_sorted["warehouse_id"]
                .astype(str)
                .map(hub_label),
                "Hub ID": expiry_sorted["warehouse_id"].astype(str),
                "FMCG Product": expiry_sorted["sku_id"].astype(str).map(
                    product_label
                ),
                "SKU ID": expiry_sorted["sku_id"].astype(str),
            }
        )[
            [
                "Regional Hub",
                "Hub ID",
                "FMCG Product",
                "SKU ID",
                "batch_id",
                "quantity_on_hand",
                "expiry_date",
                "days_to_expiry",
                "expiry_risk",
            ]
        ].reset_index(drop=True)

        st.dataframe(
            expiry_display,
            width="stretch",
            hide_index=True,
            column_config={
                "quantity_on_hand": st.column_config.NumberColumn(
                    "On Hand", format="%.0f"
                ),
                "days_to_expiry": st.column_config.NumberColumn(
                    "Days to Expiry", format="%d"
                ),
                "expiry_date": st.column_config.DateColumn("Expiry Date"),
                "batch_id": st.column_config.TextColumn("Batch (FEFO)"),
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
        "Dark Store (MFC)",
        sorted(scenario_forecasts["store_id"].astype(str).unique()),
        format_func=lambda store_id: f"{zone_label(store_id)} · {store_id}",
        key="forecast_store",
    )
    forecast_sku = forecast_sku_col.selectbox(
        "FMCG Product",
        sorted(scenario_forecasts["sku_id"].astype(str).unique()),
        format_func=lambda sku_id: f"{product_label(sku_id)} · {sku_id}",
        key="forecast_sku",
    )
    st.caption(
        f"Viewing **{zone_label(forecast_store)}** ({forecast_store}) · "
        f"**{product_label(forecast_sku)}** ({forecast_sku})"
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
                    line=dict(color="#94A3B8", width=2),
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


    st.divider()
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
            f"**₹{objective_gap:,.0f}** in total objective cost for this scenario."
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
            f"**₹{abs(objective_gap):,.0f}** higher than the baseline."
        )

    st.download_button(
        "Download scenario comparison (CSV)",
        data=comparison_df.to_csv(index=False).encode("utf-8"),
        file_name="scenario_comparison.csv",
        mime="text/csv",
        icon=":material/download:",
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


def _module_card(
    eyebrow: str,
    title: str,
    copy_html: str,
    tags: tuple[str, ...],
) -> str:
    """Glassmorphism card for one module in the closed-loop architecture."""

    tag_html = "".join(f"<span>{tag}</span>" for tag in tags)
    return "".join(
        [
            '<div class="module-card">',
            f'<div class="module-eyebrow">{eyebrow}</div>',
            f'<div class="module-title">{title}</div>',
            f'<div class="module-copy">{copy_html}</div>',
            f'<div class="module-tags">{tag_html}</div>',
            "</div>",
        ]
    )


def page_system_overview() -> None:
    """Executive landing page — 30-second overview of the control tower."""

    _page_header(
        "CONTROL TOWER · EXECUTIVE OVERVIEW",
        'System <span class="accent">Overview</span>',
        "A closed-loop distribution intelligence engine for the Belagavi "
        "quick-commerce cluster: macro FEFO routing, meso dark-store slotting "
        "and micro phantom-inventory detection working from one shared scenario.",
        f"{CONTROL_TOWER_NAME} · reference date {reference_date:%d %b %Y} · "
        f"scenario {outage_label}",
    )

    objective_saved = float(baseline_kpis["total_objective_cost"]) - float(
        lp_kpis["total_objective_cost"]
    )
    fill_rate = float(lp_kpis["fill_rate_pct"])
    baseline_fill_rate = float(baseline_kpis["fill_rate_pct"])
    expiry_baseline = float(baseline_kpis["total_expiry_waste_units"])
    expiry_lp = float(lp_kpis["total_expiry_waste_units"])
    expiry_reduction_pct = (
        100.0 * (expiry_baseline - expiry_lp) / expiry_baseline
        if expiry_baseline > 0
        else 0.0
    )
    active_audit_locks = len(_active_audit_locks())

    kpi_cols = st.columns(4)
    kpi_cols[0].metric(
        "Cost Saved vs. Naive",
        f"₹{objective_saved:,.0f}",
        help=(
            f"Naive Baseline ₹{float(baseline_kpis['total_objective_cost']):,.0f} "
            f"minus FEFO LP ₹{float(lp_kpis['total_objective_cost']):,.0f} "
            "for the active scenario."
        ),
        border=True,
    )
    kpi_cols[1].metric(
        "Fill Rate %",
        f"{fill_rate:,.1f}%",
        delta=f"{fill_rate - baseline_fill_rate:+.1f} pts vs naive",
        delta_color="normal",
        help=f"Naive Baseline fill rate: {baseline_fill_rate:,.1f}%.",
        border=True,
    )
    kpi_cols[2].metric(
        "Expiry Waste Reduction %",
        f"{expiry_reduction_pct:,.1f}%",
        help=(
            f"FEFO LP expiry waste {expiry_lp:,.0f} units vs Naive "
            f"Baseline {expiry_baseline:,.0f} units."
        ),
        border=True,
    )
    kpi_cols[3].metric(
        "Active Phantom AUDIT_HOLD Locks",
        f"{active_audit_locks:,}",
        help=(
            "Session-synced AUDIT_HOLD bins across all dark stores. Locked "
            "bins stay blocked from put-away across page switches."
        ),
        border=True,
    )

    st.markdown(
        '<div class="section-eyebrow">CLOSED-LOOP ARCHITECTURE</div>',
        unsafe_allow_html=True,
    )
    card_cols = st.columns(3)
    cards = (
        (
            "MODULE 00 · MACRO",
            "FEFO Distribution Engine",
            "XGBoost forecasts 7-day demand, then PuLP Linear Programming "
            "routes expiry-aware batches across Belagavi's 3 hubs to 10 dark "
            "stores with zero expired-in-transit units.",
            ("XGBoost", "PuLP LP", "FEFO"),
        ),
        (
            "MODULE 01 · MESO",
            "3D Capacity-Aware Slotting",
            "4-rack × 6-tier bin geometry with heavy-item floor rules, "
            "single-SKU purity, look-alike separation and overflow-safe "
            "put-away into empty TOP_OVERFLOW bins.",
            ("4 × 6 Geometry", "Purity Rules", "Overflow Safe"),
        ),
        (
            "MODULE 02 · MICRO",
            "Phantom Inventory Radar",
            "Camera-free Poisson zero-sale survival "
            "(<code>P<sub>zero</sub> = e<sup>−λt</sup></code>), LightGBM + "
            "SHAP risk scoring, revenue-at-risk audit queues and closed-loop "
            "<code>AUDIT_HOLD</code> bin locking.",
            ("Poisson Survival", "LightGBM + SHAP", "AUDIT_HOLD"),
        ),
    )
    for column, (eyebrow, title, copy_html, tags) in zip(
        card_cols, cards, strict=True
    ):
        column.markdown(
            _module_card(eyebrow, title, copy_html, tags),
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-eyebrow">HOW TO EXPLORE THIS CONTROL TOWER</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "".join(
            [
                '<div class="explore-strip">',
                '<div class="explore-step">',
                '<span class="explore-index">01</span>',
                "<div>",
                '<div class="explore-title">Belagavi Network</div>',
                '<div class="explore-copy">Dark map with hub filter, '
                "executive KPIs, cost/waste charts and FEFO dispatch plan.</div>",
                "</div>",
                "</div>",
                '<div class="explore-step">',
                '<span class="explore-index">02</span>',
                "<div>",
                '<div class="explore-title">2.5D Dark Store Twin</div>',
                '<div class="explore-copy">2.5D isometric floorplan, rack '
                "elevation and 3D views plus live put-away simulator.</div>",
                "</div>",
                "</div>",
                '<div class="explore-step">',
                '<span class="explore-index">03</span>',
                "<div>",
                '<div class="explore-title">Phantom Radar</div>',
                '<div class="explore-copy">Phantom risk scatter, '
                "revenue-at-risk cycle-count queue and shared AUDIT_HOLD "
                "locks.</div>",
                "</div>",
                "</div>",
                '<div class="explore-step">',
                '<span class="explore-index">04</span>',
                "<div>",
                '<div class="explore-title">Forecasts &amp; Benchmarks</div>',
                '<div class="explore-copy">Risk alerts, 30-day sales vs. '
                "7-day XGBoost forecast and 6-KPI scenario comparison.</div>",
                "</div>",
                "</div>",
                "</div>",
            ]
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Use the What-If Simulator in the top-right header to change demand, "
        "freight or hub availability, then click Run Optimization. Every page "
        "shares the same scenario, live slotting overrides and AUDIT_HOLD locks."
    )


navigation = st.navigation(
    [
        st.Page(
            page_system_overview,
            title="System Overview",
            icon=":material/dashboard:",
            url_path="system-overview",
            default=True,
        ),
        st.Page(
            page_belagavi_network,
            title="Belagavi Network",
            icon=":material/hub:",
            url_path="belagavi-network",
        ),
        st.Page(
            page_dark_store_twin,
            title="2.5D Dark Store Twin",
            icon=":material/warehouse:",
            url_path="dark-store-twin",
        ),
        st.Page(
            page_phantom_radar,
            title="Phantom Radar",
            icon=":material/radar:",
            url_path="phantom-radar",
        ),
        st.Page(
            page_forecasts_benchmarks,
            title="Forecasts & Benchmarks",
            icon=":material/monitoring:",
            url_path="forecasts-benchmarks",
        ),
    ]
)

with st.sidebar:
    st.markdown(
        '<div class="sidebar-cluster-card">'
        '<div class="cluster-eyebrow">BELAGAVI CLUSTER</div>'
        f'<div class="cluster-meta">{len(warehouse_ids)} Hubs · '
        f"{len(store_ids)} MFCs · {len(sku_ids)} SKUs</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="sidebar-scenario-chips">{active_scenario_chips}</div>',
        unsafe_allow_html=True,
    )

navigation.run()
