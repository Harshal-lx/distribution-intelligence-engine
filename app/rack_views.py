"""Rack visualisations for the Dark Store 3D Slotting tab.

Two presentation-only views consume the Module 1 ``slotting_plan`` frame:

* :func:`rack_elevation_html` renders a wide, 4-rack industrial *front
  elevation* (Tier 6 down to Tier 1, Bay 1 / Bay 2 side by side) as crisp HTML
  and CSS so product names stay fully readable.
* :func:`isometric_figure` renders the same 48 bins as an interactive Plotly
  ``Mesh3d`` cuboid scene with a paired ``Scatter3d`` hover layer.

Nothing here touches ``src/`` or the parquet contracts; the module only reads
the display columns already prepared by :mod:`mfc_preview`.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Callable

import pandas as pd
import plotly.graph_objects as go

try:  # Imported both by Streamlit and by ad-hoc scripts.
    from mfc_preview import TIER_CAPACITY, TIER_TYPES
except ImportError:  # pragma: no cover - only hit when run from another cwd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mfc_preview import TIER_CAPACITY, TIER_TYPES


RACKS: tuple[str, ...] = ("R1", "R2", "R3", "R4")
BAYS: tuple[int, ...] = (1, 2)
TIERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
TIER_ORDER: tuple[int, ...] = (6, 5, 4, 3, 2, 1)

#: Distance of each rack from the receiving dock, shown in the rack header.
RACK_DISTANCE: dict[str, str] = {
    "R1": "2m",
    "R2": "5m",
    "R3": "8m",
    "R4": "11m",
}

#: Canonical status keys shared by both views.
STATUS_ORDER: tuple[str, ...] = (
    "empty",
    "healthy",
    "high_fill",
    "near_expiry",
    "locked",
)

#: Label, colour and mesh opacity for each status.
STATUS_META: dict[str, dict[str, object]] = {
    "empty": {"label": "Empty", "color": "#1E293B", "opacity": 0.18},
    "healthy": {"label": "Healthy Fill", "color": "#14B8A6", "opacity": 0.78},
    "high_fill": {"label": "High Fill >85%", "color": "#F59E0B", "opacity": 0.82},
    "near_expiry": {"label": "Near-Expiry <5d", "color": "#F97316", "opacity": 0.88},
    "locked": {"label": "AUDIT_HOLD Locked", "color": "#EF4444", "opacity": 0.95},
}

HOVER_TEMPLATE = (
    "<b>%{customdata[0]}</b><br>"
    "Bin type: %{customdata[1]}<br>"
    "Product: %{customdata[2]}<br>"
    "Assigned / Capacity: %{customdata[3]}<br>"
    "Fill: %{customdata[4]}<br>"
    "Days to expiry: %{customdata[5]}<br>"
    "Confusion score: %{customdata[6]}<br>"
    "AUDIT_HOLD: %{customdata[7]}"
    "<extra></extra>"
)

# 3D cuboid layout — a rack is wide along X, DEEP along Y and tall along Z.
RACK_WIDTH = 1.5
AISLE_GAP = 0.9
RACK_PITCH = RACK_WIDTH + AISLE_GAP
BAY_WIDTH = 0.62
BAY_GAP = 0.12
TIER_HEIGHT = 0.72
TIER_GAP = 0.10

# 12 triangles over the 8 cuboid vertices.
CUBOID_I: tuple[int, ...] = (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
CUBOID_J: tuple[int, ...] = (1, 2, 2, 3, 3, 0, 0, 1, 5, 6, 6, 7)
CUBOID_K: tuple[int, ...] = (2, 3, 3, 0, 0, 1, 1, 2, 6, 7, 7, 4)

ProductNamer = Callable[[str], str]


# ---------------------------------------------------------------------------
# Bin records
# ---------------------------------------------------------------------------
def bin_status(
    assigned: int,
    fill_rate: float,
    days_to_expiry: float | None,
    locked: bool,
) -> str:
    """Return one of :data:`STATUS_ORDER` for a single bin.

    AUDIT_HOLD outranks every other badge because it blocks put-away outright;
    an empty bin has no product, fill or expiry story to tell.
    """

    if locked:
        return "locked"
    if assigned <= 0:
        return "empty"
    if days_to_expiry is not None and days_to_expiry < 5:
        return "near_expiry"
    if fill_rate >= 85:
        return "high_fill"
    return "healthy"


def _as_float(value: object, default: float = 0.0) -> float:
    if value is None or pd.isna(value):
        return default
    return float(value)  # type: ignore[arg-type]


def _as_int(value: object, default: int = 0) -> int:
    if value is None or pd.isna(value):
        return default
    return int(value)  # type: ignore[arg-type]


def _as_days(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)  # type: ignore[arg-type]


def _collect_bins(
    store_id: str,
    slotting: pd.DataFrame,
    locked_bins: set[str],
    product_namer: ProductNamer,
) -> dict[tuple[str, int, int], dict[str, object]]:
    """Normalise the slotting frame into one record per physical bin."""

    frame = slotting[slotting["store_id"].astype(str) == str(store_id)]
    lookup = {
        (str(row.rack_id), int(row.tier), int(row.bay)): row
        for row in frame.itertuples(index=False)
    }

    bins: dict[tuple[str, int, int], dict[str, object]] = {}
    for rack in RACKS:
        for tier in TIERS:
            for bay in BAYS:
                row = lookup.get((rack, tier, bay))
                bin_id = (
                    str(getattr(row, "bin_id", ""))
                    if row is not None
                    else f"{store_id}-{rack}-T{tier}-B{bay}"
                )
                assigned = (
                    _as_int(getattr(row, "assigned_qty", 0)) if row else 0
                )
                capacity = (
                    _as_int(
                        getattr(row, "max_unit_capacity", 0),
                        default=int(TIER_CAPACITY[tier]),
                    )
                    if row
                    else int(TIER_CAPACITY[tier])
                )
                if capacity <= 0:
                    capacity = int(TIER_CAPACITY[tier])
                fill_rate = (
                    _as_float(getattr(row, "fill_rate_pct", 0.0)) if row else 0.0
                )
                days_to_expiry = (
                    _as_days(getattr(row, "days_to_expiry", None)) if row else None
                )
                confusion = (
                    _as_float(getattr(row, "neighbor_confusion_score", 0.0))
                    if row
                    else 0.0
                )
                sku_id = str(getattr(row, "sku_id", "") or "") if row else ""
                bin_type = (
                    str(getattr(row, "bin_type", "") or TIER_TYPES[tier])
                    if row
                    else TIER_TYPES[tier]
                )
                occupied = assigned > 0 and bool(sku_id)
                locked = bin_id in locked_bins
                status = bin_status(assigned, fill_rate, days_to_expiry, locked)
                product = product_namer(sku_id) if occupied else ""

                bins[(rack, tier, bay)] = {
                    "bin_id": bin_id,
                    "bin_type": bin_type,
                    "rack": rack,
                    "tier": tier,
                    "bay": bay,
                    "assigned": assigned,
                    "capacity": capacity,
                    "fill_rate": max(0.0, min(fill_rate, 100.0)),
                    "days_to_expiry": days_to_expiry,
                    "confusion": confusion,
                    "product": product,
                    "occupied": occupied,
                    "locked": locked,
                    "status": status,
                }
    return bins


# ---------------------------------------------------------------------------
# View A — 4-rack HTML/CSS front elevation
# ---------------------------------------------------------------------------
def _pill(status: str, days_to_expiry: float | None) -> tuple[str, str]:
    """Return the pill text and CSS modifier for a bin status."""

    if status == "locked":
        return "🔒 AUDIT HOLD", "audit"
    if status == "empty":
        return "EMPTY", "empty"
    if status == "near_expiry" and days_to_expiry is not None:
        return f"⏳ {int(days_to_expiry)}d", "near"
    return "OK", "ok"


def _bar_class(status: str) -> str:
    if status == "locked":
        return "audit"
    if status == "near_expiry":
        return "near"
    if status == "high_fill":
        return "high"
    return ""


def _bin_cell(record: dict[str, object]) -> str:
    """Build one compact industrial slot card (no indentation: raw HTML)."""

    status = str(record["status"])
    assigned = int(record["assigned"])
    capacity = int(record["capacity"])
    fill_rate = float(record["fill_rate"])
    days_to_expiry = record["days_to_expiry"]

    pill_text, pill_class = _pill(status, days_to_expiry)  # type: ignore[arg-type]
    bar_class = _bar_class(status)
    bin_code = f"{record['rack']}-T{int(record['tier'])}-B{int(record['bay'])}"
    occupied = bool(record["occupied"])
    product = (
        html.escape(str(record["product"]))
        if occupied
        else "— Available Slot —"
    )
    bar_style = f' style="width:{fill_rate:.1f}%"' if fill_rate > 0 else ""

    return (
        f'<div class="rack-bin {status}">'
        '<div class="rack-bin-top">'
        f'<span class="rack-bin-code">{bin_code}</span>'
        f'<span class="rack-pill {pill_class}">{pill_text}</span>'
        "</div>"
        f'<div class="rack-bin-product">{product}</div>'
        f'<div class="rack-meter"><span class="rack-meter-fill {bar_class}"'
        f"{bar_style}></span></div>"
        f'<div class="rack-bin-meta">{assigned:,} / {capacity:,} '
        f"({fill_rate:.0f}%)</div>"
        "</div>"
    )


def rack_elevation_html(
    store_id: str,
    slotting: pd.DataFrame,
    locked_bins: set[str] | None,
    product_namer: ProductNamer,
) -> str:
    """Render the 4-rack × 6-tier × 2-bay front elevation as HTML."""

    bins = _collect_bins(
        store_id, slotting, set(locked_bins or ()), product_namer
    )

    parts: list[str] = ['<div class="rack-elevation">']
    for rack in RACKS:
        parts.append('<div class="rack-frame">')
        parts.append(
            '<div class="rack-head">'
            f'<span class="rack-name">Rack {rack}</span>'
            f'<span class="rack-dist">· {RACK_DISTANCE[rack]}</span>'
            "</div>"
        )
        parts.append('<div class="rack-body">')

        for tier in TIER_ORDER:
            parts.append('<div class="rack-tier">')
            parts.append(
                '<div class="rack-tier-head">'
                f'<span class="rack-tier-code">T{tier}</span>'
                f'<span class="rack-tier-type">{TIER_TYPES[tier]}</span>'
                "</div>"
            )
            parts.append('<div class="rack-bays">')
            for bay in BAYS:
                parts.append(_bin_cell(bins[(rack, tier, bay)]))
            parts.append("</div></div>")

        parts.append("</div></div>")
    parts.append("</div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# View B — interactive Plotly 3D isometric scene
# ---------------------------------------------------------------------------
def _cuboid(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> tuple[list[tuple[float, float, float]], tuple[tuple[int, ...], ...]]:
    """Return the 8 vertices and 12 outward-wound triangles of one cuboid."""

    vertices = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    return vertices, (CUBOID_I, CUBOID_J, CUBOID_K)


def isometric_figure(
    store_id: str,
    slotting: pd.DataFrame,
    locked_bins: set[str] | None,
    product_namer: ProductNamer,
) -> go.Figure:
    """Build the 4-rack × 2-bay × 6-tier interactive 3D dark-store scene."""

    bins = _collect_bins(
        store_id, slotting, set(locked_bins or ()), product_namer
    )

    meshes = {
        status: {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}
        for status in STATUS_ORDER
    }
    hovers: dict[str, dict[str, list[object]]] = {
        status: {"x": [], "y": [], "z": [], "custom": []}
        for status in STATUS_ORDER
    }
    rack_index = {rack: index for index, rack in enumerate(RACKS)}

    for (rack, tier, bay), record in bins.items():
        status = str(record["status"])
        x0 = rack_index[rack] * RACK_PITCH
        y0 = (bay - 1) * (BAY_WIDTH + BAY_GAP)
        z0 = (tier - 1) * (TIER_HEIGHT + TIER_GAP)
        x1, y1, z1 = x0 + RACK_WIDTH, y0 + BAY_WIDTH, z0 + TIER_HEIGHT

        vertices, (tri_i, tri_j, tri_k) = _cuboid(x0, x1, y0, y1, z0, z1)
        group = meshes[status]
        offset = len(group["x"])
        group["x"].extend(vertex[0] for vertex in vertices)
        group["y"].extend(vertex[1] for vertex in vertices)
        group["z"].extend(vertex[2] for vertex in vertices)
        group["i"].extend(index + offset for index in tri_i)
        group["j"].extend(index + offset for index in tri_j)
        group["k"].extend(index + offset for index in tri_k)

        if not record["occupied"] and not record["locked"]:
            continue

        days_to_expiry = record["days_to_expiry"]
        hover_group = hovers[status]
        # Anchor the pick target just in front of the visible (-Y) face so the
        # hover marker is never hidden behind the enclosing Mesh3d surface.
        hover_group["x"].append((x0 + x1) / 2)
        hover_group["y"].append(y0 - 0.02)
        hover_group["z"].append((z0 + z1) / 2)
        hover_group["custom"].append(
            (
                record["bin_id"],
                record["bin_type"],
                record["product"] or "— Available Slot —",
                f"{int(record['assigned']):,} / {int(record['capacity']):,}",
                f"{float(record['fill_rate']):.1f}%",
                (
                    f"{int(days_to_expiry)} d"
                    if days_to_expiry is not None
                    else "—"
                ),
                f"{float(record['confusion']):.2f}",
                "LOCKED · blocked" if record["locked"] else "Clear",
            )
        )

    figure = go.Figure()

    for status in STATUS_ORDER:
        meta = STATUS_META[status]
        group = meshes[status]
        figure.add_trace(
            go.Mesh3d(
                x=group["x"],
                y=group["y"],
                z=group["z"],
                i=group["i"],
                j=group["j"],
                k=group["k"],
                color=meta["color"],
                opacity=meta["opacity"],
                flatshading=True,
                name=str(meta["label"]),
                legendgroup=status,
                showlegend=True,
                hoverinfo="skip",
                lighting=dict(
                    ambient=0.72,
                    diffuse=0.38,
                    specular=0.08,
                    roughness=0.92,
                    fresnel=0.05,
                ),
            )
        )

        hover_group = hovers[status]
        if not hover_group["x"]:
            continue
        figure.add_trace(
            go.Scatter3d(
                x=hover_group["x"],
                y=hover_group["y"],
                z=hover_group["z"],
                mode="markers",
                marker=dict(
                    size=3.4,
                    color=meta["color"],
                    opacity=0.95,
                    line=dict(width=0),
                ),
                name=str(meta["label"]),
                legendgroup=status,
                showlegend=False,
                customdata=hover_group["custom"],
                hovertemplate=HOVER_TEMPLATE,
            )
        )

    # Floor labels keep the 4 racks legible without axis chrome.
    figure.add_trace(
        go.Scatter3d(
            x=[rack_index[rack] * RACK_PITCH + RACK_WIDTH / 2 for rack in RACKS],
            y=[-0.55 for _ in RACKS],
            z=[0.0 for _ in RACKS],
            mode="text",
            text=[f"Rack {rack} · {RACK_DISTANCE[rack]}" for rack in RACKS],
            textposition="middle center",
            textfont=dict(size=11, color="#94A3B8"),
            hoverinfo="skip",
            showlegend=False,
            name="Rack labels",
        )
    )

    axis_style = dict(
        visible=False,
        showgrid=False,
        zeroline=False,
        showline=False,
        showticklabels=False,
        showbackground=False,
        title="",
    )
    figure.update_layout(
        height=640,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(11,15,25,0)",
        plot_bgcolor="rgba(11,15,25,0)",
        font=dict(color="#E5E7EB", family="Inter, sans-serif"),
        scene=dict(
            bgcolor="rgba(11,15,25,0)",
            camera=dict(
                eye=dict(x=1.6, y=-1.8, z=1.1),
                center=dict(x=0, y=0, z=0),
            ),
            xaxis=dict(axis_style),
            yaxis=dict(axis_style),
            zaxis=dict(axis_style),
            aspectmode="manual",
            aspectratio=dict(x=2.0, y=0.85, z=1.15),
            dragmode="orbit",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.0,
            x=0.0,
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
    )
    return figure
