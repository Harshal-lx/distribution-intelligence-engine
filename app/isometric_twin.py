"""Self-contained 2.5D isometric dark-store twin component.

The module builds one standalone HTML document (inline CSS, SVG and vanilla JS)
that Streamlit renders with ``st.components.v1.html(..., height=690,
scrolling=False)``. It has no CDN, font, image or JavaScript dependencies:
everything is generated from the enriched 48-bin slotting slice and drawn in
the dark-slate + teal Operations Control Tower palette.

Presentation-only helper: it reads the Module 1 slotting frame and optional
Module 2 phantom / cycle-count rows, and never writes to ``src/`` or mutates
the data contracts.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd

try:  # Imported both inside Streamlit and from ad-hoc scripts.
    from mfc_preview import TIER_CAPACITY, TIER_TYPES
except ImportError:  # pragma: no cover - only hit when run from another cwd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mfc_preview import TIER_CAPACITY, TIER_TYPES


RACKS: tuple[str, ...] = ("R1", "R2", "R3", "R4")
BAYS: tuple[int, ...] = (1, 2)
TIERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
RACK_DISTANCE: dict[str, str] = {
    "R1": "2m",
    "R2": "5m",
    "R3": "8m",
    "R4": "11m",
}

#: Isometric viewport and projection tuning (UI geometry only).
VIEW_W = 790.0
VIEW_H = 580.0
SCALE = 88.0
Z_SCALE = 0.72
ORIGIN_X = 220.0
ORIGIN_Y = 220.0

RACK_PITCH = 1.42
RACK_WIDTH = 0.88
BAY_WIDTH = 0.40
BAY_GAP = 0.08
RACK_DEPTH = 0.56
RACK_Y0 = 0.18
RACK_Z0 = 0.10
TIER_PITCH = 0.46
BIN_HEIGHT = 0.42


# ---------------------------------------------------------------------------
# Brand styling map for the 15-item Belagavi FMCG catalogue
# ---------------------------------------------------------------------------
BRAND_STYLES: tuple[dict[str, str], ...] = (
    {
        "key": "parle-g",
        "shape": "pouch",
        "primary": "#F4C430",
        "accent": "#D62828",
        "text": "#7F1D1D",
        "band": "#D62828",
        "mark": "PARLE",
    },
    {
        "key": "maggi",
        "shape": "pouch",
        "primary": "#FFD21F",
        "accent": "#E02020",
        "text": "#7F1D1D",
        "band": "#E02020",
        "mark": "MAGGI",
    },
    {
        "key": "tata salt lite",
        "shape": "pouch",
        "primary": "#F8FAFC",
        "accent": "#06B6D4",
        "text": "#0E7490",
        "band": "#06B6D4",
        "mark": "TATA",
    },
    {
        "key": "tata salt",
        "shape": "pouch",
        "primary": "#F8FAFC",
        "accent": "#1D4ED8",
        "text": "#1E3A8A",
        "band": "#1D4ED8",
        "mark": "TATA",
    },
    {
        "key": "amul gold",
        "shape": "carton",
        "primary": "#E3B341",
        "accent": "#B91C1C",
        "text": "#7F1D1D",
        "band": "#B91C1C",
        "mark": "AMUL",
    },
    {
        "key": "amul taaza",
        "shape": "carton",
        "primary": "#2563EB",
        "accent": "#F8FAFC",
        "text": "#FFFFFF",
        "band": "#F8FAFC",
        "mark": "AMUL",
    },
    {
        "key": "lay's magic masala",
        "shape": "pouch",
        "primary": "#16A34A",
        "accent": "#FACC15",
        "text": "#FEF9C3",
        "band": "#FACC15",
        "mark": "LAYS",
    },
    {
        "key": "lay's classic",
        "shape": "pouch",
        "primary": "#FACC15",
        "accent": "#1D4ED8",
        "text": "#713F12",
        "band": "#1D4ED8",
        "mark": "LAYS",
    },
    {
        "key": "aashirvaad",
        "shape": "sack",
        "primary": "#E8D5A9",
        "accent": "#EA580C",
        "text": "#431407",
        "band": "#EA580C",
        "mark": "ATTA",
    },
    {
        "key": "fortune",
        "shape": "bottle",
        "primary": "#D97706",
        "accent": "#FDE68A",
        "text": "#451A03",
        "band": "#92400E",
        "mark": "OIL",
    },
    {
        "key": "brooke bond",
        "shape": "carton",
        "primary": "#B91C1C",
        "accent": "#FCA5A5",
        "text": "#FFFFFF",
        "band": "#FCA5A5",
        "mark": "RED",
    },
    {
        "key": "surf excel",
        "shape": "carton",
        "primary": "#1E3A8A",
        "accent": "#38BDF8",
        "text": "#FFFFFF",
        "band": "#38BDF8",
        "mark": "SURF",
    },
    {
        "key": "colgate",
        "shape": "carton",
        "primary": "#DC2626",
        "accent": "#F8FAFC",
        "text": "#FFFFFF",
        "band": "#F8FAFC",
        "mark": "COLG",
    },
)


def _safe_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return default
    except (TypeError, ValueError):
        pass
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number


def _safe_int(value: object, default: int = 0) -> int:
    return int(round(_safe_float(value, float(default))))


def _safe_days(value: object) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return None
    except (TypeError, ValueError):
        pass
    number = _safe_float(value, float("nan"))
    if number != number:
        return None
    return number


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int,)):
        return int(value)
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)


def _brand_style(product_name: str, sku_id: str) -> dict[str, str]:
    lowered = f"{product_name} {sku_id}".lower()
    for style in BRAND_STYLES:
        if style["key"] in lowered:
            return dict(style)
    code = (str(sku_id) or "SKU").upper()
    return {
        "key": "generic",
        "shape": "carton",
        "primary": "#334155",
        "accent": "#64748B",
        "text": "#E2E8F0",
        "band": "#64748B",
        "mark": code,
    }


# ---------------------------------------------------------------------------
# Isometric projection helpers
# ---------------------------------------------------------------------------
def _project(x: float, y: float, z: float) -> tuple[float, float]:
    sx = ORIGIN_X + (x - y) * 0.8660254 * SCALE
    sy = ORIGIN_Y + ((x + y) * 0.5 - z * Z_SCALE) * SCALE
    return sx, sy


def _polygon(points: Iterable[tuple[float, float]], css_class: str = "", extra: str = "") -> str:
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    class_attr = f' class="{css_class}"' if css_class else ""
    return f'<polygon points="{coords}"{class_attr}{extra}/>'


def _rack_x0(rack: str) -> float:
    return RACKS.index(rack) * RACK_PITCH


def _bay_x0(rack: str, bay: int) -> float:
    return _rack_x0(rack) + (bay - 1) * (BAY_WIDTH + BAY_GAP)


def _tier_z0(tier: int) -> float:
    return RACK_Z0 + (tier - 1) * TIER_PITCH


def _bin_geometry(rack: str, tier: int, bay: int) -> tuple[float, float, float, float, float, float]:
    x0 = _bay_x0(rack, bay)
    x1 = x0 + BAY_WIDTH
    y0 = RACK_Y0
    y1 = RACK_Y0 + RACK_DEPTH
    z0 = _tier_z0(tier)
    z1 = z0 + BIN_HEIGHT
    return x0, x1, y0, y1, z0, z1


def _pack_svg(style: Mapping[str, str], x: float, y: float, w: float, h: float) -> str:
    """Draw a miniature FMCG pack silhouette in local face coordinates."""

    shape = style.get("shape", "carton")
    primary = style.get("primary", "#334155")
    accent = style.get("accent", "#64748B")
    band = style.get("band", accent)
    text_color = style.get("text", "#E2E8F0")
    mark = html.escape(str(style.get("mark", "SKU"))[:7])
    font_size = min(0.060, 0.155 / max(0.62 * max(len(mark), 1), 1.0))
    parts: list[str] = []

    if shape == "pouch":
        parts.append(
            f'<path d="M {x + 0.016:.3f} {y + 0.055*h:.3f} '
            f'L {x + 0.84*w:.3f} {y + 0.055*h:.3f} '
            f'L {x + 0.98*w:.3f} {y + 0.96*h:.3f} '
            f'L {x + 0.02*w:.3f} {y + 0.96*h:.3f} Z" '
            f'fill="{primary}" stroke="{accent}" stroke-width="0.012" stroke-linejoin="round"/>'
        )
        parts.append(
            f'<rect x="{x + 0.08*w:.3f}" y="{y + 0.008*h:.3f}" '
            f'width="{0.84*w:.3f}" height="{0.065*h:.3f}" rx="0.008" '
            f'fill="{accent}" opacity="0.96"/>'
        )
        parts.append(
            f'<path d="M {x + 0.015:.3f} {y + 0.80*h:.3f} '
            f'L {x + 0.985:.3f} {y + 0.80*h:.3f} '
            f'L {x + 0.985:.3f} {y + 0.96*h:.3f} '
            f'L {x + 0.015:.3f} {y + 0.96*h:.3f} Z" '
            f'fill="{band}" opacity="0.9"/>'
        )
        text_y = y + 0.54 * h
    elif shape == "sack":
        parts.append(
            f'<path d="M {x + 0.10*w:.3f} {y + 0.13*h:.3f} '
            f'Q {x + 0.50*w:.3f} {y + 0.05*h:.3f} {x + 0.90*w:.3f} {y + 0.13*h:.3f} '
            f'L {x + 0.99*w:.3f} {y + 0.95*h:.3f} '
            f'L {x + 0.01*w:.3f} {y + 0.95*h:.3f} Z" '
            f'fill="{primary}" stroke="#92400E" stroke-width="0.012" stroke-linejoin="round"/>'
        )
        parts.append(
            f'<path d="M {x + 0.22*w:.3f} {y + 0.13*h:.3f} '
            f'Q {x + 0.50*w:.3f} {y:.3f} {x + 0.78*w:.3f} {y + 0.13*h:.3f}" '
            f'fill="none" stroke="{accent}" stroke-width="0.022" stroke-linecap="round"/>'
        )
        parts.append(
            f'<rect x="{x + 0.01*w:.3f}" y="{y + 0.67*h:.3f}" '
            f'width="{0.98*w:.3f}" height="{0.18*h:.3f}" fill="{band}" opacity="0.88"/>'
        )
        text_y = y + 0.46 * h
    elif shape == "bottle":
        parts.append(
            f'<rect x="{x + 0.36*w:.3f}" y="{y:.3f}" '
            f'width="{0.28*w:.3f}" height="{0.14*h:.3f}" rx="0.012" fill="{accent}"/>'
        )
        parts.append(
            f'<rect x="{x + 0.41*w:.3f}" y="{y + 0.12*h:.3f}" '
            f'width="{0.18*w:.3f}" height="{0.12*h:.3f}" fill="{primary}" opacity="0.92"/>'
        )
        parts.append(
            f'<rect x="{x + 0.10*w:.3f}" y="{y + 0.22*h:.3f}" '
            f'width="{0.80*w:.3f}" height="{0.74*h:.3f}" rx="{0.14*w:.3f}" '
            f'fill="{primary}" stroke="{band}" stroke-width="0.012"/>'
        )
        parts.append(
            f'<rect x="{x + 0.10*w:.3f}" y="{y + 0.56*h:.3f}" '
            f'width="{0.80*w:.3f}" height="{0.22*h:.3f}" fill="{band}" opacity="0.82"/>'
        )
        text_y = y + 0.43 * h
    else:  # carton (also used by the neutral unmapped fallback)
        parts.append(
            f'<path d="M {x + 0.08*w:.3f} {y + 0.04*h:.3f} '
            f'L {x + 0.92*w:.3f} {y + 0.04*h:.3f} '
            f'L {x + w:.3f} {y + 0.17*h:.3f} '
            f'L {x:.3f} {y + 0.17*h:.3f} Z" '
            f'fill="{accent}" stroke="{band}" stroke-width="0.01"/>'
        )
        parts.append(
            f'<rect x="{x:.3f}" y="{y + 0.15*h:.3f}" '
            f'width="{w:.3f}" height="{0.81*h:.3f}" rx="0.012" '
            f'fill="{primary}" stroke="{band}" stroke-width="0.012"/>'
        )
        parts.append(
            f'<rect x="{x:.3f}" y="{y + 0.58*h:.3f}" '
            f'width="{w:.3f}" height="{0.22*h:.3f}" fill="{band}" opacity="0.86"/>'
        )
        text_y = y + 0.45 * h

    parts.append(
        f'<text x="{x + 0.5*w:.3f}" y="{text_y:.3f}" '
        f'text-anchor="middle" dominant-baseline="middle" '
        f'font-family="Inter, Segoe UI, Arial, sans-serif" '
        f'font-size="{font_size:.3f}" font-weight="800" '
        f'letter-spacing="0.004" fill="{text_color}">{mark}</text>'
    )
    return "".join(parts)


# ---------------------------------------------------------------------------
# Enriching the 48-bin payload
# ---------------------------------------------------------------------------
def _phantom_lookup(frame: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return {}
    lookup: dict[str, dict[str, Any]] = {}
    for row in frame.to_dict("records"):
        bin_id = str(row.get("bin_id", "") or "")
        if not bin_id:
            continue
        record = {
            "zero_sale_prob": _safe_float(row.get("zero_sale_prob"), 0.0),
            "inf_count_24h": _safe_int(row.get("inf_count_24h"), 0),
            "risk_score": _safe_float(
                row.get("phantom_risk_score", row.get("risk_score")), 0.0
            ),
            "revenue_at_risk": _safe_float(row.get("revenue_at_risk"), 0.0),
            "top_reason": str(row.get("top_reason", "") or ""),
            "days_since_last_pick": _safe_float(
                row.get("days_since_last_pick"), 0.0
            ),
            "book_stock": _safe_int(row.get("book_stock"), 0),
            "flag_audit_hold": bool(row.get("flag_audit_hold", False)),
            "priority_rank": _safe_int(row.get("priority_rank"), 0),
            "source": "phantom_risk",
        }
        previous = lookup.get(bin_id)
        if previous is None or record["risk_score"] >= previous["risk_score"]:
            lookup[bin_id] = record
    return lookup


def _merge_phantom_lookup(
    risk: dict[str, dict[str, Any]],
    queue: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {key: dict(value) for key, value in risk.items()}
    for bin_id, record in queue.items():
        if bin_id not in merged:
            item = dict(record)
            item["source"] = "cycle_count_queue"
            merged[bin_id] = item
        elif not merged[bin_id].get("top_reason"):
            merged[bin_id]["top_reason"] = record.get("top_reason", "")
    return merged


def _slotting_lookup(
    store_id: str, slotting: pd.DataFrame | None
) -> dict[tuple[str, int, int], Mapping[str, Any]]:
    if slotting is None or not isinstance(slotting, pd.DataFrame) or slotting.empty:
        return {}
    frame = slotting
    if "store_id" in frame.columns:
        filtered = frame[frame["store_id"].astype(str) == str(store_id)]
        if not filtered.empty:
            frame = filtered
    lookup: dict[tuple[str, int, int], Mapping[str, Any]] = {}
    for row in frame.to_dict("records"):
        rack = str(row.get("rack_id", row.get("rack", "")) or "")
        if not rack:
            bin_id = str(row.get("bin_id", "") or "")
            pieces = bin_id.split("-")
            for piece in pieces:
                if piece.upper().startswith("R") and piece[1:].isdigit():
                    rack = piece.upper()
                    break
        try:
            tier = int(row.get("tier"))
            bay = int(row.get("bay"))
        except (TypeError, ValueError):
            continue
        if rack:
            lookup[(rack, tier, bay)] = row
    return lookup


def _status_for(
    assigned: int,
    fill_rate: float,
    days_to_expiry: float | None,
    locked: bool,
) -> str:
    if locked:
        return "locked"
    if assigned <= 0:
        return "empty"
    if days_to_expiry is not None and days_to_expiry < 5:
        return "near_expiry"
    if fill_rate > 85:
        return "high_fill"
    return "healthy"


def _build_bin_records(
    store_id: str,
    slotting: pd.DataFrame | None,
    locked_bins: Iterable[str] | None,
    phantom_risk: pd.DataFrame | None,
    cycle_count_queue: pd.DataFrame | None,
    product_namer: Callable[[str], str] | None,
    putaway: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    locked_set = {str(item) for item in (locked_bins or ())}
    slot_lookup = _slotting_lookup(store_id, slotting)
    risk_lookup = _phantom_lookup(phantom_risk)
    queue_lookup = _phantom_lookup(cycle_count_queue)
    phantom_map = _merge_phantom_lookup(risk_lookup, queue_lookup)
    namer = product_namer or (lambda sku: sku)

    primary_target = str((putaway or {}).get("primary_bin_id") or "")
    overflow_target = str((putaway or {}).get("overflow_bin_id") or "")

    records: list[dict[str, Any]] = []
    for rack in RACKS:
        for bay in BAYS:
            for tier in TIERS:
                row = slot_lookup.get((rack, tier, bay)) or {}
                bin_id = (
                    str(row.get("bin_id", "") or "")
                    or f"{store_id}-{rack}-T{tier}-B{bay}"
                )
                capacity = _safe_int(
                    row.get("max_unit_capacity"), int(TIER_CAPACITY[tier])
                )
                if capacity <= 0:
                    capacity = int(TIER_CAPACITY[tier])
                assigned = max(_safe_int(row.get("assigned_qty"), 0), 0)
                fill_rate = _safe_float(row.get("fill_rate_pct"), 0.0)
                if fill_rate <= 0 and assigned > 0:  # Defensive fallback.
                    fill_rate = 100.0 * assigned / capacity
                fill_rate = max(0.0, min(fill_rate, 100.0))
                days_to_expiry = _safe_days(row.get("days_to_expiry"))
                confusion = _safe_float(row.get("neighbor_confusion_score"), 0.0)
                sku_id = str(row.get("sku_id", "") or "")
                bin_type = str(
                    row.get("bin_type", "") or TIER_TYPES.get(tier, "STORAGE")
                )
                occupied = assigned > 0 and bool(sku_id)
                locked = bin_id in locked_set
                status = _status_for(assigned, fill_rate, days_to_expiry, locked)
                product = namer(sku_id) if occupied else ""
                brand = _brand_style(product, sku_id)
                fill_band = (
                    "packed"
                    if fill_rate > 85
                    else "balanced"
                    if fill_rate >= 50
                    else "sparse"
                )
                if fill_rate > 85:
                    stack_count = 3
                elif fill_rate >= 50:
                    stack_count = 2
                else:
                    stack_count = 1
                phantom = phantom_map.get(bin_id) if occupied else None
                if phantom is not None:
                    phantom = dict(phantom)
                    phantom["matched"] = True
                records.append(
                    {
                        "bin_id": bin_id,
                        "store_id": str(store_id),
                        "rack": rack,
                        "rack_id": rack,
                        "tier": tier,
                        "bay": bay,
                        "bin_type": bin_type,
                        "product": product,
                        "sku_id": sku_id if occupied else "",
                        "assigned": assigned,
                        "capacity": capacity,
                        "fill_rate": round(fill_rate, 1),
                        "days_to_expiry": days_to_expiry,
                        "confusion": round(confusion, 2),
                        "occupied": occupied,
                        "locked": locked,
                        "status": status,
                        "fill_band": fill_band,
                        "stack_count": stack_count,
                        "brand": brand,
                        "phantom": phantom,
                        "landed": bin_id in {primary_target, overflow_target},
                    }
                )
    return records


def _default_bin_id(bins: Sequence[Mapping[str, Any]]) -> str:
    locked_phantom = [
        item
        for item in bins
        if item["locked"] and item.get("phantom") is not None
    ]
    if locked_phantom:
        return str(
            max(
                locked_phantom,
                key=lambda item: float(
                    (item.get("phantom") or {}).get("risk_score") or 0.0
                ),
            )["bin_id"]
        )
    locked = [item for item in bins if item["locked"]]
    if locked:
        return str(locked[0]["bin_id"])
    near_expiry = [
        item
        for item in bins
        if item["occupied"]
        and item["days_to_expiry"] is not None
        and float(item["days_to_expiry"]) < 5
    ]
    if near_expiry:
        return str(
            min(near_expiry, key=lambda item: float(item["days_to_expiry"]))[
                "bin_id"
            ]
        )
    occupied = [item for item in bins if item["occupied"]]
    if occupied:
        return str(occupied[0]["bin_id"])
    return str(bins[0]["bin_id"]) if bins else ""


def _sanitize_putaway(result: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(result, Mapping):
        return None
    primary = result.get("primary_bin_id")
    overflow = result.get("overflow_bin_id")
    if not primary and not overflow:
        return None
    return {
        "store_id": str(result.get("store_id", "") or ""),
        "sku_id": str(result.get("sku_id", "") or ""),
        "incoming_qty": _safe_int(result.get("incoming_qty"), 0),
        "primary_bin_id": str(primary) if primary else None,
        "primary_qty": _safe_int(result.get("primary_qty"), 0),
        "overflow_blocked_flag": bool(result.get("overflow_blocked_flag", False)),
        "audit_hold_blocked": bool(result.get("audit_hold_blocked", False)),
        "overflow_bin_id": str(overflow) if overflow else None,
        "overflow_qty": _safe_int(result.get("overflow_qty"), 0),
        "unplaced_qty": _safe_int(result.get("unplaced_qty"), 0),
    }


def _fmt_days(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.1f} d"


def _fill_color(record: Mapping[str, Any]) -> str:
    status = record.get("status")
    if status == "locked":
        return "#ef4444"
    if status == "near_expiry":
        return "#fb923c"
    if status in ("high_fill",) or float(record.get("fill_rate", 0.0)) > 85:
        return "#f59e0b"
    if status == "empty":
        return "#475569"
    return "#14b8a6"


def _render_inspector(record: Mapping[str, Any]) -> str:
    escaped = html.escape
    occupied = bool(record.get("occupied"))
    locked = bool(record.get("locked"))
    phantom = record.get("phantom") if occupied else None
    rack_tier_bay = (
        f"{record.get('rack')} / T{int(record.get('tier', 1))} / "
        f"B{int(record.get('bay', 1))}"
    )
    product_name = (
        str(record.get("product") or "FMCG product")
        if occupied
        else "Empty Slot — Available for Put-Away"
    )
    sku_text = str(record.get("sku_id") or "—") if occupied else "—"
    fill_rate = float(record.get("fill_rate", 0.0))
    days_text = _fmt_days(record.get("days_to_expiry"))
    confusion_text = f"{float(record.get('confusion', 0.0)):.2f}"
    status_pill = (
        "LOCKED · PUT-AWAY BLOCKED" if locked else "ACTIVE"
    )
    pill_class = "pill locked" if locked else "pill active"
    phantom_style = "" if phantom else ' style="display:none"'
    if phantom:
        zero_prob = f"{float(phantom.get('zero_sale_prob', 0.0)):.3e}"
        inf_flags = str(int(phantom.get("inf_count_24h", 0)))
        risk_score = f"{float(phantom.get('risk_score', 0.0)):.3f}"
        revenue = f"₹{float(phantom.get('revenue_at_risk', 0.0)):,.2f}"
        top_reason = str(phantom.get("top_reason") or "—")
    else:
        zero_prob, inf_flags, risk_score, revenue, top_reason = (
            "—",
            "—",
            "—",
            "—",
            "—",
        )
    return f"""
      <div class="inspector-head">
        <div>
          <div class="eyebrow">Bin Inspector</div>
          <div class="insp-bin-id" id="insp-bin-id">{escaped(str(record.get('bin_id', '—')))}</div>
        </div>
        <span class="{pill_class}" id="insp-status-pill">{escaped(status_pill)}</span>
      </div>
      <div class="insp-grid">
        <div class="insp-item">
          <span>Rack / Tier / Bay</span>
          <strong id="insp-rack-tier-bay">{escaped(rack_tier_bay)}</strong>
        </div>
        <div class="insp-item">
          <span>Bin Type</span>
          <strong id="insp-bin-type">{escaped(str(record.get('bin_type', '—')))}</strong>
        </div>
        <div class="insp-item wide">
          <span>Product Name / SKU ID</span>
          <strong id="insp-product">{escaped(product_name)}</strong>
          <small id="insp-sku">SKU ID · {escaped(sku_text)}</small>
        </div>
        <div class="insp-item wide">
          <span>Assigned / Max 3D Capacity</span>
          <strong id="insp-capacity">{int(record.get('assigned', 0)):,} / {int(record.get('capacity', 0)):,} units</strong>
          <div class="meter"><span id="insp-fill-bar" style="width:{fill_rate:.1f}%;background:{_fill_color(record)}"></span></div>
          <small id="insp-fill-text">{fill_rate:.1f}% full · <span id="insp-fill-band">{escaped(str(record.get('fill_band', 'sparse')))}</span></small>
        </div>
        <div class="insp-item">
          <span>Days to Expiry</span>
          <strong id="insp-expiry">{escaped(days_text)}</strong>
        </div>
        <div class="insp-item">
          <span>Neighbor Confusion Score</span>
          <strong id="insp-confusion">{escaped(confusion_text)}</strong>
        </div>
        <div class="insp-item wide">
          <span>AUDIT_HOLD</span>
          <strong id="insp-hold-status">{escaped(status_pill)}</strong>
        </div>
      </div>
      <div class="phantom-card" id="insp-phantom"{phantom_style}>
        <div class="phantom-head">
          <span class="eyebrow">Module 02 · Phantom Signal</span>
        </div>
        <div class="insp-grid">
          <div class="insp-item">
            <span>Poisson Zero-Sale Prob</span>
            <strong id="insp-zero-prob">{escaped(zero_prob)}</strong>
          </div>
          <div class="insp-item">
            <span>INF Flags (24h)</span>
            <strong id="insp-inf-flags">{escaped(inf_flags)}</strong>
          </div>
          <div class="insp-item">
            <span>Risk Score</span>
            <strong id="insp-risk-score">{escaped(risk_score)}</strong>
          </div>
          <div class="insp-item">
            <span>Revenue at Risk (₹/day)</span>
            <strong id="insp-revenue">{escaped(revenue)}</strong>
          </div>
          <div class="insp-item wide">
            <span>SHAP Top Reason</span>
            <strong id="insp-top-reason">{escaped(top_reason)}</strong>
          </div>
        </div>
      </div>
      <div class="inspector-foot">
        Click any bin on the floorplan to inspect it instantly. No rerun.
      </div>
    """


# ---------------------------------------------------------------------------
# SVG scene builders
# ---------------------------------------------------------------------------
def _render_defs() -> str:
    return """
    <defs>
      <linearGradient id="floorGrad" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#101a2d"/>
        <stop offset="55%" stop-color="#0b1322"/>
        <stop offset="100%" stop-color="#080e19"/>
      </linearGradient>
      <linearGradient id="dockGrad" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#123047"/>
        <stop offset="100%" stop-color="#0d1d30"/>
      </linearGradient>
      <linearGradient id="deskGrad" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#123244"/>
        <stop offset="100%" stop-color="#0e2030"/>
      </linearGradient>
      <linearGradient id="overflowGrad" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#f59e0b"/>
        <stop offset="100%" stop-color="#14b8a6"/>
      </linearGradient>
      <marker id="routeArrow" viewBox="0 0 10 10" refX="8.5" refY="5"
              markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#2dd4bf"/>
      </marker>
      <marker id="overflowArrow" viewBox="0 0 10 10" refX="8.5" refY="5"
              markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#14b8a6"/>
      </marker>
      <filter id="softGlow" x="-40%" y="-40%" width="180%" height="180%">
        <feGaussianBlur stdDeviation="2.2" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
      <filter id="tealGlow" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="3.2" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>
    """


def _box_faces(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    left_class: str,
    right_class: str,
    top_class: str,
) -> str:
    right_pts = [
        _project(x1, y0, z1),
        _project(x1, y1, z1),
        _project(x1, y1, z0),
        _project(x1, y0, z0),
    ]
    left_pts = [
        _project(x0, y1, z1),
        _project(x1, y1, z1),
        _project(x1, y1, z0),
        _project(x0, y1, z0),
    ]
    top_pts = [
        _project(x0, y0, z1),
        _project(x1, y0, z1),
        _project(x1, y1, z1),
        _project(x0, y1, z1),
    ]
    return (
        _polygon(right_pts, right_class)
        + _polygon(left_pts, left_class)
        + _polygon(top_pts, top_class)
    )


def _render_floor_and_zones() -> str:
    parts: list[str] = []
    floor_pts = [
        _project(-1.64, -0.10, 0.0),
        _project(6.90, -0.10, 0.0),
        _project(6.90, 1.20, 0.0),
        _project(-1.64, 1.20, 0.0),
    ]
    parts.append(_polygon(floor_pts, "floor-plane"))
    # Subtle aisle guide tiles.
    for x in (0.44, 1.86, 3.28, 4.70):
        start = _project(x, 0.82, 0.005)
        end = _project(x, 1.18, 0.005)
        parts.append(
            f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" '
            f'x2="{end[0]:.1f}" y2="{end[1]:.1f}" class="aisle-tick"/>'
        )
    aisle_line_a = _project(-1.35, 1.12, 0.005)
    aisle_line_b = _project(5.72, 1.12, 0.005)
    parts.append(
        f'<line x1="{aisle_line_a[0]:.1f}" y1="{aisle_line_a[1]:.1f}" '
        f'x2="{aisle_line_b[0]:.1f}" y2="{aisle_line_b[1]:.1f}" class="aisle-guide"/>'
    )

    # Compact tier legend (full tier names remain readable at a glance).
    legend = [
        '<g class="tier-legend">',
        '<rect x="18" y="12" width="142" height="68" rx="8"/>',
        '<text x="28" y="24" class="legend-title">TIER MAP · 6 LEVELS</text>',
    ]
    for index, tier in enumerate(TIERS):
        y = 35 + index * 8.0
        label = f"T{tier}: {TIER_TYPES.get(tier, '')}"
        legend.append(f'<text x="28" y="{y:.1f}" class="legend-row">{html.escape(label)}</text>')
    legend.append("</g>")
    parts.extend(legend)

    # Inbound dock: raised receiving slab + roller-door back wall.
    dock_x0, dock_x1 = -1.58, -0.48
    dock_y0, dock_y1 = 0.18, 1.08
    dock_z1 = 0.14
    wall_top = 1.02
    wall_pts = [
        _project(-1.52, dock_y0, wall_top),
        _project(-0.54, dock_y0, wall_top),
        _project(-0.54, dock_y0, dock_z1),
        _project(-1.52, dock_y0, dock_z1),
    ]
    parts.append(_polygon(wall_pts, "dock-wall"))
    for step in range(1, 6):
        z = dock_z1 + (wall_top - dock_z1) * step / 6.0
        a = _project(-1.49, dock_y0, z)
        b = _project(-0.57, dock_y0, z)
        parts.append(
            f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" class="roll-line"/>'
        )
    mid_top = _project(-1.03, dock_y0, wall_top)
    mid_bottom = _project(-1.03, dock_y0, dock_z1)
    parts.append(
        f'<line x1="{mid_top[0]:.1f}" y1="{mid_top[1]:.1f}" '
        f'x2="{mid_bottom[0]:.1f}" y2="{mid_bottom[1]:.1f}" class="roll-line"/>'
    )
    parts.append(
        _box_faces(
            dock_x0,
            dock_x1,
            dock_y0,
            dock_y1,
            0.0,
            dock_z1,
            "dock-face",
            "dock-face dark",
            "dock-top",
        )
    )
    # Dock chevrons on the slab.
    for offset in (0.0, 0.16):
        p1 = _project(-1.12 + offset, 0.68, dock_z1 + 0.005)
        p2 = _project(-0.96 + offset, 0.83, dock_z1 + 0.005)
        p3 = _project(-1.12 + offset, 0.97, dock_z1 + 0.005)
        parts.append(
            f'<polyline points="{p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f} '
            f'{p3[0]:.1f},{p3[1]:.1f}" class="dock-chevron"/>'
        )
    dock_label = _project(-1.03, 0.58, wall_top + 0.24)
    dock_label_x = dock_label[0] - 14.0
    parts.append(
        f'<g class="zone-label dock-label">'
        f'<rect x="{dock_label_x - 67:.1f}" y="{dock_label[1] - 13:.1f}" width="134" height="16" rx="5"/>'
        f'<text x="{dock_label_x:.1f}" y="{dock_label[1] - 2:.1f}" text-anchor="middle">INBOUND DOCK · FEFO</text>'
        f"</g>"
    )

    # Packing desk: compact dispatch counter with a small monitor + carton.
    desk_x0, desk_x1 = 5.82, 6.78
    desk_y0, desk_y1 = 0.18, 0.78
    desk_z1 = 0.38
    parts.append(
        _box_faces(
            desk_x0,
            desk_x1,
            desk_y0,
            desk_y1,
            0.0,
            desk_z1,
            "desk-face",
            "desk-face dark",
            "desk-top",
        )
    )
    parts.append(
        _box_faces(
            5.92,
            6.14,
            0.28,
            0.48,
            desk_z1,
            desk_z1 + 0.14,
            "desk-prop",
            "desk-prop dark",
            "desk-prop-top",
        )
    )
    parts.append(
        _box_faces(
            6.38,
            6.65,
            0.30,
            0.60,
            desk_z1,
            desk_z1 + 0.18,
            "desk-prop accent",
            "desk-prop accent dark",
            "desk-prop-top accent",
        )
    )
    desk_label = _project(6.30, 0.48, desk_z1 + 0.68)
    parts.append(
        f'<g class="zone-label desk-label">'
        f'<rect x="{desk_label[0] - 73:.1f}" y="{desk_label[1] - 13:.1f}" width="146" height="16" rx="5"/>'
        f'<text x="{desk_label[0]:.1f}" y="{desk_label[1] - 2:.1f}" text-anchor="middle">PACKING DESK · 60-120s</text>'
        f"</g>"
    )
    return "".join(parts)


def _render_rack_back_frames() -> str:
    parts: list[str] = []
    rack_top = _tier_z0(6) + BIN_HEIGHT + 0.06
    for rack in RACKS:
        x0 = _rack_x0(rack)
        x1 = x0 + RACK_WIDTH
        y0 = RACK_Y0
        y1 = RACK_Y0 + RACK_DEPTH
        pad = [
            _project(x0 - 0.045, y0 - 0.045, 0.0),
            _project(x1 + 0.045, y0 - 0.045, 0.0),
            _project(x1 + 0.045, y1 + 0.045, 0.0),
            _project(x0 - 0.045, y1 + 0.045, 0.0),
        ]
        parts.append(_polygon(pad, "rack-pad"))
        for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            a = _project(px, py, 0.0)
            b = _project(px, py, rack_top)
            parts.append(
                f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" class="rack-upright back"/>'
            )
        top_frame = [
            _project(x0, y0, rack_top),
            _project(x1, y0, rack_top),
            _project(x1, y1, rack_top),
            _project(x0, y1, rack_top),
        ]
        parts.append(_polygon(top_frame, "rack-top-frame"))
        # Tier shelf ledges drawn behind bins.
        for tier in TIERS:
            z = _tier_z0(tier) - 0.025
            a = _project(x0, y1, z)
            b = _project(x1, y1, z)
            parts.append(
                f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" class="rack-shelf"/>'
            )
    return "".join(parts)


def _render_rack_front_frames() -> str:
    parts: list[str] = []
    rack_top = _tier_z0(6) + BIN_HEIGHT + 0.06
    for rack in RACKS:
        x0 = _rack_x0(rack)
        x1 = x0 + RACK_WIDTH
        y1 = RACK_Y0 + RACK_DEPTH
        for px in (x0, x1):
            a = _project(px, y1, 0.0)
            b = _project(px, y1, rack_top)
            parts.append(
                f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" class="rack-upright front"/>'
            )
        beam_a = _project(x0, y1, rack_top)
        beam_b = _project(x1, y1, rack_top)
        parts.append(
            f'<line x1="{beam_a[0]:.1f}" y1="{beam_a[1]:.1f}" '
            f'x2="{beam_b[0]:.1f}" y2="{beam_b[1]:.1f}" class="rack-beam"/>'
        )
    return "".join(parts)


def _render_bin(
    record: Mapping[str, Any],
    selected_bin_id: str,
    putaway: Mapping[str, Any] | None,
) -> tuple[str, list[str]]:
    rack = str(record["rack"])
    tier = int(record["tier"])
    bay = int(record["bay"])
    x0, x1, y0, y1, z0, z1 = _bin_geometry(rack, tier, bay)
    bin_id = str(record["bin_id"])
    status = str(record["status"])
    occupied = bool(record["occupied"])
    selected = bin_id == selected_bin_id
    landed = bool(record.get("landed"))
    primary_target = str((putaway or {}).get("primary_bin_id") or "")
    overflow_target = str((putaway or {}).get("overflow_bin_id") or "")
    route_target = bin_id in {primary_target, overflow_target}

    classes = ["bin", status]
    if selected:
        classes.append("selected")
    if landed:
        classes.append("landed")
    if route_target:
        classes.append("route-target")

    right_pts = [
        _project(x1, y0, z1),
        _project(x1, y1, z1),
        _project(x1, y1, z0),
        _project(x1, y0, z0),
    ]
    left_pts = [
        _project(x0, y1, z1),
        _project(x1, y1, z1),
        _project(x1, y1, z0),
        _project(x0, y1, z0),
    ]
    top_pts = [
        _project(x0, y0, z1),
        _project(x1, y0, z1),
        _project(x1, y1, z1),
        _project(x0, y1, z1),
    ]

    title = (
        f"{bin_id} · {record['rack']}-T{tier}-B{bay} · {record['bin_type']} · "
        + (
            f"{record['product']} · {float(record['fill_rate']):.0f}%"
            if occupied
            else "Empty slot"
        )
    )
    parts: list[str] = [
        f'<g class="{" ".join(classes)}" data-bin-id="{html.escape(bin_id)}" '
        f'role="button" tabindex="0" aria-label="{html.escape(title)}">'
        f"<title>{html.escape(title)}</title>"
    ]
    parts.append(_polygon(right_pts, "face face-right"))
    parts.append(_polygon(left_pts, "face face-left"))
    parts.append(_polygon(top_pts, "face face-top"))

    if occupied:
        face_x, face_y = _project(x0, y1, z1)
        a = 0.8660254 * SCALE
        b = 0.5 * SCALE
        d = Z_SCALE * SCALE
        parts.append(
            f'<g class="bin-pack" transform="matrix({a:.2f},{b:.2f},0,{d:.2f},{face_x:.2f},{face_y:.2f})" '
            f'pointer-events="none">'
        )
        brand = record.get("brand") or {}
        fill_rate = float(record.get("fill_rate", 0.0))
        stack_count = int(record.get("stack_count", 1))
        fill_color = _fill_color(record)

        # Miniature brand pack (crisp inline SVG, no external assets).
        parts.append(_pack_svg(brand, 0.028, 0.055, 0.205, 0.255))

        # Stack-count mini cartons (1 sparse, 2 balanced, 3 packed tight).
        for index in range(max(1, min(stack_count, 3))):
            cy = 0.360 - 0.042 - index * 0.052
            parts.append(
                f'<rect x="0.252" y="{cy:.3f}" width="0.066" height="0.042" rx="0.008" '
                f'fill="{brand.get("primary", "#334155")}" '
                f'stroke="{brand.get("accent", "#64748B")}" stroke-width="0.007"/>'
            )

        # Vertical fill bar scaled by fill_rate_pct.
        bar_track_y = 0.070
        bar_h = 0.300
        filled_h = max(0.012, bar_h * fill_rate / 100.0)
        parts.append(
            f'<rect x="0.345" y="{bar_track_y:.3f}" width="0.040" height="{bar_h:.3f}" '
            f'rx="0.014" fill="rgba(7,11,18,0.78)" stroke="rgba(148,163,184,0.28)" '
            f'stroke-width="0.006"/>'
        )
        parts.append(
            f'<rect class="fill-bar" x="0.350" y="{bar_track_y + bar_h - filled_h:.3f}" '
            f'width="0.030" height="{filled_h:.3f}" rx="0.010" fill="{fill_color}"/>'
        )
        parts.append("</g>")

    # Pulsing AUDIT_HOLD rim + crisp teal selection ring, hidden unless active.
    # The selection ring is painted last so it stays visible over a locked rim.
    parts.append(
        '<g class="hold-rim" pointer-events="none">'
        + _polygon(right_pts)
        + _polygon(left_pts)
        + _polygon(top_pts)
        + "</g>"
    )
    parts.append(
        '<g class="selection-ring" pointer-events="none">'
        + _polygon(right_pts)
        + _polygon(left_pts)
        + _polygon(top_pts)
        + "</g>"
    )
    parts.append("</g>")

    # Screen-space badges are drawn in a later layer so they stay crisp.
    badges: list[str] = []
    top_left = _project(x0, y1, z1)
    top_right = _project(x1, y1, z1)
    top_center = _project((x0 + x1) / 2, (y0 + y1) / 2, z1)

    if status == "locked":
        bx = min(top_right[0] + 1.5, VIEW_W - 33)
        by = max(top_right[1] - 15, 3)
        badges.append(
            f'<g class="badge-layer hold-badge" data-badge-bin="{html.escape(bin_id)}">'
            f'<circle cx="{bx - 4.0:.1f}" cy="{by + 5.5:.1f}" r="2.2" class="beacon"/>'
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="26" height="11" rx="4"/>'
            f'<text x="{bx + 13:.1f}" y="{by + 7.6:.1f}" text-anchor="middle">HOLD</text>'
            f"</g>"
        )
    if (
        occupied
        and record.get("days_to_expiry") is not None
        and float(record["days_to_expiry"]) < 5
    ):
        bx = max(top_left[0] - 18.0, 2.0)
        by = max(top_left[1] - 14.0, 3.0)
        badges.append(
            f'<g class="badge-layer near-badge">'
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="19" height="11" rx="4"/>'
            f'<text x="{bx + 9.5:.1f}" y="{by + 7.6:.1f}" text-anchor="middle">&lt;5d</text>'
            f"</g>"
        )
    if occupied:
        fx = max(min(top_center[0] - 13.0, VIEW_W - 28.0), 2.0)
        fy = max(top_center[1] - 17.0, 3.0)
        badges.append(
            f'<g class="badge-layer fill-label">'
            f'<rect x="{fx:.1f}" y="{fy:.1f}" width="26" height="11" rx="4"/>'
            f'<text x="{fx + 13:.1f}" y="{fy + 7.6:.1f}" text-anchor="middle">'
            f'{float(record.get("fill_rate", 0.0)):.0f}%</text>'
            f"</g>"
        )
    return "".join(parts), badges


def _render_rack_labels() -> str:
    parts: list[str] = []
    rack_top = _tier_z0(6) + BIN_HEIGHT + 0.06
    for rack in RACKS:
        x0 = _rack_x0(rack)
        x_center = x0 + RACK_WIDTH / 2
        y1 = RACK_Y0 + RACK_DEPTH
        # Rack header pill above the rack.
        anchor = _project(x_center, RACK_Y0 + RACK_DEPTH / 2, rack_top + 0.20)
        label = f"{rack} · {RACK_DISTANCE[rack]}"
        parts.append(
            f'<g class="rack-label">'
            f'<rect x="{anchor[0] - 29:.1f}" y="{anchor[1] - 10:.1f}" width="58" height="15" rx="5"/>'
            f'<text x="{anchor[0]:.1f}" y="{anchor[1] + 0.8:.1f}" text-anchor="middle">{html.escape(label)}</text>'
            f"</g>"
        )
        # Per-tier tick labels along the left upright.
        for tier in TIERS:
            z_mid = _tier_z0(tier) + BIN_HEIGHT / 2
            tick = _project(x0 - 0.07, y1, z_mid)
            parts.append(
                f'<text x="{tick[0]:.1f}" y="{tick[1] + 2.4:.1f}" '
                f'text-anchor="end" class="tier-tick">T{tier}</text>'
            )
        # Bay labels on the floor in front of each bay.
        for bay in BAYS:
            bay_x = _bay_x0(rack, bay) + BAY_WIDTH / 2
            p = _project(bay_x, y1 + 0.06, 0.0)
            parts.append(
                f'<text x="{p[0]:.1f}" y="{p[1] + 6.0:.1f}" text-anchor="middle" class="bay-label">B{bay}</text>'
            )
    return "".join(parts)


def _render_picker_paths() -> str:
    parts: list[str] = ['<g class="picker-paths" pointer-events="none">']
    start = _project(5.62, 0.72, 0.02)
    aisle = _project(5.42, 1.06, 0.02)
    for rack in RACKS:
        center_x = _rack_x0(rack) + RACK_WIDTH / 2
        aisle_point = _project(center_x, 1.06, 0.02)
        target = _project(center_x, RACK_Y0 + RACK_DEPTH + 0.04, 0.02)
        path = (
            f"M {start[0]:.1f} {start[1]:.1f} "
            f"L {aisle[0]:.1f} {aisle[1]:.1f} "
            f"L {aisle_point[0]:.1f} {aisle_point[1]:.1f} "
            f"L {target[0]:.1f} {target[1]:.1f}"
        )
        parts.append(f'<path d="{path}" class="picker-line"/>')
        label_x = aisle_point[0] + 5.0
        label_y = aisle_point[1] - 7.0
        parts.append(
            f'<g class="picker-label">'
            f'<rect x="{label_x - 17:.1f}" y="{label_y - 9:.1f}" width="34" height="12" rx="4"/>'
            f'<text x="{label_x:.1f}" y="{label_y:.1f}" text-anchor="middle">{RACK_DISTANCE[rack]}</text>'
            f"</g>"
        )
    parts.append("</g>")
    return "".join(parts)


def _rack_label_rects() -> list[tuple[float, float, float, float]]:
    """Screen-space bounding boxes of the rack header pills."""

    rack_top = _tier_z0(6) + BIN_HEIGHT + 0.06
    rects: list[tuple[float, float, float, float]] = []
    for rack in RACKS:
        x_center = _rack_x0(rack) + RACK_WIDTH / 2
        anchor = _project(
            x_center, RACK_Y0 + RACK_DEPTH / 2, rack_top + 0.20
        )
        rects.append(
            (anchor[0] - 29.0, anchor[1] - 10.0, anchor[0] + 29.0, anchor[1] + 5.0)
        )
    return rects


def _rects_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )


def _bin_front_center(record: Mapping[str, Any]) -> tuple[float, float]:
    rack = str(record["rack"])
    x0, x1, y0, y1, z0, z1 = _bin_geometry(
        rack, int(record["tier"]), int(record["bay"])
    )
    return _project((x0 + x1) / 2, y1, (z0 + z1) / 2)


def _render_putaway_routes(
    records_by_id: Mapping[str, Mapping[str, Any]],
    putaway: Mapping[str, Any] | None,
) -> str:
    if not putaway:
        return ""
    parts: list[str] = ['<g class="putaway-routes" pointer-events="none">']
    dock_anchor = _project(-1.03, 0.78, 0.22)
    primary_id = str(putaway.get("primary_bin_id") or "")
    overflow_id = str(putaway.get("overflow_bin_id") or "")
    primary_record = records_by_id.get(primary_id)
    overflow_record = records_by_id.get(overflow_id)

    if primary_record is not None:
        rack = str(primary_record["rack"])
        rack_center = _rack_x0(rack) + RACK_WIDTH / 2
        aisle_pt = _project(rack_center, 1.02, 0.03)
        base_pt = _project(
            _bay_x0(rack, int(primary_record["bay"])) + BAY_WIDTH / 2,
            RACK_Y0 + RACK_DEPTH + 0.05,
            0.03,
        )
        target = _bin_front_center(primary_record)
        path = (
            f"M {dock_anchor[0]:.1f} {dock_anchor[1]:.1f} "
            f"L {aisle_pt[0]:.1f} {aisle_pt[1]:.1f} "
            f"L {base_pt[0]:.1f} {base_pt[1]:.1f} "
            f"L {target[0]:.1f} {target[1]:.1f}"
        )
        parts.append(
            f'<path d="{path}" class="route-primary" marker-end="url(#routeArrow)"/>'
        )
        parts.append(
            f'<circle cx="{target[0]:.1f}" cy="{target[1]:.1f}" r="4.2" class="route-node"/>'
        )

    blocked = bool(putaway.get("overflow_blocked_flag")) and overflow_record is not None
    if blocked and primary_record is not None and overflow_record is not None:
        p1 = _bin_front_center(primary_record)
        p2 = _bin_front_center(overflow_record)
        cx = (p1[0] + p2[0]) / 2.0
        cy = min(p1[1], p2[1]) - 62.0
        parts.append(
            f'<path d="M {p1[0]:.1f} {p1[1]:.1f} Q {cx:.1f} {cy:.1f} '
            f'{p2[0]:.1f} {p2[1]:.1f}" class="route-overflow" '
            f'marker-end="url(#overflowArrow)"/>'
        )
        parts.append(
            f'<circle cx="{p2[0]:.1f}" cy="{p2[1]:.1f}" r="4.6" class="route-node overflow"/>'
        )
        label = (
            f"AUDIT_HOLD BLOCKED -> {overflow_id}"
            if bool(putaway.get("audit_hold_blocked"))
            else f"OVERFLOW -> {overflow_id}"
        )
        width = max(92.0, 5.6 * len(label) + 14.0)
        lx = max(6.0, min(cx - width / 2.0, VIEW_W - width - 6.0))
        # Prefer a clean pill above the arc apex, then fall back to nearby
        # offsets that clear every rack header and the inbound-dock label.
        dock_label_anchor = _project(-1.03, 0.58, 1.02 + 0.24)
        obstacles = _rack_label_rects() + [
            (
                dock_label_anchor[0] - 14.0 - 67.0,
                dock_label_anchor[1] - 13.0,
                dock_label_anchor[0] - 14.0 + 67.0,
                dock_label_anchor[1] + 3.0,
            )
        ]
        ly = max(6.0, min(cy - 22.0, VIEW_H - 23.0))
        for offset in (-22.0, 12.0, -40.0, 32.0, -60.0, 52.0, -82.0, 72.0):
            candidate_y = max(6.0, min(cy + offset, VIEW_H - 23.0))
            badge_rect = (lx, candidate_y, lx + width, candidate_y + 17.0)
            if not any(_rects_overlap(badge_rect, rect) for rect in obstacles):
                ly = candidate_y
                break
        parts.append(
            f'<g class="route-badge">'
            f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{width:.1f}" height="17" rx="5"/>'
            f'<text x="{lx + width / 2:.1f}" y="{ly + 11.3:.1f}" text-anchor="middle">'
            f"{html.escape(label)}</text>"
            f"</g>"
        )
    parts.append("</g>")
    return "".join(parts)


def _render_svg(
    records: Sequence[Mapping[str, Any]],
    selected_bin_id: str,
    putaway: Mapping[str, Any] | None,
) -> str:
    parts: list[str] = [
        f'<svg id="iso-svg" class="iso-svg" data-layer="alerts" '
        f'viewBox="0 0 {VIEW_W:.0f} {VIEW_H:.0f}" preserveAspectRatio="xMidYMid meet" '
        f'role="img" aria-label="2.5D isometric dark store floorplan">',
        _render_defs(),
        _render_floor_and_zones(),
        _render_rack_back_frames(),
    ]
    ordered = sorted(
        records,
        key=lambda item: (
            RACKS.index(str(item["rack"])),
            int(item["bay"]),
            int(item["tier"]),
        ),
    )
    badge_parts: list[str] = []
    for record in ordered:
        bin_markup, badges = _render_bin(record, selected_bin_id, putaway)
        parts.append(bin_markup)
        badge_parts.extend(badges)
    parts.append(_render_rack_front_frames())
    parts.append(_render_rack_labels())
    parts.append(_render_picker_paths())
    records_by_id = {str(item["bin_id"]): item for item in records}
    parts.append(_render_putaway_routes(records_by_id, putaway))
    parts.append('<g class="badges-layer" pointer-events="none">')
    parts.extend(badge_parts)
    parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


_COMPONENT_CSS = """
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: transparent;
      color: #e5e7eb;
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      -webkit-font-smoothing: antialiased;
    }
    .iso-shell {
      height: 690px;
      width: 100%;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      border-radius: 18px;
      border: 1px solid rgba(148, 163, 184, 0.16);
      background:
        radial-gradient(900px 360px at 12% -8%, rgba(20, 184, 166, 0.13), transparent 62%),
        radial-gradient(700px 320px at 96% 4%, rgba(34, 211, 238, 0.08), transparent 60%),
        linear-gradient(145deg, #0b1220 0%, #080d17 58%, #070b12 100%);
      box-shadow: 0 18px 46px rgba(0, 0, 0, 0.28);
    }
    .iso-toolbar {
      flex: none;
      min-height: 58px;
      padding: 9px 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      border-bottom: 1px solid rgba(148, 163, 184, 0.12);
      background: rgba(9, 14, 24, 0.58);
    }
    .iso-title-block { display: flex; flex-direction: column; gap: 2px; min-width: 190px; }
    .iso-eyebrow {
      font-size: 9.5px;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: #22d3ee;
      font-weight: 800;
    }
    .iso-title-line {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 13px;
      font-weight: 700;
      color: #f8fafc;
      letter-spacing: 0.01em;
    }
    .store-chip {
      font-size: 9.5px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #99f6e4;
      border: 1px solid rgba(20, 184, 166, 0.34);
      background: rgba(20, 184, 166, 0.10);
      border-radius: 999px;
      padding: 2px 8px;
      white-space: nowrap;
    }
    .layer-bar {
      display: flex;
      align-items: center;
      gap: 5px;
      flex-wrap: wrap;
    }
    .layer-btn {
      appearance: none;
      border: 1px solid rgba(148, 163, 184, 0.18);
      background: rgba(15, 23, 42, 0.68);
      color: #94a3b8;
      border-radius: 999px;
      padding: 5px 10px;
      font-size: 9.5px;
      font-weight: 800;
      letter-spacing: 0.07em;
      text-transform: uppercase;
      cursor: pointer;
      transition: all 150ms ease;
      font-family: inherit;
    }
    .layer-btn:hover { color: #e2e8f0; border-color: rgba(20, 184, 166, 0.42); }
    .layer-btn.active {
      color: #042f2e;
      background: linear-gradient(135deg, #2dd4bf, #14b8a6);
      border-color: rgba(94, 234, 212, 0.8);
      box-shadow: 0 0 18px rgba(20, 184, 166, 0.28);
    }
    .iso-main {
      flex: 1 1 auto;
      min-height: 0;
      display: flex;
      gap: 12px;
      padding: 10px 12px 12px;
    }
    .iso-canvas {
      position: relative;
      flex: 1 1 auto;
      min-width: 0;
      min-height: 0;
      border-radius: 14px;
      border: 1px solid rgba(148, 163, 184, 0.12);
      background: rgba(10, 16, 28, 0.48);
      overflow: hidden;
    }
    .iso-canvas::after {
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      box-shadow: inset 0 0 80px rgba(3, 7, 18, 0.35);
      border-radius: 14px;
    }
    .iso-svg { width: 100%; height: 100%; display: block; }
    .iso-legend {
      position: absolute;
      left: 12px;
      bottom: 10px;
      display: flex;
      flex-wrap: nowrap;
      align-items: center;
      gap: 8px;
      max-width: calc(100% - 24px);
      padding: 6px 9px;
      border-radius: 8px;
      border: 1px solid rgba(148, 163, 184, 0.14);
      background: rgba(7, 11, 18, 0.76);
      backdrop-filter: blur(6px);
      font-size: 8.5px;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: #94a3b8;
      pointer-events: none;
      white-space: nowrap;
    }
    .iso-legend span { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; flex: 0 0 auto; }
    .legend-dot { width: 7px; height: 7px; border-radius: 2px; display: inline-block; }
    .inspector {
      flex: 0 0 292px;
      width: 292px;
      overflow-y: auto;
      padding: 12px;
      border-radius: 14px;
      border: 1px solid rgba(148, 163, 184, 0.14);
      background: linear-gradient(180deg, rgba(15, 23, 42, 0.88), rgba(9, 14, 24, 0.92));
      scrollbar-width: thin;
      scrollbar-color: rgba(20, 184, 166, 0.35) transparent;
    }
    .inspector::-webkit-scrollbar { width: 6px; }
    .inspector::-webkit-scrollbar-thumb {
      background: rgba(20, 184, 166, 0.35);
      border-radius: 999px;
    }
    .inspector-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 8px;
      padding-bottom: 9px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.12);
      margin-bottom: 9px;
    }
    .eyebrow {
      font-size: 8.5px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: #22d3ee;
      font-weight: 800;
    }
    .insp-bin-id {
      margin-top: 3px;
      font-size: 12px;
      font-weight: 800;
      color: #f8fafc;
      word-break: break-word;
      line-height: 1.25;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 4px 7px;
      border-radius: 999px;
      font-size: 8px;
      font-weight: 800;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      text-align: center;
      line-height: 1.2;
      flex: 0 0 auto;
      max-width: 122px;
    }
    .pill.active {
      color: #99f6e4;
      background: rgba(20, 184, 166, 0.12);
      border: 1px solid rgba(20, 184, 166, 0.35);
    }
    .pill.locked {
      color: #fecaca;
      background: rgba(239, 68, 68, 0.16);
      border: 1px solid rgba(239, 68, 68, 0.55);
      box-shadow: 0 0 12px rgba(239, 68, 68, 0.18);
    }
    .insp-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 7px;
    }
    .insp-item {
      min-width: 0;
      padding: 7px 8px;
      border-radius: 9px;
      border: 1px solid rgba(148, 163, 184, 0.11);
      background: rgba(15, 23, 42, 0.54);
    }
    .insp-item.wide { grid-column: 1 / -1; }
    .insp-item > span {
      display: block;
      font-size: 7.5px;
      font-weight: 800;
      letter-spacing: 0.08em;
      color: #64748b;
      text-transform: uppercase;
      margin-bottom: 3px;
    }
    .insp-item > strong {
      display: block;
      font-size: 10.5px;
      line-height: 1.32;
      color: #e2e8f0;
      word-break: break-word;
    }
    .insp-item > small {
      display: block;
      margin-top: 3px;
      font-size: 8.8px;
      color: #94a3b8;
      line-height: 1.3;
      word-break: break-word;
    }
    .meter {
      height: 6px;
      margin-top: 6px;
      border-radius: 999px;
      background: rgba(2, 6, 23, 0.75);
      border: 1px solid rgba(148, 163, 184, 0.14);
      overflow: hidden;
    }
    .meter > span {
      display: block;
      height: 100%;
      border-radius: 999px;
      transition: width 220ms ease, background 180ms ease;
    }
    .phantom-card {
      margin-top: 9px;
      padding: 9px;
      border-radius: 10px;
      border: 1px solid rgba(34, 211, 238, 0.17);
      background: linear-gradient(180deg, rgba(8, 47, 73, 0.18), rgba(15, 23, 42, 0.32));
    }
    .phantom-head { margin-bottom: 7px; }
    .inspector-foot {
      margin-top: 9px;
      padding-top: 8px;
      border-top: 1px dashed rgba(148, 163, 184, 0.14);
      font-size: 8.5px;
      line-height: 1.45;
      color: #64748b;
    }

    /* --- Isometric SVG scene ------------------------------------------- */
    .iso-svg text { user-select: none; font-family: "Inter", "Segoe UI", Arial, sans-serif; }
    .floor-plane {
      fill: url(#floorGrad);
      stroke: rgba(148, 163, 184, 0.18);
      stroke-width: 1.2;
    }
    .aisle-guide { stroke: rgba(34, 211, 238, 0.10); stroke-width: 1; stroke-dasharray: 8 7; }
    .aisle-tick { stroke: rgba(148, 163, 184, 0.16); stroke-width: 1.1; }
    .tier-legend rect {
      fill: rgba(7, 11, 18, 0.78);
      stroke: rgba(148, 163, 184, 0.16);
      stroke-width: 0.8;
    }
    .legend-title {
      font-size: 7.4px;
      font-weight: 800;
      letter-spacing: 1.1px;
      fill: #22d3ee;
    }
    .legend-row {
      font-size: 6.5px;
      font-weight: 600;
      fill: #94a3b8;
      letter-spacing: 0.25px;
    }
    .dock-wall {
      fill: #0d1a2c;
      stroke: rgba(34, 211, 238, 0.34);
      stroke-width: 1.2;
    }
    .roll-line { stroke: rgba(148, 163, 184, 0.28); stroke-width: 0.85; }
    .dock-face { fill: #10283d; stroke: rgba(34, 211, 238, 0.38); stroke-width: 1; }
    .dock-face.dark { fill: #0b1d2e; }
    .dock-top { fill: url(#dockGrad); stroke: rgba(34, 211, 238, 0.42); stroke-width: 1; }
    .dock-chevron { fill: none; stroke: rgba(94, 234, 212, 0.45); stroke-width: 1.4; stroke-linecap: round; stroke-linejoin: round; }
    .desk-face { fill: #112b3c; stroke: rgba(34, 211, 238, 0.42); stroke-width: 1; }
    .desk-face.dark { fill: #0c2030; }
    .desk-top { fill: url(#deskGrad); stroke: rgba(34, 211, 238, 0.48); stroke-width: 1; }
    .desk-prop { fill: #1a3a4d; stroke: rgba(148, 163, 184, 0.32); stroke-width: 0.8; }
    .desk-prop.dark { fill: #122b3b; }
    .desk-prop.accent { fill: #134e4a; stroke: rgba(45, 212, 191, 0.55); }
    .desk-prop-top { fill: #254b5f; stroke: rgba(148, 163, 184, 0.28); stroke-width: 0.7; }
    .desk-prop-top.accent { fill: #115e59; stroke: rgba(94, 234, 212, 0.55); }
    .zone-label rect {
      fill: rgba(7, 11, 18, 0.88);
      stroke: rgba(34, 211, 238, 0.36);
      stroke-width: 0.9;
    }
    .zone-label text {
      font-size: 8.3px;
      font-weight: 800;
      letter-spacing: 1px;
      fill: #e2e8f0;
    }
    .desk-label rect { stroke: rgba(20, 184, 166, 0.42); }
    .rack-pad { fill: rgba(15, 23, 42, 0.72); stroke: rgba(148, 163, 184, 0.13); stroke-width: 0.8; stroke-dasharray: 4 3; }
    .rack-upright { stroke: #64748b; stroke-width: 1.5; stroke-linecap: round; }
    .rack-upright.back { opacity: 0.42; stroke-width: 1.2; }
    .rack-upright.front { stroke: #94a3b8; stroke-width: 2.1; opacity: 0.88; }
    .rack-top-frame { fill: none; stroke: rgba(148, 163, 184, 0.22); stroke-width: 1; }
    .rack-beam { stroke: rgba(148, 163, 184, 0.58); stroke-width: 1.7; stroke-linecap: round; }
    .rack-shelf { stroke: rgba(100, 116, 139, 0.42); stroke-width: 1.1; }
    .rack-label rect {
      fill: rgba(7, 11, 18, 0.88);
      stroke: rgba(20, 184, 166, 0.42);
      stroke-width: 0.9;
    }
    .rack-label text {
      font-size: 8.2px;
      font-weight: 800;
      letter-spacing: 0.5px;
      fill: #e2e8f0;
    }
    .tier-tick { font-size: 6.4px; font-weight: 800; fill: #64748b; letter-spacing: 0.2px; }
    .bay-label { font-size: 6.4px; font-weight: 700; fill: #64748b; }

    /* --- Bins ---------------------------------------------------------- */
    .bin { cursor: pointer; }
    .bin:hover .face { filter: brightness(1.16); }
    .face { stroke-linejoin: round; stroke-width: 1; transition: stroke 150ms ease, fill 150ms ease; }
    .bin .face-left { fill: #142033; stroke: rgba(148, 163, 184, 0.25); }
    .bin .face-right { fill: #0f1829; stroke: rgba(148, 163, 184, 0.18); }
    .bin .face-top { fill: #1b2a42; stroke: rgba(148, 163, 184, 0.22); }
    .bin.healthy .face-left { fill: #122a2d; stroke: rgba(20, 184, 166, 0.40); }
    .bin.healthy .face-top { fill: #17363a; stroke: rgba(20, 184, 166, 0.32); }
    .bin.high_fill .face-left { fill: #2b2413; stroke: rgba(245, 158, 11, 0.72); stroke-width: 1.25; }
    .bin.high_fill .face-top { fill: #3a3018; stroke: rgba(245, 158, 11, 0.55); }
    .bin.near_expiry .face-left { fill: #2d1e12; stroke: rgba(251, 146, 60, 0.78); stroke-width: 1.3; }
    .bin.near_expiry .face-top { fill: #3c2716; stroke: rgba(251, 146, 60, 0.60); }
    .bin.near_expiry .face-left, .bin.near_expiry .face-top { filter: url(#softGlow); }
    .bin.locked .face-left { fill: #2d141b; stroke: rgba(239, 68, 68, 0.72); stroke-width: 1.25; }
    .bin.locked .face-right { fill: #210f15; stroke: rgba(239, 68, 68, 0.45); }
    .bin.locked .face-top { fill: #3b1a21; stroke: rgba(239, 68, 68, 0.60); }
    .bin.empty .face-left,
    .bin.empty .face-right,
    .bin.empty .face-top {
      fill: rgba(15, 23, 42, 0.34);
      stroke: #475569;
      stroke-width: 0.9;
      stroke-dasharray: 3.6 2.8;
    }
    .bin.empty.landed .face-left,
    .bin.empty.landed .face-right,
    .bin.empty.landed .face-top {
      fill: rgba(20, 184, 166, 0.16);
      stroke: #2dd4bf;
      stroke-dasharray: none;
      stroke-width: 1.5;
      animation: landedGlow 1.8s ease-in-out infinite;
    }
    .bin.landed:not(.empty) .face { stroke: #2dd4bf; stroke-width: 1.5; }
    .bin.selected .face { stroke: #22d3ee; stroke-width: 1.8; }
    .selection-ring polygon {
      fill: none;
      stroke: #22d3ee;
      stroke-width: 3.0;
      stroke-linejoin: round;
      filter: url(#tealGlow);
    }
    .selection-ring { display: none; }
    .bin.selected .selection-ring { display: block; }
    .hold-rim polygon {
      fill: none;
      stroke: #ef4444;
      stroke-width: 2.5;
      stroke-linejoin: round;
    }
    .hold-rim { display: none; }
    .bin.locked .hold-rim { display: block; animation: holdPulse 1.35s ease-in-out infinite; }
    @keyframes holdPulse {
      0%, 100% { opacity: 1; stroke-width: 2.5; }
      50% { opacity: 0.35; stroke-width: 4.2; }
    }
    @keyframes landedGlow {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.62; }
    }
    .bin-pack { pointer-events: none; }
    .fill-bar { transition: y 180ms ease, height 180ms ease; }

    /* --- Badges, layer switcher & routes ------------------------------- */
    .badge-layer text {
      font-size: 6.1px;
      font-weight: 800;
      letter-spacing: 0.25px;
      fill: #fef2f2;
      text-transform: uppercase;
    }
    .hold-badge rect { fill: rgba(127, 29, 29, 0.95); stroke: #ef4444; stroke-width: 0.9; }
    .hold-badge .beacon { fill: #ef4444; animation: beaconPulse 1.1s ease-in-out infinite; }
    @keyframes beaconPulse {
      0%, 100% { r: 2.2; opacity: 1; }
      50% { r: 3.3; opacity: 0.4; }
    }
    .near-badge rect { fill: rgba(124, 45, 18, 0.95); stroke: #fb923c; stroke-width: 0.9; }
    .near-badge text { fill: #ffedd5; font-size: 5.9px; }
    .near-badge { filter: url(#softGlow); }
    .fill-label { opacity: 0; transition: opacity 150ms ease; }
    .fill-label rect { fill: rgba(7, 11, 18, 0.88); stroke: rgba(148, 163, 184, 0.45); stroke-width: 0.8; }
    .fill-label text { fill: #e2e8f0; font-size: 6.1px; }
    .iso-svg[data-layer="fill"] .fill-label { opacity: 1; }
    .iso-svg[data-layer="fill"] .bin .fill-bar { filter: brightness(1.15); }
    .iso-svg[data-layer="expiry"] .bin:not(.near_expiry):not(.selected) { opacity: 0.26; }
    .iso-svg[data-layer="expiry"] .bin.near_expiry:not(.selected) .face { stroke: #fb923c; stroke-width: 2; }
    .iso-svg[data-layer="audit"] .bin:not(.locked):not(.selected) { opacity: 0.24; }
    .iso-svg[data-layer="audit"] .bin.locked:not(.selected) .hold-rim { stroke-width: 3.2; }

    .picker-paths { opacity: 0; transition: opacity 180ms ease; }
    .iso-svg[data-layer="picker"] .picker-paths { opacity: 1; }
    .picker-line {
      fill: none;
      stroke: #22d3ee;
      stroke-width: 1.8;
      stroke-linecap: round;
      stroke-linejoin: round;
      stroke-dasharray: 5 5;
      animation: dashFlow 0.85s linear infinite;
      filter: drop-shadow(0 0 4px rgba(34, 211, 238, 0.45));
    }
    .picker-label rect { fill: rgba(7, 11, 18, 0.9); stroke: rgba(34, 211, 238, 0.55); stroke-width: 0.8; }
    .picker-label text { font-size: 6.8px; font-weight: 800; fill: #a5f3fc; }
    @keyframes dashFlow { to { stroke-dashoffset: -20; } }

    .route-primary {
      fill: none;
      stroke: #2dd4bf;
      stroke-width: 2.3;
      stroke-linecap: round;
      stroke-linejoin: round;
      stroke-dasharray: 7 5;
      animation: dashFlow 0.9s linear infinite;
      filter: drop-shadow(0 0 4px rgba(45, 212, 191, 0.45));
    }
    .route-overflow {
      fill: none;
      stroke: url(#overflowGrad);
      stroke-width: 2.5;
      stroke-linecap: round;
      stroke-dasharray: 7 5;
      animation: dashFlow 0.8s linear infinite;
      filter: drop-shadow(0 0 5px rgba(245, 158, 11, 0.35));
    }
    .route-node { fill: #2dd4bf; stroke: #042f2e; stroke-width: 1.2; animation: nodePulse 1.4s ease-in-out infinite; }
    .route-node.overflow { fill: #14b8a6; stroke: #f59e0b; }
    @keyframes nodePulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.55; }
    }
    .route-badge rect { fill: rgba(7, 11, 18, 0.94); stroke: rgba(45, 212, 191, 0.62); stroke-width: 0.9; }
    .route-badge text { font-size: 6.9px; font-weight: 800; letter-spacing: 0.35px; fill: #fbbf24; }
    @media (max-width: 860px) {
      .inspector { flex-basis: 250px; width: 250px; }
    }
"""

_COMPONENT_JS = """
(function () {
  var dataEl = document.getElementById("twin-data");
  if (!dataEl) { return; }
  var data = {};
  try { data = JSON.parse(dataEl.textContent || "{}"); } catch (err) { return; }
  var bins = Array.isArray(data.bins) ? data.bins : [];
  var byId = {};
  bins.forEach(function (bin) { byId[bin.bin_id] = bin; });

  var svg = document.getElementById("iso-svg");
  var buttons = Array.prototype.slice.call(document.querySelectorAll(".layer-btn"));
  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      buttons.forEach(function (item) { item.classList.toggle("active", item === btn); });
      if (svg) { svg.setAttribute("data-layer", btn.getAttribute("data-layer") || "alerts"); }
    });
  });

  function setText(id, value) {
    var el = document.getElementById(id);
    if (el) { el.textContent = value == null ? "—" : String(value); }
  }

  function fmtDays(value) {
    if (value === null || value === undefined || value === "") { return "—"; }
    var num = Number(value);
    if (!isFinite(num)) { return "—"; }
    return num.toFixed(1) + " d";
  }

  function fmtSci(value) {
    var num = Number(value);
    if (!isFinite(num)) { return "—"; }
    var text = num.toExponential(3);
    return text.replace(/e([+-])(\\d)$/, "e$10$2");
  }

  function fmtMoney(value) {
    var num = Number(value);
    if (!isFinite(num)) { num = 0; }
    return "₹" + num.toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2
    });
  }

  function fillColor(bin) {
    if (bin.status === "locked") { return "#ef4444"; }
    if (bin.status === "near_expiry") { return "#fb923c"; }
    if (bin.status === "high_fill" || Number(bin.fill_rate) > 85) { return "#f59e0b"; }
    if (bin.status === "empty") { return "#475569"; }
    return "#14b8a6";
  }

  function renderInspector(bin) {
    if (!bin) { return; }
    var occupied = !!bin.occupied;
    var locked = !!bin.locked;
    var phantom = occupied ? bin.phantom : null;
    setText("insp-bin-id", bin.bin_id);
    setText(
      "insp-rack-tier-bay",
      bin.rack + " / T" + bin.tier + " / B" + bin.bay
    );
    setText("insp-bin-type", bin.bin_type);
    setText("insp-product", occupied ? bin.product : "Empty Slot — Available for Put-Away");
    setText("insp-sku", "SKU ID · " + (occupied ? (bin.sku_id || "—") : "—"));
    setText(
      "insp-capacity",
      Number(bin.assigned || 0).toLocaleString("en-US") + " / " +
        Number(bin.capacity || 0).toLocaleString("en-US") + " units"
    );
    var fillRate = Number(bin.fill_rate || 0);
    var bar = document.getElementById("insp-fill-bar");
    if (bar) {
      bar.style.width = fillRate.toFixed(1) + "%";
      bar.style.background = fillColor(bin);
    }
    setText(
      "insp-fill-text",
      fillRate.toFixed(1) + "% full · " + (bin.fill_band || "sparse")
    );
    setText("insp-expiry", fmtDays(bin.days_to_expiry));
    setText("insp-confusion", Number(bin.confusion || 0).toFixed(2));
    var pillText = locked ? "LOCKED · PUT-AWAY BLOCKED" : "ACTIVE";
    setText("insp-hold-status", pillText);
    var pill = document.getElementById("insp-status-pill");
    if (pill) {
      pill.textContent = pillText;
      pill.className = locked ? "pill locked" : "pill active";
    }
    var phantomCard = document.getElementById("insp-phantom");
    if (phantomCard) {
      if (phantom && phantom.matched !== false) {
        phantomCard.style.display = "block";
        setText("insp-zero-prob", fmtSci(phantom.zero_sale_prob));
        setText("insp-inf-flags", String(Number(phantom.inf_count_24h || 0)));
        setText("insp-risk-score", Number(phantom.risk_score || 0).toFixed(3));
        setText("insp-revenue", fmtMoney(phantom.revenue_at_risk));
        setText("insp-top-reason", phantom.top_reason || "—");
      } else {
        phantomCard.style.display = "none";
      }
    }
  }

  function selectBin(binId) {
    var bin = byId[binId];
    if (!bin) { return; }
    Array.prototype.forEach.call(document.querySelectorAll(".bin.selected"), function (el) {
      el.classList.remove("selected");
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-bin-id]"), function (el) {
      if (el.getAttribute("data-bin-id") === binId) { el.classList.add("selected"); }
    });
    renderInspector(bin);
  }

  Array.prototype.forEach.call(document.querySelectorAll("[data-bin-id]"), function (el) {
    el.addEventListener("click", function () {
      selectBin(el.getAttribute("data-bin-id"));
    });
    el.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectBin(el.getAttribute("data-bin-id"));
      }
    });
  });

  renderInspector(byId[data.default_bin_id] || bins[0]);
})();
"""


def render_isometric_twin(
    store_id: str,
    store_label: str,
    slotting: pd.DataFrame | None,
    locked_bins: Iterable[str] | None = None,
    phantom_risk: pd.DataFrame | None = None,
    cycle_count_queue: pd.DataFrame | None = None,
    product_namer: Callable[[str], str] | None = None,
    last_putaway: Mapping[str, Any] | None = None,
) -> str:
    """Return the self-contained 2.5D isometric dark-store HTML document."""

    store_text = str(store_id)
    records = _build_bin_records(
        store_text,
        slotting,
        locked_bins,
        phantom_risk,
        cycle_count_queue,
        product_namer,
        last_putaway,
    )
    putaway = _sanitize_putaway(last_putaway)
    default_id = _default_bin_id(records)
    default_record = next(
        (item for item in records if item["bin_id"] == default_id), records[0]
    )
    inspector_html = _render_inspector(default_record)
    svg_markup = _render_svg(records, default_id, putaway)

    payload = {
        "store_id": store_text,
        "store_label": str(store_label),
        "bins": _jsonable(records),
        "default_bin_id": default_id,
        "putaway": _jsonable(putaway),
    }
    payload_json = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    layer_buttons = (
        '<button type="button" class="layer-btn active" data-layer="alerts">All Alerts</button>'
        '<button type="button" class="layer-btn" data-layer="fill">Fill %</button>'
        '<button type="button" class="layer-btn" data-layer="expiry">Expiry Risk</button>'
        '<button type="button" class="layer-btn" data-layer="audit">AUDIT_HOLD</button>'
        '<button type="button" class="layer-btn" data-layer="picker">Picker Paths</button>'
    )
    safe_store = html.escape(store_text)
    safe_label = html.escape(str(store_label))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>2.5D Dark Store Twin · {safe_store}</title>
<style>{_COMPONENT_CSS}</style>
</head>
<body>
<div class="iso-shell">
  <div class="iso-toolbar">
    <div class="iso-title-block">
      <div class="iso-eyebrow">MODULE 01 · 2.5D DARK STORE TWIN</div>
      <div class="iso-title-line">
        <span>Isometric Floorplan</span>
        <span class="store-chip">{safe_label} · {safe_store}</span>
      </div>
    </div>
    <div class="layer-bar" role="tablist" aria-label="Twin layers">{layer_buttons}</div>
  </div>
  <div class="iso-main">
    <div class="iso-canvas">
      {svg_markup}
      <div class="iso-legend">
        <span><i class="legend-dot" style="background:#14b8a6"></i>Healthy</span>
        <span><i class="legend-dot" style="background:#f59e0b"></i>Fill &gt;85%</span>
        <span><i class="legend-dot" style="background:#fb923c"></i>Near &lt;5d</span>
        <span><i class="legend-dot" style="background:#ef4444"></i>AUDIT_HOLD</span>
        <span><i class="legend-dot" style="border:1px dashed #475569;background:transparent"></i>Empty</span>
      </div>
    </div>
    <aside class="inspector" id="inspector">{inspector_html}</aside>
  </div>
</div>
<script type="application/json" id="twin-data">{payload_json}</script>
<script>{_COMPONENT_JS}</script>
</body>
</html>
"""

