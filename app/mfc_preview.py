"""Auto-plug-in data layer for Module 1 & Module 2 of the Control Tower.

Module 1 (Dark Store 3D Slotting & Put-Away) and Module 2 (Phantom Inventory
Radar & Audit Queue) are being built out in ``src/``. The dashboard must be able
to demo both *today* and then switch to the real engine the moment it writes its
parquet contracts, without a UI code change.

The loader follows one simple rule:

* if **all four** Module 1/2 contracts exist under ``paths.outputs_dir``, load
  them verbatim and report ``source="live"``;
* otherwise deterministically rebuild schema-matched Belagavi preview frames
  from the active store/SKU universe, ``forecasts.parquet`` and the FEFO
  ``lp_dispatch`` plan, and report ``source="preview"``.

Preview generation is seeded with ``random_seed=42`` so every rerun (and every
reviewer) sees exactly the same warehouse, bins and audit queue.

The module is deliberately presentation/data only: it never writes parquet
files and never mutates ``src/`` state.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Any, Iterable, Mapping

import pandas as pd

try:  # Imported both by Streamlit and by ad-hoc scripts.
    from belagavi_metadata import PRODUCT_CATALOG, map_products
except ImportError:  # pragma: no cover - only hit when run from another cwd
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from belagavi_metadata import PRODUCT_CATALOG, map_products


# ---------------------------------------------------------------------------
# Contract names & preview constants
# ---------------------------------------------------------------------------
SLOTTING_FILE = "slotting_plan.parquet"
PUTAWAY_FILE = "putaway_instructions.parquet"
PHANTOM_FILE = "phantom_risk.parquet"
CYCLE_COUNT_FILE = "cycle_count_queue.parquet"

MODULE_FILES: tuple[str, ...] = (
    SLOTTING_FILE,
    PUTAWAY_FILE,
    PHANTOM_FILE,
    CYCLE_COUNT_FILE,
)

RACKS: tuple[str, ...] = ("R1", "R2", "R3", "R4")
BAYS: tuple[int, ...] = (1, 2)
TIERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)

#: Rack-tier types, top of the rack last. Tier 6 is intentionally left empty in
#: the preview so put-away always has a real TOP_OVERFLOW bin available.
TIER_TYPES: dict[int, str] = {
    1: "JUMBO_FLOOR",
    2: "GROUND_PICK",
    3: "MID_REACH",
    4: "HIGH_REACH",
    5: "UPPER_REACH",
    6: "TOP_OVERFLOW",
}

#: Physical 3D unit capacity of one bin, by tier. TOP_OVERFLOW bins are large
#: enough to absorb a full inbound truck leg for a single SKU.
TIER_CAPACITY: dict[int, int] = {
    1: 380,
    2: 320,
    3: 280,
    4: 240,
    5: 200,
    6: 480,
}

#: A dark-store "pick" is an order line, not a single unit. Converting forecast
#: units into pick events keeps the Poisson zero-sale probability meaningful for
#: high-velocity FMCG (e.g. 60 units/day ≈ 3.3 picks/day).
PICK_SIZE_UNITS = 18.0

AUDIT_RISK_THRESHOLD = 0.85
PREVIEW_SEED = 42

#: Look-alike families that must never sit in adjacent bins.
SEPARATED_FAMILIES: dict[str, float] = {
    "parle-g": 1.0,
    "maggi": 1.0,
    "tata salt": 1.0,
}

#: Same-brand variants that may be adjacent but still read as swap risks.
SIMILAR_FAMILIES: dict[str, float] = {
    "amul": 0.9,
    "lay's": 0.9,
    "lays": 0.9,
}

HEAVY_KEYWORDS: tuple[str, ...] = ("atta", "oil")
LIGHT_KEYWORDS: tuple[str, ...] = ("lay's", "lays")


@dataclass(frozen=True)
class MFCModuleData:
    """All Module 1 + Module 2 frames plus provenance metadata."""

    source: str
    outputs_dir: Path
    slotting_plan: pd.DataFrame
    putaway_instructions: pd.DataFrame
    phantom_risk: pd.DataFrame
    cycle_count_queue: pd.DataFrame
    missing_files: tuple[str, ...] = ()
    detail: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_live(self) -> bool:
        return self.source == "live"

    @property
    def badge(self) -> str:
        return "Live Module 1 Output" if self.is_live else "Schema-Matched Preview"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _as_str(value: Any) -> str:
    return "" if value is None else str(value)


def _family_key(name: str) -> str | None:
    lowered = name.strip().lower()
    for family in (*SEPARATED_FAMILIES, *SIMILAR_FAMILIES):
        if lowered.startswith(family):
            return family
    return None


def _product_similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    """Return a 0–1 look-alike score used for the bin confusion heatmap."""

    if not left["sku_id"] or not right["sku_id"]:
        return 0.0
    left_family = left["family_key"]
    right_family = right["family_key"]
    if left_family and left_family == right_family:
        return SEPARATED_FAMILIES.get(
            left_family, SIMILAR_FAMILIES.get(left_family, 0.9)
        )
    if left["category"] == right["category"]:
        return 0.35
    return 0.0


def _neighbor_bin_ids(
    store_id: str, rack_id: str, tier: int, bay: int
) -> list[str]:
    """Chebyshev-adjacent slots (same rack, neighbouring tier or bay)."""

    neighbors: list[str] = []
    for tier_offset in (-1, 0, 1):
        for bay_offset in (-1, 0, 1):
            if tier_offset == 0 and bay_offset == 0:
                continue
            neighbor_tier = tier + tier_offset
            neighbor_bay = bay + bay_offset
            if neighbor_tier in TIERS and neighbor_bay in BAYS:
                neighbors.append(
                    _bin_id(store_id, rack_id, neighbor_tier, neighbor_bay)
                )
    return neighbors


def _physical_neighbor_bin_ids(
    store_id: str, rack_id: str, tier: int, bay: int
) -> list[str]:
    """Aisle-aware neighbours, including the seam between two racks.

    Racks stand side by side, so ``R2`` bay 2 physically touches ``R3`` bay 1 at
    the same tier. Look-alike families must not be split across that seam
    either, or a picker can grab the wrong pack without walking anywhere.
    """

    neighbors = set(_neighbor_bin_ids(store_id, rack_id, tier, bay))
    rack_index = RACKS.index(rack_id)
    column = rack_index * len(BAYS) + (bay - 1)
    for neighbour_rack_index in (rack_index - 1, rack_index + 1):
        if not 0 <= neighbour_rack_index < len(RACKS):
            continue
        neighbour_rack = RACKS[neighbour_rack_index]
        for neighbour_bay in BAYS:
            neighbour_column = (
                neighbour_rack_index * len(BAYS) + (neighbour_bay - 1)
            )
            if abs(neighbour_column - column) <= 1:
                neighbors.add(
                    _bin_id(store_id, neighbour_rack, tier, neighbour_bay)
                )
    neighbors.discard(_bin_id(store_id, rack_id, tier, bay))
    return sorted(neighbors)


def _bin_id(store_id: str, rack_id: str, tier: int, bay: int) -> str:
    return f"{store_id}-{rack_id}-T{tier}-B{bay}"


def _phantom_score(
    expected_daily_demand: float,
    days_since_last_pick: float,
    inf_count_24h: int,
    neighbor_confusion: float,
) -> float:
    """Blend the phantom-inventory evidence into a calibrated 0–1 score.

    The score is deliberately *explainable*: every input maps to one additive
    term, so the audit queue's ``top_reason`` can name the dominant evidence.
    """

    missed_picks = min(
        max(expected_daily_demand * days_since_last_pick, 0.0) / 3.0, 1.0
    )
    inf_signal = min(max(inf_count_24h, 0) / 2.0, 1.0)
    staleness = 1.0 - math.exp(-max(days_since_last_pick, 0.0) / 2.5)
    score = (
        0.38 * missed_picks
        + 0.36 * inf_signal
        + 0.14 * staleness
        + 0.12 * min(max(neighbor_confusion, 0.0), 1.0)
    )
    return float(min(max(score, 0.0), 1.0))


def _top_reason(
    p_zero: float,
    days_since_last_pick: float,
    inf_count_24h: int,
    neighbor_confusion: float,
) -> str:
    if inf_count_24h >= 3:
        return f"{inf_count_24h} INF flags in 24h"
    if p_zero <= 0.05 and days_since_last_pick >= 1.0:
        return f"0 picks in {days_since_last_pick:.1f} days (p={p_zero:.3f})"
    if neighbor_confusion >= 0.6:
        return "High adjacent swap risk"
    if days_since_last_pick >= 1.5:
        return f"{days_since_last_pick:.1f} days since last pick"
    return "Within expected pick cadence"


def _lookup_prices(
    sales_history: pd.DataFrame | None,
    sku_ids: list[str],
    rng: Random,
) -> dict[str, float]:
    prices: dict[str, float] = {}
    if sales_history is not None and not sales_history.empty:
        if {"sku_id", "unit_price"}.issubset(sales_history.columns):
            means = (
                sales_history.assign(sku_id=sales_history["sku_id"].astype(str))
                .groupby("sku_id")["unit_price"]
                .mean()
            )
            prices.update({str(k): float(v) for k, v in means.items()})
    for sku_id in sku_ids:
        if sku_id not in prices or not math.isfinite(prices[sku_id]):
            prices[sku_id] = round(rng.uniform(9.0, 24.0), 2)
    return prices


def _demand_lookup(
    forecasts: pd.DataFrame | None,
    store_ids: list[str],
    sku_ids: list[str],
) -> dict[tuple[str, str], float]:
    lookup: dict[tuple[str, str], float] = {}
    if forecasts is not None and not forecasts.empty:
        frame = forecasts.copy()
        frame["store_id"] = frame["store_id"].astype(str)
        frame["sku_id"] = frame["sku_id"].astype(str)
        means = (
            frame.groupby(["store_id", "sku_id"])["p50"].mean().fillna(0.0)
        )
        lookup = {(str(s), str(k)): float(v) for (s, k), v in means.items()}
    for store_id in store_ids:
        for sku_id in sku_ids:
            lookup.setdefault((store_id, sku_id), 35.0)
    return lookup


def _product_profiles(sku_ids: list[str]) -> dict[str, dict[str, Any]]:
    catalogue = map_products(sku_ids)
    known_products = {product.name: product for product in PRODUCT_CATALOG}
    profiles: dict[str, dict[str, Any]] = {}
    for sku_id in sku_ids:
        product = catalogue.get(sku_id)
        name = product.name if product is not None else f"FMCG SKU {sku_id}"
        category = "Assorted"
        if product is not None and product.category:
            category = product.category
        elif name in known_products:
            category = known_products[name].category
        lowered = name.lower()
        family_key = _family_key(name)
        if any(keyword in lowered for keyword in HEAVY_KEYWORDS):
            role = "heavy"
        elif any(keyword in lowered for keyword in LIGHT_KEYWORDS):
            role = "light"
        else:
            role = "standard"
        profiles[sku_id] = {
            "sku_id": sku_id,
            "name": name,
            "category": category,
            "family_key": family_key,
            "role": role,
        }
    return profiles


# ---------------------------------------------------------------------------
# Preview generation — Module 1 slotting
# ---------------------------------------------------------------------------
def _build_bins(store_id: str) -> list[dict[str, Any]]:
    return [
        {
            "store_id": store_id,
            "bin_id": _bin_id(store_id, rack_id, tier, bay),
            "rack_id": rack_id,
            "bay": bay,
            "tier": tier,
            "bin_type": TIER_TYPES[tier],
            "max_unit_capacity": TIER_CAPACITY[tier],
            "sku_id": "",
            "assigned_qty": 0,
            "days_to_expiry": None,
        }
        for rack_id in RACKS
        for tier in TIERS
        for bay in BAYS
    ]


def _preferred_tiers(profile: Mapping[str, Any]) -> tuple[int, ...]:
    if profile["role"] == "heavy":
        return (1, 2)
    if profile["role"] == "light":
        return (5,)
    return (2, 3, 4)


def _placement_priority(profile: Mapping[str, Any]) -> tuple[int, str]:
    if profile["role"] == "heavy":
        group = 0
    elif profile["family_key"] in SEPARATED_FAMILIES:
        group = 1
    elif profile["role"] == "light":
        group = 2
    else:
        group = 3
    return group, profile["sku_id"]


def _slot_store(
    store_id: str,
    profiles: Mapping[str, Mapping[str, Any]],
    rng: Random,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Assign every SKU to exactly one primary bin (1 bin = 1 SKU)."""

    bins = _build_bins(store_id)
    occupied: dict[str, str] = {}
    rack_load: Counter[str] = Counter()

    ordered_skus = sorted(profiles.values(), key=_placement_priority)
    for profile in ordered_skus:
        sku_id = profile["sku_id"]
        preferred = _preferred_tiers(profile)
        center = sum(preferred) / len(preferred)

        candidates = [
            row
            for row in bins
            if row["bin_id"] not in occupied and row["tier"] in preferred
        ]

        def conflicts(row: dict[str, Any]) -> bool:
            family = profile["family_key"]
            if family not in SEPARATED_FAMILIES:
                return False
            for neighbor_id in _physical_neighbor_bin_ids(
                store_id, row["rack_id"], row["tier"], row["bay"]
            ):
                neighbor_sku = occupied.get(neighbor_id)
                if not neighbor_sku:
                    continue
                if profiles[neighbor_sku]["family_key"] == family:
                    return True
            return False

        valid = [row for row in candidates if not conflicts(row)]
        if not valid:
            valid = [
                row
                for row in bins
                if row["bin_id"] not in occupied and not conflicts(row)
            ]
        if not valid:
            valid = [row for row in bins if row["bin_id"] not in occupied]

        valid.sort(
            key=lambda row: (
                rack_load[row["rack_id"]],
                abs(row["tier"] - center),
                row["bay"],
                row["rack_id"],
            )
        )
        shortlist = valid[: min(3, len(valid))]
        chosen = shortlist[rng.randrange(len(shortlist))]
        occupied[chosen["bin_id"]] = sku_id
        rack_load[chosen["rack_id"]] += 1

    return bins, occupied


def _neighbor_confusion(
    store_id: str,
    bins: list[dict[str, Any]],
    occupied: Mapping[str, str],
    profiles: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for row in bins:
        sku_id = occupied.get(row["bin_id"])
        if not sku_id:
            scores[row["bin_id"]] = 0.0
            continue
        best = 0.0
        for neighbor_id in _neighbor_bin_ids(
            store_id, row["rack_id"], row["tier"], row["bay"]
        ):
            neighbor_sku = occupied.get(neighbor_id)
            if not neighbor_sku:
                continue
            best = max(
                best,
                _product_similarity(profiles[sku_id], profiles[neighbor_sku]),
            )
        scores[row["bin_id"]] = round(best, 2)
    return scores


def _build_slotting_preview(
    store_ids: list[str],
    sku_ids: list[str],
    demand: Mapping[tuple[str, str], float],
    rng: Random,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    profiles = _product_profiles(sku_ids)
    rows: list[dict[str, Any]] = []
    placements: dict[str, dict[str, Any]] = {}

    for store_id in store_ids:
        bins, occupied = _slot_store(store_id, profiles, rng)
        confusion = _neighbor_confusion(store_id, bins, occupied, profiles)
        placements[store_id] = {
            "bins": bins,
            "occupied": occupied,
            "confusion": confusion,
        }

        occupied_bins = [row for row in bins if row["bin_id"] in occupied]
        near_expiry_ids = {
            occupied_bins[index]["bin_id"]
            for index in rng.sample(
                range(len(occupied_bins)), k=min(2, len(occupied_bins))
            )
        }
        # Guarantee a couple of amber "high fill" bins per store so the
        # utilisation legend is visible in every MFC, not just dense ones.
        high_fill_candidates = [
            row["bin_id"]
            for row in occupied_bins
            if row["bin_id"] not in near_expiry_ids
        ]
        high_fill_ids = set(
            rng.sample(
                high_fill_candidates, k=min(2, len(high_fill_candidates))
            )
        )

        for row in bins:
            sku_id = occupied.get(row["bin_id"], "")
            capacity = int(row["max_unit_capacity"])
            if sku_id:
                daily_units = float(demand.get((store_id, sku_id), 35.0))
                coverage_days = rng.uniform(0.9, 2.9)
                assigned = int(
                    min(capacity, max(10.0, round(daily_units * coverage_days)))
                )
                if row["bin_id"] in high_fill_ids:
                    assigned = max(
                        assigned,
                        int(round(capacity * rng.uniform(0.88, 0.97))),
                    )
                if row["bin_id"] in near_expiry_ids:
                    days_to_expiry = rng.randint(2, 4)
                else:
                    days_to_expiry = rng.randint(8, 55)
            else:
                assigned = 0
                days_to_expiry = None

            fill_rate = 100.0 * assigned / capacity if capacity else 0.0
            rows.append(
                {
                    "store_id": store_id,
                    "bin_id": row["bin_id"],
                    "rack_id": row["rack_id"],
                    "bay": int(row["bay"]),
                    "tier": int(row["tier"]),
                    "bin_type": row["bin_type"],
                    "sku_id": sku_id,
                    "max_unit_capacity": capacity,
                    "assigned_qty": assigned,
                    "fill_rate_pct": round(fill_rate, 1),
                    "days_to_expiry": days_to_expiry,
                    "neighbor_confusion_score": confusion.get(row["bin_id"], 0.0),
                    "audit_hold": False,
                }
            )

    return pd.DataFrame(rows), placements


# ---------------------------------------------------------------------------
# Preview generation — Module 2 phantom risk & audit queue
# ---------------------------------------------------------------------------
def _build_phantom_preview(
    slotting: pd.DataFrame,
    demand: Mapping[tuple[str, str], float],
    prices: Mapping[str, float],
    rng: Random,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    occupied = slotting[slotting["sku_id"].astype(str).str.len() > 0]

    for store_id, store_bins in occupied.groupby("store_id", sort=True):
        store_id = str(store_id)
        records = store_bins.to_dict("records")
        critical_count = rng.randint(2, 3)
        critical_indexes = set(
            rng.sample(range(len(records)), k=min(critical_count, len(records)))
        )

        for index, row in enumerate(records):
            sku_id = _as_str(row["sku_id"])
            daily_units = float(demand.get((store_id, sku_id), 35.0))
            expected_daily_demand = max(0.25, daily_units / PICK_SIZE_UNITS)
            neighbor_confusion = float(row.get("neighbor_confusion_score", 0.0))

            if index in critical_indexes:
                inf_count_24h = int(rng.choice([2, 3]))
                days_since_last_pick = round(rng.uniform(1.8, 4.2), 1)
                score = _phantom_score(
                    expected_daily_demand,
                    days_since_last_pick,
                    inf_count_24h,
                    neighbor_confusion,
                )
                # Escalate the (still realistic) no-pick streak until the bin
                # is a genuine AUDIT_HOLD candidate. This guarantees the
                # 2–3 flagged bins per store the closed-loop demo relies on.
                while (
                    score < AUDIT_RISK_THRESHOLD + 0.005
                    and days_since_last_pick < 14
                ):
                    days_since_last_pick = round(days_since_last_pick + 0.3, 1)
                    score = _phantom_score(
                        expected_daily_demand,
                        days_since_last_pick,
                        inf_count_24h,
                        neighbor_confusion,
                    )
            else:
                inf_count_24h = 1 if rng.random() < 0.3 else 0
                days_since_last_pick = round(rng.uniform(0.05, 2.2), 1)
                score = _phantom_score(
                    expected_daily_demand,
                    days_since_last_pick,
                    inf_count_24h,
                    neighbor_confusion,
                )

            p_zero = math.exp(-expected_daily_demand * days_since_last_pick)
            flag_audit_hold = bool(score >= AUDIT_RISK_THRESHOLD)
            unit_price = float(prices.get(sku_id, 15.0))
            revenue_at_risk = score * expected_daily_demand * unit_price
            rows.append(
                {
                    "store_id": store_id,
                    "bin_id": _as_str(row["bin_id"]),
                    "sku_id": sku_id,
                    "book_stock": int(row["assigned_qty"]),
                    "expected_daily_demand": round(expected_daily_demand, 2),
                    "days_since_last_pick": days_since_last_pick,
                    "zero_sale_prob": round(p_zero, 6),
                    "inf_count_24h": inf_count_24h,
                    "neighbor_confusion_score": neighbor_confusion,
                    "unit_price": round(unit_price, 2),
                    "phantom_risk_score": round(score, 3),
                    "revenue_at_risk": round(revenue_at_risk, 2),
                    "flag_audit_hold": flag_audit_hold,
                    "top_reason": _top_reason(
                        p_zero,
                        days_since_last_pick,
                        inf_count_24h,
                        neighbor_confusion,
                    ),
                }
            )

    phantom = pd.DataFrame(rows, columns=PHANTOM_COLUMNS)
    if phantom.empty:
        return phantom
    return phantom.sort_values(
        ["store_id", "revenue_at_risk"], ascending=[True, False]
    ).reset_index(drop=True)


def _build_cycle_queue(phantom: pd.DataFrame) -> pd.DataFrame:
    if phantom.empty:
        return pd.DataFrame(columns=CYCLE_COUNT_COLUMNS)

    queue = phantom.sort_values(
        ["store_id", "revenue_at_risk", "phantom_risk_score"],
        ascending=[True, False, False],
    ).copy()
    queue["priority_rank"] = (
        queue.groupby("store_id").cumcount() + 1
    ).astype("int64")
    columns = [
        "store_id",
        "priority_rank",
        "bin_id",
        "sku_id",
        "book_stock",
        "expected_daily_demand",
        "days_since_last_pick",
        "zero_sale_prob",
        "inf_count_24h",
        "phantom_risk_score",
        "revenue_at_risk",
        "neighbor_confusion_score",
        "top_reason",
        "flag_audit_hold",
    ]
    return queue[columns].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Put-away routing (shared by the preview file and the interactive panel)
# ---------------------------------------------------------------------------
def _empty_overflow_bins(
    store_slotting: pd.DataFrame,
    reserved_bins: Iterable[str],
    locked_bins: Iterable[str],
) -> list[dict[str, Any]]:
    reserved = {str(item) for item in reserved_bins}
    locked = {str(item) for item in locked_bins}
    empty = store_slotting[
        (store_slotting["sku_id"].astype(str).str.len() == 0)
        & (~store_slotting["bin_id"].astype(str).isin(reserved))
        & (~store_slotting["bin_id"].astype(str).isin(locked))
    ]
    if empty.empty:
        return []
    # TOP_OVERFLOW first, then work down the rack; single-SKU purity is
    # preserved because only genuinely empty bins are eligible.
    ordered = empty.sort_values(
        ["tier", "rack_id", "bay"], ascending=[False, True, True]
    )
    return ordered.to_dict("records")


def route_putaway(
    slotting_plan: pd.DataFrame,
    store_id: str,
    sku_id: str,
    incoming_qty: int | float,
    *,
    locked_bins: Iterable[str] | None = None,
    reserved_bins: Iterable[str] = (),
) -> dict[str, Any]:
    """Route an incoming shipment to a primary bin and (if needed) overflow.

    Purity guarantee: overflow is only ever placed in a bin with no SKU
    assigned. If the primary bin is on ``AUDIT_HOLD`` it cannot receive stock,
    so the whole quantity is routed to overflow.
    """

    store_id = str(store_id)
    sku_id = str(sku_id)
    incoming = max(int(round(float(incoming_qty))), 0)
    store_rows = slotting_plan[
        slotting_plan["store_id"].astype(str) == store_id
    ]
    primary_rows = store_rows[store_rows["sku_id"].astype(str) == sku_id]

    locked = (
        set(str(item) for item in locked_bins)
        if locked_bins is not None
        else set(
            store_rows.loc[
                store_rows["audit_hold"].astype(bool), "bin_id"
            ].astype(str)
        )
    )

    result: dict[str, Any] = {
        "store_id": store_id,
        "sku_id": sku_id,
        "incoming_qty": incoming,
        "primary_bin_id": None,
        "primary_bin_type": None,
        "primary_qty": 0,
        "primary_remaining": 0,
        "audit_hold_blocked": False,
        "overflow_blocked_flag": False,
        "block_reason": "",
        "overflow_bin_id": None,
        "overflow_bin_type": None,
        "overflow_qty": 0,
        "overflow_capacity": 0,
        "unplaced_qty": 0,
        "single_sku_purity": True,
        "message": "",
    }

    if primary_rows.empty:
        result["message"] = f"{sku_id} has no slotted primary bin in {store_id}."
        result["unplaced_qty"] = incoming
        return result

    primary = primary_rows.iloc[0]
    primary_bin_id = str(primary["bin_id"])
    capacity = int(primary["max_unit_capacity"])
    assigned = int(primary["assigned_qty"])
    remaining = max(capacity - assigned, 0)
    is_locked = primary_bin_id in locked

    result.update(
        {
            "primary_bin_id": primary_bin_id,
            "primary_bin_type": _as_str(primary["bin_type"]),
            "primary_remaining": remaining,
            "audit_hold_blocked": is_locked,
        }
    )

    if is_locked:
        result["overflow_blocked_flag"] = True
        result["block_reason"] = "Primary bin is on AUDIT_HOLD"
    elif incoming <= remaining:
        result["primary_qty"] = incoming
        result["message"] = (
            f"{incoming:,} units fit in the primary bin "
            f"({remaining:,} units remaining)."
        )
        return result
    else:
        result["primary_qty"] = remaining
        result["overflow_blocked_flag"] = True
        result["block_reason"] = (
            f"Incoming {incoming:,} units exceed the "
            f"{remaining:,} remaining 3D capacity"
        )

    overflow_qty = incoming - int(result["primary_qty"])
    if overflow_qty <= 0:
        result["message"] = "Primary capacity absorbed the full shipment."
        return result

    overflow_bins = _empty_overflow_bins(store_rows, reserved_bins, locked)
    if not overflow_bins:
        result["unplaced_qty"] = overflow_qty
        result["message"] = (
            "No empty overflow bin remains — stock stays in the inbound dock."
        )
        return result

    overflow = overflow_bins[0]
    overflow_bin_id = str(overflow["bin_id"])
    overflow_capacity = int(overflow["max_unit_capacity"])
    placed = min(overflow_qty, overflow_capacity)
    result.update(
        {
            "overflow_bin_id": overflow_bin_id,
            "overflow_bin_type": _as_str(overflow["bin_type"]),
            "overflow_qty": placed,
            "overflow_capacity": overflow_capacity,
            "unplaced_qty": overflow_qty - placed,
            "single_sku_purity": True,
        }
    )
    result["message"] = (
        f"{placed:,} units routed to empty overflow bin "
        f"{overflow_bin_id} (single-SKU purity preserved)."
    )
    return result


def _build_putaway_preview(
    slotting: pd.DataFrame,
    lp_dispatch: pd.DataFrame | None,
) -> pd.DataFrame:
    if lp_dispatch is None or lp_dispatch.empty:
        return pd.DataFrame(columns=PUTAWAY_COLUMNS)

    dispatch = lp_dispatch.copy()
    dispatch["store_id"] = dispatch["store_id"].astype(str)
    dispatch["sku_id"] = dispatch["sku_id"].astype(str)
    grouped = (
        dispatch.groupby(["store_id", "sku_id"], as_index=False)["ship_qty"]
        .sum()
        .sort_values(["store_id", "ship_qty"], ascending=[True, False])
    )

    rows: list[dict[str, Any]] = []
    for store_id, store_group in grouped.groupby("store_id", sort=True):
        reserved: set[str] = set()
        for record in store_group.itertuples(index=False):
            routed = route_putaway(
                slotting,
                str(store_id),
                str(record.sku_id),
                float(record.ship_qty),
                reserved_bins=reserved,
            )
            if routed["overflow_bin_id"]:
                reserved.add(str(routed["overflow_bin_id"]))
            rows.append(
                {
                    "store_id": str(store_id),
                    "sku_id": str(record.sku_id),
                    "incoming_qty": int(round(float(record.ship_qty))),
                    "primary_bin_id": routed["primary_bin_id"],
                    "primary_qty": routed["primary_qty"],
                    "overflow_blocked_flag": routed["overflow_blocked_flag"],
                    "overflow_bin_id": routed["overflow_bin_id"],
                    "overflow_qty": routed["overflow_qty"],
                    "unplaced_qty": routed["unplaced_qty"],
                    "audit_hold_blocked": routed["audit_hold_blocked"],
                    "single_sku_purity": routed["single_sku_purity"],
                }
            )

    return pd.DataFrame(rows, columns=PUTAWAY_COLUMNS)


PUTAWAY_COLUMNS: list[str] = [
    "store_id",
    "sku_id",
    "incoming_qty",
    "primary_bin_id",
    "primary_qty",
    "overflow_blocked_flag",
    "overflow_bin_id",
    "overflow_qty",
    "unplaced_qty",
    "audit_hold_blocked",
    "single_sku_purity",
]

SLOTTING_COLUMNS: list[str] = [
    "store_id",
    "bin_id",
    "rack_id",
    "bay",
    "tier",
    "bin_type",
    "sku_id",
    "max_unit_capacity",
    "assigned_qty",
    "fill_rate_pct",
    "days_to_expiry",
    "neighbor_confusion_score",
    "audit_hold",
]

PHANTOM_COLUMNS: list[str] = [
    "store_id",
    "bin_id",
    "sku_id",
    "book_stock",
    "expected_daily_demand",
    "days_since_last_pick",
    "zero_sale_prob",
    "inf_count_24h",
    "neighbor_confusion_score",
    "unit_price",
    "phantom_risk_score",
    "revenue_at_risk",
    "flag_audit_hold",
    "top_reason",
]

CYCLE_COUNT_COLUMNS: list[str] = [
    "store_id",
    "priority_rank",
    "bin_id",
    "sku_id",
    "book_stock",
    "expected_daily_demand",
    "days_since_last_pick",
    "zero_sale_prob",
    "inf_count_24h",
    "phantom_risk_score",
    "revenue_at_risk",
    "neighbor_confusion_score",
    "top_reason",
    "flag_audit_hold",
]


# ---------------------------------------------------------------------------
# Public generation entry point
# ---------------------------------------------------------------------------
def generate_preview(
    store_ids: Iterable[str],
    sku_ids: Iterable[str],
    forecasts: pd.DataFrame | None = None,
    lp_dispatch: pd.DataFrame | None = None,
    sales_history: pd.DataFrame | None = None,
    *,
    seed: int = PREVIEW_SEED,
    outputs_dir: Path | str = Path("data/outputs"),
) -> MFCModuleData:
    """Deterministically build the four Module 1/2 preview frames."""

    stores = sorted({str(store_id) for store_id in store_ids})
    skus = sorted({str(sku_id) for sku_id in sku_ids})
    if not stores or not skus:
        raise ValueError("store_ids and sku_ids must both be non-empty")

    rng = Random(seed)
    demand = _demand_lookup(forecasts, stores, skus)
    prices = _lookup_prices(sales_history, skus, rng)

    slotting, placements = _build_slotting_preview(stores, skus, demand, rng)
    phantom = _build_phantom_preview(slotting, demand, prices, rng)

    if not phantom.empty:
        flagged = set(
            phantom.loc[
                phantom["flag_audit_hold"].astype(bool), "bin_id"
            ].astype(str)
        )
        slotting["audit_hold"] = slotting["bin_id"].astype(str).isin(flagged)

    queue = _build_cycle_queue(phantom)
    putaway = _build_putaway_preview(slotting, lp_dispatch)

    return MFCModuleData(
        source="preview",
        outputs_dir=Path(outputs_dir),
        slotting_plan=slotting[SLOTTING_COLUMNS].reset_index(drop=True),
        putaway_instructions=putaway,
        phantom_risk=phantom[PHANTOM_COLUMNS].reset_index(drop=True),
        cycle_count_queue=queue,
        missing_files=MODULE_FILES,
        detail=(
            "Real Module 1/2 parquet contracts were not found; showing the "
            f"deterministic Belagavi preview (seed={seed})."
        ),
        metadata={
            "seed": seed,
            "stores": len(stores),
            "skus": len(skus),
            "bins_per_store": len(RACKS) * len(TIERS) * len(BAYS),
            "placements": {
                store: {
                    "bins": len(data["bins"]),
                    "occupied": len(data["occupied"]),
                }
                for store, data in placements.items()
            },
        },
    )


# ---------------------------------------------------------------------------
# Live parquet loading & schema normalisation
# ---------------------------------------------------------------------------
def _coerce_bool(series: pd.Series) -> pd.Series:
    """Accept real booleans, 0/1 numbers and common truthy strings."""

    def _to_bool(value: Any) -> bool:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y", "t"}
        try:
            if pd.isna(value):
                return False
        except (TypeError, ValueError):
            pass
        return bool(value)

    return series.map(_to_bool).astype(bool)


def _normalise_slotting(frame: pd.DataFrame) -> pd.DataFrame:
    slotting = frame.copy()
    slotting.columns = [str(column) for column in slotting.columns]
    if "store_id" not in slotting.columns:
        slotting["store_id"] = (
            slotting["bin_id"].astype(str).str.split("-").str[0]
        )
    if "bay" not in slotting.columns:
        slotting["bay"] = (
            slotting["bin_id"]
            .astype(str)
            .str.extract(r"-B(\d+)$", expand=False)
            .fillna(1)
        )
    missing = set(SLOTTING_COLUMNS).difference(slotting.columns)
    if missing:
        raise ValueError(f"slotting_plan.parquet missing columns: {sorted(missing)}")

    slotting["store_id"] = slotting["store_id"].astype(str)
    slotting["bin_id"] = slotting["bin_id"].astype(str)
    slotting["rack_id"] = slotting["rack_id"].astype(str)
    slotting["bin_type"] = slotting["bin_type"].astype(str)
    slotting["sku_id"] = slotting["sku_id"].fillna("").astype(str)
    for column in ("bay", "tier", "max_unit_capacity", "assigned_qty"):
        slotting[column] = pd.to_numeric(slotting[column], errors="coerce").fillna(0).astype("int64")
    for column in (
        "fill_rate_pct",
        "neighbor_confusion_score",
    ):
        slotting[column] = pd.to_numeric(slotting[column], errors="coerce").fillna(0.0)
    slotting["days_to_expiry"] = pd.to_numeric(
        slotting["days_to_expiry"], errors="coerce"
    )
    slotting["audit_hold"] = _coerce_bool(slotting["audit_hold"])
    return slotting[SLOTTING_COLUMNS]


def _normalise_phantom(frame: pd.DataFrame) -> pd.DataFrame:
    phantom = frame.copy()
    phantom.columns = [str(column) for column in phantom.columns]
    if "store_id" not in phantom.columns:
        phantom["store_id"] = (
            phantom["bin_id"].astype(str).str.split("-").str[0]
        )
    for column, default in (
        ("neighbor_confusion_score", 0.0),
        ("unit_price", 15.0),
    ):
        if column not in phantom.columns:
            phantom[column] = default
    if "top_reason" not in phantom.columns:
        phantom["top_reason"] = ""
    missing = set(PHANTOM_COLUMNS).difference(phantom.columns)
    if missing:
        raise ValueError(f"phantom_risk.parquet missing columns: {sorted(missing)}")

    phantom["store_id"] = phantom["store_id"].astype(str)
    phantom["bin_id"] = phantom["bin_id"].astype(str)
    phantom["sku_id"] = phantom["sku_id"].astype(str)
    phantom["top_reason"] = phantom["top_reason"].fillna("").astype(str)
    for column in ("book_stock", "inf_count_24h"):
        phantom[column] = pd.to_numeric(phantom[column], errors="coerce").fillna(0).astype("int64")
    for column in (
        "expected_daily_demand",
        "days_since_last_pick",
        "zero_sale_prob",
        "neighbor_confusion_score",
        "unit_price",
        "phantom_risk_score",
        "revenue_at_risk",
    ):
        phantom[column] = pd.to_numeric(phantom[column], errors="coerce").fillna(0.0)
    phantom["flag_audit_hold"] = _coerce_bool(phantom["flag_audit_hold"])
    return phantom[PHANTOM_COLUMNS]


def _normalise_putaway(frame: pd.DataFrame) -> pd.DataFrame:
    putaway = frame.copy()
    putaway.columns = [str(column) for column in putaway.columns]
    for column in ("overflow_blocked_flag", "audit_hold_blocked", "single_sku_purity"):
        if column in putaway.columns:
            putaway[column] = _coerce_bool(putaway[column])
    return putaway


def _normalise_queue(frame: pd.DataFrame) -> pd.DataFrame:
    queue = frame.copy()
    queue.columns = [str(column) for column in queue.columns]
    optional_defaults: dict[str, Any] = {
        "neighbor_confusion_score": 0.0,
        "top_reason": "",
    }
    for column, default in optional_defaults.items():
        if column not in queue.columns:
            queue[column] = default
    if "flag_audit_hold" not in queue.columns:
        queue["flag_audit_hold"] = (
            pd.to_numeric(queue["phantom_risk_score"], errors="coerce").fillna(0.0)
            >= AUDIT_RISK_THRESHOLD
        )
    if "priority_rank" not in queue.columns:
        queue["priority_rank"] = (
            queue.sort_values(
                ["store_id", "revenue_at_risk"], ascending=[True, False]
            )
            .groupby("store_id")
            .cumcount()
            + 1
        )
        queue["priority_rank"] = queue["priority_rank"].fillna(0).astype("int64")
    missing = set(CYCLE_COUNT_COLUMNS).difference(queue.columns)
    if missing:
        raise ValueError(
            f"cycle_count_queue.parquet missing columns: {sorted(missing)}"
        )
    queue["store_id"] = queue["store_id"].astype(str)
    queue["bin_id"] = queue["bin_id"].astype(str)
    queue["sku_id"] = queue["sku_id"].astype(str)
    queue["top_reason"] = queue["top_reason"].fillna("").astype(str)
    for column in ("priority_rank", "book_stock", "inf_count_24h"):
        queue[column] = pd.to_numeric(queue[column], errors="coerce").fillna(0).astype("int64")
    for column in (
        "expected_daily_demand",
        "days_since_last_pick",
        "zero_sale_prob",
        "phantom_risk_score",
        "revenue_at_risk",
        "neighbor_confusion_score",
    ):
        queue[column] = pd.to_numeric(queue[column], errors="coerce").fillna(0.0)
    queue["flag_audit_hold"] = _coerce_bool(queue["flag_audit_hold"])
    return queue[CYCLE_COUNT_COLUMNS]


def load_module_data(
    config: Mapping[str, Any],
    *,
    store_ids: Iterable[str] | None = None,
    sku_ids: Iterable[str] | None = None,
    forecasts: pd.DataFrame | None = None,
    lp_dispatch: pd.DataFrame | None = None,
    sales_history: pd.DataFrame | None = None,
    seed: int = PREVIEW_SEED,
) -> MFCModuleData:
    """Load live Module 1/2 contracts, or build the deterministic preview.

    ``config`` is the parsed ``config.yaml`` mapping; the only key consumed is
    ``paths.outputs_dir`` (resolved relative to the project root).
    """

    outputs_dir = Path(str(config["paths"]["outputs_dir"]))
    if not outputs_dir.is_absolute():
        outputs_dir = Path(__file__).resolve().parents[1] / outputs_dir

    found = {
        name: (outputs_dir / name).exists() for name in MODULE_FILES
    }
    missing = tuple(name for name, exists in found.items() if not exists)

    if not missing:
        try:
            slotting = _normalise_slotting(
                pd.read_parquet(outputs_dir / SLOTTING_FILE)
            )
            putaway = _normalise_putaway(
                pd.read_parquet(outputs_dir / PUTAWAY_FILE)
            )
            phantom = _normalise_phantom(
                pd.read_parquet(outputs_dir / PHANTOM_FILE)
            )
            queue = _normalise_queue(
                pd.read_parquet(outputs_dir / CYCLE_COUNT_FILE)
            )
            return MFCModuleData(
                source="live",
                outputs_dir=outputs_dir,
                slotting_plan=slotting.reset_index(drop=True),
                putaway_instructions=putaway.reset_index(drop=True),
                phantom_risk=phantom.reset_index(drop=True),
                cycle_count_queue=queue.reset_index(drop=True),
                missing_files=(),
                detail=f"Loaded live Module 1/2 contracts from {outputs_dir}.",
                metadata={
                    "files": list(MODULE_FILES),
                    "bins": len(slotting),
                    "phantom_rows": len(phantom),
                },
            )
        except Exception as exc:  # pragma: no cover - defensive live path
            missing = MODULE_FILES
            fallback_reason = (
                f"Live contracts were present but failed schema validation: {exc}"
            )
    else:
        fallback_reason = (
            "Real Module 1/2 parquet contracts were not found; showing the "
            f"deterministic Belagavi preview (seed={seed})."
        )

    stores = sorted({str(item) for item in store_ids}) if store_ids is not None else []
    skus = sorted({str(item) for item in sku_ids}) if sku_ids is not None else []
    if (not stores or not skus) and forecasts is not None and not forecasts.empty:
        stores = stores or sorted(forecasts["store_id"].astype(str).unique())
        skus = skus or sorted(forecasts["sku_id"].astype(str).unique())
    if not stores or not skus:
        raise ValueError(
            "store_ids and sku_ids are required to build the Module 1/2 preview"
        )

    preview = generate_preview(
        stores,
        skus,
        forecasts=forecasts,
        lp_dispatch=lp_dispatch,
        sales_history=sales_history,
        seed=seed,
        outputs_dir=outputs_dir,
    )
    return MFCModuleData(
        source="preview",
        outputs_dir=outputs_dir,
        slotting_plan=preview.slotting_plan,
        putaway_instructions=preview.putaway_instructions,
        phantom_risk=preview.phantom_risk,
        cycle_count_queue=preview.cycle_count_queue,
        missing_files=missing,
        detail=fallback_reason,
        metadata=preview.metadata,
    )


__all__ = [
    "AUDIT_RISK_THRESHOLD",
    "BAYS",
    "CYCLE_COUNT_COLUMNS",
    "CYCLE_COUNT_FILE",
    "MFCModuleData",
    "MODULE_FILES",
    "PHANTOM_COLUMNS",
    "PHANTOM_FILE",
    "PUTAWAY_COLUMNS",
    "PUTAWAY_FILE",
    "RACKS",
    "SLOTTING_COLUMNS",
    "SLOTTING_FILE",
    "TIERS",
    "TIER_CAPACITY",
    "TIER_TYPES",
    "generate_preview",
    "load_module_data",
    "route_putaway",
]
