"""Auto-plug-in data layer for Module 1 & Module 2 of the Control Tower.

Module 1 (Dark Store 3D Slotting & Put-Away) and Module 2 (Phantom Inventory
Radar & Audit Queue) are being built out in ``src/``. The dashboard must be able
to demo both *today* and then switch to the real engine the moment it writes its
parquet contracts, without a UI code change.

The loader loads each module independently:

* Module 1 (slotting + put-away) goes live when both of its contracts exist
  under ``paths.outputs_dir`` and pass schema validation;
* Module 2 (phantom risk + cycle-count queue) goes live when both of its
  contracts exist under ``paths.outputs_dir`` and pass schema validation;
* whichever module is not live deterministically falls back to schema-matched
  Belagavi preview frames built from the active store/SKU universe,
  ``forecasts.parquet`` and the FEFO ``lp_dispatch`` plan.

Provenance is tracked per module (``module1_source`` / ``module2_source``);
the combined ``source`` is ``"live"`` when both are live, ``"preview"`` when
both are preview, and ``"partial"`` when only one module is live.

Preview generation is seeded with ``random_seed=42`` so every rerun (and every
reviewer) sees exactly the same warehouse, bins and audit queue.

The module is deliberately presentation/data only: it never writes parquet
files and never mutates ``src/`` state.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Any, Iterable, Mapping

import numpy as np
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
BENCHMARK_FILE = "phantom_benchmark.parquet"

MODULE1_FILES: tuple[str, ...] = (SLOTTING_FILE, PUTAWAY_FILE)
MODULE2_FILES: tuple[str, ...] = (PHANTOM_FILE, CYCLE_COUNT_FILE)
MODULE_FILES: tuple[str, ...] = MODULE1_FILES + MODULE2_FILES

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
    module1_source: str = "preview"
    module2_source: str = "preview"
    module1_detail: str = ""
    module2_detail: str = ""
    audit_effort_reduction_pct: float | None = None

    @property
    def is_live(self) -> bool:
        return self.source == "live"

    @property
    def is_partial(self) -> bool:
        return self.source == "partial"

    @property
    def module1_is_live(self) -> bool:
        return self.module1_source == "live"

    @property
    def module2_is_live(self) -> bool:
        return self.module2_source == "live"

    @property
    def slotting_source(self) -> str:
        return self.module1_source

    @property
    def phantom_source(self) -> str:
        return self.module2_source

    @property
    def slotting_is_live(self) -> bool:
        return self.module1_is_live

    @property
    def phantom_is_live(self) -> bool:
        return self.module2_is_live

    @property
    def module_sources(self) -> dict[str, str]:
        return {"module1": self.module1_source, "module2": self.module2_source}

    @property
    def badge(self) -> str:
        if self.is_live:
            return "Live Module 1 Output"
        if self.module1_is_live:
            return "Live Module 1 Output"
        if self.module2_is_live:
            return "Live Module 2 Output"
        return "Schema-Matched Preview"

    @property
    def module1_badge(self) -> str:
        return (
            "Live Module 1 Output"
            if self.module1_is_live
            else "Schema-Matched Preview"
        )

    @property
    def module2_badge(self) -> str:
        return (
            "Live Module 2 Output"
            if self.module2_is_live
            else "Schema-Matched Preview"
        )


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
        if len(occupied) >= len(bins):
            break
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


_STORE_ID_RE = re.compile(r"^(?:STORE|ST)[\s_-]*0*(\d+)$", re.IGNORECASE)
_SKU_ID_RE = re.compile(r"^SKU[\s_-]*0*(\d+)$", re.IGNORECASE)
_GRID_BIN_RE = re.compile(
    r"^(?:(?P<prefix>.+?)-)?R(?P<rack>\d+)-T(?P<tier>\d+)-B(?P<bay>\d+)$",
    re.IGNORECASE,
)
_BIN_PREFIX_RE = re.compile(
    r"^(?P<prefix>.+?)-(?:R\d+-T\d+-B\d+|BIN-\d+)$", re.IGNORECASE
)
_NUMERIC_BIN_RE = re.compile(r"(?:^|-)BIN[\s_-]*0*(\d+)$", re.IGNORECASE)


def _normalise_store_id(value: Any) -> str:
    """Map ``ST-01`` / ``STORE_01`` / ``ST001`` onto the core ``ST001`` form."""

    text = "" if value is None else str(value).strip()
    match = _STORE_ID_RE.match(text)
    if match:
        return f"ST{int(match.group(1)):03d}"
    return text


def _normalise_sku_id(value: Any) -> str:
    """Map ``SKU-00001`` / ``SKU_001`` / ``SKU001`` onto ``SKU001``."""

    text = "" if value is None else str(value).strip()
    match = _SKU_ID_RE.match(text)
    if match:
        return f"SKU{int(match.group(1)):03d}"
    return text


def _store_from_bin_id(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    match = _BIN_PREFIX_RE.match(text)
    if match and match.group("prefix"):
        return _normalise_store_id(match.group("prefix"))
    return ""


def _grid_bin_ids(store_id: str) -> list[str]:
    return [
        _bin_id(store_id, rack_id, tier, bay)
        for rack_id in RACKS
        for tier in TIERS
        for bay in BAYS
    ]


def _active_bin_catalog(
    store_id: str, active_bin_ids: set[str] | None = None
) -> list[str]:
    if active_bin_ids:
        prefix = f"{store_id}-"
        candidates = sorted(
            str(bin_id)
            for bin_id in active_bin_ids
            if str(bin_id).startswith(prefix)
        )
        if candidates:
            return candidates
    return _grid_bin_ids(store_id)


def _canonical_bin_id(
    raw_bin_id: Any,
    store_id: Any,
    active_bin_ids: set[str] | None = None,
) -> str:
    """Align a Module 2 bin onto the active ``ST001-R1-T1-B1`` slotting grid."""

    raw = "" if raw_bin_id is None else str(raw_bin_id).strip()
    if not raw:
        return raw
    store = _normalise_store_id(store_id)
    if not store:
        store = _store_from_bin_id(raw)

    grid_match = _GRID_BIN_RE.match(raw)
    if grid_match:
        prefix = grid_match.group("prefix")
        canonical_store = store or (
            _normalise_store_id(prefix) if prefix else ""
        )
        rack = f"R{int(grid_match.group('rack'))}"
        tier = int(grid_match.group("tier"))
        bay = int(grid_match.group("bay"))
        candidate = f"{canonical_store}-{rack}-T{tier}-B{bay}"
        if active_bin_ids and candidate not in active_bin_ids:
            suffix = f"-{rack}-T{tier}-B{bay}"
            for active_bin in _active_bin_catalog(
                canonical_store, active_bin_ids
            ):
                if active_bin.endswith(suffix):
                    return active_bin
        return candidate

    numeric_match = _NUMERIC_BIN_RE.search(raw)
    if numeric_match:
        number = int(numeric_match.group(1))
        catalog = _active_bin_catalog(store, active_bin_ids)
        if catalog and number > 0:
            return catalog[(number - 1) % len(catalog)]

    if active_bin_ids and raw in active_bin_ids:
        return raw
    return raw


def _normalise_identity(
    frame: pd.DataFrame,
    *,
    active_bin_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Normalise store, SKU and bin identifiers in place on a copy."""

    out = frame.copy()
    if "store_id" not in out.columns:
        if "bin_id" in out.columns:
            out["store_id"] = out["bin_id"].map(_store_from_bin_id)
        else:
            return out
    out["store_id"] = (
        out["store_id"].map(_normalise_store_id).fillna("").astype(str)
    )
    if "sku_id" in out.columns:
        out["sku_id"] = (
            out["sku_id"].map(_normalise_sku_id).fillna("").astype(str)
        )
    if "bin_id" in out.columns:
        out["bin_id"] = [
            _canonical_bin_id(raw_bin, store_id, active_bin_ids)
            for raw_bin, store_id in zip(
                out["bin_id"].tolist(), out["store_id"].tolist()
            )
        ]
    return out


def _numeric_bin_keys(
    frame: pd.DataFrame | None,
    active_bin_ids: set[str] | None = None,
) -> set[tuple[str, str]]:
    """Normalized ``(store_id, bin_id)`` keys originating from ``BIN-###``."""

    if frame is None or frame.empty or "bin_id" not in frame.columns:
        return set()
    latest = _latest_date_slice(frame.copy())
    raw_bins = latest["bin_id"].astype(str).str.strip()
    numeric_mask = raw_bins.map(
        lambda value: bool(_NUMERIC_BIN_RE.search(value))
    )
    if not numeric_mask.any():
        return set()
    latest = latest.loc[numeric_mask, :].copy()
    latest["bin_id"] = raw_bins.loc[numeric_mask].to_numpy()
    identity = _normalise_identity(latest, active_bin_ids=active_bin_ids)
    return set(
        zip(
            identity["store_id"].astype(str),
            identity["bin_id"].astype(str),
        )
    )


def _align_slotting_sku(
    frame: pd.DataFrame | None,
    slotting: pd.DataFrame | None,
    numeric_keys: set[tuple[str, str]],
) -> pd.DataFrame | None:
    """Align numeric-BIN Module 2 rows with the physical bin's slotted SKU.

    Only rows whose raw bin ID was ``BIN-###`` are relabelled; physical-grid
    IDs, empty bins, and all non-identifying Module 2 fields (scores, dates,
    revenue, stock) pass through unchanged.
    """

    required = {"store_id", "bin_id", "sku_id"}
    if (
        frame is None
        or frame.empty
        or not numeric_keys
        or slotting is None
        or slotting.empty
        or not required.issubset(frame.columns)
        or not required.issubset(slotting.columns)
    ):
        return frame
    lookup: dict[tuple[str, str], str] = {}
    for row in slotting[list(required)].itertuples(index=False):
        sku = "" if pd.isna(row.sku_id) else str(row.sku_id).strip()
        if sku:
            lookup[(str(row.store_id), str(row.bin_id))] = sku
    if not lookup:
        return frame
    out = frame.copy()
    keys = zip(out["store_id"].astype(str), out["bin_id"].astype(str))
    mapped = pd.Series(
        [lookup.get(key) if key in numeric_keys else None for key in keys],
        index=out.index,
        dtype="object",
    )
    mask = mapped.notna()
    if mask.any():
        out.loc[mask, "sku_id"] = mapped.loc[mask].astype(str)
    return out


def _normalise_slotting(frame: pd.DataFrame) -> pd.DataFrame:
    slotting = frame.copy()
    slotting.columns = [str(column) for column in slotting.columns]
    if "bay" not in slotting.columns:
        slotting["bay"] = (
            slotting["bin_id"]
            .astype(str)
            .str.extract(r"-B(\d+)$", expand=False)
            .fillna(1)
        )
    slotting = _normalise_identity(slotting)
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


def _latest_date_slice(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse a dated daily contract to its latest operating-day snapshot."""

    if frame.empty or "date" not in frame.columns:
        return frame
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if not dates.notna().any():
        return frame
    return frame.loc[dates == dates.max()].copy()


def _derive_days_since_last_pick(frame: pd.DataFrame) -> pd.Series:
    """Invert ``P0 = exp(-lambda * t)`` when the live contract omits ``t``."""

    demand = pd.to_numeric(
        frame["expected_daily_demand"], errors="coerce"
    ).fillna(0.0)
    zero_prob = pd.to_numeric(
        frame["zero_sale_prob"], errors="coerce"
    ).fillna(1.0)
    zero_prob = zero_prob.clip(lower=1e-300, upper=1.0)
    safe_demand = demand.where(demand > 0)
    derived = (-np.log(zero_prob)) / safe_demand
    return derived.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)


def _normalise_phantom(
    frame: pd.DataFrame,
    queue: pd.DataFrame | None = None,
    *,
    active_bin_ids: set[str] | None = None,
) -> pd.DataFrame:
    phantom = _latest_date_slice(frame.copy())
    phantom.columns = [str(column) for column in phantom.columns]
    phantom = _normalise_identity(phantom, active_bin_ids=active_bin_ids)
    for column, default in (
        ("neighbor_confusion_score", 0.0),
        ("unit_price", 15.0),
    ):
        if column not in phantom.columns:
            phantom[column] = default
    if "top_reason" not in phantom.columns:
        phantom["top_reason"] = ""
    if "days_since_last_pick" not in phantom.columns:
        phantom["days_since_last_pick"] = _derive_days_since_last_pick(
            phantom
        )

    fallback_revenue = (
        pd.to_numeric(phantom["phantom_risk_score"], errors="coerce").fillna(0.0)
        * pd.to_numeric(
            phantom["expected_daily_demand"], errors="coerce"
        ).fillna(0.0)
        * pd.to_numeric(phantom["unit_price"], errors="coerce").fillna(15.0)
    )
    if "revenue_at_risk" in phantom.columns:
        revenue = pd.to_numeric(
            phantom["revenue_at_risk"], errors="coerce"
        )
    else:
        revenue = pd.Series(np.nan, index=phantom.index, dtype="float64")
    key_cols = ["store_id", "bin_id", "sku_id"]
    if (
        queue is not None
        and not queue.empty
        and {"revenue_at_risk", *key_cols}.issubset(queue.columns)
        and set(key_cols).issubset(phantom.columns)
    ):
        queue_lookup = _normalise_identity(
            _latest_date_slice(queue.copy()),
            active_bin_ids=active_bin_ids,
        )
        queue_revenue = queue_lookup[[*key_cols, "revenue_at_risk"]].copy()
        queue_revenue = (
            queue_revenue.drop_duplicates(key_cols)
            .set_index(key_cols)["revenue_at_risk"]
        )
        phantom_keys = pd.MultiIndex.from_arrays(
            [phantom[column].astype(str) for column in key_cols],
            names=key_cols,
        )
        mapped = pd.Series(
            queue_revenue.reindex(phantom_keys).to_numpy(),
            index=phantom.index,
        )
        revenue = revenue.where(revenue.notna(), mapped)
    phantom["revenue_at_risk"] = revenue.fillna(fallback_revenue)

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
    # Multiple source bins can collapse onto one core-grid slot when the live
    # contract uses a denser bin universe. Keep the strongest signal per slot
    # so one AUDIT_HOLD lock maps cleanly to one physical bin.
    phantom = (
        phantom.sort_values(
            ["flag_audit_hold", "phantom_risk_score", "revenue_at_risk"],
            ascending=[False, False, False],
            kind="mergesort",
        )
        .drop_duplicates(["store_id", "bin_id"], keep="first")
        .sort_index()
    )
    return phantom[PHANTOM_COLUMNS]


def _normalise_putaway(frame: pd.DataFrame) -> pd.DataFrame:
    putaway = frame.copy()
    putaway.columns = [str(column) for column in putaway.columns]
    for column in ("overflow_blocked_flag", "audit_hold_blocked", "single_sku_purity"):
        if column in putaway.columns:
            putaway[column] = _coerce_bool(putaway[column])
    return putaway


def _normalise_queue(
    frame: pd.DataFrame,
    risk: pd.DataFrame | None = None,
    *,
    active_bin_ids: set[str] | None = None,
) -> pd.DataFrame:
    queue = _latest_date_slice(frame.copy())
    queue.columns = [str(column) for column in queue.columns]
    queue = _normalise_identity(queue, active_bin_ids=active_bin_ids)
    key_cols = ["store_id", "bin_id", "sku_id"]
    detail_defaults: dict[str, Any] = {
        "book_stock": 0,
        "expected_daily_demand": 0.0,
        "days_since_last_pick": 0.0,
        "zero_sale_prob": 0.0,
        "inf_count_24h": 0,
    }
    missing_details = [
        column for column in detail_defaults if column not in queue.columns
    ]
    if (
        missing_details
        and risk is not None
        and not risk.empty
        and set(key_cols).issubset(queue.columns)
        and set(key_cols).issubset(risk.columns)
    ):
        risk_frame = risk.copy()
        for column in key_cols:
            risk_frame[column] = risk_frame[column].astype(str)
        risk_map = risk_frame.drop_duplicates(key_cols).set_index(key_cols)
        queue_keys = pd.MultiIndex.from_arrays(
            [queue[column].astype(str) for column in key_cols],
            names=key_cols,
        )
        for column in missing_details:
            if column in risk_map.columns:
                queue[column] = risk_map[column].reindex(queue_keys).to_numpy()
    for column, default in detail_defaults.items():
        if column not in queue.columns:
            queue[column] = default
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
    queue = (
        queue.sort_values(
            ["flag_audit_hold", "revenue_at_risk", "phantom_risk_score"],
            ascending=[False, False, False],
            kind="mergesort",
        )
        .drop_duplicates(["store_id", "bin_id"], keep="first")
        .sort_index()
    )
    return queue[CYCLE_COUNT_COLUMNS]


def _load_benchmark_effort(
    outputs_dir: Path,
) -> tuple[float | None, str | None]:
    """Read the calibrated LightGBM audit-effort KPI from the benchmark file."""

    path = outputs_dir / BENCHMARK_FILE
    if not path.exists():
        return None, None
    try:
        frame = pd.read_parquet(path)
        if frame.empty or "audit_effort_reduction_pct" not in frame.columns:
            return None, None
        model_name: str | None = None
        if "model_name" in frame.columns:
            model_column = frame["model_name"].astype(str)
            mask = model_column.str.contains(
                "lightgbm", case=False, na=False
            )
            selected = frame.loc[mask].iloc[0] if mask.any() else frame.iloc[0]
            model_name = str(selected["model_name"])
        else:
            selected = frame.iloc[0]
        value = pd.to_numeric(
            pd.Series([selected["audit_effort_reduction_pct"]]),
            errors="coerce",
        ).iloc[0]
        if pd.isna(value):
            return None, model_name
        return float(value), model_name
    except Exception:  # pragma: no cover - defensive optional benchmark path
        return None, None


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
    """Load live Module 1/2 contracts independently, or preview each module.

    ``config`` is the parsed ``config.yaml`` mapping; the only keys consumed
    are ``paths.outputs_dir`` (or the Module 2 alias ``paths.output_dir``),
    resolved relative to the project root.
    """

    path_config = config.get("paths", {}) or {}
    if "outputs_dir" in path_config:
        outputs_dir = Path(str(path_config["outputs_dir"]))
    elif "output_dir" in path_config:
        outputs_dir = Path(str(path_config["output_dir"]))
    else:
        raise KeyError("config.paths.outputs_dir is required")
    if not outputs_dir.is_absolute():
        outputs_dir = Path(__file__).resolve().parents[1] / outputs_dir

    found = {
        name: (outputs_dir / name).exists() for name in MODULE_FILES
    }
    missing: list[str] = [name for name in MODULE_FILES if not found[name]]
    errors: dict[str, str] = {}
    benchmark_effort, benchmark_model = _load_benchmark_effort(outputs_dir)

    module1_loaded = False
    module2_loaded = False
    slotting = putaway = phantom = queue = None

    if all(found[name] for name in MODULE1_FILES):
        try:
            slotting = _normalise_slotting(
                pd.read_parquet(outputs_dir / SLOTTING_FILE)
            ).reset_index(drop=True)
            putaway = _normalise_putaway(
                pd.read_parquet(outputs_dir / PUTAWAY_FILE)
            ).reset_index(drop=True)
            module1_loaded = True
        except Exception as exc:  # pragma: no cover - defensive live path
            errors["module1"] = str(exc)
            for name in MODULE1_FILES:
                if name not in missing:
                    missing.append(name)

    active_bin_ids = (
        {str(bin_id) for bin_id in slotting["bin_id"].astype(str).unique()}
        if module1_loaded and slotting is not None
        else None
    )
    phantom_numeric_keys: set[tuple[str, str]] = set()
    queue_numeric_keys: set[tuple[str, str]] = set()

    if all(found[name] for name in MODULE2_FILES):
        try:
            raw_risk = pd.read_parquet(outputs_dir / PHANTOM_FILE)
            raw_queue = pd.read_parquet(outputs_dir / CYCLE_COUNT_FILE)
            phantom_numeric_keys = _numeric_bin_keys(
                raw_risk, active_bin_ids
            )
            queue_numeric_keys = _numeric_bin_keys(
                raw_queue, active_bin_ids
            )
            phantom = _normalise_phantom(
                raw_risk, raw_queue, active_bin_ids=active_bin_ids
            ).reset_index(drop=True)
            queue = _normalise_queue(
                raw_queue, phantom, active_bin_ids=active_bin_ids
            ).reset_index(drop=True)
            module2_loaded = True
        except Exception as exc:  # pragma: no cover - defensive live path
            errors["module2"] = str(exc)
            for name in MODULE2_FILES:
                if name not in missing:
                    missing.append(name)

    if module1_loaded and module2_loaded:
        if phantom is not None:
            phantom = _align_slotting_sku(
                phantom, slotting, phantom_numeric_keys
            )
        if queue is not None:
            queue = _align_slotting_sku(
                queue, slotting, queue_numeric_keys
            )
        detail = f"Loaded live Module 1/2 contracts from {outputs_dir}."
        metadata = {
            "files": list(MODULE_FILES),
            "bins": len(slotting),
            "phantom_rows": len(phantom),
            "module1_source": "live",
            "module2_source": "live",
        }
        if benchmark_effort is not None:
            metadata["audit_effort_reduction_pct"] = benchmark_effort
        if benchmark_model is not None:
            metadata["benchmark_model"] = benchmark_model
        return MFCModuleData(
            source="live",
            outputs_dir=outputs_dir,
            slotting_plan=slotting,
            putaway_instructions=putaway,
            phantom_risk=phantom,
            cycle_count_queue=queue,
            missing_files=(),
            detail=detail,
            metadata=metadata,
            module1_source="live",
            module2_source="live",
            module1_detail=f"Loaded live Module 1 contracts from {outputs_dir}.",
            module2_detail=f"Loaded live Module 2 contracts from {outputs_dir}.",
            audit_effort_reduction_pct=benchmark_effort,
        )

    if module1_loaded:
        module1_detail = f"Loaded live Module 1 contracts from {outputs_dir}."
    elif "module1" in errors:
        module1_detail = (
            "Module 1 contracts were present but failed schema validation: "
            f"{errors['module1']}"
        )
    else:
        module1_detail = (
            "Module 1 parquet contracts were not found; showing the "
            f"deterministic Belagavi preview (seed={seed})."
        )

    if module2_loaded:
        module2_detail = f"Loaded live Module 2 contracts from {outputs_dir}."
    elif "module2" in errors:
        module2_detail = (
            "Module 2 contracts were present but failed schema validation: "
            f"{errors['module2']}"
        )
    else:
        module2_detail = (
            "Module 2 parquet contracts were not found; showing the "
            f"deterministic Belagavi preview (seed={seed})."
        )

    stores = sorted({str(item) for item in store_ids}) if store_ids is not None else []
    skus = sorted({str(item) for item in sku_ids}) if sku_ids is not None else []
    if not stores and module1_loaded:
        stores = sorted(slotting["store_id"].astype(str).unique())
    if not skus and module1_loaded:
        occupied = slotting["sku_id"].astype(str)
        skus = sorted({sku for sku in occupied if sku})
    if not stores and module2_loaded:
        stores = sorted(phantom["store_id"].astype(str).unique())
    if not skus and module2_loaded:
        skus = sorted(
            {sku for sku in phantom["sku_id"].astype(str) if sku}
        )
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

    slotting_out = slotting if module1_loaded else preview.slotting_plan
    putaway_out = putaway if module1_loaded else preview.putaway_instructions
    if module2_loaded:
        if phantom is not None:
            phantom = _align_slotting_sku(
                phantom, slotting_out, phantom_numeric_keys
            )
        if queue is not None:
            queue = _align_slotting_sku(
                queue, slotting_out, queue_numeric_keys
            )
    phantom_out = phantom if module2_loaded else preview.phantom_risk
    queue_out = queue if module2_loaded else preview.cycle_count_queue

    module1_source = "live" if module1_loaded else "preview"
    module2_source = "live" if module2_loaded else "preview"
    if module1_source == module2_source:
        source = module1_source
    else:
        source = "partial"

    metadata = dict(preview.metadata)
    metadata.update(
        {
            "module1_source": module1_source,
            "module2_source": module2_source,
            "bins": len(slotting_out),
            "phantom_rows": len(phantom_out),
        }
    )
    if benchmark_effort is not None:
        metadata["audit_effort_reduction_pct"] = benchmark_effort
    if benchmark_model is not None:
        metadata["benchmark_model"] = benchmark_model
    return MFCModuleData(
        source=source,
        outputs_dir=outputs_dir,
        slotting_plan=slotting_out,
        putaway_instructions=putaway_out,
        phantom_risk=phantom_out,
        cycle_count_queue=queue_out,
        missing_files=tuple(missing),
        detail=f"Module 1: {module1_detail} Module 2: {module2_detail}",
        metadata=metadata,
        module1_source=module1_source,
        module2_source=module2_source,
        module1_detail=module1_detail,
        module2_detail=module2_detail,
        audit_effort_reduction_pct=benchmark_effort,
    )


__all__ = [
    "AUDIT_RISK_THRESHOLD",
    "BAYS",
    "BENCHMARK_FILE",
    "CYCLE_COUNT_COLUMNS",
    "CYCLE_COUNT_FILE",
    "MFCModuleData",
    "MODULE1_FILES",
    "MODULE2_FILES",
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
