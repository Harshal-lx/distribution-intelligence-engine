"""Belagavi display metadata for the Operations Control Tower.

This module is a presentation-only layer. It maps the opaque IDs emitted by the
simulation (``WH001``, ``ST001``, ``SKU001`` …) onto human-readable Belagavi
industrial hubs, dark-store zones and Indian FMCG products.

Nothing here is imported by :mod:`src`; IDs, parquet contracts and optimisation
outputs are never rewritten. The mapping is positional over the *sorted* IDs so
it keeps working if the simulator reshuffles or extends its identifier space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class Place:
    """A named location on the Belagavi map.

    Attributes
    ----------
    name:
        Human-readable Belagavi place name.
    latitude, longitude:
        WGS-84 coordinates used by the Plotly ``carto-darkmatter`` map.
    """

    name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class Product:
    """A realistic Indian FMCG product used for display only."""

    name: str
    category: str


# ---------------------------------------------------------------------------
# Belagavi industrial hubs — mapped to the 3 sorted warehouse IDs.
# Coordinates are accurate for the real Belagavi industrial estates.
# ---------------------------------------------------------------------------
WAREHOUSE_HUBS: tuple[Place, ...] = (
    Place("Udyambag Industrial Hub", 15.8167, 74.4910),
    Place("Kakati Industrial Area", 15.9225, 74.5240),
    Place("Auto Nagar Logistics Park", 15.8870, 74.5450),
)

# ---------------------------------------------------------------------------
# Belagavi dark-store zones (MFCs) — mapped to the 10 sorted store IDs.
# ---------------------------------------------------------------------------
DARK_STORES: tuple[Place, ...] = (
    Place("Tilakwadi", 15.8390, 74.5040),
    Place("Shahapur", 15.8470, 74.5160),
    Place("Nehru Nagar", 15.8750, 74.5150),
    Place("Sadashiv Nagar", 15.8690, 74.5040),
    Place("Camp", 15.8580, 74.4950),
    Place("Hanuman Nagar", 15.8620, 74.4820),
    Place("Ramteerth Nagar", 15.8930, 74.5520),
    Place("Hindwadi", 15.8350, 74.4980),
    Place("Bhagya Nagar", 15.8260, 74.4950),
    Place("Mahantesh Nagar", 15.8820, 74.5310),
)

# ---------------------------------------------------------------------------
# Indian FMCG catalogue — mapped to the 15 sorted SKU IDs.
#
# The ordering deliberately keeps the look-alike pairs adjacent so the slotting
# / FEFO story stays legible:
#   Parle-G 100g / 250g, Maggi 70g / 280g, Tata Salt / Tata Salt Lite,
#   Amul Taaza 1L / Amul Gold 500ml, Lay's Classic / Magic Masala.
# ---------------------------------------------------------------------------
PRODUCT_CATALOG: tuple[Product, ...] = (
    Product("Parle-G 100g", "Biscuits"),
    Product("Parle-G 250g", "Biscuits"),
    Product("Maggi 70g", "Instant Noodles"),
    Product("Maggi 280g", "Instant Noodles"),
    Product("Tata Salt 1kg", "Staples"),
    Product("Tata Salt Lite 1kg", "Staples"),
    Product("Amul Taaza 1L", "Dairy"),
    Product("Amul Gold 500ml", "Dairy"),
    Product("Lay's Classic Salted", "Snacks"),
    Product("Lay's Magic Masala", "Snacks"),
    Product("Fortune Sunlite Oil 1L", "Edible Oil"),
    Product("Aashirvaad Atta 5kg", "Staples"),
    Product("Brooke Bond Red Label 250g", "Beverages"),
    Product("Surf Excel 1kg", "Home Care"),
    Product("Colgate Strong Teeth 100g", "Personal Care"),
)

# Fallbacks stay on the Belagavi city centre when the simulator grows past the
# seeded catalogue, so the UI degrades gracefully instead of crashing.
BELAGAVI_CENTER = (15.8620, 74.5150)

CONTROL_TOWER_NAME = "Belagavi Quick-Commerce Operations Control Tower"


def _ordered_ids(identifiers: Iterable[str]) -> list[str]:
    """Return de-duplicated IDs in a stable, human-predictable order."""

    return sorted({str(identifier) for identifier in identifiers})


def _assign(
    identifiers: Iterable[str],
    catalogue: tuple[T, ...],
    *,
    fallback: Callable[[int, str], T],
) -> dict[str, T]:
    """Positionally assign a catalogue entry to each sorted identifier."""

    ordered = _ordered_ids(identifiers)
    mapping: dict[str, T] = {}
    for index, identifier in enumerate(ordered):
        if index < len(catalogue):
            mapping[identifier] = catalogue[index]
        else:
            mapping[identifier] = fallback(index, identifier)
    return mapping


def map_warehouses(warehouse_ids: Iterable[str]) -> dict[str, Place]:
    """Map sorted warehouse IDs onto the 3 Belagavi industrial hubs."""

    def _fallback(index: int, _identifier: str) -> Place:
        lat, lon = BELAGAVI_CENTER
        return Place(f"Belagavi Hub {index + 1}", lat + 0.002 * index, lon)

    return _assign(warehouse_ids, WAREHOUSE_HUBS, fallback=_fallback)


def map_stores(store_ids: Iterable[str]) -> dict[str, Place]:
    """Map sorted store IDs onto the 10 Belagavi dark-store zones."""

    def _fallback(index: int, _identifier: str) -> Place:
        lat, lon = BELAGAVI_CENTER
        return Place(f"Belagavi MFC {index + 1}", lat, lon + 0.002 * index)

    return _assign(store_ids, DARK_STORES, fallback=_fallback)


def map_products(sku_ids: Iterable[str]) -> dict[str, Product]:
    """Map sorted SKU IDs onto the 15 Indian FMCG products."""

    def _fallback(index: int, _identifier: str) -> Product:
        return Product(f"FMCG SKU {index + 1}", "Assorted")

    return _assign(sku_ids, PRODUCT_CATALOG, fallback=_fallback)


def warehouse_name(mapping: dict[str, Place], warehouse_id: str) -> str:
    """Return a display name for a warehouse ID, with a safe fallback."""

    place = mapping.get(str(warehouse_id))
    return place.name if place is not None else f"Hub {warehouse_id}"


def store_name(mapping: dict[str, Place], store_id: str) -> str:
    """Return a display name for a store ID, with a safe fallback."""

    place = mapping.get(str(store_id))
    return place.name if place is not None else f"MFC {store_id}"


def product_name(mapping: dict[str, Product], sku_id: str) -> str:
    """Return a display name for a SKU ID, with a safe fallback."""

    product = mapping.get(str(sku_id))
    return product.name if product is not None else f"SKU {sku_id}"
