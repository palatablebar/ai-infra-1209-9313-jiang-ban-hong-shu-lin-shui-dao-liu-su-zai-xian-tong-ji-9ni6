"""Canonical velocity unit normalization so identical readings never change flow band by unit.

Upstream buoys may deliver current speed in knots, metres per second, or kilometres per
hour. Every reading is reduced to knots (the policy's canonical threshold unit) at intake,
before normalization and flow-band classification. Conversions are exact multiplicative
factors over SI definitions (1 kn = 1852 m / 3600 s), keeping the mapping deterministic and
invertible within floating-point precision.
"""

from __future__ import annotations

import math
from typing import Any

# Canonical unit is knots.
MS_TO_KTS = 3600.0 / 1852.0  # 1 m/s in knots (~1.9438444924406046)
KMH_TO_KTS = 1000.0 / 1852.0  # 1 km/h in knots (~0.5399568034557235)

VELOCITY_UNIT_ALIASES: dict[str, str] = {
    "kts": "kts",
    "kt": "kts",
    "knot": "kts",
    "knots": "kts",
    "kn": "kts",
    "m/s": "m_s",
    "ms": "m_s",
    "m.s-1": "m_s",
    "m_s": "m_s",
    "meter_per_second": "m_s",
    "meters_per_second": "m_s",
    "metre_per_second": "m_s",
    "metres_per_second": "m_s",
    "km/h": "km_h",
    "kmh": "km_h",
    "km.h-1": "km_h",
    "km_h": "km_h",
    "kph": "km_h",
    "kilometer_per_hour": "km_h",
    "kilometers_per_hour": "km_h",
    "kilometre_per_hour": "km_h",
    "kilometres_per_hour": "km_h",
}

CANONICAL_VELOCITY_UNIT = "kts"


class VelocityUnitError(ValueError):
    """Raised when a flow-velocity reading carries an unsupported unit marker."""


def canonicalize_velocity_unit(raw_unit: Any) -> str:
    """Map a free-form unit label to one of the canonical keys kts / m_s / km_h."""
    if raw_unit is None:
        return CANONICAL_VELOCITY_UNIT
    key = str(raw_unit).strip().lower()
    if not key:
        return CANONICAL_VELOCITY_UNIT
    canonical = VELOCITY_UNIT_ALIASES.get(key)
    if canonical is None:
        raise VelocityUnitError(f"UNSUPPORTED_VELOCITY_UNIT:{raw_unit}")
    return canonical


def to_knots(value: float, unit: Any = CANONICAL_VELOCITY_UNIT) -> float:
    """Convert a speed reading in the given unit to canonical knots."""
    canonical = canonicalize_velocity_unit(unit)
    if not math.isfinite(float(value)):
        raise VelocityUnitError("NON_FINITE_VELOCITY")
    if canonical == "kts":
        return float(value)
    if canonical == "m_s":
        return float(value) * MS_TO_KTS
    return float(value) * KMH_TO_KTS


def knots_to(value_kts: float, unit: Any) -> float:
    """Convert a canonical knot value back into the requested unit (audit/display helper)."""
    canonical = canonicalize_velocity_unit(unit)
    if canonical == "kts":
        return float(value_kts)
    if canonical == "m_s":
        return float(value_kts) / MS_TO_KTS
    return float(value_kts) / KMH_TO_KTS
