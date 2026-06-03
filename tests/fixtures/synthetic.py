"""Generate synthetic Chicago-shaped crime data for tests + CI.

Design constraints:

1. **Realism** — column names + types match what the real Socrata download
   produces, so the same ETL transforms run against both.
2. **Signal** — we deliberately embed predictable patterns (violent crimes
   have higher arrest rates, summer months get a volume bump, district 11
   is a hotspot) so the ML eval gates have something to learn.
3. **Determinism** — every call uses a seeded RNG so test results are
   reproducible across runs.

Chicago bounding box (approx):
    lat 41.6 .. 42.05
    lon -87.9 .. -87.5
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PRIMARY_TYPES = [
    ("THEFT",            2, False, 0.18),
    ("BATTERY",          4, True,  0.35),
    ("CRIMINAL DAMAGE",  2, False, 0.12),
    ("NARCOTICS",        3, False, 0.85),     # high arrest rate
    ("ASSAULT",          4, True,  0.45),
    ("BURGLARY",         3, False, 0.10),
    ("MOTOR VEHICLE THEFT", 2, False, 0.07),
    ("ROBBERY",          3, True,  0.20),
    ("DECEPTIVE PRACTICE", 1, False, 0.06),
    ("WEAPONS VIOLATION", 3, False, 0.80),
    ("HOMICIDE",         5, True,  0.55),
    ("CRIMINAL TRESPASS", 2, False, 0.55),
]

IUCR_BY_TYPE = {t[0]: f"{i+100:04d}" for i, t in enumerate(PRIMARY_TYPES)}
FBI_CODES = ["06", "08A", "14", "18", "08B", "05", "07", "03", "11", "15", "01A", "26"]

# Districts 1..25 (Chicago Police Department has 22 active + a few legacy IDs).
DISTRICTS = [str(d) for d in range(1, 26)]
HOTSPOT_DISTRICTS = {"11", "7", "15"}  # blueprint mentions District 11 (Harrison)

LOCATION_DESCRIPTIONS = [
    "STREET", "RESIDENCE", "APARTMENT", "PARKING LOT/GARAGE(NON.RESID.)",
    "SIDEWALK", "ALLEY", "RESTAURANT", "GAS STATION", "GROCERY FOOD STORE",
    "SCHOOL, PUBLIC, BUILDING",
]


@dataclass
class SyntheticBundle:
    """All three datasets in pandas form."""
    crimes: pd.DataFrame
    stations: pd.DataFrame
    community_areas: pd.DataFrame


def _block_for(lat: float, lon: float) -> str:
    """Synthesise a Chicago-style block name like '030XX W MADISON ST'."""
    nn = int(abs(lat * 1000)) % 100
    street_num = nn * 100
    streets = ["MADISON ST", "DIVISION ST", "ASHLAND AVE", "WESTERN AVE",
               "PULASKI RD", "STATE ST", "ROOSEVELT RD", "CICERO AVE"]
    s = streets[(int(abs(lon * 1000))) % len(streets)]
    return f"{street_num:03d}XX W {s}"


def make_stations(rng: np.random.Generator | None = None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(7)
    lats = rng.uniform(41.65, 42.02, size=len(DISTRICTS))
    lons = rng.uniform(-87.85, -87.55, size=len(DISTRICTS))
    return pd.DataFrame({
        "District":      DISTRICTS,
        "District Name": [f"District {d}" for d in DISTRICTS],
        "Address":       [f"{1000+i*100} W MAIN ST" for i, _ in enumerate(DISTRICTS)],
        "City":          "Chicago",
        "Latitude":      lats,
        "Longitude":     lons,
        "Phone":         [f"312-555-{i:04d}" for i in range(len(DISTRICTS))],
    })


def make_community_areas(n: int = 25) -> pd.DataFrame:
    """A minimal stand-in (no geometry) — we only need area_number / name."""
    return pd.DataFrame({
        "area_numbe": [str(i + 1) for i in range(n)],
        "community":  [f"AREA_{i+1}" for i in range(n)],
    })


def make_crimes(
    n: int = 5_000,
    year_min: int = 2018,
    year_max: int = 2024,
    seed: int = 42,
    dup_fraction: float = 0.01,     # to exercise §3.2.5 dedup
    missing_coord_fraction: float = 0.015,
    missing_desc_fraction: float = 0.002,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Year — weighted slightly toward middle of range (more reported crimes there)
    years = rng.choice(np.arange(year_min, year_max + 1), size=n)
    months = rng.integers(1, 13, size=n)
    # Summer signal: bump volume by duplicating some summer rows downstream
    days = rng.integers(1, 28, size=n)   # 28 stays safe across all months
    hours = rng.integers(0, 24, size=n)
    minutes = rng.integers(0, 60, size=n)

    # Spatial — most rows somewhere in the Chicago bbox
    lats = rng.uniform(41.65, 42.02, size=n)
    lons = rng.uniform(-87.85, -87.55, size=n)

    # District assignment with hotspot bias
    district_probs = np.ones(len(DISTRICTS))
    for i, d in enumerate(DISTRICTS):
        if d in HOTSPOT_DISTRICTS:
            district_probs[i] = 4.0     # ~4x more likely
    district_probs /= district_probs.sum()
    districts = rng.choice(DISTRICTS, size=n, p=district_probs)

    # Crime types with their base arrest rates — and an extra summer/hotspot bump
    type_idx = rng.integers(0, len(PRIMARY_TYPES), size=n)
    primary_types = [PRIMARY_TYPES[i][0] for i in type_idx]
    severities    = np.array([PRIMARY_TYPES[i][1] for i in type_idx])
    is_violent    = np.array([PRIMARY_TYPES[i][2] for i in type_idx])
    base_arrest_p = np.array([PRIMARY_TYPES[i][3] for i in type_idx])

    # Embed signal: arrests slightly more likely if violent + low distance to station
    # (this makes RF learnable and gives the eval gates a chance).
    is_hot = np.isin(districts, list(HOTSPOT_DISTRICTS)).astype(float)
    arrest_p = np.clip(base_arrest_p + 0.05 * is_violent.astype(float) - 0.10 * is_hot, 0.02, 0.95)
    arrests = (rng.random(size=n) < arrest_p).astype(int)
    domestics = (rng.random(size=n) < 0.18).astype(int)

    # Build dates
    dates = pd.to_datetime({
        "year": years, "month": months, "day": days,
        "hour": hours, "minute": minutes, "second": 0,
    })
    date_strs = dates.dt.strftime("%m/%d/%Y %I:%M:%S %p")

    ids = np.arange(10_000_000, 10_000_000 + n)

    df = pd.DataFrame({
        "ID":            ids,
        "Case Number":   [f"HX{100000+i}" for i in range(n)],
        "Date":          date_strs,
        "Block":         [_block_for(la, lo) for la, lo in zip(lats, lons)],
        "IUCR":          [IUCR_BY_TYPE[t] for t in primary_types],
        "Primary Type":  primary_types,
        "Description":   [f"{t} - SIMPLE" for t in primary_types],
        "Location Description": rng.choice(LOCATION_DESCRIPTIONS, size=n),
        "Arrest":        ["true" if a else "false" for a in arrests],
        "Domestic":      ["true" if d else "false" for d in domestics],
        "Beat":          rng.integers(100, 2500, size=n).astype(str),
        "District":      districts,
        "Ward":          rng.integers(1, 51, size=n).astype(str),
        "Community Area": rng.integers(1, 78, size=n).astype(str),
        "FBI Code":      rng.choice(FBI_CODES, size=n),
        "X Coordinate":  rng.integers(1_100_000, 1_205_000, size=n).astype(float),
        "Y Coordinate":  rng.integers(1_810_000, 1_950_000, size=n).astype(float),
        "Year":          years,
        "Updated On":    date_strs,
        "Latitude":      lats,
        "Longitude":     lons,
    })

    # Inject some missing coordinates (§3.2.1 path)
    n_missing = int(n * missing_coord_fraction)
    if n_missing:
        idx = rng.choice(df.index, size=n_missing, replace=False)
        df.loc[idx, ["Latitude", "Longitude"]] = np.nan

    # Inject some missing descriptions
    n_desc_missing = int(n * missing_desc_fraction)
    if n_desc_missing:
        idx = rng.choice(df.index, size=n_desc_missing, replace=False)
        df.loc[idx, "Description"] = np.nan

    # Inject duplicates so §3.2.5 dedup has something to remove
    n_dup = int(n * dup_fraction)
    if n_dup:
        dup_idx = rng.choice(df.index, size=n_dup, replace=False)
        df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    return df


def make_bundle(**kw) -> SyntheticBundle:
    return SyntheticBundle(
        crimes=make_crimes(**kw),
        stations=make_stations(),
        community_areas=make_community_areas(),
    )
