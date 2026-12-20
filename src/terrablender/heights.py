"""Vertical reference handling for imported 3D building surfaces.

Municipal CityGML and terrain rasters do not always share a height datum. Vienna
city surveys, for example, use heights above Wiener Null (156.68 m above the
Adriatic reference used by national elevation models). A building that sits
100 m or more below the terrain is hidden by it. The import records the user's
choice and the shift that results, so the change is never silent.
"""

from __future__ import annotations

import json
import math

from shapely.geometry import shape

from .geo import polygons
from .terrain import elevations_at


VERTICAL_MODES = {
    "source": "Use heights from the file",
    "terrain": "Place each building on the terrain",
    "offset": "Add a constant height offset",
}
# Named offsets that convert a local height system to the national datum.
VERTICAL_PRESETS = {
    "Vienna · Wiener Null → Adriatic (+156.68 m)": 156.68,
}
MISMATCH_WARNING_M = 8.0


def vertical_setting(metadata: dict | str | None) -> dict:
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    setting = (metadata or {}).get("vertical") or {}
    mode = setting.get("mode", "source")
    if mode not in VERTICAL_MODES:
        mode = "source"
    offset = float(setting.get("offset", 0.0) or 0.0)
    return {"mode": mode, "offset": offset if math.isfinite(offset) else 0.0}


def surface_heights(surfaces: list[dict], role: str | None = None) -> list[float]:
    return [point[2] for surface in surfaces if role is None or surface["role"] == role
            for ring in surface["rings"] for point in ring]


def ground_height(surfaces: list[dict]) -> float:
    heights = surface_heights(surfaces, "ground") or surface_heights(surfaces)
    return min(heights)


def terrain_under(footprint, grid) -> float | None:
    """Lowest terrain sample along the footprint outline, so walls never float."""
    if grid is None:
        return None
    points = [point for part in polygons(footprint) for point in part.exterior.coords]
    points.append(tuple(footprint.representative_point().coords[0]))
    samples = elevations_at(points, grid)
    return min(samples) if samples else None


def building_shift(building: dict, grid) -> tuple[float, str | None]:
    """Vertical shift for a building's measured surfaces and its provenance note."""
    if not building.get("surfaces"):
        return 0.0, None
    setting = vertical_setting(building.get("source_metadata"))
    if setting["mode"] == "offset":
        return setting["offset"], f"Source heights shifted by {setting['offset']:+.2f} m (user-selected offset)"
    if setting["mode"] == "terrain":
        surfaces = json.loads(building["surfaces"])
        terrain = terrain_under(shape(json.loads(building["footprint"])), grid)
        if terrain is None:
            return 0.0, "No terrain sample under the footprint; source heights kept"
        shift = terrain - ground_height(surfaces)
        return shift, f"Ground placed on the terrain (shifted {shift:+.2f} m)"
    return 0.0, None


def shifted(surfaces: list[dict], shift: float) -> list[dict]:
    if not shift:
        return surfaces
    return [{**surface, "rings": [[[x, y, z + shift] for x, y, z in ring] for ring in surface["rings"]]}
            for surface in surfaces]


def terrain_mismatch(buildings: list[dict], grid) -> dict | None:
    """Summarize how far measured building ground surfaces sit from the terrain."""
    differences = []
    for building in buildings:
        if not building.get("surfaces") or vertical_setting(building.get("source_metadata"))["mode"] != "source":
            continue
        terrain = terrain_under(shape(json.loads(building["footprint"])), grid)
        if terrain is not None:
            differences.append(terrain - ground_height(json.loads(building["surfaces"])))
        if len(differences) >= 400:
            break
    if not differences:
        return None
    differences.sort()
    median = differences[len(differences) // 2]
    if abs(median) < MISMATCH_WARNING_M:
        return None
    return {"median": median, "count": len(differences)}
