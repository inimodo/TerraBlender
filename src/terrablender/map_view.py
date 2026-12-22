"""Triangles that show OpenStreetMap features in the source view, draped on the elevation data."""

from __future__ import annotations

import numpy as np
import shapely

from .map_data import AREAS, GROUPS, LINES, OBJECTS, MapData, densified, on_ground
from .terrain import heights_at

AREA_ALPHA = 105
LINE_ALPHA = 215
LIFT_M = {"area": 0.10, "line": 0.25}


def rgba(color: str, alpha: int) -> tuple:
    return (*bytes.fromhex(color[1:]), alpha)


class MapLayer:
    """One group of map features as coloured triangles; drawn slightly in front of the terrain."""

    kind = "map"
    building_id = None
    colors = ()

    def __init__(self, layer: str, triangles: np.ndarray, colors: np.ndarray):
        self.layer = layer
        self.triangles = np.ascontiguousarray(triangles, np.float32).reshape(-1, 3, 3)
        self.rgba = np.ascontiguousarray(colors, np.uint8).reshape(-1, 4)
        self.vertices = self.triangles.reshape(-1, 3)


def ground(xy: np.ndarray, grid, floor: float) -> np.ndarray:
    z = heights_at(xy[:, 0], xy[:, 1], grid) if grid else np.full(len(xy), np.nan)
    return np.where(np.isfinite(z), z, floor)


def ribbons(lines: list[dict], grid, floor: float):
    """Flat strips of each line's width along the terrain."""
    if not lines:
        return []
    total = sum(float(np.hypot(*np.diff(line["xy"], axis=0).T).sum()) for line in lines)
    step = max(6.0, total / 200_000)
    pieces = [densified(line["xy"], step) for line in lines]
    counts = np.array([len(piece) for piece in pieces])
    xy = np.concatenate(pieces)
    owner = np.repeat(np.arange(len(lines)), counts)
    z = ground(xy, grid, floor)
    starts = np.cumsum(counts) - counts
    for index, line in enumerate(lines):
        if not on_ground(line["tags"]):
            # Bridges and tunnels do not follow the ground between their ends.
            part = slice(starts[index], starts[index] + counts[index])
            z[part] = np.linspace(z[part][0], z[part][-1], counts[index])
    same = owner[1:] == owner[:-1]
    delta = np.where(same[:, None], np.diff(xy, axis=0), 0.0)
    length = np.hypot(delta[:, 0], delta[:, 1])
    unit = delta / np.maximum(length, 1e-9)[:, None]
    direction = np.zeros_like(xy)
    direction[:-1] += unit
    direction[1:] += unit
    direction /= np.maximum(np.hypot(direction[:, 0], direction[:, 1]), 1e-9)[:, None]
    half = np.array([max(line["width"], 0.8) / 2 for line in lines])[owner][:, None]
    side = np.column_stack([direction[:, 1], -direction[:, 0]]) * half
    left = np.column_stack([xy - side, z + LIFT_M["line"]])
    right = np.column_stack([xy + side, z + LIFT_M["line"]])
    index = np.flatnonzero(same & (length > 0))
    triangles = np.concatenate([np.stack([left[index], right[index], right[index + 1]], 1),
                                np.stack([left[index], right[index + 1], left[index + 1]], 1)])
    palette = np.array([rgba(LINES[line["category"]][1], LINE_ALPHA) for line in lines], np.uint8)
    return [(triangles, np.tile(palette[owner[index]], (2, 1)))]


def fills(areas: list[dict], grid, floor: float):
    """Areas cut into cells, so their surface follows the relief."""
    if not areas:
        return []
    polygons = np.array([area["polygon"] for area in areas], dtype=object)
    size = max(20.0, float(np.sqrt(shapely.area(polygons).sum() / 25_000)))
    pieces, owners = [], []
    for index, polygon in enumerate(polygons):
        west, south, east, north = polygon.bounds
        if grid is None or (east - west <= size and north - south <= size):
            pieces.append(np.array([polygon], dtype=object))
        else:
            xs = np.arange(np.floor(west / size), np.ceil(east / size)) * size
            ys = np.arange(np.floor(south / size), np.ceil(north / size)) * size
            xx, yy = (value.ravel() for value in np.meshgrid(xs, ys))
            cells = shapely.box(xx, yy, xx + size, yy + size)
            shapely.prepare(polygon)
            cells = cells[shapely.intersects(polygon, cells)]
            inside = shapely.contains(polygon, cells)
            pieces.append(np.concatenate([cells[inside], shapely.intersection(polygon, cells[~inside])]))
        owners.append(np.full(len(pieces[-1]), index))
    pieces, owners = np.concatenate(pieces), np.concatenate(owners)
    keep = np.isin(shapely.get_type_id(pieces), (3, 6)) & ~shapely.is_empty(pieces)
    parts, which = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces[keep]), return_index=True)
    owners = owners[keep][which]
    corners = shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3]
    # All triangles upward.
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    turn = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    corners[turn < 0] = corners[turn < 0][:, ::-1]
    flat = corners.reshape(-1, 2)
    triangles = np.column_stack([flat, ground(flat, grid, floor) + LIFT_M["area"]]).reshape(-1, 3, 3)
    palette = np.array([rgba(AREAS[area["category"]][1], AREA_ALPHA) for area in areas], np.uint8)
    return [(triangles, palette[owners])]


def marker(category: str) -> np.ndarray:
    """A small sign for one mapped object: a tree shape, or a pin with a diamond head."""
    def ring(radius, z, sides=4):
        angle = np.arange(sides) * 2 * np.pi / sides
        return np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.full(sides, z)])

    def cone(base, tip):
        following = np.roll(base, -1, axis=0)
        return np.stack([base, following, np.broadcast_to(tip, base.shape)], axis=1)

    if category == "tree":
        return np.concatenate([cone(ring(0.25, 0.0), (0, 0, 2.5)), cone(ring(1.7, 1.6, 6), (0, 0, 6.0)),
                               cone(ring(1.7, 1.6, 6)[::-1], (0, 0, 1.2))])
    top = {"street_lamp": 5.0, "traffic_light": 3.6, "utility_pole": 6.0, "advertising": 3.4}.get(category, 2.2)
    head = ring(0.55, top)
    return np.concatenate([cone(ring(0.12, 0.0), (0, 0, top)), cone(head, (0, 0, top + 0.7)),
                           cone(head[::-1], (0, 0, top - 0.7))])


def markers(points: list[dict], grid, floor: float):
    result = []
    by_category: dict[str, list] = {}
    for point in points:
        by_category.setdefault(point["category"], []).append((point["x"], point["y"]))
    for category, positions in by_category.items():
        shape = marker(category)
        xy = np.array(positions)
        base = np.column_stack([xy, ground(xy, grid, floor)])
        triangles = (shape[None] + base[:, None, None, :]).reshape(-1, 3, 3)
        normals = np.cross(shape[:, 1] - shape[:, 0], shape[:, 2] - shape[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        shade = np.clip(0.74 + 0.30 * (normals @ (-0.35, -0.45, 0.82)) / np.where(lengths > 0, lengths, 1), 0.5, 1)
        colors = np.tile(np.array(rgba(OBJECTS[category][1], 255), np.float64), (len(shape), 1))
        colors[:, :3] *= shade[:, None]
        result.append((triangles, np.tile(colors.astype(np.uint8), (len(xy), 1))))
    return result


def map_layers(data: MapData, grid, floor: float = 0.0) -> list[MapLayer]:
    layers = []
    for name, (_, categories) in GROUPS.items():
        parts = fills([area for area in data.areas if area["category"] in categories], grid, floor)
        parts += ribbons([line for line in data.lines if line["category"] in categories], grid, floor)
        parts += markers([point for point in data.points if point["category"] in categories], grid, floor)
        if parts:
            layers.append(MapLayer(name, np.concatenate([triangles for triangles, _ in parts]),
                                   np.concatenate([colors for _, colors in parts])))
    return layers
