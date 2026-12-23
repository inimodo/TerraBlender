"""Coordinate systems shared by imports, generation, and exports."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Geod, Transformer
from shapely import force_2d, get_dimensions, make_valid, transform
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union


WGS84 = CRS.from_epsg(4326)


@dataclass(frozen=True)
class Region:
    west: float
    south: float
    east: float
    north: float

    def __post_init__(self):
        if not (-180 <= self.west <= 180 and -180 <= self.east <= 180
                and -90 <= self.south < self.north <= 90):
            raise ValueError("Enter valid longitude and latitude bounds.")
        if not (0 < self.width < 360):
            raise ValueError("The west and east edges must enclose a region.")

    @property
    def width(self) -> float:
        delta = self.east - self.west
        return delta if delta >= 0 else delta + 360

    @property
    def center(self) -> tuple[float, float]:
        return (self.west + self.width / 2 + 180) % 360 - 180, (self.south + self.north) / 2

    def values(self) -> list[float]:
        return [self.west, self.south, self.east, self.north]

    def parts(self) -> list[Region]:
        if self.east > self.west:
            return [self]
        parts = []
        if self.west < 180:
            parts.append(Region(self.west, self.south, 180, self.north))
        if self.east > -180:
            parts.append(Region(-180, self.south, self.east, self.north))
        return parts

    def area_km2(self) -> float:
        if self.width > 5 or self.north - self.south > 5:
            return math.inf
        geod = Geod(ellps="WGS84")
        areas = [geod.geometry_area_perimeter(box(*part.values()))[0] for part in self.parts()]
        return sum(abs(area) for area in areas) / 1e6


def projected_crs(lon: float, lat: float) -> str:
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("The input coordinates are outside the declared CRS.")
    if lat >= 84:
        return "EPSG:32661"
    if lat <= -80:
        return "EPSG:32761"
    zone = min(60, int((lon + 180) // 6) + 1)
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def ensure_reference(project, lon: float, lat: float) -> dict:
    settings = project.settings()
    if settings["crs"]:
        return settings

    def initialize(data):
        if not data["crs"]:
            crs = projected_crs(lon, lat)
            x, y = Transformer.from_crs(WGS84, crs, always_xy=True).transform(lon, lat, errcheck=True)
            data.update(crs=crs, origin=[x, y, 0.0])

    return project.mutate_settings(initialize)


def polygonal(geometry) -> Polygon | MultiPolygon:
    geometry = make_valid(force_2d(geometry))
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return geometry
    if geometry.geom_type == "GeometryCollection":
        return unary_union([polygonal(part) for part in geometry.geoms])
    return Polygon()


def simple_parts(geometry) -> list:
    """The points, lines and polygons a geometry consists of, however they are nested."""
    if hasattr(geometry, "geoms"):
        return [part for item in geometry.geoms for part in simple_parts(item)]
    return [] if geometry.is_empty else [geometry]


def polygons(geometry) -> list[Polygon]:
    """The polygons of a geometry. Shapes that also touch somewhere leave lines and points in an intersection."""
    return [part for part in simple_parts(geometry) if part.geom_type == "Polygon"]


def clipped(geometry, area):
    """The intersection with ``area`` without the lines and points where the two only touch.

    Areas stay areas, lines stay lines and points stay points."""
    result = make_valid(geometry.intersection(area))
    parts = simple_parts(result)
    kept = [part for part in parts if get_dimensions(part) == get_dimensions(geometry)]
    if len(kept) == len(parts) and result.geom_type != "GeometryCollection":
        return result
    return unary_union(kept) if kept else Polygon()


def local_geometry(geometry, source_crs, settings, *, transformer=None):
    if transformer is None:
        transformer = Transformer.from_crs(source_crs, settings["crs"], always_xy=True)
    origin_x, origin_y, _ = settings["origin"]

    def local(x, y, z=None):
        x, y = transformer.transform(x, y, errcheck=True)
        return x - origin_x, y - origin_y

    return polygonal(transform(geometry, local, interleaved=False))


def polygonal_all(geometries) -> np.ndarray:
    """polygonal() for an array of geometries, vectorized for the usual valid polygons."""
    import shapely

    geometries = shapely.make_valid(shapely.force_2d(np.asarray(geometries, dtype=object)))
    kinds = shapely.get_type_id(geometries)
    for index in np.flatnonzero((kinds != 3) & (kinds != 6)):      # not a Polygon or MultiPolygon
        geometries[index] = polygonal(geometries[index])
    return geometries


def local_geometries(geometries, settings, transformer) -> np.ndarray:
    """local_geometry() for many geometries: one reprojection call for all their coordinates."""
    import shapely

    origin_x, origin_y, _ = settings["origin"]

    def local(coordinates):
        x, y = transformer.transform(coordinates[:, 0], coordinates[:, 1], errcheck=True)
        return np.column_stack([np.asarray(x) - origin_x, np.asarray(y) - origin_y])

    geometries = shapely.force_2d(np.asarray(geometries, dtype=object))
    return polygonal_all(shapely.transform(geometries, local))


def local_bounds(region: Region, settings: dict) -> tuple[float, float, float, float]:
    parts = [local_geometry(box(*part.values()), WGS84, settings) for part in region.parts()]
    return unary_union(parts).bounds
