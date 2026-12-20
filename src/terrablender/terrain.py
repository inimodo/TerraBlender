"""Georeference elevation and orthoimagery in the project's shared CRS."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

from .geo import Region, WGS84, ensure_reference, local_bounds
from .project import Project, write_json
from .providers import register_source, store_input


def import_raster(project: Project, source: Path, kind: str, licence: str) -> str:
    folders = {"elevation": "elevation", "orthoimage": "orthophotos"}
    if kind not in folders:
        raise ValueError("Choose an elevation raster or an orthophoto.")
    retained, digest = store_input(project, source, folders[kind])
    with rasterio.open(retained) as raster:
        if not raster.crs:
            raise ValueError("The selected raster has no coordinate reference system.")
        if kind == "elevation" and raster.count != 1:
            raise ValueError("Elevation import requires a single-band elevation raster in metres.")
        geographic = transform_bounds(raster.crs, WGS84.to_string(), *raster.bounds)
        region = Region(*geographic)
        ensure_reference(project, *region.center)
        metadata = {"filename": source.name, "crs": raster.crs.to_string(),
                    "licence": licence.strip() or "Unspecified by the importer"}
        if kind == "elevation":
            metadata["vertical_units"] = "metres (declared at import)"
    with project.connect() as connection:
        return register_source(connection, project, retained, digest, kind, "Local raster", metadata)


def warp_band(raster, band, width, height, transform, crs, *, resampling=Resampling.bilinear):
    data = np.full((height, width), np.nan, dtype=np.float32)
    reproject(source=rasterio.band(raster, band), destination=data,
              dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
              resampling=resampling, num_threads=2)
    return data


def raster_paths(project: Project, sources: dict) -> dict:
    with project.connect() as connection:
        return {kind: project.file(connection.execute(
            "SELECT path FROM sources WHERE id = ?", (source_id,)).fetchone()[0])
            for kind, source_id in sources.items()}


def make_terrain(project: Project, directory: Path, sources: dict) -> dict:
    paths = raster_paths(project, sources)
    settings = project.settings()
    target_crs = settings["crs"]
    origin_x, origin_y, origin_z = settings["origin"]
    primary = paths.get("elevation") or paths["orthoimage"]
    with rasterio.open(primary) as raster:
        west, south, east, north = transform_bounds(raster.crs, target_crs, *raster.bounds)
    if settings["region"]:
        left, bottom, right, top = local_bounds(Region(*settings["region"]), settings)
        west, south = max(west, left + origin_x), max(south, bottom + origin_y)
        east, north = min(east, right + origin_x), min(north, top + origin_y)
    if not west < east or not south < north:
        raise ValueError("The raster does not overlap the selected project area.")
    dimensions = east - west, north - south
    width, height = (max(2, round(128 * size / max(dimensions))) for size in dimensions)
    transform = from_bounds(west, south, east, north, width, height)
    if paths.get("elevation"):
        with rasterio.open(paths["elevation"]) as raster:
            elevations = warp_band(raster, 1, width, height, transform, target_crs)
        elevations -= origin_z
    else:
        # A visual reference plane for imagery without an elevation source.
        elevations = np.zeros((height, width), dtype=np.float32)
    if not np.isfinite(elevations).any():
        raise ValueError("The selected area contains no usable elevation samples.")
    texture = None
    if paths.get("orthoimage"):
        texture_width, texture_height = (max(2, round(1024 * size / max(dimensions))) for size in dimensions)
        texture_transform = from_bounds(west, south, east, north, texture_width, texture_height)
        with rasterio.open(paths["orthoimage"]) as raster:
            bands = [1, 2, 3] if raster.count >= 3 else [1, 1, 1]
            pixels = np.stack([warp_band(raster, band, texture_width, texture_height, texture_transform,
                                         target_crs) for band in bands], axis=-1)
            valid = np.isfinite(pixels).all(axis=-1)
            if not valid.any():
                raise ValueError("The orthophoto does not cover the terrain in the selected area.")
            if raster.dtypes[0] != "uint8":
                lower, upper = np.percentile(pixels[valid], [2, 98])
                if upper > lower:
                    pixels = (pixels - lower) * (255.0 / (upper - lower))
            rgb = np.clip(np.nan_to_num(pixels), 0, 255).astype(np.uint8)
            alpha = valid.astype(np.uint8) * 255
            picture = Image.fromarray(np.dstack((rgb, alpha)), "RGBA")
            texture = directory / "orthophoto.png"
            picture.save(texture)
    vertices, uv, faces = [], [], []
    for row in range(height):
        for col in range(width):
            x = transform.c + transform.a * (col + 0.5)
            y = transform.f + transform.e * (row + 0.5)
            z = elevations[row, col]
            vertices.append([x - origin_x, y - origin_y, float(z) if math.isfinite(z) else 0.0])
            uv.append([(col + 0.5) / width, 1 - (row + 0.5) / height])
            if row > 0 and col > 0 and np.isfinite(elevations[row-1:row+1, col-1:col+1]).all():
                vertex = row * width + col
                faces.append([vertex - width - 1, vertex - 1, vertex, vertex - width])
    if not faces:
        raise ValueError("The selected raster area is too sparse to form a terrain mesh.")
    grid = {"bounds": [west - origin_x, south - origin_y, east - origin_x, north - origin_y],
            "elevations": [[float(value) if math.isfinite(value) else None for value in row] for row in elevations],
            "has_elevation": "elevation" in paths}
    write_json(directory / "grid.json", grid)
    return {"vertices": vertices, "faces": faces, "uv": uv,
            "roles": ["terrain"] * len(faces), "texture": str(texture) if texture else None,
            "texture_bounds": grid["bounds"], "sources": sources,
            "elevation_source": "Elevation raster" if grid["has_elevation"] else "Reference plane"}


def load_grid(project: Project) -> dict | None:
    terrain = project.state("terrain")
    if terrain:
        return json.loads((project.file(terrain["path"]) / "grid.json").read_text(encoding="utf-8"))
    return None


def elevation_at(x: float, y: float, grid: dict | None) -> float | None:
    if not grid or not grid["has_elevation"]:
        return None
    west, south, east, north = grid["bounds"]
    if not west <= x <= east or not south <= y <= north:
        return None
    elevations = grid["elevations"]
    height, width = len(elevations), len(elevations[0])
    col = min(width - 1, max(0, int((x - west) / (east - west) * width)))
    row = min(height - 1, max(0, int((north - y) / (north - south) * height)))
    return elevations[row][col]
