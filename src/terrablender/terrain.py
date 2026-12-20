"""Georeference elevation and orthoimagery in the project's shared CRS."""

from __future__ import annotations

import hashlib
import json
import tempfile
import math
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

from .geo import Region, ensure_reference
from .project import Project, write_json
from .providers import register_source, store_input


def geographic_bounds(path: Path):
    with rasterio.open(path) as raster:
        if raster.crs:
            return transform_bounds(raster.crs, "EPSG:4326", *raster.bounds, densify_pts=41)
    return None


def import_raster(project: Project, source: Path, kind: str, licence: str,
                  bounds=None, attribution=None) -> str:
    folders = {"elevation": "elevation", "orthoimage": "orthophotos"}
    if kind not in folders:
        raise ValueError("Choose an elevation raster or an orthophoto.")
    retained, digest = store_input(project, source, folders[kind])
    native = geographic_bounds(retained)
    region = Region(*(bounds or native)) if bounds or native else None
    if region is None:
        raise ValueError("Enter the four WGS 84 bounds for this raster.")
    override = bounds is not None and (native is None or not np.allclose(native, bounds, atol=5.1e-10, rtol=0))
    path = retained
    if override:
        if region.east <= region.west:
            raise ValueError("Split a raster crossing the date line before assigning manual bounds.")
        key = hashlib.sha256(json.dumps(bounds).encode()).hexdigest()[:16]
        path = retained.with_name(f"{digest}-{key}.tif")
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=retained.parent) as temp:
                staged = Path(temp) / "located.tif"
                copy_raster(retained, staged, driver="GTiff")
                with rasterio.open(staged, "r+") as dataset:
                    dataset.crs = "EPSG:4326"
                    dataset.transform = from_bounds(*bounds, dataset.width, dataset.height)
                staged.replace(path)
    with rasterio.open(path) as raster:
        if kind == "elevation" and raster.count != 1:
            raise ValueError("Elevation import requires a single-band elevation raster in metres.")
        metadata = {"filename": source.name, "crs": raster.crs.to_string(), "bounds_wgs84": region.values(),
                    "placement": "Entered bounds" if override else "Embedded georeferencing",
                    "original": project.relative(retained), "licence": licence.strip() or "Unspecified by the importer"}
    if attribution:
        metadata.update(attribution)
    ensure_reference(project, *region.center)
    if kind == "elevation":
        metadata["vertical_units"] = "metres"
    with project.connect() as connection:
        source_id = register_source(connection, project, path, digest, kind, "Local raster" if not attribution
                                    else attribution["provider"], metadata)
    write_json(path.with_suffix(".bounds.json"), dict(zip(("west", "south", "east", "north"), region.values())))
    return source_id


def source_lists(sources):
    """Previous project versions used one source ID per raster kind."""
    return {kind: [ids] if isinstance(ids, str) else list(ids) for kind, ids in sources.items()}


def warp_band(raster, band, width, height, transform, crs, *, resampling=Resampling.bilinear):
    data = np.full((height, width), np.nan, dtype=np.float32)
    reproject(source=rasterio.band(raster, band), destination=data,
              dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
              resampling=resampling, num_threads=2)
    return data


def make_terrain(project: Project, directory: Path, sources: dict, new_source=None) -> dict:
    settings = project.settings()
    rasters = []
    coverage, source_paths, used = [], {}, set()
    resolution = {}
    with project.connect() as connection:
        for kind, ids in source_lists(sources).items():
            for source_id in ids:
                row = connection.execute("SELECT path, metadata FROM sources WHERE id = ?", (source_id,)).fetchone()
                path = project.file(row["path"])
                with rasterio.open(path) as raster:
                    bounds = transform_bounds(raster.crs, settings["crs"], *raster.bounds)
                    span = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
                    pixels = max(raster.width, raster.height)
                    resolution[path] = span / min(128, pixels), span / min(1024, pixels)
                    geographic = transform_bounds(raster.crs, "EPSG:4326", *raster.bounds)
                meta = json.loads(row["metadata"])
                coverage.append({"filename": meta["filename"], "kind": kind,
                                 "bounds": meta.get("bounds_wgs84", list(geographic))})
                source_paths[source_id] = path
                rasters.append((kind, path, bounds))
    # Partition by occupied extents. Distant tiles keep their own sampling resolution.
    edges = sorted({coord for _, _, b in rasters for coord in (b[0], b[2])})
    tiles, grids = [], []
    for west, east in zip(edges, edges[1:]):
        strip = [(k, p, b) for k, p, b in rasters if b[0] < east and b[2] > west]
        rows = sorted({coord for _, _, b in strip for coord in (b[1], b[3])})
        for south, north in zip(rows, rows[1:]):
            paths, steps = {}, []
            for kind, path, bounds in strip:
                if bounds[1] < north and bounds[3] > south:
                    paths.setdefault(kind, []).append(path)
                    steps.append(resolution[path])
            if paths:
                tile_dir = directory / f"tile-{len(tiles)}"
                tile_dir.mkdir(exist_ok=True)
                spacing = min(s[0] for s in steps), min(s[1] for s in steps)
                contributors = set()
                result = terrain_tile(settings, tile_dir, paths, (west, south, east, north), sources, spacing, contributors)
                if result:
                    used.update(contributors)
                    terrain, grid = result
                    tiles.append(terrain)
                    grids.append(grid)
    if not tiles or (new_source and source_paths[new_source] not in used):
        raise ValueError("No usable raster samples were found in this import.")
    write_json(directory / "grid.json", {"tiles": grids})
    return {"tiles": tiles, "coverage": coverage}


def terrain_tile(settings, directory, paths, bounds, sources, spacing, used):
    target_crs = settings["crs"]
    origin_x, origin_y, origin_z = settings["origin"]
    west, south, east, north = bounds
    dimensions = east - west, north - south
    width, height = (max(2, min(128, round(size / spacing[0]))) for size in dimensions)
    transform = from_bounds(west, south, east, north, width, height)
    if paths.get("elevation"):
        elevations = np.full((height, width), np.nan, dtype=np.float32)
        for path in paths["elevation"]:
            with rasterio.open(path) as raster:
                band = warp_band(raster, 1, width, height, transform, target_crs)
                band = band * raster.scales[0] + raster.offsets[0]
                valid = np.isfinite(band)
                if valid.any():
                    used.add(path)
                    np.copyto(elevations, band, where=valid)
        elevations -= origin_z
    else:
        # A visual reference plane for imagery without an elevation source.
        elevations = np.zeros((height, width), dtype=np.float32)
    if not np.isfinite(elevations).any():
        return None
    texture = None
    if paths.get("orthoimage"):
        texture_width, texture_height = (max(2, min(1024, round(size / spacing[1]))) for size in dimensions)
        texture_transform = from_bounds(west, south, east, north, texture_width, texture_height)
        rgba = np.zeros((texture_height, texture_width, 4), dtype=np.uint8)
        for path in paths["orthoimage"]:
            with rasterio.open(path) as raster:
                bands = [1, 2, 3] if raster.count >= 3 else [1, 1, 1]
                pixels = np.stack([warp_band(raster, band, texture_width, texture_height, texture_transform,
                                             target_crs) for band in bands], axis=-1)
                valid = np.isfinite(pixels).all(axis=-1)
                if not valid.any():
                    continue
                used.add(path)
                if raster.dtypes[0] != "uint8":
                    lower, upper = np.percentile(pixels[valid], [2, 98])
                    if upper > lower:
                        pixels = (pixels - lower) * (255.0 / (upper - lower))
                rgba[valid, :3] = np.clip(pixels[valid], 0, 255).astype(np.uint8)
                rgba[valid, 3] = 255
        if rgba[:, :, 3].any():
            texture = directory / "orthophoto.png"
            Image.fromarray(rgba).save(texture)
        elif "elevation" not in paths:
            return None
    vertices, uv, faces = [], [], []
    samples = np.pad(elevations, 1, mode="edge")
    for row in range(height + 2):
        for col in range(width + 2):
            u = min(1., max(0., (col - 0.5) / width))
            v = min(1., max(0., (row - 0.5) / height))
            x = west + u * (east - west)
            y = north - v * (north - south)
            z = samples[row, col]
            vertices.append([x - origin_x, y - origin_y, float(z) if math.isfinite(z) else 0.0])
            uv.append([u, 1 - v])
            if row > 0 and col > 0 and np.isfinite(samples[row-1:row+1, col-1:col+1]).all():
                stride = width + 2
                vertex = row * stride + col
                faces.append([vertex - stride - 1, vertex - 1, vertex, vertex - stride])
    if not faces:
        return None
    grid = {"bounds": [west - origin_x, south - origin_y, east - origin_x, north - origin_y],
            "elevations": [[float(value) if math.isfinite(value) else None for value in row] for row in elevations],
            "has_elevation": "elevation" in paths}
    grid["texture"] = f"{directory.name}/orthophoto.png" if texture else None
    return {"vertices": vertices, "faces": faces, "uv": uv,
            "roles": ["terrain"] * len(faces), "texture": str(texture) if texture else None,
            "texture_bounds": grid["bounds"], "sources": sources,
            "elevation_source": "Elevation raster" if grid["has_elevation"] else "Reference plane"}, grid


def load_grid(project: Project) -> dict | None:
    terrain = project.state("terrain")
    if terrain:
        return json.loads((project.file(terrain["path"]) / "grid.json").read_text(encoding="utf-8"))
    return None


def elevation_at(x: float, y: float, grid: dict | None) -> float | None:
    if grid and "tiles" in grid:
        for tile in grid["tiles"]:
            height = elevation_at(x, y, tile)
            if height is not None:
                return height
        return None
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
