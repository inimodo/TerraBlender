"""Reads the project's orthophotos for any area, from the original rasters."""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, transform_bounds

from .project import Project
from .terrain import source_lists, warp_band


def chunk_photo(sources, settings, bounds, limit: int):
    """The orthophotos of one area at up to ``limit`` pixels and at most their own resolution, or None."""
    origin_x, origin_y, _ = settings["origin"]
    west, south, east, north = bounds[0] + origin_x, bounds[1] + origin_y, bounds[2] + origin_x, bounds[3] + origin_y
    usable = [item for item in sources if item[1][0] < east and item[1][2] > west and item[1][1] < north and item[1][3] > south]
    if not usable:
        return None
    finest = min(item[2] for item in usable)
    width = int(np.clip(round((east - west) / finest), 16, limit))
    height = int(np.clip(round((north - south) / finest), 16, limit))
    return read_photo(sources, settings, bounds, width, height)


def read_photo(sources, settings, bounds, width: int, height: int):
    """The orthophotos of one area with an exact size as RGBA, or None where there are none."""
    origin_x, origin_y, _ = settings["origin"]
    west, south, east, north = bounds[0] + origin_x, bounds[1] + origin_y, bounds[2] + origin_x, bounds[3] + origin_y
    transform = from_bounds(west, south, east, north, width, height)
    rgba = np.zeros((height, width, 4), np.uint8)
    for path, area, finest, stretch in sources:
        if area[0] >= east or area[2] <= west or area[1] >= north or area[3] <= south:
            continue
        with rasterio.open(path) as raster:
            bands = [1, 2, 3] if raster.count >= 3 else [1, 1, 1]
            resampling = Resampling.average if finest * width < 0.99 * (east - west) else Resampling.bilinear
            pixels = np.stack([warp_band(raster, band, width, height, transform, settings["crs"], resampling=resampling)
                               for band in bands], axis=-1)
        valid = np.isfinite(pixels).all(axis=-1)
        if stretch:
            pixels = (pixels - stretch[0]) * (255.0 / (stretch[1] - stretch[0]))
        rgba[valid, :3] = np.clip(pixels[valid], 0, 255).astype(np.uint8)
        rgba[valid, 3] = 255
    return rgba if rgba[..., 3].any() else None


def photo_raster(sources, settings, frame, check_cancel=lambda: None, progress=lambda share: None, rows: int = 1024) -> np.ndarray:
    """The orthophotos over a whole raster frame as RGBA, read in strips so that only the result needs memory."""
    result = np.zeros((frame.rows, frame.columns, 4), np.uint8)
    for top in range(0, frame.rows, rows):
        check_cancel()
        progress(top / frame.rows)
        part = frame.window(top, min(top + rows, frame.rows), 0, frame.columns)
        strip = read_photo(sources, settings, (part.west, part.south, part.east, part.north), part.columns, part.rows)
        if strip is not None:
            result[top:top + part.rows] = strip
    return result


def photo_sources(project: Project, settings: dict) -> list:
    result = []
    terrain = project.state("terrain") or {"sources": {}}
    with project.connect() as connection:
        for source_id in source_lists(terrain["sources"]).get("orthoimage", []):
            row = connection.execute("SELECT path FROM sources WHERE id = ?", (source_id,)).fetchone()
            if not row:
                continue
            path = project.file(row[0])
            with rasterio.open(path) as raster:
                bounds = transform_bounds(raster.crs, settings["crs"], *raster.bounds)
                stretch = None
                if raster.dtypes[0] != "uint8":
                    # One contrast stretch per raster, so neighbouring chunks match.
                    sample = raster.read(1, out_shape=(min(raster.height, 1024), min(raster.width, 1024)), masked=True)
                    if sample.count():
                        low, high = np.percentile(sample.compressed(), [2, 98])
                        stretch = (float(low), float(high)) if high > low else None
                result.append((path, bounds, max((bounds[2] - bounds[0]) / raster.width, 1e-6), stretch))
    # Later pictures are painted over earlier ones, so the finest comes last.
    return sorted(result, key=lambda item: -item[2])
