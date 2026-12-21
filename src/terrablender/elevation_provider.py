"""Cached Mapzen Terrarium elevation tiles from the AWS Open Data registry."""

import io
import math
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds

from .geo import Region
from .tiles import describe, open_url


HOST = "https://elevation-tiles-prod.s3.amazonaws.com/terrarium"
ATTRIBUTION = "Mapzen Terrain Tiles contributors: https://github.com/tilezen/joerd/blob/master/docs/attribution.md"
ZOOM = 12


def download_elevation(project, bounds, check_cancel):
    region = Region(*bounds)
    if region.west >= region.east or region.south < -85.0511 or region.north > 85.0511:
        raise ValueError("Select an area within Web Mercator coverage on one side of the date line.")
    count = 2 ** ZOOM

    def tile_xy(lon, lat):
        return (lon + 180) * count / 360, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) * count / 2

    x0, y0 = tile_xy(region.west, region.north)
    x1, y1 = tile_xy(region.east, region.south)
    left, top = math.floor(x0), math.floor(y0)
    right, bottom = math.ceil(x1), math.ceil(y1)
    if (right - left) * (bottom - top) > 16:
        raise ValueError("Choose a smaller area. One download can cover up to 16 elevation tiles at zoom 12.")
    cache = project.file("data/elevation/terrarium")
    cache.mkdir(exist_ok=True)
    # Retain exactly the pixels that intersect the requested geographic bounds.
    col0, row0 = math.floor(x0 * 256), math.floor(y0 * 256)
    col1, row1 = math.ceil(x1 * 256), math.ceil(y1 * 256)
    result = cache / f"z{ZOOM}-{col0}-{row0}-{col1}-{row1}.tif"
    urls = [f"{HOST}/{ZOOM}/{x}/{y}.png" for y in range(top, bottom) for x in range(left, right)]
    provenance = {"provider": "Mapzen Terrain Tiles", "urls": urls, "attribution": ATTRIBUTION}
    if result.is_file():
        return result, provenance
    mosaic = np.empty(((bottom-top)*256, (right-left)*256), dtype="float32")
    for y in range(top, bottom):
        for x in range(left, right):
            check_cancel()
            tile = cache / f"{ZOOM}-{x}-{y}.png"
            if tile.is_file():
                raw = tile.read_bytes()
            else:
                request = urllib.request.Request(f"{HOST}/{ZOOM}/{x}/{y}.png",
                                                 headers={"User-Agent": "TerraBlender/0.1"})
                try:
                    _, raw = open_url(request, limit=1024 * 1024)
                except Exception as error:
                    if isinstance(error, ValueError):
                        raise
                    raise ConnectionError(f"Elevation tile {x}/{y} could not be downloaded from "
                                          f"{HOST.split('/')[2]} ({describe(error)}), even after retrying. "
                                          "Downloaded tiles are kept; retry the job.") from error
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "PNG" or image.size != (256, 256) or len(raw) > 1024 * 1024:
                    raise ValueError("The provider returned an invalid elevation tile.")
                rgb = np.asarray(image.convert("RGB"), dtype="float32")
            if not tile.exists():
                partial = tile.with_suffix(".part")
                partial.write_bytes(raw)
                partial.replace(tile)
            row, col = (y-top)*256, (x-left)*256
            mosaic[row:row+256, col:col+256] = rgb[:,:,0]*256 + rgb[:,:,1] + rgb[:,:,2]/256 - 32768
    cropped = mosaic[row0-top*256:row1-top*256, col0-left*256:col1-left*256]
    radius = math.pi * 6378137
    resolution = 2 * radius / (256 * count)
    transform = from_bounds(col0*resolution-radius, radius-row1*resolution,
                            col1*resolution-radius, radius-row0*resolution, cropped.shape[1], cropped.shape[0])
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        staged = Path(temporary) / "elevation.tif"
        with rasterio.open(staged, "w", driver="GTiff", width=cropped.shape[1], height=cropped.shape[0],
                           count=1, dtype="float32", crs="EPSG:3857", transform=transform, nodata=-32768) as target:
            target.write(cropped, 1)
            target.update_tags(attribution=ATTRIBUTION)
        staged.replace(result)
    return result, provenance
