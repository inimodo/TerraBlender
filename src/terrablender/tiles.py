"""Web Mercator tile arithmetic and a cached, size-checked tile fetcher."""

from __future__ import annotations

import math
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from rasterio.transform import from_bounds

from .geo import Region

USER_AGENT = "TerraBlender/0.1 (+https://github.com/inimodo/terrablender)"
MERCATOR_LIMIT = 85.0511
RADIUS = math.pi * 6378137


class MissingTile(Exception):
    """The provider has no tile here (HTTP 204/404). Leave the area empty instead of inventing pixels."""


@dataclass(frozen=True)
class TileWindow:
    zoom: int
    # Exact pixel window of the requested bounds at this zoom (256 px tiles).
    col0: int
    row0: int
    col1: int
    row1: int

    @property
    def tiles(self):
        return [(x, y) for y in range(self.row0 // 256, (self.row1 - 1) // 256 + 1)
                for x in range(self.col0 // 256, (self.col1 - 1) // 256 + 1)]

    @property
    def size(self):
        return self.col1 - self.col0, self.row1 - self.row0

    def transform(self):
        resolution = 2 * RADIUS / (256 * 2 ** self.zoom)
        width, height = self.size
        return from_bounds(self.col0 * resolution - RADIUS, RADIUS - self.row1 * resolution,
                           self.col1 * resolution - RADIUS, RADIUS - self.row0 * resolution, width, height)

    def ground_resolution(self, latitude):
        return 2 * RADIUS / (256 * 2 ** self.zoom) * math.cos(math.radians(latitude))


def check_region(bounds) -> Region:
    region = Region(*bounds)
    if region.west >= region.east or region.south < -MERCATOR_LIMIT or region.north > MERCATOR_LIMIT:
        raise ValueError("Select an area within Web Mercator coverage on one side of the date line.")
    return region


def tile_window(region: Region, zoom: int) -> TileWindow:
    count = 2 ** zoom * 256

    def pixel(lon, lat):
        return (lon + 180) * count / 360, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) * count / 2

    x0, y0 = pixel(region.west, region.north)
    x1, y1 = pixel(region.east, region.south)
    col0, row0 = math.floor(x0), math.floor(y0)
    return TileWindow(zoom, col0, row0, max(math.ceil(x1), col0 + 1), max(math.ceil(y1), row0 + 1))


def fetch_tile(url: str, cache: Path, *, limit: int = 4 * 1024 * 1024) -> bytes:
    """Return the tile bytes, reusing the cache. Missing tiles are cached as empty markers."""
    if cache.is_file():
        return cache.read_bytes()
    missing = cache.with_suffix(cache.suffix + ".missing")
    if missing.is_file():
        raise MissingTile(url)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status = getattr(response, "status", 200)
            raw = response.read(limit + 1)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            cache.parent.mkdir(parents=True, exist_ok=True)
            missing.touch()
            raise MissingTile(url) from error
        raise
    if status == 204 or not raw:
        raise MissingTile(url)
    if len(raw) > limit:
        raise ValueError(f"The provider returned an oversized tile: {url}")
    return raw


def store_tile(cache: Path, raw: bytes) -> None:
    if cache.exists():
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(cache.suffix + ".part")
    partial.write_bytes(raw)
    partial.replace(cache)


def fetch_parallel(items, fetch, check_cancel, *, workers: int = 4, progress=None):
    """Yield (item, result or exception) in order with a few polite concurrent connections."""
    items = list(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(items), workers * 4):
            check_cancel()
            if progress:
                progress(start, len(items))
            chunk = items[start:start + workers * 4]

            def attempt(item):
                try:
                    return fetch(item)
                except Exception as error:  # Returned to the caller, which decides what is fatal.
                    return error
            yield from zip(chunk, pool.map(attempt, chunk))
