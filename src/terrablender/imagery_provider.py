"""Cached orthophoto downloads from openly licensed Web Mercator tile services."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from .tiles import MissingTile, check_region, describe, fetch_parallel, fetch_tile, store_tile, tile_window

# Only services whose licence permits download, caching and derived 3D scenes.
ORTHO_PROVIDERS = {
    "basemap-at": {
        "label": "basemap.at Orthofoto · Austria (≈0.3 m)",
        "url": "https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg",
        "max_zoom": 19,
        "licence": "CC BY 4.0 (Open Government Data Austria)",
        "attribution": "Datenquelle: basemap.at — https://basemap.at",
        "coverage": (8.782379, 46.358770, 17.5, 49.037872),
        "note": "Austrian federal states' aerial imagery, about 0.3 m.",
    },
    "s2cloudless-2016": {
        "label": "Sentinel-2 cloudless 2016 · worldwide (10 m)",
        "url": "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg",
        "max_zoom": 14,
        "licence": "CC BY 4.0",
        "attribution": ("Sentinel-2 cloudless — https://s2maps.eu by EOX IT Services GmbH "
                        "(Contains modified Copernicus Sentinel data 2016)"),
        "coverage": (-180.0, -85.0511, 180.0, 85.0511),
        "note": "Satellite mosaic. Later years are non-commercial and are not offered.",
    },
}
DEFAULT_ORTHO_PROVIDER = "basemap-at"
MAX_TILES = 1024


def custom_provider(template: str, licence: str, attribution: str, max_zoom: int = 19) -> dict:
    template = template.strip()
    if not template.startswith("https://") or not all(key in template for key in ("{z}", "{x}", "{y}")):
        raise ValueError("Enter an https:// tile template that contains {z}, {x} and {y}.")
    if not licence.strip():
        raise ValueError("Enter the licence that permits downloading these tiles.")
    return {"label": "Custom XYZ tiles", "url": template, "max_zoom": int(max_zoom), "licence": licence.strip(),
            "attribution": attribution.strip() or template.split("/")[2],
            "coverage": (-180.0, -85.0511, 180.0, 85.0511)}


def provider_for(key: str, custom: dict | None = None) -> dict:
    if key == "custom":
        return custom_provider(**(custom or {}))
    if key not in ORTHO_PROVIDERS:
        raise ValueError(f"Unknown orthophoto provider {key}.")
    return ORTHO_PROVIDERS[key]


def choose_zoom(region, provider: dict, max_pixels: int):
    """Finest zoom within the provider's levels, the texture limit and the tile budget."""
    for zoom in range(provider["max_zoom"], -1, -1):
        window = tile_window(region, zoom)
        if max(window.size) <= max_pixels and len(window.tiles) <= MAX_TILES:
            return window
    raise ValueError("The area is too large for an orthophoto download.")


def download_orthophoto(project, bounds, provider_key: str, check_cancel, *, max_pixels: int = 8192,
                        custom: dict | None = None, progress=None):
    region = check_region(bounds)
    provider = provider_for(provider_key, custom)
    west, south, east, north = provider["coverage"]
    if region.east <= west or region.west >= east or region.north <= south or region.south >= north:
        raise ValueError(f"{provider['label']} does not cover this area.")
    window = choose_zoom(region, provider, max_pixels)
    key = hashlib.sha256(provider["url"].encode()).hexdigest()[:12]
    cache = project.file(f"data/imagery/tiles/{provider_key}-{key}")
    cache.mkdir(parents=True, exist_ok=True)
    result = cache.parent.parent / (f"{provider_key}-{key}-z{window.zoom}-{window.col0}-{window.row0}-"
                                    f"{window.col1}-{window.row1}.tif")
    urls = [provider["url"].format(z=window.zoom, x=x, y=y) for x, y in window.tiles]
    provenance = {"provider": provider["label"], "licence": provider["licence"],
                  "tile_template": provider["url"], "zoom": window.zoom,
                  "attribution": provider["attribution"], "tile_count": len(urls),
                  "ground_resolution_m": round(window.ground_resolution((region.south + region.north) / 2), 3)}
    summary = result.with_suffix(".json")
    if result.is_file() and summary.is_file():
        provenance.update(json.loads(summary.read_text(encoding="utf-8")))
        return result, provenance
    left, top = window.col0 // 256, window.row0 // 256
    columns = (window.col1 - 1) // 256 - left + 1
    rows = (window.row1 - 1) // 256 - top + 1
    mosaic = np.zeros((rows * 256, columns * 256, 3), dtype=np.uint8)
    missing = 0
    def report(done, total):
        if progress:
            progress(f"Downloading orthophoto tiles {done + 1}/{total}")

    jobs = [((x, y), url, cache / f"{window.zoom}/{x}/{y}") for (x, y), url in zip(window.tiles, urls)]
    host = provider["url"].split("/")[2]
    failures, done = {}, 0
    for ((x, y), url, tile_path), raw in fetch_parallel(jobs, lambda job: fetch_tile(job[1], job[2]),
                                                        check_cancel, progress=report):
        done += 1
        if isinstance(raw, MissingTile):
            missing += 1
            continue
        if isinstance(raw, ValueError):
            raise raw
        if isinstance(raw, Exception):
            # Keep downloading: every tile that arrives is cached, so a retry only fetches the rest.
            reason = describe(raw)
            failures[reason] = failures.get(reason, 0) + 1
            if done >= 16 and sum(failures.values()) == done:
                raise ConnectionError(
                    f"{host} could not be reached ({reason}) after several attempts. Check the internet "
                    "connection, a firewall or proxy, or try again later.") from raw
            continue
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"} or image.size != (256, 256):
                raise ValueError(f"The provider returned an invalid tile: {url}")
            rgba = np.asarray(image.convert("RGBA"))
        store_tile(tile_path, raw)
        pixels = rgba[:, :, :3].copy()
        # 0 marks "no data" in every band, so measured black is lifted by one level.
        np.maximum(pixels, 1, out=pixels)
        pixels[rgba[:, :, 3] == 0] = 0
        row, col = (y - top) * 256, (x - left) * 256
        mosaic[row:row + 256, col:col + 256] = pixels
    if failures:
        count = sum(failures.values())
        reasons = ", ".join(f"{reason}: {number}" for reason, number in failures.items())
        raise ConnectionError(
            f"{count} of {len(urls)} orthophoto tiles could not be downloaded from {host} ({reasons}), even after "
            f"retrying. The {len(urls) - count - missing} downloaded tiles are kept; retry the job to fetch the rest.")
    if missing == len(urls):
        raise ValueError(f"{provider['label']} has no imagery for this area.")
    cropped = mosaic[window.row0 - top * 256:window.row1 - top * 256, window.col0 - left * 256:window.col1 - left * 256]
    width, height = window.size
    with tempfile.TemporaryDirectory(dir=cache.parent) as temporary:
        staged = Path(temporary) / "orthophoto.tif"
        with rasterio.open(staged, "w", driver="GTiff", width=width, height=height, count=3, dtype="uint8",
                           crs="EPSG:3857", transform=window.transform(), nodata=0, compress="deflate",
                           tiled=True, blockxsize=256, blockysize=256, photometric="RGB") as target:
            target.write(np.moveaxis(cropped, -1, 0))
            target.update_tags(attribution=provider["attribution"], licence=provider["licence"])
        staged.replace(result)
    outcome = {"missing_tiles": missing}
    summary.write_text(json.dumps(outcome), encoding="utf-8")
    provenance.update(outcome)
    return result, provenance

