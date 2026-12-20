"""Cached street-level photographs from the open Panoramax federation.

Only the catalogue and the images are stored. Camera positions, headings and
accuracy are the contributors' own metadata, kept as reported; nothing is
interpolated or estimated here.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer

from .geo import WGS84
from .project import write_json
from .terrain import elevation_at
from .tiles import USER_AGENT, check_region, fetch_parallel, store_tile

SEARCH = "https://api.panoramax.xyz/api/search"
PROVIDER = "Panoramax"
ATTRIBUTION = "Street-level imagery © Panoramax contributors — https://panoramax.fr"
MAX_PICTURES = 2000
MAX_AREA_KM2 = 4.0
# Licences that permit download, caching and derived works.
OPEN_LICENCES = {"CC-BY-SA-4.0", "CC-BY-4.0", "CC0-1.0", "ETALAB-2.0", "LO-2.0", "ODBL-1.0"}
IMAGE_SIZES = {"thumb": ("Thumbnails (500 px)", 512 * 1024),
               "sd": ("Standard (2,048 px)", 8 * 1024 * 1024),
               "hd": ("Original resolution", 40 * 1024 * 1024)}


def read_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = response.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError("The street imagery catalogue response is too large.")
    return json.loads(raw)


def picture_record(feature: dict) -> dict | None:
    properties = feature.get("properties") or {}
    geometry = feature.get("geometry") or {}
    if geometry.get("type") != "Point" or properties.get("geovisio:status", "ready") != "ready":
        return None
    licence = properties.get("license") or ""
    links = {link.get("rel"): link.get("href") for link in feature.get("links", [])}
    camera = properties.get("pers:interior_orientation") or {}
    lon, lat = geometry["coordinates"][:2]
    exif = properties.get("exif") or {}
    field_of_view, fov_source = camera.get("field_of_view"), "Panoramax camera metadata"
    projection = "equirectangular" if field_of_view == 360 or str(
        exif.get("Xmp.GPano.ProjectionType", "")).lower() == "equirectangular" else "perspective"
    if projection == "perspective" and not field_of_view:
        try:
            # 35 mm-equivalent focal length from EXIF, across the 36 mm long side.
            focal = float(str(exif.get("Exif.Photo.FocalLengthIn35mmFilm", "")).split("/")[0])
            field_of_view, fov_source = round(2 * math.degrees(math.atan(18 / focal)), 2), "EXIF 35 mm focal length"
        except (ValueError, ZeroDivisionError):
            field_of_view, fov_source = None, None
    return {
        "id": feature["id"], "lon": float(lon), "lat": float(lat),
        "heading": properties.get("view:azimuth"), "captured": properties.get("datetime"),
        "licence": licence, "licence_url": links.get("license"),
        "producer": properties.get("geovisio:producer"), "instance": links.get("via"),
        "collection": feature.get("collection"),
        "field_of_view": 360 if projection == "equirectangular" else field_of_view,
        "field_of_view_source": fov_source if field_of_view else None, "projection": projection,
        "pitch": properties.get("pers:pitch") or 0.0, "roll": properties.get("pers:roll") or 0.0,
        "camera": " ".join(
            part for part in (camera.get("camera_manufacturer"), camera.get("camera_model")) if part) or None,
        "horizontal_accuracy_m": properties.get("quality:horizontal_accuracy"),
        "assets": {name: asset["href"] for name, asset in (feature.get("assets") or {}).items()
                   if name in IMAGE_SIZES and asset.get("href", "").startswith("https://")},
    }


def area_km2(region) -> float:
    height = (region.north - region.south) * 111.32
    width = (region.east - region.west) * 111.32 * math.cos(math.radians((region.north + region.south) / 2))
    return width * height


def search_pictures(bounds, check_cancel, limit: int = MAX_PICTURES):
    region = check_region(bounds)
    if area_km2(region) > MAX_AREA_KM2:
        raise ValueError(f"Choose a smaller area. Street imagery downloads cover up to {MAX_AREA_KM2:g} km².")
    query = urllib.parse.urlencode({"bbox": ",".join(f"{value:.7f}" for value in region.values()),
                                    "limit": min(100, limit)})
    url, records, skipped, seen = f"{SEARCH}?{query}", [], 0, set()
    while url and len(records) < limit:
        check_cancel()
        page = read_json(url)
        for feature in page.get("features", []):
            record = picture_record(feature)
            if not record or record["id"] in seen:
                continue
            seen.add(record["id"])
            if record["licence"].upper() not in OPEN_LICENCES:
                skipped += 1
                continue
            records.append(record)
        url = next((link["href"] for link in page.get("links", []) if link.get("rel") == "next"), None)
        if url and not url.startswith(SEARCH.rsplit("/api/", 1)[0]):
            url = None
    return records[:limit], skipped


def download_street_imagery(project, bounds, check_cancel, *, size: str = "sd", progress=None):
    if size not in IMAGE_SIZES:
        raise ValueError("Choose an image size.")
    pictures, skipped = search_pictures(bounds, check_cancel)
    directory = project.file("data/street_imagery/panoramax")
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    limit = IMAGE_SIZES[size][1]

    def fetch(picture):
        used = next((name for name in (size, "sd", "thumb") if picture["assets"].get(name)), None)
        if not used:
            raise ValueError("no image asset")
        target = images / f"{picture['id']}-{used}.jpg"
        if not target.is_file():
            request = urllib.request.Request(picture["assets"][used], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read(limit + 1)
            if len(raw) > limit:
                raise ValueError("oversized image")
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
                if image.format != "JPEG":
                    raise ValueError("not a JPEG")
            store_tile(target, raw)
        return used, target

    def report(done, total):
        if progress:
            progress(f"Downloading street imagery {done + 1}/{total}")

    failed = 0
    for picture, result in fetch_parallel(pictures, fetch, check_cancel, progress=report):
        picture["image"] = None
        if isinstance(result, Exception):
            # One unreachable federation instance must not discard the rest of the catalogue.
            failed += 1
            continue
        used, target = result
        picture["image"] = project.relative(target)
        picture["image_size"] = used
    key = hashlib.sha256(json.dumps([round(value, 7) for value in bounds]).encode()).hexdigest()[:16]
    catalogue = directory / f"catalogue-{key}.json"
    licences = sorted({picture["licence"] for picture in pictures})
    report = {"provider": PROVIDER, "attribution": ATTRIBUTION, "bounds": list(bounds), "size": size,
              "pictures": len(pictures), "downloaded": sum(1 for p in pictures if p["image"]),
              "failed": failed, "skipped_licence": skipped, "licences": licences}
    write_json(catalogue, {**report, "items": pictures})
    return catalogue, report


def merge_catalogues(project, paths) -> list[dict]:
    """All downloaded pictures of the project, de-duplicated by ID."""
    pictures = {}
    for relative in paths:
        path: Path = project.file(relative)
        if path.is_file():
            for picture in json.loads(path.read_text(encoding="utf-8"))["items"]:
                if picture.get("image"):
                    pictures[picture["id"]] = picture
    return list(pictures.values())


def photo_positions(pictures, settings, grid):
    """Local x, y, ground z and heading (radians, NaN if unreported) of each photograph."""
    if not pictures or not settings.get("crs"):
        return np.zeros((0, 4), dtype=np.float64)
    transformer = Transformer.from_crs(WGS84, settings["crs"], always_xy=True)
    origin_x, origin_y, _ = settings["origin"]
    xs, ys = transformer.transform([p["lon"] for p in pictures], [p["lat"] for p in pictures])
    result = np.zeros((len(pictures), 4), dtype=np.float64)
    result[:, 0] = np.asarray(xs) - origin_x
    result[:, 1] = np.asarray(ys) - origin_y
    for index, (x, y) in enumerate(result[:, :2]):
        ground = elevation_at(x, y, grid) if grid else None
        result[index, 2] = ground if ground is not None else np.nan
    result[:, 3] = [math.radians(p["heading"]) if isinstance(p.get("heading"), (int, float)) else np.nan
                    for p in pictures]
    return result
