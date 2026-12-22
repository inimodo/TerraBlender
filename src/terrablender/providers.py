"""Import open building data and retain original source files and attribution."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
import shapely
from shapely import STRtree, normalize
from shapely.geometry import LineString, MultiPolygon, Polygon, shape
from shapely.ops import polygonize, unary_union

from . import __version__
from .geo import Region, WGS84, ensure_reference, local_geometries, polygonal, polygonal_all
from .project import Project, now


OSM_ATTRIBUTION = "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)"
OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"
# Public instances, tried in turn. overpass-api.de balances between its two servers (lz4 and z);
# naming them directly reaches the other one when the balancer answers 502/504 for a busy one.
OVERPASS_ENDPOINTS = (OVERPASS_ENDPOINT, "https://lz4.overpass-api.de/api/interpreter",
                      "https://z.overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
                      "https://maps.mail.ru/osm/tools/overpass/api/interpreter")
OSM_LIMIT_KM2 = 2500
# Areas are split into cells of about this size, each one cached Overpass query.
OSM_CELL_KM = 2.0
# Large areas are downloaded and imported in parts of about this size, so memory stays bounded and
# buildings appear part by part; an interrupted download resumes from the cached cells.
OSM_PART_KM = 10.0
OSM_PAUSE_S = 1.0
# When every server is busy, a cell waits and is retried: about 8 minutes in all, which rides out the
# usual overload periods of the public servers. Cancelling a job also cancels the wait.
OSM_RETRY_WAITS = (15, 30, 60, 120, 240)


@dataclass
class Footprint:
    external_id: str
    geometry: Polygon | MultiPolygon
    properties: dict
    surfaces: list[dict] | None = None


def store_input(project: Project, source: Path, folder: str) -> tuple[Path, str]:
    destination = project.file(f"data/{folder}")
    digest = hashlib.sha256()
    with source.open("rb") as incoming, tempfile.NamedTemporaryFile(dir=destination, delete=False) as copy:
        temporary = Path(copy.name)
        try:
            for block in iter(lambda: incoming.read(1024 * 1024), b""):
                digest.update(block)
                copy.write(block)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    checksum = digest.hexdigest()
    retained = destination / (checksum + source.suffix.lower())
    try:
        if not retained.exists():
            temporary.replace(retained)
    finally:
        temporary.unlink(missing_ok=True)
    return retained, checksum


def register_source(connection, project: Project, path: Path, checksum: str, kind: str,
                    provider: str, metadata: dict) -> str:
    source_id = hashlib.sha256(json.dumps(
        [checksum, kind, provider, metadata], sort_keys=True).encode()).hexdigest()
    connection.execute("INSERT OR IGNORE INTO sources VALUES (?, ?, ?, ?, ?, ?)", (
        source_id, kind, provider, project.relative(path),
        json.dumps({**metadata, "sha256": checksum}, ensure_ascii=False), now(),
    ))
    return source_id


def metres(value) -> float | None:
    # OSM permits bare metres, explicit units, and feet/inches.
    if value is None or isinstance(value, bool):
        return None
    value = str(value).strip().lower()
    feet = re.fullmatch(r"(\d+(?:\.\d+)?)\s*'\s*(?:(\d+(?:\.\d+)?)\s*\"?)?", value)
    if feet:
        height = float(feet[1]) * 0.3048 + float(feet[2] or 0) * 0.0254
    else:
        match = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(m|metres?|meters?|ft|feet)?", value)
        if not match:
            return None
        height = float(match[1].replace(",", "."))
        if match[2] in {"ft", "feet"}:
            height *= 0.3048
    return height if math.isfinite(height) and height > 0 else None


def height_and_source(properties: dict) -> tuple[float | None, str | None]:
    for key in ("height", "measuredHeight", "height_m", "est_height"):
        height = metres(properties.get(key))
        if height is not None:
            label = "Estimated height from source" if key == "est_height" else f"Source tag {key}"
            return height, label
    try:
        levels = float(properties.get("building:levels", 0))
    except (ValueError, TypeError):
        return None, None
    if math.isfinite(levels) and levels > 0:
        return levels * 3, "Estimated from source levels at 3 m per level"
    return None, None


def geojson_features(path: Path, source_crs: str | None) -> tuple[list[Footprint], CRS, int]:
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict):
        raise ValueError("Import a GeoJSON Feature or FeatureCollection.")
    if document.get("type") == "FeatureCollection":
        features = document.get("features", [])
    elif document.get("type") == "Feature":
        features = [document]
    else:
        raise ValueError("Import a GeoJSON Feature or FeatureCollection.")
    if not source_crs and document.get("crs"):
        source_crs = document["crs"].get("properties", {}).get("name")
    results = []
    for feature in features:
        if not isinstance(feature, dict) or not feature.get("geometry"):
            continue
        try:
            geometry = polygonal(shape(feature["geometry"]))
        except (ValueError, TypeError, KeyError):
            continue
        if geometry.is_empty or geometry.area <= 0:
            continue
        properties = feature.get("properties") or {}
        if not isinstance(properties, dict):
            continue
        external_id = feature.get("id", properties.get("id"))
        if external_id is None:
            external_id = hashlib.sha256(normalize(geometry).wkb).hexdigest()[:20]
        results.append(Footprint(str(external_id), geometry, properties))
    return results, CRS.from_user_input(source_crs or WGS84), len(features) - len(results)


def local_name(tag: str) -> str:
    return tag.split("}")[-1]


def tags_named(tags: set[str], name: str) -> list[str]:
    """The tags of a document with this local name, whatever their namespace."""
    return [tag for tag in tags if tag == name or tag.endswith("}" + name)]


def gml_ring(ring: ET.Element, poslist_tags=None, pos_tags=None) -> np.ndarray | None:
    """The 3D coordinates of a GML ring (posList, or one pos per point); None when unusable."""
    if poslist_tags is None:
        tags = {element.tag for element in ring.iter()}
        poslist_tags, pos_tags = tags_named(tags, "posList"), tags_named(tags, "pos")
    for tag in poslist_tags:
        for element in ring.iter(tag):
            if element.text:
                dimension = int(element.get("srsDimension", ring.get("srsDimension", "3")))
                values = np.array(element.text.split(), dtype=np.float64)
                if dimension == 3 and values.size >= 9 and values.size % 3 == 0:
                    return values.reshape(-1, 3)
    points = [element.text.split() for tag in pos_tags for element in ring.iter(tag) if element.text]
    if len(points) >= 3 and all(len(point) == 3 for point in points):
        return np.array(points, dtype=np.float64)
    return None


# City objects that become independently generated models, and how the app names them.
STRUCTURES = {"Building": None, "Bridge": "bridge", "Tunnel": "tunnel", "OtherConstruction": "construction"}
STRUCTURE_LABELS = {"bridge": "Bridge", "tunnel": "Tunnel", "construction": "Structure"}
SURFACE_ROLES = {"RoofSurface": "roof", "WallSurface": "wall", "GroundSurface": "ground",
                 "OuterFloorSurface": "roof", "OuterCeilingSurface": "ground"}


def structure_of(properties: dict | str | None) -> str | None:
    """"bridge", "tunnel" or "construction" for models that are not buildings."""
    if isinstance(properties, str):
        properties = json.loads(properties) if '"structure"' in properties else {}
    return (properties or {}).get("structure")


def ring_normal(ring: np.ndarray) -> np.ndarray:
    after = np.roll(ring, -1, axis=0)
    normal = np.array([((ring[:, 1] - after[:, 1]) * (ring[:, 2] + after[:, 2])).sum(),
                       ((ring[:, 2] - after[:, 2]) * (ring[:, 0] + after[:, 0])).sum(),
                       ((ring[:, 0] - after[:, 0]) * (ring[:, 1] + after[:, 1])).sum()])
    length = np.linalg.norm(normal)
    return normal / length if length > 0 else normal


def finest_geometry(element: ET.Element) -> list[ET.Element]:
    """The geometry elements (lod3Geometry, lod2MultiSurface, …) of the highest level of detail, at every
    depth, so that a lower level is not drawn on top of a higher one."""
    levels: dict[str, list] = {}
    for node in element.iter():
        found = re.match(r"lod([0-4])(?!.*TerrainIntersection)", local_name(node.tag)) if isinstance(node.tag, str) else None
        if found and len(node):
            levels.setdefault(found[1], []).append(node)
    return levels[max(levels)] if levels else []


def citygml_features(path: Path, source_crs: str | None) -> tuple[list[Footprint], CRS, int]:
    """Buildings, bridges and other structures of a CityGML file with their measured surfaces (rings as N×3
    arrays, file coordinates).

    Bridges and models without surface types get their roof, wall and ground roles from the direction of each
    surface, and their footprint from the surfaces seen from above.
    The tag names are resolved once per document, so the walk uses the parser's C-level tag filters."""
    root = ET.parse(path).getroot()
    tags = {element.tag for element in root.iter()}
    source_crs = source_crs or next((element.get("srsName") for element in root.iter()
                                      if element.get("srsName")), None)
    if not source_crs:
        raise ValueError("This CityGML file has no CRS. Enter its EPSG code when importing.")
    # Some CityGML exporters wrap a single EPSG code in compound-CRS syntax.
    # Leave real compound references (multiple components) intact.
    single = re.fullmatch(r"urn:ogc:def:crs,crs:EPSG::([0-9]+)", source_crs.strip(), re.I)
    crs = CRS.from_epsg(int(single[1])) if single else CRS.from_user_input(source_crs)
    roles = {tag: role for name, role in SURFACE_ROLES.items() for tag in tags_named(tags, name)}
    polygon_tags = [tag for name in ("Polygon", "Triangle", "PolygonPatch") for tag in tags_named(tags, name)]
    exterior, interior = set(tags_named(tags, "exterior")), set(tags_named(tags, "interior"))
    poslist_tags, pos_tags = tags_named(tags, "posList"), tags_named(tags, "pos")
    name_tags = set(tags_named(tags, "name"))
    structures = {tag: kind for name, kind in STRUCTURES.items() for tag in tags_named(tags, name)}
    results = []
    skipped = 0

    def rings_of(polygon):
        outer, holes = None, []
        for boundary in polygon:
            if boundary.tag not in exterior and boundary.tag not in interior:
                continue
            ring = gml_ring(boundary, poslist_tags, pos_tags)
            if ring is None:
                continue
            if boundary.tag in interior:
                holes.append(ring)
            elif outer is None:
                outer = ring
        return [outer, *holes] if outer is not None else None

    for building in root.iter():
        if building.tag not in structures:
            continue
        structure = structures[building.tag]
        surfaces = []
        ground = []
        read = set()
        for surface in building.iter():
            role = roles.get(surface.tag)
            if not role:
                continue
            for polygon_tag in polygon_tags:
                for polygon in surface.iter(polygon_tag):
                    rings = rings_of(polygon)
                    if rings is None:
                        continue
                    read.add(polygon)
                    surfaces.append({"role": role, "rings": rings})
                    if role == "ground":
                        ground.append(polygonal(Polygon(rings[0], rings[1:])))
        properties = {"geometry_source": "CityGML surfaces"}
        footprint = polygonal(unary_union(ground)) if structure is None else Polygon()
        if footprint.is_empty:
            for geometry in finest_geometry(building):
                for polygon_tag in polygon_tags:
                    for polygon in geometry.iter(polygon_tag):
                        rings = None if polygon in read else rings_of(polygon)
                        if rings is None:
                            continue
                        read.add(polygon)
                        up = ring_normal(rings[0])[2]
                        surfaces.append({"role": "roof" if up > 0.5 else "ground" if up < -0.5 else "wall", "rings": rings})
            seen = [polygonal(Polygon(*(lambda rings: (rings[0][:, :2], [ring[:, :2] for ring in rings[1:]]))(surface["rings"])))
                    for surface in surfaces if surface["role"] != "wall"]
            footprint = polygonal(unary_union([shape_ for shape_ in seen if not shape_.is_empty]))
            properties["footprint_source"] = "Surfaces seen from above"
        if footprint.is_empty:
            skipped += 1
            continue
        gid = next((value for key, value in building.attrib.items() if local_name(key) == "id"), None)
        label = next((node.text for node in building if node.tag in name_tags and node.text), None)
        external_id = gid or hashlib.sha256(normalize(footprint).wkb).hexdigest()[:20]
        if structure:
            properties["structure"] = structure
        results.append(Footprint(external_id, footprint, {"name": label, **properties}, surfaces))
    return results, crs, skipped


def osm_features(document: dict) -> tuple[list[Footprint], int]:
    elements = document.get("elements")
    if not isinstance(elements, list):
        raise ValueError("The Overpass response does not contain building data.")
    if document.get("remark"):
        raise ValueError(f"Overpass returned an incomplete result. {document['remark']}")

    def coordinates(geometry):
        return [(point["lon"], point["lat"]) for point in geometry]

    results = []
    used_ways = set()
    skipped = 0
    for element in elements:
        if element["type"] != "relation":
            continue
        members = element.get("members", [])
        lines: dict[str, list[LineString]] = {"outer": [], "inner": []}
        for member in members:
            role = member.get("role") or "outer"
            geometry = member.get("geometry") or []
            if role in lines and len(geometry) >= 2:
                lines[role].append(LineString(coordinates(geometry)))
        outer = unary_union(list(polygonize(lines["outer"])))
        inner = unary_union(list(polygonize(lines["inner"])))
        result = polygonal(outer.difference(inner))
        if result.is_empty:
            skipped += 1
            continue
        results.append(Footprint(f"relation/{element['id']}", result, element.get("tags", {})))
        used_ways.update(member["ref"] for member in members if member.get("type") == "way")
    ways = [element for element in elements if element["type"] == "way" and element["id"] not in used_ways]
    coordinates_of = [element.get("geometry") or [] for element in ways]
    closed = [len(points) >= 4 and points[0] == points[-1] for points in coordinates_of]
    skipped += closed.count(False)
    ways = [element for element, keep in zip(ways, closed) if keep]
    if ways:
        # All ways in one go: their rings, polygons and validity checks are built by GEOS directly.
        lengths = [len(element["geometry"]) for element in ways]
        flat = np.array([(point["lon"], point["lat"]) for element in ways for point in element["geometry"]],
                        dtype=np.float64)
        rings = shapely.linearrings(flat, indices=np.repeat(np.arange(len(ways)), lengths))
        geometries = polygonal_all(shapely.polygons(rings))
        empty = shapely.is_empty(geometries)
        skipped += int(empty.sum())
        results += [Footprint(f"way/{element['id']}", geometry, element.get("tags", {}))
                    for element, geometry, bad in zip(ways, geometries, empty) if not bad]
    return results, skipped


def osm_cells(region: Region, size_km: float = OSM_CELL_KM) -> list[Region]:
    """Split a region into cells of at most about ``size_km`` per side."""
    cells = []
    for part in region.parts():
        middle = math.radians((part.south + part.north) / 2)
        width_km = part.width * 111.32 * max(math.cos(middle), 0.01)
        height_km = (part.north - part.south) * 110.57
        columns, rows = max(1, math.ceil(width_km / size_km)), max(1, math.ceil(height_km / size_km))
        for row in range(rows):
            for column in range(columns):
                cells.append(Region(part.west + part.width * column / columns,
                                    part.south + (part.north - part.south) * row / rows,
                                    part.west + part.width * (column + 1) / columns,
                                    part.south + (part.north - part.south) * (row + 1) / rows))
    return cells


class Endpoints:
    """The Overpass servers for one download, best first.

    A server that answers moves to the front, a busy one to the back, and one that cannot be used
    from this computer (for example an untrusted TLS certificate) is skipped for the rest of the job."""

    def __init__(self, endpoints=None):
        self.order = list(endpoints or OVERPASS_ENDPOINTS)
        self.unusable: dict[str, str] = {}

    def __iter__(self):
        return iter([endpoint for endpoint in self.order if endpoint not in self.unusable])

    def worked(self, endpoint):
        self.order.remove(endpoint)
        self.order.insert(0, endpoint)

    def busy(self, endpoint):
        self.order.remove(endpoint)
        self.order.append(endpoint)

    def unusable_reason(self, endpoint, reason):
        self.unusable[endpoint] = reason


class OverpassUnavailable(ValueError):
    """No server answered this time; ``transient`` failures are worth waiting for."""

    def __init__(self, message, transient=True):
        super().__init__(message)
        self.transient = transient


def host(endpoint: str) -> str:
    return endpoint.split("/")[2]


def error_page(payload: bytes) -> str:
    """The reason in an Overpass HTML or XML error page ("rate_limited", "runtime error: …")."""
    text = payload[:4000].decode("utf-8", "replace")
    found = re.search(r"<strong[^>]*>\s*Error\s*</strong>\s*:?\s*([^<]+)", text) or \
        re.search(r"<remark>\s*([^<]+)", text)
    return " ".join(found.group(1).split())[:120] if found else "not a JSON answer"


def overpass_query(project: Project, region: Region, refresh: bool, endpoints: Endpoints | None = None,
                   build_query=None) -> tuple[Path, dict]:
    """Run one cached query (buildings unless told otherwise); returns the cached file and its document."""
    import ssl

    query = (build_query or osm_query)(region)
    cached = overpass_cache(project, region, build_query)
    if cached.is_file() and not refresh:
        return cached, json.loads(cached.read_text(encoding="utf-8"))
    endpoints = endpoints or Endpoints()
    failures = []
    for endpoint in endpoints:
        request = urllib.request.Request(
            endpoint, data=urllib.parse.urlencode({"data": query}).encode(),
            headers={"User-Agent": f"TerraBlender/{__version__} (https://github.com/inimodo/TerraBlender)"},
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = response.read(64 * 1024 * 1024 + 1)
            if len(payload) > 64 * 1024 * 1024:
                raise OverpassTooLarge("The Overpass response is too large.")
            try:
                document = json.loads(payload)
            except ValueError:
                reason = error_page(payload)
                if "runtime error" in reason and ("timed out" in reason or "memory" in reason):
                    raise OverpassTooLarge(reason)
                failures.append(f"{host(endpoint)}: {reason}")
                endpoints.busy(endpoint)
                continue
            endpoints.worked(endpoint)
            break
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504}:
                raise OverpassUnavailable(f"Overpass ({host(endpoint)}) returned HTTP {error.code}. "
                                          "Check network access or import a local file.", transient=False) from error
            label = {429: "too many requests", 502: "busy", 503: "busy", 504: "timed out"}.get(error.code, "error")
            failures.append(f"{host(endpoint)}: HTTP {error.code} ({label})")
            endpoints.busy(endpoint)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(reason):
                # Retrying cannot help: this computer does not trust the server's certificate.
                endpoints.unusable_reason(endpoint, "certificate not trusted on this computer")
                failures.append(f"{host(endpoint)}: certificate not trusted on this computer")
                continue
            failures.append(f"{host(endpoint)}: {'timed out' if isinstance(reason, TimeoutError) else reason}")
            endpoints.busy(endpoint)
    else:
        failures += [f"{host(e)}: {reason}" for e, reason in endpoints.unusable.items()
                     if not any(f.startswith(host(e) + ":") for f in failures)]
        raise OverpassUnavailable("No Overpass server answered (" + "; ".join(failures) + ").")
    if document.get("remark") and "runtime error" in document["remark"]:
        raise OverpassTooLarge(document["remark"])
    if not isinstance(document, dict) or not isinstance(document.get("elements"), list):
        raise ValueError("The Overpass response does not contain map data.")
    if document.get("remark"):
        raise ValueError(f"Overpass returned an incomplete result. {document['remark']}")
    # Keep an immutable copy even when the cached query is refreshed.
    with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as stream:
        stream.write(payload)
        temporary = Path(stream.name)
    temporary.replace(cached)
    cached.with_suffix(".endpoint").write_text(endpoint, encoding="utf-8")
    return cached, document


class OverpassTooLarge(ValueError):
    """The server could not answer the query within its time or memory limits."""


def check_osm_area(region: Region) -> None:
    area = region.area_km2()
    if area > OSM_LIMIT_KM2:
        raise ValueError(f"The area is {area:,.0f} km². OpenStreetMap buildings can be downloaded for areas "
                         f"up to {OSM_LIMIT_KM2:,} km²; choose a smaller area, or import a local extract "
                         "(for example from Geofabrik) as GeoJSON.")


def osm_part_imported(project: Project, path: Path) -> bool:
    """Whether this exact Overpass download is already a source of the project."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    retained = project.relative(project.file("data/osm") / f"{digest.hexdigest()}{path.suffix.lower()}")
    with project.connect() as connection:
        return connection.execute("SELECT 1 FROM sources WHERE path = ?", (retained,)).fetchone() is not None


def osm_parts(region: Region) -> list[Region]:
    """The parts a download is split into: the region itself when it is small."""
    check_osm_area(region)
    return osm_cells(region, OSM_PART_KM)


def download_osm(project: Project, region: Region, refresh: bool = False, check_cancel=lambda: None,
                 progress=lambda message: None, endpoints: Endpoints | None = None,
                 build_query=None, what: str = "buildings") -> Path:
    """Download OpenStreetMap buildings (or what ``build_query`` asks for) for a region of up to
    OSM_LIMIT_KM2 into one merged file.

    The region is fetched as separately cached cells, one request at a time, and merged. Large
    areas should be fetched part by part (see ``osm_parts``)."""
    check_osm_area(region)
    pending = osm_cells(region)
    elements, used, files, done, total = {}, set(), [], 0, len(pending)
    endpoints = endpoints if endpoints is not None else Endpoints()
    while pending:
        check_cancel()
        cell = pending.pop(0)
        progress(f"Downloading OpenStreetMap {what}, cell {done + 1} of {total}")
        cached = None
        try:
            for attempt in range(len(OSM_RETRY_WAITS) + 1):
                fresh = refresh or not overpass_cache(project, cell, build_query).is_file()
                try:
                    cached, document = overpass_query(project, cell, refresh, endpoints, build_query)
                    break
                except OverpassUnavailable as error:
                    if not error.transient or attempt == len(OSM_RETRY_WAITS) or not list(endpoints):
                        saved = (f" {done} of {total} cells are saved; retrying the job continues from there."
                                 if done else "")
                        raise OverpassUnavailable(
                            f"{error} The public Overpass servers are overloaded or unreachable; waited "
                            f"{sum(OSM_RETRY_WAITS[:attempt]) // 60} minutes.{saved} Try again later, or import a "
                            "local extract (for example from Geofabrik) as GeoJSON.", transient=False) from error
                    wait = OSM_RETRY_WAITS[attempt]
                    progress(f"Overpass servers busy; retry {attempt + 1} of {len(OSM_RETRY_WAITS)} in {wait} s "
                             f"(cell {done + 1} of {total})")
                    for _ in range(int(wait * 4 * OSM_PAUSE_S)):    # OSM_PAUSE_S = 0 in tests
                        check_cancel()
                        time.sleep(0.25)
        except OverpassTooLarge:
            if cell.width < 0.002:
                raise ValueError(f"Overpass could not return the {what} of a dense cell. "
                                 "Import a local extract instead.")
            parts = osm_cells_split(cell)
            pending[:0] = parts
            total += len(parts) - 1
            continue
        done += 1
        files.append(cached.name)
        recorded = cached.with_suffix(".endpoint")
        if recorded.is_file():
            used.add(recorded.read_text(encoding="utf-8").strip())
        for element in document["elements"]:
            elements[(element["type"], element["id"])] = element
        if fresh and pending:
            time.sleep(OSM_PAUSE_S)  # Be gentle with the shared public servers.
    if total == 1:
        return cached        # one cell: its cached answer is the download
    key = hashlib.sha256(json.dumps(sorted(files)).encode()).hexdigest()
    merged = project.file(f"data/osm/merged-{key}.json")
    if not merged.is_file() or refresh:
        document = {"version": 0.6, "generator": "TerraBlender merge of Overpass cells",
                    "cells": len(files), "elements": list(elements.values())}
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=merged.parent, delete=False) as stream:
            json.dump(document, stream)
            temporary = Path(stream.name)
        temporary.replace(merged)
        merged.with_suffix(".endpoint").write_text(", ".join(sorted(used)) or OVERPASS_ENDPOINT,
                                                   encoding="utf-8")
    return merged


def osm_cells_split(region: Region) -> list[Region]:
    """Four quarters of a region."""
    middle_x = region.west + region.width / 2
    middle_y = (region.south + region.north) / 2
    if middle_x > 180:
        middle_x -= 360
    return [Region(west, south, east, north)
            for west, east in ((region.west, middle_x), (middle_x, region.east))
            for south, north in ((region.south, middle_y), (middle_y, region.north))]


def osm_query(region: Region) -> str:
    queries = []
    for part in region.parts():
        bbox = f"{part.south:.7f},{part.west:.7f},{part.north:.7f},{part.east:.7f}"
        queries.extend(f'{kind}["building"]({bbox})' for kind in ("way", "relation"))
    query = "[out:json][timeout:35];(" + ";".join(queries) + ";);out geom;"
    return query


def overpass_cache(project: Project, region: Region, build_query=None) -> Path:
    query = (build_query or osm_query)(region)
    return project.file(f"data/osm/{hashlib.sha256(query.encode()).hexdigest()}.json")


def import_buildings(project: Project, source: Path, *, source_crs: str | None = None,
                     licence: str = "", osm: bool = False, region: Region | None = None,
                     check_cancel=lambda: None, vertical: dict | None = None,
                     original_name: str | None = None, pool=None) -> str:
    """Import buildings. ``original_name`` keeps IDs stable when a retained copy is re-imported.

    Parsing and reprojection run in ``pool`` (a process pool) when given, so several files are read on
    all CPU cores at once; duplicate checks and the database write are serialized."""
    arguments = (str(project.path), str(source), source_crs, licence, osm, region.values() if region else None,
                 vertical, original_name)
    prepared = pool.submit(prepare_import, *arguments).result() if pool else prepare_import(*arguments)
    check_cancel()
    with IMPORT_LOCK:
        return commit_import(project, prepared, osm)


IMPORT_LOCK = threading.Lock()


@functools.lru_cache(maxsize=32)
def transformer(source, target) -> Transformer:
    return Transformer.from_crs(source, target, always_xy=True)


def prepare_import(project_path: str, source: str, source_crs: str | None, licence: str, osm: bool,
                   region_values, vertical: dict | None, original_name: str | None) -> dict:
    """Read, validate and reproject one building file. Runs in a worker process."""
    project = Project(project_path)
    source = Path(source)
    region = Region(*region_values) if region_values else None
    kind = "citygml" if source.suffix.lower() in {".gml", ".xml", ".citygml"} else "imported"
    provider = "OpenStreetMap" if osm else "CityGML" if kind == "citygml" else "GeoJSON"
    retained, digest = store_input(project, source, "osm" if osm else kind)
    if osm:
        features, skipped = osm_features(json.loads(retained.read_text(encoding="utf-8")))
        crs = WGS84
    elif kind == "citygml":
        features, crs, skipped = citygml_features(retained, source_crs)
    else:
        features, crs, skipped = geojson_features(retained, source_crs)
    if not features:
        raise ValueError("No valid building polygons were found in the selected data.")
    # Heights keep the file's vertical reference. A compound CRS must not trigger a
    # hidden geoid conversion; the import's height-reference option handles datums.
    horizontal = crs.sub_crs_list[0] if crs.is_compound else crs
    if region:
        lon, lat = region.center
    else:
        west, south, east, north = zip(*(feature.geometry.bounds for feature in features))
        lon, lat = transformer(horizontal, WGS84).transform(
            (min(west) + max(east)) / 2, (min(south) + max(north)) / 2, errcheck=True)
    settings = ensure_reference(project, lon, lat)
    projection = transformer(horizontal, settings["crs"])
    origin_x, origin_y, origin_z = settings["origin"]
    filename = original_name or source.name
    namespace = "osm" if osm else f"{provider}/{Path(filename).stem}"
    metadata = {"filename": filename, "crs": crs.to_string(),
                "licence": "ODbL 1.0" if osm else licence.strip() or "Unspecified by the importer"}
    if kind == "citygml" and not osm:
        from .heights import vertical_setting

        setting = vertical_setting({"vertical": vertical})
        if setting["mode"] != "source":
            metadata["vertical"] = setting
        if crs.is_compound:
            metadata["vertical_crs"] = crs.sub_crs_list[-1].name
    if osm:
        recorded = source.with_suffix(".endpoint")
        endpoint = recorded.read_text(encoding="utf-8").strip() if recorded.is_file() else OVERPASS_ENDPOINT
        metadata.update(attribution=OSM_ATTRIBUTION, endpoint=endpoint, region=region.values() if region else None)
    surfaces_of = local_surfaces(features, projection, settings["origin"])
    locals_ = local_geometries([feature.geometry for feature in features], settings, projection)
    usable = ~shapely.is_empty(locals_) & (shapely.area(locals_) >= 0.01)
    skipped += int((~usable).sum())
    footprints = shapely.to_geojson(locals_[usable])
    bounds = shapely.bounds(locals_[usable]).tolist()
    rows, previews = [], []
    chosen = [(feature, surfaces, local) for feature, surfaces, local, keep
              in zip(features, surfaces_of, locals_, usable) if keep]
    for (feature, surfaces, local), footprint, box_ in zip(chosen, footprints, bounds):
        building_id = uuid.uuid5(uuid.NAMESPACE_URL, f"terrablender:{namespace}/{feature.external_id}").hex
        kind_label = STRUCTURE_LABELS.get(structure_of(feature.properties), "Building")
        name = str(feature.properties.get("name") or "").strip() or f"{kind_label} {feature.external_id}"
        height, height_source = height_and_source(feature.properties)
        listed = [{"role": role, "rings": [ring.tolist() for ring in rings]} for role, rings in surfaces] \
            if surfaces else None
        rows.append((building_id, feature.external_id, str(name), footprint,
                     json.dumps(feature.properties, ensure_ascii=False), json.dumps(listed) if listed else None,
                     height, height_source, *box_))
        previews.append({"id": building_id, "footprint": local, "height": height,
                         "surfaces": [{"role": role, "rings": rings} for role, rings in surfaces] if surfaces else None})
    preview = None
    try:
        preview = import_preview(project, previews, metadata)
    except Exception as error:  # The viewport builds the preview itself when this fails.
        logging.warning("Preview of %s could not be prepared during import: %s", filename, error)
    return {"provider": provider, "retained": str(retained), "digest": digest, "metadata": metadata,
            "filename": filename, "rows": rows, "skipped": skipped, "preview": preview,
            "geometries": shapely.to_wkb(locals_[usable]).tolist()}


def local_surfaces(features: list[Footprint], projection: Transformer, origin) -> list[list | None]:
    """Every feature's surfaces in project coordinates (rounded to 0.1 mm), reprojected in one call."""
    rings = [ring for feature in features for surface in (feature.surfaces or []) for ring in surface["rings"]]
    if not rings:
        return [None] * len(features)
    points = np.concatenate([np.asarray(ring, dtype=np.float64)[:, :3] for ring in rings])
    xs, ys = projection.transform(points[:, 0], points[:, 1], errcheck=True)
    local = np.round(np.column_stack([np.asarray(xs) - origin[0], np.asarray(ys) - origin[1],
                                      points[:, 2] - origin[2]]), 4)
    ends = np.cumsum([len(ring) for ring in rings])
    pieces = iter(np.split(local, ends[:-1]))
    result = []
    for feature in features:
        if not feature.surfaces:
            result.append(None)
            continue
        result.append([(surface["role"], [next(pieces) for _ in surface["rings"]]) for surface in feature.surfaces])
    return result


def import_preview(project: Project, buildings: list[dict], metadata: dict) -> dict | None:
    """Preview arrays of the imported buildings, built here in the import worker so the viewport does not
    have to: the same arrays preview_cache.build_source would compute from the stored rows."""
    from .heights import vertical_setting
    from .preview_cache import grid_for, preview_arrays

    terrain = project.state("terrain")
    directory = str(project.file(terrain["path"])) if terrain else None
    setting = vertical_setting({"vertical": metadata.get("vertical")})
    for building in buildings:
        building["vertical"] = setting
    arrays = preview_arrays(buildings, grid_for(directory))
    return {**arrays, "terrain": directory}



def commit_import(project: Project, prepared: dict, osm: bool) -> str:
    """Resolve duplicates against buildings already in the project and write the new rows."""
    rows, filename, provider = prepared["rows"], prepared["filename"], prepared["provider"]
    skipped = prepared["skipped"]
    geometries = list(shapely.from_wkb(prepared["geometries"])) if "geometries" in prepared else \
        [shape(json.loads(row[3])) for row in rows]
    duplicates, replaced, kept = 0, [], 0
    columns = "b.id, b.external_id, b.footprint, b.active_version, b.properties"
    if rows:
        bounds = (min(row[8] for row in rows), min(row[9] for row in rows),
                  max(row[10] for row in rows), max(row[11] for row in rows))
        if osm:
            # Measured or user-supplied buildings take precedence over OpenStreetMap footprints.
            # A bridge does not stand for the buildings below it.
            others = [row for row in project.buildings_near(bounds, 1.0, "s.provider != 'OpenStreetMap'", columns=columns)
                      if not structure_of(row["properties"])]
            overlap = overlapping(geometries, footprints_of(others))
            duplicates = len(overlap)
            rows = [row for index, row in enumerate(rows) if index not in overlap]
        else:
            # Neighbouring CityGML tiles often both contain the buildings on their shared border.
            ids = {row[0] for row in rows}
            twins = [row for row in project.buildings_near(bounds, 1.0, "s.provider != 'OpenStreetMap'",
                                                            columns=columns)
                     if row["id"] not in ids and json.loads(row["source_metadata"]).get("filename") != filename]
            by_external = {}
            for row in twins:
                by_external.setdefault(row["external_id"], []).append(row)
            for index, row in enumerate(rows):
                candidates = by_external.get(row[1])
                if candidates and overlapping([geometries[index]], footprints_of(candidates), share=0.8):
                    duplicates += 1
                    rows[index] = None
            geometries = [geometry for geometry, row in zip(geometries, rows) if row]
            rows = [row for row in rows if row]
            existing = project.buildings_near(bounds, 1.0, "s.provider = 'OpenStreetMap'", columns=columns)
            matches = overlapping(footprints_of(existing), [geometry for geometry, row in zip(geometries, rows)
                                                            if not structure_of(row[4])])
            for index in sorted(matches):
                row = existing[index]
                # Generated OSM buildings keep their assets; only untouched footprints are replaced.
                (replaced if not row["active_version"] and not row["job_state"] else []).append(row["id"])
            kept = len(matches) - len(replaced)
    if not rows and duplicates:
        return f"All {duplicates} buildings are already present from other sources."
    if not rows:
        raise ValueError("The selected input contains no usable building footprints.")
    with project.connect() as connection:
        source_id = register_source(connection, project, Path(prepared["retained"]), prepared["digest"],
                                    "buildings", provider, prepared["metadata"])
        connection.executemany("""
            INSERT INTO buildings(id, external_id, name, footprint, properties, surfaces, height,
                                  height_source, minx, miny, maxx, maxy, source_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name, footprint = excluded.footprint, properties = excluded.properties,
                surfaces = excluded.surfaces, height = excluded.height, height_source = excluded.height_source,
                minx = excluded.minx, miny = excluded.miny, maxx = excluded.maxx, maxy = excluded.maxy,
                source_id = excluded.source_id
        """, [(*row, source_id) for row in rows])
        for building_id in replaced:
            connection.execute("DELETE FROM buildings WHERE id = ? AND active_version IS NULL AND NOT EXISTS "
                               "(SELECT 1 FROM jobs WHERE building_id = ?)", (building_id, building_id))
        stored = connection.execute("SELECT metadata FROM sources WHERE id = ?", (source_id,)).fetchone()[0]
        ids = [row[0] for row in connection.execute("SELECT id FROM buildings WHERE source_id = ?", (source_id,))]
        if prepared.get("preview"):
            try:
                save_import_preview(project, prepared["preview"], source_id, stored, ids)
            except Exception as error:  # The viewport builds the preview itself when this fails.
                logging.warning("Preview of %s was not saved: %s", filename, error)
        project.touch(connection)
    message = f"Imported {len(rows)} buildings from {provider}. Skipped {skipped}."
    structures = sum(bool(structure_of(row[4])) for row in rows)
    if structures:
        message += f" Includes {structures} bridge{'s' if structures != 1 else ''} or other large structure{'s' if structures != 1 else ''}."
    if duplicates:
        message += f" {duplicates} already present from other sources."
    if replaced:
        message += f" Replaced {len(replaced)} overlapping OpenStreetMap footprints."
    if kept:
        message += f" {kept} overlapping OpenStreetMap buildings with generated assets were kept."
    return message


def save_import_preview(project: Project, preview: dict, source_id: str, metadata: str, ids: list[str]) -> None:
    """Save the preview built during the import under the key the viewport will look for, when it covers
    exactly the source's buildings (duplicates left out, or earlier rows of the same source, change that)."""
    from .preview_cache import cache_directory, save_preview, source_key

    failed = {item.split(":")[0] for item in preview["failures"]}
    if set(preview["ids"]) | failed != set(ids):
        keep = set(ids)
        if not keep <= set(preview["ids"]) | failed:
            return
        # Some previewed buildings were left out as duplicates: drop their triangles.
        index = np.array([identity in keep for identity in preview["ids"]], dtype=bool)
        if not len(index):
            return
        renumber = np.cumsum(index) - 1
        chosen = index[preview["owners"]]
        preview = {**preview, "ids": [identity for identity in preview["ids"] if identity in keep],
                   "triangles": preview["triangles"][chosen],
                   "owners": renumber[preview["owners"][chosen]].astype(np.uint32),
                   "failures": [item for item in preview["failures"] if item.split(":")[0] in keep]}
    key = source_key(source_id, metadata, ids, preview["terrain"])
    save_preview(cache_directory(project) / f"{key}.npz", preview)


def footprints_of(rows) -> list:
    """The footprints of building rows, parsed in one call."""
    return list(shapely.from_geojson([row["footprint"] for row in rows])) if rows else []


def overlapping(geometries, footprints, share=0.5) -> set[int]:
    """Indices of geometries that cover at least ``share`` of themselves or of an existing footprint."""
    if not len(geometries) or not len(footprints):
        return set()
    geometries, footprints = np.asarray(geometries, dtype=object), np.asarray(footprints, dtype=object)
    tree = STRtree(footprints)
    index, candidate = tree.query(geometries, predicate="intersects")
    if not len(index):
        return set()
    smaller = np.minimum(shapely.area(geometries[index]), shapely.area(footprints[candidate]))
    # Their bounding boxes' overlap bounds the common area: most touching pairs are ruled out without
    # computing an intersection.
    first, second = shapely.bounds(geometries[index]), shapely.bounds(footprints[candidate])
    width = np.minimum(first[:, 2], second[:, 2]) - np.maximum(first[:, 0], second[:, 0])
    height = np.minimum(first[:, 3], second[:, 3]) - np.maximum(first[:, 1], second[:, 1])
    possible = np.clip(width, 0, None) * np.clip(height, 0, None) >= share * smaller
    index, candidate, smaller = index[possible], candidate[possible], smaller[possible]
    common = shapely.area(shapely.intersection(geometries[index], footprints[candidate]))
    return set(index[common >= share * smaller].tolist())
