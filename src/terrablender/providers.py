"""Import open building data and retain original source files and attribution."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from pyproj import CRS, Transformer
from shapely import normalize
from shapely.geometry import LineString, MultiPolygon, Polygon, mapping, shape
from shapely.ops import polygonize, unary_union

from . import __version__
from .geo import Region, WGS84, ensure_reference, local_geometry, polygonal
from .project import Project, now


OSM_ATTRIBUTION = "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)"
OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"
# Public instances tried in order when the main server is unreachable or overloaded.
OVERPASS_ENDPOINTS = (OVERPASS_ENDPOINT, "https://overpass.kumi.systems/api/interpreter",
                      "https://maps.mail.ru/osm/tools/overpass/api/interpreter")
OSM_LIMIT_KM2 = 25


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


def gml_ring(ring: ET.Element) -> list[list[float]]:
    for element in ring.iter():
        if element.text and local_name(element.tag) == "posList":
            dimension = int(element.get("srsDimension", ring.get("srsDimension", "3")))
            coordinates = [float(value) for value in element.text.split()]
            if dimension == 3 and len(coordinates) >= 9 and len(coordinates) % dimension == 0:
                return [coordinates[i:i + 3] for i in range(0, len(coordinates), 3)]
    positions = [list(map(float, child.text.split())) for child in ring.iter()
                 if local_name(child.tag) == "pos" and child.text]
    return positions if len(positions) >= 3 and all(len(point) == 3 for point in positions) else []


def citygml_features(path: Path, source_crs: str | None) -> tuple[list[Footprint], CRS, int]:
    root = ET.parse(path).getroot()
    source_crs = source_crs or next((element.get("srsName") for element in root.iter()
                                      if element.get("srsName")), None)
    if not source_crs:
        raise ValueError("This CityGML file has no CRS. Enter its EPSG code when importing.")
    # Some CityGML exporters wrap a single EPSG code in compound-CRS syntax.
    # Leave real compound references (multiple components) intact.
    single = re.fullmatch(r"urn:ogc:def:crs,crs:EPSG::([0-9]+)", source_crs.strip(), re.I)
    crs = CRS.from_epsg(int(single[1])) if single else CRS.from_user_input(source_crs)
    surface_names = {"RoofSurface": "roof", "WallSurface": "wall", "GroundSurface": "ground"}
    results = []
    skipped = 0
    for building in root.iter():
        if local_name(building.tag) != "Building":
            continue
        surfaces = []
        ground = []
        for surface in building.iter():
            role = surface_names.get(local_name(surface.tag))
            if not role:
                continue
            for polygon in surface.iter():
                if local_name(polygon.tag) != "Polygon":
                    continue
                rings = {}
                for boundary in polygon:
                    ring = next((node for node in boundary.iter()
                                 if local_name(node.tag) == "LinearRing"), None)
                    if ring is not None and (coordinates := gml_ring(ring)):
                        rings.setdefault(local_name(boundary.tag), []).append(coordinates)
                if not rings.get("exterior"):
                    continue
                exterior = rings["exterior"][0]
                holes = rings.get("interior", [])
                surfaces.append({"role": role, "rings": [exterior, *holes]})
                if role == "ground":
                    ground.append(polygonal(Polygon(exterior, holes)))
        footprint = polygonal(unary_union(ground))
        if footprint.is_empty:
            skipped += 1
            continue
        gid = next((value for key, value in building.attrib.items() if local_name(key) == "id"), None)
        label = next((node.text for node in building if local_name(node.tag) == "name" and node.text), None)
        external_id = gid or hashlib.sha256(normalize(footprint).wkb).hexdigest()[:20]
        results.append(Footprint(external_id, footprint, {"name": label, "geometry_source": "CityGML surfaces"}, surfaces))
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
    for element in elements:
        if element["type"] != "way" or element["id"] in used_ways:
            continue
        points = coordinates(element.get("geometry", []))
        if len(points) < 4 or points[0] != points[-1]:
            skipped += 1
            continue
        geometry = polygonal(Polygon(points))
        if geometry.is_empty:
            skipped += 1
            continue
        results.append(Footprint(f"way/{element['id']}", geometry, element.get("tags", {})))
    return results, skipped


def download_osm(project: Project, region: Region, refresh: bool = False) -> Path:
    if region.area_km2() > OSM_LIMIT_KM2:
        raise ValueError(f"Choose an area of at most {OSM_LIMIT_KM2} km² per Overpass download.")
    queries = []
    for part in region.parts():
        bbox = f"{part.south:.7f},{part.west:.7f},{part.north:.7f},{part.east:.7f}"
        queries.extend(f'{kind}["building"]({bbox})' for kind in ("way", "relation"))
    query = "[out:json][timeout:35];(" + ";".join(queries) + ";);out geom;"
    cache_key = hashlib.sha256(query.encode()).hexdigest()
    cached = project.file(f"data/osm/{cache_key}.json")
    if cached.is_file() and not refresh:
        return cached
    failures = []
    for endpoint in OVERPASS_ENDPOINTS:
        request = urllib.request.Request(
            endpoint, data=urllib.parse.urlencode({"data": query}).encode(),
            headers={"User-Agent": f"TerraBlender/{__version__} (https://github.com/inimodo/TerraBlender)"},
        )
        try:
            with urllib.request.urlopen(request, timeout=50) as response:
                payload = response.read(64 * 1024 * 1024 + 1)
            if len(payload) > 64 * 1024 * 1024:
                raise ValueError("The Overpass response is too large. Select a smaller area.")
            try:
                document = json.loads(payload)
            except ValueError:
                failures.append(f"{endpoint.split('/')[2]}: incomplete response")
                continue
            break
        except urllib.error.HTTPError as error:
            if error.code not in {429, 502, 503, 504}:
                raise ValueError(f"Overpass returned HTTP {error.code}. Check network access or import a local file.") from error
            failures.append(f"{endpoint.split('/')[2]}: HTTP {error.code}")
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            failures.append(f"{endpoint.split('/')[2]}: {getattr(error, 'reason', error)}")
    else:
        if all("429" in failure for failure in failures):
            raise ValueError("Overpass is rate limiting requests. Wait before retrying or import a local file.")
        raise ValueError("No Overpass server could be reached (" + "; ".join(failures) + "). "
                         "Check network access or import a local file.")
    osm_features(document)
    # Keep an immutable copy even when the cached query is refreshed.
    with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as stream:
        stream.write(payload)
        temporary = Path(stream.name)
    temporary.replace(cached)
    cached.with_suffix(".endpoint").write_text(endpoint, encoding="utf-8")
    return cached


def import_buildings(project: Project, source: Path, *, source_crs: str | None = None,
                     licence: str = "", osm: bool = False, region: Region | None = None,
                     check_cancel=lambda: None, vertical: dict | None = None,
                     original_name: str | None = None) -> str:
    """Import buildings. ``original_name`` keeps IDs stable when a retained copy is re-imported."""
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
        lon, lat = Transformer.from_crs(horizontal, WGS84, always_xy=True).transform(
            (min(west) + max(east)) / 2, (min(south) + max(north)) / 2, errcheck=True)
    settings = ensure_reference(project, lon, lat)
    projection = Transformer.from_crs(horizontal, settings["crs"], always_xy=True)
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
    rows = []
    for feature in features:
        check_cancel()
        local = local_geometry(feature.geometry, crs, settings, transformer=projection)
        if local.is_empty or local.area < 0.01:
            skipped += 1
            continue
        building_id = uuid.uuid5(uuid.NAMESPACE_URL, f"terrablender:{namespace}/{feature.external_id}").hex
        name = feature.properties.get("name") or f"Building {feature.external_id}"
        height, height_source = height_and_source(feature.properties)
        surfaces = None
        if feature.surfaces:
            surfaces = []
            for surface in feature.surfaces:
                rings = []
                for ring in surface["rings"]:
                    xs, ys = projection.transform(*list(zip(*ring))[:2], errcheck=True)
                    zs = [point[2] for point in ring]
                    rings.append([[x - origin_x, y - origin_y, z - origin_z] for x, y, z in zip(xs, ys, zs)])
                surfaces.append({"role": surface["role"], "rings": rings})
        rows.append((building_id, feature.external_id, str(name), json.dumps(mapping(local)),
                     json.dumps(feature.properties, ensure_ascii=False), json.dumps(surfaces) if surfaces else None,
                     height, height_source))
    if not rows:
        raise ValueError("The selected input contains no usable building footprints.")
    check_cancel()
    with project.connect() as connection:
        source_id = register_source(connection, project, retained, digest, "buildings", provider, metadata)
        connection.executemany("""
            INSERT INTO buildings(id, external_id, name, footprint, properties, surfaces, height,
                                  height_source, source_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name, footprint = excluded.footprint, properties = excluded.properties,
                surfaces = excluded.surfaces, height = excluded.height, height_source = excluded.height_source,
                source_id = excluded.source_id
        """, [(*row, source_id) for row in rows])
        project.touch(connection)
    return f"Imported {len(rows)} buildings from {provider}. Skipped {skipped}."
