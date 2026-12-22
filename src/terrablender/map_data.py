"""OpenStreetMap features other than buildings: roads, railways, water, green areas and street furniture.

The raw Overpass answers are kept in the project like every other download and registered as sources of kind
``map``. ``load_map`` classifies them and converts them to project-local metres; the source view draws the
result, the terrain tool grades roads with it and the placement planner reads objects from it. Nothing is
invented here: a feature exists only when OpenStreetMap has it, and road widths that are not tagged are marked
as assumed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from .geo import Region, WGS84, ensure_reference, polygonal
from .project import Project
from .providers import (OSM_ATTRIBUTION, OVERPASS_ENDPOINT, Endpoints, download_osm, metres, osm_parts, register_source,
                        store_input)

CACHE_VERSION = 2

# Roads: assumed carriageway widths in metres, used only where OSM has no width or lanes tag.
ROAD_WIDTHS = {
    "motorway": 15.0, "trunk": 14.0, "primary": 11.0, "secondary": 9.0, "tertiary": 7.5, "residential": 6.0,
    "unclassified": 6.0, "living_street": 5.0, "service": 3.5, "busway": 6.5, "road": 6.0, "track": 3.0,
    "motorway_link": 6.0, "trunk_link": 6.0, "primary_link": 5.5, "secondary_link": 5.5, "tertiary_link": 5.0,
}
PATH_WIDTHS = {"pedestrian": 5.0, "footway": 2.0, "path": 1.5, "cycleway": 2.0, "steps": 2.0, "bridleway": 2.0,
               "corridor": 2.0}
LANE_M = 3.1

# Object categories shared by the map, the asset library and the placement planner.
OBJECTS = {
    "tree": ("Tree", "#5fa35a"),
    "street_lamp": ("Street lamp", "#ffd479"),
    "traffic_light": ("Traffic light", "#ff6b5e"),
    "traffic_sign": ("Traffic sign", "#ef8f8f"),
    "bench": ("Bench", "#c79a68"),
    "waste_basket": ("Trash can", "#d28f3f"),
    "recycling": ("Waste container", "#7bbf6a"),
    "bollard": ("Bollard", "#c9cfd6"),
    "hydrant": ("Fire hydrant", "#e5484d"),
    "post_box": ("Post box", "#f2c230"),
    "bicycle_stand": ("Bicycle stand", "#6aa8e8"),
    "bus_stop": ("Bus stop", "#4fc3c8"),
    "street_cabinet": ("Street cabinet", "#9aa5b1"),
    "advertising": ("Advertising column", "#b58ae0"),
    "utility_pole": ("Utility pole", "#a58c74"),
    "fountain": ("Fountain", "#66b7ea"),
    "car": ("Car", "#8fb3ff"),
}
LINES = {"road": ("Roads", "#d9b36c"), "path": ("Paths", "#c9c2b2"), "rail": ("Railways", "#a78bd0"),
         "waterway": ("Waterways", "#4f9fe0"), "barrier": ("Walls and fences", "#8d7f74"),
         "tree_row": ("Tree rows", "#5fa35a")}
AREAS = {"water": ("Water", "#3f8fd6"), "green": ("Green areas", "#58a05a"), "forest": ("Forest", "#3d7f4a"),
         "parking": ("Parking", "#8c98a8"), "plaza": ("Pedestrian areas", "#c9c2b2"), "sport": ("Sports areas", "#c98f5a"),
         "roadway": ("Road areas", "#d9b36c")}
# Groups that can be shown and hidden in the source view.
GROUPS = {"map_roads": ("Roads, paths and railways", ("road", "path", "rail", "barrier", "roadway")),
          "map_areas": ("Water and green areas", ("water", "green", "forest", "parking", "plaza", "sport", "waterway")),
          "map_objects": ("Trees and street furniture", (*OBJECTS, "tree_row"))}

POINT_FILTERS = (
    'node["natural"="tree"]', 'node["highway"~"^(street_lamp|traffic_signals|stop|give_way|bus_stop)$"]',
    'node["amenity"~"^(bench|waste_basket|recycling|waste_disposal|bicycle_parking|post_box|fountain)$"]',
    'node["barrier"="bollard"]', 'node["emergency"="fire_hydrant"]', 'node["traffic_sign"]',
    'node["man_made"~"^(street_cabinet|utility_pole)$"]', 'node["advertising"~"^(column|billboard|poster_box)$"]',
    'node["power"="pole"]', 'node["highway"="crossing"]',
)
WAY_FILTERS = (
    'way["highway"]', 'way["railway"~"^(rail|tram|light_rail|subway|narrow_gauge|funicular)$"]',
    'way["waterway"~"^(river|stream|canal|ditch|drain)$"]', 'way["natural"~"^(water|wood|scrub|grassland|tree_row|sand|beach|bare_rock|scree|shingle|heath)$"]',
    'way["landuse"~"^(grass|meadow|forest|village_green|recreation_ground|cemetery|allotments|orchard|vineyard|basin|reservoir|farmland)$"]',
    'way["area:highway"]', 'way["place"="square"]',
    'way["leisure"~"^(park|garden|pitch|playground|swimming_pool|golf_course)$"]', 'way["amenity"="parking"]',
    'way["barrier"~"^(fence|wall|hedge|retaining_wall|city_wall)$"]',
    'relation["natural"~"^(water|wood)$"]', 'relation["landuse"~"^(grass|meadow|forest|basin|reservoir)$"]',
    'relation["leisure"~"^(park|garden)$"]',
)


def map_query(region: Region) -> str:
    parts = []
    for part in region.parts():
        bbox = f"{part.south:.7f},{part.west:.7f},{part.north:.7f},{part.east:.7f}"
        parts += [f"{item}({bbox})" for item in (*POINT_FILTERS, *WAY_FILTERS)]
    return "[out:json][timeout:60];(" + ";".join(parts) + ";);out geom;"


def classify_object(tags: dict) -> str | None:
    """The object category of a mapped point."""
    highway, amenity, man_made = tags.get("highway"), tags.get("amenity"), tags.get("man_made")
    if tags.get("natural") == "tree":
        return "tree"
    if highway in {"street_lamp", "traffic_signals", "bus_stop"}:
        return {"street_lamp": "street_lamp", "traffic_signals": "traffic_light", "bus_stop": "bus_stop"}[highway]
    if highway in {"stop", "give_way"} or tags.get("traffic_sign"):
        return "traffic_sign"
    if amenity in {"bench", "post_box", "fountain", "waste_basket"}:
        return amenity
    if amenity in {"recycling", "waste_disposal"}:
        # Recycling centres are places, not containers standing on the street.
        return None if tags.get("recycling_type") == "centre" else "recycling"
    if amenity == "bicycle_parking":
        return "bicycle_stand"
    if tags.get("barrier") == "bollard":
        return "bollard"
    if tags.get("emergency") == "fire_hydrant":
        return "hydrant" if tags.get("fire_hydrant:type", "pillar") == "pillar" else None
    if highway == "crossing":
        return "crossing"
    if man_made == "street_cabinet":
        return "street_cabinet"
    if tags.get("advertising"):
        return "advertising"
    if man_made == "utility_pole" or tags.get("power") == "pole":
        return "utility_pole"
    return None


def classify_way(tags: dict, closed: bool) -> tuple[str, str] | None:
    """("line" or "area", category) of a mapped way, or None when it is not shown."""
    highway, landuse, leisure = tags.get("highway"), tags.get("landuse"), tags.get("leisure")
    natural = tags.get("natural")
    if highway:
        if highway in {"proposed", "construction", "platform", "elevator", "rest_area", "services", "razed"}:
            return None
        if closed and (tags.get("area") == "yes" or tags.get("area:highway")):
            return "area", "plaza"
        if highway in ROAD_WIDTHS:
            return "line", "road"
        return ("line", "path") if highway in PATH_WIDTHS else None
    if closed and tags.get("area:highway"):
        return "area", "roadway" if tags["area:highway"] in ROAD_WIDTHS else "plaza"
    if closed and tags.get("place") == "square":
        return "area", "plaza"
    if tags.get("railway"):
        return "line", "rail"
    if natural == "tree_row":
        return "line", "tree_row"
    if closed:
        if natural == "water" or landuse in {"basin", "reservoir"} or leisure == "swimming_pool":
            return "area", "water"
        if landuse == "forest" or natural in {"wood", "scrub"}:
            return "area", "forest"
        if tags.get("amenity") == "parking":
            return ("area", "parking") if tags.get("parking", "surface") in {"surface", "street_side", "lane"} else None
        if leisure == "pitch":
            return "area", "sport"
        if landuse or leisure or natural:
            return "area", "green"
    if tags.get("waterway"):
        return "line", "waterway"
    if tags.get("barrier"):
        return "line", "barrier"
    return None


def road_width(tags: dict) -> tuple[float, bool]:
    """Width in metres and whether it is assumed (no usable width or lanes tag)."""
    width = metres(tags.get("width")) or metres(tags.get("est_width"))
    if width and width <= 60:
        return width, False
    kind = tags.get("highway")
    try:
        lanes = float(tags.get("lanes", 0))
    except (TypeError, ValueError):
        lanes = 0
    if 0 < lanes <= 12 and kind in ROAD_WIDTHS:
        return lanes * LANE_M, True
    if kind:
        return ROAD_WIDTHS.get(kind) or PATH_WIDTHS.get(kind, 2.0), True
    return {"railway": 2.6, "waterway": 3.0}.get(next((key for key in ("railway", "waterway") if tags.get(key)), ""),
                                                 0.4), True


KEPT_TAGS = ("name", "highway", "lanes", "width", "surface", "bridge", "tunnel", "layer", "lit", "oneway", "leaf_type",
             "genus", "species", "height", "diameter_crown", "direction", "traffic_sign", "recycling_type", "parking",
             "parking:both", "parking:left", "parking:right", "parking:lane:both", "parking:lane:left",
             "parking:lane:right", "railway", "waterway", "natural", "landuse", "leisure", "barrier", "amenity",
             "capacity", "area", "area:highway", "sport", "crossing", "crossing:markings", "crossing:island", "gauge", "place", "service",
             "embedded", "maxspeed", "shelter", "support", "covered", "indoor", "location")


@dataclass
class MapData:
    """Classified features in project-local metres."""
    lines: list = field(default_factory=list)       # {id, category, xy, tags, width, assumed_width}
    areas: list = field(default_factory=list)       # {id, category, polygon, tags}
    points: list = field(default_factory=list)      # {id, category, x, y, tags}
    attribution: str = OSM_ATTRIBUTION
    key: str = ""

    def __bool__(self):
        return bool(self.lines or self.areas or self.points)

    def summary(self) -> str:
        roads = sum(line["category"] == "road" for line in self.lines)
        return f"{roads:,} roads, {len(self.areas):,} areas and {len(self.points):,} objects"

    def ground_roads(self):
        """Roads that lie on the terrain: no bridges, tunnels or covered ways."""
        return [line for line in self.lines if line["category"] in {"road", "path"} and on_ground(line["tags"])]


def on_ground(tags: dict) -> bool:
    layer = str(tags.get("layer", "0"))
    return tags.get("bridge", "no") == "no" and tags.get("tunnel", "no") == "no" and tags.get("covered", "no") == "no" \
        and layer in {"0", ""} and tags.get("indoor", "no") == "no"


def parse_map(elements: list[dict], transform) -> MapData:
    """Classify Overpass elements. ``transform`` maps longitude and latitude arrays to local x, y arrays."""
    data = MapData()
    nodes, ways, relations = [], [], []
    for element in elements:
        tags = element.get("tags") or {}
        kept = {key: tags[key] for key in KEPT_TAGS if key in tags}
        if element["type"] == "node":
            category = classify_object(tags)
            if category and tags.get("indoor", "no") == "no" and tags.get("location") != "underground":
                nodes.append((element, category, kept))
        elif element["type"] == "way":
            geometry = [point for point in element.get("geometry") or [] if point]
            closed = len(geometry) >= 4 and geometry[0] == geometry[-1]
            kind = classify_way(tags, closed)
            if kind and len(geometry) >= 2:
                ways.append((element["id"], geometry, *kind, tags, kept))
        elif element["type"] == "relation":
            kind = classify_way(tags, True)
            if kind and kind[0] == "area":
                relations.append((element, kind[1], kept))
    if nodes:
        xs, ys = transform(np.array([n[0]["lon"] for n in nodes]), np.array([n[0]["lat"] for n in nodes]))
        data.points = [{"id": f"node/{element['id']}", "category": category, "x": float(x), "y": float(y), "tags": kept}
                       for (element, category, kept), x, y in zip(nodes, xs, ys)]
    if ways:
        lengths = [len(way[1]) for way in ways]
        lon = np.array([point["lon"] for way in ways for point in way[1]])
        lat = np.array([point["lat"] for way in ways for point in way[1]])
        points = np.column_stack(transform(lon, lat))
        for way, xy in zip(ways, np.split(points, np.cumsum(lengths)[:-1])):
            identity, _, shape_kind, category, tags, kept = way
            if shape_kind == "area":
                polygon = polygonal(Polygon(xy))
                if not polygon.is_empty and polygon.area > 1:
                    data.areas.append({"id": f"way/{identity}", "category": category, "polygon": polygon, "tags": kept})
            else:
                width, assumed = road_width(tags)
                data.lines.append({"id": f"way/{identity}", "category": category, "xy": xy, "tags": kept,
                                   "width": width, "assumed_width": assumed})
    for element, category, kept in relations:
        rings = {"outer": [], "inner": []}
        for member in element.get("members", []):
            geometry = [point for point in member.get("geometry") or [] if point]
            role = member.get("role") or "outer"
            if role in rings and len(geometry) >= 2:
                xy = transform(np.array([p["lon"] for p in geometry]), np.array([p["lat"] for p in geometry]))
                rings[role].append(LineString(np.column_stack(xy)))
        # Noded together, so rings assembled from several ways close.
        outer = unary_union(list(polygonize(unary_union(rings["outer"])))) if rings["outer"] else Polygon()
        inner = unary_union(list(polygonize(unary_union(rings["inner"])))) if rings["inner"] else Polygon()
        polygon = polygonal(outer.difference(inner))
        if not polygon.is_empty:
            data.areas.append({"id": f"relation/{element['id']}", "category": category, "polygon": polygon, "tags": kept})
    return data


def fetch_map(project: Project, region: Region, refresh: bool, check_cancel, progress) -> str:
    """Download map features part by part and register each answer as a source of the project."""
    parts = osm_parts(region)
    ensure_reference(project, *region.center)
    endpoints = Endpoints()
    counts = 0
    for index, part in enumerate(parts):
        check_cancel()
        prefix = f"Part {index + 1} of {len(parts)} · " if len(parts) > 1 else ""
        path = download_osm(project, part, refresh, check_cancel, lambda message: progress(prefix + message), endpoints,
                            map_query, "roads, trees and street furniture")
        progress(prefix + "Saving map data")
        document = json.loads(path.read_text(encoding="utf-8"))
        counts += len(document["elements"])
        retained, digest = store_input(project, path, "osm")
        recorded = path.with_suffix(".endpoint")
        metadata = {"filename": "OpenStreetMap map features", "crs": "EPSG:4326", "licence": "ODbL 1.0",
                    "attribution": OSM_ATTRIBUTION, "region": part.values(),
                    "endpoint": recorded.read_text(encoding="utf-8").strip() if recorded.is_file() else OVERPASS_ENDPOINT}
        with project.connect() as connection:
            # A refreshed download of the same area replaces the previous one; its file is kept.
            for row in connection.execute("SELECT id, metadata FROM sources WHERE kind = 'map'").fetchall():
                if json.loads(row["metadata"]).get("region") == part.values():
                    connection.execute("DELETE FROM sources WHERE id = ?", (row["id"],))
            register_source(connection, project, retained, digest, "map", "OpenStreetMap", metadata)
            project.touch(connection)
    if not counts:
        return "OpenStreetMap has no roads, trees or street furniture mapped in this area."
    progress("Reading map data")
    return f"Map data saved: {load_map(project).summary()}."


def map_key(project: Project) -> str | None:
    """Identifies the current map sources and project reference; None without map data."""
    settings = project.settings()
    with project.connect() as connection:
        ids = [row[0] for row in connection.execute("SELECT id FROM sources WHERE kind = 'map' ORDER BY id")]
    if not ids or not settings.get("crs"):
        return None
    return hashlib.sha256(json.dumps([CACHE_VERSION, ids, settings["crs"], settings["origin"]]).encode()).hexdigest()[:24]


def load_map(project: Project) -> MapData:
    """The project's map features, from the compiled cache when the sources have not changed."""
    key = map_key(project)
    if not key:
        return MapData()
    directory = project.file("cache/map")
    directory.mkdir(parents=True, exist_ok=True)
    cached = directory / f"{key}.npz"
    if cached.is_file():
        try:
            return read_cache(cached, key)
        except (OSError, ValueError, KeyError):
            cached.unlink(missing_ok=True)
    settings = project.settings()
    to_local = Transformer.from_crs(WGS84, settings["crs"], always_xy=True)
    origin_x, origin_y, _ = settings["origin"]

    def local(lon, lat):
        x, y = to_local.transform(lon, lat)
        return np.asarray(x) - origin_x, np.asarray(y) - origin_y

    with project.connect() as connection:
        paths = [row[0] for row in connection.execute("SELECT path FROM sources WHERE kind = 'map' ORDER BY imported")]
    elements = {}
    for path in paths:
        for element in json.loads(project.file(path).read_text(encoding="utf-8"))["elements"]:
            elements[(element["type"], element["id"])] = element
    data = parse_map(list(elements.values()), local)
    data.key = key
    write_cache(cached, data)
    return data


def write_cache(path, data: MapData) -> None:
    lines = [line["xy"] for line in data.lines]
    meta = {"lines": [{k: v for k, v in line.items() if k != "xy"} for line in data.lines],
            "areas": [{k: v for k, v in area.items() if k != "polygon"} for area in data.areas], "points": data.points}
    temporary = path.with_name(f"{path.stem}.{hashlib.sha256(str(id(data)).encode()).hexdigest()[:8]}.tmp.npz")
    np.savez_compressed(temporary, xy=np.concatenate(lines) if lines else np.zeros((0, 2)),
                        lengths=np.array([len(line) for line in lines], np.int64),
                        polygons=np.frombuffer(json.dumps([shapely.to_wkb(area["polygon"]).hex() for area in data.areas])
                                               .encode(), np.uint8),
                        meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
    temporary.replace(path)


def read_cache(path, key) -> MapData:
    with np.load(path, allow_pickle=False) as arrays:
        meta = json.loads(arrays["meta"].tobytes())
        lengths = arrays["lengths"]
        pieces = np.split(arrays["xy"], np.cumsum(lengths)[:-1]) if len(lengths) else []
        polygons = shapely.from_wkb([bytes.fromhex(item) for item in json.loads(arrays["polygons"].tobytes())])
    return MapData([{**line, "xy": xy} for line, xy in zip(meta["lines"], pieces)],
                   [{**area, "polygon": polygon} for area, polygon in zip(meta["areas"], polygons)],
                   meta["points"], key=key)


def densified(xy: np.ndarray, step: float) -> np.ndarray:
    """Points along a polyline at most ``step`` apart, keeping its own vertices."""
    if len(xy) < 2:
        return xy
    lengths = np.hypot(*np.diff(xy, axis=0).T)
    counts = np.maximum(1, np.ceil(lengths / step)).astype(int)
    index = np.repeat(np.arange(len(counts)), counts)
    offset = np.arange(len(index)) - np.repeat(np.cumsum(counts) - counts, counts)
    t = (offset / counts[index])[:, None]
    return np.vstack([xy[index] + t * (xy[index + 1] - xy[index]), xy[-1:]])


def nearest_road(data: MapData, xs, ys, categories=("road",), limit: float = 40.0):
    """For each point: distance to the closest road centre line, its direction (radians clockwise from
    north), the closest point on it and the road's index in ``data.lines`` (-1 beyond ``limit``)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    count = len(xs)
    result = {"distance": np.full(count, np.inf), "direction": np.zeros(count), "x": np.zeros(count),
              "y": np.zeros(count), "line": np.full(count, -1)}
    segments, owners = [], []
    for index, line in enumerate(data.lines):
        if line["category"] in categories and len(line["xy"]) > 1 and on_ground(line["tags"]):
            segments.append(np.stack([line["xy"][:-1], line["xy"][1:]], axis=1))
            owners.append(np.full(len(line["xy"]) - 1, index))
    if not segments or not count:
        return result
    segments, owners = np.concatenate(segments), np.concatenate(owners)
    points = shapely.points(xs, ys)
    tree = shapely.STRtree(shapely.linestrings(segments))
    (which, segment), distance = tree.query_nearest(points, max_distance=limit, return_distance=True, all_matches=False)
    a, b = segments[segment, 0], segments[segment, 1]
    along = b - a
    t = np.clip(((np.column_stack([xs[which], ys[which]]) - a) * along).sum(1) / np.maximum((along ** 2).sum(1), 1e-9), 0, 1)
    closest = a + t[:, None] * along
    result["distance"][which] = distance
    result["direction"][which] = np.arctan2(along[:, 0], along[:, 1])
    result["x"][which], result["y"][which] = closest.T
    result["line"][which] = owners[segment]
    return result


def direction_tag(value) -> float | None:
    """Radians clockwise from north of an OSM direction tag (degrees or compass letters)."""
    if value is None:
        return None
    names = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")
    text = str(value).strip().upper()
    if text in names:
        return math.radians(names.index(text) * 22.5)
    try:
        return math.radians(float(text) % 360)
    except ValueError:
        return None
