"""Compiles placement plans: which objects stand where, from the project's own data.

Evidence is used in the order of its reliability: OpenStreetMap points, objects recognised in street photos,
then objects recognised in the orthophoto. Optional estimates (parked cars in mapped car parks, lamps along lit
streets, trees in mapped forests) are off by default and always marked as estimates. Compiling again keeps the
IDs of objects that are still there together with the user's changes to them.
"""

from __future__ import annotations

import json
import math
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import shape

from . import detection
from .facades import camera_for, measured_tilt
from .game_terrain import chunk_photo, photo_sources, region_bounds
from .map_data import OBJECTS, densified, direction_tag, load_map, map_key, nearest_road
from .placement import AUTO, active_plan, fraction
from .project import Project, now
from .providers import structure_of
from .segmentation import Unavailable, installed
from .street_imagery import merge_catalogues, photo_positions
from .terrain import elevation_at, load_grid, source_lists

SOURCES = {"openstreetmap": "OpenStreetMap", "photos": "Street photos", "orthophoto": "Orthophoto", "estimate": "Estimated"}
PRIORITY = {"openstreetmap": 0, "photos": 1, "orthophoto": 2, "estimate": 3}
PLAN_DEFAULTS = {
    "categories": sorted(OBJECTS), "map": True, "photos": True, "orthophoto": True,
    "detector": "standard", "device": "auto", "threshold": 0.35, "views": 2,
    "estimate_cars": False, "estimate_lamps": False, "estimate_forest": False, "assets": {},
}
# Two reports of the same kind within this distance (m) are the same object.
SAME_OBJECT_M = {"tree": 3.0, "car": 3.0, "street_lamp": 6.0, "traffic_light": 6.0, "bollard": 0.8, "traffic_sign": 3.0,
                 "bench": 2.0, "waste_basket": 3.0, "bus_stop": 12.0, "fountain": 6.0}
# Phones and action cameras report positions that are up to about 10 m off between tall houses. A photographed
# object this close to a mapped one of its kind is taken for the mapped one.
PHOTO_POSITION_M = 10.0
# Prompts are short groups: the detectors lose accuracy with many classes in one text.
PHOTO_PROMPTS = (
    "car. traffic light. street lamp. traffic sign. trash can.",
    "bench. bicycle rack. fire hydrant. mailbox. bollard. waste container. advertising column. utility box.",
)
PHRASES = (("traffic light", "traffic_light"), ("traffic sign", "traffic_sign"), ("street lamp", "street_lamp"),
           ("trash can", "waste_basket"), ("bench", "bench"), ("bicycle rack", "bicycle_stand"), ("hydrant", "hydrant"),
           ("mailbox", "post_box"), ("bollard", "bollard"), ("container", "recycling"), ("advertising", "advertising"),
           ("utility box", "street_cabinet"), ("car", "car"))
PHOTO_CATEGORIES = {category for _, category in PHRASES}
ORTHO_GSD_M = 0.08          # orthophotos are enlarged to this pixel size for the detector
ORTHO_TILE_M = 64.0
ORTHO_STEP_M = 48.0
PHOTO_RANGE_M = 22.0        # position errors grow quickly with distance
MIN_DEPRESSION = math.radians(4.0)
# Depth of the object behind its visible ground contact (m), to reach its centre.
HALF_DEPTH = {"car": 1.1, "recycling": 0.5, "advertising": 0.6, "street_cabinet": 0.2, "bicycle_stand": 0.4, "bench": 0.2}


def plan_options(changes: dict | None = None, base: dict | None = None) -> dict:
    options = {**PLAN_DEFAULTS, **(base or {}), **(changes or {})}
    options = {key: options[key] for key in PLAN_DEFAULTS}
    options["categories"] = sorted(set(options["categories"]) & set(OBJECTS))
    if options["detector"] not in detection.DETECTORS:
        raise ValueError("Choose a supported detector.")
    options["threshold"] = min(0.9, max(detection.KEEP_SCORE, float(options["threshold"])))
    options["views"] = min(6, max(1, int(options["views"])))
    return options


# ---- Plans -------------------------------------------------------------------------------------------------

def plans(project: Project) -> list[dict]:
    with project.connect() as connection:
        rows = connection.execute("""
            SELECT p.*, (SELECT COUNT(*) FROM placements i WHERE i.plan_id = p.id AND i.removed = 0) AS items
            FROM plans p ORDER BY p.created, p.id""").fetchall()
    return [{**dict(row), "options": plan_options(base=json.loads(row["options"])), "report": json.loads(row["report"])}
            for row in rows]


def create_plan(project: Project, name: str, options: dict | None = None) -> str:
    plan_id = uuid.uuid4().hex
    with project.connect() as connection:
        connection.execute("INSERT INTO plans(id, name, options, created) VALUES (?, ?, ?, ?)",
                           (plan_id, name.strip() or "Placement plan", json.dumps(plan_options(options)), now()))
        project.touch(connection)
    if not active_plan(project):
        activate_plan(project, plan_id)
    return plan_id


def activate_plan(project: Project, plan_id: str | None) -> None:
    project.set_state("active_plan", {"plan": plan_id})


def change_plan(project: Project, plan_id: str, *, name: str | None = None, options: dict | None = None) -> None:
    with project.connect() as connection:
        row = connection.execute("SELECT name, options FROM plans WHERE id = ?", (plan_id,)).fetchone()
        if not row:
            raise ValueError("The placement plan no longer exists.")
        connection.execute("UPDATE plans SET name = ?, options = ? WHERE id = ?", (
            (name or row["name"]).strip() or row["name"],
            json.dumps(plan_options(options, json.loads(row["options"]))), plan_id))
        project.touch(connection)


def delete_plan(project: Project, plan_id: str) -> None:
    with project.connect() as connection:
        connection.execute("DELETE FROM placements WHERE plan_id = ?", (plan_id,))
        connection.execute("DELETE FROM plans WHERE id = ?", (plan_id,))
        project.touch(connection)
    if active_plan(project) == plan_id:
        activate_plan(project, next((plan["id"] for plan in plans(project)), None))


def edit_items(project: Project, plan_id: str, ids: list[str], **changes) -> None:
    """The user's changes to single objects: ``removed``, ``asset_id`` or ``turn`` (radians)."""
    if set(changes) - {"removed", "asset_id", "turn"}:
        raise ValueError("Unsupported change of a placed object.")
    with project.connect() as connection:
        for key, value in changes.items():
            connection.executemany(f"UPDATE placements SET {key} = ? WHERE plan_id = ? AND id = ?",
                                   [(value, plan_id, identity) for identity in ids])
        project.touch(connection)


def inputs_key(project: Project) -> str:
    """Changes when new source data arrives that a plan has not seen."""
    terrain = project.state("terrain") or {"sources": {}}
    street = project.state("street_imagery") or {}
    return json.dumps([map_key(project), source_lists(terrain["sources"]).get("orthoimage", []),
                       street.get("catalogues", []), project.settings().get("region")])


# ---- Evidence ----------------------------------------------------------------------------------------------

def item(category, x, y, source, *, heading=0.0, confidence=1.0, estimate=False, identity=None, **detail) -> dict:
    return {"id": identity, "category": category, "x": float(x), "y": float(y), "heading": float(heading), "size": 1.0,
            "source": source, "confidence": round(float(confidence), 3), "estimate": bool(estimate), "detail": detail}


def tagged_metres(value) -> float | None:
    try:
        number = float(str(value).replace(",", ".").split()[0].rstrip("m"))
    except (ValueError, IndexError):
        return None
    return number if 0.3 <= number <= 80 else None


def towards(x, y, to_x, to_y) -> float:
    return math.atan2(to_x - x, to_y - y)


def map_items(data, wanted) -> list[dict]:
    """Objects that OpenStreetMap contributors have mapped."""
    points = [point for point in data.points if point["category"] in wanted
              and not (point["category"] == "bus_stop" and point["tags"].get("shelter") == "no")]
    roads = nearest_road(data, [p["x"] for p in points], [p["y"] for p in points], limit=30)
    result = []
    for index, point in enumerate(points):
        category, tags, x, y = point["category"], point["tags"], point["x"], point["y"]
        detail, heading = {}, direction_tag(tags.get("direction"))
        line, distance = roads["line"][index], roads["distance"][index]
        along = roads["direction"][index]
        if line >= 0:
            half = data.lines[line]["width"] / 2
            if category in {"traffic_light", "traffic_sign", "bus_stop", "street_lamp"} and distance < half:
                # Mapped as a node of the road itself: the object stands at the kerb, on the right-hand side.
                against = tags.get("direction") == "backward"
                forward = along + (math.pi if against else 0)
                x = roads["x"][index] + math.cos(forward) * (half + 0.6)
                y = roads["y"][index] - math.sin(forward) * (half + 0.6)
                detail["moved_to_kerb_m"] = round(half + 0.6, 1)
                # Signals and signs face the traffic that comes towards them.
                heading = forward - math.pi / 2 if category in {"street_lamp", "bus_stop"} else forward + math.pi
            elif heading is None:
                heading = towards(x, y, roads["x"][index], roads["y"][index])
                if category in {"traffic_light", "traffic_sign"}:
                    # Beside the road: the side of the road tells which traffic it is for.
                    right = math.sin(heading - along) < 0
                    heading = along + (math.pi if right else 0)
        if category == "tree":
            height, crown = tagged_metres(tags.get("height")), tagged_metres(tags.get("diameter_crown"))
            detail.update({key: value for key, value in (("height_m", height), ("crown_m", crown),
                                                         ("leaf_type", tags.get("leaf_type"))) if value})
            heading = fraction(point["id"], "turn") * 2 * math.pi
        result.append(item(category, x, y, "openstreetmap", heading=heading or 0.0, identity=f"osm:{point['id']}", **detail))
    if "tree" in wanted:
        for line in data.lines:
            if line["category"] != "tree_row":
                continue
            length = float(np.hypot(*np.diff(line["xy"], axis=0).T).sum())
            row = shapely.linestrings(line["xy"])
            count = max(2, round(length / 8.0))
            for index in range(count):
                point = row.interpolate(index / (count - 1), normalized=True)
                # The row is mapped, the single trees in it are spaced evenly.
                result.append(item("tree", point.x, point.y, "openstreetmap", estimate=True, confidence=0.8,
                                   heading=fraction(line["id"], index) * 2 * math.pi,
                                   identity=f"osm:{line['id']}:{index}", note="Even spacing along a mapped tree row"))
    return result


def ray(camera, px, py) -> np.ndarray:
    """Unit direction of a pixel; the inverse of ``Camera.project``."""
    forward, right, up = camera.basis()
    if camera.projection == "equirectangular":
        longitude = (px / camera.width - 0.5) * 2 * math.pi
        latitude = (0.5 - py / camera.height) * math.pi
        return math.cos(latitude) * (math.cos(longitude) * forward + math.sin(longitude) * right) + math.sin(latitude) * up
    focal = max(camera.width, camera.height) / 2 / math.tan(camera.fov / 2)
    direction = forward + right * (px - camera.width / 2) / focal - up * (py - camera.height / 2) / focal
    return direction / np.linalg.norm(direction)


def ground_point(camera, direction, grid, base) -> tuple[float, float, float] | None:
    """Where a ray meets the ground: (x, y, distance)."""
    slope = math.hypot(direction[0], direction[1])
    if math.atan2(-direction[2], slope) < MIN_DEPRESSION:
        return None
    ground = base
    for _ in range(4):
        distance = (camera.z - ground) / -direction[2] * slope
        if not 0.5 < distance <= PHOTO_RANGE_M:
            return None
        x = camera.x + direction[0] / slope * distance
        y = camera.y + direction[1] / slope * distance
        height = elevation_at(x, y, grid) if grid else None
        if height is None or abs(height - ground) < 0.03:
            break
        ground = height
    return x, y, distance


class Views:
    """Everything detected in the street photos, as ground points and sight lines."""

    def __init__(self):
        self.points, self.lines = [], []

    def add(self, photo_index, camera, base, found, grid, wanted, threshold):
        for hit in found:
            category, (x0, y0, x1, y1), score = hit["category"], hit["box"], hit["score"]
            if category not in wanted or score < threshold or (x1 - x0) > camera.width * 0.4:
                continue
            if category == "traffic_light":
                direction = ray(camera, (x0 + x1) / 2, (y0 + y1) / 2)
                self.lines.append((photo_index, camera, base, direction, score))
                continue
            if y1 > camera.height - 4:
                continue            # The foot of the object is outside the photo.
            place = ground_point(camera, ray(camera, (x0 + x1) / 2, y1), grid, base)
            if place is None:
                continue
            x, y, distance = place
            depth = HALF_DEPTH.get(category, 0.1)
            x, y = x + (x - camera.x) / distance * depth, y + (y - camera.y) / distance * depth
            self.points.append((category, photo_index, x, y, score, distance, camera.x, camera.y))


def group_points(points, needed: int) -> list[dict]:
    """Combine detections of the same object from several photos."""
    result = []
    order = sorted(range(len(points)), key=lambda i: (-points[i][4], points[i][5], i))
    used = set()
    for index in order:
        if index in used:
            continue
        category, _, x, y, *_ = points[index]
        radius, photos, members = SAME_OBJECT_M.get(category, 4.0), set(), []
        for other in sorted(order, key=lambda i: math.hypot(points[i][2] - x, points[i][3] - y)):
            if points[other][0] != category or math.hypot(points[other][2] - x, points[other][3] - y) > radius:
                if math.hypot(points[other][2] - x, points[other][3] - y) > radius:
                    break
                continue
            # One photo shows an object once: a second hit in it is a neighbour.
            if other not in used and points[other][1] not in photos:
                photos.add(points[other][1])
                members.append(other)
        used.update(members)
        if len(photos) < needed:
            continue
        # Near views locate best.
        weight = np.array([points[i][4] / max(points[i][5], 2.0) ** 2 for i in members])
        at = np.array([points[i][2:4] for i in members])
        x, y = (at * weight[:, None]).sum(0) / weight.sum()
        spread = float(np.sqrt((((at - (x, y)) ** 2).sum(1) * weight).sum() / weight.sum()))
        eye = np.mean([points[i][6:8] for i in members], axis=0)
        misses = np.prod([1 - points[i][4] for i in members])
        result.append(item(category, x, y, "photos", confidence=1 - misses, views=len(photos), spread_m=round(spread, 2),
                           seen_from=[round(float(value), 2) for value in eye]))
    return result


def triangulate(lines, needed: int) -> list[dict]:
    """Traffic lights hang above the ground: they are located where sight lines from several photos cross."""
    crossings = []
    for a in range(len(lines)):
        photo_a, camera_a, base_a, dir_a, score_a = lines[a]
        flat_a = dir_a[:2] / max(math.hypot(*dir_a[:2]), 1e-9)
        for b in range(a + 1, len(lines)):
            photo_b, camera_b, _, dir_b, score_b = lines[b]
            gap = np.array([camera_b.x - camera_a.x, camera_b.y - camera_a.y])
            if photo_a == photo_b or np.hypot(*gap) > 60:
                continue
            flat_b = dir_b[:2] / max(math.hypot(*dir_b[:2]), 1e-9)
            turn = flat_a[0] * flat_b[1] - flat_a[1] * flat_b[0]
            if abs(turn) < math.sin(math.radians(8)):
                continue
            far_a = (gap[0] * flat_b[1] - gap[1] * flat_b[0]) / turn
            far_b = (gap[0] * flat_a[1] - gap[1] * flat_a[0]) / turn
            if not (3 < far_a < 40 and 3 < far_b < 40):
                continue
            z_a = camera_a.z + dir_a[2] / math.hypot(*dir_a[:2]) * far_a
            z_b = camera_b.z + dir_b[2] / math.hypot(*dir_b[:2]) * far_b
            if abs(z_a - z_b) > 1.0 or not 1.5 < (z_a + z_b) / 2 - base_a < 8:
                continue
            crossings.append((camera_a.x + flat_a[0] * far_a, camera_a.y + flat_a[1] * far_a, a, b, (z_a + z_b) / 2 - base_a))
    result, used = [], set()
    while crossings:
        # The crossing supported by the most photos wins; its sight lines are then used up.
        at = np.array([item_[:2] for item_ in crossings])
        best = None
        for index in range(len(crossings)):
            near = np.flatnonzero(np.hypot(*(at - at[index]).T) < 2.0)
            photos = {lines[k][0] for i in near for k in crossings[i][2:4]}
            if best is None or len(photos) > len(best[0]):
                best = photos, near
        photos, near = best
        if len(photos) < max(2, needed):
            break
        members = {k for i in near for k in crossings[i][2:4]}
        x, y = at[near].mean(axis=0)
        eye = np.mean([(lines[k][1].x, lines[k][1].y) for k in members], axis=0)
        misses = np.prod([1 - lines[k][4] for k in members])
        result.append(item("traffic_light", x, y, "photos", confidence=1 - misses, views=len(photos),
                           head_height_m=round(float(np.mean([crossings[i][4] for i in near])), 1),
                           seen_from=[round(float(value), 2) for value in eye]))
        used |= members
        crossings = [item_ for item_ in crossings if item_[2] not in used and item_[3] not in used]
    return result


def phrase_category(label: str) -> str | None:
    return next((category for phrase, category in PHRASES if phrase in label), None)


def run_parallel(detectors, work, function, check_cancel, progress, label):
    """Spread independent images over all devices and report the progress."""
    results = []
    with ThreadPoolExecutor(max_workers=len(detectors)) as pool:
        futures = [pool.submit(function, detectors[index % len(detectors)], entry) for index, entry in enumerate(work)]
        try:
            for index, future in enumerate(futures):
                check_cancel()
                progress(f"{label} {index + 1:,} of {len(work):,}")
                results.append(future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return results


def photo_items(project, options, wanted, detectors, grid, check_cancel, progress) -> tuple[list[dict], str]:
    from PIL import Image, ImageOps

    catalogues = (project.state("street_imagery") or {}).get("catalogues", [])
    pictures = merge_catalogues(project, catalogues)
    if not pictures:
        return [], "No street photos downloaded"
    settings, work, unplaced = project.settings(), [], 0
    positions = photo_positions(pictures, settings, grid)
    tilts, tilted = project.file("cache/camera_poses"), 0
    for index, (photo, position) in enumerate(zip(pictures, positions)):
        check_cancel()
        progress(f"Measuring the camera tilt of photo {index + 1:,} of {len(pictures):,}")
        path = project.file(photo["image"])
        if not path.is_file():
            continue
        with Image.open(path) as image:
            size = ImageOps.exif_transpose(image).size
        base = float(position[2]) if np.isfinite(position[2]) else 0.0
        camera = camera_for(photo, position[:2], base, size)
        if camera is None:
            unplaced += 1
            continue
        found_tilt = measured_tilt(path, camera, tilts)
        if found_tilt:
            camera, tilted = replace(camera, pitch=found_tilt[0], roll=found_tilt[1]), tilted + 1
        work.append((index, path, camera, base))
    directory = project.file("cache/detections")
    prompts = [prompt for prompt in PHOTO_PROMPTS
               if wanted & {phrase_category(part.strip()) for part in prompt.split(".") if part.strip()}]

    def look(detector, entry):
        index, path, camera, base = entry
        found = []
        for prompt in prompts:
            def compute():
                with Image.open(path) as image:
                    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
                top = 0
                if camera.projection == "equirectangular":
                    # Neither the sky above 50° nor the vehicle under the camera shows street objects.
                    top, bottom = int(rgb.shape[0] * 0.22), int(rgb.shape[0] * 0.86)
                    rgb = rgb[top:bottom]
                hits = detector.find(rgb, prompt, phrase_category, check_cancel)
                for hit in hits:
                    hit["box"][1] += top
                    hit["box"][3] += top
                return hits
            found += detection.cached(directory, options["detector"], path.name, prompt, compute)
        return entry, found

    views = Views()
    for (index, _, camera, base), found in run_parallel(detectors, work, look, check_cancel, progress, "Street photo"):
        views.add(index, camera, base, found, grid, wanted, options["threshold"])
    note = f"{len(work):,} street photos searched, tilt measured in {tilted:,}"
    if unplaced:
        note += f", {unplaced:,} without a reported direction or lens angle skipped"
    return group_points(views.points, options["views"]) + triangulate(views.lines, options["views"]), note


def orthophoto_items(project, options, wanted, detectors, bounds, data, check_cancel, progress) -> tuple[list[dict], str]:
    settings = project.settings()
    sources = photo_sources(project, settings)
    if not sources:
        return [], "No orthophoto downloaded"
    if min(source[2] for source in sources) > 0.35:
        return [], "The orthophoto is too coarse to recognise cars and trees (0.35 m per pixel or finer is needed)"
    if bounds is None:
        origin_x, origin_y, _ = settings["origin"]
        bounds = (min(s[1][0] for s in sources) - origin_x, min(s[1][1] for s in sources) - origin_y,
                  max(s[1][2] for s in sources) - origin_x, max(s[1][3] for s in sources) - origin_y)
    prompts = [(category, prompt) for category, prompt in (("car", "car."), ("tree", "tree.")) if category in wanted]
    xs = np.arange(bounds[0], max(bounds[0] + 1, bounds[2] - ORTHO_TILE_M + ORTHO_STEP_M), ORTHO_STEP_M)
    ys = np.arange(bounds[1], max(bounds[1] + 1, bounds[3] - ORTHO_TILE_M + ORTHO_STEP_M), ORTHO_STEP_M)
    work = [(float(x), float(y)) for y in ys for x in xs]
    directory = project.file("cache/detections")
    identity = [Path(source[0]).name for source in sources] + [settings["crs"], settings["origin"]]
    pixels = round(ORTHO_TILE_M / ORTHO_GSD_M)

    def look(detector, corner):
        import cv2

        west, south = corner
        photo, found = None, []
        for category, prompt in prompts:
            def compute():
                nonlocal photo
                if photo is None:
                    rgba = chunk_photo(sources, settings, (west, south, west + ORTHO_TILE_M, south + ORTHO_TILE_M), 4096)
                    photo = False if rgba is None else cv2.resize(rgba[..., :3], (pixels, pixels), interpolation=cv2.INTER_CUBIC)
                if photo is False:
                    return []
                hits = detector.find(photo, prompt, lambda label: category if category in label else None, check_cancel, pixels)
                # An object at the tile's edge is seen whole in the neighbouring tile.
                hits = [hit for hit in hits if min(hit["box"][:2]) > 3 and max(hit["box"][2:]) < pixels - 3]
                if category == "car":
                    hits = [hit for hit in hits if hit["score"] >= 0.25]
                    for hit, axis in zip(hits, detector.angles(photo, [hit["box"] for hit in hits])):
                        hit["axis"] = axis
                return hits
            found += detection.cached(directory, options["detector"], f"{identity} {west:.1f} {south:.1f}", prompt, compute)
        return corner, found

    result = []
    # Small objects seen from above score lower than in street photos.
    threshold = max(0.25, options["threshold"] - 0.08)
    for (west, south), found in run_parallel(detectors, work, look, check_cancel, progress, "Orthophoto tile"):
        for hit in found:
            if hit["score"] < threshold:
                continue
            x0, y0, x1, y1 = (value * ORTHO_GSD_M for value in hit["box"])
            x, y, w, h = west + (x0 + x1) / 2, south + ORTHO_TILE_M - (y0 + y1) / 2, x1 - x0, y1 - y0
            if hit["category"] == "car":
                axis, heading, length = hit.get("axis"), 0.0, max(w, h)
                if axis and axis[1] * ORTHO_GSD_M > 2.5:
                    # Pixel rows run south, so the angle from the x axis becomes a heading from north.
                    heading, length = math.pi / 2 + axis[0], axis[1] * ORTHO_GSD_M
                elif w > h:
                    heading = math.pi / 2
                if 2.5 <= length <= 8 and max(w, h) <= 8:
                    result.append(item("car", x, y, "orthophoto", heading=heading, confidence=hit["score"],
                                       length_m=round(length, 1)))
            else:
                # A box around a row of crowns is divided along its long side.
                count = max(1, round(max(w, h) / min(w, h))) if max(w, h) / min(w, h) > 1.6 else 1
                crown = min(w, h) if count > 1 else (w + h) / 2
                if not 1.5 <= crown <= 22:
                    continue
                for index in range(count):
                    offset = (index + 0.5) / count - 0.5
                    result.append(item("tree", x + (offset * w if w > h else 0), y + (offset * h if h >= w else 0), "orthophoto",
                                       confidence=hit["score"], crown_m=round(crown, 1), estimate=count > 1,
                                       **({"note": "Divided from one group of crowns"} if count > 1 else {})))
    return result, f"{len(work):,} orthophoto tiles searched"


def estimated_items(data, options, wanted) -> list[dict]:
    """Objects that no source shows, spread by rule where the map says they can be expected."""
    result = []
    if options["estimate_cars"] and "car" in wanted:
        for area in data.areas:
            if area["category"] != "parking":
                continue
            for polygon in getattr(area["polygon"], "geoms", [area["polygon"]]):
                frame = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
                sides = frame[1] - frame[0], frame[3] - frame[0]
                along, across = sides if np.hypot(*sides[0]) >= np.hypot(*sides[1]) else sides[::-1]
                length, depth = np.hypot(*along), np.hypot(*across)
                if depth < 2.2 or length < 5:
                    continue
                u, v = along / length, across / depth
                # Bays of 2.5 × 5 m in rows, with a lane of 6 m between two rows.
                rows, position = [], 2.5
                while position + 2.5 <= depth + 0.3:
                    rows.append(position)
                    position += 5.0 if len(rows) % 2 == 0 else 11.0
                inner = polygon.buffer(-0.4)
                for r, offset in enumerate(rows):
                    for c in range(int(length // 2.5)):
                        x, y = frame[0] + u * (c + 0.5) * 2.5 + v * offset
                        key = f"estimate:{area['id']}:{r}:{c}"
                        if fraction(key, "used") < 0.6 and inner.contains(shapely.points(x, y)):
                            heading = math.atan2(v[0], v[1]) + (math.pi if fraction(key, "way") < 0.5 else 0)
                            result.append(item("car", x, y, "estimate", heading=heading, confidence=0.3, estimate=True,
                                               identity=key, note="Mapped car park, 60 % of the bays used"))
        for line in data.lines:
            tags = line["tags"]
            sides = [side for side in ("left", "right") if any(
                str(tags.get(key, "no")) in {"lane", "street_side", "parallel", "on_kerb", "half_on_kerb"}
                for key in (f"parking:{side}", "parking:both", f"parking:lane:{side}", "parking:lane:both"))]
            if line["category"] != "road" or not sides:
                continue
            points = densified(line["xy"], 6.5)
            for index in range(1, len(points) - 1):
                step = points[index + 1] - points[index - 1]
                heading = math.atan2(step[0], step[1])
                for side in sides:
                    sign = 1 if side == "right" else -1
                    key = f"estimate:{line['id']}:{side}:{index}"
                    if fraction(key, "used") < 0.65:
                        shift = sign * (line["width"] / 2 - 1.0)
                        result.append(item("car", points[index][0] + math.cos(heading) * shift,
                                           points[index][1] - math.sin(heading) * shift, "estimate", confidence=0.3,
                                           heading=heading + (math.pi if sign < 0 else 0), estimate=True, identity=key,
                                           note="Mapped kerbside parking, 65 % used"))
    if options["estimate_lamps"] and "street_lamp" in wanted:
        for line in data.lines:
            if line["category"] != "road" or line["tags"].get("lit") != "yes":
                continue
            row = shapely.linestrings(line["xy"])
            for index in range(int(row.length // 30) + (row.length > 15)):
                a, b = row.interpolate(15 + 30 * index), row.interpolate(15.5 + 30 * index)
                along = towards(a.x, a.y, b.x, b.y) if b.distance(a) > 1e-6 else 0.0
                sign = 1 if index % 2 else -1
                x = a.x + math.cos(along) * sign * (line["width"] / 2 + 0.7)
                y = a.y - math.sin(along) * sign * (line["width"] / 2 + 0.7)
                result.append(item("street_lamp", x, y, "estimate", heading=towards(x, y, a.x, a.y), confidence=0.3,
                                   estimate=True, identity=f"estimate:{line['id']}:lamp:{index}",
                                   note="Street mapped as lit, one lamp every 30 m"))
    if options["estimate_forest"] and "tree" in wanted:
        for area in data.areas:
            if area["category"] != "forest":
                continue
            west, south, east, north = area["polygon"].bounds
            columns, rows = np.arange(math.floor(west / 7), east / 7), np.arange(math.floor(south / 7), north / 7)
            if len(columns) * len(rows) > 200_000:
                raise ValueError("A mapped forest is too large to fill with single trees. Choose a smaller project area.")
            keys = [f"estimate:{area['id']}:{int(c)}:{int(r)}" for r in rows for c in columns]
            at = np.array([((c + fraction(key, "x")) * 7, (r + fraction(key, "y")) * 7)
                           for key, (r, c) in zip(keys, ((r, c) for r in rows for c in columns))]).reshape(-1, 2)
            for index in np.flatnonzero(shapely.contains_xy(area["polygon"], at[:, 0], at[:, 1])) if len(at) else []:
                result.append(item("tree", *at[index], "estimate", confidence=0.3, estimate=True, identity=keys[index],
                                   heading=fraction(keys[index]) * 2 * math.pi, note="Mapped forest, one tree per 49 m²"))
    return result


# ---- Combination -------------------------------------------------------------------------------------------

def orient(items: list[dict], data) -> int:
    """Turn detected objects to the street and drop cars that drive on it. Returns the number dropped."""
    seen = [entry for entry in items if entry["source"] in {"photos", "orthophoto"}]
    roads = nearest_road(data, [e["x"] for e in seen], [e["y"] for e in seen], limit=30)
    driving = set()
    for index, entry in enumerate(seen):
        line, along, category = roads["line"][index], roads["direction"][index], entry["category"]
        x, y = entry["x"], entry["y"]
        if category == "tree":
            entry["heading"] = fraction(round(x), round(y)) * 2 * math.pi
        elif category in {"traffic_light", "traffic_sign"} and entry["detail"].get("seen_from"):
            # Seen from the front: it faces the cameras, squared to the road where there is one.
            heading = towards(x, y, *entry["detail"]["seen_from"])
            entry["heading"] = along + (0 if math.cos(heading - along) > 0 else math.pi) if line >= 0 else heading
        elif line >= 0 and category == "car":
            road, distance = data.lines[line], roads["distance"][index]
            right = math.sin(towards(roads["x"][index], roads["y"][index], x, y) - along) > 0
            forward = along if right else along + math.pi
            if entry["source"] == "photos":
                entry["heading"] = forward
            elif math.cos(entry["heading"] - forward) < 0:
                entry["heading"] += math.pi
            # Between the lanes and the middle of the carriageway cars are moving, not parked.
            if distance < road["width"] / 2 - 2.0 and abs(math.cos(entry["heading"] - along)) > 0.8 \
                    and road["tags"].get("highway") != "service":
                driving.add(id(entry))
        elif line >= 0:
            entry["heading"] = towards(x, y, roads["x"][index], roads["y"][index])
        entry["detail"].pop("seen_from", None)
    items[:] = [entry for entry in items if id(entry) not in driving]
    return len(driving)


def car_outline(entry):
    s, c = math.sin(entry["heading"]), math.cos(entry["heading"])
    length, width = max(3.6, min(6.0, entry["detail"].get("length_m", 4.4))) / 2, 0.85
    return shapely.polygons([(entry["x"] + s * a + c * b, entry["y"] + c * a - s * b)
                             for a, b in ((-length, -width), (length, -width), (length, width), (-length, width))])


def combine(items: list[dict]) -> tuple[list[dict], int]:
    """Keep the most reliable report of each object."""
    kept, cells, merged = [], {}, 0
    items = sorted(items, key=lambda e: (PRIORITY[e["source"]], -e["confidence"], e["id"] or "", e["x"], e["y"]))
    for entry in items:
        category = entry["category"]
        radius = SAME_OBJECT_M.get(category, 4.0)
        reach = 6.5 if category == "car" else max(radius, PHOTO_POSITION_M) if entry["source"] == "photos" else radius
        column, row = math.floor(entry["x"] / 13), math.floor(entry["y"] / 13)
        double = None
        for c in range(column - 1, column + 2):
            for r in range(row - 1, row + 2):
                for other in cells.get((category, c, r), ()):
                    distance = math.hypot(other["x"] - entry["x"], other["y"] - entry["y"])
                    if distance > reach:
                        continue
                    if other["source"] == entry["source"] == "openstreetmap":
                        same = distance < 0.3
                    elif category == "car":
                        same = distance < 1.7 or car_outline(other).intersection(car_outline(entry)).area > 0.6
                    elif category == "tree" and entry["source"] == other["source"] == "estimate":
                        same = distance < 2
                    else:
                        sources = {entry["source"], other["source"]}
                        same = distance < (reach if sources == {"openstreetmap", "photos"} else radius)
                    if same:
                        double = other
                        break
        if double is not None:
            merged += 1
            if double["source"] != entry["source"]:
                also = double["detail"].setdefault("also_seen", [])
                if entry["source"] not in also and entry["source"] != "estimate":
                    also.append(entry["source"])
                    # A measured crown completes a mapped tree without a size.
                    if "crown_m" in entry["detail"] and "crown_m" not in double["detail"] and "height_m" not in double["detail"]:
                        double["detail"]["crown_m"] = entry["detail"]["crown_m"]
            continue
        kept.append(entry)
        cells.setdefault((category, column, row), []).append(entry)
    return kept, merged


def outside_buildings(project: Project, items: list[dict]) -> tuple[list[dict], int]:
    if not items:
        return items, 0
    xs, ys = np.array([e["x"] for e in items]), np.array([e["y"] for e in items])
    outlines = []
    for row in project.buildings_near((xs.min(), ys.min(), xs.max(), ys.max()), columns="b.footprint, b.properties"):
        if structure_of(row["properties"]) not in {"bridge", "tunnel"}:
            outlines.append(shape(json.loads(row["footprint"])).buffer(-0.2))
    if not outlines:
        return items, 0
    inside, _ = shapely.STRtree(outlines).query(shapely.points(xs, ys), predicate="within")
    inside = set(inside.tolist())
    # A mapped object under a building is an arcade or passage and stays; recognised ones are errors of position.
    kept = [e for i, e in enumerate(items) if i not in inside or (e["source"] == "openstreetmap" and not e["estimate"])]
    return kept, len(items) - len(kept)


def keep_identities(items: list[dict], previous: list[dict]) -> tuple[list[dict], dict]:
    """Give objects that were already in the plan their old ID and the user's changes."""
    old = {row["id"]: row for row in previous}
    taken, changes = set(), {"new": 0, "gone": 0}
    for entry in items:
        if entry["id"] in old:
            taken.add(entry["id"])
    loose = {}
    for row in previous:
        if row["id"] not in taken:
            loose.setdefault((row["category"], math.floor(row["x"] / 6), math.floor(row["y"] / 6)), []).append(row)
    for entry in items:
        if entry["id"] in old:
            continue
        column, row_ = math.floor(entry["x"] / 6), math.floor(entry["y"] / 6)
        near = [(math.hypot(row["x"] - entry["x"], row["y"] - entry["y"]), row["id"])
                for c in range(column - 1, column + 2) for r in range(row_ - 1, row_ + 2)
                for row in loose.get((entry["category"], c, r), ()) if row["id"] not in taken]
        limit = min(2.5, SAME_OBJECT_M.get(entry["category"], 4.0))
        distance, identity = min(near, default=(math.inf, None))
        if distance <= limit:
            entry["id"] = identity
        else:
            changes["new"] += 1
            if entry["id"] is None:
                base = f"{entry['source']}:{entry['category']}:{round(entry['x'] * 10)}:{round(entry['y'] * 10)}"
                entry["id"] = base
                while entry["id"] in taken or entry["id"] in old:
                    entry["id"] += "+"
        taken.add(entry["id"])
    for entry in items:
        row = old.get(entry["id"])
        entry.update(removed=row["removed"] if row else 0, asset_id=row["asset_id"] if row else None,
                     turn=row["turn"] if row else 0.0)
    for identity, row in old.items():
        if identity not in taken:
            if row["removed"]:
                items.append(row)       # Stays removed if the object is found again later.
            else:
                changes["gone"] += 1
    return items, changes


def compile_plan(project: Project, plan_id: str, job_id: str, check_cancel, progress) -> str:
    plan = next((entry for entry in plans(project) if entry["id"] == plan_id), None)
    if plan is None:
        raise ValueError("The placement plan no longer exists.")
    options, wanted = plan["options"], set(plan["options"]["categories"])
    if not wanted:
        raise ValueError("Choose at least one kind of object for this plan.")
    settings = project.settings()
    if not settings.get("crs"):
        raise ValueError("Import or download source data first; the plan is compiled from it.")
    used = inputs_key(project)
    progress("Reading map data")
    data, grid, bounds = load_map(project), load_grid(project), region_bounds(settings)
    notes, items, models = [], [], []
    if options["map"]:
        if data:
            items += map_items(data, wanted)
            notes.append(f"{len(items):,} objects mapped in OpenStreetMap")
        else:
            notes.append("No OpenStreetMap map data downloaded")
    by_photo = options["photos"] and wanted & PHOTO_CATEGORIES
    by_orthophoto = options["orthophoto"] and wanted & {"car", "tree"}
    if by_photo or by_orthophoto:
        try:
            detectors = load_detectors(project, options, job_id, progress)
        except Unavailable as error:
            detectors = []
            notes.append(f"Photos were not searched: {error}")
        if detectors:
            models.append({key: detection.DETECTORS[options["detector"]][key] for key in ("id", "name", "licence")})
            if by_photo:
                found, note = photo_items(project, options, wanted, detectors, grid, check_cancel, progress)
                items += found
                notes.append(note)
            if by_orthophoto:
                found, note = orthophoto_items(project, options, wanted, detectors, bounds, data, check_cancel, progress)
                items += found
                notes.append(note)
    check_cancel()
    progress("Combining the evidence")
    items += estimated_items(data, options, wanted)
    driving = orient(items, data)
    if bounds:
        items = [e for e in items if bounds[0] <= e["x"] <= bounds[2] and bounds[1] <= e["y"] <= bounds[3]]
    items, inside = outside_buildings(project, items)
    items, merged = combine(items)
    if driving:
        notes.append(f"{driving:,} cars in moving traffic left out")
    if inside:
        notes.append(f"{inside:,} finds inside buildings discarded")
    if merged:
        notes.append(f"{merged:,} repeated finds merged")
    columns = ("id", "category", "x", "y", "heading", "size", "source", "confidence", "estimate", "detail", "removed",
               "asset_id", "turn")
    with project.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        if not connection.execute("SELECT 1 FROM plans WHERE id = ?", (plan_id,)).fetchone():
            raise ValueError("The placement plan was deleted while it was compiled.")
        # Read inside the transaction: changes made in the view while the job ran are kept.
        previous = [{**dict(row), "detail": json.loads(row["detail"])} for row in
                    connection.execute("SELECT * FROM placements WHERE plan_id = ?", (plan_id,))]
        items, changes = keep_identities(items, previous)
        shown = [entry for entry in items if not entry["removed"]]
        report = {"counts": {}, "sources": {}, "estimates": sum(bool(e["estimate"]) for e in shown), "notes": notes,
                  "models": models, "inputs": used, "options": options, **changes}
        for entry in shown:
            report["counts"][entry["category"]] = report["counts"].get(entry["category"], 0) + 1
            report["sources"][entry["source"]] = report["sources"].get(entry["source"], 0) + 1
        connection.execute("DELETE FROM placements WHERE plan_id = ?", (plan_id,))
        connection.executemany(f"INSERT INTO placements(plan_id, {', '.join(columns)}) VALUES (?{', ?' * len(columns)})", [
            (plan_id, *(json.dumps(entry[key], ensure_ascii=False) if key == "detail" else int(entry[key])
                        if key in {"estimate", "removed"} else entry[key] for key in columns)) for entry in items])
        connection.execute("UPDATE plans SET report = ?, updated = ? WHERE id = ?",
                           (json.dumps(report, ensure_ascii=False), now(), plan_id))
        project.touch(connection)
    text = f"{plan['name']}: {len(shown):,} objects"
    if previous:
        text += f" · {changes['new']:,} new, {changes['gone']:,} no longer found"
    return " · ".join([text, *notes])


def load_detectors(project, options, job_id, progress):
    ok, reason = installed()
    if not ok:
        raise Unavailable(reason)
    names = detection.devices(options["device"], project.settings().get("cuda_devices", []))
    label = ", ".join("CPU" if name == "cpu" else f"GPU {name.split(':')[1]}" for name in names)
    with project.connect() as connection:
        connection.execute("UPDATE jobs SET device = ? WHERE id = ?", (label, job_id))
    cache = project.file("cache/models")
    cache.mkdir(parents=True, exist_ok=True)
    result = []
    for name in names:
        progress(f"Loading {detection.DETECTORS[options['detector']]['name']} · {label}")
        result.append(detection.detector(options["detector"], name, cache, progress))
    return result


def asset_rule_text(rule) -> str:
    return {AUTO: "All library assets of this kind", "none": "Do not place"}.get(rule) if isinstance(rule, str) \
        else f"{len(rule)} chosen assets"
