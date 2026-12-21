"""LoD3 openings: windows and doors detected in rectified façade photographs, and cut into wall geometry.

Projected façade textures are orthographic views of each wall, so a window appears as an axis-aligned
rectangle that is darker than the wall around it. Detection looks for such rectangles, rejects
anything that is only partly photographed or does not have a window's size, shape or contrast, and
then aligns the result to common floor heights and columns, as LoD3 reconstructions such as
Texture2LoD3 do. Every opening is an estimate from image analysis and is recorded as such.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

OPENING_DEFAULTS = {"openings": "none", "opening_depth_m": 0.2, "opening_sensitivity": "medium",
                    "opening_device": "auto", "opening_refine": True}
OPENING_MODES = {"none": "None", "ai": "AI segmentation · GPU or CPU", "photos": "Image analysis · CPU"}
SENSITIVITY = {"low": 1.35, "medium": 1.0, "high": 0.75}
AI_THRESHOLD = {"low": 0.35, "medium": 0.27, "high": 0.2}
MIN_FILL = {"low": 0.6, "medium": 0.5, "high": 0.42}
MIN_SCALE_CHECK = 15            # proposals needed before the scale-consistency check applies
SCALE_REJECT_SHARE = 0.6
SCALE_SKIPPED = "façade skipped: photograph scale inconsistent"
METHOD = ("Dark rectangles in projected street photographs, aligned to shared floor heights and columns "
          "(image-analysis estimate)")
AI_METHOD = ("Windows and doors segmented in projected street photographs by an open-vocabulary detector "
             "(Grounding DINO){refine}, completed by repeated-window matching and aligned to shared floor "
             "heights and columns (AI estimate)")

WINDOW_WIDTH_M = (0.45, 3.6)
WINDOW_HEIGHT_M = (0.8, 3.8)
MIN_WINDOW_ASPECT = 0.6        # height / width; wider dark bands are shadows under cornices
MATCH = {"low": 0.62, "medium": 0.52, "high": 0.45}
DOOR_WIDTH_M = (0.8, 2.8)
DOOR_HEIGHT_M = (1.9, 3.8)
GROUND_TOLERANCE_M = 0.45
MIN_SILL_M = 0.6               # windows lower than this are usually people, vehicles or railings
EDGE_MARGIN_M = 0.25
SNAP_M = 0.35
FRAME_M = 0.06
SILL_M = (0.05, 0.06)          # depth beyond the wall, height


@dataclass
class Opening:
    facade: int
    kind: str                   # "window" or "door"
    left: float                 # along-wall coordinate (metres, the façade's u)
    right: float
    bottom: float               # absolute heights (metres)
    top: float
    score: float
    contrast: float

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.top - self.bottom

    def rectangle(self):
        return box(self.left, self.bottom, self.right, self.top)

    def summary(self):
        return {key: round(value, 3) if isinstance(value, float) else value for key, value in asdict(self).items()}


def opening_settings(options: dict) -> dict:
    values = {**OPENING_DEFAULTS, **{key: options[key] for key in OPENING_DEFAULTS if options.get(key) is not None}}
    values["openings"] = values["openings"] if values["openings"] in OPENING_MODES else "none"
    values["opening_depth_m"] = float(min(0.5, max(0.05, values["opening_depth_m"])))
    values["opening_sensitivity"] = (values["opening_sensitivity"] if values["opening_sensitivity"] in SENSITIVITY
                                     else "medium")
    device = str(values["opening_device"])
    values["opening_device"] = device if device in {"auto", "cpu"} or device.startswith("cuda:") else "auto"
    values["opening_refine"] = bool(values["opening_refine"])
    return values


# --------------------------------------------------------------------------- detection

def background(values, weights, size):
    """Weighted box mean over size texels: the wall brightness around each texel."""
    import cv2

    size = max(3, int(size) | 1)
    numerator = cv2.blur(values * weights, (size, size), borderType=cv2.BORDER_REFLECT)
    denominator = cv2.blur(weights, (size, size), borderType=cv2.BORDER_REFLECT)
    return numerator / np.maximum(denominator, 1e-6)


def contrast_of(gray, x, y, w, h, ring):
    """Median brightness of the margin around a rectangle minus the median inside it."""
    height, width = gray.shape
    y0, y1 = max(0, y - ring[1]), min(height, y + h + ring[1])
    x0, x1 = max(0, x - ring[0]), min(width, x + w + ring[0])
    surround = np.ones((y1 - y0, x1 - x0), bool)
    surround[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
    inside = gray[y:y + h, x:x + w]
    if not surround.any() or not inside.size:
        return 0.0
    return float(np.median(gray[y0:y1, x0:x1][surround]) - np.median(inside))


def refine_box(edges_x, edges_z, x, y, w, h, reach):
    """Move each side of a detected dark core to the strongest frame edge nearby.

    Windows with reflections are often detected only by their darkest panes; their frames are the
    strongest straight edges around them. Returns the refined (x, y, w, h) in texels."""
    height, width = edges_x.shape
    rx, rz = reach
    for _ in range(2):
        def best(profile, low, high, default):
            low, high = max(0, low), min(len(profile) - 1, high)
            if high <= low:
                return default
            index = int(np.argmax(profile[low:high + 1])) + low
            # Only move when the edge is clearly stronger than at the current side.
            return index if profile[index] > 1.25 * profile[min(max(default, 0), len(profile) - 1)] else default

        columns = edges_x[y:y + h].mean(axis=0)
        left = best(columns, x - rx, x + w // 4, x)
        right = best(columns, x + w - 1 - w // 4, x + w - 1 + rx, x + w - 1)
        rows = edges_z[:, left:right + 1].mean(axis=1) if right > left else edges_z[:, x:x + w].mean(axis=1)
        top = best(rows, y - rz, y + h // 4, y)
        bottom = best(rows, y + h - 1 - h // 4, y + h - 1 + rz, y + h - 1)
        x, y, w, h = left, top, max(1, right - left + 1), max(1, bottom - top + 1)
    return min(x, width - 1), min(y, height - 1), w, h


def detect_openings(rgba: np.ndarray, facade, sensitivity: str = "medium") -> list[Opening]:
    """Windows and doors in one façade texture (row 0 at the façade top)."""
    import cv2

    height, width = rgba.shape[:2]
    texel_u, texel_z = facade.length / width, facade.height / height
    covered = rgba[..., 3] > 127
    if covered.mean() < 0.05:
        return []
    rgb = rgba[..., :3].astype(np.float32)
    gray = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    weights = covered.astype(np.float32)
    local = gray - background(gray, weights, 3.0 / texel_u)
    residual = local[covered]
    spread = max(6.0, 1.4826 * float(np.median(np.abs(residual - np.median(residual)))))
    factor = SENSITIVITY.get(sensitivity, 1.0)
    dark = covered & (local < -0.7 * factor * spread)
    # Merge window panes split by bright mullions, then drop thin lines and specks.
    close = (max(1, round(0.22 / texel_u)), max(1, round(0.22 / texel_z)))
    open_ = (max(1, round(0.14 / texel_u)), max(1, round(0.14 / texel_z)))
    mask = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones(close[::-1], np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(open_[::-1], np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    edges_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) * weights
    edges_z = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) * weights
    reach = (max(2, round(0.25 / texel_u)), max(2, round(0.45 / texel_z)))
    ring = (max(2, round(0.18 / texel_u)), max(2, round(0.18 / texel_z)))
    found = []
    for label in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[label])
        if w < 3 or h < 3:
            continue
        fill = area / (w * h)
        refined = refine_box(edges_x, edges_z, x, y, w, h, reach)
        # Keep the refinement only when it stays a plausible extension of the dark core.
        if refined[2] <= w * 1.6 + 2 and refined[3] <= h * 1.7 + 2 and refined[2] >= w * 0.7 and refined[3] >= h * 0.7:
            x, y, w, h = refined
        left = facade.start + x * texel_u
        right = facade.start + (x + w) * texel_u
        top = facade.top - y * texel_z
        bottom = facade.top - (y + h) * texel_z
        width_m, height_m = right - left, top - bottom
        grounded = bottom - facade.bottom < GROUND_TOLERANCE_M
        kind = "door" if grounded else "window"
        widths, heights = (DOOR_WIDTH_M, DOOR_HEIGHT_M) if grounded else (WINDOW_WIDTH_M, WINDOW_HEIGHT_M)
        if not (widths[0] <= width_m <= widths[1] and heights[0] <= height_m <= heights[1]):
            continue
        if not grounded and height_m < MIN_WINDOW_ASPECT * width_m:
            continue
        if y == 0 or top > facade.top - 0.3:
            continue   # touches the eave: roofs, dormers and sky, not an opening
        if left - facade.start < EDGE_MARGIN_M or facade.end - right < EDGE_MARGIN_M:
            continue
        if not grounded and bottom - facade.bottom < MIN_SILL_M:
            continue
        if fill < (0.62 if grounded else 0.5):
            continue
        # The whole opening and a margin around it must be photographed, or it may be cut off.
        y0, y1 = max(0, y - ring[1]), min(height, y + h + ring[1])
        x0, x1 = max(0, x - ring[0]), min(width, x + w + ring[0])
        if covered[y0:y1, x0:x1].mean() < 0.97:
            continue
        contrast = contrast_of(gray, x, y, w, h, ring)
        if contrast < 1.1 * factor * spread:
            continue
        score = float(min(1.0, contrast / (4 * spread)) * min(1.0, fill / 0.8))
        if grounded:
            bottom = facade.bottom
        found.append(Opening(facade.index, kind, left, right, bottom, top, round(score, 3), round(contrast, 1)))
    found = regularise(found)
    found += repeated_windows(gray, covered, facade, found, (texel_u, texel_z), sensitivity, spread * factor)
    return regularise(found)


def gray_of(rgba):
    return rgba[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def openings_from_candidates(rgba: np.ndarray, facade, candidates, sensitivity: str = "medium",
                             complete: bool = True, rejected: dict | None = None) -> list[Opening]:
    """Metric openings from AI candidates (texture pixel boxes), with the same plausibility rules as
    image analysis, completed by repeated-window matching and regularised."""
    height, width = rgba.shape[:2]
    texel_u, texel_z = facade.length / width, facade.height / height
    covered = rgba[..., 3] > 127
    if covered.mean() < 0.05:
        return []
    gray = gray_of(rgba)
    ring = (max(2, round(0.18 / texel_u)), max(2, round(0.18 / texel_z)))
    min_fill = MIN_FILL.get(sensitivity, 0.5)
    rejected = {} if rejected is None else rejected
    rejected_before = dict(rejected)

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    found = []
    for candidate in candidates:
        x0, y0, x1, y1 = candidate.box
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        left, right = facade.start + x0 * texel_u, facade.start + x1 * texel_u
        top, bottom = facade.top - y0 * texel_z, facade.top - y1 * texel_z
        width_m, height_m = right - left, top - bottom
        grounded = bottom - facade.bottom < GROUND_TOLERANCE_M + 0.15
        kind = "door" if grounded and candidate.label == "door" else "window"
        if grounded and kind == "window":
            kind = "door" if DOOR_WIDTH_M[0] <= width_m <= DOOR_WIDTH_M[1] and height_m >= DOOR_HEIGHT_M[0] else kind
        widths, heights = (DOOR_WIDTH_M, DOOR_HEIGHT_M) if kind == "door" else (WINDOW_WIDTH_M, WINDOW_HEIGHT_M)
        if not (widths[0] <= width_m <= widths[1] and heights[0] <= height_m <= heights[1]):
            reject("size")
            continue
        if kind == "window" and (height_m < 0.5 * width_m or bottom - facade.bottom < MIN_SILL_M):
            reject("shape or sill")
            continue
        if top > facade.top - 0.15 or left - facade.start < EDGE_MARGIN_M * 0.6 or facade.end - right < EDGE_MARGIN_M * 0.6:
            reject("façade edge")
            continue
        if candidate.refined and candidate.fill < min_fill:
            reject("not a compact opening")   # a statue, a sign, a reflection
            continue
        # The opening itself must be photographed: a partly empty box may be cut off.
        if covered[y0:y1, x0:x1].mean() < 0.95:
            reject("not fully photographed")
            continue
        if kind == "door":
            bottom = facade.bottom
        contrast = contrast_of(gray, x0, y0, x1 - x0, y1 - y0, ring)
        score = candidate.score * (min(1.0, candidate.fill / 0.8) if candidate.refined else 1.0)
        found.append(Opening(facade.index, kind, left, right, bottom, top, round(float(score), 3),
                             round(contrast, 1)))
    if len(candidates) >= MIN_SCALE_CHECK and rejected.get("size", 0) - rejected_before.get("size", 0) \
            >= SCALE_REJECT_SHARE * len(candidates):
        # Most proposals have impossible sizes: the photograph does not show this wall at its true scale
        # (a wrong pose, or other buildings seen past it). Cutting the rest would be guesswork.
        rejected[SCALE_SKIPPED] = rejected.get(SCALE_SKIPPED, 0) + 1
        return []
    found = regularise(found)
    if complete and found:
        # Template matches must look like the detected windows: a stricter match, but no darkness test.
        added = repeated_windows(gray, covered, facade, found, (texel_u, texel_z), "low", -1e9, grid=True)
        # Completion fills gaps inside the detected grid; it never extends it or outnumbers the detections.
        windows = [item for item in found if item.kind == "window"]
        if windows:
            span = box(min(o.left for o in windows) - 0.5, min(o.bottom for o in windows) - 0.5,
                       max(o.right for o in windows) + 0.5, max(o.top for o in windows) + 0.5)
            added = [item for item in added if span.contains(item.rectangle())]
            added = sorted(added, key=lambda item: -item.score)[:len(found)]
        found = regularise(found + added)
    return found


def repeated_windows(gray, covered, facade, found, texel, sensitivity, spread, grid=False):
    """Windows of the same appearance as confidently detected ones, found by normalised cross-correlation.

    Façades repeat their windows, but photographs show some of them with reflections or bright frames
    that the darkness test misses. Each distinct detected window size becomes a template (the mean of
    its detections with a margin of wall around it); every clear match elsewhere on the façade that is
    fully photographed and does not overlap a known opening is added."""
    import cv2

    texel_u, texel_z = texel
    windows = [opening for opening in found if opening.kind == "window"]
    if not windows:
        return []
    height, width = gray.shape
    margin = (max(2, round(0.2 / texel_u)), max(2, round(0.2 / texel_z)))
    threshold = MATCH.get(sensitivity, MATCH["medium"])
    added = []
    ring = (max(2, round(0.18 / texel_u)), max(2, round(0.18 / texel_z)))
    sizes = {}
    for opening in windows:
        sizes.setdefault((round(opening.width, 1), round(opening.height, 1)), []).append(opening)
    for (_, _), group in sorted(sizes.items(), key=lambda item: -len(item[1])):
        w = max(4, round(np.median([o.width for o in group]) / texel_u))
        h = max(4, round(np.median([o.height for o in group]) / texel_z))
        patches = []
        for opening in group:
            x = round((opening.left - facade.start) / texel_u) - margin[0]
            y = round((facade.top - opening.top) / texel_z) - margin[1]
            if x < 0 or y < 0 or x + w + 2 * margin[0] > width or y + h + 2 * margin[1] > height:
                continue
            patch = gray[y:y + h + 2 * margin[1], x:x + w + 2 * margin[0]]
            patches.append((patch - patch.mean()) / (patch.std() + 1e-6))
        if not patches or patches[0].shape[0] >= height or patches[0].shape[1] >= width:
            continue
        template = np.mean(patches, axis=0).astype(np.float32)
        scores = cv2.matchTemplate(gray.astype(np.float32), template, cv2.TM_CCOEFF_NORMED)
        # Only places where the template window and its margin are fully photographed.
        coverage = cv2.blur(covered.astype(np.float32), template.shape[::-1], anchor=(0, 0),
                            borderType=cv2.BORDER_CONSTANT)[:scores.shape[0], :scores.shape[1]]
        scores[coverage < 0.999] = -1
        known = [opening.rectangle().buffer(0.1) for opening in found + added]
        for _ in range(200):
            y, x = np.unravel_index(int(np.argmax(scores)), scores.shape)
            value = float(scores[y, x])
            if value < threshold:
                break
            scores[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = -1
            left = facade.start + (x + margin[0]) * texel_u
            top = facade.top - (y + margin[1]) * texel_z
            contrast = contrast_of(gray, x + margin[0], y + margin[1], w, h, ring)
            if contrast < 0.3 * spread:
                continue
            candidate = Opening(facade.index, "window", left, left + w * texel_u, top - h * texel_z, top,
                                round(value * 0.9, 3), round(contrast, 1))
            if candidate.bottom - facade.bottom < MIN_SILL_M or candidate.top > facade.top - 0.3:
                continue
            if left - facade.start < EDGE_MARGIN_M or facade.end - candidate.right < EDGE_MARGIN_M:
                continue
            if any(candidate.rectangle().intersects(shape) for shape in known):
                continue
            added.append(candidate)
            known.append(candidate.rectangle().buffer(0.1))
    # A match is kept on a row that has a detected window, or when it repeats often on its own row.
    rows = [opening.bottom for opening in windows]
    kept = []
    for candidate in added:
        on_detected_row = any(abs(candidate.bottom - row) < SNAP_M for row in rows)
        # Without a detected window on the row, matches must repeat above the shop-front level.
        repeats = sum(abs(candidate.bottom - other.bottom) < SNAP_M for other in added) >= 3 \
            and candidate.bottom - facade.bottom > 3.0
        if grid:
            # Completing a detected grid: the match must share a floor and a column with detections.
            on_column = any(abs(candidate.left - other.left) < SNAP_M * 0.6 for other in windows)
            if on_detected_row and on_column:
                kept.append(candidate)
        elif on_detected_row or repeats:
            kept.append(candidate)
    return kept


def clusters(values, tolerance):
    """Groups of indices whose sorted values lie within tolerance of their group's first value."""
    order = np.argsort(values)
    groups, current = [], []
    for index in order:
        if current and values[index] - values[current[0]] > tolerance:
            groups.append(current)
            current = []
        current.append(index)
    if current:
        groups.append(current)
    return groups


def regularise(openings: list[Opening]) -> list[Opening]:
    """Snap windows to shared sill and lintel heights and shared column edges, then remove overlaps."""
    windows = [opening for opening in openings if opening.kind == "window"]
    for attribute in ("bottom", "top"):
        values = np.array([getattr(opening, attribute) for opening in windows])
        for group in clusters(values, SNAP_M):
            if len(group) > 1:
                median = float(np.median(values[group]))
                for index in group:
                    setattr(windows[index], attribute, median)
    for attribute in ("left", "right"):
        values = np.array([getattr(opening, attribute) for opening in windows])
        for group in clusters(values, SNAP_M * 0.6):
            if len(group) > 1:
                median = float(np.median(values[group]))
                for index in group:
                    setattr(windows[index], attribute, median)
    kept = []
    for opening in sorted(openings, key=lambda item: item.score, reverse=True):
        if opening.width < 0.3 or opening.height < 0.4:
            continue
        shape_ = opening.rectangle().buffer(0.08)
        if all(not shape_.intersects(other.rectangle()) for other in kept):
            kept.append(opening)
    return sorted(kept, key=lambda item: (item.facade, -item.top, item.left))


# --------------------------------------------------------------------------- geometry

def plane_of(points):
    """(normal, offset) of the best-fit plane through points."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    normal = vt[2]
    return normal, float(normal @ centre)


def on_plane(facade, u, z, plane):
    """World point at façade coordinates (u, z), moved along the façade normal onto plane."""
    normal, offset = plane
    point = facade.point(u, z)
    direction = np.array([*facade.normal, 0.0])
    denominator = normal @ direction
    if abs(denominator) < 1e-6:
        return point
    return point + direction * ((offset - normal @ point) / denominator)


def add_face(target, points, role, uv=None):
    target["vertices"].extend(map(tuple, np.round(np.asarray(points, dtype=np.float64), 5).tolist()))
    start = len(target["vertices"]) - len(points)
    target["faces"].append(list(range(start, start + len(points))))
    target["roles"].append(role)
    target["face_uv"].append(uv)


def facade_uv(facade, u, z):
    return [round((u - facade.start) / facade.length, 6), round((z - facade.bottom) / facade.height, 6)]


def apply_openings(geometry: dict, facades, openings: list[Opening], depth: float,
                   materials: dict) -> tuple[dict, list[Opening]]:
    """Cut the openings into their façades and add reveals, frames, sills and panes.

    Returns the new geometry (vertices, faces, roles, face_uv) and the openings that were built;
    an opening that does not lie entirely on a wall of its façade is skipped.
    Panes keep the photograph of the opening as their texture."""
    vertices = np.asarray(geometry["vertices"], dtype=np.float64)
    face_uv = geometry.get("face_uv") or [None] * len(geometry["faces"])
    result = {"vertices": [], "faces": [], "roles": [], "face_uv": []}
    by_facade = {}
    for opening in openings:
        by_facade.setdefault(opening.facade, []).append(opening)
    replaced, built = set(), []
    plans = []
    for facade in facades:
        chosen = by_facade.get(facade.index)
        if not chosen:
            continue
        faces = []
        for face in facade.faces:
            points = vertices[geometry["faces"][face]]
            planar = Polygon(np.column_stack([points[:, :2] @ facade.axis, points[:, 2]]))
            if planar.is_valid and planar.area > 1e-6:
                faces.append((face, points, planar))
        if not faces:
            continue
        wall = unary_union([planar for _, _, planar in faces])
        accepted = [opening for opening in chosen if wall.buffer(1e-3).contains(opening.rectangle())]
        if not accepted:
            continue
        holes = unary_union([opening.rectangle() for opening in accepted])
        plans.append((facade, faces, accepted, holes))
        built.extend(accepted)
    for facade, faces, accepted, holes in plans:
        role = next((geometry["roles"][face] for face, _, _ in faces), "wall")
        for face, points, planar in faces:
            if not planar.intersects(holes) or planar.intersection(holes).area < 1e-6:
                continue
            replaced.add(face)
            plane = plane_of(points)
            remainder = planar.difference(holes)
            for part in getattr(remainder, "geoms", [remainder]):
                if part.geom_type != "Polygon" or part.area < 1e-6:
                    continue
                for triangle in constrained_delaunay_triangles(part).geoms:
                    # Counter-clockwise in (u, z) faces outwards because u runs to the right seen from outside.
                    corners = list(orient(triangle, 1.0).exterior.coords)[:-1]
                    world = [on_plane(facade, u, z, plane) for u, z in corners]
                    uv = [facade_uv(facade, u, z) for u, z in corners] if face_uv[face] else None
                    add_face(result, world, geometry["roles"][face], uv)
        texture_role = role if role in materials else None
        for opening in accepted:
            centre_face = next((points for _, points, planar in faces
                                if planar.buffer(1e-3).contains(opening.rectangle().centroid)), faces[0][1])
            plane = plane_of(centre_face)
            outward = np.array([*facade.normal, 0.0])
            l, r, b, t = opening.left, opening.right, opening.bottom, opening.top
            outer = [on_plane(facade, u, z, plane) for u, z in ((l, b), (r, b), (r, t), (l, t))]
            inner = [point - outward * depth for point in outer]
            # Reveals: the wall's thickness around the opening, facing into the opening.
            reveal = f"{texture_role}-reveal" if texture_role else "reveal"
            sill = f"{texture_role}-sill" if texture_role else "sill"
            for a, b_ in ((0, 1), (1, 2), (2, 3), (3, 0)):
                add_face(result, [outer[a], outer[b_], inner[b_], inner[a]], reveal)
            frame_role, pane_role = ("frame", f"{texture_role}-glass") if opening.kind == "window" \
                else ("door-frame", f"{texture_role}-door")
            if not texture_role:
                pane_role = "window" if opening.kind == "window" else "door"
            # Frame ring and pane, set back in the opening.
            f = min(FRAME_M, opening.width / 6, opening.height / 6)
            ring = [on_plane(facade, u, z, plane) - outward * depth
                    for u, z in ((l + f, b + f if opening.kind == "window" else b), (r - f, b + f if opening.kind == "window" else b),
                                 (r - f, t - f), (l + f, t - f))]
            for a, b_ in ((0, 1), (1, 2), (2, 3), (3, 0)):
                if opening.kind == "door" and (a, b_) == (0, 1):
                    continue
                add_face(result, [inner[a], inner[b_], ring[b_], ring[a]], frame_role)
            corners = ((l + f, b + f if opening.kind == "window" else b), (r - f, b + f if opening.kind == "window" else b),
                       (r - f, t - f), (l + f, t - f))
            add_face(result, ring, pane_role,
                     [facade_uv(facade, u, z) for u, z in corners] if texture_role else None)
            if opening.kind == "window":
                # A sill below the window, projecting slightly from the wall.
                out, tall = SILL_M
                x0, x1 = l - 0.05, r + 0.05
                top_points = [on_plane(facade, u, b, plane) for u, _ in ((x0, b), (x1, b))]
                front = [point + outward * out for point in top_points]
                low = [point - np.array([0, 0, tall]) for point in front]
                back_low = [point - np.array([0, 0, tall]) for point in top_points]
                add_face(result, [top_points[0], front[0], front[1], top_points[1]], sill)
                add_face(result, [front[0], low[0], low[1], front[1]], sill)
                add_face(result, [low[0], back_low[0], back_low[1], low[1]], sill)
                add_face(result, [top_points[0], back_low[0], low[0], front[0]], sill)
                add_face(result, [top_points[1], front[1], low[1], back_low[1]], sill)
    # Untouched faces keep their original vertices, roles and UVs.
    for index, (face, role) in enumerate(zip(geometry["faces"], geometry["roles"])):
        if index in replaced:
            continue
        add_face(result, vertices[face], role, face_uv[index])
    return weld(result), built


def weld(geometry: dict) -> dict:
    """Merge identical vertices so the mesh stays connected where faces share corners."""
    lookup, vertices, faces, roles, uvs = {}, [], [], [], []
    for face, role, uv in zip(geometry["faces"], geometry["roles"], geometry["face_uv"]):
        indices = []
        for vertex in face:
            key = tuple(geometry["vertices"][vertex])
            if key not in lookup:
                lookup[key] = len(vertices)
                vertices.append(list(key))
            indices.append(lookup[key])
        if len(set(indices)) < 3:
            continue
        faces.append(indices)
        roles.append(role)
        uvs.append(uv)
    return {"vertices": vertices, "faces": faces, "roles": roles, "face_uv": uvs}


def wall_color(rgba: np.ndarray, facade, openings: list[Opening]) -> str | None:
    """Median photographed wall colour of a façade outside its openings, as #rrggbb."""
    height, width = rgba.shape[:2]
    mask = rgba[..., 3] > 127
    for opening in openings:
        if opening.facade != facade.index:
            continue
        x0 = int((opening.left - facade.start) / facade.length * width)
        x1 = int(np.ceil((opening.right - facade.start) / facade.length * width))
        y0 = int((facade.top - opening.top) / facade.height * height)
        y1 = int(np.ceil((facade.top - opening.bottom) / facade.height * height))
        mask[max(0, y0):y1, max(0, x0):x1] = False
    if mask.sum() < 50:
        return None
    return "#%02x%02x%02x" % tuple(int(value) for value in np.median(rgba[..., :3][mask], axis=0))


def report(openings: list[Opening], detected: int, facades_searched: int, settings: dict,
           method: str = METHOD, extra: dict | None = None) -> dict:
    windows = sum(opening.kind == "window" for opening in openings)
    doors = len(openings) - windows
    return {"method": method, **(extra or {}), "estimate": True, "settings": settings, "facades_searched": facades_searched,
            "detected": detected, "windows": windows, "doors": doors,
            "facades_with_openings": len({opening.facade for opening in openings}),
            "openings": [opening.summary() for opening in openings]}


def summary(data: dict) -> str:
    if not data.get("facades_searched"):
        return data.get("note", "No photographed façades to search")
    if data.get("fallback"):
        return summary({**data, "fallback": ""}) + " · AI unavailable, image analysis used"
    windows, doors = data["windows"], data["doors"]
    if not windows and not doors:
        return f"No openings found on {data['facades_searched']} photographed façades"
    return (f"{windows} window{'s' if windows != 1 else ''} and {doors} door{'s' if doors != 1 else ''} "
            f"on {data['facades_with_openings']} façade{'s' if data['facades_with_openings'] != 1 else ''} "
            f"({'AI estimate' if data.get('models') else 'estimated'} from photographs)")

