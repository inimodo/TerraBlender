"""Photographic façades: façade planes, street-photo ranking, pose refinement and texture projection.

The approach follows the projection idea of Texture2LoD3 (street-level images projected onto
LoD2 building models), implemented here without its research code. Everything that is not
measured is recorded as such: the camera height above ground is an assumption unless edge
alignment refines it, and refined poses are labelled as estimates from image edges.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from shapely.geometry import Point
from shapely.geometry.polygon import orient

from .geo import polygons

EYE_HEIGHT = {"perspective": 1.6, "equirectangular": 2.2}
MAX_DISTANCE_M = 70.0
MIN_DISTANCE_M = 2.0
MAX_INCIDENCE_DEG = 75.0
TEXEL_M = 0.04
MAX_TEXTURE_PX = 2048
PHOTOS_PER_FACADE = 4


@dataclass
class Facade:
    index: int
    origin: np.ndarray          # (x, y) of u = 0
    axis: np.ndarray            # unit vector along the wall
    normal: np.ndarray          # unit outward horizontal normal
    start: float
    end: float
    bottom: float
    top: float
    faces: list = field(default_factory=list)

    @property
    def length(self):
        return self.end - self.start

    @property
    def height(self):
        return self.top - self.bottom

    def point(self, u, z):
        """World points for along-wall coordinates u (metres) and heights z."""
        u, z = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(z, dtype=np.float64))
        xy = self.origin + np.multiply.outer(u, self.axis)
        return np.concatenate([xy, z[..., None]], axis=-1)

    def centre(self):
        return self.point((self.start + self.end) / 2, (self.bottom + self.top) / 2)

    def summary(self):
        return {"index": self.index, "azimuth_deg": round(math.degrees(math.atan2(*self.normal)) % 360, 1),
                "width_m": round(self.length, 2), "height_m": round(self.height, 2)}


def face_normal(points):
    normal = np.zeros(3)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        normal += np.cross(a, b)
    length = np.linalg.norm(normal)
    return normal / length if length > 1e-9 else None


def extract_facades(geometry: dict, footprint) -> list[Facade]:
    """Group near-vertical wall faces into planar façades with outward normals."""
    vertices = np.asarray(geometry["vertices"], dtype=np.float64)
    groups = []
    for index, (face, role) in enumerate(zip(geometry["faces"], geometry["roles"])):
        if role != "wall":
            continue
        points = vertices[face]
        normal = face_normal(points)
        if normal is None or abs(normal[2]) > 0.3:
            continue
        horizontal = normal[:2] / np.linalg.norm(normal[:2])
        offset = float(points[:, :2].mean(axis=0) @ horizontal)
        for group in groups:
            if group["normal"] @ horizontal > math.cos(math.radians(4)) and abs(group["offset"] - offset) < 0.3:
                group["faces"].append(index)
                break
        else:
            groups.append({"normal": horizontal, "offset": offset, "faces": [index]})
    area = footprint.buffer(0)
    facades = []
    for group in groups:
        normal = group["normal"]
        points = vertices[sorted({vertex for face in group["faces"] for vertex in geometry["faces"][face]})]
        centre = points[:, :2].mean(axis=0)
        # CityGML winding is not always outward; the footprint decides.
        if area.contains(Point(*(centre + normal * 0.4))) and not area.contains(Point(*(centre - normal * 0.4))):
            normal = -normal
        # Seen from outside (looking along -normal), u increases to the right.
        axis = np.array([-normal[1], normal[0]])
        origin = centre - axis * (centre @ axis)
        along = points[:, :2] @ axis
        width, height = along.max() - along.min(), points[:, 2].max() - points[:, 2].min()
        if width < 1.0 or height < 1.0:
            continue
        facades.append(Facade(len(facades), origin, axis, normal, float(along.min()), float(along.max()),
                              float(points[:, 2].min()), float(points[:, 2].max()), group["faces"]))
    return facades


def facade_uvs(geometry: dict, facades: list[Facade]) -> dict:
    """Per-corner UVs in each façade's texture space, keyed by face index."""
    vertices = np.asarray(geometry["vertices"], dtype=np.float64)
    result = {}
    for facade in facades:
        for face in facade.faces:
            points = vertices[geometry["faces"][face]]
            u = (points[:, :2] @ facade.axis - facade.start) / facade.length
            v = (points[:, 2] - facade.bottom) / facade.height
            result[face] = np.stack([u, v], axis=1).round(6).tolist()
    return result


@dataclass
class Camera:
    x: float
    y: float
    z: float
    heading: float              # radians clockwise from north
    pitch: float = 0.0          # radians, up positive
    roll: float = 0.0
    fov: float | None = None    # horizontal, radians, across the image's long side
    projection: str = "perspective"
    width: int = 0
    height: int = 0

    def basis(self):
        sh, ch = math.sin(self.heading), math.cos(self.heading)
        sp, cp = math.sin(self.pitch), math.cos(self.pitch)
        forward = np.array([sh * cp, ch * cp, sp])
        right = np.array([ch, -sh, 0.0])
        up = np.cross(right, forward)
        if self.roll:
            sr, cr = math.sin(self.roll), math.cos(self.roll)
            right, up = right * cr + up * sr, up * cr - right * sr
        return forward, right, up

    def project(self, points):
        """Pixel coordinates (x, y) and a validity mask for world points (..., 3)."""
        forward, right, up = self.basis()
        rel = np.asarray(points, dtype=np.float64) - (self.x, self.y, self.z)
        f, r, u = rel @ forward, rel @ right, rel @ up
        if self.projection == "equirectangular":
            longitude = np.arctan2(r, f)
            latitude = np.arctan2(u, np.hypot(r, f))
            px = (longitude / (2 * math.pi) + 0.5) * self.width
            py = (0.5 - latitude / math.pi) * self.height
            valid = np.hypot(np.hypot(r, f), u) > 0.5
        else:
            focal = max(self.width, self.height) / 2 / math.tan(self.fov / 2)
            depth = np.where(f > 0.3, f, np.nan)
            px = self.width / 2 + focal * r / depth
            py = self.height / 2 - focal * u / depth
            valid = f > 0.3
        valid &= (px >= 0) & (px <= self.width - 1) & (py >= 0) & (py <= self.height - 1)
        return np.nan_to_num(px), np.nan_to_num(py), valid

    def pixels_per_metre(self, distance):
        span = 2 * math.pi if self.projection == "equirectangular" else self.fov
        return self.width / (span * max(distance, 0.1))

    def pose(self):
        return {"x": round(self.x, 3), "y": round(self.y, 3), "z": round(self.z, 3),
                "heading_deg": round(math.degrees(self.heading) % 360, 2),
                "pitch_deg": round(math.degrees(self.pitch), 2), "roll_deg": round(math.degrees(self.roll), 2)}


def camera_for(photo, position, ground, size) -> Camera | None:
    """Camera from reported metadata. None when heading or field of view is missing."""
    projection = photo.get("projection") or ("equirectangular" if photo.get("field_of_view") == 360 else "perspective")
    heading = photo.get("heading")
    fov = photo.get("field_of_view")
    if not isinstance(heading, (int, float)) or (projection == "perspective" and not fov):
        return None
    if projection == "perspective" and not 5 <= fov <= 170:
        return None
    return Camera(float(position[0]), float(position[1]), float(ground + EYE_HEIGHT[projection]),
                  math.radians(heading), math.radians(photo.get("pitch") or 0.0),
                  math.radians(photo.get("roll") or 0.0),
                  math.radians(fov) if projection == "perspective" else None, projection, size[0], size[1])


@dataclass
class Obstacles:
    """Building outlines as 2D edges with the height of their highest point."""
    starts: np.ndarray
    ends: np.ndarray
    tops: np.ndarray

    @classmethod
    def build(cls, outlines):
        starts, ends, tops = [], [], []
        for geometry, top in outlines:
            for part in polygons(geometry):
                for ring in [orient(part).exterior, *part.interiors]:
                    coords = np.asarray(ring.coords)[:, :2]
                    starts.append(coords[:-1])
                    ends.append(coords[1:])
                    tops.append(np.full(len(coords) - 1, top))
        if not starts:
            return cls(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
        return cls(np.concatenate(starts), np.concatenate(ends), np.concatenate(tops))

    def lowest_visible(self, camera_xy, camera_z, targets, margin=0.25):
        """For each target (x, y), the lowest height visible from the camera past every outline.

        A ray to (x, y, z) clears an outline of height h crossed at fraction t when
        camera_z + t (z - camera_z) > h, i.e. z > camera_z + (h - camera_z) / t.
        """
        targets = np.asarray(targets, dtype=np.float64)
        result = np.full(len(targets), -np.inf)
        if not len(self.tops) or not len(targets):
            return result
        camera_xy = np.asarray(camera_xy, dtype=np.float64)
        # Silhouette samples repeat each corner position at many heights: solve each position once.
        unique, inverse = np.unique(targets, axis=0, return_inverse=True)
        # Only outline edges inside the box spanned by the camera and the targets can be crossed.
        low = np.minimum(unique.min(axis=0), camera_xy)
        high = np.maximum(unique.max(axis=0), camera_xy)
        near = ((np.minimum(self.starts, self.ends) <= high).all(axis=1)
                & (np.maximum(self.starts, self.ends) >= low).all(axis=1))
        if not near.any():
            return result
        starts, tops = self.starts[near], self.tops[near]
        e = self.ends[near] - starts                                     # E x 2
        w = starts - camera_xy                                           # E x 2
        cross_we = w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]
        solved = np.empty(len(unique))
        chunk = max(64, 2_000_000 // len(starts))
        for first in range(0, len(unique), chunk):
            d = unique[first:first + chunk] - camera_xy                  # K x 2
            denominator = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = cross_we[None, :] / denominator
                s = (w[None, :, 0] * d[:, None, 1] - w[None, :, 1] * d[:, None, 0]) / denominator
                limit = 1 - margin / np.maximum(np.linalg.norm(d, axis=1), margin * 2)
                crossing = (np.abs(denominator) > 1e-12) & (t > 1e-6) & (t < limit[:, None]) & (s >= 0) & (s <= 1)
                needed = np.where(crossing, camera_z + (tops[None, :] - camera_z) / t, -np.inf)
            solved[first:first + chunk] = needed.max(axis=1)
        return solved[inverse.reshape(-1)]


def facade_samples(facade, columns, rows):
    u = facade.start + (np.arange(columns) + 0.5) / columns * facade.length
    z = facade.bottom + (np.arange(rows) + 0.5) / rows * facade.height
    return u, z


def evaluate(facade: Facade, camera: Camera, obstacles: Obstacles, max_distance: float = MAX_DISTANCE_M) -> dict | None:
    """Geometric quality of one photograph for one façade, or None when it cannot see it."""
    centre = facade.centre()
    offset = np.array([camera.x, camera.y]) - centre[:2]
    distance = float(np.linalg.norm(offset))
    if not MIN_DISTANCE_M <= distance <= max_distance or offset @ facade.normal <= 0.5:
        return None
    incidence = math.degrees(math.acos(min(1.0, offset @ facade.normal / distance)))
    if incidence > MAX_INCIDENCE_DEG:
        return None
    columns = max(4, min(48, int(facade.length / 0.75)))
    rows = max(3, min(24, int(facade.height / 1.0)))
    u, z = facade_samples(facade, columns, rows)
    points = facade.point(u[None, :], z[:, None])
    _, _, in_image = camera.project(points)
    lowest = obstacles.lowest_visible(np.array([camera.x, camera.y]), camera.z, points[0, :, :2])
    unblocked = z[:, None] > lowest[None, :]
    visible = in_image & unblocked
    coverage = float(visible.mean())
    if coverage < 0.05:
        return None
    resolution = camera.pixels_per_metre(distance)
    score = coverage * math.cos(math.radians(incidence)) * min(1.0, resolution / 80.0) \
        * (1.0 / (1.0 + distance / 40.0))
    return {"distance_m": round(distance, 2), "incidence_deg": round(incidence, 1), "coverage": round(coverage, 3),
            "unoccluded": round(float(unblocked.mean()), 3), "pixels_per_m": round(resolution, 1),
            "score": round(score, 4)}


# ---------------------------------------------------------------- pose refinement

def edge_image(image: Image.Image, max_width=1024):
    scale = min(1.0, max_width / image.width)
    small = image.convert("L").resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                                      Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(1.0))
    data = np.asarray(small, dtype=np.float32)
    gx = np.zeros_like(data)
    gy = np.zeros_like(data)
    gx[:, 1:-1] = data[:, 2:] - data[:, :-2]
    gy[1:-1, :] = data[2:, :] - data[:-2, :]
    return np.hypot(gx, gy), scale


def blurred(edges, radius):
    """Wider edge response for coarse search steps, so the true optimum is not stepped over."""
    if radius <= 0.5:
        return edges
    peak = float(edges.max()) or 1.0
    image = Image.fromarray((edges / peak * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(image, dtype=np.float32) * peak / 255


def vertical_tilt(image: Image.Image, camera: Camera, max_size=1600):
    """Pitch and roll from the vanishing point of near-vertical image lines (building edges, windows).

    Returns (pitch, roll, report) in radians, or None when too few consistent lines exist.
    Independent of the building model, so wrong building heights cannot bias it.
    """
    import cv2

    scale = min(1.0, max_size / max(image.size))
    gray = np.asarray(image.convert("L").resize((max(1, round(image.width * scale)),
                                                 max(1, round(image.height * scale)))), dtype=np.uint8)
    segments = cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return None
    segments = segments.reshape(-1, 4) / scale
    dx, dy = segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1]
    length = np.hypot(dx, dy)
    angle = np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))          # 0 = vertical in the image
    chosen = (length > 0.04 * camera.height) & (angle < 25)
    if chosen.sum() < 8:
        return None
    a = np.column_stack([segments[chosen, :2], np.ones(chosen.sum())])
    b = np.column_stack([segments[chosen, 2:], np.ones(chosen.sum())])
    lines = np.cross(a, b)
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    weights = length[chosen]
    rng = np.random.default_rng(0)
    best, inliers = None, None
    # RANSAC over pairs of lines; a line supports a vanishing point when its direction points at it.
    for _ in range(300):
        i, j = rng.choice(len(lines), 2, replace=False)
        point = np.cross(lines[i], lines[j])
        if not np.isfinite(point).all() or np.linalg.norm(point) < 1e-12:
            continue
        support = vanishing_support(segments[chosen], point) < math.radians(1.0)
        score = weights[support].sum()
        if best is None or score > best:
            best, inliers = score, support
    if inliers is None or inliers.sum() < 6 or weights[inliers].sum() < 0.3 * weights.sum():
        return None
    _, _, vt = np.linalg.svd(lines[inliers] * weights[inliers, None])
    point = vt[-1]
    focal = max(camera.width, camera.height) / 2 / math.tan(camera.fov / 2)
    cx, cy = camera.width / 2, camera.height / 2
    # Camera axes: x right, y up, z forward.
    direction = np.array([point[0] - cx * point[2], cy * point[2] - point[1], focal * point[2]])
    direction /= np.linalg.norm(direction)
    if direction[1] < 0:
        direction = -direction
    pitch = math.asin(np.clip(direction[2], -1, 1))
    roll = math.atan2(direction[0], direction[1])
    report = {"method": "Vertical vanishing point of image line segments", "lines": int(inliers.sum()),
              "pitch_deg": round(math.degrees(pitch), 2), "roll_deg": round(math.degrees(roll), 2)}
    return pitch, roll, report


PANORAMA_TILT_DEG = 35.0        # helmet cameras lean this far at most
PANORAMA_VIEWS = [(yaw, pitch) for pitch in (12, -12) for yaw in range(0, 360, 45)]


def panorama_tilt(image: Image.Image, view_px: int = 640):
    """Pitch and roll of a 360° photograph from the vertical lines of buildings and poles.

    Straight edges stay straight in perspective cut-outs. The plane through the camera and a vertical edge
    contains the vertical, so the vertical is the direction that lies in most of these planes.
    Returns (pitch, roll, report) in radians, or None when too few consistent lines exist.
    """
    import cv2

    pixels = np.asarray(image.convert("L").resize((min(image.width, 4096), min(image.width, 4096) // 2)), dtype=np.uint8)
    rows, columns = pixels.shape
    focal = view_px / 2 / math.tan(math.radians(33))
    across, down = np.meshgrid(np.arange(view_px) - view_px / 2 + 0.5, np.arange(view_px) - view_px / 2 + 0.5)
    rays = np.stack([across / focal, -down / focal, np.ones_like(across)], axis=-1)       # x right, y up, z forward
    normals, weights = [], []
    detector = cv2.createLineSegmentDetector()
    for yaw, pitch in PANORAMA_VIEWS:
        sy, cy, sp, cp = (f(math.radians(v)) for v in (yaw, pitch) for f in (math.sin, math.cos))
        turn = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
        x, y, z = np.moveaxis(rays @ turn.T, -1, 0)
        view = cv2.remap(pixels, ((np.arctan2(x, z) / (2 * math.pi) + 0.5) * columns - 0.5).astype(np.float32),
                         ((0.5 - np.arctan2(y, np.hypot(x, z)) / math.pi) * rows - 0.5).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        segments = detector.detect(view)[0]
        if segments is None:
            continue
        segments = segments.reshape(-1, 4) - view_px / 2
        length = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
        segments, length = segments[length > 0.07 * view_px], length[length > 0.07 * view_px]
        if not len(segments):
            continue
        ends = [np.column_stack([segments[:, i] / focal, -segments[:, i + 1] / focal, np.ones(len(segments))]) for i in (0, 2)]
        planes = np.cross(*ends)
        normals.append(planes / np.linalg.norm(planes, axis=1, keepdims=True) @ turn.T)
        weights.append(length)
    if not normals:
        return None
    normals, weights = np.concatenate(normals), np.concatenate(weights)
    upright = np.abs(normals[:, 1]) < math.sin(math.radians(PANORAMA_TILT_DEG))
    normals, weights = normals[upright], weights[upright]
    if len(normals) < 12:
        return None
    rng = np.random.default_rng(0)
    first, second = rng.integers(0, len(normals), (2, 3000))
    candidates = np.cross(normals[first], normals[second])
    size = np.linalg.norm(candidates, axis=1)
    candidates = candidates[size > 0.2] / size[size > 0.2, None]
    candidates *= np.where(candidates[:, 1] < 0, -1, 1)[:, None]
    candidates = candidates[candidates[:, 1] > math.cos(math.radians(PANORAMA_TILT_DEG))]
    if not len(candidates):
        return None
    limit = math.sin(math.radians(1.5))
    support = (np.abs(candidates @ normals.T) < limit) @ weights
    direction = candidates[support.argmax()]
    for _ in range(3):
        inliers = np.abs(normals @ direction) < limit
        if inliers.sum() < 10:
            return None
        direction = np.linalg.svd(normals[inliers] * weights[inliers, None], full_matrices=False)[2][-1]
        direction = -direction if direction[1] < 0 else direction
    # Lines all around are needed: from one side only, a lean along the view cannot be seen.
    spread = np.linalg.svd(normals[inliers] * np.sqrt(weights[inliers, None]), compute_uv=False)
    share = weights[inliers].sum() / weights.sum()
    if share < 0.2 or spread[1] < 0.15 * spread[0]:
        return None
    pitch, roll = math.asin(np.clip(direction[2], -1, 1)), math.atan2(direction[0], direction[1])
    return pitch, roll, {"method": "Vertical image lines all around the panorama", "lines": int(inliers.sum()),
                         "pitch_deg": round(math.degrees(pitch), 2), "roll_deg": round(math.degrees(roll), 2)}


def measured_tilt(path, camera: Camera, cache):
    """(pitch, roll) of a photograph in radians, kept in the cache directory; None when it cannot be measured."""
    name = cache / f"{path.stem}-{camera.projection}-{camera.width}x{camera.height}-1.json"
    try:
        return json.loads(name.read_text(encoding="utf-8"))["tilt"]
    except (OSError, ValueError, KeyError):
        pass
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        result = vertical_tilt(image, camera) if camera.projection == "perspective" else panorama_tilt(image)
    cache.mkdir(parents=True, exist_ok=True)
    name.write_text(json.dumps({"tilt": result and result[:2], "report": result and result[2]}), encoding="utf-8")
    return result and result[:2]


def vanishing_support(segments, point):
    """Angle between each segment and the direction from its midpoint to the vanishing point."""
    middle = (segments[:, :2] + segments[:, 2:]) / 2
    direction = segments[:, 2:] - segments[:, :2]
    if abs(point[2]) > 1e-9:
        towards = point[:2] / point[2] - middle
    else:
        towards = np.broadcast_to(point[:2], middle.shape)
    cosine = np.abs((direction * towards).sum(axis=1)) / (
        np.linalg.norm(direction, axis=1) * np.linalg.norm(towards, axis=1) + 1e-12)
    return np.arccos(np.clip(cosine, 0, 1))


def outline_points(outlines, camera_xy, radius=MAX_DISTANCE_M, step=0.25):
    """3D points along building silhouettes (vertical corners, eaves and ground lines) near the camera."""
    samples = []
    for outline in outlines:
        geometry, bottom, top = outline[:3]
        # Eave lines only where heights are measured; extruded heights are often approximate.
        measured = outline[3] if len(outline) > 3 else True
        for part in polygons(geometry):
            coords = np.asarray(part.exterior.coords)[:, :2]
            for a, b in zip(coords[:-1], coords[1:]):
                if min(np.linalg.norm(a - camera_xy), np.linalg.norm(b - camera_xy)) > radius:
                    continue
                count = max(2, int(np.linalg.norm(b - a) / step))
                t = np.linspace(0, 1, count)[:, None]
                xy = a + (b - a) * t
                if measured:
                    samples.append(np.column_stack([xy, np.full(count, top)]))
                samples.append(np.column_stack([xy, np.full(count, bottom)]))
                vertical = max(2, int((top - bottom) / step))
                samples.append(np.column_stack([np.repeat(a[None, :], vertical, 0), np.linspace(bottom, top, vertical)]))
    return np.concatenate(samples) if samples else np.zeros((0, 3))


def alignment(camera, points, edges, scale):
    px, py, valid = camera.project(points)
    if valid.sum() < 60:
        return 0.0
    x = np.clip((px[valid] * scale).astype(int), 0, edges.shape[1] - 1)
    y = np.clip((py[valid] * scale).astype(int), 0, edges.shape[0] - 1)
    return float(edges[y, x].mean())


def alignments(camera: Camera, headings, pitches, heights, points, edges, scale, chunk=96) -> np.ndarray:
    """alignment() for many poses at once: camera with each (heading, pitch, z), vectorised over poses."""
    headings, pitches, heights = (np.asarray(values, dtype=np.float64) for values in (headings, pitches, heights))
    result = np.zeros(len(headings))
    if not len(points):
        return result
    points = np.asarray(points, dtype=np.float64)
    sr, cr = math.sin(camera.roll), math.cos(camera.roll)
    rows, columns = edges.shape
    for first in range(0, len(headings), chunk):
        h, p, z = headings[first:first + chunk], pitches[first:first + chunk], heights[first:first + chunk]
        sh, ch, sp, cp = np.sin(h), np.cos(h), np.sin(p), np.cos(p)
        forward = np.stack([sh * cp, ch * cp, sp], axis=1)
        right = np.stack([ch, -sh, np.zeros_like(h)], axis=1)
        up = np.cross(right, forward)
        if camera.roll:
            right, up = right * cr + up * sr, up * cr - right * sr
        base = points - (camera.x, camera.y, 0.0)                    # N x 3; z handled per pose
        f = base @ forward.T - z[None, :] * forward[:, 2][None, :]   # N x C
        r = base @ right.T - z[None, :] * right[:, 2][None, :]
        u = base @ up.T - z[None, :] * up[:, 2][None, :]
        if camera.projection == "equirectangular":
            px = (np.arctan2(r, f) / (2 * math.pi) + 0.5) * camera.width
            py = (0.5 - np.arctan2(u, np.hypot(r, f)) / math.pi) * camera.height
            valid = np.hypot(np.hypot(r, f), u) > 0.5
        else:
            focal = max(camera.width, camera.height) / 2 / math.tan(camera.fov / 2)
            valid = f > 0.3
            depth = np.where(valid, f, 1.0)
            px = camera.width / 2 + focal * r / depth
            py = camera.height / 2 - focal * u / depth
        valid &= (px >= 0) & (px <= camera.width - 1) & (py >= 0) & (py <= camera.height - 1)
        x = np.clip((np.where(valid, px, 0) * scale).astype(np.intp), 0, columns - 1)
        y = np.clip((np.where(valid, py, 0) * scale).astype(np.intp), 0, rows - 1)
        values = np.where(valid, edges[y, x], 0.0)
        counts = valid.sum(axis=0)
        result[first:first + chunk] = np.where(counts >= 60, values.sum(axis=0) / np.maximum(counts, 1), 0.0)
    return result


def refine_pose(camera: Camera, image: Image.Image, outlines, obstacles: Obstacles | None = None):
    """Search heading, pitch and camera height for the pose whose projected building outlines best match
    image edges. Returns (camera, report). The reported pose is kept when no clear optimum exists."""
    reported = camera
    tilt = vertical_tilt(image, camera) if camera.projection == "perspective" else panorama_tilt(image)
    if tilt:
        camera = Camera(**{**camera.__dict__, "pitch": tilt[0], "roll": tilt[1]})
    edges, scale = edge_image(image)
    points = outline_points(outlines, np.array([camera.x, camera.y]))
    if obstacles is not None and len(points):
        # Only silhouettes the camera can see: drop samples hidden behind nearer outlines.
        lowest = obstacles.lowest_visible(np.array([camera.x, camera.y]), camera.z, points[:, :2], margin=0.4)
        points = points[points[:, 2] >= lowest - 0.05]
    ground = camera.z - EYE_HEIGHT[camera.projection]
    # Pixels per degree in the scaled edge image, to match blur widths to search steps.
    span = 360.0 if camera.projection == "equirectangular" else math.degrees(camera.fov)
    per_degree = max(edges.shape) / span
    initial = alignment(camera, points, edges, scale)
    background = float(edges.mean()) or 1.0
    eye = EYE_HEIGHT[camera.projection]
    heading_range = 10.0
    # Coarse to fine: the coarse level scans the whole range on wide edges; the best candidates from
    # separate heading regions are then refined on sharper edges and compared with each other, so
    # repeating windows or wrong building heights, which give several similar matches, are rejected.
    fine_levels = ((1.5, 0.25, 1.5, 0.5, (-0.3, 0.0, 0.3)), (0.3, 0.1, 0.5, 0.25, (-0.1, 0.0, 0.1)))

    def scan(centre, heading_span, heading_step, pitch_span, pitch_step, heights, absolute):
        sharpness = blurred(edges, per_degree * heading_step * 0.6)
        grid = [(float(dh), float(dp), height)
                for dh in np.arange(-heading_span, heading_span + 1e-6, heading_step)
                for dp in np.arange(-pitch_span, pitch_span + 1e-6, pitch_step)
                for height in heights]
        offsets = np.array(grid)
        values = alignments(centre, centre.heading + np.radians(offsets[:, 0]), centre.pitch + np.radians(offsets[:, 1]),
                            ground + offsets[:, 2] if absolute else centre.z + offsets[:, 2],
                            points, sharpness, scale)
        return [(float(value), dh, Camera(**{**centre.__dict__, "heading": centre.heading + math.radians(dh),
                                             "pitch": centre.pitch + math.radians(dp),
                                             "z": ground + height if absolute else centre.z + height}))
                for value, (dh, dp, height) in zip(values, grid)]

    pitch_span, pitch_step = (1.0, 0.5) if tilt else (9.0, 1.5)
    coarse = scan(camera, heading_range, 1.0, pitch_span, pitch_step, (eye - 0.4, eye, eye + 0.6, eye + 1.4), True)
    coarse.sort(key=lambda item: item[0], reverse=True)
    seeds = []
    for value, offset, candidate in coarse:
        if all(abs(offset - other) > 3.0 for _, other, _ in seeds):
            seeds.append((value, offset, candidate))
        if len(seeds) == 3:
            break
    finals = []
    for _, offset, centre in seeds:
        for level in fine_levels:
            centre = max(scan(centre, *level, False), key=lambda item: item[0])[2]
        finals.append((alignment(centre, points, edges, scale), centre))
    finals.sort(key=lambda item: item[0], reverse=True)
    value, refined = finals[0]
    distinct = value / max(finals[1][0], 1e-6) if len(finals) > 1 else 2.0
    inside = abs(math.degrees(refined.heading - camera.heading)) < heading_range - 0.5
    accepted = value >= initial * 1.08 and value >= background * 1.6 and inside and distinct >= 1.12
    report = {"method": "Edge alignment of projected building outlines",
              "initial_alignment": round(initial / background, 3), "refined_alignment": round(value / background, 3),
              "peak_distinctness": round(distinct, 3), "accepted": bool(accepted)}
    if tilt:
        report["tilt"] = tilt[2]
    if not accepted:
        report["reason"] = ("Best match at the edge of the search range" if not inside else
                            "Several similar matches (repeating structure or inaccurate building heights)"
                            if distinct < 1.12 else "No clear edge alignment")
        report["reason"] += "; reported heading and position kept" + (
            ", tilt from vanishing point" if tilt else "")
        return camera, report
    report["heading_change_deg"] = round(math.degrees(refined.heading - reported.heading), 2)
    report["pitch_change_deg"] = round(math.degrees(refined.pitch - reported.pitch), 2)
    report["camera_height_m"] = round(refined.z - ground, 2)
    return refined, report


# ---------------------------------------------------------------- texture projection

def bilinear(image: np.ndarray, px, py):
    x0 = np.clip(np.floor(px).astype(int), 0, image.shape[1] - 2)
    y0 = np.clip(np.floor(py).astype(int), 0, image.shape[0] - 2)
    fx = np.clip(px - x0, 0, 1)[..., None]
    fy = np.clip(py - y0, 0, 1)[..., None]
    top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def texture_size(facade: Facade, texel_m: float = TEXEL_M, max_px: int = MAX_TEXTURE_PX):
    texel = max(texel_m, facade.length / max_px, facade.height / max_px)
    return max(8, int(round(facade.length / texel))), max(8, int(round(facade.height / texel)))


SEAM_TEXELS = 6.0


def seam_weights(best: np.ndarray, seen: np.ndarray, width: float = SEAM_TEXELS) -> np.ndarray:
    """Per view, 1 where it is the best photograph, fading across seams over about width texels.

    Each texel keeps its best photograph away from seams, so misregistered photographs never
    ghost over each other; only a narrow band at each seam cross-fades between neighbours."""
    import cv2

    weights = np.empty(seen.shape, np.float32)
    for index in range(len(seen)):
        region = ((best == index) & seen[index]).astype(np.float32)
        weights[index] = cv2.GaussianBlur(region, (0, 0), width / 2) * seen[index] if region.any() else 0
    return weights


def project_facade(facade: Facade, views, obstacles: Obstacles, *, texel_m: float = TEXEL_M,
                   max_px: int = MAX_TEXTURE_PX, blend: bool = True):
    """Combine the views (camera, RGB array, weight) into an RGBA façade texture.

    Each texel takes the best photograph that sees it directly. With blend, every photograph's colours
    are first matched to the photograph covering most of the façade where they overlap, and seams
    between photographs cross-fade over a few texels. Texels no photograph sees stay transparent, so the wall
    material shows through. Returns (rgba, used) where used counts texels per view where it dominates.
    """
    width, height = texture_size(facade, texel_m, max_px)
    u = facade.start + (np.arange(width) + 0.5) / width * facade.length
    z = facade.top - (np.arange(height) + 0.5) / height * facade.height     # row 0 is the top
    points = facade.point(u[None, :], z[:, None])
    scores, colours = [], []
    for camera, pixels, weight in views:
        px, py, valid = camera.project(points)
        lowest = obstacles.lowest_visible(np.array([camera.x, camera.y]), camera.z, points[0, :, :2])
        valid &= z[:, None] > lowest[None, :]
        rays = points - (camera.x, camera.y, camera.z)
        cosine = np.abs(rays[..., :2] @ facade.normal) / np.maximum(np.linalg.norm(rays, axis=-1), 1e-6)
        score = np.where(valid, weight * (0.25 + cosine), 0).astype(np.float32)
        colour = np.zeros((height, width, 3), dtype=np.float32)
        if valid.any():
            colour[valid] = bilinear(pixels, px[valid] * pixels.shape[1] / camera.width,
                                     py[valid] * pixels.shape[0] / camera.height)
        scores.append(score)
        colours.append(colour)
    if not scores:
        return np.zeros((height, width, 4), np.uint8), []
    scores = np.stack(scores)
    colours = np.stack(colours)
    seen = scores > 0
    best = scores.argmax(axis=0)
    covered = seen.any(axis=0)
    used = [int(((best == index) & covered).sum()) for index in range(len(views))]
    if blend and len(views) > 1:
        reference = int(np.argmax(used))
        for index in range(len(views)):
            overlap = seen[index] & seen[reference]
            if index == reference or overlap.sum() < 200:
                continue
            # Per-channel gain from the overlap, limited so a wrong match cannot recolour the façade.
            gain = (colours[reference][overlap].mean(axis=0) + 1) / (colours[index][overlap].mean(axis=0) + 1)
            colours[index] *= np.clip(gain, 0.6, 1.6)
        weights = seam_weights(best, seen)
        # A texel seen only beside the regions of other photographs keeps its best photograph.
        lonely = covered & (weights.sum(axis=0) < 1e-6)
        weights[best[lonely], np.nonzero(lonely)[0], np.nonzero(lonely)[1]] = 1
        total = weights.sum(axis=0)
        colour = (weights[..., None] * colours).sum(axis=0) / np.maximum(total, 1e-12)[..., None]
    else:
        colour = np.take_along_axis(colours, best[None, :, :, None], axis=0)[0]
    alpha = covered.astype(np.uint8) * 255
    rgba = np.dstack([np.clip(colour, 0, 255).astype(np.uint8), alpha])
    return rgba, used
