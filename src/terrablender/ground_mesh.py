"""Terrain geometry of streets: exact kerb lines, kerbstones, lowered crossings, railway tracks and road markings.

The lattice cells along a kerb are cut exactly at the kerb line. The carriageway lies one kerb height below the pavement
and a stone strip runs along its edge, so streets stay crisp at any viewing distance. Cells keep their borders, which is
why neighbouring chunks fit without gaps. Kerb heights, rail profiles and marking patterns are usual dimensions, not
measurements; where kerbs, rails and markings are comes from the map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.ops import substring

from .geo import polygons
from .map_data import densified, on_ground

KERB_M, STONE_M, LIP_M = 0.12, 0.15, 0.02
PARTS = ("ground", "kerb", "rail", "sleeper", "marking")
PART = {name: index for index, name in enumerate(PARTS)}
MARKED = {"marked", "zebra", "uncontrolled", "traffic_signals", "pedestrian_signals"}
RAIL_WIDTH, RAIL_TOP, SLEEPER = 0.07, 0.19, (2.5, 0.26, 0.07)       # sleeper: length, width, height above the ballast


def smoothstep(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def tidy(geometry, smallest: float, tolerance: float):
    """A polygon without slivers and tiny holes."""
    parts = []
    for part in polygons(geometry):
        if part.area >= smallest:
            holes = [ring for ring in part.interiors if shapely.Polygon(ring).area >= smallest]
            parts.append(shapely.Polygon(part.exterior, holes))
    joined = shapely.union_all(parts).simplify(tolerance) if parts else shapely.Polygon()
    return shapely.union_all(polygons(shapely.make_valid(joined)))


def split(geometry, bounds, columns: int, rows: int, margin: float) -> dict:
    """A geometry cut into grid pieces that overlap by ``margin``: {(column, row): piece}, row 0 in the north.

    Halving the area again and again keeps this fast for the connected street network of a whole city."""
    west, south, east, north = bounds
    wide, high = (east - west) / columns, (north - south) / rows
    result = {}

    def halve(piece, c0, c1, r0, r1):
        area = shapely.box(west + c0 * wide - margin, north - r1 * high - margin, west + c1 * wide + margin, north - r0 * high + margin)
        if not area.contains(piece):
            piece = shapely.make_valid(piece.intersection(area))
        if piece.is_empty:
            return
        if c1 - c0 == 1 and r1 - r0 == 1:
            result[c0, r0] = piece
        elif c1 - c0 >= r1 - r0:
            middle = (c0 + c1) // 2
            halve(piece, c0, middle, r0, r1)
            halve(piece, middle, c1, r0, r1)
        else:
            middle = (r0 + r1) // 2
            halve(piece, c0, c1, r0, middle)
            halve(piece, c0, c1, middle, r1)
    halve(geometry, 0, columns, 0, rows)
    return result


class Neighbourhoods:
    """Looks up the part of a large geometry around a point."""

    def __init__(self, geometry, size: float = 150.0, margin: float = 30.0):
        self.bounds = geometry.bounds
        self.columns, self.rows = (max(1, int((self.bounds[i + 2] - self.bounds[i]) / size)) for i in (0, 1))
        self.pieces = split(geometry, self.bounds, self.columns, self.rows, margin)

    def at(self, x: float, y: float):
        west, south, east, north = self.bounds
        column = int(np.clip((x - west) / max(east - west, 1e-9) * self.columns, 0, self.columns - 1))
        row = int(np.clip((north - y) / max(north - south, 1e-9) * self.rows, 0, self.rows - 1))
        return self.pieces.get((column, row), shapely.Polygon())


def with_vertices(geometry, points: np.ndarray, tolerance: float = 1e-6):
    """The polygons with an additional vertex at every point that lies on their boundary."""
    rings, polygon_of = [], []
    for number, part in enumerate(polygons(geometry)):
        for ring in (part.exterior, *part.interiors):
            rings.append(np.asarray(ring.coords)[:-1, :2])
            polygon_of.append(number)
    start = np.concatenate(rings)
    end = np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])
    ring_of = np.repeat(np.arange(len(rings)), [len(ring) for ring in rings])
    tree = shapely.STRtree(shapely.linestrings(np.stack([start, end], axis=1)))
    point, segment = tree.query(shapely.points(points), predicate="dwithin", distance=tolerance)
    if not len(point):
        return geometry
    at = points[point]
    from_start, from_end = np.linalg.norm(at - start[segment], axis=1), np.linalg.norm(at - end[segment], axis=1)
    # A vertex that is already there takes exactly the position of the point.
    same = from_start <= tolerance
    moved = start.copy()
    moved[segment[same]] = at[same]
    new = ~same & (from_end > tolerance)
    order = np.lexsort((from_start[new], segment[new]))
    positions = segment[new][order] + 1
    xy = np.insert(moved, positions, at[new][order], axis=0)
    ring_of = np.insert(ring_of, positions, ring_of[segment[new][order]])
    closed = shapely.linearrings(xy, indices=ring_of)
    first = np.concatenate([[True], np.diff(polygon_of) > 0])
    polygon_of = np.array(polygon_of)
    if (~first).any():
        shells = shapely.polygons(closed[first])
        holes = {number: closed[(polygon_of == number) & ~first] for number in np.unique(polygon_of[~first])}
        shells = [shapely.polygons(closed[np.flatnonzero(first)[number]], holes[number]) if number in holes else shell
                  for number, shell in enumerate(shells)]
        return shapely.multipolygons(shells)
    return shapely.multipolygons(shapely.polygons(closed))


@dataclass
class Streets:
    """Where the ground is lowered and by how much."""
    road: object                # lowered carriageway
    stone: object               # kerbstones along it
    joins: object               # where kerbless roads meet it: the ground runs down to the carriageway
    ramps: object               # where paths and crossings meet the kerb
    height: float = KERB_M

    @classmethod
    def of(cls, plan, height: float = KERB_M):
        if plan.kerbed is None or plan.kerbed.is_empty or height <= 0:
            return None
        road = plan.kerbed
        if not plan.covered.is_empty:
            near = plan.covered.intersection(shapely.box(*road.bounds))
            road = road.difference(near.buffer(0.5, quad_segs=2))       # a narrow pavement always remains at the walls
        road = tidy(road.buffer(-0.2, quad_segs=2).buffer(0.2, quad_segs=4), 8.0, 0.03)
        if road.is_empty:
            return None
        kerbless = shapely.make_valid(plan.roads.difference(road.buffer(0.02)))
        kerbless = shapely.union_all([part for part in polygons(kerbless) if part.area > 6 and not part.buffer(-0.6).is_empty])
        joins = road.boundary.intersection(kerbless.buffer(0.15)) if not kerbless.is_empty else shapely.LineString()
        stone = road.buffer(STONE_M, join_style="mitre", mitre_limit=2).difference(road)
        if not kerbless.is_empty:
            stone = stone.difference(kerbless.buffer(0.05))
            # The carriageway gets a vertex wherever a kerbstone strip ends, so that both share their edges.
            if not stone.is_empty:
                road = with_vertices(road, np.unique(shapely.get_coordinates(stone), axis=0))
        border = shapely.linestrings(segments_of(road))
        tree = shapely.STRtree(border)
        points = []
        if plan.walks:
            walks = np.array([shapely.linestrings(xy) for xy in plan.walks], dtype=object)
            walk, segment = tree.query(walks, predicate="intersects")
            met = shapely.intersection(walks[walk], border[segment])
            points = list(met[shapely.get_type_id(met) == 0])
        walked = shapely.STRtree(points) if points else None
        shapely.prepare(road)
        for item in plan.crossings:
            node = shapely.Point(item["x"], item["y"])
            if not road.contains(node) or (walked is not None and len(walked.query(node, predicate="dwithin", distance=7))):
                continue
            first = shapely.get_point(shapely.shortest_line(border[tree.nearest(node)], node), 0)
            direction = np.array([node.x - first.x, node.y - first.y])
            length = np.linalg.norm(direction)
            if length < 0.3:
                continue
            far = np.array([node.x, node.y]) + direction / length * 15
            ray = shapely.LineString([(node.x, node.y), far])
            hits = shapely.intersection(ray, border[tree.query(ray, predicate="intersects")])
            points.append(first)
            if len(hits):
                closest = hits[np.argmin(shapely.distance(hits, node))]
                points.append(shapely.get_point(shapely.shortest_line(closest, node), 0))
        return cls(road, stone, joins, shapely.MultiPoint(points), height)

    def divide(self, bounds, columns: int, rows: int) -> dict:
        """The streets of every chunk, each a little larger than the chunk: {(column, row): Streets}."""
        found = [split(item, bounds, columns, rows, 8.0) if not item.is_empty else {}
                 for item in (self.road, self.stone, self.joins, self.ramps)]
        nothing = shapely.Polygon(), shapely.Polygon(), shapely.LineString(), shapely.MultiPoint()
        return {key: Streets(road, *(parts.get(key, empty) for parts, empty in zip(found[1:], nothing[1:])), self.height)
                for key, road in found[0].items()}

    def near(self, bounds, margin=6.0) -> "Streets | None":
        area = shapely.box(*bounds).buffer(margin, join_style="mitre")
        if not self.road.intersects(area):
            return None
        clipped = [shapely.make_valid(item.intersection(area)) for item in (self.road, self.stone, self.joins, self.ramps)]
        shapely.prepare(clipped)
        return Streets(*clipped, self.height)

    def drop(self, x, y, inside) -> np.ndarray:
        """How far the ground lies below the terrain surface; ``inside``: on the carriageway side."""
        points = shapely.points(x, y)
        result = np.zeros(np.shape(x), np.float64)
        if not self.joins.is_empty:
            result = np.maximum(result, self.height * (1 - smoothstep(0.1, 3.0, shapely.distance(points, self.joins))))
        if not self.ramps.is_empty:
            result = np.maximum(result, max(0, self.height - LIP_M) * (1 - smoothstep(1.1, 2.6, shapely.distance(points, self.ramps))))
        return np.where(inside, self.height, result)


class Surface:
    """Heights and normals of one chunk between its lattice vertices."""

    def __init__(self, xs, ys, heights, normals):
        self.x0, self.y0 = xs[0], ys[0]
        self.dx, self.dy = (xs[-1] - xs[0]) / (len(xs) - 1), (ys[0] - ys[-1]) / (len(ys) - 1)
        self.heights, self.slopes = heights, normals

    def _mix(self, values, x, y):
        c = np.clip((np.asarray(x, float) - self.x0) / self.dx, 0, values.shape[1] - 1)
        r = np.clip((self.y0 - np.asarray(y, float)) / self.dy, 0, values.shape[0] - 1)
        c0, r0 = np.minimum(c.astype(int), values.shape[1] - 2), np.minimum(r.astype(int), values.shape[0] - 2)
        fc, fr = c - c0, r - r0
        if values.ndim == 3:
            fc, fr = fc[..., None], fr[..., None]
        return (values[r0, c0] * (1 - fc) + values[r0, c0 + 1] * fc) * (1 - fr) + \
            (values[r0 + 1, c0] * (1 - fc) + values[r0 + 1, c0 + 1] * fc) * fr

    def z(self, x, y):
        return self._mix(self.heights, x, y)

    def normal(self, x, y):
        result = self._mix(self.slopes, x, y)
        return result / np.linalg.norm(result, axis=-1, keepdims=True)


class Builder:
    """Collects vertices with normals and texture coordinates, quads and triangles."""

    def __init__(self):
        self.vertices, self.normals, self.uv = [], [], []
        self.quads, self.quad_parts, self.triangles, self.triangle_parts = [], [], [], []
        self.count = 0

    def add(self, vertices, normals, uv) -> int:
        first = self.count
        self.vertices.append(np.asarray(vertices, np.float64).reshape(-1, 3))
        self.normals.append(np.asarray(normals, np.float32).reshape(-1, 3))
        self.uv.append(np.asarray(uv, np.float32).reshape(-1, 2))
        self.count += len(self.vertices[-1])
        return first

    def faces(self, indices, part: str):
        indices = np.asarray(indices, np.int32)
        if len(indices):
            store, parts = (self.quads, self.quad_parts) if indices.shape[1] == 4 else (self.triangles, self.triangle_parts)
            store.append(indices)
            parts.append(np.full(len(indices), PART[part], np.uint8))

    def arrays(self) -> dict:
        def joined(items, empty):
            return np.concatenate(items) if items else empty
        quads = joined(self.quads, np.zeros((0, 4), np.int32))
        triangles = joined(self.triangles, np.zeros((0, 3), np.int32))
        return {"vertices": joined(self.vertices, np.zeros((0, 3))).astype(np.float32), "faces": quads, "triangles": triangles,
                "uv": joined(self.uv, np.zeros((0, 2), np.float32)), "normals": joined(self.normals, np.zeros((0, 3), np.float32)),
                "parts": np.concatenate([joined(self.quad_parts, np.zeros(0, np.uint8)), joined(self.triangle_parts, np.zeros(0, np.uint8))])}


def segments_of(geometry) -> np.ndarray:
    """All boundary segments of a polygon as (n, 2, 2)."""
    result = []
    for part in polygons(geometry):
        for ring in (part.exterior, *part.interiors):
            xy = np.asarray(ring.coords)[:, :2]
            result.append(np.stack([xy[:-1], xy[1:]], axis=1))
    return np.concatenate(result) if result else np.zeros((0, 2, 2))


def ground_faces(builder: Builder, xs, ys, surface: Surface, streets: Streets | None) -> np.ndarray:
    """The ground of a chunk; returns the lattice heights with lowered carriageways."""
    west, south, east, north = xs[0], ys[-1], xs[-1], ys[0]
    nx, ny = len(xs) - 1, len(ys) - 1
    xx, yy = np.meshgrid(xs, ys)
    index = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    corners = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4)

    def uv(x, y):
        return np.stack([(x - west) / (east - west), (y - south) / (north - south)], axis=-1)
    local = streets.near((west, south, east, north)) if streets else None
    if local is None:
        first = builder.add(np.stack([xx, yy, surface.heights], axis=-1), surface.slopes, uv(xx, yy))
        builder.faces(corners + first, "ground")
        return surface.heights
    inside = shapely.contains_xy(local.road, xx, yy)
    drop = local.drop(xx.ravel(), yy.ravel(), inside.ravel()).reshape(xx.shape)
    lowered = (surface.heights - drop).astype(np.float32)
    boxes = shapely.box(np.tile(xs[:-1], ny), np.repeat(ys[1:], nx), np.tile(xs[1:], ny), np.repeat(ys[:-1], nx))
    lines = np.concatenate([segments_of(local.road), segments_of(local.stone)])
    cut = np.unique(shapely.STRtree(boxes).query(shapely.linestrings(lines), predicate="intersects")[1]) if len(lines) else np.zeros(0, int)
    whole = np.ones(len(boxes), bool)
    whole[cut] = False
    centre_x, centre_y = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    cx, cy = np.meshgrid(centre_x, centre_y)
    driven = shapely.contains_xy(local.road, cx, cy).ravel()
    # Whole cells use the lattice vertices, one set per side of the kerb.
    for side in (False, True):
        cells = corners[whole & (driven == side)]
        if not len(cells):
            continue
        used, compact = np.unique(cells, return_inverse=True)
        x, y = xx.ravel()[used], yy.ravel()[used]
        z = surface.heights.ravel()[used] - local.drop(x, y, np.full(len(x), side))
        first = builder.add(np.stack([x, y, z], axis=-1), surface.slopes.reshape(-1, 3)[used], uv(x, y))
        builder.faces(compact.reshape(-1, 4) + first, "ground")
    if not len(cut):
        return lowered
    cells = boxes[cut]
    road = shapely.intersection(cells, local.road)
    stone = shapely.intersection(cells, local.stone)
    rest = shapely.difference(shapely.difference(cells, local.road), local.stone)
    rings = local.road.boundary
    for pieces, side, part in ((rest, False, "ground"), (road, True, "ground"), (stone, False, "kerb")):
        triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
        triangles = shapely.orient_polygons(triangles[shapely.area(triangles) > 1e-7])
        if not len(triangles):
            continue
        xy = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
        _, chosen, inverse = np.unique(np.round(xy * 2000).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        points = xy[chosen]
        z = surface.z(points[:, 0], points[:, 1]) - local.drop(points[:, 0], points[:, 1], np.full(len(points), side))
        if part == "kerb":
            located = shapely.points(points)
            coordinates = np.stack([shapely.line_locate_point(rings, located) if rings.geom_type == "LineString" else along(rings, located),
                                    shapely.distance(rings, located)], axis=-1)
        else:
            coordinates = uv(points[:, 0], points[:, 1])
        first = builder.add(np.column_stack([points, z]), surface.normal(points[:, 0], points[:, 1]), coordinates)
        faces = inverse.reshape(-1, 3)
        distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        builder.faces(faces[distinct] + first, part)
    kerb_faces(builder, cells, road, surface, local, rings)
    return lowered


def along(rings, points) -> np.ndarray:
    """Distance along the closest ring for texture coordinates."""
    parts = shapely.get_parts(rings)
    which = shapely.STRtree(parts).query_nearest(points, all_matches=False)
    result = np.zeros(len(points))
    result[which[0]] = shapely.line_locate_point(parts[which[1]], points[which[0]])
    return result


def kerb_faces(builder: Builder, cells, road, surface: Surface, local: Streets, rings) -> None:
    """The visible side of the kerb: every edge of a carriageway piece that is not a cell border."""
    pieces, owner = shapely.get_parts(road, return_index=True)
    polygon = shapely.get_type_id(pieces) == 3
    pieces, owner = shapely.orient_polygons(pieces[polygon]), owner[polygon]
    if not len(pieces):
        return
    lines, line_owner = shapely.get_rings(pieces, return_index=True)
    xy, ring = shapely.get_coordinates(lines, return_index=True)
    same = ring[:-1] == ring[1:]
    a, b, box = xy[:-1][same], xy[1:][same], shapely.bounds(cells)[owner[line_owner[ring[:-1][same]]]]
    border = np.zeros(len(a), bool)
    for axis, side in ((0, 0), (1, 1), (0, 2), (1, 3)):
        border |= (np.abs(a[:, axis] - box[:, side]) < 1e-6) & (np.abs(b[:, axis] - box[:, side]) < 1e-6)
    length = np.linalg.norm(b - a, axis=1)
    keep = ~border & (length > 1e-4)
    a, b, length = a[keep], b[keep], length[keep]
    if not len(a):
        return
    outside = np.zeros(len(a), bool)
    high_a, high_b = (local.height - local.drop(p[:, 0], p[:, 1], outside) for p in (a, b))
    visible = np.maximum(high_a, high_b) > 1e-6
    a, b, length, high_a, high_b = a[visible], b[visible], length[visible], high_a[visible], high_b[visible]
    if not len(a):
        return
    low_a, low_b = (surface.z(p[:, 0], p[:, 1]) - local.height for p in (a, b))
    corners = np.stack([np.column_stack([a, low_a]), np.column_stack([a, low_a + high_a]),
                        np.column_stack([b, low_b + high_b]), np.column_stack([b, low_b])], axis=1)
    direction = (b - a) / length[:, None]
    normal = np.column_stack([-direction[:, 1], direction[:, 0], np.zeros(len(a))])
    middle = shapely.points((a + b) / 2)
    start = (shapely.line_locate_point(rings, middle) if rings.geom_type == "LineString" else along(rings, middle)) - length / 2
    texture = np.stack([np.column_stack([start, -high_a]), np.column_stack([start, 0 * start]),
                        np.column_stack([start + length, 0 * start]), np.column_stack([start + length, -high_b])], axis=1)
    first = builder.add(corners, np.repeat(normal, 4, axis=0), texture)
    builder.faces(np.arange(len(a) * 4).reshape(-1, 4) + first, "kerb")


# ---------------------------------------------------------------- tracks and markings

def boxes_along(builder: Builder, start, end, width, bottom, top, part: str, caps=False) -> None:
    """Beams between point pairs: top and both sides (and ends). ``bottom``/``top``: heights at start and end, (n, 2)."""
    if not len(start):
        return
    direction = end - start
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = direction / np.maximum(length, 1e-9)
    side = np.column_stack([-direction[:, 1], direction[:, 0]])
    half = side * width / 2
    left0, right0, left1, right1 = start + half, start - half, end + half, end - half

    def quad(points, heights, normal):
        corners = np.stack([np.column_stack([p, h]) for p, h in zip(points, heights)], axis=1)
        flat = np.stack([np.zeros_like(length[:, 0]), length[:, 0], length[:, 0], np.zeros_like(length[:, 0])], axis=1)
        across = np.stack([np.zeros(len(start)), np.zeros(len(start)), np.full(len(start), width), np.full(len(start), width)], axis=1)
        first = builder.add(corners, np.repeat(normal, 4, axis=0), np.stack([flat, across], axis=-1))
        builder.faces(np.arange(len(start) * 4).reshape(-1, 4) + first, part)
    flat = np.zeros((len(start), 1))
    up = np.column_stack([flat, flat, flat + 1])
    quad((right0, right1, left1, left0), (top[:, 0], top[:, 1], top[:, 1], top[:, 0]), up)
    if bottom is None:
        return
    quad((left0, left1, left1, left0), (top[:, 0], top[:, 1], bottom[:, 1], bottom[:, 0]), np.column_stack([side, flat]))
    quad((right1, right0, right0, right1), (top[:, 1], top[:, 0], bottom[:, 0], bottom[:, 1]), np.column_stack([-side, flat]))
    if caps:
        quad((left1, right1, right1, left1), (top[:, 1], top[:, 1], bottom[:, 1], bottom[:, 1]), np.column_stack([direction, flat]))
        quad((right0, left0, left0, right0), (top[:, 0], top[:, 0], bottom[:, 0], bottom[:, 0]), np.column_stack([-direction, flat]))


def frames_along(xy):
    """Unit normals to the left of a polyline at its vertices."""
    tangent = np.gradient(xy, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    return np.column_stack([-tangent[:, 1], tangent[:, 0]]), tangent


class Tracks:
    """Rails and sleepers of all mapped tracks, prepared once and cut by chunk (each piece belongs to its middle)."""

    def __init__(self, plan):
        rails, sleepers = [], []
        for xy, tram, gauge in plan.tracks:
            line = densified(np.asarray(xy, float), 0.75)
            if len(line) < 2:
                continue
            left, _ = frames_along(line)
            for sign in (1, -1):
                edge = line + left * sign * (gauge + RAIL_WIDTH) / 2
                rails.append(np.column_stack([edge[:-1], edge[1:], np.full(len(edge) - 1, tram)]))
            if not tram:
                axis = shapely.linestrings(line)
                count = int(axis.length / 0.62)
                if count:
                    distance = (np.arange(count) + 0.5) * axis.length / count
                    middle = shapely.get_coordinates(shapely.line_interpolate_point(axis, distance))
                    ahead = shapely.get_coordinates(shapely.line_interpolate_point(axis, np.minimum(distance + 0.3, axis.length)))
                    behind = shapely.get_coordinates(shapely.line_interpolate_point(axis, np.maximum(distance - 0.3, 0)))
                    way = ahead - behind
                    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
                    sleepers.append(np.column_stack([middle, way]))
        self.rails = np.concatenate(rails) if rails else np.zeros((0, 5))
        self.sleepers = np.concatenate(sleepers) if sleepers else np.zeros((0, 4))

    def build(self, builder: Builder, bounds, height) -> None:
        west, south, east, north = bounds

        def here(x, y):
            return (x >= west) & (x < east) & (y > south) & (y <= north)
        rails = self.rails[here((self.rails[:, 0] + self.rails[:, 2]) / 2, (self.rails[:, 1] + self.rails[:, 3]) / 2)]
        for tram in (False, True):
            part = rails[rails[:, 4] == tram]
            start, end = part[:, :2], part[:, 2:4]
            ground = np.stack([height(start[:, 0], start[:, 1]), height(end[:, 0], end[:, 1])], axis=1)
            if tram:
                boxes_along(builder, start, end, RAIL_WIDTH, None, ground + 0.012, "rail")
            else:
                boxes_along(builder, start, end, RAIL_WIDTH, ground - 0.02, ground + RAIL_TOP, "rail")
        beams = self.sleepers[here(self.sleepers[:, 0], self.sleepers[:, 1])]
        across = np.column_stack([-beams[:, 3], beams[:, 2]]) * SLEEPER[0] / 2
        start, end = beams[:, :2] - across, beams[:, :2] + across
        ground = np.stack([height(start[:, 0], start[:, 1]), height(end[:, 0], end[:, 1])], axis=1)
        boxes_along(builder, start, end, SLEEPER[1], ground - 0.03, ground + SLEEPER[2], "sleeper", caps=True)


BUSY = {"motorway", "trunk", "primary", "secondary", "tertiary"}


def marking_shapes(data, plan, streets: Streets | None) -> list:
    """Painted lines the map gives reason for: zebra crossings and lane lines. Patterns are typical, not surveyed."""
    result = []
    road = streets.road if streets else plan.roads
    if road is None or road.is_empty:
        return result
    shapely.prepare(road)
    around = Neighbourhoods(road)
    lines = [line for line in data.lines if line["category"] == "road" and on_ground(line["tags"])]
    axes = [shapely.linestrings(line["xy"]) for line in lines]
    tree = shapely.STRtree(axes) if axes else None
    crossings = []
    for item in plan.crossings:
        tags = item.get("tags", {})
        kind = tags.get("crossing:markings") or tags.get("crossing_ref") or tags.get("crossing") or ""
        painted = kind == "zebra" or kind in MARKED or kind.startswith("zebra")
        node = shapely.Point(item["x"], item["y"])
        crossings.append(node)
        if not painted or tree is None or not road.contains(node):
            continue
        axis = axes[tree.nearest(node)]
        if axis.distance(node) > 1:
            continue
        at = axis.project(node)
        a, b = (np.array(axis.interpolate(d).coords[0]) for d in (max(0, at - 1), min(axis.length, at + 1)))
        way = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        side = np.array([-way[1], way[0]])
        middle = np.array([node.x, node.y])
        across = shapely.LineString([middle - side * 14, middle + side * 14]).intersection(around.at(node.x, node.y))
        across = next((part for part in shapely.get_parts(across) if part.distance(node) < 0.01), None)
        if across is None or not 2.5 < across.length < 26:
            continue
        ends = np.array(across.coords)[[0, -1]]
        first, last = sorted(((end - middle) @ side) for end in ends)
        for offset in np.arange(first + 0.35, last - 0.75, 1.0):
            corners = [middle + side * s + way * w for s, w in ((offset, -1.5), (offset + 0.5, -1.5), (offset + 0.5, 1.5), (offset, 1.5))]
            result.append(shapely.Polygon(corners))
    ends = {}
    for axis in axes:
        for point in (axis.coords[0], axis.coords[-1]):
            key = tuple(np.round(point[:2], 1))
            ends[key] = ends.get(key, 0) + 1
    joints = [shapely.Point(key).buffer(9) for key, count in ends.items() if count > 2]
    keep_free = np.array(joints + [node.buffer(4) for node in crossings], dtype=object)
    free = shapely.STRtree(keep_free) if len(keep_free) else None
    for line, axis in zip(lines, axes):
        tags = line["tags"]
        try:
            lanes = int(float(tags.get("lanes", 0)))
        except ValueError:
            lanes = 0
        single = tags.get("oneway") in {"yes", "-1", "1"}
        lanes = lanes or (2 if tags.get("highway") in BUSY and not single and line["width"] >= 5.5 else 1)
        if lanes < 2 or tags.get("highway") not in BUSY and not tags.get("lane_markings") == "yes":
            continue
        for number in range(1, min(lanes, 8)):
            offset = (number / lanes - 0.5) * line["width"]
            path = axis.parallel_offset(abs(offset), "left" if offset > 0 else "right") if abs(offset) > 0.05 else axis
            if free is not None:
                path = path.difference(shapely.union_all(keep_free[free.query(path)]))
            for piece in shapely.get_parts(path):
                if piece.geom_type != "LineString" or piece.length < 4:
                    continue
                for start in np.arange(0.5, piece.length - 3, 7.5):
                    dash = substring(piece, start, start + 3)
                    strip = dash.buffer(0.06, cap_style="flat")
                    if road.contains(strip):
                        result.append(strip)
    return [shape for shape in result if shape.is_valid and shape.area > 0.02]


def marking_faces(builder: Builder, shapes: list, tree, bounds, height, raise_m: float = 0.006) -> int:
    """Markings whose middle lies in the chunk, laid onto the carriageway."""
    if tree is None:
        return 0
    west, south, east, north = bounds
    chosen = []
    for i in tree.query(shapely.box(*bounds)):
        middle = shapes[i].centroid
        if west <= middle.x < east and south < middle.y <= north:
            chosen.append(shapely.segmentize(shapes[i], 1.0))
    if not chosen:
        return 0
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(np.array(chosen, dtype=object)))
    triangles = shapely.orient_polygons(triangles[shapely.area(triangles) > 1e-7])
    xy = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
    normal = np.tile((0.0, 0.0, 1.0), (len(xy), 1))
    first = builder.add(np.column_stack([xy, height(xy[:, 0], xy[:, 1]) + raise_m]), normal, xy - (west, south))
    builder.faces(np.arange(len(xy)).reshape(-1, 3) + first, "marking")
    return len(chosen)

