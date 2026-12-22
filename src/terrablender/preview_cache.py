"""Cached, parallel source-view geometry for large projects.

The source view shows every imported building. Building those meshes is the slowest part of opening a large
project, so each building source (one imported file or download) gets its own compact triangle array, computed
in worker processes on all CPU cores and saved under ``cache/preview`` in the project. A source is recomputed
only when its buildings, its height reference or the terrain change, so reopening a project reads the saved
arrays instead of rebuilding a hundred thousand meshes.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import shape

from .heights import ground_height, terrain_under, vertical_setting
from .project import Project
from .terrain import elevation_at, read_grid

CACHE_VERSION = 1
# Below this many buildings to compute, starting worker processes costs more than it saves.
PARALLEL_THRESHOLD = 3000
MISMATCH_SAMPLES = 50

_grids: dict = {}


def cache_directory(project: Project) -> Path:
    directory = project.file("cache/preview")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def source_key(source_id: str, metadata: str, ids: list[str], terrain: str | None) -> str:
    digest = hashlib.sha256()
    for part in (str(CACHE_VERSION), source_id, metadata or "", terrain or "", *sorted(ids)):
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()[:32]


def grid_for(terrain_directory: str | None):
    if not terrain_directory:
        return None
    if terrain_directory not in _grids:
        _grids.clear()  # One terrain at a time per process.
        _grids[terrain_directory] = read_grid(Path(terrain_directory))
    return _grids[terrain_directory]


def triangles(mesh_data: dict) -> np.ndarray:
    vertices = np.asarray(mesh_data["vertices"], dtype=np.float64)
    corners = [(face[0], face[i], face[i + 1]) for face in mesh_data["faces"] for i in range(1, len(face) - 1)]
    if not corners:
        return np.zeros((0, 3, 3), np.float32)
    return vertices[np.asarray(corners, dtype=np.intp)].astype(np.float32)


EMPTY = np.zeros((0, 3, 3), np.float64)


def row_keys(*columns: np.ndarray) -> np.ndarray:
    """One 64-bit key per row of exactly comparable columns (float bit patterns or integers)."""
    key = np.zeros(len(columns[0]), np.uint64)
    for column in columns:
        bits = np.ascontiguousarray(column).view(np.uint64) if column.dtype == np.float64 \
            else column.astype(np.int64).view(np.uint64)
        key = (key ^ bits) * np.uint64(0x9E3779B97F4A7C15)
        key ^= key >> np.uint64(29)
    return key


def flat_rings(buildings: list[list[dict]]):
    """All rings of all surfaces as one point array, without their repeated closing points."""
    ring_lists, ring_surface, ring_outer, surface_owner = [], [], [], []
    for building, surfaces in enumerate(buildings):
        for surface in surfaces:
            for position, ring in enumerate(surface["rings"]):
                ring_lists.append(ring)
                ring_surface.append(len(surface_owner))
                ring_outer.append(position == 0)
            surface_owner.append(building)
    lengths = np.fromiter((len(ring) for ring in ring_lists), np.intp, len(ring_lists))
    if ring_lists and isinstance(ring_lists[0], np.ndarray):
        points = np.concatenate(ring_lists).astype(np.float64, copy=False)
    else:
        points = np.array([point for ring in ring_lists for point in ring], dtype=np.float64).reshape(-1, 3)
    ends = np.cumsum(lengths)
    starts = ends - lengths
    closed = (lengths > 1) & (points[starts] == points[np.maximum(ends - 1, 0)]).all(axis=1)
    keep = np.ones(len(points), bool)
    keep[ends[closed] - 1] = False
    lengths = lengths - closed
    return (points[keep], np.repeat(np.arange(len(ring_lists)), lengths), lengths,
            np.asarray(ring_surface, np.intp), np.asarray(ring_outer, bool), np.asarray(surface_owner, np.intp))


def simple_surfaces(points, starts, lengths, candidates) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangles of the candidate surfaces (one ring each) that are triangles or convex planar quads:
    most CityGML surfaces. Returns triangles, the surface of each, and the surfaces handled.

    The winding follows the ring, as in geometry.measured_surfaces, so normals and shading match.
    Degenerate triangles count as handled and produce nothing, like zero-area surfaces before."""
    handled = np.zeros(len(candidates), bool)
    out, owners = [], []
    three = np.flatnonzero(lengths == 3)
    if len(three):
        stack = points[starts[three][:, None] + np.arange(3)]
        normal = np.cross(stack[:, 1] - stack[:, 0], stack[:, 2] - stack[:, 0])
        good = np.linalg.norm(normal, axis=1) > 1e-8
        handled[three] = True
        out.append(stack[good])
        owners.append(candidates[three[good]])
    four = np.flatnonzero(lengths == 4)
    if len(four):
        quads = points[starts[four][:, None] + np.arange(4)]
        following = np.roll(quads, -1, axis=1)
        normal = np.stack([((quads[:, :, 1] - following[:, :, 1]) * (quads[:, :, 2] + following[:, :, 2])).sum(1),
                           ((quads[:, :, 2] - following[:, :, 2]) * (quads[:, :, 0] + following[:, :, 0])).sum(1),
                           ((quads[:, :, 0] - following[:, :, 0]) * (quads[:, :, 1] + following[:, :, 1])).sum(1)], 1)
        edges = following - quads
        turns = np.cross(edges, np.roll(edges, -1, axis=1))
        # Convex: every corner turns the same way as the surface normal.
        convex = (np.einsum("nkd,nd->nk", turns, normal) > 0).all(axis=1) & (np.linalg.norm(normal, axis=1) > 1e-8)
        handled[four[convex]] = True
        quads = quads[convex]
        out += [quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]
        owners += [candidates[four[convex]], candidates[four[convex]]]
    if not out:
        return EMPTY, np.zeros(0, np.intp), handled
    return np.concatenate(out), np.concatenate(owners), handled


def polygon_triangles(points: np.ndarray, ring_of_point: np.ndarray, surface_of_ring: np.ndarray,
                      outer_of_ring: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact triangles of many planar surfaces at once (outer rings and holes as open 3D rings).

    Each surface is projected onto the plane of its largest normal component and triangulated with a
    constrained Delaunay triangulation, which adds no vertices, so every corner maps back to one of the
    surface's own 3D vertices. Returns triangles, their surface, and the surfaces that need the exact
    fallback (vertices that meet, or rings that are invalid, in that projection)."""
    import shapely

    ring_count = len(surface_of_ring)
    lengths = np.bincount(ring_of_point, minlength=ring_count)
    starts = np.zeros(ring_count, np.intp)
    starts[1:] = np.cumsum(lengths)[:-1]
    index = np.arange(len(points))
    start = starts[ring_of_point]
    following = np.where(index - start == lengths[ring_of_point] - 1, start, index + 1)
    a, b = points, points[following]
    surface_of_point = surface_of_ring[ring_of_point]
    on_outer = outer_of_ring[ring_of_point]
    terms = np.stack([(a[:, 1] - b[:, 1]) * (a[:, 2] + b[:, 2]), (a[:, 2] - b[:, 2]) * (a[:, 0] + b[:, 0]),
                      (a[:, 0] - b[:, 0]) * (a[:, 1] + b[:, 1])], axis=1)
    normal = np.stack([np.bincount(surface_of_point[on_outer], terms[on_outer, axis], minlength=count)
                       for axis in range(3)], axis=1)
    rows = np.arange(count)
    drop = np.abs(normal).argmax(axis=1)
    usable = np.abs(normal[rows, drop]) >= 1e-8          # no area: skipped, as in measured_surfaces
    sign = np.sign(normal[rows, drop])
    first, second = (drop + 1) % 3, (drop + 2) % 3
    flat = np.ascontiguousarray(np.stack([points[index, first[surface_of_point]],
                                          points[index, second[surface_of_point]]], axis=1))

    def duplicates(*columns):
        key = np.sort(row_keys(surface_of_point, *columns))
        repeated = np.flatnonzero(key[1:] == key[:-1])
        surfaces = np.zeros(count, np.intp)
        if len(repeated):
            # Keys are sorted, so map each repeat back to a surface through the original order.
            order = np.argsort(row_keys(surface_of_point, *columns), kind="stable")
            np.add.at(surfaces, surface_of_point[order[repeated + 1]], 1)
        return surfaces

    # Two different 3D vertices on one projected point cannot be mapped back: those take the fallback.
    slow = usable & (duplicates(flat[:, 0].copy(), flat[:, 1].copy())
                     != duplicates(points[:, 0].copy(), points[:, 1].copy(), points[:, 2].copy()))
    chosen = usable & ~slow
    take_ring = chosen[surface_of_ring]
    take_point = take_ring[ring_of_point]
    nothing = (EMPTY, np.zeros(0, np.intp))
    if not take_point.any():
        return (*nothing, np.flatnonzero(slow))
    kept_rings = np.flatnonzero(take_ring)
    renumber = np.full(ring_count, -1)
    renumber[kept_rings] = np.arange(len(kept_rings))
    rings = shapely.linearrings(flat[take_point], indices=renumber[ring_of_point[take_point]])
    surface_ids, polygon_index = np.unique(surface_of_ring[kept_rings], return_inverse=True)
    surfaces = shapely.polygons(rings, indices=polygon_index.ravel())
    valid = shapely.is_valid(surfaces) & ~shapely.is_empty(surfaces)
    slow[surface_ids[~valid]] = True
    surfaces, surface_ids = surfaces[valid], surface_ids[valid]
    if not len(surfaces):
        return (*nothing, np.flatnonzero(slow))
    parts, which = shapely.get_parts(shapely.constrained_delaunay_triangles(surfaces), return_index=True)
    if not len(parts):
        return (*nothing, np.flatnonzero(slow))
    owner = surface_ids[which]
    corners = shapely.get_coordinates(shapely.get_exterior_ring(parts)).reshape(len(parts), 4, 2)[:, :3]
    # Map corners back to vertices through exact (surface, x, y) keys, then confirm the match.
    vertex_index = index[take_point]
    vertex_key = row_keys(surface_of_point[vertex_index], flat[vertex_index, 0].copy(), flat[vertex_index, 1].copy())
    order = np.argsort(vertex_key)
    sorted_keys = vertex_key[order]
    flat_corners = corners.reshape(-1, 2)
    corner_owner = np.repeat(owner, 3)
    corner_key = row_keys(corner_owner, flat_corners[:, 0].copy(), flat_corners[:, 1].copy())
    found = np.minimum(np.searchsorted(sorted_keys, corner_key), len(sorted_keys) - 1)
    mapped = vertex_index[order[found]]
    exact = ((sorted_keys[found] == corner_key) & (surface_of_point[mapped] == corner_owner)
             & (flat[mapped] == flat_corners).all(axis=1)).reshape(-1, 3).all(axis=1)
    if not exact.all():                                  # a key collision: those surfaces take the exact path
        slow[np.unique(owner[~exact])] = True
    result = points[mapped.reshape(-1, 3)]
    # Wind each triangle like its surface's outer ring.
    area = ((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
            - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
    flip = np.sign(area) != sign[owner]
    result[flip] = result[flip][:, ::-1]
    keep = ~slow[owner]
    return result[keep], owner[keep], np.flatnonzero(slow)


def unique_triangles(triangles_: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """Indices of the first copy of each triangle per building. Adjacent CityGML parts can repeat a
    shared triangle with reversed winding; geometry.measured_surfaces drops those as well."""
    if not len(triangles_):
        return np.zeros(0, np.intp)
    grid = np.round(triangles_ * 1e5).astype(np.int64)
    order = np.lexsort((grid[:, :, 2], grid[:, :, 1], grid[:, :, 0]), axis=-1)
    ordered = np.take_along_axis(grid, order[:, :, None], axis=1).reshape(len(grid), 9)
    key = row_keys(owners, *[ordered[:, column] for column in range(9)])
    _, first = np.unique(key, return_index=True)
    return np.sort(first)


def measured_batch(buildings: list[list[dict]]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Preview triangles of many buildings' measured surfaces: vectorized for nearly all surfaces,
    the exact per-surface path (geometry.measured_surfaces) for the rest.

    Returns the triangles, the building of each, and the buildings that failed with the reason."""
    from .geometry import measured_surfaces

    points, ring_of_point, lengths, ring_surface, ring_outer, surface_owner = flat_rings(buildings)
    surface_count = len(surface_owner)
    ring_starts = np.cumsum(lengths) - lengths
    rings_per_surface = np.bincount(ring_surface, minlength=surface_count)
    outer_ring = np.flatnonzero(ring_outer)                 # one per surface, in surface order
    parts, owners, failures = [], [], {}
    single = np.flatnonzero(rings_per_surface == 1)
    simple, simple_surface, handled_single = simple_surfaces(
        points, ring_starts[outer_ring[single]], lengths[outer_ring[single]], single)
    if len(simple):
        parts.append(simple)
        owners.append(surface_owner[simple_surface])
    handled = np.zeros(surface_count, bool)
    handled[single[handled_single]] = True
    pending = np.flatnonzero(~handled)
    if len(pending):
        local = np.full(surface_count, -1)
        local[pending] = np.arange(len(pending))
        take_ring = ~handled[ring_surface]
        take_point = take_ring[ring_of_point]
        renumber = np.cumsum(take_ring) - 1
        polygon, which, slow = polygon_triangles(points[take_point], renumber[ring_of_point[take_point]],
                                                 local[ring_surface[take_ring]], ring_outer[take_ring], len(pending))
        if len(polygon):
            parts.append(polygon)
            owners.append(surface_owner[pending[which]])
        for item in slow:
            surface = pending[item]
            building = int(surface_owner[surface])
            if building in failures:
                continue
            rings = [points[ring_starts[ring]:ring_starts[ring] + lengths[ring]].tolist()
                     for ring in np.flatnonzero(ring_surface == surface)]
            try:
                mesh = triangles(measured_surfaces([{"role": "wall", "rings": rings}]).data())
            except ValueError as error:
                failures[building] = str(error)
                continue
            parts.append(mesh.astype(np.float64))
            owners.append(np.full(len(mesh), building))
    if parts:
        triangles_all, owners_all = np.concatenate(parts), np.concatenate(owners)
        keep = unique_triangles(triangles_all, owners_all)
        triangles_all, owners_all = triangles_all[keep], owners_all[keep]
        if failures:
            keep = ~np.isin(owners_all, list(failures))
            triangles_all, owners_all = triangles_all[keep], owners_all[keep]
    else:
        triangles_all, owners_all = EMPTY, np.zeros(0, np.intp)
    present = set(np.unique(owners_all).tolist())
    for building in range(len(buildings)):
        if building not in present and building not in failures:
            failures[building] = "The CityGML building does not contain usable surfaces."
    return triangles_all, owners_all, failures


def extruded_triangles(footprints, bases, heights) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of footprint extrusions (or flat footprints without a height), for many buildings at once.

    Returns triangles and the index of the building each belongs to."""
    import shapely
    from shapely.geometry.polygon import orient

    parts, owners, tops, bottoms = [], [], [], []
    for index, (footprint, base, height) in enumerate(zip(footprints, bases, heights)):
        for part in (footprint.geoms if footprint.geom_type == "MultiPolygon" else [footprint]):
            if part.is_empty:
                continue
            parts.append(orient(part))
            owners.append(index)
            tops.append(base + height if height else base + 0.08)
            bottoms.append(base if height else None)
    if not parts:
        return EMPTY, np.zeros(0, np.intp)
    owners = np.asarray(owners)
    tops = np.asarray(tops, dtype=np.float64)
    result, result_owners = [], []
    # Roofs (and flat footprints): one vectorized constrained triangulation of all parts.
    collections = shapely.constrained_delaunay_triangles(np.asarray(parts, dtype=object))
    flat, which = shapely.get_parts(collections, return_index=True)
    if len(flat):
        corners = shapely.get_coordinates(shapely.get_exterior_ring(flat)).reshape(len(flat), 4, 2)[:, :3]
        area = ((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
                - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
        corners[area < 0] = corners[area < 0][:, ::-1]          # counter-clockwise: facing up
        roof = np.concatenate([corners, np.repeat(tops[which][:, None, None], 3, axis=1)], axis=2)
        result.append(roof)
        result_owners.append(owners[which])
        extruded = np.array([bottoms[i] is not None for i in which])
        if extruded.any():
            ground = roof[extruded][:, ::-1].copy()
            ground[:, :, 2] = np.array([bottoms[i] for i in which[extruded]])[:, None]
            result.append(ground)
            result_owners.append(owners[which][extruded])
    # Walls: two triangles per ring edge, wound like geometry.extrusion.
    for index, part in enumerate(parts):
        if bottoms[index] is None:
            continue
        low, high = bottoms[index], tops[index]
        for ring in [part.exterior, *part.interiors]:
            points = np.asarray(ring.coords)[:, :2]
            a, b = points[:-1], points[1:]
            keep = (a != b).any(axis=1)
            a, b = a[keep], b[keep]
            if not len(a):
                continue
            n = len(a)
            quad = np.empty((n, 4, 3))
            quad[:, 0, :2], quad[:, 1, :2], quad[:, 2, :2], quad[:, 3, :2] = a, b, b, a
            quad[:, :2, 2], quad[:, 2:, 2] = low, high
            result += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
            result_owners += [np.full(n, owners[index]), np.full(n, owners[index])]
    return np.concatenate(result), np.concatenate(result_owners)


def preview_arrays(buildings: list[dict], grid) -> dict:
    """Preview triangles for one source's buildings.

    Each building is a dict with ``id``, ``footprint`` (local shapely geometry), ``surfaces`` (local measured
    surfaces with ``role`` and ``rings``, or None), ``height`` and ``vertical`` (the source's height setting)."""
    ids, parts, owners, mismatch, failures = [], [], [], [], []
    plain, measured, shifts = [], [], []
    for building in buildings:
        surfaces = building["surfaces"]
        if not surfaces:
            plain.append(building)
            continue
        setting, shift = building["vertical"], 0.0
        try:
            if setting["mode"] == "offset":
                shift = setting["offset"]
            elif setting["mode"] == "terrain" and grid:
                terrain = terrain_under(building["footprint"], grid)
                if terrain is not None:
                    shift = terrain - ground_height(surfaces)
            elif grid and len(mismatch) < MISMATCH_SAMPLES:
                terrain = terrain_under(building["footprint"], grid)
                if terrain is not None:
                    mismatch.append(terrain - ground_height(surfaces))
        except Exception as error:  # One damaged building must not hide the others.
            failures.append(f"{building['id']}: {error}")
            continue
        measured.append(building)
        shifts.append(shift)
    if measured:
        mesh, which, failed = measured_batch([building["surfaces"] for building in measured])
        failures += [f"{measured[index]['id']}: {reason}" for index, reason in sorted(failed.items())]
        if len(mesh):
            mesh = mesh + np.stack([np.zeros(len(which)), np.zeros(len(which)),
                                    np.asarray(shifts)[which]], axis=1)[:, None, :]
            present = np.unique(which)
            position = np.full(len(measured), -1)
            position[present] = np.arange(len(present))
            ids += [measured[i]["id"] for i in present]
            parts.append(mesh.astype(np.float32))
            owners.append(position[which].astype(np.uint32))
    if plain:
        bases = []
        for building in plain:
            base = None
            if grid:
                sample = building["footprint"].representative_point()
                base = elevation_at(sample.x, sample.y, grid)
            bases.append(base if base is not None else 0.0)
        mesh, which = extruded_triangles([b["footprint"] for b in plain], bases, [b["height"] for b in plain])
        if len(mesh):
            present = np.unique(which)
            position = np.full(len(plain), -1)
            position[present] = np.arange(len(present)) + len(ids)
            ids += [plain[i]["id"] for i in present]
            parts.append(mesh.astype(np.float32))
            owners.append(position[which].astype(np.uint32))
    if parts:
        triangles_all, owners_all = np.concatenate(parts), np.concatenate(owners)
        # Building by building, as the renderer and the per-source files expect.
        order = np.argsort(owners_all, kind="stable")
        triangles_all, owners_all = triangles_all[order], owners_all[order]
    else:
        triangles_all, owners_all = np.zeros((0, 3, 3), np.float32), np.zeros(0, np.uint32)
    return {"ids": ids, "triangles": triangles_all, "owners": owners_all, "mismatch": mismatch,
            "failures": failures}


def save_preview(output: Path, arrays: dict) -> None:
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as stream:
        np.savez(stream, ids=np.array(arrays["ids"], dtype="U32"), triangles=arrays["triangles"],
                 owners=arrays["owners"], mismatch=np.array(arrays["mismatch"], np.float64),
                 failures=np.array(arrays["failures"][:20], dtype=str))
        temporary = Path(stream.name)
    temporary.replace(target)


def build_source(project_path: str, source_id: str, terrain_directory: str | None, output: str) -> str:
    """Triangulate every building of one source and save the arrays. Runs in a worker process."""
    project = Project(project_path)
    grid = grid_for(terrain_directory)
    rows = project.buildings("WHERE b.source_id = ?", (source_id,),
                             columns="b.id, b.footprint, b.surfaces, b.height")
    buildings, failures = [], []
    for row in rows:
        try:
            buildings.append({"id": row["id"], "footprint": shape(json.loads(row["footprint"])),
                              "surfaces": json.loads(row["surfaces"]) if row["surfaces"] else None,
                              "height": row["height"], "vertical": vertical_setting(row["source_metadata"])})
        except Exception as error:
            failures.append(f"{row['id']}: {error}")
    arrays = preview_arrays(buildings, grid)
    arrays["failures"] = failures + arrays["failures"]
    save_preview(Path(output), arrays)
    return output


class PreviewCache:
    """Builds and loads the cached source geometry; owns a process pool sized to the machine.

    While imports keep adding sources, each source's arrays are kept in memory so a reload reads only the
    new ones, and the combined scene file is written only once the set of sources stops changing (two
    loads in a row with the same sources, or the first load after opening the project)."""

    def __init__(self):
        self.pool = None
        self.memory: dict[str, dict] = {}
        self.last_names: tuple | None = None

    def executor(self):
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=max(1, os.cpu_count() or 1),
                                            mp_context=multiprocessing.get_context("spawn"))
        return self.pool

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None
        self.memory.clear()

    def source_arrays(self, path: Path) -> dict:
        if path.name not in self.memory:
            with np.load(path, allow_pickle=False) as arrays:
                self.memory[path.name] = {name: arrays[name] for name in
                                          ("ids", "triangles", "owners", "mismatch", "failures")}
        return self.memory[path.name]

    def load(self, project: Project, summaries: list[dict], terrain_directory: Path | None, progress=None):
        """Return (triangles, owners, mismatch samples, warnings) for every building in summaries."""
        terrain = str(terrain_directory) if terrain_directory else None
        directory = cache_directory(project)
        by_source: dict[str, list[str]] = {}
        metadata: dict[str, str] = {}
        for row in summaries:
            by_source.setdefault(row["source_id"], []).append(row["id"])
            metadata[row["source_id"]] = row["source_metadata"]
        files = {source_id: directory / f"{source_key(source_id, metadata[source_id], ids, terrain)}.npz"
                 for source_id, ids in by_source.items()}
        missing = [source_id for source_id, path in files.items() if not path.is_file()]
        pending = sum(len(by_source[source_id]) for source_id in missing)
        if missing:
            if progress:
                progress(f"Preparing previews of {pending:,} buildings")
            arguments = [(str(project.path), source_id, terrain, str(files[source_id])) for source_id in missing]
            if pending >= PARALLEL_THRESHOLD and len(missing) > 1:
                futures = [self.executor().submit(build_source, *item) for item in arguments]
                for future in futures:
                    future.result()
            else:
                for item in arguments:
                    build_source(*item)
        index = {row["id"]: position for position, row in enumerate(summaries)}
        names = tuple(sorted(path.name for path in files.values()))
        # One combined file per set of sources: reopening reads a single file instead of one per source.
        combined = directory / f"scene-{hashlib.sha256(json.dumps(list(names)).encode()).hexdigest()[:32]}.npz"
        stable = self.last_names is None or self.last_names == names
        first = self.last_names is None
        self.last_names = names
        if combined.is_file() and (first or not self.memory):
            self.memory.clear()
            with np.load(combined, allow_pickle=False) as arrays:
                ids, triangles_all, owners_all = arrays["ids"], arrays["triangles"], arrays["owners"]
                mismatch, failures = arrays["mismatch"].tolist(), arrays["failures"].tolist()
        else:
            ids, chunks, owner_chunks, mismatch, failures, count = [], [], [], [], [], 0
            for name in names:
                arrays = self.source_arrays(directory / name)
                if len(arrays["ids"]):
                    owner_chunks.append(arrays["owners"].astype(np.int64) + count)
                    count += len(arrays["ids"])
                    ids.append(arrays["ids"])
                    chunks.append(arrays["triangles"])
                mismatch.extend(arrays["mismatch"].tolist())
                failures.extend(arrays["failures"].tolist())
            for name in set(self.memory) - set(names):
                del self.memory[name]
            ids = np.concatenate(ids) if ids else np.zeros(0, "U32")
            triangles_all = np.concatenate(chunks) if chunks else np.zeros((0, 3, 3), np.float32)
            owners_all = (np.concatenate(owner_chunks) if owner_chunks else np.zeros(0)).astype(np.uint32)
            if stable and not combined.is_file():
                with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as stream:
                    np.savez(stream, ids=ids, triangles=triangles_all, owners=owners_all,
                             mismatch=np.array(mismatch, np.float64), failures=np.array(failures[:20], dtype=str))
                    temporary = Path(stream.name)
                temporary.replace(combined)
                self.memory.clear()  # The combined file now holds them; keep one copy in memory, not two.
        mapping = np.array([index.get(identity, -1) for identity in ids.tolist()], dtype=np.int64)
        owners = mapping[owners_all] if len(mapping) else np.zeros(0, np.int64)
        keep = owners >= 0
        triangles_all = triangles_all[keep] if not keep.all() else triangles_all
        owners_all = owners[keep].astype(np.uint32)
        warnings = [f"Preview unavailable for building {item}" for item in failures]
        # Keep the cache to the current sources. A file written in the last minutes may belong to an import
        # that is committing right now (its preview is saved just before its buildings), so it stays.
        current = set(names) | {combined.name}
        recent = time.time() - 600
        for stale in directory.glob("*.npz"):
            try:
                if stale.name not in current and stale.stat().st_mtime < recent:
                    stale.unlink(missing_ok=True)
            except OSError:
                pass
        return triangles_all, owners_all, mismatch, warnings
