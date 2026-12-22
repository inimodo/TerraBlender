"""Georeference elevation and orthoimagery in the project's shared CRS."""

from __future__ import annotations

import hashlib
import json
import tempfile
import os
import warnings
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

from .geo import Region, ensure_reference
from .project import Project, write_json
from .providers import register_source, store_input


def geographic_bounds(path: Path):
    with rasterio.open(path) as raster:
        if raster.crs:
            return transform_bounds(raster.crs, "EPSG:4326", *raster.bounds, densify_pts=41)
    return None


def import_raster(project: Project, source: Path, kind: str, licence: str,
                  bounds=None, attribution=None) -> str:
    folders = {"elevation": "elevation", "orthoimage": "orthophotos"}
    if kind not in folders:
        raise ValueError("Choose an elevation raster or an orthophoto.")
    retained, digest = store_input(project, source, folders[kind])
    native = geographic_bounds(retained)
    region = Region(*(bounds or native)) if bounds or native else None
    if region is None:
        raise ValueError("Enter the four WGS 84 bounds for this raster.")
    override = bounds is not None and (native is None or not np.allclose(native, bounds, atol=5.1e-10, rtol=0))
    path = retained
    if override:
        if region.east <= region.west:
            raise ValueError("Split a raster crossing the date line before assigning manual bounds.")
        key = hashlib.sha256(json.dumps(bounds).encode()).hexdigest()[:16]
        path = retained.with_name(f"{digest}-{key}.tif")
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=retained.parent) as temp:
                staged = Path(temp) / "located.tif"
                copy_raster(retained, staged, driver="GTiff")
                with rasterio.open(staged, "r+") as dataset:
                    dataset.crs = "EPSG:4326"
                    dataset.transform = from_bounds(*bounds, dataset.width, dataset.height)
                staged.replace(path)
    with rasterio.open(path) as raster:
        if kind == "elevation" and raster.count != 1:
            raise ValueError("Elevation import requires a single-band elevation raster in metres.")
        metadata = {"filename": source.name, "crs": raster.crs.to_string(), "bounds_wgs84": region.values(),
                    "placement": "Entered bounds" if override else "Embedded georeferencing",
                    "original": project.relative(retained), "licence": licence.strip() or "Unspecified by the importer"}
    if attribution:
        metadata.update(attribution)
    ensure_reference(project, *region.center)
    if kind == "elevation":
        metadata["vertical_units"] = "metres"
    with project.connect() as connection:
        source_id = register_source(connection, project, path, digest, kind, "Local raster" if not attribution
                                    else attribution["provider"], metadata)
    write_json(path.with_suffix(".bounds.json"), dict(zip(("west", "south", "east", "north"), region.values())))
    return source_id


def source_lists(sources):
    """Previous project versions used one source ID per raster kind."""
    return {kind: [ids] if isinstance(ids, str) else list(ids) for kind, ids in sources.items()}


TERRAIN_DETAIL = {
    # Maximum elevation samples and orthophoto pixels per tile side. The source
    # resolution is never exceeded, so a 1 m DEM keeps 1 m spacing up to the limit.
    "preview": ("Preview", 512, 2048),
    "standard": ("Standard", 1024, 4096),
    "high": ("High", 2048, 8192),
    "full": ("Full source resolution", 4096, 16384),
}
DEFAULT_TERRAIN_DETAIL = "high"


def detail_limits(settings: dict) -> tuple[int, int]:
    _, samples, pixels = TERRAIN_DETAIL.get(settings.get("terrain_detail") or DEFAULT_TERRAIN_DETAIL,
                                            TERRAIN_DETAIL[DEFAULT_TERRAIN_DETAIL])
    return samples, pixels


def warp_band(raster, band, width, height, transform, crs, *, resampling=Resampling.bilinear):
    data = np.full((height, width), np.nan, dtype=np.float32)
    reproject(source=rasterio.band(raster, band), destination=data,
              dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
              resampling=resampling, num_threads=max(1, min(8, os.cpu_count() or 2)))
    return data


def make_terrain(project: Project, directory: Path, sources: dict, new_source=None) -> dict:
    settings = project.settings()
    sample_limit, pixel_limit = detail_limits(settings)
    rasters = []
    coverage, source_paths, used = [], {}, set()
    resolution = {}
    with project.connect() as connection:
        for kind, ids in source_lists(sources).items():
            for source_id in ids:
                row = connection.execute("SELECT path, metadata FROM sources WHERE id = ?", (source_id,)).fetchone()
                path = project.file(row["path"])
                with rasterio.open(path) as raster:
                    bounds = transform_bounds(raster.crs, settings["crs"], *raster.bounds)
                    # Native pixel size in project metres along each axis.
                    resolution[path] = ((bounds[2] - bounds[0]) / raster.width,
                                        (bounds[3] - bounds[1]) / raster.height)
                    geographic = transform_bounds(raster.crs, "EPSG:4326", *raster.bounds)
                meta = json.loads(row["metadata"])
                coverage.append({"filename": meta["filename"], "kind": kind,
                                 "bounds": meta.get("bounds_wgs84", list(geographic))})
                source_paths[source_id] = path
                rasters.append((kind, path, bounds))
    # Rasters that overlap or touch form a cluster sampled on one shared lattice, split into blocks of at
    # most the detail limit. Blocks take their edge heights from the neighbouring samples, so the terrain is
    # one seamless surface where rasters overlap. Distant clusters keep their own sampling resolution.
    tiles, grids = [], []
    for cluster in raster_clusters(rasters, resolution):
        west = min(b[0] for _, _, b in cluster)
        south = min(b[1] for _, _, b in cluster)
        east = max(b[2] for _, _, b in cluster)
        north = max(b[3] for _, _, b in cluster)
        elevation = [(path, b) for kind, path, b in cluster if kind == "elevation"]
        if elevation:
            step = min(max(min(resolution[path]), max(b[2] - b[0], b[3] - b[1]) / sample_limit)
                       for path, b in elevation)
            columns = max(2, round((east - west) / step))
            rows = max(2, round((north - south) / step))
        else:
            columns = rows = 2
        dx, dy = (east - west) / columns, (north - south) / rows
        column_cuts = np.linspace(0, columns, -(-columns // sample_limit) + 1).round().astype(int)
        row_cuts = np.linspace(0, rows, -(-rows // sample_limit) + 1).round().astype(int)
        ortho_step = min((min(resolution[path]) for kind, path, _ in cluster if kind == "orthoimage"), default=None)
        for r0, r1 in zip(row_cuts, row_cuts[1:]):
            for c0, c1 in zip(column_cuts, column_cuts[1:]):
                block = (west + c0 * dx, north - r1 * dy, west + c1 * dx, north - r0 * dy)
                margin = (block[0] - MARGIN * dx, block[1] - MARGIN * dy, block[2] + MARGIN * dx, block[3] + MARGIN * dy)
                paths = {}
                for kind, path, b in cluster:
                    reach = margin if kind == "elevation" else block
                    if b[0] < reach[2] and b[2] > reach[0] and b[1] < reach[3] and b[3] > reach[1]:
                        paths.setdefault(kind, []).append(path)
                if not paths:
                    continue
                tile_dir = directory / f"tile-{len(tiles)}"
                tile_dir.mkdir(exist_ok=True)
                spacing = {"elevation": (dx, dy), "orthoimage": ortho_step}
                contributors = set()
                result = terrain_tile(settings, tile_dir, paths, block, sources, spacing, contributors,
                                      (sample_limit, pixel_limit), cells=(c1 - c0, r1 - r0) if elevation else None)
                if result:
                    used.update(contributors)
                    terrain, grid = result
                    tiles.append(terrain)
                    grids.append(grid)
    if not tiles or (new_source and source_paths[new_source] not in used):
        raise ValueError("No usable raster samples were found in this import.")
    write_json(directory / "grid.json", {"version": 2, "tiles": grids})
    return {"tiles": tiles, "coverage": coverage}


MARGIN = 2  # Cells sampled around each block so its edges and normals match its neighbours.


def raster_clusters(rasters, resolution):
    """Group rasters whose extents overlap or touch (within two source pixels)."""
    parent = list(range(len(rasters)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, (_, path_a, a) in enumerate(rasters):
        for j in range(i + 1, len(rasters)):
            _, path_b, b = rasters[j]
            tolerance = 2 * max(*resolution[path_a], *resolution[path_b])
            if a[0] <= b[2] + tolerance and b[0] <= a[2] + tolerance and \
                    a[1] <= b[3] + tolerance and b[1] <= a[3] + tolerance:
                parent[root(i)] = root(j)
    groups = {}
    for index, raster in enumerate(rasters):
        groups.setdefault(root(index), []).append(raster)
    return list(groups.values())


def edge_average(values: np.ndarray) -> np.ndarray:
    """Values on a (h+2, w+2) grid whose outer ring holds the neighbouring cells: the ring becomes the
    mean of the cells either side of the block edge, so adjacent blocks compute identical edge values."""
    result = values.copy()
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for axis in (0, 1):
            for edge, inner in ((0, 1), (-1, -2)):
                outer_line = np.take(result, edge, axis=axis)
                inner_line = np.take(result, inner, axis=axis)
                mean = np.nanmean(np.stack([outer_line, inner_line]), axis=0)
                index = [slice(None)] * result.ndim
                index[axis] = edge
                result[tuple(index)] = mean
    return result


def grid_size(dimensions, spacing, limit):
    return tuple(max(2, min(limit, round(size / max(spacing, 1e-9)))) for size in dimensions)


def grid_mesh(elevations: np.ndarray, bounds, origin, *, normals=False, context: np.ndarray | None = None):
    """Cell-centred samples, extended to the tile edges, as an indexed quad mesh.

    Quads touching a missing sample are omitted, so gaps stay visible instead of
    being filled with invented heights. ``context`` holds the samples with MARGIN extra cells on each side
    from the same lattice; edge vertices then average the cells on both sides of the block edge.
    """
    west, south, east, north = bounds
    height, width = elevations.shape
    if context is None:
        samples = np.pad(elevations, 1, mode="edge")
    else:
        ring = context[MARGIN - 1:context.shape[0] - MARGIN + 1, MARGIN - 1:context.shape[1] - MARGIN + 1]
        samples = edge_average(ring)
    u = np.clip((np.arange(width + 2) - 0.5) / width, 0.0, 1.0)
    v = np.clip((np.arange(height + 2) - 0.5) / height, 0.0, 1.0)
    uu, vv = np.meshgrid(u, v)
    finite = np.isfinite(samples)
    vertices = np.empty((height + 2, width + 2, 3), dtype=np.float64)
    vertices[..., 0] = west + uu * (east - west) - origin[0]
    vertices[..., 1] = north - vv * (north - south) - origin[1]
    vertices[..., 2] = np.where(finite, samples, 0.0)
    uv = np.stack([uu, 1 - vv], axis=-1)
    stride = width + 2
    index = np.arange((height + 2) * stride).reshape(height + 2, stride)
    corners = (index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:])
    valid = finite[:-1, :-1] & finite[1:, :-1] & finite[1:, 1:] & finite[:-1, 1:]
    faces = np.stack([corner[valid] for corner in corners], axis=-1)
    if not len(faces):
        empty = np.empty((0, 3), np.float32), np.empty((0, 4), np.int32), np.empty((0, 2), np.float32)
        return (*empty, np.empty((0, 3), np.float32)) if normals else empty
    # Drop vertices that only border missing samples.
    used, remap = np.unique(faces, return_inverse=True)
    faces = remap.reshape(faces.shape).astype(np.int32)
    result = (vertices.reshape(-1, 3)[used].astype(np.float32), faces, uv.reshape(-1, 2)[used].astype(np.float32))
    if not normals:
        return result
    vertex_normals = grid_normals(vertices, finite)
    if context is not None:
        # Normals from central differences on the lattice, averaged across block edges like the heights.
        dx, dy = (east - west) / width, (north - south) / height
        with np.errstate(invalid="ignore"):
            dz_dy, dz_dx = np.gradient(context.astype(np.float64), -dy, dx)
        cell = np.stack([-dz_dx, -dz_dy, np.ones_like(dz_dx)], axis=-1)
        cell = cell[MARGIN - 1:cell.shape[0] - MARGIN + 1, MARGIN - 1:cell.shape[1] - MARGIN + 1]
        averaged = edge_average(cell)
        good = np.isfinite(averaged).all(axis=-1)
        averaged[good] /= np.linalg.norm(averaged[good], axis=-1, keepdims=True)
        vertex_normals[good] = averaged[good].astype(np.float32)
    return (*result, vertex_normals.reshape(-1, 3)[used])


def grid_normals(vertices: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """Smooth vertex normals from central differences on the (non-uniform) vertex grid."""
    heights = np.where(finite, vertices[..., 2], np.nan)
    xs, ys = vertices[0, :, 0], vertices[:, 0, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        dz_dy, dz_dx = np.gradient(heights, ys, xs)
    result = np.stack([-dz_dx, -dz_dy, np.ones_like(heights)], axis=-1)
    result[~np.isfinite(result).all(axis=-1)] = (0.0, 0.0, 1.0)
    result /= np.linalg.norm(result, axis=-1, keepdims=True)
    return result.astype(np.float32)


def terrain_tile(settings, directory, paths, bounds, sources, spacing, used, limits=(2048, 8192), cells=None):
    target_crs = settings["crs"]
    origin_x, origin_y, origin_z = settings["origin"]
    west, south, east, north = bounds
    dimensions = east - west, north - south
    sample_limit, pixel_limit = limits
    context = None
    if paths.get("elevation"):
        if cells:
            width, height = cells
        else:
            step = spacing["elevation"]
            width, height = grid_size(dimensions, min(step) if isinstance(step, tuple) else step, sample_limit)
        dx, dy = dimensions[0] / width, dimensions[1] / height
        transform = from_bounds(west - MARGIN * dx, south - MARGIN * dy, east + MARGIN * dx, north + MARGIN * dy,
                                width + 2 * MARGIN, height + 2 * MARGIN)
        context = np.full((height + 2 * MARGIN, width + 2 * MARGIN), np.nan, dtype=np.float32)
        inside = (slice(MARGIN, MARGIN + height), slice(MARGIN, MARGIN + width))
        for path in paths["elevation"]:
            with rasterio.open(path) as raster:
                band = warp_band(raster, 1, width + 2 * MARGIN, height + 2 * MARGIN, transform, target_crs)
                band = band * raster.scales[0] + raster.offsets[0]
                valid = np.isfinite(band)
                if valid[inside].any():
                    used.add(path)
                np.copyto(context, band, where=valid)
        context -= origin_z
        elevations = np.ascontiguousarray(context[inside])
    else:
        # A visual reference plane for imagery without an elevation source.
        elevations = np.zeros((2, 2), dtype=np.float32)
    if not np.isfinite(elevations).any():
        return None
    texture = None
    if paths.get("orthoimage"):
        texture_width, texture_height = grid_size(dimensions, spacing["orthoimage"], pixel_limit)
        texture_transform = from_bounds(west, south, east, north, texture_width, texture_height)
        rgba = np.zeros((texture_height, texture_width, 4), dtype=np.uint8)
        for path in paths["orthoimage"]:
            with rasterio.open(path) as raster:
                bands = [1, 2, 3] if raster.count >= 3 else [1, 1, 1]
                pixels = np.stack([warp_band(raster, band, texture_width, texture_height, texture_transform,
                                             target_crs) for band in bands], axis=-1)
                valid = np.isfinite(pixels).all(axis=-1)
                if not valid.any():
                    continue
                used.add(path)
                if raster.dtypes[0] != "uint8":
                    lower, upper = np.percentile(pixels[valid], [2, 98])
                    if upper > lower:
                        pixels = (pixels - lower) * (255.0 / (upper - lower))
                rgba[valid, :3] = np.clip(pixels[valid], 0, 255).astype(np.uint8)
                rgba[valid, 3] = 255
                del pixels
        if rgba[:, :, 3].any():
            texture = directory / "orthophoto.png"
            Image.fromarray(rgba).save(texture, compress_level=3)
        elif "elevation" not in paths:
            return None
    vertices, faces, uv, normals = grid_mesh(elevations, bounds, (origin_x, origin_y), normals=True,
                                             context=context)
    if not len(faces):
        return None
    np.save(directory / "elevation.npy", elevations)
    np.savez(directory / "terrain.npz", vertices=vertices, faces=faces, uv=uv, normals=normals)
    local = [west - origin_x, south - origin_y, east - origin_x, north - origin_y]
    spacing_m = [(east - west) / elevations.shape[1], (north - south) / elevations.shape[0]]
    grid = {"bounds": local, "elevation": f"{directory.name}/elevation.npy",
            "mesh": f"{directory.name}/terrain.npz", "has_elevation": "elevation" in paths,
            "spacing": spacing_m if "elevation" in paths else None,
            "texture": f"{directory.name}/orthophoto.png" if texture else None}
    return {"mesh": str(directory / "terrain.npz"), "texture": str(texture) if texture else None,
            "texture_bounds": local, "sources": sources, "spacing": grid["spacing"],
            "elevation_source": "Elevation raster" if grid["has_elevation"] else "Reference plane"}, grid


def read_grid(directory: Path) -> dict:
    """Read a terrain grid and attach its elevation arrays."""
    grid = json.loads((directory / "grid.json").read_text(encoding="utf-8"))
    tiles = grid["tiles"] if "tiles" in grid else [grid]
    for tile in tiles:
        if "elevation" in tile:
            tile["array"] = np.load(directory / tile["elevation"], allow_pickle=False)
        elif "elevations" in tile:
            # Version 1 grids stored nested JSON lists.
            tile["array"] = np.array([[np.nan if value is None else value for value in row]
                                      for row in tile.pop("elevations")], dtype=np.float32)
    return {"tiles": tiles, "directory": str(directory), "materials": grid.get("materials")}


def load_grid(project: Project) -> dict | None:
    terrain = project.state("terrain")
    if terrain:
        return read_grid(project.file(terrain["path"]))
    return None


def elevation_at(x: float, y: float, grid: dict | None) -> float | None:
    """Bilinear elevation at a project-local point, or None outside measured samples."""
    if grid and "tiles" in grid:
        for tile in grid["tiles"]:
            height = elevation_at(x, y, tile)
            if height is not None:
                return height
        return None
    if not grid or not grid["has_elevation"]:
        return None
    west, south, east, north = grid["bounds"]
    if not west <= x <= east or not south <= y <= north:
        return None
    samples = grid["array"]
    height, width = samples.shape
    if grid.get("sampling") == "vertex":
        # Generated terrain stores one height per mesh vertex, with vertices on the tile edges.
        col, row = (x - west) / (east - west) * (width - 1), (north - y) / (north - south) * (height - 1)
    else:
        col = min(width - 1.0, max(0.0, (x - west) / (east - west) * width - 0.5))
        row = min(height - 1.0, max(0.0, (north - y) / (north - south) * height - 0.5))
    c0, r0 = int(col), int(row)
    c1, r1 = min(c0 + 1, width - 1), min(r0 + 1, height - 1)
    fc, fr = col - c0, row - r0
    window = samples[[r0, r0, r1, r1], [c0, c1, c0, c1]]
    weights = np.array([(1 - fc) * (1 - fr), fc * (1 - fr), (1 - fc) * fr, fc * fr])
    finite = np.isfinite(window) & (weights > 0)
    if not finite.any():
        return None
    return float((window[finite] * weights[finite]).sum() / weights[finite].sum())


def elevations_at(points, grid: dict | None) -> list[float]:
    values = [elevation_at(x, y, grid) for x, y in points]
    return [value for value in values if value is not None]


def heights_at(xs, ys, grid: dict | None) -> np.ndarray:
    """elevation_at() for arrays of project-local coordinates: NaN outside measured samples."""
    xs, ys = np.broadcast_arrays(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
    shape = xs.shape
    xs, ys = xs.ravel(), ys.ravel()
    result = np.full(len(xs), np.nan)
    for tile in (grid or {}).get("tiles", []):
        if not tile["has_elevation"]:
            continue
        west, south, east, north = tile["bounds"]
        chosen = np.flatnonzero(np.isnan(result) & (xs >= west) & (xs <= east) & (ys >= south) & (ys <= north))
        if not len(chosen):
            continue
        samples = tile["array"]
        height, width = samples.shape
        u, v = (xs[chosen] - west) / (east - west), (north - ys[chosen]) / (north - south)
        if tile.get("sampling") == "vertex":
            col, row = u * (width - 1), v * (height - 1)
        else:
            col, row = np.clip(u * width - 0.5, 0, width - 1), np.clip(v * height - 0.5, 0, height - 1)
        c0, r0 = col.astype(np.intp), row.astype(np.intp)
        c1, r1 = np.minimum(c0 + 1, width - 1), np.minimum(r0 + 1, height - 1)
        fc, fr = col - c0, row - r0
        total, weights = np.zeros(len(chosen)), np.zeros(len(chosen))
        for r, c, weight in ((r0, c0, (1 - fc) * (1 - fr)), (r0, c1, fc * (1 - fr)),
                             (r1, c0, (1 - fc) * fr), (r1, c1, fc * fr)):
            values = samples[r, c].astype(np.float64)
            good = np.isfinite(values)
            total[good] += values[good] * weight[good]
            weights[good] += weight[good]
        found = weights > 0
        result[chosen[found]] = total[found] / weights[found]
    return result.reshape(shape)


def game_grid(project: Project) -> dict | None:
    """The generated terrain, or None while the terrain tool has not produced one."""
    terrain = project.state("game_terrain")
    return read_grid(project.file(terrain["path"])) if terrain else None
