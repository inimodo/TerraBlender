"""Interactive project views with a shared metric camera model."""

from __future__ import annotations

import json
import math
import logging
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QCursor, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from . import ground_materials
from .gl_view import MeshRenderer, triangle_buffer
from .ground_layouts import MATERIALS
from .heights import MISMATCH_WARNING_M
from .street_imagery import merge_catalogues, photo_positions
from .game_terrain import game_scale
from .generation import off_ground
from .map_data import load_map, map_key
from .map_view import map_layers
from .placement import load_instances
from .terrain import elevation_at, grid_mesh, read_grid
from .preview_cache import PreviewCache
from .geo import Region, WGS84
from pyproj import Transformer


VIEW_COLORS = {
    "sky_top": "#1b2430", "sky_bottom": "#10151c", "grid": "#222d3a", "grid_major": "#2d3b4c",
    "text": "#c5d0db", "accent": "#e8a54b", "photo": "#5ec8e5",
    "area": "#f3c96b",
}
STATUS_COLORS = {
    "Pending": "#e06e69",
    "Queued": "#d79d49",
    "Processing": "#6aa8e8",
    "Generated": "#69c694",
    "Failed": "#f2a15d",
    "Source changed": "#cbb565",
    "Cancelled": "#9ba7ba",
    "Preview unavailable": "#f2a15d",
}


def building_status(row: dict) -> str:
    match row["job_state"]:
        case "queued":
            return "Queued"
        case "running" | "publishing":
            return "Processing"
        case "failed" | "interrupted":
            return "Failed"
        case "cancelled":
            return "Cancelled"
    if row["active_version"]:
        return "Generated" if row["asset_source"] == row["source_id"] else "Source changed"
    return "Pending"


FLY_SPEED_RANGE = 0.5, 5000.0      # metres per second
FLY_SPEED_STEP = 1.25               # one mouse wheel notch


@dataclass
class DisplayMesh:
    building_id: str | None
    vertices: np.ndarray
    faces: list
    colors: list
    shade: np.ndarray
    triangles: np.ndarray
    kind = "flat"

    @classmethod
    def create(cls, identity: str | None, data: dict, colors: list):
        xyz = np.asarray(data["vertices"], dtype=np.float64)
        faces = data["faces"]
        triangles = xyz[np.asarray([face[:3] for face in faces], dtype=np.intp)]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        inclination = normals @ np.array([-0.35, -0.45, 0.82]) / np.where(lengths > 0, lengths, 1)
        shade = np.clip(0.74 + 0.30 * inclination, 0.5, 1.0)
        return cls(identity, xyz, faces, colors, shade, triangle_buffer(xyz, faces, colors, shade))


class BuildingBatch:
    """Every source building in one triangle array; owners index the scene's building list."""

    kind = "batch"
    building_id = None
    colors = ()

    def __init__(self, ids, triangles, owners):
        self.ids = list(ids)
        self.index = {identity: position for position, identity in enumerate(self.ids)}
        self.triangles = np.ascontiguousarray(triangles, dtype=np.float32)
        self.owners = np.ascontiguousarray(owners, dtype=np.uint32)
        self.vertices = self.triangles.reshape(-1, 3)
        normals = np.cross(self.triangles[:, 1] - self.triangles[:, 0], self.triangles[:, 2] - self.triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        inclination = normals @ np.array([-0.35, -0.45, 0.82], np.float32) / np.where(lengths > 0, lengths, 1)
        self.shade = np.clip(0.74 + 0.30 * inclination, 0.5, 1.0).astype(np.float32)
        self.centres = self.triangles.mean(axis=1)

    @classmethod
    def create(cls, ids, triangles, owners):
        return cls(ids, triangles, owners)

    def state_colors(self, statuses, selected, status_colors) -> np.ndarray:
        """RGBA per building: status colour, alpha 255 when selected."""
        palette = {name: tuple(bytes.fromhex(color[1:])) for name, color in status_colors.items()}
        pending = palette["Pending"]
        rgba = np.empty((len(self.ids), 4), np.uint8)
        rgba[:, :3] = [palette.get(statuses.get(identity), pending) for identity in self.ids]
        rgba[:, 3] = 0
        chosen = [self.index[identity] for identity in selected if identity in self.index]
        if chosen:
            rgba[chosen, 3] = 255
        return rgba


@dataclass
class TexturedMesh:
    """Faces of one building that carry a photographed façade texture."""

    building_id: str | None
    vertices: np.ndarray
    buffer: np.ndarray          # triangle corners: position, base colour, uv
    texture: np.ndarray
    fallback: DisplayMesh
    kind = "textured"
    colors = ()

    @classmethod
    def create(cls, identity, vertices, faces, colors, corner_uv, texture_path):
        with Image.open(texture_path) as picture:
            texture = np.asarray(picture.convert("RGBA"))
        flat = DisplayMesh.create(identity, {"vertices": vertices, "faces": faces}, colors)
        rows = []
        for index, (face, uv) in enumerate(zip(faces, corner_uv)):
            palette = np.frombuffer(bytes.fromhex(colors[index][1:]), dtype=np.uint8) / 255 * flat.shade[index]
            for corner in range(1, len(face) - 1):
                for k in (0, corner, corner + 1):
                    rows.append((*vertices[face[k]], *palette, *uv[k]))
        buffer = np.asarray(rows, dtype=np.float32).reshape(-1, 3, 8)
        # Software fallback: each face takes the mean colour of its covered texels.
        height, width = texture.shape[:2]
        fallback_colors = []
        for index, uv in enumerate(corner_uv):
            uv = np.asarray(uv)
            x0, x1 = (np.clip([uv[:, 0].min(), uv[:, 0].max()], 0, 1) * (width - 1)).astype(int)
            y0, y1 = (np.clip([1 - uv[:, 1].max(), 1 - uv[:, 1].min()], 0, 1) * (height - 1)).astype(int)
            patch = texture[y0:y1 + 1:4, x0:x1 + 1:4].reshape(-1, 4)
            covered = patch[patch[:, 3] > 127, :3]
            fallback_colors.append("#%02x%02x%02x" % tuple(covered.mean(axis=0).astype(int)) if len(covered)
                                   else colors[index])
        fallback = DisplayMesh.create(identity, {"vertices": vertices, "faces": faces}, fallback_colors)
        return cls(identity, np.asarray(vertices, dtype=np.float64), buffer.reshape(-1, 8), texture, fallback)

    @property
    def faces(self):
        return self.fallback.faces

    @property
    def shade(self):
        return self.fallback.shade


def preview_meshes(identity, entry, directory):
    """Display meshes for one Blender preview entry, split by façade texture."""
    textures = entry.get("textures")
    if not textures:
        return [DisplayMesh.create(identity, entry, entry["colors"])]
    meshes = []
    plain = [index for index, name in enumerate(textures) if not name]
    if plain:
        meshes.append(DisplayMesh.create(identity, {"vertices": entry["vertices"],
                                                    "faces": [entry["faces"][i] for i in plain]},
                                         [entry["colors"][i] for i in plain]))
    for name in sorted({name for name in textures if name}):
        chosen = [index for index, value in enumerate(textures) if value == name]
        path = directory / "textures" / name
        if not path.is_file():
            meshes.append(DisplayMesh.create(identity, {"vertices": entry["vertices"],
                                                        "faces": [entry["faces"][i] for i in chosen]},
                                             [entry["colors"][i] for i in chosen]))
            continue
        meshes.append(TexturedMesh.create(identity, np.asarray(entry["vertices"], dtype=np.float64),
                                          [entry["faces"][i] for i in chosen], [entry["colors"][i] for i in chosen],
                                          [entry["face_uv"][i] for i in chosen], path))
    return meshes


def vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    accumulated = np.zeros_like(vertices, dtype=np.float64)
    for axis in range(3):
        for corner in range(3):
            accumulated[:, axis] += np.bincount(triangles[:, corner], normals[:, axis], minlength=len(vertices))
    lengths = np.linalg.norm(accumulated, axis=1, keepdims=True)
    accumulated /= np.where(lengths > 0, lengths, 1)
    accumulated[lengths[:, 0] == 0] = (0, 0, 1)
    return accumulated.astype(np.float32)


@dataclass
class GroundMaterials:
    """The ground materials of a generated terrain, shared by its chunks."""
    keys: list
    tiles: list                 # metres per repetition
    natural: list
    colors: np.ndarray          # (materials, size, size, 4): colour and height
    reliefs: np.ndarray         # normal and roughness

    SIZE = 512

    @classmethod
    def load(cls, root, records: dict):
        keys, colors, reliefs = [], [], []
        for key, record in records.items():
            folder = root / record["path"]
            images = []
            for name in ground_materials.FILES[:2]:
                with Image.open(folder / name) as image:
                    images.append(cv2.resize(np.asarray(image), (cls.SIZE, cls.SIZE), interpolation=cv2.INTER_AREA))
            keys.append(key)
            colors.append(images[0])
            reliefs.append(images[1])
        return cls(keys, [float(records[key]["tile_m"]) for key in keys], [MATERIALS[key].natural for key in keys],
                   np.stack(colors), np.stack(reliefs))


@dataclass
class TerrainMesh:
    """An indexed terrain grid shared with Blender, drawn with smooth hillshading."""

    vertices: np.ndarray
    indices: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    texture: np.ndarray | None
    height_range: tuple
    fallback: DisplayMesh
    plain: DisplayMesh | None = None    # the painter fallback without imagery
    parts: np.ndarray | None = None     # per vertex: ground, kerb, rail, sleeper or marking
    layers: dict | None = None          # masks and tint of a layered ground
    materials: GroundMaterials | None = None
    building_id = None
    kind = "terrain"
    colors = ()

    @classmethod
    def create(cls, vertices, faces, uv, texture_path=None, coarse=None, normals=None, height_range=None,
               more_triangles=None, parts=None):
        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        if faces.shape[1] == 4:
            triangles = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        else:
            triangles = faces
        owners = None
        if parts is not None:
            owners = np.zeros(len(vertices), np.float32)
            owners[faces.ravel()] = np.repeat(parts[:len(faces)], faces.shape[1])
            if len(more_triangles):
                owners[more_triangles.ravel()] = np.repeat(parts[len(faces):], 3)
                triangles = np.concatenate([triangles, np.asarray(more_triangles, np.int64)])
        texture = None
        if texture_path and texture_path.is_file():
            with Image.open(texture_path) as picture:
                texture = np.asarray(picture.convert("RGBA"))
        heights = vertices[:, 2]
        if height_range is not None:
            low, high = height_range
        else:
            low, high = (float(np.percentile(heights, 1)), float(np.percentile(heights, 99))) if len(heights) else (0, 1)
        normals = vertex_normals(vertices, triangles) if normals is None else np.asarray(normals, np.float32)
        uv = np.asarray(uv, dtype=np.float32)
        if coarse is None:
            fallback = cls.software_mesh(vertices, faces, uv, normals, texture, (low, high))
        else:
            c_vertices, c_faces, c_uv, c_normals = coarse
            fallback = cls.software_mesh(c_vertices, c_faces, c_uv, c_normals, texture, (low, high))
        plain = None
        if texture is not None and coarse is not None:
            plain = cls.software_mesh(c_vertices, c_faces, c_uv, c_normals, None, (low, high))
        return cls(vertices, triangles.astype(np.uint32), normals, uv, texture, (low, high), fallback, plain, owners)

    @staticmethod
    def software_mesh(vertices, faces, uv, normals, texture, height_range):
        """Colored faces of a coarse grid for the Qt painter fallback."""
        chosen = np.asarray(faces, dtype=np.int64)
        centers = vertices[chosen].mean(axis=1)
        light = np.clip(normals[chosen].mean(axis=1) @ np.array([-0.5, 0.5, 0.7071]), 0, 1)
        if texture is not None:
            height, width = texture.shape[:2]
            middle = uv[chosen].mean(axis=1)
            x = np.clip((middle[:, 0] * width).astype(int), 0, width - 1)
            y = np.clip(((1 - middle[:, 1]) * height).astype(int), 0, height - 1)
            rgb = texture[y, x, :3].astype(float)
            shade = 0.62 + 0.48 * light
        else:
            t = np.clip((centers[:, 2] - height_range[0]) / max(height_range[1] - height_range[0], 0.01), 0, 1)
            rgb = 255 * np.where(t[:, None] < 0.5,
                                 np.array([0.34, 0.43, 0.33]) + (np.array([0.63, 0.62, 0.47]) - np.array([0.34, 0.43, 0.33])) * (t[:, None] * 2),
                                 np.array([0.63, 0.62, 0.47]) + (np.array([0.86, 0.84, 0.78]) - np.array([0.63, 0.62, 0.47])) * (t[:, None] * 2 - 1))
            shade = 0.30 + 0.85 * light
        rgb = np.clip(rgb * shade[:, None], 0, 255).astype(int)
        colors = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb]
        mesh = DisplayMesh(None, vertices.astype(np.float64), chosen.tolist(), colors, np.ones(len(chosen)), np.empty((0, 3, 6), "f4"))
        return mesh


@dataclass
class SceneSnapshot:
    buildings: list[dict]
    source: list
    output: list
    warnings: list[str]
    bounds: tuple | None
    terrain_info: dict | None = None
    height_mismatch: dict | None = None
    photos: list | None = None
    photo_positions: np.ndarray | None = None
    area: np.ndarray | None = None
    game_terrain: dict | None = None    # the generated terrain's record and report
    placement: dict | None = None       # the published asset placement
    map_summary: str = ""
    scale: float = 1.0                  # X of the 1:X game scale
    terrain_tiles: list = field(default_factory=list)   # extents of the source elevation
    off_ground: dict | None = None      # generated buildings that do not stand on the current elevation


def area_outline(bounds, settings, grid, per_edge=48) -> np.ndarray | None:
    """The project area's WGS 84 rectangle as a closed local polyline draped on the terrain (z NaN off it)."""
    if not bounds or not settings.get("crs") or not settings.get("origin"):
        return None
    region = Region(*bounds)
    to_local = Transformer.from_crs(WGS84, settings["crs"], always_xy=True)
    origin_x, origin_y, _ = settings["origin"]
    loops = []
    for part in region.parts():
        t = np.linspace(0, 1, per_edge, endpoint=False)
        lon = np.concatenate([part.west + t * (part.east - part.west), np.full(per_edge, part.east),
                              part.east - t * (part.east - part.west), np.full(per_edge, part.west)])
        lat = np.concatenate([np.full(per_edge, part.south), part.south + t * (part.north - part.south),
                              np.full(per_edge, part.north), part.north - t * (part.north - part.south)])
        lon, lat = np.append(lon, lon[0]), np.append(lat, lat[0])
        x, y = to_local.transform(lon, lat)
        x, y = np.asarray(x) - origin_x, np.asarray(y) - origin_y
        z = np.array([np.nan if (height := elevation_at(px, py, grid)) is None else height
                      for px, py in zip(x, y)])
        loops.append(np.column_stack([x, y, z]))
        loops.append(np.full((1, 3), np.nan))  # Break between date-line parts.
    return np.concatenate(loops)[:-1]



def read_layers(directory, layers: dict, pixels: int) -> dict:
    masks = []
    for name in layers["masks"]:
        with Image.open(directory / name) as image:
            mask = np.asarray(image)
        if max(mask.shape[:2]) > pixels:
            factor = pixels / max(mask.shape[:2])
            mask = cv2.resize(mask, (max(1, round(mask.shape[1] * factor)), max(1, round(mask.shape[0] * factor))), interpolation=cv2.INTER_AREA)
        masks.append(mask)
    with Image.open(directory / layers["tint"]) as image:
        tint = np.asarray(image.convert("RGBA"))
    return {"keys": layers["keys"], "masks": masks, "tint": tint}


def load_terrain_meshes(directory, grid) -> list[TerrainMesh]:
    meshes = []
    tiles = grid.get("tiles", [grid])
    # One colour ramp for all tiles, so neighbouring tiles do not show different shading.
    heights = np.concatenate([tile["array"][::4, ::4].ravel() for tile in tiles if tile.get("array") is not None
                              and tile.get("has_elevation", True)] or [np.zeros(1)])
    heights = heights[np.isfinite(heights)]
    height_range = (float(np.percentile(heights, 1)), float(np.percentile(heights, 99))) if len(heights) else None
    if all("mesh" in tile for tile in tiles):
        # Generated ground: its masks share a memory budget, so that large terrains stay light.
        materials, root = None, directory.parents[2] if len(directory.parents) > 2 else directory
        pixels = int(np.clip(np.sqrt(300e6 / (8 * len(tiles))), 128, 1024))
        if grid.get("materials"):
            try:
                materials = GroundMaterials.load(root, grid["materials"])
            except OSError as error:
                logging.warning("Ground materials unavailable, showing the baked texture: %s", error)
        for tile in tiles:
            samples = tile["array"]
            step = max(1, int(np.ceil(max(samples.shape) / 96)))
            coarse = grid_mesh(samples[::step, ::step], tile["bounds"], (0.0, 0.0), normals=True)
            with np.load(directory / tile["mesh"], allow_pickle=False) as arrays:
                # Generated chunks keep a small copy of their texture for the preview.
                image = tile.get("preview_texture") or tile.get("texture")
                texture = directory / image if image else None
                normals = arrays["normals"] if "normals" in arrays.files else None
                extra = (arrays["triangles"], arrays["parts"]) if "parts" in arrays.files else (None, None)
                mesh = TerrainMesh.create(arrays["vertices"], arrays["faces"], arrays["uv"], texture, coarse, normals, height_range, *extra)
            if materials and tile.get("layers"):
                mesh.layers = read_layers(directory, tile["layers"], pixels)
                mesh.materials = materials
            meshes.append(mesh)
        return meshes
    # Version 1 terrain stored Blender's preview as JSON.
    entries = json.loads((directory / "preview.json").read_text(encoding="utf-8"))
    for data, tile in zip(entries, tiles, strict=True):
        west, south, east, north = tile["bounds"]
        xyz = np.asarray(data["vertices"], dtype=np.float32)
        uv = np.stack([(xyz[:, 0] - west) / (east - west), (xyz[:, 1] - south) / (north - south)], axis=1)
        texture = directory / (tile.get("texture") or "orthophoto.png")
        meshes.append(TerrainMesh.create(xyz, data["faces"], uv, texture, height_range=height_range))
    return meshes


class SceneLoader:
    """Keep decoded meshes across status updates while the GUI stays responsive."""

    def __init__(self):
        self.cache = {}
        self.previews = PreviewCache()

    def close(self):
        self.previews.close()

    def terrain(self, directory, keep):
        """The grid of a terrain directory; its meshes are cached under (directory, "terrain")."""
        grid_key, key = (directory, "grid"), (directory, "terrain")
        keep.update((grid_key, key))
        if grid_key not in self.cache:
            self.cache[grid_key] = read_grid(directory)
        if key not in self.cache:
            self.cache[key] = load_terrain_meshes(directory, self.cache[grid_key])
        return self.cache[grid_key]

    def map(self, project, terrain, grid, keep, warnings, progress):
        """OpenStreetMap features as source layers, and a line of text about them."""
        key = map_key(project)
        if not key:
            return [], ""
        cache_key = "map", key, terrain
        keep.add(cache_key)
        try:
            if cache_key not in self.cache:
                if progress:
                    progress("Preparing map data")
                data = load_map(project)
                heights = [tile["array"] for tile in grid["tiles"] if tile["has_elevation"]] if grid else []
                floor = min((float(np.nanmin(values)) for values in heights), default=0.0)
                self.cache[cache_key] = map_layers(data, grid, floor), data.summary()
            return self.cache[cache_key]
        except Exception as error:
            logging.warning("Map data unavailable: %s", error)
            warnings.append(f"Map data unavailable. {error}")
            return [], ""

    def read(self, project, progress=None) -> SceneSnapshot:
        buildings = project.building_summaries()
        source, output, warnings = [], [], []
        keep = set()
        grid = None
        terrain_info = None
        terrain = project.state("terrain")
        directory = None
        if terrain:
            directory = project.file(terrain["path"])
            grid = self.terrain(directory, keep)
            source.extend(self.cache[directory, "terrain"])
            spacings = [tile["spacing"] for tile in grid["tiles"] if tile.get("spacing")]
            terrain_info = {
                "tiles": len(grid["tiles"]),
                "vertices": sum(len(mesh.vertices) for mesh in self.cache[directory, "terrain"]),
                "spacing": min(min(spacing) for spacing in spacings) if spacings else None,
            }
        # The output shows generated results only: the terrain tool's terrain, assets and placed objects.
        game_terrain = project.state("game_terrain")
        if game_terrain:
            generated = project.file(game_terrain["path"])
            try:
                self.terrain(generated, keep)
                output.extend(self.cache[generated, "terrain"])
            except (OSError, ValueError) as error:
                logging.warning("Generated terrain unavailable: %s", error)
                warnings.append(f"Generated terrain unavailable. {error}")
        for building in buildings:
            building["display_status"] = building_status(building)
        # All source buildings as one batch, built in parallel and cached in the project.
        batch_key = ("batch", tuple((row["id"], row["source_id"]) for row in buildings),
                     str(directory) if directory else None)
        keep.add(batch_key)
        if batch_key not in self.cache:
            triangles, owners, samples, problems = self.previews.load(project, buildings, directory, progress)
            mismatch = None
            if samples:
                samples.sort()
                median = samples[len(samples) // 2]
                if abs(median) >= MISMATCH_WARNING_M:
                    mismatch = {"median": median, "count": len(samples)}
            batch = BuildingBatch.create([row["id"] for row in buildings], triangles, owners) if len(owners) else None
            self.cache[batch_key] = batch, mismatch, problems
        batch, mismatch, problems = self.cache[batch_key]
        warnings.extend(problems[:5])
        if batch is not None:
            source.append(batch)
        for building in buildings:
            identity = building["id"]
            if not building["asset_path"]:
                continue
            asset = project.file(building["asset_path"])
            key = asset, "output"
            keep.add(key)
            try:
                if key not in self.cache:
                    entries = json.loads((asset / "preview.json").read_text(encoding="utf-8"))
                    if not entries:
                        raise ValueError("The Blender preview is empty.")
                    self.cache[key] = [part for mesh in entries for part in preview_meshes(identity, mesh, asset)]
                output.extend(self.cache[key])
            except Exception as error:  # One damaged building must not hide the others.
                logging.warning("Preview of building %s failed: %s", identity, error)
                building["display_status"] = "Preview unavailable"
                warnings.append(f"{building['name']} preview unavailable. {error}")
        ground_key = "ground", tuple(row["asset_path"] for row in buildings if row["asset_path"]), str(directory)
        keep.add(ground_key)
        if ground_key not in self.cache:
            self.cache[ground_key] = off_ground(project, grid)
        off = self.cache[ground_key]
        placement = project.state("placement")
        if placement and placement.get("path"):
            key = placement["path"], "placement"
            keep.add(key)
            try:
                if key not in self.cache:
                    self.cache[key] = load_instances(project, placement)
                output.extend(self.cache[key])
            except (OSError, ValueError, KeyError) as error:
                logging.warning("Placed assets unavailable: %s", error)
                warnings.append(f"Placed assets unavailable. {error}")
        photos, positions = None, None
        street = project.state("street_imagery")
        settings = project.settings()
        if street and street.get("catalogues"):
            photo_key = ("photos", tuple(street["catalogues"]), json.dumps([settings.get("crs"), settings.get("origin")]),
                         terrain["path"] if terrain else None)
            keep.add(photo_key)
            try:
                if photo_key not in self.cache:
                    pictures = merge_catalogues(project, street["catalogues"])
                    self.cache[photo_key] = pictures, photo_positions(pictures, settings, grid)
                photos, positions = self.cache[photo_key]
            except Exception as error:
                logging.warning("Street imagery unavailable: %s", error)
                warnings.append(f"Street imagery unavailable. {error}")
        layers, map_summary = self.map(project, terrain["path"] if terrain else None, grid, keep, warnings, progress)
        bounds = None
        # Roads and rivers reach far beyond the downloaded area, so the map frames the view only on its own.
        framing = [mesh for mesh in source + [mesh for mesh in output if mesh.kind == "terrain"] if len(mesh.vertices)] \
            or [mesh for mesh in layers if len(mesh.vertices)]
        source.extend(layers)
        if framing:
            minima = np.min([mesh.vertices.min(axis=0) for mesh in framing], axis=0)
            maxima = np.max([mesh.vertices.max(axis=0) for mesh in framing], axis=0)
            bounds = tuple(map(float, minima)), tuple(map(float, maxima))
        area_key = ("area", json.dumps([settings.get("region"), settings.get("crs"), settings.get("origin")]),
                    terrain["path"] if terrain else None)
        keep.add(area_key)
        try:
            if area_key not in self.cache:
                self.cache[area_key] = area_outline(settings.get("region"), settings, grid)
            area = self.cache[area_key]
        except Exception as error:
            logging.warning("Project area outline unavailable: %s", error)
            area = None
        self.cache = {key: value for key, value in self.cache.items() if key in keep}
        if area is not None and len(area):
            points = area[np.isfinite(area[:, :2]).all(axis=1)]
            floor = bounds[0][2] if bounds else (float(np.nanmin(points[:, 2])) if np.isfinite(points[:, 2]).any()
                                                 else 0.0)
            ceiling = bounds[1][2] if bounds else floor
            minima = np.minimum(points[:, :2].min(axis=0), bounds[0][:2]) if bounds else points[:, :2].min(axis=0)
            maxima = np.maximum(points[:, :2].max(axis=0), bounds[1][:2]) if bounds else points[:, :2].max(axis=0)
            bounds = (float(minima[0]), float(minima[1]), floor), (float(maxima[0]), float(maxima[1]), ceiling)
        return SceneSnapshot(buildings, source, output, warnings, bounds, terrain_info, mismatch,
                             photos, positions, area, game_terrain, placement, map_summary, game_scale(settings),
                             [{"bounds": tile["bounds"], "has_elevation": True} for tile in (grid or {}).get("tiles", [])
                              if tile["has_elevation"]], off)


@dataclass
class Camera:
    x: float = 0.0
    y: float = 0.0
    z: float = 120.0
    yaw: float = 0.0
    pitch: float = -math.pi / 2
    distance: float = 120.0

    def basis(self):
        sy, cy = math.sin(self.yaw), math.cos(self.yaw)
        sp, cp = math.sin(self.pitch), math.cos(self.pitch)
        forward = np.array([sy * cp, cy * cp, sp])
        right = np.array([cy, -sy, 0.0])
        return forward, right, np.cross(right, forward)

    def frame(self, bounds):
        (west, south, low), (east, north, high) = bounds
        span = max(east - west, north - south, high - low, 18)
        self.x, self.y = (west + east) / 2, (south + north) / 2
        self.z = high + span * 1.25
        self.distance = span * 1.25
        self.yaw, self.pitch = 0, -math.pi / 2


class Viewport(QWidget):
    picked = Signal(object, bool)
    photo_picked = Signal(object)
    camera_changed = Signal(object)
    fly_speed_changed = Signal(float)

    def __init__(self, *, source: bool, parent=None):
        super().__init__(parent)
        self.source = source
        self.camera = Camera()
        self.meshes = []
        self.statuses = {}
        self.selected = set()
        self.bounds = None
        self.hits = []
        self.flying = False
        self.fly_speed = None       # metres per second once chosen with the wheel; until then from the view distance
        self.last_step = 0.0
        self.keys = set()
        self.pan_at = None
        self.renderer = None
        self.software_only = False
        self.layers = {"terrain": True, "imagery": True, "buildings": True, "photos": True, "area": True,
                       "assets": True, "map_roads": True, "map_areas": True, "map_objects": True}
        self.scale = 1.0            # X of the 1:X game scale, shown in the output view
        self.state_version = 0
        self.area = None
        self.photos, self.photo_xyz = [], np.zeros((0, 4))
        self.photo_hits = []
        self.setMinimumSize(260, 200)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("Source 3D view" if source else "Blender 3D preview")
        self.flight_timer = QTimer(self)
        self.flight_timer.setInterval(16)
        self.flight_timer.timeout.connect(self.advance)

    def set_scene(self, meshes, statuses, bounds):
        self.meshes, self.statuses, self.bounds = meshes, statuses, bounds
        self.state_version += 1
        self.update()

    def set_photos(self, photos, positions):
        self.photos = list(photos or [])
        self.photo_xyz = positions if positions is not None else np.zeros((0, 4))
        self.update()

    def set_area(self, points):
        self.area = points
        self.update()

    def set_layer(self, layer, visible):
        self.layers[layer] = visible
        self.update()

    def visible_meshes(self):
        def layer(mesh):
            return {"terrain": "terrain", "instances": "assets"}.get(mesh.kind) or getattr(mesh, "layer", "buildings")
        return [mesh for mesh in self.meshes if self.layers[layer(mesh)]]

    def set_scale(self, scale):
        self.scale = scale
        self.update()

    @property
    def renderer_name(self):
        if self.software_only:
            return "Qt software renderer"
        return f"OpenGL · {self.renderer.device}" if self.renderer else "OpenGL"

    def set_selection(self, selected):
        self.selected = set(selected)
        self.state_version += 1
        self.update()

    def set_camera(self, camera):
        self.camera = replace(camera)
        self.update()

    def frame(self, bounds):
        if bounds:
            self.camera.frame(bounds)
            self.changed()

    def projection(self, vertices):
        forward, right, up = self.camera.basis()
        relative = vertices - (self.camera.x, self.camera.y, self.camera.z)
        depth = relative @ forward
        focal = min(self.width(), self.height()) * 0.94
        scale = focal / np.where(depth > 0.1, depth, 0.1)
        return self.width() / 2 + (relative @ right) * scale, self.height() / 2 - (relative @ up) * scale, depth

    def draw_grid(self, painter):
        spacing = 10 ** math.floor(math.log10(max(3.0, self.camera.distance / 5)))
        x = round(self.camera.x / spacing) * spacing
        y = round(self.camera.y / spacing) * spacing
        z = self.bounds[0][2] - 0.04 if self.bounds else 0
        radius = spacing * 18
        lines = []
        for offset in range(-18, 19):
            lines.extend([(x + offset * spacing, y - radius, z), (x + offset * spacing, y + radius, z),
                          (x - radius, y + offset * spacing, z), (x + radius, y + offset * spacing, z)])
        xs, ys, depths = self.projection(np.array(lines))
        minor, major = QPen(QColor(VIEW_COLORS["grid"]), 1), QPen(QColor(VIEW_COLORS["grid_major"]), 1)
        for i in range(0, len(lines), 2):
            if depths[i] > 0.1 and depths[i + 1] > 0.1:
                painter.setPen(major if (i // 4 - 18) % 5 == 0 else minor)
                painter.drawLine(QPointF(xs[i], ys[i]), QPointF(xs[i + 1], ys[i + 1]))
        return spacing

    def paintEvent(self, event):
        painter = QPainter(self)
        gradient = QLinearGradient(0, 0, 0, self.height())
        gradient.setColorAt(0, QColor(VIEW_COLORS["sky_top"]))
        gradient.setColorAt(1, QColor(VIEW_COLORS["sky_bottom"]))
        painter.fillRect(self.rect(), gradient)
        spacing = self.draw_grid(painter)
        meshes = self.visible_meshes()
        if meshes and not self.software_only:
            try:
                if self.renderer is None:
                    self.renderer = MeshRenderer()
                ratio = self.devicePixelRatioF()
                width, height = max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio))
                image = self.renderer.render(meshes, self.camera, width, height,
                                             self.statuses, self.selected, STATUS_COLORS,
                                             state_version=self.state_version, imagery=self.layers["imagery"])
                image.setDevicePixelRatio(ratio)
                painter.drawImage(0, 0, image)
            except Exception:
                logging.exception("OpenGL preview unavailable; switching to software rendering")
                self.renderer = None
                self.software_only = True
        if self.software_only or not meshes:
            self.paint_software(painter, meshes)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.meshes:
            painter.setPen(QColor(VIEW_COLORS["text"]))
            message = self.empty_message()
            painter.drawText(self.rect().adjusted(20, 20, -20, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, message)
        self.paint_area(painter)
        self.paint_photos(painter)
        self.paint_overlay(painter, spacing)

    def empty_message(self):
        return ("Import buildings or elevation data, or choose an area" if self.source
                else "Nothing generated yet.\nCreate the terrain, generate buildings or place assets.")

    def controls_text(self):
        speed = self.flight_speed()
        return (f"Speed {speed:,.{0 if speed >= 10 else 1}f} m/s (scroll) · W A S D move · Q / E height · "
                "Shift faster · Esc release" if self.flying
                else "Left-click select · Middle-drag pan · Scroll zoom · Right-click fly")

    def paint_area(self, painter):
        """The saved project area, draped on the terrain, as a dashed outline."""
        if not self.source or not self.layers["area"] or self.area is None or not len(self.area):
            return
        points = self.area.copy()
        floor = self.bounds[0][2] if self.bounds else 0.0
        gap = ~np.isfinite(points[:, 0])
        points[:, 2] = np.where(np.isfinite(points[:, 2]), points[:, 2], floor) + 0.8
        xs, ys, depths = self.projection(np.nan_to_num(points))
        paths, current = [], []
        for index in range(len(points)):
            if gap[index] or depths[index] <= 0.5:
                if len(current) > 1:
                    paths.append(current)
                current = []
                continue
            current.append(QPointF(xs[index], ys[index]))
        if len(current) > 1:
            paths.append(current)
        if not paths:
            return
        halo = QPen(QColor(12, 17, 24, 170), 4.5)
        line = QPen(QColor(VIEW_COLORS["area"]), 2.0, Qt.PenStyle.DashLine)
        line.setDashPattern([6, 4])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for pen in (halo, line):
            painter.setPen(pen)
            for path in paths:
                painter.drawPolyline(QPolygonF(path))
        # Label at the outline's highest point on screen.
        top = min((point for path in paths for point in path), key=lambda point: point.y())
        text = "Project area"
        width = painter.fontMetrics().horizontalAdvance(text) + 12
        box = QRectF(top.x() - width / 2, top.y() - 24, width, 18)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(12, 17, 24, 190))
        painter.drawRoundedRect(box, 4, 4)
        painter.setPen(QColor(VIEW_COLORS["area"]))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def paint_photos(self, painter):
        """Camera positions as reported by contributors; heading wedges only where a heading exists."""
        self.photo_hits = []
        if not self.source or not self.layers["photos"] or not len(self.photo_xyz):
            return
        positions = self.photo_xyz[:, :3].copy()
        floor = self.bounds[0][2] if self.bounds else 0.0
        positions[:, 2] = np.where(np.isfinite(positions[:, 2]), positions[:, 2], floor) + 1.6
        xs, ys, depths = self.projection(positions)
        visible = (depths > 0.5) & (xs > -10) & (xs < self.width() + 10) & (ys > -10) & (ys < self.height() + 10)
        if not visible.any():
            return
        headings = self.photo_xyz[:, 3]
        tips = positions + np.stack([np.sin(headings), np.cos(headings), np.zeros(len(headings))], axis=1) * 4.0
        tip_x, tip_y, _ = self.projection(np.nan_to_num(tips))
        radius = 4.5 if visible.sum() < 400 else 3.0
        accent, outline = QColor(VIEW_COLORS["photo"]), QColor(12, 17, 24, 220)
        for index in np.flatnonzero(visible)[np.argsort(-depths[visible])]:
            center = QPointF(xs[index], ys[index])
            screen = np.array([tip_x[index] - xs[index], tip_y[index] - ys[index]])
            if np.isfinite(headings[index]) and np.linalg.norm(screen) > 1e-3:
                angle = math.atan2(screen[1], screen[0])
                wedge = QPolygonF([center] + [QPointF(center.x() + 13 * math.cos(angle + offset),
                                                      center.y() + 13 * math.sin(angle + offset))
                                              for offset in (-0.45, 0, 0.45)])
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 110))
                painter.drawPolygon(wedge)
            painter.setPen(QPen(outline, 1.2))
            painter.setBrush(accent)
            painter.drawEllipse(center, radius, radius)
            self.photo_hits.append((center, index))

    def photo_at(self, position):
        best = None
        for center, index in self.photo_hits:
            distance = math.hypot(center.x() - position.x(), center.y() - position.y())
            if distance <= 7 and (best is None or distance <= best[0]):
                best = distance, index
        return self.photos[best[1]] if best else None

    def grid_text(self, spacing):
        if self.source or self.scale == 1:
            return f"{spacing:g} m grid"
        return f"Scale 1:{self.scale:g} · grid {spacing:g} m = {spacing / self.scale:.4g} m in game"

    def paint_overlay(self, painter, spacing):
        font = painter.font()
        font.setPointSizeF(max(7.5, font.pointSizeF() - 1))
        painter.setFont(font)
        controls = self.controls_text()
        metrics = painter.fontMetrics()
        grid = self.grid_text(spacing)
        if metrics.horizontalAdvance(controls) + metrics.horizontalAdvance(grid) + 40 > self.width():
            if self.flying:
                controls = f"Speed {self.flight_speed():,.0f} m/s (scroll)"
            else:
                controls = "Right-click fly"
        for text, rect, align in ((controls, QRectF(10, self.height() - 26, self.width() - 20, 18), Qt.AlignmentFlag.AlignLeft),
                                  (grid, QRectF(10, self.height() - 26, self.width() - 20, 18), Qt.AlignmentFlag.AlignRight)):
            width = metrics.horizontalAdvance(text) + 14
            x = rect.left() - 7 if align == Qt.AlignmentFlag.AlignLeft else rect.right() - width + 7
            if align == Qt.AlignmentFlag.AlignRight and x < 20 + metrics.horizontalAdvance(controls):
                continue
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(12, 17, 24, 170))
            painter.drawRoundedRect(QRectF(x, rect.top() - 2, width, rect.height() + 4), 4, 4)
            painter.setPen(QColor(VIEW_COLORS["text"]))
            painter.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, text)
        # North arrow follows the camera heading.
        center = QPointF(self.width() - 26, 26)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(12, 17, 24, 170))
        painter.drawEllipse(center, 16, 16)
        angle = -self.camera.yaw
        tip = QPointF(center.x() + 10 * math.sin(angle), center.y() - 10 * math.cos(angle))
        left = QPointF(center.x() + 5 * math.sin(angle - 2.4), center.y() - 5 * math.cos(angle - 2.4))
        right = QPointF(center.x() + 5 * math.sin(angle + 2.4), center.y() - 5 * math.cos(angle + 2.4))
        painter.setBrush(QColor(VIEW_COLORS["accent"]))
        painter.drawPolygon(QPolygonF([tip, left, center, right]))
        painter.setPen(QColor(VIEW_COLORS["text"]))
        painter.drawText(QRectF(center.x() - 30, center.y() + 15, 60, 14), Qt.AlignmentFlag.AlignHCenter, "N")

    SOFTWARE_TRIANGLES = 40000

    def software_batch(self, batch, drawings):
        """The nearest visible batch triangles, enough for the painter fallback to stay interactive."""
        xs, ys, depths = self.projection(batch.vertices)
        xs, ys, depths = xs.reshape(-1, 3), ys.reshape(-1, 3), depths.reshape(-1, 3)
        visible = ((depths > 0.1).all(axis=1) & (xs.max(axis=1) >= 0) & (xs.min(axis=1) <= self.width())
                   & (ys.max(axis=1) >= 0) & (ys.min(axis=1) <= self.height()))
        chosen = np.flatnonzero(visible)
        mean_depth = depths[chosen].mean(axis=1)
        if len(chosen) > self.SOFTWARE_TRIANGLES:
            nearest = np.argpartition(mean_depth, self.SOFTWARE_TRIANGLES)[:self.SOFTWARE_TRIANGLES]
            chosen, mean_depth = chosen[nearest], mean_depth[nearest]
        for triangle, depth in zip(chosen.tolist(), mean_depth.tolist()):
            identity = batch.ids[batch.owners[triangle]]
            color = STATUS_COLORS.get(self.statuses.get(identity), STATUS_COLORS["Pending"])
            drawings.append((depth, identity, xs[triangle].tolist(), ys[triangle].tolist(), color,
                             float(batch.shade[triangle])))

    def software_triangles(self, triangles, colors, identities, drawings):
        """Loose coloured triangles for the painter: colours per triangle, one identity for all or per triangle."""
        xs, ys, depths = self.projection(triangles.reshape(-1, 3))
        xs, ys, depths = xs.reshape(-1, 3), ys.reshape(-1, 3), depths.reshape(-1, 3)
        chosen = np.flatnonzero((depths > 0.1).all(axis=1) & (xs.max(axis=1) >= 0) & (xs.min(axis=1) <= self.width())
                                & (ys.max(axis=1) >= 0) & (ys.min(axis=1) <= self.height()))
        mean_depth = depths[chosen].mean(axis=1)
        if len(chosen) > self.SOFTWARE_TRIANGLES:
            nearest = np.argpartition(mean_depth, self.SOFTWARE_TRIANGLES)[:self.SOFTWARE_TRIANGLES]
            chosen, mean_depth = chosen[nearest], mean_depth[nearest]
        for triangle, depth in zip(chosen.tolist(), mean_depth.tolist()):
            r, g, b = (int(value) for value in colors[triangle][:3])
            identity = identities[triangle] if identities is not None else None
            drawings.append((depth, identity, xs[triangle].tolist(), ys[triangle].tolist(), f"#{r:02x}{g:02x}{b:02x}", 1.0))

    def paint_software(self, painter, meshes=None):
        drawings = []
        for mesh in self.meshes if meshes is None else meshes:
            if mesh.kind == "batch":
                self.software_batch(mesh, drawings)
                continue
            if mesh.kind == "map":
                self.software_triangles(mesh.triangles, mesh.rgba, None, drawings)
                continue
            if mesh.kind == "instances":
                self.software_triangles(*mesh.nearest(self.camera), drawings)
                continue
            if mesh.kind == "terrain" and not self.layers["imagery"] and mesh.plain:
                mesh = mesh.plain
            mesh = getattr(mesh, "fallback", mesh)
            xs, ys, depths = self.projection(mesh.vertices)
            if np.all(depths <= 0.1) or np.all(xs < 0) or np.all(xs > self.width()) \
                    or np.all(ys < 0) or np.all(ys > self.height()):
                continue
            for index, face in enumerate(mesh.faces):
                if any(depths[vertex] <= 0.1 for vertex in face):
                    continue
                x = [xs[vertex] for vertex in face]
                y = [ys[vertex] for vertex in face]
                if max(x) < 0 or min(x) > self.width() or max(y) < 0 or min(y) > self.height():
                    continue
                if mesh.building_id is None and (max(x) - min(x)) * (max(y) - min(y)) < 0.3:
                    continue
                depth = sum(depths[vertex] for vertex in face) / len(face)
                color = (mesh.colors[index] if mesh.colors else
                         STATUS_COLORS.get(self.statuses.get(mesh.building_id), STATUS_COLORS["Pending"]))
                drawings.append((depth, mesh.building_id, x, y, color, mesh.shade[index]))
        drawings.sort(key=lambda item: item[0], reverse=True)
        self.hits = []
        for _, identity, x, y, color, shade in drawings:
            polygon = QPolygonF([QPointF(px, py) for px, py in zip(x, y)])
            fill = QColor(color).darker(round(100 / shade))
            painter.setBrush(QBrush(fill))
            if identity in self.selected:
                painter.setPen(QPen(QColor("#f4db90"), 1.4))
            else:
                painter.setPen(QPen(fill.darker(110), 0.6) if identity else QPen(fill, 0.7))
            painter.drawPolygon(polygon)
            if identity:
                self.hits.append((identity, polygon))

    def changed(self):
        self.camera_changed.emit(replace(self.camera))
        self.update()

    def flight_speed(self):
        """Flying speed in metres per second."""
        return self.fly_speed or min(FLY_SPEED_RANGE[1], max(7.5, self.camera.distance * 0.375))

    def set_fly_speed(self, speed):
        self.fly_speed = max(FLY_SPEED_RANGE[0], min(FLY_SPEED_RANGE[1], float(speed)))
        self.update()

    def wheelEvent(self, event):
        if self.flying:
            # While flying the wheel sets the speed; the view distance stays as it is.
            self.set_fly_speed(self.flight_speed() * FLY_SPEED_STEP ** (event.angleDelta().y() / 120))
            self.fly_speed_changed.emit(self.fly_speed)
            return
        forward, _, _ = self.camera.basis()
        delta = self.camera.distance * (1 - 1.12 ** (-event.angleDelta().y() / 120))
        if self.camera.distance - delta >= 0.5:
            self.move_camera(forward * delta)
            self.camera.distance -= delta
            self.changed()

    def mousePressEvent(self, event):
        self.setFocus()
        button = event.button()
        if button == Qt.MouseButton.RightButton:
            if self.flying:
                self.release_flight()
            else:
                self.flying = True
                self.camera.pitch = max(-1.48, self.camera.pitch)
                self.setCursor(Qt.CursorShape.BlankCursor)
                self.grabMouse()
                QCursor.setPos(self.mapToGlobal(self.rect().center()))
                self.last_step = time.monotonic()
                self.flight_timer.start()
                self.changed()
        elif button == Qt.MouseButton.MiddleButton and not self.flying:
            self.pan_at = event.position()
        elif button == Qt.MouseButton.LeftButton and not self.flying:
            photo = self.photo_at(event.position())
            if photo is not None:
                self.photo_picked.emit(photo)
                return
            identity = next((identity for identity, area in reversed(self.hits)
                             if area.containsPoint(event.position(), Qt.FillRule.OddEvenFill)), None)
            if self.renderer and self.visible_meshes() and not self.software_only:
                ratio = self.devicePixelRatioF()
                identity = self.renderer.pick(int(event.position().x() * ratio), int(event.position().y() * ratio))
            self.picked.emit(identity, bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier))

    def mouseMoveEvent(self, event):
        if self.flying:
            center = self.rect().center()
            delta = event.position() - QPointF(center)
            if delta.manhattanLength() > 0.8:
                self.camera.yaw += delta.x() * 0.003
                self.camera.pitch = max(-1.55, min(1.55, self.camera.pitch - delta.y() * 0.003))
                QCursor.setPos(self.mapToGlobal(center))
                self.changed()
        elif self.pan_at is not None:
            _, right, up = self.camera.basis()
            delta = event.position() - self.pan_at
            self.pan_at = event.position()
            self.move_camera((-delta.x() * right + delta.y() * up) * self.camera.distance / max(self.height(), 1))
            self.changed()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan_at = None

    def release_flight(self):
        if self.flying:
            self.flying = False
            self.flight_timer.stop()
            self.keys.clear()
            self.releaseMouse()
            self.unsetCursor()
            self.update()

    def focusOutEvent(self, event):
        self.release_flight()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        if not self.flying:
            return super().keyPressEvent(event)
        if event.key() == Qt.Key.Key_Escape:
            self.release_flight()
        else:
            self.keys.add(event.key())
        event.accept()

    def keyReleaseEvent(self, event):
        if not event.isAutoRepeat():
            self.keys.discard(event.key())
        super().keyReleaseEvent(event)

    def move_camera(self, vector):
        self.camera.x += vector[0]
        self.camera.y += vector[1]
        self.camera.z += vector[2]

    def advance(self):
        # Move by elapsed time, so the speed is the same on slow and fast machines.
        now = time.monotonic()
        elapsed, self.last_step = min(0.1, now - self.last_step), now
        key = Qt.Key
        held = self.keys.__contains__
        forward, right, _ = self.camera.basis()
        up = np.array([0, 0, 1])
        vector = (held(key.Key_W) - held(key.Key_S)) * forward + (held(key.Key_D) - held(key.Key_A)) * right \
            + (held(key.Key_E) - held(key.Key_Q)) * up
        if np.any(vector):
            self.move_camera(vector * self.flight_speed() * (3 if held(key.Key_Shift) else 1) * elapsed)
            self.changed()
