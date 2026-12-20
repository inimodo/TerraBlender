"""Interactive project views with a shared metric camera model."""

from __future__ import annotations

import json
import math
import logging
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QCursor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget
from shapely import STRtree
from shapely.geometry import shape

from .gl_view import MeshRenderer, triangle_buffer
from .geometry import approximate_footprint
from .terrain import elevation_at, load_grid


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


@dataclass
class DisplayMesh:
    building_id: str | None
    vertices: np.ndarray
    faces: list
    colors: list
    shade: np.ndarray
    triangles: np.ndarray

    @classmethod
    def create(cls, identity: str | None, data: dict, colors: list):
        xyz = np.asarray(data["vertices"], dtype=np.float64)
        faces = data["faces"]
        triangles = xyz[np.asarray([face[:3] for face in faces], dtype=np.intp)]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        inclination = normals @ np.array([-0.25, -0.5, 0.83]) / np.where(lengths > 0, lengths, 1)
        shade = np.clip(0.80 + 0.20 * inclination, 0.56, 1.0)
        return cls(identity, xyz, faces, colors, shade, triangle_buffer(xyz, faces, colors, shade))


@dataclass
class SceneSnapshot:
    buildings: list[dict]
    source: list[DisplayMesh]
    output: list[DisplayMesh]
    warnings: list[str]
    bounds: tuple | None
    spatial_index: STRtree


class SceneLoader:
    """Keep decoded meshes across status updates while the GUI stays responsive."""

    def __init__(self):
        self.cache = {}

    def read(self, project) -> SceneSnapshot:
        buildings = project.buildings()
        source, output, warnings = [], [], []
        keep = set()
        grid = None
        terrain = project.state("terrain")
        if terrain:
            directory = project.file(terrain["path"])
            grid_key = directory, "grid"
            keep.add(grid_key)
            if grid_key not in self.cache:
                self.cache[grid_key] = load_grid(project)
            grid = self.cache[grid_key]
            key = directory, "terrain"
            keep.add(key)
            if key not in self.cache:
                entries = json.loads((directory / "preview.json").read_text(encoding="utf-8"))
                self.cache[key] = []
                for data, tile in zip(entries, grid.get("tiles", [grid]), strict=True):
                    colors = data["colors"]
                    texture = directory / (tile.get("texture") or "orthophoto.png")
                    if texture.is_file():
                        with Image.open(texture) as picture:
                            rgba = np.asarray(picture.convert("RGBA"))
                        west, south, east, north = tile["bounds"]
                        xyz = np.asarray(data["vertices"])
                        centers = xyz[np.asarray(data["faces"])].mean(axis=1)
                        height, width = rgba.shape[:2]
                        x = np.clip(((centers[:, 0] - west) / (east - west) * width).astype(int), 0, width - 1)
                        y = np.clip(((north - centers[:, 1]) / (north - south) * height).astype(int), 0, height - 1)
                        colors = [f"#{r:02x}{g:02x}{b:02x}" if a else color
                                  for (r, g, b, a), color in zip(rgba[y, x], colors)]
                    self.cache[key].append(DisplayMesh.create(None, data, colors))
            source.extend(self.cache[key])
            output.extend(self.cache[key])
        for building in buildings:
            identity = building["id"]
            building["display_status"] = building_status(building)
            key = project.path, identity, building["source_id"], terrain["path"] if terrain else None
            keep.add(key)
            try:
                if key not in self.cache:
                    sample = shape(json.loads(building["footprint"])).representative_point()
                    base_z = elevation_at(sample.x, sample.y, grid)
                    data = approximate_footprint(building, base_z if base_z is not None else 0.0).data()
                    if data["faces"]:
                        self.cache[key] = DisplayMesh.create(identity, data, [])
                if key in self.cache:
                    source.append(self.cache[key])
                if building["asset_path"]:
                    directory = project.file(building["asset_path"])
                    key = directory, "output"
                    keep.add(key)
                    if key not in self.cache:
                        entries = json.loads((directory / "preview.json").read_text(encoding="utf-8"))
                        if not entries:
                            raise ValueError("The Blender preview is empty.")
                        self.cache[key] = [DisplayMesh.create(identity, mesh, mesh["colors"]) for mesh in entries]
                    output.extend(self.cache[key])
            except (ValueError, KeyError, OSError) as error:
                building["display_status"] = "Preview unavailable"
                warnings.append(f"{building['name']} preview unavailable. {error}")
        self.cache = {key: value for key, value in self.cache.items() if key in keep}
        bounds = None
        if source:
            minima = np.min([mesh.vertices.min(axis=0) for mesh in source], axis=0)
            maxima = np.max([mesh.vertices.max(axis=0) for mesh in source], axis=0)
            bounds = tuple(minima), tuple(maxima)
        footprints = STRtree([shape(json.loads(row["footprint"])) for row in buildings])
        return SceneSnapshot(buildings, source, output, warnings, bounds, footprints)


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
    camera_changed = Signal(object)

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
        self.keys = set()
        self.pan_at = None
        self.renderer = None
        self.software_only = False
        self.setMinimumSize(260, 200)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("Source 3D view" if source else "Blender 3D preview")
        self.flight_timer = QTimer(self)
        self.flight_timer.setInterval(16)
        self.flight_timer.timeout.connect(self.advance)

    def set_scene(self, meshes, statuses, bounds):
        self.meshes, self.statuses, self.bounds = meshes, statuses, bounds
        self.update()

    def set_selection(self, selected):
        self.selected = set(selected)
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
        painter.setPen(QPen(QColor("#2a3848"), 1))
        lines = []
        for offset in range(-18, 19):
            lines.extend([(x + offset * spacing, y - radius, z), (x + offset * spacing, y + radius, z),
                          (x - radius, y + offset * spacing, z), (x + radius, y + offset * spacing, z)])
        xs, ys, depths = self.projection(np.array(lines))
        for i in range(0, len(lines), 2):
            if depths[i] > 0.1 and depths[i + 1] > 0.1:
                painter.drawLine(QPointF(xs[i], ys[i]), QPointF(xs[i + 1], ys[i + 1]))
        return spacing

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151e29"))
        spacing = self.draw_grid(painter)
        if self.meshes and not self.software_only:
            try:
                if self.renderer is None:
                    self.renderer = MeshRenderer()
                    self.setToolTip(f"OpenGL renderer · {self.renderer.device}")
                image = self.renderer.render(self.meshes, self.camera, self.width(), self.height(),
                                             self.statuses, self.selected, STATUS_COLORS)
                painter.drawImage(0, 0, image)
            except Exception:
                logging.exception("OpenGL preview unavailable; switching to software rendering")
                self.renderer = None
                self.software_only = True
                self.setToolTip("Qt software renderer · OpenGL context unavailable")
        if self.software_only or not self.meshes:
            self.paint_software(painter)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.meshes:
            painter.setPen(QColor("#a8b7c8"))
            message = "Import footprints or choose an area" if self.source else "Generate a building to preview its Blender asset"
            painter.drawText(self.rect().adjusted(20, 20, -20, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, message)
        painter.setPen(QColor("#a8b7c8"))
        controls = "W A S D · Q / E · Shift · Esc to release" if self.flying else "Right-click to fly · Scroll to zoom"
        painter.drawText(QRectF(11, self.height() - 27, self.width() - 22, 18), Qt.AlignmentFlag.AlignLeft, controls)
        painter.drawText(QRectF(11, 9, self.width() - 22, 18), Qt.AlignmentFlag.AlignRight, f"N  ·  {spacing:g} m grid")

    def paint_software(self, painter):
        drawings = []
        for mesh in self.meshes:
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

    def wheelEvent(self, event):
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
                self.flight_timer.start()
                self.changed()
        elif button == Qt.MouseButton.MiddleButton and not self.flying:
            self.pan_at = event.position()
        elif button == Qt.MouseButton.LeftButton and not self.flying:
            identity = next((identity for identity, area in reversed(self.hits)
                             if area.containsPoint(event.position(), Qt.FillRule.OddEvenFill)), None)
            if self.renderer and self.meshes:
                identity = self.renderer.pick(int(event.position().x()), int(event.position().y()))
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
        key = Qt.Key
        held = self.keys.__contains__
        forward, right, _ = self.camera.basis()
        up = np.array([0, 0, 1])
        vector = (held(key.Key_W) - held(key.Key_S)) * forward + (held(key.Key_D) - held(key.Key_A)) * right \
            + (held(key.Key_E) - held(key.Key_Q)) * up
        if np.any(vector):
            speed = max(0.12, self.camera.distance * 0.006) * (3 if held(key.Key_Shift) else 1)
            self.move_camera(vector * speed)
            self.changed()
