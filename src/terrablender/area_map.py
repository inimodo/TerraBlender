"""Top-down 2D map for choosing the project area.

The map shows what the project already holds, seen from above: orthophoto and terrain textures,
building footprints, raster footprints and street photo positions, over an optional street map.
Everything is drawn in Web Mercator. The area is drawn by dragging, and adjusted by dragging its
edges, corners or inside. Project layers are prepared in a background thread and street-map
tiles are downloaded in the background and cached in the project, so the dialog stays responsive.
"""

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QWidget

from shapely.geometry import shape

from .geo import Region
from .street_imagery import merge_catalogues

R = 6378137.0
WORLD = math.pi * R
MAX_LAT = 85.0511
MAP_DIR = Path(__file__).with_name("map")

# Street maps are only downloaded when chosen; tiles are cached in the project and reused.
BASEMAPS = {
    "none": {"label": "Project data only (offline)"},
    "osm": {"label": "OpenStreetMap", "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png", "max_zoom": 19,
            "attribution": "© OpenStreetMap contributors"},
    "basemap-at": {"label": "basemap.at map · Austria",
                   "url": "https://mapsneu.wien.gv.at/basemap/geolandbasemap/normal/google3857/{z}/{y}/{x}.png",
                   "max_zoom": 19, "attribution": "basemap.at (CC BY 4.0)"},
    "basemap-at-ortho": {"label": "basemap.at orthophoto · Austria",
                         "url": "https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg",
                         "max_zoom": 19, "attribution": "basemap.at (CC BY 4.0)"},
}
DEFAULT_BASEMAP = "osm"
MAX_TEXTURE_PX = 2048


def mercator(lon, lat):
    lon, lat = np.asarray(lon, dtype=float), np.clip(np.asarray(lat, dtype=float), -MAX_LAT, MAX_LAT)
    return lon * WORLD / 180.0, R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def geographic(x, y):
    return x / WORLD * 180.0, math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)


# --------------------------------------------------------------------------- project layers

def project_layers(project) -> dict:
    """Everything the map shows from the project, in Web Mercator. Runs in a background thread."""
    settings = project.settings()
    layers = {"textures": [], "footprints": None, "photos": None, "coverage": [], "bounds": None, "count": 0}
    extent = []
    crs, origin = settings.get("crs"), settings.get("origin")
    to_map = Transformer.from_crs(crs, "EPSG:3857", always_xy=True) if crs and origin else None
    terrain = project.state("terrain") or {}
    for item in terrain.get("coverage", []):
        west, south, east, north = item["bounds"]
        x0, y0 = mercator(west, south)
        x1, y1 = mercator(east, north)
        layers["coverage"].append((float(x0), float(y0), float(x1), float(y1)))
        extent += [(float(x0), float(y0)), (float(x1), float(y1))]
    if to_map and terrain.get("path"):
        directory = project.file(terrain["path"])
        try:
            grid = json.loads((directory / "grid.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            grid = {}
        for tile in grid.get("tiles", [grid] if grid else []):
            texture = tile.get("texture")
            if not texture or not (directory / texture).is_file():
                continue
            with Image.open(directory / texture) as picture:
                picture.thumbnail((MAX_TEXTURE_PX, MAX_TEXTURE_PX))
                rgba = np.ascontiguousarray(np.asarray(picture.convert("RGBA")))
            west, south, east, north = tile["bounds"]
            corners = [(west, north), (east, north), (east, south), (west, south)]   # image order
            xs, ys = to_map.transform([x + origin[0] for x, _ in corners], [y + origin[1] for _, y in corners])
            layers["textures"].append((rgba, list(zip(map(float, xs), map(float, ys)))))
            extent += list(zip(map(float, xs), map(float, ys)))
    if to_map:
        rings, offsets = [], [0]
        for row in project.buildings(columns="b.footprint"):
            try:
                geometry = shape(json.loads(row["footprint"]))
            except (TypeError, ValueError):
                continue
            for polygon in getattr(geometry, "geoms", [geometry]):
                ring = np.asarray(polygon.exterior.coords)[:, :2]
                rings.append(ring)
                offsets.append(offsets[-1] + len(ring))
        if rings:
            points = np.concatenate(rings)
            xs, ys = to_map.transform(points[:, 0] + origin[0], points[:, 1] + origin[1])
            points = np.column_stack([xs, ys])
            starts = np.asarray(offsets[:-1])
            boxes = np.column_stack([np.minimum.reduceat(xs, starts), np.minimum.reduceat(ys, starts),
                                     np.maximum.reduceat(xs, starts), np.maximum.reduceat(ys, starts)])
            layers["footprints"] = (points, offsets)
            layers["footprint_boxes"] = boxes
            layers["count"] = len(rings)
            if len(rings) > VECTOR_FOOTPRINTS:
                layers["footprint_raster"] = rasterise(points, offsets, boxes)
            extent += [(float(np.min(xs)), float(np.min(ys))), (float(np.max(xs)), float(np.max(ys)))]
    catalogues = (project.state("street_imagery") or {}).get("catalogues", [])
    if catalogues:
        pictures = merge_catalogues(project, catalogues)
        if pictures:
            xs, ys = mercator([p["lon"] for p in pictures], [p["lat"] for p in pictures])
            layers["photos"] = np.column_stack([xs, ys])
    if extent:
        values = np.asarray(extent)
        layers["bounds"] = (*values.min(axis=0), *values.max(axis=0))
    return layers


FOOTPRINT_PEN = QColor("#ff8a3d")
FOOTPRINT_FILL = QColor(255, 138, 61, 80)
VECTOR_FOOTPRINTS = 8000        # above this many visible footprints, a pre-rendered image is drawn
RASTER_PX = 4096


def rasterise(points, offsets, boxes) -> tuple[QImage, tuple]:
    """All footprints drawn once into an image (background thread), for views that show thousands."""
    x0, y0 = float(boxes[:, 0].min()), float(boxes[:, 1].min())
    x1, y1 = float(boxes[:, 2].max()), float(boxes[:, 3].max())
    scale = RASTER_PX / max(x1 - x0, y1 - y0, 1.0)
    width, height = max(1, int((x1 - x0) * scale) + 1), max(1, int((y1 - y0) * scale) + 1)
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setTransform(QTransform(scale, 0, 0, -scale, -x0 * scale, y1 * scale))
    painter.setPen(QPen(FOOTPRINT_PEN, 0))
    painter.setBrush(FOOTPRINT_FILL)
    for start, end in zip(offsets[:-1], offsets[1:]):
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points[start:end]]))
    painter.end()
    return image, (x0, y0, x1, y1)


def land_path() -> QPainterPath:
    """Natural Earth land outlines in Web Mercator: the offline background at small scales."""
    path = QPainterPath()
    try:
        text = (MAP_DIR / "land.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";")
    except OSError:
        return path
    for feature in json.loads(text)["features"]:
        geometry = feature["geometry"]
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        for polygon in polygons:
            for ring in polygon:
                ring = np.asarray(ring)[:, :2]
                xs, ys = mercator(ring[:, 0], ring[:, 1])
                path.addPolygon(QPolygonF([QPointF(x, y) for x, y in zip(xs, ys)]))
    return path


# --------------------------------------------------------------------------- street map tiles

class TileLoader(QObject):
    """Downloads street map tiles in the background into the project cache."""

    loaded = Signal()

    def __init__(self, cache: Path):
        super().__init__()
        self.cache = cache
        self.images: dict = {}
        self.pending: set = set()
        self.failed: set = set()
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=4)

    def image(self, provider: str, z: int, x: int, y: int):
        key = (provider, z, x, y)
        image = self.images.get(key)
        if image is not None or key in self.failed:
            return image
        with self.lock:
            if key in self.pending:
                return None
            self.pending.add(key)
        self.pool.submit(self.fetch, key)
        return None

    def cached(self, key):
        return self.images.get(key)

    def fetch(self, key):
        from .tiles import MissingTile, fetch_tile, store_tile

        provider, z, x, y = key
        url = BASEMAPS[provider]["url"].format(z=z, x=x, y=y)
        path = self.cache / provider / str(z) / str(x) / f"{y}{Path(url).suffix or '.png'}"
        try:
            raw = fetch_tile(url, path)
            image = QImage.fromData(raw)
            if image.isNull():
                raise ValueError("not an image")
            store_tile(path, raw)
            self.images[key] = image
        except (MissingTile, Exception):
            self.failed.add(key)
        finally:
            with self.lock:
                self.pending.discard(key)
        try:
            self.loaded.emit()
        except RuntimeError:
            pass        # the map was closed while the tile was downloading

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


# --------------------------------------------------------------------------- the map widget

class AreaMap(QWidget):
    """Draw and adjust the project area on a top-down map."""

    changed = Signal(list)          # WGS 84 [west, south, east, north] or []

    HANDLE_PX = 7

    def __init__(self, bounds=None, tiles: TileLoader | None = None, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 300)
        self.setMouseTracking(True)
        self.setAccessibleName("Area map")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.tiles = tiles
        if tiles:
            tiles.loaded.connect(self.update)
        self.basemap = "none"
        self.layers = {}
        self.images = []
        self.footprints = None
        self.layer_cache = None                 # (view key, QImage) of the project layers
        self.land = land_path()
        self.loading = False
        self.center = (0.0, 0.0)
        self.resolution = 2 * WORLD / 600       # metres per pixel
        self.selection = None                   # (x0, y0, x1, y1) in Web Mercator
        self.drag = None
        self.hover = None
        self.fitted = False
        if bounds:
            self.set_bounds(bounds, emit=False)

    # ------------------------------------------------------------- coordinates
    def to_screen(self, x, y) -> QPointF:
        return QPointF(self.width() / 2 + (x - self.center[0]) / self.resolution,
                       self.height() / 2 - (y - self.center[1]) / self.resolution)

    def to_map(self, point) -> tuple[float, float]:
        x = self.center[0] + (point.x() - self.width() / 2) * self.resolution
        y = self.center[1] - (point.y() - self.height() / 2) * self.resolution
        return max(-WORLD, min(WORLD, x)), max(-WORLD, min(WORLD, y))

    def transform(self) -> QTransform:
        """Map (Web Mercator) to screen."""
        s = 1 / self.resolution
        return QTransform(s, 0, 0, -s, self.width() / 2 - self.center[0] * s, self.height() / 2 + self.center[1] * s)

    def fit(self, rectangle, margin=1.25):
        x0, y0, x1, y1 = rectangle
        self.center = ((x0 + x1) / 2, (y0 + y1) / 2)
        span_x, span_y = max(x1 - x0, 50.0), max(y1 - y0, 50.0)
        self.resolution = margin * max(span_x / max(self.width(), 1), span_y / max(self.height(), 1))
        self.fitted = True
        self.update()

    def fit_area(self):
        if self.selection:
            self.fit(self.selection, 1.6)

    def fit_project(self):
        if self.layers.get("bounds"):
            self.fit(self.layers["bounds"])
        elif self.selection:
            self.fit_area()

    def fit_world(self):
        self.fit((-WORLD, -WORLD * 0.75, WORLD, WORLD * 0.85), 1.0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.fitted or event.oldSize().width() <= 0:
            self.fit_initial()

    def fit_initial(self):
        if self.selection:
            self.fit(self.selection, 1.8)
        elif self.layers.get("bounds"):
            self.fit(self.layers["bounds"])
        else:
            self.fit_world()

    # ------------------------------------------------------------- area
    def bounds(self) -> list | None:
        if not self.selection:
            return None
        x0, y0, x1, y1 = self.selection
        west, south = geographic(x0, y0)
        east, north = geographic(x1, y1)
        return [round(west, 7), round(south, 7), round(east, 7), round(north, 7)]

    def visible_bounds(self) -> list:
        west, north = geographic(*self.to_map(QPointF(0, 0)))
        east, south = geographic(*self.to_map(QPointF(self.width(), self.height())))
        return [round(west, 7), round(south, 7), round(east, 7), round(north, 7)]

    def set_bounds(self, bounds, emit=True):
        if not bounds or len(bounds) != 4:
            self.selection = None
        else:
            region = Region(*bounds)
            if region.east < region.west:
                raise ValueError("Areas across the date line are not supported on the map.")
            x0, y0 = mercator(region.west, region.south)
            x1, y1 = mercator(region.east, region.north)
            self.selection = (float(x0), float(y0), float(x1), float(y1))
        self.update()
        if emit:
            self.changed.emit(self.bounds() or [])

    def set_layers(self, layers: dict):
        """Install project layers prepared by project_layers (GUI thread)."""
        self.layers = layers
        self.images = []
        for rgba, corners in layers.get("textures", []):
            height, width = rgba.shape[:2]
            image = QImage(rgba.data, width, height, 4 * width, QImage.Format.Format_RGBA8888).copy()
            quad = QPolygonF([QPointF(x, y) for x, y in corners])
            source = QPolygonF([QPointF(0, 0), QPointF(width, 0), QPointF(width, height), QPointF(0, height)])
            mapping = QTransform()
            if QTransform.quadToQuad(source, quad, mapping):
                self.images.append((image, mapping))
        self.footprints = layers.get("footprints")
        self.layer_cache = None
        self.loading = False
        if not self.selection and layers.get("bounds"):
            self.fit(layers["bounds"])
        self.update()

    def set_basemap(self, key: str):
        self.basemap = key if key in BASEMAPS else "none"
        self.update()

    # ------------------------------------------------------------- painting
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#182534"))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        view = self.transform()
        painter.save()
        painter.setTransform(view)
        painter.setPen(QPen(QColor("#6f8b86"), 0))
        painter.setBrush(QColor("#2e4045"))
        painter.drawPath(self.land)
        painter.restore()
        if self.basemap != "none" and self.tiles:
            self.paint_tiles(painter)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.layers:
            # Project layers change only with the view, so drawing or adjusting the area reuses them.
            key = (self.center, self.resolution, self.width(), self.height(), self.devicePixelRatioF())
            if not self.layer_cache or self.layer_cache[0] != key:
                self.layer_cache = (key, self.render_layers(view))
            painter.drawImage(QRectF(self.rect()), self.layer_cache[1])
        if self.selection:
            x0, y0, x1, y1 = self.selection
            rect = QRectF(self.to_screen(x0, y1), self.to_screen(x1, y0))
            shade = QPainterPath()
            shade.addRect(QRectF(self.rect()))
            inner = QPainterPath()
            inner.addRect(rect)
            painter.fillPath(shade.subtracted(inner), QColor(10, 16, 24, 90))
            painter.setPen(QPen(QColor("#ffd166"), 2))
            painter.drawRect(rect)
            painter.setBrush(QColor("#ffd166"))
            for corner in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()):
                painter.drawRect(QRectF(corner.x() - 4, corner.y() - 4, 8, 8))
        self.paint_scale(painter)
        attribution = ["Natural Earth"]
        if self.basemap != "none":
            attribution.insert(0, BASEMAPS[self.basemap]["attribution"])
        painter.setPen(QColor("#c3d2db"))
        font = QFont(painter.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        painter.setFont(font)
        painter.drawText(self.rect().adjusted(8, 0, -8, -6), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                         " · ".join(attribution))
        if self.loading:
            painter.drawText(self.rect().adjusted(10, 8, -10, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                             "Loading project data…")

    def render_layers(self, view) -> QImage:
        ratio = self.devicePixelRatioF()
        image = QImage(max(1, int(self.width() * ratio)), max(1, int(self.height() * ratio)),
                       QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for picture, mapping in self.images:
            painter.save()
            painter.setTransform(mapping * view)
            painter.drawImage(0, 0, picture)
            painter.restore()
        if self.footprints is not None:
            self.paint_footprints(painter, view)
        if self.layers.get("photos") is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#5aa9ff"))
            x0, y1 = self.to_map(QPointF(0, 0))
            x1, y0 = self.to_map(QPointF(self.width(), self.height()))
            photos = self.layers["photos"]
            inside = (photos[:, 0] >= x0) & (photos[:, 0] <= x1) & (photos[:, 1] >= y0) & (photos[:, 1] <= y1)
            for x, y in photos[inside]:
                painter.drawEllipse(self.to_screen(x, y), 2.5, 2.5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#85bfff"), 1.5, Qt.PenStyle.DashLine))
        for x0, y0, x1, y1 in self.layers.get("coverage", []):
            painter.drawRect(QRectF(self.to_screen(x0, y1), self.to_screen(x1, y0)))
        painter.end()
        return image

    def paint_footprints(self, painter, view):
        points, offsets = self.footprints
        boxes = self.layers["footprint_boxes"]
        x0, y1 = self.to_map(QPointF(0, 0))
        x1, y0 = self.to_map(QPointF(self.width(), self.height()))
        visible = np.flatnonzero((boxes[:, 2] >= x0) & (boxes[:, 0] <= x1) & (boxes[:, 3] >= y0) & (boxes[:, 1] <= y1))
        raster = self.layers.get("footprint_raster")
        painter.save()
        if len(visible) > VECTOR_FOOTPRINTS and raster:
            picture, (rx0, ry0, rx1, ry1) = raster
            painter.drawImage(QRectF(self.to_screen(rx0, ry1), self.to_screen(rx1, ry0)), picture)
        else:
            painter.setTransform(view)
            # A warm orange reads against dark land, light street maps and orthophotos alike.
            painter.setPen(QPen(FOOTPRINT_PEN, 0))
            painter.setBrush(FOOTPRINT_FILL)
            for index in visible:
                ring = points[offsets[index]:offsets[index + 1]]
                painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in ring]))
        painter.restore()

    def tile_zoom(self) -> int:
        provider = BASEMAPS[self.basemap]
        # Tiles are drawn at about their native size on screen.
        z = math.log2(2 * WORLD / (256 * self.resolution))
        return int(max(0, min(provider["max_zoom"], round(z))))

    def paint_tiles(self, painter):
        z = self.tile_zoom()
        count = 2 ** z
        size = 2 * WORLD / count
        x0, y1 = self.to_map(QPointF(0, 0))
        x1, y0 = self.to_map(QPointF(self.width(), self.height()))
        columns = range(max(0, int((x0 + WORLD) // size)), min(count - 1, int((x1 + WORLD) // size)) + 1)
        rows = range(max(0, int((WORLD - y1) // size)), min(count - 1, int((WORLD - y0) // size)) + 1)
        if len(columns) * len(rows) > 400:
            return
        for row in rows:
            for column in columns:
                left, top = column * size - WORLD, WORLD - row * size
                target = QRectF(self.to_screen(left, top), self.to_screen(left + size, top - size))
                image = self.tiles.image(self.basemap, z, column, row)
                if image is not None:
                    painter.drawImage(target, image)
                    continue
                # While a tile downloads, show a coarser cached tile scaled up.
                for up in range(1, 6):
                    if z - up < 0:
                        break
                    parent = self.tiles.cached((self.basemap, z - up, column >> up, row >> up))
                    if parent is not None:
                        part = 256 / (2 ** up)
                        source = QRectF((column % (2 ** up)) * part, (row % (2 ** up)) * part, part, part)
                        painter.drawImage(target, parent, source)
                        break

    def paint_scale(self, painter):
        latitude = geographic(*self.center)[1]
        metres_per_px = self.resolution * math.cos(math.radians(latitude))
        target = metres_per_px * 120
        step = 10 ** math.floor(math.log10(max(target, 1e-6)))
        for factor in (5, 2, 1):
            if factor * step <= target:
                step *= factor
                break
        length = step / metres_per_px
        y = self.height() - 14
        painter.setPen(QPen(QColor("#e5edf2"), 2))
        painter.drawLine(QPointF(12, y), QPointF(12 + length, y))
        painter.drawLine(QPointF(12, y - 4), QPointF(12, y + 1))
        painter.drawLine(QPointF(12 + length, y - 4), QPointF(12 + length, y + 1))
        label = f"{step / 1000:g} km" if step >= 1000 else f"{step:g} m"
        painter.drawText(QPointF(16, y - 6), label)

    # ------------------------------------------------------------- interaction
    def hit(self, position):
        """Which part of the area is under the cursor: a corner or edge name, "inside" or None."""
        if not self.selection:
            return None
        x0, y0, x1, y1 = self.selection
        left, top = self.to_screen(x0, y1).x(), self.to_screen(x0, y1).y()
        right, bottom = self.to_screen(x1, y0).x(), self.to_screen(x1, y0).y()
        px, py, h = position.x(), position.y(), self.HANDLE_PX
        near_left, near_right = abs(px - left) <= h, abs(px - right) <= h
        near_top, near_bottom = abs(py - top) <= h, abs(py - bottom) <= h
        inside_x, inside_y = left - h <= px <= right + h, top - h <= py <= bottom + h
        vertical = "n" if near_top and inside_x else "s" if near_bottom and inside_x else ""
        horizontal = "w" if near_left and inside_y else "e" if near_right and inside_y else ""
        if vertical or horizontal:
            return vertical + horizontal
        if left < px < right and top < py < bottom:
            return "inside"
        return None

    CURSORS = {"n": Qt.CursorShape.SizeVerCursor, "s": Qt.CursorShape.SizeVerCursor,
               "e": Qt.CursorShape.SizeHorCursor, "w": Qt.CursorShape.SizeHorCursor,
               "nw": Qt.CursorShape.SizeFDiagCursor, "se": Qt.CursorShape.SizeFDiagCursor,
               "ne": Qt.CursorShape.SizeBDiagCursor, "sw": Qt.CursorShape.SizeBDiagCursor,
               "inside": Qt.CursorShape.SizeAllCursor}

    def mousePressEvent(self, event):
        position = event.position()
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self.drag = ("pan", position, self.center)
        elif event.button() == Qt.MouseButton.LeftButton:
            part = self.hit(position)
            if part:
                self.drag = (part, position, self.selection)
            else:
                start = self.to_map(position)
                self.drag = ("draw", start, None)
                self.selection = None
            self.update()

    def mouseMoveEvent(self, event):
        position = event.position()
        if not self.drag:
            part = self.hit(position)
            self.setCursor(self.CURSORS.get(part, Qt.CursorShape.CrossCursor))
            return
        mode, start, original = self.drag
        if mode == "pan":
            delta = position - start
            self.center = (original[0] - delta.x() * self.resolution, original[1] + delta.y() * self.resolution)
        elif mode == "draw":
            x, y = self.to_map(position)
            self.selection = (min(start[0], x), min(start[1], y), max(start[0], x), max(start[1], y))
        else:
            dx = (position.x() - start.x()) * self.resolution
            dy = -(position.y() - start.y()) * self.resolution
            x0, y0, x1, y1 = original
            if mode == "inside":
                x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
            else:
                if "w" in mode:
                    x0 += dx
                if "e" in mode:
                    x1 += dx
                if "s" in mode:
                    y0 += dy
                if "n" in mode:
                    y1 += dy
            self.selection = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self.update()

    def mouseReleaseEvent(self, event):
        if not self.drag:
            return
        mode = self.drag[0]
        self.drag = None
        if mode == "pan":
            return
        if self.selection:
            x0, y0, x1, y1 = self.selection
            if (x1 - x0) / self.resolution < 4 or (y1 - y0) / self.resolution < 4:
                self.selection = None          # a click, not a drag
        self.update()
        self.changed.emit(self.bounds() or [])

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        if not steps:
            return
        anchor = self.to_map(event.position())
        factor = 1.25 ** (-steps)
        self.resolution = min(2 * WORLD / 300, max(0.05, self.resolution * factor))
        # Keep the point under the cursor in place.
        after = self.to_map(event.position())
        self.center = (self.center[0] + anchor[0] - after[0], self.center[1] + anchor[1] - after[1])
        self.fitted = True
        self.update()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.selection:
            self.selection = None
            self.update()
            self.changed.emit([])
        else:
            super().keyPressEvent(event)
