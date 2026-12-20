"""Offline MapLibre area selection with a native software fallback."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QProcess, QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QMenu, QPushButton,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from .geo import Region


MAP_DIR = Path(__file__).with_name("map")


def coverage_frame(bounds, coverage):
    regions = [Region(*item["bounds"]) for item in coverage]
    if bounds:
        regions.append(Region(*bounds))
    if not regions:
        return None
    intervals = sorted((part.west, part.east) for region in regions for part in region.parts())
    merged = []
    for left, right in intervals:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(right, merged[-1][1])
        else:
            merged.append([left, right])
    gaps = [(b[0] - a[1], a[1], b[0]) for a, b in zip(merged, merged[1:])]
    gaps.append((merged[0][0]+360-merged[-1][1], merged[-1][1], merged[0][0]))
    gap, east, west = max(gaps)
    if gap <= 0:
        west, east = -179.999999, 179.999999
    return Region(west, min(r.south for r in regions), east, max(r.north for r in regions))


class SoftwareMap(QWidget):
    def __init__(self, bounds, coverage=()):
        super().__init__()
        self.setMinimumHeight(285)
        self.setAccessibleName("Offline area map")
        land = (MAP_DIR / "land.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";")
        self.land = []
        for feature in json.loads(land)["features"]:
            geometry = feature["geometry"]
            polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
            self.land.extend(polygons)
        self.center = (10.0, 25.0)
        self.span = 260.0
        self.first = None
        self.pan_at = None
        self.selected = Region(*bounds) if bounds else None
        self.coverage = coverage
        self.fit_on_resize = True
        self.frame = coverage_frame(bounds, coverage)
        if self.frame:
            self.center = self.frame.center
            self.span = max(self.frame.width, (self.frame.north - self.frame.south) * 1.8) * 1.35

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.frame and self.fit_on_resize:
            aspect = self.width() / max(self.height(), 1)
            self.span = 1.15 * max(self.frame.width, (self.frame.north - self.frame.south) * aspect)

    @property
    def scale(self):
        return max(1, self.width()) / self.span

    def point(self, lon, lat):
        longitude = ((lon - self.center[0] + 180) % 360) - 180
        return QPointF(self.width() / 2 + longitude * self.scale,
                       self.height() / 2 - (lat - self.center[1]) * self.scale)

    def coordinates(self, point):
        lon = self.center[0] + (point.x() - self.width() / 2) / self.scale
        lat = self.center[1] - (point.y() - self.height() / 2) / self.scale
        return lon, min(90, max(-90, lat))

    def bounds(self):
        if self.selected:
            return self.selected.values()
        west, north = self.coordinates(QPointF(0, 0))
        east, south = self.coordinates(QPointF(self.width(), self.height()))
        if east - west >= 360:
            return [-179.999, south, 179.999, north]
        return [(west + 180) % 360 - 180, south, (east + 180) % 360 - 180, north]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#182534"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#6f8b86"), 0.5))
        painter.setBrush(QColor("#364b50"))
        for polygon in self.land:
            path = QPainterPath()
            for ring in polygon:
                first = self.point(*ring[0][:2])
                path.moveTo(first)
                previous = first
                for point in ring[1:]:
                    current = self.point(*point[:2])
                    if abs(current.x() - previous.x()) > 180 * self.scale:
                        path.moveTo(current)
                    else:
                        path.lineTo(current)
                    previous = current
                path.closeSubpath()
            painter.drawPath(path)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#85bfff"), 2))
        for item in self.coverage:
            for part in Region(*item["bounds"]).parts():
                a = self.point(part.west, part.north)
                b = self.point(part.east, part.south)
                if b.x() < a.x():
                    b.setX(b.x() + 360 * self.scale)
                painter.drawRect(QRectF(a, b).normalized())
        if self.selected:
            painter.setBrush(QColor(114, 212, 174, 76))
            painter.setPen(QPen(QColor("#72d4ae"), 1.5))
            for part in self.selected.parts():
                a = self.point(part.west, part.north)
                b = self.point(part.east, part.south)
                if b.x() < a.x():
                    b.setX(b.x() + 360 * self.scale)
                painter.drawRect(QRectF(a, b).normalized())
        if self.first:
            painter.setBrush(QColor("#72d4ae"))
            painter.drawEllipse(self.point(*self.first), 3, 3)
        painter.setPen(QColor("#c3d2db"))
        painter.drawText(self.rect().adjusted(9, 0, -9, -7), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                         "Natural Earth")

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.pan_at = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self.coordinates(event.position())
            if self.first is None:
                self.selected, self.first = None, hit
            else:
                west, east = sorted((self.first[0], hit[0]))
                south, north = sorted((self.first[1], hit[1]))
                self.first = None
                if north > south and 0 < east - west < 360:
                    self.selected = Region((west + 180) % 360 - 180, south, (east + 180) % 360 - 180, north)
            self.update()

    def mouseMoveEvent(self, event):
        if self.pan_at is not None:
            self.fit_on_resize = False
            delta = event.position() - self.pan_at
            self.pan_at = event.position()
            self.center = ((self.center[0] - delta.x() / self.scale + 180) % 360 - 180,
                           min(90, max(-90, self.center[1] + delta.y() / self.scale)))
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.pan_at = None

    def wheelEvent(self, event):
        self.fit_on_resize = False
        self.span = min(360, max(0.00015, self.span * 1.22 ** (-event.angleDelta().y() / 120)))
        self.update()


class RegionPicker(QDialog):
    maplibre_available: bool | None = None

    DOWNLOADS = {
        "download": ("OpenStreetMap buildings", "Queries the public Overpass service for up to 400 km², in 2 km cells"),
        "elevation": ("Elevation tiles", "Mapzen Terrain Tiles, about 30 m"),
        "orthophoto": ("Orthophoto", "basemap.at aerial imagery, Sentinel-2 cloudless or a custom tile service"),
        "street": ("Street imagery", "Openly licensed Panoramax street-level photographs"),
    }

    def __init__(self, bounds, parent=None, *, coverage=(), intent=None, auto_osm=True):
        super().__init__(parent)
        self.setWindowTitle(f"Download {self.DOWNLOADS[intent][0].lower()}" if intent in self.DOWNLOADS
                            else "Choose project area")
        self.resize(800, 570)
        self.bounds = None
        self.action = None
        self.stack = QStackedWidget(self)
        self.software_map = SoftwareMap(bounds, coverage)
        self.stack.addWidget(self.software_map)
        self.web = None
        self.map_probe = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Click two corners, then use the map bounds, or enter coordinates below."))
        if coverage:
            summary = QLabel(f"{len(coverage)} raster footprints outlined in blue")
            summary.setToolTip("\n".join(f"{r['filename']}  {r['bounds']}" for r in coverage))
            layout.addWidget(summary)
        layout.addWidget(self.stack, 1)
        controls = QHBoxLayout()
        read_map = QPushButton("Use map bounds")
        read_map.clicked.connect(self.read_map)
        controls.addWidget(read_map)
        controls.addStretch()
        fallback = QPushButton("Use software map")
        fallback.clicked.connect(lambda: self.stack.setCurrentWidget(self.software_map))
        controls.addWidget(fallback)
        layout.addLayout(controls)
        fields = QGridLayout()
        self.fields = []
        for index, (label, maximum) in enumerate((("West", 180), ("South", 90), ("East", 180), ("North", 90))):
            spin = QDoubleSpinBox()
            spin.setDecimals(7)
            spin.setRange(-maximum, maximum)
            spin.setSingleStep(0.001)
            fields.addWidget(QLabel(label), 0, index)
            fields.addWidget(spin, 1, index)
            self.fields.append(spin)
        layout.addLayout(fields)
        self.load_bounds(bounds)
        self.error = QLabel()
        self.error.setStyleSheet("color: #f0ad76")
        layout.addWidget(self.error)
        self.auto_osm = QCheckBox("Download OpenStreetMap buildings when saving the area")
        self.auto_osm.setObjectName("autoOsm")
        self.auto_osm.setToolTip("Fetches buildings for the whole project area. Buildings already imported from "
                                 "CityGML or GeoJSON take precedence over overlapping OpenStreetMap footprints.")
        self.auto_osm.setChecked(auto_osm)
        self.auto_osm.setVisible(intent not in self.DOWNLOADS)
        layout.addWidget(self.auto_osm)
        footer = QHBoxLayout()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        footer.addStretch()
        select = QPushButton("Select buildings in area")
        select.clicked.connect(lambda: self.submit("select"))
        download = QToolButton()
        download.setObjectName("downloadMenu")
        download.setText("Download")
        download.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        download.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        menu = QMenu(download)
        for key, (label, tip) in self.DOWNLOADS.items():
            entry = menu.addAction(label + "…")
            entry.setToolTip(tip)
            entry.setStatusTip(tip)
            entry.triggered.connect(lambda checked=False, key=key: self.submit(key))
        menu.setToolTipsVisible(True)
        download.setMenu(menu)
        save = QPushButton("Save area")
        save.clicked.connect(lambda: self.submit("save"))
        buttons = [select, download, save]
        if intent in self.DOWNLOADS:
            primary = QPushButton(f"Download {self.DOWNLOADS[intent][0].lower()}")
            primary.setToolTip(self.DOWNLOADS[intent][1])
            primary.clicked.connect(lambda: self.submit(intent))
            primary.setProperty("primary", True)
            primary.setDefault(True)
            buttons.append(primary)
        else:
            save.setProperty("primary", True)
        for button in buttons:
            footer.addWidget(button)
        layout.addLayout(footer)
        if QGuiApplication.platformName() in {"offscreen", "minimal"} or self.maplibre_available is False:
            fallback.hide()
        elif self.maplibre_available:
            self.enable_maplibre(bounds)
        else:
            self.check_web_engine(bounds, fallback)

    def check_web_engine(self, bounds, fallback):
        # A failed Chromium sandbox check can abort its whole process. Probe separately.
        self.map_probe = QProcess(self)
        self.map_probe.setProgram(sys.executable)
        self.map_probe.setArguments(["-m", "terrablender.region_picker", "--probe"])

        def finish(code, status):
            if not self.isVisible():
                return
            ready = status == QProcess.ExitStatus.NormalExit and code == 0
            RegionPicker.maplibre_available = ready
            if ready:
                self.enable_maplibre(bounds)
            else:
                fallback.hide()

        self.map_probe.finished.connect(finish)
        self.finished.connect(lambda: self.map_probe.kill()
                              if self.map_probe.state() != QProcess.ProcessState.NotRunning else None)
        self.map_probe.start()

    def enable_maplibre(self, bounds):
        try:
            from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
            from PySide6.QtWebEngineWidgets import QWebEngineView
        except ImportError:
            return
        self.profile = QWebEngineProfile(self)
        self.web = QWebEngineView(self.stack)
        self.web.setPage(QWebEnginePage(self.profile, self.web))
        preferences = self.web.settings()
        preferences.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
        preferences.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        self.stack.addWidget(self.web)

        def loaded(ok):
            if not ok:
                return

            def use_ready(ready):
                if ready and self.isVisible():
                    if bounds:
                        self.web.page().runJavaScript(f"window.terraSetArea({json.dumps(bounds)})")
                    if self.software_map.coverage:
                        boxes = [r["bounds"] for r in self.software_map.coverage]
                        frame = self.software_map.frame.values()
                        self.web.page().runJavaScript(f"window.terraCoverage({json.dumps(boxes)}, {json.dumps(frame)})")
                    self.stack.setCurrentWidget(self.web)

            def check_ready():
                self.web.page().runJavaScript("Boolean(window.terraBlenderReady)", use_ready)

            QTimer.singleShot(400, self, check_ready)
            QTimer.singleShot(1700, self, check_ready)

        self.web.loadFinished.connect(loaded)
        self.web.renderProcessTerminated.connect(lambda *_: self.stack.setCurrentWidget(self.software_map))
        self.web.setUrl(QUrl.fromLocalFile(str(MAP_DIR / "index.html")))

    def load_bounds(self, values):
        if values and len(values) == 4:
            for field, value in zip(self.fields, values):
                field.setValue(value)

    def read_map(self):
        if self.web and self.stack.currentWidget() == self.web:
            self.web.page().runJavaScript("window.terraBounds()", self.load_bounds)
        else:
            self.load_bounds(self.software_map.bounds())

    def submit(self, action):
        try:
            self.bounds = Region(*(field.value() for field in self.fields)).values()
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.action = action
        self.accept()


def probe_maplibre() -> int:
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings

    app = QApplication([sys.argv[0]])
    profile = QWebEngineProfile()
    page = QWebEnginePage(profile, profile)
    settings = page.settings()
    settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
    settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
    page.renderProcessTerminated.connect(lambda *_: app.exit(1))
    poll = QTimer()
    poll.setInterval(250)

    def ready(loaded):
        if loaded:
            app.exit(0)

    poll.timeout.connect(lambda: page.runJavaScript("Boolean(window.terraBlenderReady)", ready))
    page.setUrl(QUrl.fromLocalFile(str(MAP_DIR / "index.html")))
    poll.start()
    QTimer.singleShot(7000, lambda: app.exit(1))
    return app.exec()


if __name__ == "__main__" and "--probe" in sys.argv:
    raise SystemExit(probe_maplibre())
