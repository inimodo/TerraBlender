"""Choose the project area on a top-down map of the project's data."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QMenu, QPushButton,
    QToolButton, QVBoxLayout,
)

from .area_map import BASEMAPS, DEFAULT_BASEMAP, AreaMap, TileLoader, project_layers
from .geo import Region
from .providers import OSM_LIMIT_KM2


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


class LayerLoader(QObject):
    """Prepares the project's map layers in a background thread."""

    ready = Signal(object)

    def start(self, project):
        def work():
            try:
                layers = project_layers(project)
            except Exception as error:      # a damaged file must not block choosing the area
                layers = {"error": str(error)}
            try:
                self.ready.emit(layers)
            except RuntimeError:
                pass
        threading.Thread(target=work, daemon=True).start()


def describe_area(bounds) -> tuple[str, float]:
    """"2.10 × 1.35 km · 2.84 km²" for WGS 84 bounds, and the area in km²."""
    from pyproj import Geod

    region = Region(*bounds)
    area = region.area_km2()
    geod = Geod(ellps="WGS84")
    middle = (region.south + region.north) / 2
    width = geod.inv(region.west, middle, region.east, middle)[2] / 1000
    height = geod.inv(region.west, region.south, region.west, region.north)[2] / 1000
    if area == float("inf"):
        return f"{width:,.0f} × {height:,.0f} km", area
    unit = "km" if max(width, height) >= 1 else "m"
    scale = 1 if unit == "km" else 1000
    return f"{width * scale:,.2f} × {height * scale:,.2f} {unit} · {area:,.2f} km²", area


class RegionPicker(QDialog):
    DOWNLOADS = {
        "download": ("OpenStreetMap buildings", (f"Queries the public Overpass service for up to {OSM_LIMIT_KM2:,} km², in 2 km "
                                                 "cells; large areas are imported part by part")),
        "map": ("OpenStreetMap map data", "Roads, railways, water, green areas, trees and street furniture"),
        "elevation": ("Elevation tiles", "Mapzen Terrain Tiles, about 30 m"),
        "orthophoto": ("Orthophoto", "basemap.at aerial imagery, Sentinel-2 cloudless or a custom tile service"),
        "street": ("Street imagery", "Openly licensed Panoramax street-level photographs"),
    }

    def __init__(self, bounds, parent=None, *, coverage=(), intent=None, auto_osm=True, project=None,
                 basemap=DEFAULT_BASEMAP):
        super().__init__(parent)
        self.setWindowTitle(f"Download {self.DOWNLOADS[intent][0].lower()}" if intent in self.DOWNLOADS
                            else "Choose project area")
        self.resize(980, 720)
        self.bounds = None
        self.action = None
        self.intent = intent
        self.tiles = TileLoader(project.file("cache/basemap")) if project else None
        self.map = AreaMap(bounds, self.tiles, self)
        layout = QVBoxLayout(self)
        hint = QLabel("Drag on the map to draw the area. Drag its edges, corners or inside to adjust it. "
                      "Right- or middle-drag pans, the wheel zooms.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        tools = QHBoxLayout()
        tools.addWidget(QLabel("Background"))
        self.basemap = QComboBox()
        self.basemap.setObjectName("basemap")
        for key, provider in BASEMAPS.items():
            self.basemap.addItem(provider["label"], key)
        self.basemap.setToolTip("Street maps are downloaded only when chosen and are cached in the project. "
                                "Project data (terrain, orthophotos, buildings, photos) is always shown.")
        self.basemap.currentIndexChanged.connect(lambda: self.map.set_basemap(self.basemap.currentData()))
        index = self.basemap.findData(basemap if project else "none")
        self.basemap.setCurrentIndex(max(0, index))
        self.map.set_basemap(self.basemap.currentData())
        self.basemap.setEnabled(project is not None)
        tools.addWidget(self.basemap)
        tools.addStretch()
        for label, slot in (("Fit area", self.map.fit_area), ("Fit project data", self.map.fit_project),
                            ("Whole world", self.map.fit_world)):
            button = QPushButton(label)
            button.clicked.connect(slot)
            tools.addWidget(button)
        layout.addLayout(tools)
        layout.addWidget(self.map, 1)
        self.legend = QLabel()
        self.legend.setObjectName("mapLegend")
        self.legend.setProperty("muted", True)
        layout.addWidget(self.legend)
        fields = QGridLayout()
        self.fields = []
        for index, (label, maximum) in enumerate((("West", 180), ("South", 90), ("East", 180), ("North", 90))):
            spin = QDoubleSpinBox()
            spin.setDecimals(7)
            spin.setRange(-maximum, maximum)
            spin.setSingleStep(0.001)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.fields_changed)
            fields.addWidget(QLabel(label), 0, index)
            fields.addWidget(spin, 1, index)
            self.fields.append(spin)
        read_map = QPushButton("Use visible map")
        read_map.setToolTip("Set the area to the part of the map that is shown")
        read_map.clicked.connect(self.use_visible)
        fields.addWidget(read_map, 1, 4)
        layout.addLayout(fields)
        self.size_label = QLabel()
        self.size_label.setObjectName("areaSize")
        layout.addWidget(self.size_label)
        self.error = QLabel()
        self.error.setStyleSheet("color: #f0ad76")
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        self.auto_osm = QCheckBox("Download OpenStreetMap buildings and map data when saving the area")
        self.auto_osm.setObjectName("autoOsm")
        self.auto_osm.setToolTip("Fetches buildings, roads, trees and street furniture for the whole project area through Overpass. Buildings already "
                                 "imported from CityGML or GeoJSON take precedence over overlapping OpenStreetMap "
                                 "footprints.")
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
        self.map.changed.connect(self.map_changed)
        self.load_bounds(bounds)
        self.show_size(bounds)
        self.loader = None
        if project is not None:
            self.map.loading = True
            self.loader = LayerLoader(self)
            self.loader.ready.connect(self.layers_ready)
            self.loader.start(project)
        self.finished.connect(lambda *_: self.tiles.close() if self.tiles else None)

    # ------------------------------------------------------------- state
    def layers_ready(self, layers):
        if "error" in layers:
            self.map.loading = False
            self.legend.setText(f"Project data could not be shown: {layers['error']}")
            self.map.update()
            return
        self.map.set_layers(layers)
        parts = []
        if layers.get("textures"):
            parts.append("terrain texture")
        if layers.get("count"):
            parts.append(f"{layers['count']:,} building footprints")
        if layers.get("coverage"):
            parts.append(f"{len(layers['coverage'])} raster outlines (blue)")
        if layers.get("photos") is not None:
            parts.append(f"{len(layers['photos']):,} street photos (dots)")
        self.legend.setText("Shown from the project: " + ", ".join(parts) if parts
                            else "The project has no map data yet. Choose a street map background to find the area.")

    def load_bounds(self, values):
        if values and len(values) == 4:
            for field, value in zip(self.fields, values):
                field.blockSignals(True)
                field.setValue(value)
                field.blockSignals(False)

    def current_bounds(self):
        return [field.value() for field in self.fields]

    def map_changed(self, bounds):
        if bounds:
            self.load_bounds(bounds)
        self.show_size(bounds or None)

    def fields_changed(self):
        try:
            self.map.set_bounds(self.current_bounds(), emit=False)
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.error.clear()
        self.show_size(self.current_bounds())

    def show_size(self, bounds):
        try:
            text, area = describe_area(bounds) if bounds else ("No area drawn", 0.0)
        except ValueError:
            text, area = "Invalid bounds", 0.0
        self.size_label.setText(text)
        large = area > OSM_LIMIT_KM2
        self.auto_osm.setEnabled(not large)
        self.auto_osm.setToolTip(
            f"Areas larger than {OSM_LIMIT_KM2:,} km² are saved without OpenStreetMap buildings." if large
            else "Fetches buildings, roads, trees and street furniture for the whole project area through Overpass. Buildings already imported from "
                 "CityGML or GeoJSON take precedence over overlapping OpenStreetMap footprints.")
        if large and self.intent not in self.DOWNLOADS:
            self.size_label.setText(text + f" · too large for OpenStreetMap buildings (at most {OSM_LIMIT_KM2:,} km²)")

    def read_map(self):
        """Take the area drawn on the map, or the visible map when none is drawn."""
        self.load_bounds(self.map.bounds() or self.map.visible_bounds())
        self.fields_changed()

    def use_visible(self):
        self.load_bounds(self.map.visible_bounds())
        self.fields_changed()

    def submit(self, action):
        try:
            self.bounds = Region(*(field.value() for field in self.fields)).values()
        except ValueError as error:
            self.error.setText(str(error))
            return
        area = Region(*self.bounds).area_km2()
        if action == "download" and area > OSM_LIMIT_KM2:
            self.error.setText(f"The area is {area:,.0f} km². OpenStreetMap buildings can be downloaded for areas "
                               f"up to {OSM_LIMIT_KM2:,} km². Draw a smaller area, or import a local extract "
                               "(for example from Geofabrik) as GeoJSON.")
            self.bounds = None
            return
        self.action = action
        self.accept()
