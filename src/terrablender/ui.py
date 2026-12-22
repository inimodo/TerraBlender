"""The TerraBlender desktop workspace."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import (
    QAbstractTableModel, QItemSelection, QItemSelectionModel, QModelIndex, QObject, QRunnable, QSettings,
    QSignalBlocker, QSize, Qt, QThreadPool, QTimer, QUrl, Signal,
)
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDockWidget, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
    QPushButton, QSizePolicy, QSplitter, QStackedWidget, QTabBar, QTableWidget, QTableWidgetItem, QToolBar,
    QToolButton, QTreeView, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)
import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union

from . import __version__, dialogs, theme
from .geo import Region, WGS84, local_geometry
from .heights import vertical_setting
from .project import JOB_LABELS, Project
from .providers import OSM_LIMIT_KM2, STRUCTURE_LABELS, structure_of
from .area_map import DEFAULT_BASEMAP
from .game_terrain import game_scale, signature, terrain_options
from .library import edit_file, edited_assets
from .library_panel import LibraryPanel
from .map_data import GROUPS, map_key
from .placement import PLACEMENT_PREFIX
from .placement_panel import PlacementPanel, placement_id
from .project_files import ProjectFilesPanel
from .region_picker import RegionPicker
from .street_imagery import ATTRIBUTION as STREET_ATTRIBUTION, area_km2
from .scene_sync import scene_is_current
from .system import background_flags, find_blender
from .terrain import TERRAIN_DETAIL, geographic_bounds
from .terrain_panel import TerrainPanel
from .theme import COLORS, dot, icon
from .viewport import STATUS_COLORS, SceneLoader, Viewport
from .workshop import BuildingWorkshop, input_mesh

PHOTO_RADIUS_M = 40.0


JOB_STATE_COLORS = {
    "queued": "#d79d49", "running": "#6aa8e8", "publishing": "#6aa8e8", "succeeded": "#69c694",
    "failed": "#e5696a", "cancelled": "#9ba7ba", "interrupted": "#e5696a",
}
STATUS_FILTERS = ["All statuses", "Pending", "Queued", "Processing", "Generated", "Source changed", "Failed",
                  "Cancelled", "Preview unavailable"]
MAX_RECENT = 8


def label(text, role=None, *, plain=True):
    widget = QLabel(text)
    if plain:
        widget.setTextFormat(Qt.TextFormat.PlainText)
    if role:
        widget.setProperty("role", role)
    return widget


def tool_button(icon_name, tooltip, callback=None, *, text=None, checkable=False):
    widget = QToolButton()
    widget.setIcon(icon(icon_name))
    widget.setIconSize(QSize(18, 18))
    widget.setToolTip(tooltip)
    widget.setAutoRaise(True)
    widget.setCheckable(checkable)
    if text:
        widget.setText(text)
        widget.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    if callback:
        widget.clicked.connect(callback)
    return widget


def push_button(text, callback=None, *, primary=False, icon_name=None):
    widget = QPushButton(text)
    if primary:
        widget.setProperty("primary", True)
    if icon_name:
        widget.setIcon(icon(icon_name, accent=primary))
    if callback:
        widget.clicked.connect(callback)
    return widget


def natural_key(text):
    return [(0, int(part), "") if part.isdigit() else (1, 0, part.casefold())
            for part in re.split(r"(\d+)", text) if part]


LAYOUT_VERSION = 2          # raised when panels are added, so that older saved layouts are not restored


class BuildingModel(QAbstractTableModel):
    """The building list as a virtual model: only visible rows are drawn, so 100,000+ buildings stay fast."""

    HEADERS = ("Building", "Status")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list[dict] = []
        self.position: dict[str, int] = {}
        self.search_text: dict[str, str] = {}
        self.sort_keys: dict[str, list] = {}
        self.sort_column, self.sort_order = 0, Qt.SortOrder.AscendingOrder

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 2

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.HEADERS[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = self.rows[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return (row["name"].strip() or row["external_id"]) if index.column() == 0 else row["display_status"]
        if role == Qt.ItemDataRole.UserRole:
            return row["id"]
        if role == Qt.ItemDataRole.DecorationRole and index.column() == 1:
            return dot(STATUS_COLORS[row["display_status"]])
        if role == Qt.ItemDataRole.ToolTipRole and index.column() == 0:
            return f"{row['provider']} / {row['external_id']}"
        return None

    def text_of(self, row):
        identity = row["id"]
        if identity not in self.search_text:
            properties = json.loads(row["properties"]) if row["properties"] else {}
            street = str(properties.get("addr:street") or properties.get("street") or "")
            self.search_text[identity] = f"{row['name']} {street} {row['external_id']}".casefold()
        return self.search_text[identity]

    def set_rows(self, buildings, query="", status=None):
        self.beginResetModel()
        rows = [row for row in buildings if (not status or row["display_status"] == status)
                and (not query or query in self.text_of(row))]
        self.rows = rows
        self.order_rows()
        self.endResetModel()

    def order_rows(self):
        if self.sort_column == 0:
            def key(row):
                if row["id"] not in self.sort_keys:
                    self.sort_keys[row["id"]] = natural_key(row["name"])
                return self.sort_keys[row["id"]]
        else:
            def key(row):
                return row["display_status"]
        self.rows.sort(key=key, reverse=self.sort_order == Qt.SortOrder.DescendingOrder)
        self.position = {row["id"]: index for index, row in enumerate(self.rows)}

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        self.layoutAboutToBeChanged.emit()
        self.sort_column, self.sort_order = column, order
        self.order_rows()
        self.layoutChanged.emit()


class SceneSignals(QObject):
    ready = Signal(object, object, object)
    progress = Signal(str)


class LoadScene(QRunnable):
    def __init__(self, project, revision, loader, signals):
        super().__init__()
        # The window owns the signal object, so it outlives this runnable.
        self.setAutoDelete(False)
        self.project, self.revision, self.loader, self.signals = project, revision, loader, signals

    def run(self):
        try:
            result = self.loader.read(self.project, self.signals.progress.emit), None
        except Exception as error:
            result = None, str(error)
        try:
            self.signals.ready.emit(self.revision, *result)
        except RuntimeError:
            pass  # The window closed while the scene was loading.


class MainWindow(QMainWindow):
    def __init__(self, project_path=None):
        super().__init__()
        self.setWindowTitle("TerraBlender")
        self.setWindowIcon(theme.app_icon())
        self.resize(1480, 920)
        self.setMinimumSize(900, 600)
        self.setDockOptions(QMainWindow.DockOption.AllowTabbedDocks)
        self.preferences = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "TerraBlender", "TerraBlender")
        self.project = None
        self.scene = None
        self.selected = set()
        self.buildings = {}
        self.jobs = {}
        self.projects_running = {}
        self.worker_failures = set()
        self.job_signature = None
        self.scene_revision = None
        self.scene_task = None
        self.dismissed_notice = self.dismissed_ground = None
        self.scene_loader = SceneLoader()
        self.scene_signals = SceneSignals(self)
        self.scene_signals.ready.connect(self.scene_loaded)
        self.scene_signals.progress.connect(lambda message: self.statusBar().showMessage(message))
        self.last_scene_load = 0.0
        self.scene_duration = 0.0
        self.output_by_building = {}
        self.workshop_key = None
        self.selected_object = None     # the placed asset that is selected in the output
        self.edits_checked, self.edits_tried = 0.0, {}
        self.auto_done = set()
        self.thread_pool = QThreadPool(self)
        self.thread_pool.setMaxThreadCount(1)

        self.create_actions()
        self.create_menus()
        self.create_toolbar()
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.welcome = self.welcome_page()
        self.stack.addWidget(self.welcome)
        self.stack.addWidget(self.workspace())
        self.update_recent_menu()
        self.buildings_dock = self.dock("Buildings", self.inspector(), Qt.DockWidgetArea.RightDockWidgetArea)
        self.jobs_dock = self.dock("Jobs", self.queue_panel(), Qt.DockWidgetArea.BottomDockWidgetArea)
        self.files_panel = ProjectFilesPanel()
        self.files_panel.building_requested.connect(self.show_building)
        self.files_dock = self.dock("Project Files", self.files_panel, beside=self.buildings_dock)
        self.buildings_dock.raise_()
        self.workshop = BuildingWorkshop()
        self.workshop.settings_changed.connect(self.save_generation_settings)
        self.workshop.workshop_changed.connect(self.save_workshop_state)
        self.workshop.generate_requested.connect(self.generate_from_workshop)
        self.terrain_panel = TerrainPanel()
        self.terrain_panel.generate_requested.connect(lambda options: self.enqueue("generate_terrain", {"options": options}))
        self.terrain_panel.options_changed.connect(self.save_terrain_options)
        self.terrain_panel.scale_changed.connect(self.save_scale)
        self.terrain_panel.material_changed.connect(self.change_ground_material)
        self.library_panel = LibraryPanel()
        self.library_panel.asset_requested.connect(lambda payload: self.enqueue("library_asset", payload))
        self.library_panel.edit_requested.connect(self.edit_in_blender)
        self.library_panel.library_changed.connect(self.request_sync)
        self.placement_panel = PlacementPanel()
        self.placement_panel.compile_requested.connect(lambda plan: self.enqueue("update_plan", {"plan": plan}))
        self.placement_panel.placement_changed.connect(self.request_sync)
        self.placement_panel.failed.connect(lambda text: self.statusBar().showMessage(text, 10000))
        # The order of the tabs is the order of the work.
        self.terrain_dock = self.dock("Terrain", self.terrain_panel, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.workshop_dock = self.dock("Building", self.workshop, beside=self.terrain_dock)
        self.library_dock = self.dock("Assets", self.library_panel, beside=self.workshop_dock)
        self.placement_dock = self.dock("Placement", self.placement_panel, beside=self.library_dock)
        self.tool_docks = {"terrain": self.terrain_dock, "buildings": self.workshop_dock, "library": self.library_dock,
                           "place": self.placement_dock}
        for panel in (self.terrain_panel, self.library_panel, self.placement_panel):
            panel.job.cancel_requested.connect(self.cancel_job)
        self.terrain_dock.raise_()
        self.view_menu.addSeparator()
        self.view_menu.addAction(self.terrain_dock.toggleViewAction())
        self.view_menu.addAction(self.workshop_dock.toggleViewAction())
        self.view_menu.addAction(self.library_dock.toggleViewAction())
        self.view_menu.addAction(self.placement_dock.toggleViewAction())
        self.view_menu.addAction(self.buildings_dock.toggleViewAction())
        self.view_menu.addAction(self.files_dock.toggleViewAction())
        self.view_menu.addAction(self.jobs_dock.toggleViewAction())
        self.create_status_bar()
        saved_speed = float(self.preferences.value("view/fly_speed", 0) or 0)
        for view in (self.source, self.output):
            view.picked.connect(self.select_in_view)
            view.fly_speed_changed.connect(self.share_fly_speed)
            if saved_speed > 0:
                view.set_fly_speed(saved_speed)
        self.source.photo_picked.connect(lambda photo: dialogs.photo_dialog(self, self.project, photo))
        self.source.camera_changed.connect(lambda camera: self.sync_camera(self.output, camera))
        self.output.camera_changed.connect(lambda camera: self.sync_camera(self.source, camera))
        self.restore_layout()
        self.update_actions()
        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(600)
        self.poll_timer.timeout.connect(self.refresh)
        self.poll_timer.start()
        if project_path:
            self.guarded(lambda: self.set_project(Project.open(project_path)))

    # ----------------------------------------------------------------- layout
    def action(self, text, callback, icon_name=None, shortcut=None, tip=None):
        action = QAction(text, self)
        if icon_name:
            action.setIcon(icon(icon_name))
        if shortcut:
            action.setShortcut(shortcut)
        if tip:
            action.setStatusTip(tip)
            action.setToolTip(tip)
        action.triggered.connect(lambda checked=False: callback())
        return action

    def create_actions(self):
        key = QKeySequence.StandardKey
        self.new_action = self.action("New project…", self.new_project, "new", key.New, "Create a project in an empty folder")
        self.open_action = self.action("Open project…", self.open_project, "open", key.Open, "Open an existing project")
        self.area_action = self.action("Choose area…", self.choose_area, "area", "Ctrl+M",
                                       "Choose the project area or download open data")
        self.import_buildings_action = self.action("Buildings or CityGML…", lambda: self.import_dialog("import_buildings"),
                                                   "buildings", "Ctrl+I", "Import GeoJSON footprints or CityGML")
        self.import_elevation_action = self.action("Elevation GeoTIFF…", lambda: self.import_dialog("import_raster", "elevation"),
                                                   "terrain", None, "Import elevation rasters in metres")
        self.import_photo_action = self.action("Orthophoto GeoTIFF…", lambda: self.import_dialog("import_raster", "orthoimage"),
                                               "photo", None, "Import aerial imagery")
        self.download_actions = {
            intent: self.action(label + "…", lambda intent=intent: self.choose_area(intent), icon_name, None, tip)
            for intent, (label, tip), icon_name in zip(RegionPicker.DOWNLOADS, RegionPicker.DOWNLOADS.values(),
                                                         ("buildings", "map", "terrain", "photo", "camera"))}
        self.attribution_action = self.action("Data sources and attribution…", self.show_attributions, "source",
                                              None, "Providers, licences and required attributions")
        self.settings_action = self.action("Project settings…", self.edit_settings, "settings", "Ctrl+,",
                                           "Processing, terrain detail and material defaults")
        self.generate_action = self.action("Generate selected…", lambda: self.generation_dialog("all"), "generate",
                                           "Ctrl+G", "Generate the selected buildings")
        self.stage_actions = {stage: self.action(f"Regenerate {name.lower()}…",
                                                 lambda stage=stage: self.generation_dialog(stage), "regenerate")
                              for stage, name in (("geometry", "Geometry"), ("materials", "Materials"),
                                                  ("details", "Façade details"),
                                                  ("photos", "Photographic façades"))}
        self.assemble_action = self.action("Rebuild Blender scene", lambda: self.enqueue("assemble", {}), "assemble", "Ctrl+B",
                                           "Write output/city.blend from scratch. Normally it is kept up to date by itself; a rebuild "
                                           "drops your own additions to the file")
        self.open_scene_action = self.action("Open city.blend in Blender", self.open_scene, "export", None,
                                             "Open the automatically updated scene")
        self.tool_actions = {
            "terrain": self.action("Terrain", lambda: self.show_tool("terrain"), "terrain", "Ctrl+1", "Create the terrain and set the game scale"),
            "buildings": self.action("Buildings", lambda: self.show_tool("buildings"), "buildings", "Ctrl+2",
                                     "Generate houses, bridges and other large structures"),
            "library": self.action("Assets", lambda: self.show_tool("library"), "library", "Ctrl+3",
                                   "Create and manage cars, lamps, trees and other objects"),
            "place": self.action("Placement", lambda: self.show_tool("place"), "place", "Ctrl+4", "Place assets with a placement plan")}
        self.rebuild_terrain_action = self.action("Resample elevation data", lambda: self.enqueue("rebuild_terrain", {}),
                                                  "terrain", None, "Read the source rasters again at the current detail")
        self.heights_action = self.action("Align building heights…", self.align_heights, "layers", None,
                                          "Choose the height reference of CityGML buildings")
        self.copy_blend_action = self.action("Save city.blend as…", self.copy_blend, "export")
        self.copy_glb_action = self.action("Save selected building GLB as…", self.copy_glb, "export")
        self.files_action = self.action("Show project files", self.show_project_files, "folder")
        self.select_all_action = self.action("Select listed buildings", self.select_listed, "select", key.SelectAll)
        self.clear_selection_action = self.action("Clear selection", lambda: self.select_in_view(None, False))
        self.frame_action = self.action("Frame project", self.frame_views, "frame", "Home", "Frame the project from above")
        self.link_action = QAction(icon("link"), "Link cameras", self)
        self.link_action.setCheckable(True)
        self.link_action.setChecked(True)
        self.link_action.setToolTip("Move both views together")
        self.layer_actions = {}
        for layer, text in (("terrain", "Show terrain"), ("imagery", "Show orthophoto"), ("buildings", "Show buildings"),
                            ("assets", "Show placed assets"), ("photos", "Show street photos")):
            action = QAction(text, self)
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(lambda visible, layer=layer: self.set_layer(layer, visible))
            self.layer_actions[layer] = action
        self.quit_action = self.action("Exit", self.close, None, key.Quit)
        self.about_action = self.action("About TerraBlender", self.about, "info")
        self.docs_action = self.action("Documentation", lambda: QDesktopServices.openUrl(
            QUrl("https://github.com/inimodo/TerraBlender#readme")), None)
        self.logs_action = self.action("Open worker log", self.open_worker_log, "log")

    def create_menus(self):
        bar = self.menuBar()
        files = bar.addMenu("&File")
        files.addActions([self.new_action, self.open_action])
        self.recent_menu = files.addMenu("Open recent")
        files.addSeparator()
        files.addAction(self.settings_action)
        files.addAction(self.files_action)
        files.addSeparator()
        files.addActions([self.copy_blend_action, self.copy_glb_action])
        files.addSeparator()
        files.addAction(self.quit_action)
        data = bar.addMenu("&Data")
        data.addAction(self.area_action)
        data.addSeparator()
        data.addActions([self.import_buildings_action, self.import_elevation_action, self.import_photo_action])
        data.addSeparator()
        downloads = data.addMenu(icon("download"), "Download open data")
        downloads.addActions(list(self.download_actions.values()))
        data.addSeparator()
        data.addAction(self.attribution_action)
        data.addSeparator()
        data.addActions([self.heights_action, self.rebuild_terrain_action])
        build = bar.addMenu("&Generate")
        build.addActions(list(self.tool_actions.values()))
        build.addSeparator()
        build.addAction(self.generate_action)
        build.addActions(list(self.stage_actions.values()))
        build.addSeparator()
        build.addActions([self.open_scene_action, self.assemble_action])
        self.view_menu = bar.addMenu("&View")
        self.view_menu.addActions([self.frame_action, self.link_action])
        self.view_menu.addSeparator()
        self.view_menu.addActions(list(self.layer_actions.values()))
        self.view_menu.addSeparator()
        self.view_menu.addActions([self.select_all_action, self.clear_selection_action])
        help_menu = bar.addMenu("&Help")
        help_menu.addActions([self.docs_action, self.attribution_action, self.logs_action])
        help_menu.addSeparator()
        help_menu.addAction(self.about_action)
        self.update_recent_menu()

    def create_toolbar(self):
        toolbar = QToolBar("Main toolbar")
        toolbar.setObjectName("mainToolbar")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        brand = QLabel()
        brand.setPixmap(theme.app_icon().pixmap(QSize(22, 22)))
        brand.setContentsMargins(4, 0, 6, 0)
        toolbar.addWidget(brand)
        self.project_name = label("No project", "heading")
        self.project_name.setContentsMargins(0, 0, 12, 0)
        toolbar.addWidget(self.project_name)
        toolbar.addSeparator()
        toolbar.addAction(self.new_action)
        toolbar.addAction(self.open_action)
        toolbar.addSeparator()
        toolbar.addAction(self.area_action)
        self.import_button = QToolButton()
        self.import_button.setText("Import")
        self.import_button.setIcon(icon("import"))
        self.import_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.import_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.import_button)
        menu.addActions([self.import_buildings_action, self.import_elevation_action, self.import_photo_action])
        self.import_button.setMenu(menu)
        toolbar.addWidget(self.import_button)
        self.download_button = QToolButton()
        self.download_button.setText("Download")
        self.download_button.setIcon(icon("download"))
        self.download_button.setToolTip("Download open buildings, elevation, orthophotos or street imagery")
        self.download_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.download_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        download_menu = QMenu(self.download_button)
        download_menu.addActions(list(self.download_actions.values()))
        self.download_button.setMenu(download_menu)
        toolbar.addWidget(self.download_button)
        toolbar.addSeparator()
        # The tools in the order of the work: terrain first, then buildings, then small objects.
        for action in self.tool_actions.values():
            toolbar.addAction(action)
        toolbar.addSeparator()
        self.toolbar_generate = QToolButton()
        self.toolbar_generate.setObjectName("primaryTool")
        self.toolbar_generate.setDefaultAction(self.generate_action)
        self.toolbar_generate.setText("Generate")
        self.toolbar_generate.setIcon(icon("generate", accent=True))
        self.toolbar_generate.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.addWidget(self.toolbar_generate)
        self.export_button = QToolButton()
        self.export_button.setText("Export")
        self.export_button.setIcon(icon("export"))
        self.export_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.export_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.export_button)
        menu.addActions([self.open_scene_action, self.copy_blend_action, self.copy_glb_action, self.assemble_action])
        menu.addSeparator()
        menu.addAction(self.files_action)
        self.export_button.setMenu(menu)
        toolbar.addWidget(self.export_button)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        toolbar.addAction(self.settings_action)

    def welcome_page(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.addStretch(1)
        row = QHBoxLayout()
        row.addStretch(1)
        card = QFrame()
        card.setObjectName("welcomeCard")
        card.setFixedWidth(560)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(32, 30, 32, 28)
        layout.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(theme.app_icon().pixmap(QSize(72, 72)))
        layout.addWidget(logo)
        layout.addWidget(label("TerraBlender", "title"))
        layout.addWidget(label("Turn open geographic data into an editable, georeferenced Blender scene. "
                               "Each project keeps its sources, cache, assets and output together in one folder.",
                               "muted"))
        layout.itemAt(layout.count() - 1).widget().setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(push_button("New project…", self.new_project, primary=True, icon_name="new"))
        buttons.addWidget(push_button("Open project…", self.open_project, icon_name="open"))
        buttons.addStretch()
        layout.addSpacing(6)
        layout.addLayout(buttons)
        layout.addSpacing(10)
        layout.addWidget(label("RECENT PROJECTS", "section"))
        self.recent_list = QListWidget()
        self.recent_list.setObjectName("recent")
        self.recent_list.setMinimumHeight(170)
        self.recent_list.itemActivated.connect(lambda item: self.open_path(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.recent_list)
        self.no_recent = label("Projects you open appear here.", "faint")
        layout.addWidget(self.no_recent)
        blender = find_blender()
        status = label(f"Blender · {blender}" if blender else
                       "Blender was not found. Install Blender 4.3 or later or set TERRABLENDER_BLENDER.",
                       "faint" if blender else "muted")
        status.setWordWrap(True)
        layout.addWidget(status)
        row.addWidget(card)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(2)
        return page

    def workspace(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 4, 4)
        layout.setSpacing(8)
        self.notice = QFrame()
        self.notice.setObjectName("notice")
        notice_layout = QHBoxLayout(self.notice)
        notice_layout.setContentsMargins(10, 6, 6, 6)
        warning = QLabel()
        warning.setPixmap(icon("warning").pixmap(QSize(18, 18)))
        notice_layout.addWidget(warning)
        self.notice_text = label("")
        self.notice_text.setWordWrap(True)
        notice_layout.addWidget(self.notice_text, 1)
        self.notice_button = push_button("Align heights…", lambda: self.notice_action())
        self.notice_action = self.align_heights
        notice_layout.addWidget(self.notice_button)
        dismiss = tool_button("close", "Dismiss", self.dismiss_notice)
        notice_layout.addWidget(dismiss)
        self.notice.hide()
        layout.addWidget(self.notice)
        canvases = QSplitter(Qt.Orientation.Horizontal)
        canvases.setChildrenCollapsible(False)
        self.source = Viewport(source=True)
        self.output = Viewport(source=False)
        canvases.addWidget(self.viewport_panel("Source", "Collected input data", self.source))
        canvases.addWidget(self.viewport_panel("Output", "Generated world", self.output))
        canvases.setSizes([600, 600])
        layout.addWidget(canvases, 1)
        return page

    def viewport_panel(self, name, description, view):
        frame = QFrame()
        frame.setObjectName("viewPanel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        header = QFrame()
        header.setObjectName("panelHeader")
        bar = QHBoxLayout(header)
        bar.setContentsMargins(12, 5, 6, 5)
        bar.setSpacing(6)
        bar.addWidget(label(name, "heading"))
        caption = label(description, "faint")
        bar.addWidget(caption, 1)
        if not view.source:
            self.scene_dot, self.scene_status = QLabel(), label("", "muted")
            bar.addWidget(self.scene_dot)
            bar.addWidget(self.scene_status)
        layers = tool_button("layers", "Layers")
        layers.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(layers)
        layers_available = (("terrain", "Elevation"), ("imagery", "Orthophoto"), ("buildings", "Building shapes"),
                            *((key, text) for key, (text, _) in GROUPS.items()), ("photos", "Street photos"),
                            ("area", "Project area")) if view.source else \
            (("terrain", "Terrain"), ("imagery", "Terrain textures"), ("buildings", "Buildings"), ("assets", "Placed assets"))
        for layer, text in layers_available:
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(lambda visible, layer=layer, view=view: view.set_layer(layer, visible))
        layers.setMenu(menu)
        bar.addWidget(layers)
        bar.addWidget(tool_button("frame", "Frame the project from above",
                                  lambda: view.frame(self.scene.bounds if self.scene else None)))
        layout.addWidget(header)
        layout.addWidget(view, 1)
        return frame

    def dock(self, title, widget, area=None, beside=None):
        dock = QDockWidget(title, self)
        dock.setObjectName(f"{title.lower().replace(' ', '_')}Dock")
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                         | QDockWidget.DockWidgetFeature.DockWidgetClosable
                         | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        dock.setWidget(widget)
        if beside is not None:
            self.tabifyDockWidget(beside, dock)
        else:
            self.addDockWidget(area, dock)
        return dock

    def inspector(self):
        widget = QWidget()
        widget.setMinimumWidth(280)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search name, street or ID")
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setClearButtonEnabled(True)
        # Filter after typing pauses, so each keystroke does not rescan a large project.
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(180)
        self.search_timer.timeout.connect(self.rebuild_building_list)
        self.search.textChanged.connect(lambda: self.search_timer.start())
        filters.addWidget(self.search, 1)
        self.status_filter = QComboBox()
        self.status_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.status_filter.addItems(STATUS_FILTERS)
        self.status_filter.setToolTip("Filter by generation status")
        self.status_filter.currentIndexChanged.connect(self.rebuild_building_list)
        filters.addWidget(self.status_filter)
        layout.addLayout(filters)
        self.building_model = BuildingModel(self)
        self.building_list = QTreeView()
        self.building_list.setModel(self.building_model)
        self.building_list.setAccessibleName("Project buildings")
        self.building_list.setRootIsDecorated(False)
        self.building_list.setUniformRowHeights(True)
        self.building_list.setAlternatingRowColors(True)
        self.building_list.setSortingEnabled(True)
        self.building_list.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.building_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.building_list.header().setStretchLastSection(False)
        self.building_list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.building_list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.building_list.selectionModel().selectionChanged.connect(self.select_from_list)
        layout.addWidget(self.building_list, 3)
        row = QHBoxLayout()
        self.list_summary = label("", "faint")
        row.addWidget(self.list_summary, 1)
        row.addWidget(push_button("Select listed", self.select_listed))
        layout.addLayout(row)
        layout.addWidget(label("PROPERTIES", "section"))
        self.properties = QTreeWidget()
        self.properties.setAccessibleName("Selection metadata and provenance")
        self.properties.setHeaderHidden(True)
        self.properties.setColumnCount(2)
        self.properties.setRootIsDecorated(False)
        self.properties.setWordWrap(True)
        self.properties.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.properties.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.properties.header().setStretchLastSection(True)
        self.properties.setMinimumHeight(120)
        layout.addWidget(self.properties, 2)
        self.generate_button = push_button("Generate selected", lambda: self.generation_dialog("all"),
                                           primary=True, icon_name="generate")
        layout.addWidget(self.generate_button)
        self.stage_button = push_button("Regenerate stage", icon_name="regenerate")
        stages = QMenu(self.stage_button)
        stages.addActions(list(self.stage_actions.values()))
        self.stage_button.setMenu(stages)
        layout.addWidget(self.stage_button)
        return widget

    def queue_panel(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setSpacing(4)
        header = QHBoxLayout()
        self.queue_summary = label("No jobs", "faint")
        header.addWidget(self.queue_summary, 1)
        self.pause_button = tool_button("pause", "Pause or resume the queue", self.toggle_queue, text="Pause queue")
        self.cancel_button = tool_button("cancel", "Cancel the selected job", lambda: self.job_action("cancel"), text="Cancel")
        self.retry_button = tool_button("retry", "Run the selected job again", lambda: self.job_action("retry"), text="Retry")
        self.log_button = tool_button("log", "Show the job log", lambda: self.job_action("log"), text="Log")
        for control in (self.pause_button, self.cancel_button, self.retry_button, self.log_button):
            header.addWidget(control)
        layout.addLayout(header)
        self.queue = QTableWidget(0, 6)
        self.job_rows = []
        self.queue.setHorizontalHeaderLabels(["Job", "Building", "Status", "Progress", "Device", "Started"])
        self.queue.setAlternatingRowColors(True)
        self.queue.setShowGrid(False)
        self.queue.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.queue.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue.verticalHeader().hide()
        self.queue.verticalHeader().setDefaultSectionSize(26)
        self.queue.horizontalHeader().setHighlightSections(False)
        self.queue.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.queue.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.queue.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.queue.itemSelectionChanged.connect(self.update_actions)
        self.queue.cellDoubleClicked.connect(lambda *_: self.job_action("log"))
        layout.addWidget(self.queue)
        return widget

    def create_status_bar(self):
        status = self.statusBar()
        status.setSizeGripEnabled(False)
        self.renderer_badge = label("", "faint")
        self.crs_badge = label("No project")
        self.crs_badge.setObjectName("badge")
        self.terrain_badge = label("")
        self.terrain_badge.setObjectName("badge")
        self.terrain_badge.hide()
        self.status_counts = label("")
        self.status_counts.setObjectName("badge")
        self.status_counts.hide()
        for widget in (self.renderer_badge, self.terrain_badge, self.crs_badge, self.status_counts):
            status.addPermanentWidget(widget)
        status.showMessage("Create or open a project to begin.")

    def restore_layout(self):
        geometry = self.preferences.value("window/geometry")
        state = self.preferences.value("window/state")
        if geometry is not None:
            self.restoreGeometry(geometry)
        # A layout saved by a version with other panels does not fit and is ignored.
        if state is None or not self.restoreState(state, LAYOUT_VERSION):
            self.resizeDocks([self.terrain_dock, self.buildings_dock], [370, 330], Qt.Orientation.Horizontal)
            self.resizeDocks([self.jobs_dock], [190], Qt.Orientation.Vertical)

    def showEvent(self, event):
        super().showEvent(event)
        theme.style_window(self)
        QTimer.singleShot(0, self.hide_stray_tab_bars)

    def hide_stray_tab_bars(self):
        """Qt leaves the tab bars of earlier dock layouts visible; only the newest one of each group is in use."""
        seen = set()
        for bar in reversed(self.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly)):
            titles = {bar.tabText(index) for index in range(bar.count())}
            if titles <= seen:
                bar.hide()
            seen |= titles

    def closeEvent(self, event):
        self.preferences.setValue("window/geometry", self.saveGeometry())
        self.preferences.setValue("window/state", self.saveState(LAYOUT_VERSION))
        for view in (self.source, self.output):
            view.release_flight()
        self.scene_loader.close()
        super().closeEvent(event)

    # --------------------------------------------------------------- projects
    def guarded(self, callback):
        try:
            return callback()
        except (ValueError, OSError, RuntimeError) as error:
            QMessageBox.warning(self, "TerraBlender", str(error))
            return None

    def recent_projects(self):
        values = self.preferences.value("recent", []) or []
        values = [values] if isinstance(values, str) else list(values)
        return [path for path in values if (Path(path) / "project.db").is_file()]

    def remember(self, project):
        paths = [str(project.path)] + [path for path in self.recent_projects() if path != str(project.path)]
        self.preferences.setValue("recent", paths[:MAX_RECENT])
        self.update_recent_menu()

    def update_recent_menu(self):
        paths = self.recent_projects()
        self.recent_menu.clear()
        for path in paths:
            self.recent_menu.addAction(icon("folder"), path, lambda path=path: self.open_path(path))
        self.recent_menu.setEnabled(bool(paths))
        if hasattr(self, "recent_list"):
            self.recent_list.clear()
            for path in paths:
                item = QListWidgetItem(icon("folder"), f"{Path(path).name}\n{path}")
                item.setData(Qt.ItemDataRole.UserRole, path)
                item.setToolTip(path)
                self.recent_list.addItem(item)
            self.recent_list.setVisible(bool(paths))
            self.no_recent.setVisible(not paths)

    def open_path(self, path):
        self.guarded(lambda: self.set_project(Project.open(path)))

    def new_project(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose an empty folder for the new project")
        if directory:
            self.guarded(lambda: self.set_project(Project.create(directory)))

    def open_project(self):
        directory = QFileDialog.getExistingDirectory(self, "Open a TerraBlender project folder")
        if directory:
            self.open_path(directory)

    def set_project(self, project):
        self.project, self.scene = project, None
        name = project.settings()["name"]
        self.project_name.setText(name)
        self.setWindowTitle(f"{name} · TerraBlender")
        self.scene_revision, self.job_signature = None, None
        self.dismissed_notice = self.dismissed_ground = None
        self.selected.clear()
        self.buildings.clear()
        self.output_by_building = {}
        self.workshop_key = None
        self.auto_done = set()
        settings = project.settings()
        self.workshop.set_values(settings.get("generation", {}), settings.get("workshop", {}))
        self.workshop.set_building(None)
        self.search.clear()
        self.notice.hide()
        self.selected_object = None
        self.edits_checked, self.edits_tried = 0.0, {}
        for view in (self.source, self.output):
            view.set_scene([], {}, None)
        self.output.set_scale(game_scale(settings))
        self.terrain_panel.set_values(terrain_options(project), game_scale(settings))
        self.library_panel.set_project(project)
        self.placement_panel.set_project(project)
        self.source.set_photos([], None)
        self.source.set_area(None)
        self.stack.setCurrentIndex(1)
        self.crs_badge.setText(f"{project.settings()['crs']} · metres" if project.settings()["crs"]
                               else "CRS set on first import")
        self.statusBar().showMessage(f"Opened {project.path}", 6000)
        self.remember(project)
        self.rebuild_building_list()
        self.files_panel.set_project(project)
        self.worker_failures.discard(project.path)
        # The scene follows the project; a failed update is left for the user to retry.
        last = next((job for job in project.jobs() if job["kind"] in {"sync_scene", "assemble"}), None)
        if not (last and last["state"] == "failed") and not scene_is_current(project):
            project.request_sync()
        self.refresh()
        if any(job["state"] in {"running", "publishing"} for job in self.jobs.values()):
            self.ensure_worker()

    def share_fly_speed(self, speed):
        for view in (self.source, self.output):
            view.set_fly_speed(speed)
        self.preferences.setValue("view/fly_speed", speed)

    # ----------------------------------------------------------------- tools
    def show_tool(self, name):
        dock = self.tool_docks[name]
        dock.show()
        dock.raise_()

    def request_sync(self):
        """The generated world changed: update output/city.blend in the background."""
        if self.project:
            self.worker_failures.discard(self.project.path)
            self.guarded(self.project.request_sync)
            self.refresh()

    def cancel_job(self, job_id):
        self.guarded(lambda: self.project.cancel(job_id))
        self.refresh()

    def save_terrain_options(self, options):
        if self.project:
            self.guarded(lambda: self.project.mutate_settings(lambda data: data.__setitem__("terrain_tool", options)))
            self.update_terrain_panel()

    def save_scale(self, scale):
        if self.project:
            self.guarded(lambda: self.project.mutate_settings(lambda data: data.__setitem__("game_scale", scale)))
            self.output.set_scale(scale)
            if self.project.state("game_terrain") or self.project.state("scene"):
                self.request_sync()

    def change_ground_material(self, key, own):
        """Save how one ground material is made and update the terrain; only this material is created again."""
        def change(settings):
            chosen = {**settings.get("ground_materials", {}), key: own}
            settings["ground_materials"] = {name: value for name, value in chosen.items() if value}
        if self.project:
            self.guarded(lambda: self.project.mutate_settings(change))
            self.enqueue("generate_terrain", {"options": self.terrain_panel.values()})
            self.update_terrain_panel()

    def update_terrain_panel(self):
        record = self.project.state("game_terrain")
        options = terrain_options(self.project)
        outdated = bool(record and record.get("signature") and record["signature"] != signature(self.project, options))
        self.terrain_panel.set_context(self.project.settings(), self.scene.terrain_tiles if self.scene else [], record, outdated,
                                       map_key(self.project) is not None)
        self.terrain_panel.set_materials(self.project)

    def edit_in_blender(self, asset):
        blender = find_blender()
        if not blender:
            QMessageBox.warning(self, "Edit in Blender", "Blender was not found. Install Blender 4.3 or later or set "
                                "TERRABLENDER_BLENDER.")
            return

        def start():
            path = edit_file(self.project, asset)
            subprocess.Popen([blender, str(path)], cwd=path.parent, stdin=subprocess.DEVNULL)
            self.statusBar().showMessage(f"{asset['name']} opens in Blender. Save there to update the library.", 10000)
        self.guarded(start)

    def open_scene(self):
        blender = find_blender()
        path = self.project.file("output/city.blend") if self.project else None
        if path and path.is_file() and blender:
            self.guarded(lambda: subprocess.Popen([blender, str(path)], cwd=path.parent, stdin=subprocess.DEVNULL))

    def take_over_edits(self, jobs):
        """Assets saved in Blender become new versions of the library asset."""
        if time.monotonic() - self.edits_checked < 3:
            return
        self.edits_checked = time.monotonic()
        busy = {json.loads(job["payload"]).get("asset_id") for job in jobs
                if job["kind"] == "library_asset" and job["state"] in {"queued", "running"}}
        # A version that failed once is not tried again until the file is saved again.
        for asset in edited_assets(self.project):
            path = self.project.path / "assets" / "library" / asset["id"] / "edit" / "asset.blend"
            stamp = path.stat().st_mtime_ns
            if asset["id"] not in busy and self.edits_tried.get(asset["id"]) != stamp:
                self.edits_tried[asset["id"]] = stamp
                self.project.enqueue("library_asset", {"mode": "edit", "asset_id": asset["id"]})

    def show_tool_jobs(self, jobs):
        def latest(*kinds):
            return next((job for job in jobs if job["kind"] in kinds), None)
        self.terrain_panel.job.set_job(latest("generate_terrain"))
        self.library_panel.job.set_job(latest("library_asset"))
        self.placement_panel.job.set_job(latest("update_plan"))
        sync = latest("sync_scene", "assemble")
        if sync is None:
            text, color = "", None
        elif sync["state"] in {"queued", "running", "publishing"}:
            text, color = "Waiting to update city.blend" if sync["state"] == "queued" else "Updating city.blend…", JOB_STATE_COLORS["running"]
        elif sync["state"] == "succeeded":
            text, color = "city.blend is up to date", JOB_STATE_COLORS["succeeded"]
        else:
            text, color = "city.blend was not updated", JOB_STATE_COLORS["failed"]
        self.scene_status.setText(text)
        self.scene_status.setToolTip((sync or {}).get("error") or (sync or {}).get("progress") or "")
        self.scene_dot.setPixmap(dot(color).pixmap(QSize(10, 10)) if color else QPixmap())

    def sync_camera(self, target, camera):
        if self.link_action.isChecked():
            target.set_camera(camera)

    def set_layer(self, layer, visible):
        for view in (self.source, self.output):
            view.set_layer(layer, visible)

    def frame_views(self):
        for view in (self.source, self.output):
            view.frame(self.scene.bounds if self.scene else None)

    # ------------------------------------------------------------------ data
    def choose_area(self, intent=None):
        if not self.project:
            return
        settings = self.project.settings()
        bounds = settings["region"]
        if not bounds and self.scene and self.scene.bounds and settings["crs"]:
            (west, south, _), (east, north, _) = self.scene.bounds
            x, y, _ = settings["origin"]
            to_geo = Transformer.from_crs(settings["crs"], WGS84, always_xy=True)
            bounds = list(to_geo.transform_bounds(west + x, south + y, east + x, north + y))
        coverage = self.project.state("terrain", {}).get("coverage", [])
        # Projects that already hold buildings (CityGML, GeoJSON) do not download OpenStreetMap ones by default.
        automatic_default = settings.get("auto_osm", not self.buildings)
        picker = RegionPicker(bounds, self, coverage=coverage, intent=intent, auto_osm=automatic_default,
                              project=self.project, basemap=settings.get("area_basemap", DEFAULT_BASEMAP))
        accepted = picker.exec() == QDialog.DialogCode.Accepted
        basemap = picker.basemap.currentData()
        if basemap != settings.get("area_basemap", DEFAULT_BASEMAP):
            self.guarded(lambda: self.project.mutate_settings(lambda data: data.update(area_basemap=basemap)))
        if accepted:
            if picker.action == "orthophoto":
                choice = dialogs.orthophoto_dialog(self, picker.bounds)
                if choice:
                    self.guarded(lambda: self.project.set_region(picker.bounds))
                    self.enqueue("fetch_orthophoto", {"bounds": picker.bounds, **choice})
            elif picker.action == "street":
                choice = dialogs.street_imagery_dialog(self, area_km2(Region(*picker.bounds)))
                if choice:
                    self.guarded(lambda: self.project.set_region(picker.bounds))
                    self.enqueue("fetch_street_imagery", {"bounds": picker.bounds, **choice})
            elif picker.action in {"download", "map", "elevation"}:
                self.guarded(lambda: self.project.set_region(picker.bounds))
                self.enqueue({"download": "fetch_osm", "map": "fetch_map", "elevation": "fetch_elevation"}[picker.action],
                             {"bounds": picker.bounds})
            elif picker.action == "select" and self.buildings and settings["crs"]:
                region = Region(*picker.bounds)
                areas = unary_union([local_geometry(box(*part.values()), WGS84, settings) for part in region.parts()])
                candidates = self.project.buildings_near(areas.bounds, columns="b.id, b.footprint")
                self.selected = {row["id"] for row in candidates
                                 if row["id"] in self.buildings and shape(json.loads(row["footprint"])).intersects(areas)}
                self.selection_changed()
            else:
                self.guarded(lambda: self.project.set_region(picker.bounds))
                automatic = picker.auto_osm.isChecked()
                if automatic != automatic_default:
                    self.guarded(lambda: self.project.mutate_settings(lambda data: data.update(auto_osm=automatic)))
                # The picker disables the option above the Overpass limit and says so next to it.
                if automatic and Region(*picker.bounds).area_km2() <= OSM_LIMIT_KM2:
                    self.enqueue("fetch_osm", {"bounds": picker.bounds})
                    self.enqueue("fetch_map", {"bounds": picker.bounds})
                    self.statusBar().showMessage("Project area saved. Downloading OpenStreetMap buildings and map data.", 6000)
                    return
                self.statusBar().showMessage("Project area saved.", 6000)

    def import_dialog(self, kind, raster_kind=None):
        if not self.project:
            return
        filters = ("Building data (*.gml *.citygml *.xml *.geojson *.json);;CityGML (*.gml *.citygml *.xml);;"
                   "GeoJSON (*.geojson *.json)" if kind == "import_buildings" else "GeoTIFF (*.tif *.tiff)")
        last = self.preferences.value("import/directory", "")
        title = "Import GeoTIFF files" if raster_kind else "Import building data"
        paths, _ = QFileDialog.getOpenFileNames(self, title, last, filters)
        if paths:
            self.preferences.setValue("import/directory", str(Path(paths[0]).parent))
        if paths and not raster_kind:
            # One dialog for all building files: the licence, CRS and height reference apply to each.
            for payload in dialogs.import_buildings_dialog(self, paths) or []:
                self.enqueue(kind, payload)
            return
        for path in paths:
            if not self.confirm_import(path, kind, raster_kind):
                break

    def confirm_import(self, path, kind, raster_kind):
        if raster_kind:
            try:
                native = geographic_bounds(Path(path))
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "GeoTIFF import", str(error))
                return False
            payload = dialogs.raster_dialog(self, path, raster_kind, native)
        else:
            payload = (dialogs.import_buildings_dialog(self, path) or [None])[0]
        if payload is None:
            return False
        self.enqueue(kind, payload)
        return True

    def citygml_sources(self):
        source_ids = {row["source_id"] for row in self.buildings.values() if row["has_surfaces"]}
        if not self.project or not source_ids:
            return []
        with self.project.connect() as connection:
            rows = connection.execute(
                f"SELECT id, path, metadata FROM sources WHERE id IN ({','.join('?' * len(source_ids))})",
                sorted(source_ids)).fetchall()
        sources = []
        for row in rows:
            metadata = json.loads(row["metadata"])
            sources.append({"id": row["id"], "path": row["path"], "filename": metadata["filename"],
                            "crs": metadata.get("crs"), "licence": metadata.get("licence", ""),
                            "vertical": vertical_setting(metadata)})
        return sources

    def align_heights(self):
        sources = self.citygml_sources()
        if not sources:
            QMessageBox.information(self, "Building heights", "Import CityGML buildings with measured surfaces first.")
            return
        setting = dialogs.heights_dialog(self, sources, self.scene.height_mismatch if self.scene else None)
        if setting is None:
            return
        for source in sources:
            licence = "" if source["licence"] == "Unspecified by the importer" else source["licence"]
            self.enqueue("import_buildings", {"path": str(self.project.file(source["path"])),
                                              "filename": source["filename"], "crs": source["crs"],
                                              "licence": licence, "vertical": setting})
        self.dismiss_notice()

    def dismiss_notice(self):
        self.notice.hide()
        if self.scene and self.scene.height_mismatch:
            self.dismissed_notice = round(self.scene.height_mismatch["median"], 1)
        elif self.scene and self.scene.off_ground:
            self.dismissed_ground = self.scene.off_ground["ids"]

    def regenerate_off_ground(self):
        ids = self.scene.off_ground["ids"]
        self.dismiss_notice()
        self.enqueue("generate", {"stage": "all", "options": {}}, ids)

    def edit_settings(self):
        if not self.project:
            return
        settings = self.project.settings()
        changes = dialogs.settings_dialog(self, settings)
        if changes is None:
            return

        def save():
            updated = self.project.mutate_settings(lambda data: data.update(changes))
            self.project_name.setText(updated["name"])
            self.setWindowTitle(f"{updated['name']} · TerraBlender")
            previous = settings.get("terrain_detail") or "high"
            if changes["terrain_detail"] != previous and self.project.state("terrain"):
                self.enqueue("rebuild_terrain", {})
                self.statusBar().showMessage("Reading the elevation data at the new detail.", 8000)

        self.guarded(save)

    # -------------------------------------------------------------- workshop
    def save_generation_settings(self, values):
        if self.project:
            self.guarded(lambda: self.project.mutate_settings(lambda data: data["generation"].update(values)))

    def save_workshop_state(self, state):
        if not self.project:
            return
        self.guarded(lambda: self.project.mutate_settings(
            lambda data: data.__setitem__("workshop", {**data.get("workshop", {}), **state})))
        if state["auto_generate"]:
            self.auto_done.clear()
            self.auto_step(self.project.jobs(), self.project.state("queue_paused", False))
        self.update_workshop_job()

    def generate_from_workshop(self, identity, stage, options):
        self.auto_done.add(identity)
        self.enqueue("generate", {"stage": stage, "options": options}, [identity])

    def workshop_building(self):
        return next(iter(self.selected)) if len(self.selected) == 1 else None

    def building_triangles(self, identity):
        batch = next((mesh for mesh in (self.scene.source if self.scene else []) if mesh.kind == "batch"), None)
        if batch is None or identity not in batch.index:
            return np.zeros((0, 3, 3), np.float32)
        return batch.triangles[batch.owners == batch.index[identity]]

    def update_workshop(self):
        identity = self.workshop_building()
        row = self.buildings.get(identity)
        if row is None:
            if self.workshop_key is not None:
                self.workshop.set_building(None)
                self.workshop_key = None
            self.update_workshop_job()
            return
        key = (identity, row["active_version"], row["display_status"], id(self.scene))
        if key == self.workshop_key:
            return
        reframe = self.workshop_key is None or self.workshop_key[0] != identity
        self.workshop_key = key
        source = input_mesh(identity, self.building_triangles(identity))
        self.workshop.set_building(row, [source] if source else [], self.output_by_building.get(identity, []),
                                   reframe)
        self.workshop.set_output_summary(self.output_summary(row))
        if reframe:
            self.show_tool("buildings")
        self.update_workshop_job()

    @staticmethod
    def output_summary(row):
        if not row.get("asset_settings"):
            return "Not generated"
        asset = json.loads(row["asset_settings"])
        parts = [asset.get("mesh_source", "Generated")]
        report = asset.get("photo_report")
        parts.append(report["summary"] if report else "Wall and roof materials")
        openings = asset.get("opening_report")
        if openings:
            parts += [text for text in (openings["summary"], openings.get("balcony_summary")) if text]
        if asset.get("facade_details") and not (openings and (openings["windows"] or openings["doors"])):
            parts.append("procedural windows and doors (estimate)")
        if row.get("display_status") == "Source changed":
            parts.append("source changed since generation")
        return " · ".join(parts)

    def update_workshop_job(self):
        identity = self.workshop_building()
        job = next((job for job in self.jobs.values() if job["building_id"] == identity
                    and job["kind"] == "generate"), None) if identity else None
        upcoming = None
        if self.workshop.auto.isChecked() and self.project:
            following = self.next_in_line(self.active_job_buildings(self.jobs.values()) | {identity})
            upcoming = self.buildings[following]["name"] if following else "nothing left to generate"
        self.workshop.set_job(job, upcoming)

    @staticmethod
    def active_job_buildings(jobs):
        """Buildings that are being generated or already have a generation job, even if the loaded scene
        still lists them as pending."""
        return {job["building_id"] for job in jobs if job["building_id"]
                and (job["kind"] == "generate" or job["state"] in {"queued", "running", "publishing"})}

    def next_in_line(self, exclude):
        """The next pending building after the shown one, in list order or by distance."""
        exclude = exclude | self.auto_done
        current = self.workshop_building()
        order = self.workshop.order.currentData()
        if order == "nearest" and current in self.buildings:
            row = self.buildings[current]
            centre = ((row["minx"] + row["maxx"]) / 2, (row["miny"] + row["maxy"]) / 2)
            best, nearest = None, math.inf
            for identity, candidate in self.buildings.items():
                if candidate["display_status"] != "Pending" or identity in exclude or candidate["minx"] is None:
                    continue
                distance = math.hypot((candidate["minx"] + candidate["maxx"]) / 2 - centre[0],
                                      (candidate["miny"] + candidate["maxy"]) / 2 - centre[1])
                if distance < nearest:
                    best, nearest = identity, distance
            return best
        rows = self.building_model.rows
        if not rows:
            return None
        start = self.building_model.position.get(current, -1)
        for offset in range(len(rows)):
            row = rows[(start + offset) % len(rows)]
            if row["display_status"] == "Pending" and row["id"] not in exclude:
                return row["id"]
        return None

    def auto_step(self, jobs, paused):
        """With auto generate on and no generation running, generate the next building with the same settings."""
        if not self.project or not self.workshop.auto.isChecked() or paused or not self.scene:
            return
        if any(job["kind"] == "generate" and job["state"] in {"queued", "running", "publishing"} for job in jobs):
            return
        current = self.workshop_building()
        exclude = self.active_job_buildings(jobs)
        identity = self.next_in_line(exclude)
        if identity is None:
            self.workshop.set_auto(False)
            self.save_workshop_state(self.workshop.workshop_state())
            self.statusBar().showMessage("Auto generate finished: no pending buildings are left in the list.", 10000)
            return
        self.auto_done.add(identity)
        if identity != current:
            self.selected = {identity}
            self.selection_changed()
            position = self.building_model.position.get(identity)
            if position is not None:
                self.building_list.scrollTo(self.building_model.index(position, 0))
        values = self.workshop.values()
        stage = values.pop("stage")
        if stage in {"materials", "details"}:
            stage = "all"   # A pending building needs its geometry first.
        if stage == "photos":
            values["photo_facades"] = True
        self.guarded(lambda: self.project.enqueue("generate", {"stage": stage, "options": values}, [identity]))
        self.ensure_worker()

    def generation_dialog(self, stage):
        if not self.selected or not self.project:
            return
        defaults = self.project.settings()["generation"]
        if len(self.selected) == 1:
            asset = self.buildings[next(iter(self.selected))].get("asset_settings")
            if asset:
                defaults = {**defaults, **json.loads(asset)}
        photo_count = len(self.scene.photos or []) if self.scene else 0
        result = dialogs.generation_dialog(self, len(self.selected), stage, defaults, photo_count)
        if result:
            chosen, options = result
            self.enqueue("generate", {"stage": chosen, "options": options}, sorted(self.selected))

    def enqueue(self, kind, payload, building_ids=None):
        if not self.project:
            return
        self.worker_failures.discard(self.project.path)
        self.guarded(lambda: self.project.enqueue(kind, payload, building_ids))
        self.jobs_dock.show()
        self.refresh()

    def ensure_worker(self):
        project = self.project
        if not project or project.path in self.worker_failures:
            return
        worker = self.projects_running.get(project.path)
        if worker and worker.poll() is None:
            return
        try:
            with project.file("logs/worker.log").open("a", encoding="utf-8") as log:
                self.projects_running[project.path] = subprocess.Popen(
                    [worker_python(), "-m", "terrablender", "--worker", str(project.path)],
                    cwd=project.path, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    **background_flags(),
                )
        except OSError as error:
            self.worker_failures.add(project.path)
            self.statusBar().showMessage(f"The worker could not start. {error}")

    # --------------------------------------------------------------- refresh
    def refresh(self):
        for path, worker in list(self.projects_running.items()):
            status = worker.poll()
            if status is not None:
                del self.projects_running[path]
                if status:
                    self.worker_failures.add(path)
                    self.statusBar().showMessage("The background worker stopped. See logs/worker.log in the project.")
        if self.source.renderer or self.source.software_only:
            self.renderer_badge.setText(self.source.renderer_name)
        if not self.project:
            return
        rows = self.project.jobs()
        paused = self.project.state("queue_paused", False)
        self.pause_button.setText("Resume queue" if paused else "Pause queue")
        self.pause_button.setIcon(icon("play" if paused else "pause"))
        if not paused and any(row["state"] == "queued" for row in rows):
            self.ensure_worker()
        if rows != self.job_signature:
            self.job_signature = rows
            self.show_jobs(rows)
            self.auto_step(rows, paused)
            self.update_workshop_job()
            self.show_tool_jobs(rows)
        self.guarded(lambda: self.take_over_edits(rows))
        revision = (self.project.path, self.project.revision())
        # While jobs keep changing the project, wait at least three times as long as the last reload took
        # (and a second), so reloading never takes most of the time; when they finish, reload at once.
        busy = any(row["state"] == "running" for row in rows)
        due = not busy or time.monotonic() - self.last_scene_load > max(1.0, 3 * self.scene_duration)
        if revision != self.scene_revision and self.scene_task is None and due:
            self.scene_revision = revision
            self.last_scene_load = time.monotonic()
            self.scene_task = LoadScene(self.project, revision, self.scene_loader, self.scene_signals)
            self.thread_pool.start(self.scene_task)

    def scene_loaded(self, revision, scene, error):
        self.scene_task = None
        self.scene_duration = time.monotonic() - self.last_scene_load
        if not self.project or revision[0] != self.project.path:
            return
        if error:
            self.statusBar().showMessage(f"Scene data could not be loaded. {error}")
            return
        frame = not self.scene or not self.scene.bounds or (scene.bounds and any(
            scene.bounds[0][i] < self.scene.bounds[0][i] or scene.bounds[1][i] > self.scene.bounds[1][i]
            for i in (0, 1)))
        self.scene = scene
        if self.files_panel.isVisible():
            self.files_panel.refresh()
        else:
            self.files_panel.stale = True
        self.buildings = {row["id"]: row for row in scene.buildings}
        self.output_by_building = {}
        for mesh in scene.output:
            if mesh.building_id:
                self.output_by_building.setdefault(mesh.building_id, []).append(mesh)
        self.workshop.set_photo_count(len(scene.photos or []))
        self.output.set_scale(scene.scale)
        self.update_terrain_panel()
        self.library_panel.refresh()
        self.placement_panel.refresh()
        self.selected.intersection_update(self.buildings)
        statuses = {identity: row["display_status"] for identity, row in self.buildings.items()}
        self.source.set_scene(scene.source, statuses, scene.bounds)
        self.output.set_scene(scene.output, statuses, scene.bounds)
        self.source.set_photos(scene.photos, scene.photo_positions)
        self.source.set_area(scene.area)
        if frame:
            self.source.frame(scene.bounds)
            self.output.frame(scene.bounds)
        self.rebuild_building_list()
        generated = sum(bool(row["active_version"]) for row in scene.buildings)
        counts = f"{len(self.buildings)} buildings · {generated} generated"
        if scene.placement and scene.placement["count"]:
            counts += f" · {scene.placement['count']:,} assets placed"
        if scene.photos:
            counts += f" · {len(scene.photos)} street photos"
        self.status_counts.setToolTip(f"Map data: {scene.map_summary}" if scene.map_summary else "")
        self.status_counts.setText(counts)
        self.status_counts.setVisible(bool(self.buildings or scene.photos))
        settings = self.project.settings()
        self.crs_badge.setText(f"{settings['crs']} · metres" if settings["crs"] else "CRS set on first import")
        info = scene.terrain_info
        if info:
            spacing = f"{info['spacing']:.2f} m" if info["spacing"] else "imagery only"
            detail = TERRAIN_DETAIL.get(settings.get("terrain_detail") or "high", TERRAIN_DETAIL["high"])[0]
            count = info["vertices"]
            vertices = f"{count / 1e6:.1f} M" if count >= 1e6 else f"{count / 1e3:.0f} K" if count >= 1e3 else str(count)
            self.terrain_badge.setText(f"Elevation {spacing} · {vertices} samples · {detail}")
            self.terrain_badge.setToolTip("Finest elevation sample spacing in the project CRS. Change the detail "
                                          "in Project settings.")
        self.terrain_badge.setVisible(bool(info))
        mismatch = scene.height_mismatch
        if mismatch and round(mismatch["median"], 1) != self.dismissed_notice:
            direction = "below" if mismatch["median"] > 0 else "above"
            self.notice_text.setText(
                f"CityGML buildings sit a median {abs(mismatch['median']):.1f} m {direction} the terrain, so they "
                "may be hidden. The building file and the elevation model probably use different height systems.")
            self.notice_button.setText("Align heights…")
            self.notice_action = self.align_heights
            self.notice.show()
        elif not mismatch and scene.off_ground and scene.off_ground["ids"] != self.dismissed_ground:
            count = len(scene.off_ground["ids"])
            self.notice_text.setText(
                f"{count:,} generated building{'s do' if count > 1 else ' does'} not stand on the ground (up to "
                f"{scene.off_ground['largest']:.1f} m off), because the elevation data changed after they were generated.")
            self.notice_button.setText("Generate again")
            self.notice_action = self.regenerate_off_ground
            self.notice.show()
        elif not mismatch:
            self.notice.hide()
        self.heights_action.setEnabled(any(row["has_surfaces"] for row in scene.buildings))
        if self.workshop.auto.isChecked():
            # A saved auto-generate setting resumes once the project's buildings are known.
            self.auto_step(self.project.jobs(), self.project.state("queue_paused", False))
        if scene.warnings:
            self.statusBar().showMessage(scene.warnings[0], 12000)
        elif settings["crs"]:
            self.statusBar().showMessage(f"{self.project.path}", 8000)
        self.update_actions()

    # ------------------------------------------------------------- selection
    def rebuild_building_list(self):
        query = self.search.text().casefold().strip()
        wanted = self.status_filter.currentText() if self.status_filter.currentIndex() > 0 else None
        with QSignalBlocker(self.building_list.selectionModel()):
            self.building_model.set_rows(self.buildings.values(), query, wanted)
        shown, total = self.building_model.rowCount(), len(self.buildings)
        self.list_summary.setText(f"{shown:,} of {total:,} shown" if shown != total
                                  else f"{total:,} buildings" if total else "")
        self.selection_changed(update_list=True)

    def listed_count(self):
        return self.building_model.rowCount()

    def select_from_list(self, *args):
        model = self.building_model
        self.selected = {model.rows[index.row()]["id"]
                         for index in self.building_list.selectionModel().selectedRows()}
        self.selection_changed(update_list=False)

    def select_listed(self):
        self.building_list.selectAll()

    def show_building(self, identity):
        """Select a building chosen in Project Files and switch to the Buildings list."""
        if identity not in self.buildings:
            self.statusBar().showMessage("That building is no longer in the project.", 5000)
            return
        self.selected = {identity}
        self.selection_changed()
        self.buildings_dock.raise_()

    def select_in_view(self, identity, extend):
        placed = placement_id(identity)
        self.selected_object = placed
        self.placement_panel.show_item(placed)
        if placed:
            self.show_tool("place")
            identity = None
        if not extend:
            self.selected.clear()
        if identity:
            self.selected.symmetric_difference_update({identity})
        self.selection_changed()

    def selection_changed(self, update_list=True):
        if update_list:
            model = self.building_model
            rows = sorted(model.position[identity] for identity in self.selected if identity in model.position)
            selection = QItemSelection()
            start = previous = None
            for row in rows + [None]:
                if row is not None and previous is not None and row == previous + 1:
                    previous = row
                    continue
                if start is not None:
                    selection.select(model.index(start, 0), model.index(previous, 1))
                start = previous = row
            selection_model = self.building_list.selectionModel()
            with QSignalBlocker(selection_model):
                selection_model.select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)
            self.building_list.viewport().update()
        placed = {PLACEMENT_PREFIX + self.selected_object} if self.selected_object else set()
        for view in (self.source, self.output):
            view.set_selection(self.selected | placed)
        self.show_properties()
        self.update_workshop()
        self.update_actions()

    def show_properties(self):
        rows = []
        if len(self.selected) == 1:
            row = self.buildings[next(iter(self.selected))]
            metadata = json.loads(row["source_metadata"])
            asset = json.loads(row["asset_settings"]) if row["asset_settings"] else {}
            kind = STRUCTURE_LABELS.get(structure_of(row["properties"]), "Building")
            rows = [("Name", row["name"]), ("Type", kind), ("Status", row["display_status"]),
                    ("Source", f"{row['provider']} / {row['external_id']}"), ("Stable ID", row["id"]),
                    ("Licence", metadata["licence"])]
            if metadata.get("attribution"):
                rows.append(("Attribution", metadata["attribution"]))
            nearby = self.nearby_photos(row)
            if nearby is not None:
                rows.append(("Street photos", f"{nearby} within {PHOTO_RADIUS_M:g} m" if nearby
                             else f"None within {PHOTO_RADIUS_M:g} m"))
            vertical = vertical_setting(metadata)
            if row["has_surfaces"] and vertical["mode"] != "source":
                rows.append(("Height reference", dialogs.VERTICAL_MODES[vertical["mode"]]
                             + (f" ({vertical['offset']:+.2f} m)" if vertical["mode"] == "offset" else "")))
            if row["height"]:
                rows.append(("Source height", f"{row['height']:.2f} m · {row['height_source']}"))
            if asset:
                rows += [("Geometry", asset["mesh_source"]),
                         ("Height", f"{asset['height']:.2f} m · {asset['height_source']}"),
                         ("Elevation", asset["elevation_source"])]
                if asset.get("facade_details"):
                    rows.append(("Façade", "Procedural estimate"))
                if asset.get("photo_report"):
                    rows.append(("Façade photos", asset["photo_report"]["summary"]))
                if asset.get("opening_report"):
                    if asset["opening_report"]["summary"]:
                        rows.append(("Openings", asset["opening_report"]["summary"]))
                    if asset["opening_report"].get("balcony_summary"):
                        rows.append(("Balconies", asset["opening_report"]["balcony_summary"]))
                    if asset["opening_report"].get("models"):
                        rows.append(("Opening models", f"{', '.join(asset['opening_report']['models'])} · "
                                                       f"{asset['opening_report'].get('device', 'CPU')}"))
            if row["job_error"]:
                rows.append(("Last error", row["job_error"]))
        elif self.selected:
            rows = [("Selection", f"{len(self.selected)} buildings")]
        self.properties.clear()
        if not rows:
            item = QTreeWidgetItem(["Select buildings in a view or in the list."])
            item.setForeground(0, QColor(COLORS["faint"]))
            self.properties.addTopLevelItem(item)
            item.setFirstColumnSpanned(True)
            return
        for key, value in rows:
            item = QTreeWidgetItem([key, str(value)])
            item.setForeground(0, QColor(COLORS["muted"]))
            item.setToolTip(1, str(value))
            self.properties.addTopLevelItem(item)

    def properties_text(self):
        return "\n".join(f"{self.properties.topLevelItem(i).text(0)} {self.properties.topLevelItem(i).text(1)}"
                         for i in range(self.properties.topLevelItemCount()))

    # ------------------------------------------------------------------ jobs
    def current_job(self):
        row = self.queue.currentRow()
        if row >= 0 and self.queue.selectedItems() and (item := self.queue.item(row, 0)):
            return self.jobs.get(item.data(Qt.ItemDataRole.UserRole))
        return None

    def toggle_queue(self):
        if self.project:
            self.guarded(lambda: self.project.pause_queue(not self.project.state("queue_paused", False)))
            self.refresh()

    JOB_ROWS = 500

    def show_jobs(self, jobs):
        """Show the newest jobs; only rows whose text changed are rewritten."""
        current = self.current_job()
        self.jobs = {job["id"]: job for job in jobs}
        shown = jobs[:self.JOB_ROWS]
        with QSignalBlocker(self.queue):
            if self.queue.rowCount() != len(shown):
                self.queue.setRowCount(len(shown))
                self.job_rows = [None] * len(shown)
            for i, job in enumerate(shown):
                role = JOB_LABELS.get(job["kind"], job["kind"])
                started = (job["started"] or job["created"] or "")[11:19]
                values = (role, job["building_name"] or "—", job["state"].title(),
                          job["error"] or job["progress"], job["device"], started)
                signature = (job["id"], values)
                if self.job_rows[i] == signature:
                    continue
                self.job_rows[i] = signature
                for j, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setToolTip(value)
                    item.setData(Qt.ItemDataRole.UserRole, job["id"])
                    if j == 2:
                        item.setIcon(dot(JOB_STATE_COLORS.get(job["state"], COLORS["faint"])))
                    if j == 3 and job["error"]:
                        item.setForeground(QColor(COLORS["danger"]))
                    self.queue.setItem(i, j, item)
            if current and (row := next((i for i, job in enumerate(shown) if job["id"] == current["id"]), None)) \
                    is not None and self.queue.currentRow() != row:
                self.queue.selectRow(row)
        active = sum(job["state"] in {"queued", "running", "publishing"} for job in jobs)
        failed = sum(job["state"] in {"failed", "interrupted"} for job in jobs)
        parts = [f"{active:,} active" if active else "Idle", f"{len(jobs):,} total"]
        if failed:
            parts.append(f"{failed:,} failed")
        if len(jobs) > len(shown):
            parts.append(f"newest {len(shown)} listed")
        self.queue_summary.setText(" · ".join(parts))
        self.update_actions()

    def job_action(self, action):
        job = self.current_job()
        if not job or not self.project:
            return
        match action:
            case "cancel":
                self.guarded(lambda: self.project.cancel(job["id"]))
            case "retry":
                self.worker_failures.discard(self.project.path)
                self.guarded(lambda: self.project.retry(job["id"]))
            case "log":
                self.show_log(self.project.file(f"logs/{job['id']}.log"),
                              JOB_LABELS.get(job["kind"], job["kind"]))
        self.refresh()

    def show_log(self, path, title):
        dialog, layout = dialogs.form_dialog(self, "Job log", title, str(path))
        dialog.resize(860, 520)
        output = QPlainTextEdit()
        output.setReadOnly(True)
        output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        output.setFont(QFont(["Cascadia Mono", "Consolas", "DejaVu Sans Mono", "monospace"]))
        if path.is_file():
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 200_000))
                output.setPlainText(stream.read().decode(errors="replace"))
            output.moveCursor(output.textCursor().MoveOperation.End)
        else:
            output.setPlainText("The job has no log yet.")
        layout.addWidget(output, 1)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(push_button("Close", dialog.accept))
        layout.addLayout(row)
        dialog.exec()

    def open_worker_log(self):
        if self.project:
            self.show_log(self.project.file("logs/worker.log"), "Background worker")

    def update_actions(self):
        has_project = self.project is not None
        for control in (self.import_button, self.export_button, self.download_button):
            control.setEnabled(has_project)
        for action in (self.area_action, self.settings_action, self.import_buildings_action,
                       self.import_elevation_action, self.import_photo_action, self.assemble_action,
                       self.files_action, self.logs_action, self.attribution_action,
                       *self.download_actions.values()):
            action.setEnabled(has_project)
        for panel in (self.terrain_panel, self.library_panel, self.placement_panel):
            panel.setEnabled(has_project)
        has_terrain = bool(has_project and self.scene and self.scene.terrain_info)
        self.rebuild_terrain_action.setEnabled(has_terrain)
        self.heights_action.setEnabled(has_project and any(row["has_surfaces"] for row in self.buildings.values()))
        selected = bool(self.selected)
        self.generate_button.setEnabled(selected)
        self.generate_action.setEnabled(selected)
        self.stage_button.setEnabled(selected)
        for action in self.stage_actions.values():
            action.setEnabled(selected)
        self.pause_button.setEnabled(has_project)
        for action in (self.copy_blend_action, self.open_scene_action):
            action.setEnabled(has_project and (self.project.path / "output/city.blend").is_file())
        self.copy_glb_action.setEnabled(len(self.selected) == 1 and bool(
            self.buildings.get(next(iter(self.selected)), {}).get("asset_path")))
        job = self.current_job()
        self.cancel_button.setEnabled(bool(job and job["state"] in {"queued", "running"}))
        self.retry_button.setEnabled(bool(job and job["state"] in {"failed", "cancelled", "interrupted"}))
        self.log_button.setEnabled(bool(job))

    # ---------------------------------------------------------------- export
    def copy_artifact(self, source, filter_text):
        name, _ = QFileDialog.getSaveFileName(self, "Save exported asset", source.name, filter_text)
        if name:
            def copy():
                destination = Path(name).resolve()
                if destination != source.resolve():
                    shutil.copy2(source, destination)
                self.statusBar().showMessage(f"Saved {destination.name}", 6000)

            self.guarded(copy)

    def copy_blend(self):
        self.copy_artifact(self.project.file("output/city.blend"), "Blender scene (*.blend)")

    def copy_glb(self):
        row = self.buildings[next(iter(self.selected))]
        self.copy_artifact(self.project.file(row["asset_path"]) / "building.glb", "glTF binary (*.glb)")

    def show_project_files(self):
        if self.project:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project.path)))

    def nearby_photos(self, row):
        positions = self.scene.photo_positions if self.scene else None
        if positions is None or not len(positions):
            return None
        full = self.project.buildings("WHERE b.id = ?", (row["id"],), columns="b.id, b.footprint")
        if not full:
            return None
        footprint = shape(json.loads(full[0]["footprint"]))
        candidates = (np.abs(positions[:, 0] - footprint.centroid.x) < 500) & \
                     (np.abs(positions[:, 1] - footprint.centroid.y) < 500)
        return sum(footprint.distance(Point(x, y)) <= PHOTO_RADIUS_M for x, y in positions[candidates, :2])

    def show_attributions(self):
        if not self.project:
            return
        kinds = {"elevation": "Elevation", "orthoimage": "Orthophoto", "buildings": "Buildings", "map": "Map data"}
        rows = []
        with self.project.connect() as connection:
            for source in connection.execute("SELECT kind, provider, metadata FROM sources ORDER BY imported"):
                metadata = json.loads(source["metadata"])
                attribution = metadata.get("attribution")
                if isinstance(attribution, dict):
                    attribution = attribution.get("attribution")
                rows.append((f"{kinds.get(source['kind'], source['kind'].title())} · "
                             f"{metadata.get('filename', '')}".rstrip(" ·"),
                             source["provider"], metadata.get("licence", "Unspecified"),
                             attribution or "—"))
        street = self.project.state("street_imagery")
        if street:
            for relative in street.get("catalogues", []):
                path = self.project.file(relative)
                if path.is_file():
                    report = json.loads(path.read_text(encoding="utf-8"))
                    rows.append((f"Street imagery · {report['downloaded']} photographs", report["provider"],
                                 ", ".join(report["licences"]) or "—", STREET_ATTRIBUTION))
        dialogs.attribution_dialog(self, rows)

    def about(self):
        blender = find_blender() or "not found"
        QMessageBox.about(self, "About TerraBlender", (
            f"<h3>TerraBlender {__version__}</h3>"
            "<p>Georeferenced Blender scenes from open building, elevation and imagery data.</p>"
            f"<p>Blender: {blender}<br>Renderer: {self.source.renderer_name}</p>"
            "<p>Map data and imagery remain under their providers’ licences. "
            "See the project’s source records for attribution.</p>"))


def worker_python() -> str:
    """Run the worker with python.exe even when the UI was started with pythonw.exe."""
    executable = Path(sys.executable)
    if executable.name.lower() == "pythonw.exe":
        console = executable.with_name("python.exe")
        if console.is_file():
            return str(console)
    return sys.executable
