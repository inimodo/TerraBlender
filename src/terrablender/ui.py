"""The TerraBlender desktop workspace."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import unary_union

from .geo import Region, WGS84, local_geometry
from .project import JOB_LABELS, Project
from .region_picker import RegionPicker
from .terrain import geographic_bounds
from .viewport import STATUS_COLORS, SceneLoader, Viewport


STYLE = """
QMainWindow, QDialog, QWidget#workspace { background: #101822; color: #e4ecf1; }
QWidget { color: #e4ecf1; font-size: 13px; }
QFrame#topBar { background: #172330; border: 1px solid #2a3949; border-radius: 7px; }
QFrame#panel { background: #182330; border: 1px solid #2b3a4b; border-radius: 6px; }
QLabel#wordmark { font-size: 17px; font-weight: 700; color: #9de6c9; }
QLabel#heading { font-size: 13px; font-weight: 700; }
QLabel[muted=true] { color: #a7b7c8; }
QLabel#projectName { color: #c4d2df; font-size: 13px; font-weight: 600; }
QPushButton, QLineEdit, QDoubleSpinBox, QSpinBox {
    border: 1px solid #344858; background: #223141; border-radius: 4px; padding: 5px 9px;
}
QPushButton:hover { background: #2e4355; border-color: #5b778a; }
QPushButton:pressed { background: #395365; }
QPushButton:disabled { background: #1b2633; color: #758494; border-color: #29394a; }
QPushButton[primary=true]:enabled { background: #8addbb; color: #0e2923; font-weight: 700; border-color: #8addbb; }
QPushButton[primary=true]:hover { background: #a1e9cc; }
QPushButton:checked { background: #2a4c48; border-color: #55977e; }
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QPushButton:focus { border-color: #82c4ae; }
QListWidget, QTableWidget, QPlainTextEdit { background: #131d28; border: 1px solid #2b3a4b;
    border-radius: 4px; selection-background-color: #2e514d; selection-color: #f0fff8; }
QListWidget::item { padding: 5px; }
QTableWidget { gridline-color: #263648; alternate-background-color: #172332; }
QHeaderView::section { background: #223243; color: #b7c8d7; border: 0; padding: 5px; }
QMenu { background: #1d2b3a; color: #e4ecf1; border: 1px solid #3b5062; }
QMenu::item { padding: 6px 22px; }
QMenu::item:selected { background: #2e514d; }
QScrollBar:vertical, QScrollBar:horizontal { background: #172330; border: 0; }
QScrollBar:vertical { width: 10px; }
QScrollBar:horizontal { height: 10px; }
QScrollBar::handle { background: #486176; border-radius: 4px; min-height: 20px; min-width: 20px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QSplitter::handle { background: #101822; }
QStatusBar { background: #172330; color: #bac9d6; }
"""


def label(text, *, muted=False, heading=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    if muted:
        widget.setProperty("muted", True)
    if heading:
        widget.setObjectName("heading")
    return widget


def panel():
    frame = QFrame()
    frame.setObjectName("panel")
    return frame


def button(text, callback=None, *, primary=False):
    widget = QPushButton(text)
    if primary:
        widget.setProperty("primary", True)
    if callback:
        widget.clicked.connect(callback)
    return widget


def accept_buttons(dialog):
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


class SceneSignals(QObject):
    ready = Signal(object, object, object)


class LoadScene(QRunnable):
    def __init__(self, project, revision, loader):
        super().__init__()
        self.project, self.revision, self.loader = project, revision, loader
        self.signals = SceneSignals()

    def run(self):
        try:
            scene = self.loader.read(self.project)
        except Exception as error:
            self.signals.ready.emit(self.revision, None, str(error))
        else:
            self.signals.ready.emit(self.revision, scene, None)


class MainWindow(QMainWindow):
    def __init__(self, project_path=None):
        super().__init__()
        self.setWindowTitle("TerraBlender")
        self.resize(1450, 900)
        self.setMinimumSize(780, 560)
        self.setStyleSheet(STYLE)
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
        self.scene_loader = SceneLoader()
        self.thread_pool = QThreadPool(self)
        self.thread_pool.setMaxThreadCount(1)

        workspace = QWidget()
        workspace.setObjectName("workspace")
        self.setCentralWidget(workspace)
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(10, 9, 10, 8)
        layout.setSpacing(7)
        layout.addWidget(self.top_bar())
        split = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(split, 1)
        canvases = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(canvases)
        self.source = Viewport(source=True)
        self.output = Viewport(source=False)
        canvases.addWidget(self.viewport_panel("Source", self.source, "Georeferenced inputs"))
        canvases.addWidget(self.viewport_panel("Blender output", self.output, "Published geometry and materials"))
        canvases.addWidget(self.inspector())
        canvases.setSizes([500, 500, 290])
        canvases.setStretchFactor(0, 3)
        canvases.setStretchFactor(1, 3)
        canvases.setStretchFactor(2, 1)
        canvases.setCollapsible(0, False)
        canvases.setCollapsible(1, False)
        split.addWidget(self.queue_panel())
        split.setSizes([650, 200])
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 1)
        for view in (self.source, self.output):
            view.picked.connect(self.select_in_view)
        self.source.camera_changed.connect(lambda camera: self.sync_camera(self.output, camera))
        self.output.camera_changed.connect(lambda camera: self.sync_camera(self.source, camera))
        self.status_counts = label("No project open", muted=True)
        self.statusBar().addPermanentWidget(self.status_counts, 0)
        self.statusBar().showMessage("Create or open a project to begin.")
        self.register_shortcuts()
        self.update_actions()
        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(600)
        self.poll_timer.timeout.connect(self.refresh)
        self.poll_timer.start()
        if project_path:
            self.guarded(lambda: self.set_project(Project.open(project_path)))

    def top_bar(self):
        frame = QFrame()
        frame.setObjectName("topBar")
        toolbar = QHBoxLayout(frame)
        toolbar.setContentsMargins(12, 8, 8, 8)
        toolbar.setSpacing(6)
        title = label("TerraBlender")
        title.setObjectName("wordmark")
        toolbar.addWidget(title)
        self.project_name = label("No project")
        self.project_name.setObjectName("projectName")
        self.project_name.setContentsMargins(10, 0, 0, 0)
        toolbar.addWidget(self.project_name, 1)
        toolbar.addWidget(button("New", self.new_project))
        toolbar.addWidget(button("Open", self.open_project))
        self.area_button = button("Area", self.choose_area)
        toolbar.addWidget(self.area_button)
        self.import_button = button("Import data")
        import_menu = QMenu(self.import_button)
        import_menu.addAction("Building footprints or CityGML", lambda: self.import_dialog("import_buildings"))
        import_menu.addAction("Elevation GeoTIFF", lambda: self.import_dialog("import_raster", "elevation"))
        import_menu.addAction("Orthophoto GeoTIFF", lambda: self.import_dialog("import_raster", "orthoimage"))
        self.import_button.setMenu(import_menu)
        toolbar.addWidget(self.import_button)
        self.settings_button = button("Project settings", self.edit_settings)
        toolbar.addWidget(self.settings_button)
        self.export_button = button("Export")
        menu = QMenu(self.export_button)
        menu.addAction("Assemble Blender scene", lambda: self.enqueue("assemble", {}))
        self.copy_blend_action = menu.addAction("Copy city.blend…", self.copy_blend)
        self.copy_glb_action = menu.addAction("Copy selected building GLB…", self.copy_glb)
        menu.addSeparator()
        menu.addAction("Show project files", self.show_project_files)
        self.export_button.setMenu(menu)
        toolbar.addWidget(self.export_button)
        return frame

    def viewport_panel(self, name, view, description):
        frame = panel()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(5, 5, 5, 5)
        titlebar = QHBoxLayout()
        titlebar.setContentsMargins(5, 0, 1, 0)
        titlebar.addWidget(label(name, heading=True))
        titlebar.addWidget(label(description, muted=True), 1)
        fit = button("Top view", lambda: view.frame(self.scene.bounds if self.scene else None))
        fit.setToolTip("Frame the project from above")
        titlebar.addWidget(fit)
        layout.addLayout(titlebar)
        layout.addWidget(view, 1)
        return frame

    def inspector(self):
        frame = panel()
        frame.setMinimumWidth(210)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(9, 8, 9, 8)
        layout.addWidget(label("Buildings", heading=True))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter by building or street")
        self.search.textChanged.connect(self.rebuild_building_list)
        layout.addWidget(self.search)
        self.building_list = QListWidget()
        self.building_list.setAccessibleName("Project buildings")
        self.building_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.building_list.itemSelectionChanged.connect(self.select_from_list)
        layout.addWidget(self.building_list, 3)
        bar = QHBoxLayout()
        select_all = button("Select listed", self.select_listed)
        bar.addWidget(select_all)
        self.link = QCheckBox("Link views")
        self.link.setChecked(True)
        bar.addWidget(self.link)
        layout.addLayout(bar)
        self.inspector_text = QPlainTextEdit()
        self.inspector_text.setAccessibleName("Selection metadata and provenance")
        self.inspector_text.setReadOnly(True)
        self.inspector_text.setMinimumHeight(72)
        self.inspector_text.setMaximumHeight(155)
        layout.addWidget(self.inspector_text, 2)
        self.generate_button = button("Generate selected", lambda: self.generation_dialog("all"), primary=True)
        layout.addWidget(self.generate_button)
        self.stage_button = button("Regenerate stage")
        stages = QMenu(self.stage_button)
        for name, stage in (("Geometry", "geometry"), ("Materials", "materials"), ("Façade details", "details")):
            stages.addAction(name, lambda checked=False, stage=stage: self.generation_dialog(stage))
        self.stage_button.setMenu(stages)
        layout.addWidget(self.stage_button)
        return frame

    def queue_panel(self):
        frame = panel()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(8, 5, 8, 6)
        header = QHBoxLayout()
        header.addWidget(label("Job queue", heading=True), 1)
        self.pause_button = button("Pause queue", self.toggle_queue)
        self.cancel_button = button("Cancel job", lambda: self.job_action("cancel"))
        self.retry_button = button("Retry", lambda: self.job_action("retry"))
        self.log_button = button("View log", lambda: self.job_action("log"))
        for control in (self.pause_button, self.cancel_button, self.retry_button, self.log_button):
            header.addWidget(control)
        layout.addLayout(header)
        self.queue = QTableWidget(0, 5)
        self.queue.setHorizontalHeaderLabels(["Job", "Building", "Status", "Progress", "Device"])
        self.queue.setAlternatingRowColors(True)
        self.queue.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.queue.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue.verticalHeader().hide()
        self.queue.verticalHeader().setDefaultSectionSize(24)
        self.queue.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.queue.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.queue.itemSelectionChanged.connect(self.update_actions)
        self.queue.cellDoubleClicked.connect(lambda *_: self.job_action("log"))
        layout.addWidget(self.queue)
        return frame

    def register_shortcuts(self):
        for shortcut, callback in ((QKeySequence.StandardKey.New, self.new_project),
                                   (QKeySequence.StandardKey.Open, self.open_project)):
            action = QAction(self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            self.addAction(action)

    def guarded(self, callback):
        try:
            return callback()
        except (ValueError, OSError, RuntimeError) as error:
            QMessageBox.warning(self, "TerraBlender", str(error))
            return None

    def new_project(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose an empty project directory")
        if directory:
            self.guarded(lambda: self.set_project(Project.create(directory)))

    def open_project(self):
        directory = QFileDialog.getExistingDirectory(self, "Open a TerraBlender project")
        if directory:
            self.guarded(lambda: self.set_project(Project.open(directory)))

    def set_project(self, project):
        self.project, self.scene = project, None
        self.project_name.setText(project.settings()["name"])
        self.setWindowTitle(f"TerraBlender · {project.settings()['name']}")
        self.scene_revision, self.job_signature = None, None
        self.selected.clear()
        self.buildings.clear()
        self.search.clear()
        for view in (self.source, self.output):
            view.set_scene([], {}, None)
        self.rebuild_building_list()
        self.worker_failures.discard(project.path)
        self.refresh()
        if any(job["state"] in {"running", "publishing"} for job in self.jobs.values()):
            self.ensure_worker()

    def sync_camera(self, target, camera):
        if self.link.isChecked():
            target.set_camera(camera)

    def choose_area(self):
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
        picker = RegionPicker(bounds, self, coverage=coverage)
        if picker.exec() == QDialog.DialogCode.Accepted:
            if picker.action in {"download", "elevation"}:
                self.guarded(lambda: self.project.set_region(picker.bounds))
                self.enqueue("fetch_osm" if picker.action == "download" else "fetch_elevation",
                             {"bounds": picker.bounds})
            elif picker.action == "select" and self.buildings and settings["crs"]:
                region = Region(*picker.bounds)
                areas = unary_union([local_geometry(box(*part.values()), WGS84, settings) for part in region.parts()])
                self.selected = {self.scene.buildings[index]["id"]
                                 for index in self.scene.spatial_index.query(areas, predicate="intersects")}
                self.selection_changed()
            else:
                self.guarded(lambda: self.project.set_region(picker.bounds))
                self.statusBar().showMessage("Project area saved.", 6000)

    def import_dialog(self, kind, raster_kind=None):
        filters = ("Buildings (*.geojson *.json *.gml *.xml *.citygml)" if kind == "import_buildings"
                   else "GeoTIFF (*.tif *.tiff)")
        if raster_kind:
            paths, _ = QFileDialog.getOpenFileNames(self, "Import GeoTIFF files", "", filters)
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Import source data", "", filters)
            paths = [path] if path else []
        for path in paths:
            if not self.confirm_import(path, kind, raster_kind):
                break

    def confirm_import(self, path, kind, raster_kind):
        dialog = QDialog(self)
        dialog.setWindowTitle("Source information")
        form = QFormLayout(dialog)
        form.addRow(label(Path(path).name, heading=True))
        licence = QLineEdit()
        licence.setPlaceholderText("Enter the licence or source attribution")
        form.addRow("Licence / attribution", licence)
        crs = QLineEdit()
        crs.setPlaceholderText("Use the file’s CRS or WGS 84 for GeoJSON")
        if kind == "import_buildings":
            form.addRow("Override source CRS", crs)
        fields = {}
        if raster_kind:
            try:
                native = geographic_bounds(Path(path))
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "GeoTIFF import", str(error))
                return
            form.addRow(label("Confirm or edit the WGS 84 bounds (degrees).", muted=True))
            for name, value in zip(("West", "South", "East", "North"), native or [0.] * 4):
                spin = QDoubleSpinBox()
                limit = 180 if name in {"West", "East"} else 90
                spin.setDecimals(9)
                spin.setRange(-limit, limit)
                spin.setValue(value)
                fields[name] = spin
            for name in ("North", "South", "East", "West"):
                form.addRow(name, fields[name])
        if raster_kind == "elevation":
            form.addRow(label("Use a single-band elevation raster with heights in metres.", muted=True))
        form.addRow(accept_buttons(dialog))
        while dialog.exec() == QDialog.DialogCode.Accepted:
            payload = {"path": path, "kind": raster_kind, "licence": licence.text(), "crs": crs.text().strip() or None}
            if fields:
                try:
                    region = Region(*(fields[key].value() for key in ("West", "South", "East", "North")))
                except ValueError as error:
                    QMessageBox.warning(self, "Raster bounds", str(error))
                    continue
                payload["bounds"] = region.values()
            self.enqueue(kind, payload)
            return True
        return False

    def edit_settings(self):
        if not self.project:
            return
        settings = self.project.settings()
        dialog = QDialog(self)
        dialog.setWindowTitle("Project settings")
        form = QFormLayout(dialog)
        name = QLineEdit(settings["name"])
        cores = QSpinBox()
        cores.setRange(1, 8)
        cores.setValue(settings["cpu_workers"])
        devices = QLineEdit(", ".join(map(str, settings["cuda_devices"])))
        devices.setPlaceholderText("Optional device indices, e.g. 0, 1")
        form.addRow("Name", name)
        form.addRow("Parallel CPU jobs", cores)
        form.addRow("CUDA devices", devices)
        form.addRow("Projected CRS", label(settings["crs"] or "Set on the first import"))
        form.addRow(label("Import, geometry, and Blender jobs run on CPU.", muted=True))
        form.addRow(accept_buttons(dialog))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            def save():
                indices = [int(value.strip()) for value in devices.text().split(",") if value.strip()]
                if len(indices) != len(set(indices)) or any(index < 0 for index in indices):
                    raise ValueError("Enter distinct non-negative CUDA device indices.")
                updated = self.project.mutate_settings(lambda data: data.update(
                    name=name.text().strip() or settings["name"], cpu_workers=cores.value(), cuda_devices=indices))
                self.project_name.setText(updated["name"])
                self.setWindowTitle(f"TerraBlender · {updated['name']}")

            self.guarded(save)

    def generation_dialog(self, stage):
        if not self.selected or not self.project:
            return
        defaults = self.project.settings()["generation"]
        if len(self.selected) == 1:
            asset = self.buildings[next(iter(self.selected))].get("asset_settings")
            if asset:
                defaults = {**defaults, **json.loads(asset)}
        dialog = QDialog(self)
        dialog.setWindowTitle("Building generation")
        form = QFormLayout(dialog)
        form.addRow(label(f"{len(self.selected)} selected · {stage.title()} stage", heading=True))
        wall = QLineEdit(defaults["wall_color"])
        roof = QLineEdit(defaults["roof_color"])
        height = QDoubleSpinBox()
        height.setRange(0.1, 2000)
        height.setSuffix(" m")
        height.setValue(defaults["estimated_height"])
        allow_height = QCheckBox("Allow an estimate when source height is missing")
        allow_height.setChecked(defaults["allow_estimates"])
        details = QCheckBox("Add inferred windows and doors to footprint extrusions")
        details.setChecked(defaults["facade_details"])
        if stage in {"all", "geometry"}:
            form.addRow(allow_height)
            form.addRow("Estimated height", height)
        if stage in {"all", "geometry", "materials"}:
            form.addRow("Wall color (hex)", wall)
            form.addRow("Roof color (hex)", roof)
        if stage in {"all", "geometry", "details"}:
            form.addRow(details)
        form.addRow(accept_buttons(dialog))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            options = {"wall_color": wall.text().strip(), "roof_color": roof.text().strip(),
                       "estimated_height": height.value(), "allow_estimates": allow_height.isChecked(),
                       "facade_details": details.isChecked()}
            self.enqueue("generate", {"stage": stage, "options": options}, sorted(self.selected))

    def enqueue(self, kind, payload, building_ids=None):
        if not self.project:
            return
        self.worker_failures.discard(self.project.path)
        self.guarded(lambda: self.project.enqueue(kind, payload, building_ids))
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
                    [sys.executable, "-m", "terrablender", "--worker", str(project.path)],
                    cwd=project.path, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=os.name != "nt",
                )
        except OSError as error:
            self.worker_failures.add(project.path)
            self.statusBar().showMessage(f"The worker could not start. {error}")

    def refresh(self):
        for path, worker in list(self.projects_running.items()):
            status = worker.poll()
            if status is not None:
                del self.projects_running[path]
                if status:
                    self.worker_failures.add(path)
                    self.statusBar().showMessage("The background worker stopped. See logs/worker.log in the project.")
        if not self.project:
            return
        rows = self.project.jobs()
        paused = self.project.state("queue_paused", False)
        self.pause_button.setText("Resume queue" if paused else "Pause queue")
        if not paused and any(row["state"] == "queued" for row in rows):
            self.ensure_worker()
        if rows != self.job_signature:
            self.job_signature = rows
            self.show_jobs(rows)
        revision = (self.project.path, self.project.revision())
        if revision != self.scene_revision and self.scene_task is None:
            self.scene_revision = revision
            self.scene_task = LoadScene(self.project, revision, self.scene_loader)
            self.scene_task.signals.ready.connect(self.scene_loaded)
            self.thread_pool.start(self.scene_task)

    def scene_loaded(self, revision, scene, error):
        self.scene_task = None
        if not self.project or revision[0] != self.project.path:
            return
        if error:
            self.statusBar().showMessage(f"Scene data could not be loaded. {error}")
            return
        frame = not self.scene or not self.scene.bounds or (scene.bounds and any(
            scene.bounds[0][i] < self.scene.bounds[0][i] or scene.bounds[1][i] > self.scene.bounds[1][i]
            for i in (0, 1)))
        self.scene = scene
        self.buildings = {row["id"]: row for row in scene.buildings}
        self.selected.intersection_update(self.buildings)
        statuses = {identity: row["display_status"] for identity, row in self.buildings.items()}
        self.source.set_scene(scene.source, statuses, scene.bounds)
        self.output.set_scene(scene.output, statuses, scene.bounds)
        if frame:
            self.source.frame(scene.bounds)
            self.output.frame(scene.bounds)
        self.rebuild_building_list()
        self.status_counts.setText(f"{len(self.buildings)} buildings  ·  {sum(bool(row['active_version']) for row in scene.buildings)} generated")
        if scene.warnings:
            self.statusBar().showMessage(scene.warnings[0], 12000)
        elif self.project.settings()["crs"]:
            self.statusBar().showMessage(f"{self.project.settings()['crs']}  ·  Metres  ·  {self.project.path.name}")

    def rebuild_building_list(self):
        query = self.search.text().casefold().strip()
        with QSignalBlocker(self.building_list):
            self.building_list.clear()
            for identity, row in self.buildings.items():
                properties = json.loads(row["properties"])
                street = str(properties.get("addr:street") or properties.get("street") or "")
                if query and query not in f"{row['name']} {street} {row['external_id']}".casefold():
                    continue
                status = row["display_status"]
                item = QListWidgetItem(f"{row['name']}  ·  {status}")
                item.setData(Qt.ItemDataRole.UserRole, identity)
                item.setForeground(QColor(STATUS_COLORS[status]))
                item.setToolTip(f"{row['provider']} / {row['external_id']}")
                self.building_list.addItem(item)
                item.setSelected(identity in self.selected)
        self.selection_changed(update_list=False)

    def select_from_list(self):
        self.selected = {item.data(Qt.ItemDataRole.UserRole) for item in self.building_list.selectedItems()}
        self.selection_changed(update_list=False)

    def select_listed(self):
        self.building_list.selectAll()

    def select_in_view(self, identity, extend):
        if not extend:
            self.selected.clear()
        if identity:
            self.selected.symmetric_difference_update({identity})
        self.selection_changed()

    def selection_changed(self, update_list=True):
        if update_list:
            with QSignalBlocker(self.building_list):
                for index in range(self.building_list.count()):
                    item = self.building_list.item(index)
                    item.setSelected(item.data(Qt.ItemDataRole.UserRole) in self.selected)
        for view in (self.source, self.output):
            view.set_selection(self.selected)
        if len(self.selected) == 1:
            row = self.buildings[next(iter(self.selected))]
            metadata = json.loads(row["source_metadata"])
            asset = json.loads(row["asset_settings"]) if row["asset_settings"] else {}
            facts = [row["name"], f"{row['provider']} / {row['external_id']}", f"Stable ID {row['id']}",
                     f"Licence {metadata['licence']}"]
            if metadata.get("attribution"):
                facts.append(metadata["attribution"])
            if row["height"]:
                facts.append(f"Source height {row['height']:.2f} m · {row['height_source']}")
            if asset:
                facts += [asset["mesh_source"], f"{asset['height']:.2f} m · {asset['height_source']}", asset["elevation_source"]]
                if asset.get("facade_details"):
                    facts.append("Façade details are procedural estimates.")
            if row["job_error"]:
                facts.append(row["job_error"])
            self.inspector_text.setPlainText("\n".join(facts))
        elif self.selected:
            self.inspector_text.setPlainText(f"{len(self.selected)} buildings selected.")
        else:
            self.inspector_text.setPlainText("Select buildings in a viewport or the list.")
        self.update_actions()

    def current_job(self):
        row = self.queue.currentRow()
        if row >= 0 and self.queue.selectedItems() and (item := self.queue.item(row, 0)):
            return self.jobs.get(item.data(Qt.ItemDataRole.UserRole))
        return None

    def toggle_queue(self):
        if self.project:
            self.guarded(lambda: self.project.pause_queue(not self.project.state("queue_paused", False)))
            self.refresh()

    def show_jobs(self, jobs):
        current = self.current_job()
        self.jobs = {job["id"]: job for job in jobs}
        with QSignalBlocker(self.queue):
            self.queue.setRowCount(len(jobs))
            self.queue.clearSelection()
            for i, job in enumerate(jobs):
                role = JOB_LABELS.get(job["kind"], job["kind"])
                values = (role, job["building_name"] or "—", job["state"].title(),
                          job["error"] or job["progress"], job["device"])
                for j, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setToolTip(value)
                    item.setData(Qt.ItemDataRole.UserRole, job["id"])
                    self.queue.setItem(i, j, item)
                if current and current["id"] == job["id"]:
                    self.queue.selectRow(i)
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
                path = self.project.file(f"logs/{job['id']}.log")
                dialog = QDialog(self)
                dialog.setWindowTitle("Job log")
                dialog.resize(780, 480)
                layout = QVBoxLayout(dialog)
                output = QPlainTextEdit()
                output.setReadOnly(True)
                if path.is_file():
                    with path.open("rb") as stream:
                        stream.seek(max(0, path.stat().st_size - 100_000))
                        output.setPlainText(stream.read().decode(errors="replace"))
                else:
                    output.setPlainText("The job has no log yet.")
                layout.addWidget(output)
                layout.addWidget(button("Close", dialog.accept))
                dialog.exec()
        self.refresh()

    def update_actions(self):
        has_project = self.project is not None
        for control in (self.import_button, self.area_button, self.settings_button, self.export_button):
            control.setEnabled(has_project)
        self.generate_button.setEnabled(bool(self.selected))
        self.stage_button.setEnabled(bool(self.selected))
        self.pause_button.setEnabled(has_project)
        self.copy_blend_action.setEnabled(has_project and (self.project.path / "output/city.blend").is_file())
        self.copy_glb_action.setEnabled(len(self.selected) == 1 and bool(self.buildings[next(iter(self.selected))]["asset_path"]))
        job = self.current_job()
        self.cancel_button.setEnabled(bool(job and job["state"] in {"queued", "running"}))
        self.retry_button.setEnabled(bool(job and job["state"] in {"failed", "cancelled", "interrupted"}))
        self.log_button.setEnabled(bool(job))

    def copy_artifact(self, source, filter_text):
        name, _ = QFileDialog.getSaveFileName(self, "Copy exported asset", source.name, filter_text)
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
