"""Building workshop: one building's LoD2 input and generated output, with its generation settings."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea, QSplitter,
    QVBoxLayout, QWidget,
)

from .dialogs import ROOF_COLORS, STAGES, WALL_COLORS, ColorBox, form_layout, note
from . import segmentation
from .balconies import BALCONY_DEFAULTS, BALCONY_DEPTHS, BALCONY_MODES
from .openings import OPENING_DEFAULTS, OPENING_MODES
from .photo_facades import PHOTO_DEFAULTS
from .theme import COLORS, dot, icon
from .viewport import STATUS_COLORS, DisplayMesh, Viewport

INPUT_COLORS = {"roof": "#b5705a", "wall": "#d9d2c4", "ground": "#7d7a74"}
ORDERS = {"list": "Next pending in the building list", "nearest": "Nearest pending building"}
GENERATION_DEFAULTS = {
    "stage": "all", "estimated_height": 9.0, "allow_estimates": False, "wall_color": "#b0a18c",
    "roof_color": "#66534c", "facade_details": False, "photo_facades": False, **PHOTO_DEFAULTS,
    **OPENING_DEFAULTS,
    **BALCONY_DEFAULTS,
}
WORKSHOP_DEFAULTS = {"auto_generate": False, "auto_order": "list"}


def input_mesh(identity, triangles: np.ndarray) -> DisplayMesh | None:
    """The source LoD2 surfaces of one building, coloured by orientation."""
    if not len(triangles):
        return None
    triangles = np.asarray(triangles, dtype=np.float64)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    upward = normals[:, 2] / np.where(lengths > 0, lengths, 1)
    colors = [INPUT_COLORS["roof"] if value > 0.25 else INPUT_COLORS["ground"] if value < -0.25
              else INPUT_COLORS["wall"] for value in upward]
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3).tolist()
    return DisplayMesh.create(identity, {"vertices": vertices, "faces": faces}, colors)


def mesh_bounds(meshes):
    points = [mesh.vertices for mesh in meshes if len(mesh.vertices)]
    if not points:
        return None
    stacked = np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1, 3) for p in points])
    return tuple(map(float, stacked.min(axis=0))), tuple(map(float, stacked.max(axis=0)))


class OrbitView(Viewport):
    """A small view that orbits one building: drag to rotate, middle-drag to pan, scroll to zoom."""

    def __init__(self, empty_text, parent=None):
        super().__init__(source=False, parent=parent)
        self.empty_text = empty_text
        self.target = np.zeros(3)
        self.orbit_at = None
        self.setMinimumSize(160, 150)
        self.setAccessibleName(empty_text)

    def empty_message(self):
        return self.empty_text

    def controls_text(self):
        return "Drag rotate · Scroll zoom" if self.width() < 330 else \
            "Drag rotate · Middle-drag pan · Scroll zoom · Double-click frame"

    def show_meshes(self, meshes, bounds, reframe):
        self.set_scene(meshes, {}, bounds)
        if reframe and bounds:
            self.frame_building(bounds)

    def frame_building(self, bounds):
        (west, south, low), (east, north, high) = bounds
        self.target = np.array([(west + east) / 2, (south + north) / 2, low + (high - low) * 0.45])
        # Fit the bounding sphere in the smaller view dimension (the focal length spans 0.94 of it).
        radius = 0.5 * math.dist((west, south, low), (east, north, high))
        self.camera.yaw, self.camera.pitch = math.radians(35), math.radians(-28)
        self.camera.distance = max(4.0, radius / 0.94 * 2.3)
        self.place()

    def place(self):
        forward, _, _ = self.camera.basis()
        self.camera.x, self.camera.y, self.camera.z = self.target - forward * self.camera.distance
        self.changed()

    def set_orbit(self, camera, target):
        self.camera.yaw, self.camera.pitch, self.camera.distance = camera.yaw, camera.pitch, camera.distance
        self.target = np.array(target, dtype=np.float64)
        forward, _, _ = self.camera.basis()
        self.camera.x, self.camera.y, self.camera.z = self.target - forward * self.camera.distance
        self.update()

    def wheelEvent(self, event):
        self.camera.distance = max(1.0, self.camera.distance * 1.12 ** (-event.angleDelta().y() / 120))
        self.place()

    def mousePressEvent(self, event):
        self.setFocus()
        if event.button() == Qt.MouseButton.LeftButton:
            self.orbit_at = event.position()
        elif event.button() == Qt.MouseButton.MiddleButton:
            self.pan_at = event.position()

    def mouseDoubleClickEvent(self, event):
        if self.bounds:
            self.frame_building(self.bounds)

    def mouseMoveEvent(self, event):
        if self.orbit_at is not None:
            delta = event.position() - self.orbit_at
            self.orbit_at = event.position()
            self.camera.yaw += delta.x() * 0.008
            self.camera.pitch = max(-1.5, min(0.35, self.camera.pitch - delta.y() * 0.008))
            self.place()
        elif self.pan_at is not None:
            _, right, up = self.camera.basis()
            delta = event.position() - self.pan_at
            self.pan_at = event.position()
            self.target += (-delta.x() * right + delta.y() * up) * self.camera.distance / max(self.height(), 1)
            self.place()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.orbit_at = None
        elif event.button() == Qt.MouseButton.MiddleButton:
            self.pan_at = None

    def keyPressEvent(self, event):
        event.ignore()


def combo(items, value):
    box = QComboBox()
    # Long entries must not make a panel wider than the space it has.
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(10)
    for text, data in items:
        box.addItem(text, data)
    index = box.findData(value)
    if index < 0:
        box.addItem(str(value), value)
        index = box.count() - 1
    box.setCurrentIndex(index)
    return box


class BuildingWorkshop(QWidget):
    """Shows one building and the settings used to generate it. Every setting change is emitted at once,
    so the window can save it in the project."""

    generate_requested = Signal(str, str, dict)      # building id, stage, options
    settings_changed = Signal(dict)
    workshop_changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.building = None
        self.photo_count = 0
        self.setMinimumWidth(300)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        self.status_dot = QLabel()
        header.addWidget(self.status_dot)
        self.title = QLabel("No building selected")
        self.title.setProperty("role", "heading")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        header.addWidget(self.title, 1)
        self.status = QLabel("")
        self.status.setProperty("role", "muted")
        header.addWidget(self.status)
        layout.addLayout(header)
        self.subtitle = note("Click a building in a 3D view or in the Buildings list.", "faint")
        layout.addWidget(self.subtitle)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        previews = QWidget()
        grid = QGridLayout(previews)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        self.input_view = OrbitView("Source geometry of the selected building")
        self.output_view = OrbitView("Not generated yet. Choose settings below and select Generate.")
        self.input_caption = note("", "faint")
        self.output_caption = note("", "faint")
        # Headings, views and captions on shared rows, so both views keep the same size.
        for column, (title, view, caption) in enumerate((("INPUT · LoD2", self.input_view, self.input_caption),
                                                         ("OUTPUT · LoD3", self.output_view, self.output_caption))):
            heading = QLabel(title)
            heading.setProperty("role", "section")
            grid.addWidget(heading, 0, column)
            frame = QFrame()
            frame.setObjectName("viewPanel")
            inner = QVBoxLayout(frame)
            inner.setContentsMargins(1, 1, 1, 1)
            inner.addWidget(view)
            grid.addWidget(frame, 1, column)
            caption.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            grid.addWidget(caption, 2, column)
            grid.setColumnStretch(column, 1)
        grid.setRowStretch(1, 1)
        self.input_view.camera_changed.connect(lambda camera: self.output_view.set_orbit(camera, self.input_view.target))
        self.output_view.camera_changed.connect(lambda camera: self.input_view.set_orbit(camera, self.output_view.target))
        splitter.addWidget(previews)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings = QWidget()
        scroll.setWidget(settings)
        form = form_layout()
        settings.setLayout(form)
        self.form = form
        self.widgets = {}

        def section(text):
            heading = QLabel(text)
            heading.setProperty("role", "section")
            form.addRow(heading)

        g = GENERATION_DEFAULTS
        section("GENERATION")
        self.widgets["stage"] = combo([(text, key) for key, text in STAGES.items()], g["stage"])
        form.addRow("Stage", self.widgets["stage"])
        section("GEOMETRY")
        self.widgets["allow_estimates"] = combo([("Use source heights only", False),
                                                 ("Estimate when the source has no height", True)], False)
        form.addRow("Missing heights", self.widgets["allow_estimates"])
        self.widgets["estimated_height"] = combo(
            [(f"{n} storey{'s' if n > 1 else ''} · {n * 3} m", float(n * 3)) for n in range(1, 21)], 9.0)
        form.addRow("Estimated height", self.widgets["estimated_height"])
        section("MATERIALS")
        self.widgets["wall_color"] = ColorBox(WALL_COLORS, g["wall_color"])
        self.widgets["roof_color"] = ColorBox(ROOF_COLORS, g["roof_color"])
        form.addRow("Wall", self.widgets["wall_color"])
        form.addRow("Roof", self.widgets["roof_color"])
        section("FAÇADE PHOTOGRAPHS · TEXTURE2LOD3")
        self.widgets["photo_facades"] = combo([("Wall material only", False),
                                               ("Project street photographs", True)], False)
        form.addRow("Façade photos", self.widgets["photo_facades"])
        self.widgets["photos_per_facade"] = combo(
            [(f"{n} photograph{'s' if n > 1 else ''} per façade", n) for n in (1, 2, 3, 4, 6, 8)],
            g["photos_per_facade"])
        form.addRow("Candidates", self.widgets["photos_per_facade"])
        self.widgets["photo_distance_m"] = combo(
            [(f"Within {n} m", float(n)) for n in (30, 50, 70, 100, 150)], g["photo_distance_m"])
        form.addRow("Search radius", self.widgets["photo_distance_m"])
        self.widgets["texel_cm"] = combo(
            [("2 cm per texel · finest", 2.0), ("4 cm per texel", 4.0), ("8 cm per texel", 8.0),
             ("16 cm per texel · smallest files", 16.0)], g["texel_cm"])
        form.addRow("Resolution", self.widgets["texel_cm"])
        self.widgets["max_texture_px"] = combo(
            [(f"{n:,} px", n) for n in (1024, 2048, 4096, 8192)], g["max_texture_px"])
        form.addRow("Largest texture", self.widgets["max_texture_px"])
        self.widgets["refine_poses"] = combo(
            [("Refine from building edges", True), ("Use reported camera poses", False)], True)
        form.addRow("Camera poses", self.widgets["refine_poses"])
        self.widgets["blend_photos"] = combo(
            [("Match colours and blend seams", True), ("Best photograph per texel", False)], True)
        form.addRow("Seams", self.widgets["blend_photos"])
        section("WINDOWS AND DOORS · LoD3")
        self.widgets["openings"] = combo([(text, key) for key, text in OPENING_MODES.items()], g["openings"])
        form.addRow("Openings", self.widgets["openings"])
        self.widgets["opening_sensitivity"] = combo(
            [("Low · only clear windows", "low"), ("Medium", "medium"), ("High · more windows, more mistakes", "high")],
            g["opening_sensitivity"])
        form.addRow("Sensitivity", self.widgets["opening_sensitivity"])
        self.widgets["opening_device"] = combo(
            [(text, key) for key, text in segmentation.DEVICES.items()], g["opening_device"])
        form.addRow("Run on", self.widgets["opening_device"])
        self.widgets["opening_refine"] = combo(
            [("Refine with SAM 2 segmentation", True), ("Detector boxes only · faster", False)], g["opening_refine"])
        form.addRow("Outlines", self.widgets["opening_refine"])
        ok, reason = segmentation.installed()
        self.ai_note = note("" if ok else reason, "faint")
        self.ai_note.setWordWrap(True)
        self.ai_available = ok
        form.addRow(self.ai_note)
        self.widgets["opening_depth_m"] = combo(
            [(f"{depth * 100:g} cm deep", depth) for depth in (0.1, 0.2, 0.3, 0.45)], g["opening_depth_m"])
        form.addRow("Reveal", self.widgets["opening_depth_m"])
        self.widgets["balconies"] = combo([(text, key) for key, text in BALCONY_MODES.items()], g["balconies"])
        form.addRow("Balconies", self.widgets["balconies"])
        self.widgets["balcony_depth_m"] = combo(
            [(f"{depth:g} m deep" + (" · railing only" if depth < 0.5 else ""), depth) for depth in BALCONY_DEPTHS],
            g["balcony_depth_m"])
        form.addRow("Projection", self.widgets["balcony_depth_m"])
        section("PROCEDURAL DETAILS")
        self.widgets["facade_details"] = combo(
            [("None", False), ("Inferred windows and doors (procedural estimate)", True)], False)
        form.addRow("Façade details", self.widgets["facade_details"])
        self.hint = note("Photographs are ranked per façade by view angle, distance, occlusion and resolution, "
                         "aligned to building edges and projected onto the walls. Uncovered wall areas keep the "
                         "wall material. Detected windows and doors are cut into photographed walls with reveals, "
                         "frames, sills and the photographed glass; they are estimates. AI segmentation (Grounding DINO and "
                         "SAM 2, run locally) finds many more windows than image analysis; its models are downloaded "
                         "once into the project. Balconies are detected by AI segmentation; their projection is the depth "
                         "setting, because photographs do not measure it. Procedural "
                         "details are only used where no openings were detected.", "faint")
        form.addRow(self.hint)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([420, 300])
        layout.addWidget(splitter, 1)

        self.progress_text = note("", "muted")
        layout.addWidget(self.progress_text)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(4)
        self.progress.hide()
        layout.addWidget(self.progress)
        auto_row = QHBoxLayout()
        self.auto = QPushButton("Auto generate")
        self.auto.setObjectName("toggle")
        self.auto.setCheckable(True)
        self.auto.setIcon(icon("play"))
        self.auto.setToolTip("When this building is finished, generate the next one with the same settings.")
        self.auto.toggled.connect(lambda on: self.auto.setText("Auto generate · on" if on else "Auto generate"))
        auto_row.addWidget(self.auto)
        self.order = combo([(text, key) for key, text in ORDERS.items()], "list")
        self.order.setToolTip("Which building is generated next")
        auto_row.addWidget(self.order, 1)
        layout.addLayout(auto_row)
        self.next_label = note("", "faint")
        layout.addWidget(self.next_label)
        self.generate_button = QPushButton("Generate building")
        self.generate_button.setProperty("primary", True)
        self.generate_button.setIcon(icon("generate", accent=True))
        self.generate_button.clicked.connect(self.request_generation)
        layout.addWidget(self.generate_button)

        for widget in self.widgets.values():
            widget.currentIndexChanged.connect(self.emit_settings)
        self.auto.toggled.connect(self.emit_workshop)
        self.order.currentIndexChanged.connect(self.emit_workshop)
        self.refresh_rows()
        self.set_building(None)

    # ------------------------------------------------------------- settings
    def values(self) -> dict:
        return {key: widget.value() if isinstance(widget, ColorBox) else widget.currentData()
                for key, widget in self.widgets.items()}

    def set_values(self, settings: dict, workshop: dict) -> None:
        values = {**GENERATION_DEFAULTS, **settings}
        for key, widget in self.widgets.items():
            with QSignalBlocker(widget):
                if isinstance(widget, ColorBox):
                    widget.set_value(values[key])
                else:
                    index = widget.findData(values[key])
                    if index < 0:
                        widget.addItem(str(values[key]), values[key])
                        index = widget.count() - 1
                    widget.setCurrentIndex(index)
        state = {**WORKSHOP_DEFAULTS, **workshop}
        self.set_auto(bool(state["auto_generate"]))
        with QSignalBlocker(self.order):
            self.order.setCurrentIndex(max(0, self.order.findData(state["auto_order"])))
        self.refresh_rows()

    def set_auto(self, on: bool) -> None:
        """Change auto generate without emitting a change."""
        with QSignalBlocker(self.auto):
            self.auto.setChecked(on)
        self.auto.setText("Auto generate · on" if on else "Auto generate")

    def workshop_state(self) -> dict:
        return {"auto_generate": self.auto.isChecked(), "auto_order": self.order.currentData()}

    def emit_settings(self, *args):
        self.refresh_rows()
        self.settings_changed.emit(self.values())

    def emit_workshop(self, *args):
        self.workshop_changed.emit(self.workshop_state())

    def refresh_rows(self):
        values = self.values()
        stage = values["stage"]
        geometry = stage in {"all", "geometry", "photos"}
        photos = (stage == "photos" or (stage in {"all", "geometry"} and values["photo_facades"]))
        visible = {
            "allow_estimates": geometry, "estimated_height": geometry and values["allow_estimates"],
            "wall_color": stage != "details", "roof_color": stage != "details",
            "photo_facades": stage in {"all", "geometry"},
            "facade_details": stage in {"all", "geometry", "details"},
        }
        for key in PHOTO_DEFAULTS:
            visible[key] = photos
        visible["openings"] = photos
        visible["opening_sensitivity"] = visible["opening_depth_m"] = photos and values["openings"] != "none"
        ai = values["openings"] == "ai" or values["balconies"] == "ai"
        visible["opening_device"] = visible["opening_refine"] = photos and ai
        visible["balconies"] = photos
        visible["balcony_depth_m"] = photos and values["balconies"] == "ai"
        self.form.setRowVisible(self.ai_note, photos and ai and not self.ai_available)
        for key, widget in self.widgets.items():
            self.form.setRowVisible(widget, visible.get(key, True))
        count = f" ({self.photo_count:,} in the project)" if self.photo_count else " (none downloaded)"
        self.widgets["photo_facades"].setItemText(1, "Project street photographs" + count)

    def request_generation(self):
        if self.building:
            values = self.values()
            stage = values.pop("stage")
            if stage == "photos":
                values["photo_facades"] = True
            self.generate_requested.emit(self.building["id"], stage, values)

    # ------------------------------------------------------------- building
    def set_photo_count(self, count):
        self.photo_count = count
        self.refresh_rows()

    def set_building(self, row, input_meshes=(), output_meshes=(), reframe=True):
        self.building = row
        self.generate_button.setEnabled(row is not None)
        if row is None:
            self.title.setText("No building selected")
            self.status.setText("")
            self.status_dot.clear()
            self.subtitle.setText("Click a building in a 3D view or in the Buildings list.")
            self.input_view.show_meshes([], None, False)
            self.output_view.show_meshes([], None, False)
            self.input_caption.setText("")
            self.output_caption.setText("")
            return
        status = row.get("display_status", "Pending")
        self.output_view.empty_text = {
            "Queued": "Waiting in the job queue", "Processing": "Generating…",
            "Failed": "Generation failed. See the job log, adjust the settings and generate again.",
        }.get(status, "Not generated yet. Choose settings below and select Generate.")
        self.title.setText(row["name"])
        self.status.setText(status)
        self.status_dot.setPixmap(dot(STATUS_COLORS.get(status, COLORS["faint"])).pixmap(10, 10))
        self.subtitle.setText(f"{row['provider']} · {row['external_id']}")
        bounds = mesh_bounds(list(input_meshes) + list(output_meshes))
        self.input_view.show_meshes(list(input_meshes), bounds, reframe)
        self.output_view.show_meshes(list(output_meshes), bounds, reframe)
        if not reframe:
            self.output_view.set_orbit(self.input_view.camera, self.input_view.target)
        self.input_caption.setText("CityGML surfaces" if row.get("has_surfaces") else
                                   f"Footprint extruded to {row['height']:.1f} m" if row.get("height") else
                                   "Footprint only; no source height")

    def set_output_summary(self, text):
        self.output_caption.setText(text)

    def set_job(self, job, next_name=None):
        if job and job["state"] in {"queued", "running", "publishing"}:
            state = "Queued" if job["state"] == "queued" else job["progress"] or "Running"
            self.progress_text.setText(state)
            self.progress.show()
        elif job and job["state"] in {"failed", "interrupted"}:
            self.progress_text.setText(f"Failed: {job['error'] or job['progress']}")
            self.progress.hide()
        else:
            self.progress_text.setText("")
            self.progress.hide()
        self.next_label.setText(f"Next: {next_name}" if next_name and self.auto.isChecked() else "")

