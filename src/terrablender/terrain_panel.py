"""The terrain tool: settings for a game-ready terrain, its status and the 1:X game scale."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QLabel, QScrollArea, QFrame, QVBoxLayout, QWidget

from .dialogs import form_layout, note, section
from .game_terrain import (AREA_MODES, CHUNKS, COARSE_CELL_M, ENGINES, PADS, SCALE_RANGE, SMOOTHING, SPACINGS, STREET_KM2,
                           SURFACES, TERRAIN_DEFAULTS, TEXTURE_SIZES, describe_layout, layout as chunk_layout, terrain_bounds)
from .ground import cell_size
from .ground_materials import SIZES, materials
from .material_list import MaterialList
from .panel_parts import JobStrip, primary_button
from .segmentation import DEVICES
from .workshop import combo

PLAYER_M = 1.8


class TerrainPanel(QWidget):
    generate_requested = Signal(dict)
    options_changed = Signal(dict)
    scale_changed = Signal(float)
    material_changed = Signal(str, dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings, self.tiles, self.record = {}, [], None
        self.setMinimumWidth(300)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(8)
        self.title = QLabel("Terrain")
        self.title.setProperty("role", "heading")
        outer.addWidget(self.title)
        self.status = note("", "muted")
        outer.addWidget(self.status)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        form = form_layout()
        body.setLayout(form)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        d = TERRAIN_DEFAULTS
        form.addRow(section("Shape"))
        self.widgets = {
            "area": combo([(text, key) for key, text in AREA_MODES.items()], d["area"]),
            "spacing": combo([(f"{value:g} m", value) for value in SPACINGS], d["spacing"]),
            "smoothing": combo([(text, key) for key, (text, _) in SMOOTHING.items()], d["smoothing"]),
            "chunk": combo([(f"{value:,} m", value) for value in CHUNKS], d["chunk"]),
            "buildings": combo([(text, key) for key, text in PADS.items()], d["buildings"]),
            "surface": combo([(text, key) for key, text in SURFACES.items()], d["surface"]),
            "engine": combo([(text, key) for key, text in ENGINES.items()], d["engine"]),
            "material_px": combo([(text, value) for value, text in SIZES.items()], d["material_px"]),
            "device": combo([(text, key) for key, text in DEVICES.items()], d["device"]),
            "texture_px": combo([(f"{value:,} px", value) for value in TEXTURE_SIZES], d["texture_px"]),
        }
        self.roads = QCheckBox("Level roads across their width")
        self.roads.setToolTip("Uses the roads and widths of the OpenStreetMap map data")
        self.checks = {"roads": self.roads}
        for key, text, tip in (("kerbs", "Kerbs, tracks and road markings", "Cuts kerbs along the mapped streets and builds railway tracks. Zebra "
                                "crossings and lane lines are drawn where the map mentions them. Heights and patterns are usual ones."),
                               ("street_photos", "Read the pavement from street photos", "An AI model names the surface of streets, pavements and "
                                "squares, and the clearest photos guide the look of the materials")):
            self.checks[key] = QCheckBox(text)
            self.checks[key].setToolTip(tip)
        form.addRow("Area", self.widgets["area"])
        form.addRow("Point spacing", self.widgets["spacing"])
        form.addRow("Smoothing", self.widgets["smoothing"])
        form.addRow("Chunk size", self.widgets["chunk"])
        form.addRow("Under buildings", self.widgets["buildings"])
        form.addRow(self.roads)
        form.addRow(self.checks["kerbs"])
        form.addRow(section("Surface"))
        form.addRow("Texture", self.widgets["surface"])
        form.addRow("Created by", self.widgets["engine"])
        form.addRow("Detail", self.widgets["material_px"])
        form.addRow("Compute", self.widgets["device"])
        form.addRow(self.checks["street_photos"])
        form.addRow("Baked", self.widgets["texture_px"])
        self.widgets["texture_px"].setToolTip("Size of the finished colour picture per chunk, for game engines and distant views")
        self.surface_note = note("", "faint")
        form.addRow(self.surface_note)
        self.materials_title = section("Ground materials")
        form.addRow(self.materials_title)
        self.materials = MaterialList()
        self.materials.changed.connect(self.material_changed)
        form.addRow(self.materials)
        self.estimate = note("", "faint")
        form.addRow(self.estimate)
        form.addRow(section("Game scale"))
        self.scale = QDoubleSpinBox()
        self.scale.setPrefix("1 : ")
        self.scale.setDecimals(2)
        self.scale.setRange(*SCALE_RANGE)
        self.scale.setKeyboardTracking(False)
        self.scale.setAccessibleName("Game scale")
        self.scale.setToolTip("How many real metres become one metre in the game")
        form.addRow("Scale", self.scale)
        self.scale_note = note("", "faint")
        form.addRow(self.scale_note)
        self.job = JobStrip()
        outer.addWidget(self.job)
        self.button = primary_button("Generate terrain", "terrain", lambda: self.generate_requested.emit(self.values()))
        outer.addWidget(self.button)
        for widget in self.widgets.values():
            widget.currentIndexChanged.connect(self.edited)
        for check in self.checks.values():
            check.toggled.connect(self.edited)
        self.scale.valueChanged.connect(self.scale_edited)
        self.set_values(TERRAIN_DEFAULTS, 1.0)

    def values(self) -> dict:
        return {**{key: widget.currentData() for key, widget in self.widgets.items()},
                **{key: check.isChecked() for key, check in self.checks.items()}}

    def set_values(self, options: dict, scale: float):
        for key, widget in self.widgets.items():
            index = widget.findData(options[key])
            with QSignalBlocker(widget):
                if index < 0:
                    widget.addItem(str(options[key]), options[key])
                    index = widget.count() - 1
                widget.setCurrentIndex(index)
        for key, check in self.checks.items():
            with QSignalBlocker(check):
                check.setChecked(options[key])
        with QSignalBlocker(self.scale):
            self.scale.setValue(scale)
        self.describe()

    def edited(self, *_):
        self.describe()
        self.options_changed.emit(self.values())

    def scale_edited(self, value):
        self.describe()
        self.scale_changed.emit(value)

    def set_materials(self, project):
        """The materials of the generated terrain; None without a project."""
        record = project.state("game_terrain") if project else None
        report = ((record or {}).get("report") or {}).get("ground")
        self.materials.set_data(project.path if project else None, materials(project) if project else {},
                                project.settings().get("ground_materials", {}) if project else {}, report,
                                project.file(record["path"]) / "ground.png" if report else None)

    def set_context(self, settings: dict, tiles: list[dict], record: dict | None, outdated: bool, has_map: bool):
        """The project's data, the generated terrain and whether its inputs changed since."""
        self.settings, self.tiles, self.record = settings, tiles, record
        self.roads.setText("Level roads across their width" + ("" if has_map else " · needs map data"))
        if not record:
            text = "Not generated yet." if tiles else "Download or import elevation data to shape the terrain."
        elif record.get("imported"):
            text = "The output shows the imported elevation as it is. Generate the terrain to prepare it for a game."
        else:
            report = record["report"]
            text = "Generated: " + report["layout"]
            if outdated:
                text = "The data or settings changed since the terrain was generated. Generate it again to update."
        self.status.setText(text)
        self.button.setText("Generate terrain" if not record or record.get("imported") else "Generate terrain again")
        self.describe()

    def describe(self):
        values = self.values()
        self.widgets["texture_px"].setEnabled(values["surface"] != "none")
        ground, made = values["surface"] == "ground", values["engine"] == "ai"
        for widget in (self.widgets["engine"], self.widgets["material_px"], self.widgets["device"], self.checks["street_photos"]):
            widget.setEnabled(ground)
        self.materials_title.setVisible(ground)
        self.materials.setVisible(ground)
        self.surface_note.setText(
            "" if not ground else "The orthophoto, street photos, map, buildings and slopes decide what the ground is made of. "
            + ("Local AI models then paint seamless materials in the colours of this place." if made else
               "The materials are computed, which needs no graphics card."))
        self.surface_note.setVisible(ground)
        try:
            bounds, limited = terrain_bounds(self.settings, self.tiles, values["area"])
            plan = chunk_layout(bounds, values)
            text = describe_layout(plan)
            if plan["reduced"]:
                text += ". The spacing was widened to stay within the vertex limit"
            text += f". {limited}." if limited else "."
            cell, size = cell_size(bounds), plan["width"] * plan["height"] / 1e6
            if ground and cell > COARSE_CELL_M:
                text += (f" This area is large ({size:,.0f} km²): the ground materials get cells of {cell:.1f} m"
                         + (" and there are no kerbs, rails and markings" if size > STREET_KM2 else "")
                         + ". For streets seen from the ground, choose an area of up to about 3 × 3 km.")
            self.button.setEnabled(True)
        except (ValueError, KeyError) as error:
            text = str(error) if isinstance(error, ValueError) else ""
            self.button.setEnabled(False)
        self.estimate.setText(text)
        scale = self.scale.value()
        self.scale_note.setText(
            "Real size: 1 m in reality is 1 m in the game." if scale == 1 else
            f"100 m in reality become {100 / scale:.4g} m in the game. A {PLAYER_M:g} m tall player would look "
            f"{PLAYER_M * scale:.3g} m tall in this city. The Blender scene is written at this scale; the views keep real "
            "metres.")
