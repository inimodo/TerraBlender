"""The asset library: create, preview, edit and organise the project's reusable objects."""

from __future__ import annotations

import logging
import random
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QSize, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from . import asset_ai
from .asset_templates import STARTER_SET, TEMPLATES, build_template, triangles_of
from .dialogs import ColorBox, LicenceBox, dialog_buttons, form_dialog, form_layout, note, section
from .library import CATEGORIES, IMPORT_SUFFIXES, library_assets, preview_mesh, update_asset
from .panel_parts import JobStrip, plain_button, thumbnail
from .segmentation import DEVICES
from .theme import icon
from .viewport import DisplayMesh
from .workshop import OrbitView, combo, mesh_bounds

PART_COLORS = {"White": "#e6e7e5", "Silver": "#a9afb4", "Graphite": "#3b4045", "Black": "#1d1e20", "Blue": "#26364f",
               "Red": "#9c2b27", "Green": "#4d6b57", "Yellow": "#f0b81c", "Orange": "#d9772b", "Wood": "#8a6242",
               "Leaf green": "#5b7d3c"}
TURNS = [("As it is", 0.0), ("90° clockwise", np.pi / 2), ("180°", np.pi), ("90° anticlockwise", -np.pi / 2)]
TYPICAL_HEIGHT = {"tree": 9.0, "street_lamp": 7.0, "traffic_light": 3.5, "traffic_sign": 2.6, "bench": 0.9, "waste_basket": 1.0,
                  "recycling": 1.4, "bollard": 0.95, "hydrant": 0.95, "post_box": 1.35, "bicycle_stand": 0.8, "bus_stop": 2.5,
                  "street_cabinet": 1.3, "advertising": 3.3, "utility_pole": 8.5, "fountain": 2.4, "car": 1.5, "other": 1.0}


def asset_mesh(triangles, colors) -> DisplayMesh:
    vertices = np.asarray(triangles, np.float64).reshape(-1, 3)
    return DisplayMesh.create(None, {"vertices": vertices, "faces": np.arange(len(vertices)).reshape(-1, 3).tolist()},
                              ["#%02x%02x%02x" % tuple(color) for color in np.asarray(colors).tolist()])


def category_box(value="other"):
    return combo([(text, key) for key, text in CATEGORIES.items()], value)


def framed(view):
    frame = QFrame()
    frame.setObjectName("viewPanel")
    inner = QVBoxLayout(frame)
    inner.setContentsMargins(1, 1, 1, 1)
    inner.addWidget(view)
    return frame


class TemplateDialog(QDialog):
    """Shape an asset from a template with a live preview."""

    def __init__(self, parent=None, asset=None, category=None):
        super().__init__(parent)
        self.setWindowTitle("Edit asset" if asset else "New asset")
        self.resize(860, 600)
        self.asset = asset
        saved = (asset or {}).get("settings", {})
        self.saved = {saved["template"]: saved} if saved.get("template") else {}
        row = QHBoxLayout(self)
        left = QVBoxLayout()
        row.addLayout(left, 2)
        self.view = OrbitView("Preview")
        self.view.setMinimumWidth(360)
        row.addWidget(framed(self.view), 3)
        self.form = form_layout()
        left.addLayout(self.form)
        self.name = QLineEdit((asset or {}).get("name", ""))
        self.name.setPlaceholderText("Name of the asset")
        self.form.addRow("Name", self.name)
        first = saved.get("template") or next((key for key, item in TEMPLATES.items() if item.category == category), "car")
        self.template = combo([(item.label, key) for key, item in TEMPLATES.items()], first)
        self.form.addRow("Template", self.template)
        self.category = category_box((asset or {}).get("category") or TEMPLATES[first].category)
        self.category.setToolTip("Placement plans put this asset wherever they find an object of this kind")
        self.form.addRow("Used for", self.category)
        self.parts = QWidget()
        self.parts_layout = QVBoxLayout(self.parts)
        self.parts_layout.setContentsMargins(0, 0, 0, 0)
        left.addWidget(self.parts)
        left.addStretch(1)
        self.size_text = note("", "faint")
        left.addWidget(self.size_text)
        left.addWidget(dialog_buttons(self, "Save to library"))
        self.fields, self.colors = {}, {}
        self.template.currentIndexChanged.connect(lambda: self.load(True))
        self.load(False)

    def load(self, changed):
        key = self.template.currentData()
        template, saved = TEMPLATES[key], self.saved.get(key, {})
        if changed:
            self.category.setCurrentIndex(self.category.findData(template.category))
        if (old := self.parts_layout.takeAt(0)) is not None:
            old.widget().deleteLater()
        body = QWidget()
        form = form_layout()
        body.setLayout(form)
        form.addRow(section("Shape"))
        self.fields, self.colors = {}, {}
        for item in template.parameters:
            box = QDoubleSpinBox()
            box.setDecimals(2 if item.step < 0.1 else 1 if item.step < 1 else 0)
            box.setRange(item.low, item.high)
            box.setSingleStep(item.step)
            box.setSuffix(f" {item.unit}" if item.unit else "")
            box.setValue(saved.get("parameters", {}).get(item.key, item.default))
            box.valueChanged.connect(lambda _: self.preview(False))
            form.addRow(item.label, box)
            self.fields[item.key] = box
        form.addRow(section("Colours"))
        for role, color in template.colors.items():
            box = ColorBox({"Template": color, **PART_COLORS}, saved.get("colors", {}).get(role, color))
            box.currentIndexChanged.connect(lambda _: self.preview(False))
            form.addRow(role.replace("_", " ").capitalize(), box)
            self.colors[role] = box
        self.parts_layout.addWidget(body)
        self.preview(True)

    def preview(self, reframe):
        try:
            geometry, colors, _ = build_template(self.template.currentData(), self.parameters(), self.color_values())
        except ValueError:
            return
        triangles, shades = triangles_of(geometry, colors)
        mesh = asset_mesh(triangles, shades)
        bounds = mesh_bounds([mesh])
        self.view.show_meshes([mesh], bounds, reframe)
        size = np.subtract(bounds[1], bounds[0])
        self.size_text.setText(f"{size[0]:.2f} m wide · {size[1]:.2f} m deep · {size[2]:.2f} m tall · {len(triangles):,} triangles")

    def parameters(self):
        return {key: box.value() for key, box in self.fields.items()}

    def color_values(self):
        return {role: box.value() for role, box in self.colors.items() if str(box.value()).startswith("#")}

    def payload(self):
        key = self.template.currentData()
        return {"mode": "template", "template": key, "parameters": self.parameters(), "colors": self.color_values(),
                "name": self.name.text().strip() or TEMPLATES[key].label, "category": self.category.currentData(),
                **({"asset_id": self.asset["id"]} if self.asset else {})}


def file_dialog(parent, path, category="other") -> dict | None:
    dialog, layout = form_dialog(parent, "Import asset", path.name,
                                 "The model is stood on the ground at its centre. Its front should face north, as a car drives.")
    form = form_layout()
    name, kind = QLineEdit(path.stem.replace("_", " ")), category_box(category)
    height, turn, licence = QDoubleSpinBox(), combo(TURNS, 0.0), LicenceBox()
    height.setRange(0, 100)
    height.setDecimals(2)
    height.setSuffix(" m")
    height.setSpecialValueText("Keep the size of the file")
    form.addRow("Name", name)
    form.addRow("Used for", kind)
    form.addRow("Height", height)
    form.addRow("Turn", turn)
    form.addRow("Licence", licence)
    layout.addLayout(form)
    layout.addWidget(dialog_buttons(dialog, "Import"))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return {"mode": "file", "path": str(path), "name": name.text().strip() or path.stem, "category": kind.currentData(),
            "height": height.value() or None, "turn": turn.currentData(), "licence": licence.value()}


class AiDialog(QDialog):
    """Create a model from words or a photo with a local AI model."""

    def __init__(self, parent=None, directory="", category="other"):
        super().__init__(parent)
        self.setWindowTitle("Create asset with AI")
        self.setMinimumWidth(500)
        self.photo_path, self.directory = None, directory
        layout = QVBoxLayout(self)
        layout.addWidget(note("Shap-E runs on your computer. Its shapes are coarse and invented, which suits small objects and "
                              "first drafts. You can refine the result in Blender."))
        form = form_layout()
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText("For example: a red vintage bicycle")
        form.addRow("Object", self.prompt)
        row = QHBoxLayout()
        self.photo = QLabel("None, use the words only")
        self.photo.setTextFormat(Qt.TextFormat.PlainText)
        row.addWidget(self.photo, 1)
        row.addWidget(plain_button("Choose photo…", "photo", self.choose))
        form.addRow("Photo", row)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Same as the object")
        form.addRow("Name", self.name)
        self.category = category_box(category)
        form.addRow("Used for", self.category)
        self.height = QDoubleSpinBox()
        self.height.setRange(0.05, 60)
        self.height.setSuffix(" m")
        self.height.setValue(TYPICAL_HEIGHT[category])
        self.category.currentIndexChanged.connect(lambda: self.height.setValue(TYPICAL_HEIGHT[self.category.currentData()]))
        form.addRow("Height", self.height)
        self.turn = combo(TURNS, 0.0)
        form.addRow("Turn", self.turn)
        self.steps = combo([("Draft · 24 steps", 24), ("Good · 64 steps", 64), ("Finest · 128 steps", 128)], 64)
        form.addRow("Quality", self.steps)
        self.device = combo([(text, key) for key, text in DEVICES.items()], "auto")
        form.addRow("Run on", self.device)
        layout.addLayout(form)
        ok, reason = asset_ai.installed()
        layout.addWidget(note("The model (about 2 GB, and as much again for photos) is downloaded once into the project." if ok else reason,
                              "faint"))
        self.buttons = dialog_buttons(self, "Create")
        self.create_button = self.buttons.button(self.buttons.StandardButton.Ok)
        layout.addWidget(self.buttons)
        self.available = ok
        self.prompt.textChanged.connect(lambda: self.update_button())
        self.update_button()

    def update_button(self):
        self.create_button.setEnabled(self.available and bool(self.prompt.text().strip()))

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Photo of the object", self.directory, "Images (*.jpg *.jpeg *.png *.webp)")
        if path:
            self.photo_path = path
            self.photo.setText(path.replace("\\", "/").split("/")[-1])

    def payload(self):
        words = self.prompt.text().strip()
        return {"mode": "ai", "prompt": words, "photo": self.photo_path, "name": self.name.text().strip() or words[:60],
                "category": self.category.currentData(), "height": self.height.value(), "turn": self.turn.currentData(),
                "steps": self.steps.currentData(), "device": self.device.currentData(), "seed": random.randrange(1 << 31)}


class LibraryPanel(QWidget):
    asset_requested = Signal(dict)          # payload of a library_asset job
    edit_requested = Signal(dict)           # open the asset in Blender
    library_changed = Signal()              # a change that affects the placed assets

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project, self.assets, self.key = None, [], None
        self.pictures = OrderedDict()
        self.setMinimumWidth(300)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        header = QHBoxLayout()
        title = QLabel("Asset library")
        title.setProperty("role", "heading")
        header.addWidget(title, 1)
        self.filter = QComboBox()
        self.filter.setAccessibleName("Kind of asset")
        self.filter.currentIndexChanged.connect(lambda: self.fill())
        header.addWidget(self.filter)
        layout.addLayout(header)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        self.list = QListWidget()
        self.list.setObjectName("assetGrid")
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setIconSize(QSize(84, 84))
        self.list.setGridSize(QSize(118, 128))
        self.list.setWordWrap(True)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.currentItemChanged.connect(lambda *_: self.show_asset())
        self.list.itemDoubleClicked.connect(lambda _: self.change())
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.context_menu)
        splitter.addWidget(self.list)
        self.view = OrbitView("Select an asset to see it here")
        self.view.setMinimumHeight(140)
        splitter.addWidget(framed(self.view))
        splitter.setSizes([360, 220])
        layout.addWidget(splitter, 1)
        self.empty = note("No assets yet. Add the starter set for cars, lamps, trees, benches and other street objects, or "
                          "create your own.", "muted")
        layout.addWidget(self.empty)
        self.details = note("", "faint")
        layout.addWidget(self.details)
        self.job = JobStrip()
        layout.addWidget(self.job)
        actions = QHBoxLayout()
        self.edit_button = plain_button("Change…", "edit", self.change, "Change the shape, colours or name")
        self.blender_button = plain_button("Blender", "export", self.open_blender,
                                           "Open the asset in Blender. Each time you save there, the library is updated")
        self.remove_button = plain_button("Remove", "delete", self.remove)
        for button in (self.edit_button, self.blender_button, self.remove_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.starter = plain_button("Add starter set", "library", self.add_starter)
        layout.addWidget(self.starter)
        self.new_button = QPushButton("New asset")
        self.new_button.setProperty("primary", True)
        self.new_button.setIcon(icon("new", accent=True))
        menu = QMenu(self.new_button)
        menu.addAction(icon("library"), "From a template…", self.new_template)
        menu.addAction(icon("import"), "From a 3D file…", self.new_file)
        menu.addAction(icon("ai"), "With AI from words or a photo…", self.new_ai)
        self.new_button.setMenu(menu)
        layout.addWidget(self.new_button)

    # ---- content
    def set_project(self, project):
        self.project, self.key = project, None
        self.pictures.clear()
        self.refresh()

    def refresh(self):
        self.assets = library_assets(self.project) if self.project else []
        key = [(a["id"], a["version"], a["name"], a["category"]) for a in self.assets]
        if key == self.key:
            return
        self.key = key
        current = self.filter.currentData()
        with QSignalBlocker(self.filter):
            self.filter.clear()
            self.filter.addItem(f"All kinds · {len(self.assets)}", None)
            for category, text in CATEGORIES.items():
                count = sum(asset["category"] == category for asset in self.assets)
                if count:
                    self.filter.addItem(f"{text} · {count}", category)
            self.filter.setCurrentIndex(max(0, self.filter.findData(current)))
        self.fill()

    def picture(self, asset):
        """(thumbnail, triangles, colours), kept for the session."""
        if asset["version"] not in self.pictures:
            try:
                triangles, colors = preview_mesh(self.project.file(asset["path"]))
            except (OSError, ValueError, KeyError) as error:
                logging.warning("Preview of asset %s unavailable: %s", asset["name"], error)
                triangles, colors = np.zeros((0, 3, 3), np.float32), np.zeros((0, 3), np.uint8)
            self.pictures[asset["version"]] = thumbnail(triangles, colors), triangles, colors
        return self.pictures[asset["version"]]

    def fill(self):
        selected = (self.current() or {}).get("id")
        wanted = self.filter.currentData()
        with QSignalBlocker(self.list):
            self.list.clear()
            for asset in self.assets:
                if wanted and asset["category"] != wanted:
                    continue
                item = QListWidgetItem(QIcon(self.picture(asset)[0]), asset["name"])
                item.setData(Qt.ItemDataRole.UserRole, asset["id"])
                item.setToolTip(f"{asset['name']} · {CATEGORIES.get(asset['category'], asset['category'])}")
                self.list.addItem(item)
                if asset["id"] == selected:
                    self.list.setCurrentItem(item)
        self.empty.setVisible(not self.assets)
        self.starter.setVisible(not self.assets)
        self.show_asset()

    def current(self):
        item = self.list.currentItem()
        identity = item.data(Qt.ItemDataRole.UserRole) if item else None
        return next((asset for asset in self.assets if asset["id"] == identity), None)

    def show_asset(self):
        asset = self.current()
        for button in (self.edit_button, self.blender_button, self.remove_button):
            button.setEnabled(asset is not None)
        if asset is None:
            self.view.show_meshes([], None, False)
            self.details.setText("")
            return
        _, triangles, colors = self.picture(asset)
        if len(triangles):
            mesh = asset_mesh(triangles, colors)
            self.view.show_meshes([mesh], mesh_bounds([mesh]), True)
        settings = asset["settings"]
        model = settings.get("model", {})
        size = model.get("size_m", [0, 0, 0])
        self.details.setText(" · ".join(part for part in (
            CATEGORIES.get(asset["category"]), f"{size[0]:.2f} × {size[1]:.2f} × {size[2]:.2f} m",
            f"{model.get('faces', 0):,} faces", settings.get("origin"), settings.get("licence")) if part))

    # ---- actions
    def selected_category(self):
        return self.filter.currentData()

    def new_template(self):
        dialog = TemplateDialog(self, category=self.selected_category())
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.asset_requested.emit(dialog.payload())

    def new_file(self):
        from pathlib import Path

        names = " ".join(f"*{suffix}" for suffix in sorted(IMPORT_SUFFIXES))
        path, _ = QFileDialog.getOpenFileName(self, "Import a 3D model", "", f"3D models ({names})")
        if path and (payload := file_dialog(self, Path(path), self.selected_category() or "other")):
            self.asset_requested.emit(payload)

    def new_ai(self):
        dialog = AiDialog(self, category=self.selected_category() or "other")
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.asset_requested.emit(dialog.payload())

    def add_starter(self):
        for name, template, parameters, colors in STARTER_SET:
            self.asset_requested.emit({"mode": "template", "template": template, "parameters": parameters, "colors": colors,
                                       "name": name, "category": TEMPLATES[template].category})

    def change(self):
        asset = self.current()
        if not asset:
            return
        # A model that was edited in Blender or imported keeps its shape; only its name and kind change here.
        if asset["settings"].get("template") and not asset["settings"].get("edited"):
            dialog = TemplateDialog(self, asset)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.asset_requested.emit(dialog.payload())
            return
        dialog, layout = form_dialog(self, "Change asset", asset["name"], "Use Edit in Blender to change the shape.")
        form = form_layout()
        name, kind = QLineEdit(asset["name"]), category_box(asset["category"])
        form.addRow("Name", name)
        form.addRow("Used for", kind)
        before = asset["settings"].get("model", {}).get("size_m", [0, 0, 1])[2]
        height, turn = QDoubleSpinBox(), combo(TURNS, 0.0)
        height.setRange(0.01, 100)
        height.setDecimals(2)
        height.setSuffix(" m")
        height.setValue(before)
        form.addRow("Height", height)
        form.addRow("Turn", turn)
        layout.addLayout(form)
        layout.addWidget(dialog_buttons(dialog, "Save"))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if turn.currentData() or abs(height.value() - before) > 0.006:
            self.asset_requested.emit({"mode": "adjust", "asset_id": asset["id"], "name": name.text().strip() or asset["name"],
                                       "category": kind.currentData(), "height": height.value(), "turn": turn.currentData()})
        else:
            update_asset(self.project, asset["id"], name=name.text().strip() or asset["name"], category=kind.currentData())
            self.refresh()
            self.library_changed.emit()

    def open_blender(self):
        if asset := self.current():
            self.edit_requested.emit(asset)

    def remove(self):
        asset = self.current()
        if asset and QMessageBox.question(
                self, "Remove asset", f"Remove “{asset['name']}” from the library? Placed copies are replaced by other assets of "
                "the same kind or disappear. The files stay in the project folder.") == QMessageBox.StandardButton.Yes:
            update_asset(self.project, asset["id"], removed=1)
            self.refresh()
            self.library_changed.emit()

    def context_menu(self, position):
        if self.list.itemAt(position) is None:
            return
        menu = QMenu(self)
        menu.addAction(icon("edit"), "Change…", self.change)
        menu.addAction(icon("export"), "Edit in Blender", self.open_blender)
        menu.addAction(icon("delete"), "Remove…", self.remove)
        menu.exec(self.list.viewport().mapToGlobal(position))
