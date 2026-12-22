"""The ground materials of a generated terrain: what they are, how much of the ground they cover and how to change them."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QScrollArea, QVBoxLayout, QWidget,
)

from .dialogs import form_layout, note
from .ground import LEGEND
from .ground_layouts import FORMATS, MATERIALS
from .ground_materials import FILES, describe
from .panel_parts import plain_button
from .workshop import combo

IMAGES = "Images (*.png *.jpg *.jpeg *.tif *.tiff *.webp)"
MAPS = (("color", "Colour"), ("normal", "Normal"), ("roughness", "Roughness"), ("height", "Height"))


def map_role(name: str) -> str | None:
    """Which texture a file is, from the names used by the usual texture libraries."""
    name = name.lower()
    for role, words in (("normal", ("normal", "_nor", "nrm")), ("roughness", ("rough", "_rgh")), ("height", ("height", "disp", "bump")),
                        ("color", ("color", "colour", "albedo", "diff", "basecolor"))):
        if any(word in name for word in words):
            return role
    return None


class MaterialDialog(QDialog):
    """Words for the image model, the paving pattern or the user's own files."""

    def __init__(self, key: str, own: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle(MATERIALS[key].label)
        self.setMinimumWidth(460)
        self.key, self.files = key, dict(own.get("files") or {})
        outer = QVBoxLayout(self)
        form = form_layout()
        outer.addLayout(form)
        self.description = QLineEdit(own.get("description", ""))
        self.description.setPlaceholderText(MATERIALS[key].prompt)
        form.addRow("Description", self.description)
        form.addRow(note("In English. Leave it empty for the standard description.", "faint"))
        self.form = None
        if key == "paving":
            self.form = combo([("As in the street photos", ""), *((text, name) for name, (text, _, _) in FORMATS.items())], own.get("form") or "")
            form.addRow("Pattern", self.form)
        self.chosen = note("", "muted")
        form.addRow("Own files", plain_button("Choose texture files…", "import", self.choose, "A seamless texture: colour, and if you have them "
                                              "normal (OpenGL), roughness and height"))
        form.addRow(self.chosen)
        self.back = plain_button("Use the generated material", None, self.forget)
        form.addRow(self.back)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.addButton("Save and update terrain", QDialogButtonBox.ButtonRole.AcceptRole)
        apply.setProperty("primary", True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self.show_files()

    def choose(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose texture files", "", IMAGES)
        if paths:
            self.set_files(paths)

    def set_files(self, paths):
        files = {}
        for path in paths:
            files.setdefault(map_role(Path(path).stem) or "color", str(path))
        self.files = files
        self.show_files()

    def forget(self):
        self.files = {}
        self.show_files()

    def show_files(self):
        self.back.setVisible(bool(self.files))
        self.description.setEnabled(not self.files)
        self.chosen.setText(" · ".join(f"{label}: {Path(self.files[role]).name}" for role, label in MAPS if role in self.files))
        self.chosen.setVisible(bool(self.files))

    def values(self) -> dict:
        return {"description": self.description.text().strip(), "form": self.form.currentData() if self.form else "", "files": self.files}


class GroundMapDialog(QDialog):
    """The recognised ground as a map with its legend."""

    def __init__(self, picture: Path, report: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Ground map")
        self.resize(1000, 760)
        layout = QVBoxLayout(self)
        legend = " &nbsp; ".join(f"<span style='color:{LEGEND[key]}'>■</span> {MATERIALS[key].label} {share:.0%}"
                                 for key, share in report["materials"].items() if share >= 0.005)
        label = QLabel(legend)
        label.setWordWrap(True)
        layout.addWidget(label)
        layout.addWidget(note(evidence_text(report), "muted"))
        area = QScrollArea()
        area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        view = QLabel()
        view.setPixmap(QPixmap(str(picture)))
        view.setAccessibleName("Map of the ground materials")
        area.setWidget(view)
        layout.addWidget(area, 1)


def evidence_text(report: dict) -> str:
    known = report.get("evidence") or {}
    text = " · ".join(f"{known[key]:.0%} {words}" for key, words in (("seen", "seen in the orthophoto"), ("mapped", "from the map"),
                                                                    ("concluded", "concluded, because it is hidden")) if known.get(key, 0) >= 0.005)
    method = (report.get("land_cover") or {}).get("method")
    return f"{text}. Orthophoto read by {method}." if method and text else text


class MaterialList(QWidget):
    changed = Signal(str, dict)         # material key, changes to its settings

    def __init__(self, parent=None):
        super().__init__(parent)
        self.records, self.own, self.report, self.picture, self.root = {}, {}, None, None, None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.text = note("", "muted")
        layout.addWidget(self.text)
        self.list = QListWidget()
        self.list.setIconSize(QSize(44, 44))
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.menu)
        self.list.itemDoubleClicked.connect(lambda item: self.edit(item.data(Qt.ItemDataRole.UserRole)))
        self.list.setToolTip("Double-click to change a material. Right-click for more.")
        self.list.setAccessibleName("Ground materials")
        layout.addWidget(self.list)
        self.map = plain_button("Show ground map", "map", self.show_map, "Which material was recognised where")
        layout.addWidget(self.map)
        self.set_data(None, {}, {}, None, None)

    def set_data(self, root, records: dict, own: dict, report: dict | None, picture):
        """``report``: the ground report of the terrain; ``picture``: its material map."""
        self.root, self.own, self.report, self.picture = root, own, report, picture
        shares = (report or {}).get("materials", {})
        order = sorted((key for key in records if key in shares or key == "kerb"), key=lambda key: -shares.get(key, 0)) if report else []
        shown = {key: (records[key]["path"], round(shares.get(key, 0), 3), describe(records[key])) for key in order}
        if shown != self.records or self.list.count() != len(shown):
            self.records = shown
            self.list.clear()
            for key, (path, share, made) in shown.items():
                amount = "Kerbs" if key == "kerb" and not share else f"{share:.1%}" if share < 0.01 else f"{share:.0%}"
                item = QListWidgetItem(QIcon(str(Path(root) / path / FILES[2])), f"{MATERIALS[key].label}\n{amount} · {made}")
                item.setData(Qt.ItemDataRole.UserRole, key)
                self.list.addItem(item)
            self.list.setFixedHeight(min(max(len(shown), 1) * 54, 330))
        self.text.setText(evidence_text(report) if report else "The materials appear here after the terrain is generated.")
        self.list.setVisible(bool(shown))
        self.map.setVisible(bool(picture) and Path(picture).is_file())

    def menu(self, position):
        item = self.list.itemAt(position)
        if not item:
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        menu.addAction("Create another version", lambda: self.another(key))
        menu.addAction("Change…", lambda: self.edit(key))
        if self.own.get(key):
            menu.addAction("Back to standard", lambda: self.changed.emit(key, {}))
        menu.exec(self.list.viewport().mapToGlobal(position))

    def another(self, key):
        own = {name: value for name, value in self.own.get(key, {}).items() if name != "files"}
        self.changed.emit(key, {**own, "seed": int(own.get("seed", 0)) + 1})

    def edit(self, key):
        dialog = MaterialDialog(key, self.own.get(key, {}), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply(key, dialog.values())

    def apply(self, key, values: dict):
        own = {name: value for name, value in {**self.own.get(key, {}), **values}.items() if value}
        if own != self.own.get(key, {}):
            self.changed.emit(key, own)

    def show_map(self):
        GroundMapDialog(Path(self.picture), self.report, self).exec()
