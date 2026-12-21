"""Dialogs for imports, project settings and generation, with dropdowns for fixed options."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLayout, QLineEdit, QMessageBox, QPushButton,
    QSpinBox, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .geo import Region
from .heights import VERTICAL_MODES, VERTICAL_PRESETS
from .imagery_provider import DEFAULT_ORTHO_PROVIDER, ORTHO_PROVIDERS
from .street_imagery import ATTRIBUTION as STREET_ATTRIBUTION, IMAGE_SIZES, MAX_AREA_KM2
from .system import cuda_devices
from .terrain import DEFAULT_TERRAIN_DETAIL, TERRAIN_DETAIL
from .theme import swatch


LICENCES = [
    "CC BY 4.0", "CC BY-SA 4.0", "CC0 1.0", "ODbL 1.0", "Data licence Germany – attribution – 2.0",
    "Open Government Licence v3.0", "Public domain", "Internal use only",
]
CRS_PRESETS = [
    ("Detect from file", ""),
    ("WGS 84 · longitude / latitude (EPSG:4326)", "EPSG:4326"),
    ("Web Mercator (EPSG:3857)", "EPSG:3857"),
    ("ETRS89 / UTM 32N (EPSG:25832)", "EPSG:25832"),
    ("ETRS89 / UTM 33N (EPSG:25833)", "EPSG:25833"),
    ("MGI / Austria GK West (EPSG:31254)", "EPSG:31254"),
    ("MGI / Austria GK Central (EPSG:31255)", "EPSG:31255"),
    ("MGI / Austria GK East · Vienna (EPSG:31256)", "EPSG:31256"),
    ("MGI / Austria Lambert (EPSG:31287)", "EPSG:31287"),
    ("ETRS89 / Austria Lambert (EPSG:3416)", "EPSG:3416"),
    ("DHDN / 3-degree Gauss-Krüger zone 4 (EPSG:31468)", "EPSG:31468"),
    ("CH1903+ / LV95 (EPSG:2056)", "EPSG:2056"),
    ("Amersfoort / RD New (EPSG:28992)", "EPSG:28992"),
    ("OSGB 1936 / British National Grid (EPSG:27700)", "EPSG:27700"),
    ("NAD83 / UTM 18N (EPSG:26918)", "EPSG:26918"),
]
WALL_COLORS = {
    "Sandstone": "#b0a18c", "Lime plaster": "#d8d0c0", "Warm render": "#c9a27e", "Red brick": "#9a5444",
    "Yellow brick": "#c8a96a", "Concrete": "#8e9092", "Dark timber": "#5b4636",
}
ROOF_COLORS = {
    "Dark brown": "#66534c", "Clay tile": "#8c4b36", "Terracotta": "#a85a3c", "Slate": "#4b5257",
    "Zinc": "#8a9196", "Weathered copper": "#5f8c7a", "Bitumen": "#3c3c3e",
}
STAGES = {
    "all": "All stages · geometry, materials and details",
    "geometry": "Geometry",
    "materials": "Materials",
    "details": "Façade details",
    "photos": "Photographic façades",
}


def dialog_buttons(dialog, ok_text="OK"):
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText(ok_text)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setDefault(True)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


def note(text, role="muted"):
    widget = QLabel(text)
    widget.setWordWrap(True)
    widget.setProperty("role", role)
    return widget


def form_dialog(parent, title, heading=None, subtitle=None):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(500)
    layout = QVBoxLayout(dialog)
    layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
    layout.setContentsMargins(20, 18, 20, 16)
    layout.setSpacing(12)
    if heading:
        header = QLabel(heading)
        header.setProperty("role", "heading")
        font = header.font()
        font.setPointSizeF(font.pointSizeF() + 2)
        header.setFont(font)
        header.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(header)
    if subtitle:
        layout.addWidget(note(subtitle))
    return dialog, layout


def form_layout():
    form = QFormLayout()
    form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setHorizontalSpacing(14)
    form.setVerticalSpacing(9)
    return form


class LicenceBox(QComboBox):
    """Common open-data licences; the field stays editable for anything else."""

    def __init__(self, value=""):
        super().__init__()
        self.setEditable(True)
        self.addItems(LICENCES)
        self.setCurrentIndex(-1)
        self.lineEdit().setPlaceholderText("Choose or type the licence and attribution")
        if value:
            self.setEditText(value)

    def value(self) -> str:
        return self.currentText().strip()


class CrsBox(QComboBox):
    def __init__(self, value=""):
        super().__init__()
        self.setEditable(True)
        for text, code in CRS_PRESETS:
            self.addItem(text, code)
        self.lineEdit().setPlaceholderText("Detect from file or type EPSG:xxxx")
        index = self.findData(value) if value else 0
        if index >= 0:
            self.setCurrentIndex(index)
        else:
            self.setEditText(value)

    def value(self) -> str | None:
        text = self.currentText().strip()
        index = self.findText(text)
        code = self.itemData(index) if index >= 0 else text
        return code or None


class ColorBox(QComboBox):
    """Named material colors with a custom color picker."""

    CUSTOM = "__custom__"

    def __init__(self, presets: dict, value: str):
        super().__init__()
        self.presets = presets
        for name, color in presets.items():
            self.addItem(swatch(color), f"{name}  ·  {color}", color)
        self.insertSeparator(self.count())
        self.addItem("Custom color…", self.CUSTOM)
        self.previous = 0
        self.set_value(value)
        self.activated.connect(self.choose)

    def set_value(self, color: str):
        color = color.lower()
        index = self.findData(color)
        if index < 0:
            index = 0
            self.insertItem(0, swatch(color), f"Custom  ·  {color}", color)
        self.setCurrentIndex(index)
        self.previous = index

    def choose(self, index):
        if self.itemData(index) != self.CUSTOM:
            self.previous = index
            return
        chosen = QColorDialog.getColor(QColor(self.itemData(self.previous)), self, "Choose a material color")
        if chosen.isValid():
            self.set_value(chosen.name())
        else:
            self.setCurrentIndex(self.previous)

    def value(self) -> str:
        data = self.currentData()
        return data if data != self.CUSTOM else self.itemData(self.previous)


class HeightReference(QWidget):
    """Height reference selection for CityGML surfaces."""

    def __init__(self, setting=None):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.mode = QComboBox()
        self.mode.addItem(VERTICAL_MODES["source"], "source")
        self.mode.addItem(VERTICAL_MODES["terrain"], "terrain")
        self.presets = dict(VERTICAL_PRESETS)
        for name in self.presets:
            self.mode.addItem(name, f"preset:{name}")
        self.mode.addItem("Custom offset", "custom")
        self.offset = QDoubleSpinBox()
        self.offset.setRange(-10000, 10000)
        self.offset.setDecimals(2)
        self.offset.setSuffix(" m")
        self.offset.setMinimumWidth(110)
        layout.addWidget(self.mode, 1)
        layout.addWidget(self.offset)
        self.mode.currentIndexChanged.connect(self.changed)
        setting = setting or {"mode": "source", "offset": 0.0}
        key = setting["mode"]
        if key == "offset":
            key = next((f"preset:{name}" for name, value in self.presets.items()
                        if abs(value - setting["offset"]) < 1e-6), "custom")
            self.offset.setValue(setting["offset"])
        self.mode.setCurrentIndex(max(0, self.mode.findData(key)))
        self.changed()

    def changed(self):
        key = self.mode.currentData() or "source"
        is_offset = key == "custom" or key.startswith("preset:")
        self.offset.setVisible(is_offset)
        self.offset.setEnabled(key == "custom")
        if key.startswith("preset:"):
            self.offset.setValue(self.presets[key.split(":", 1)[1]])

    def value(self) -> dict:
        key = self.mode.currentData() or "source"
        if key in {"source", "terrain"}:
            return {"mode": key, "offset": 0.0}
        return {"mode": "offset", "offset": self.offset.value()}


def import_buildings_dialog(parent, paths):
    """Return one import payload per file (the same licence, CRS and height reference), or None."""
    paths = [paths] if isinstance(paths, str) else list(paths)
    citygml = any(Path(path).suffix.lower() in {".gml", ".xml", ".citygml"} for path in paths)
    subtitle = Path(paths[0]).name if len(paths) == 1 else f"{len(paths)} files"
    dialog, layout = form_dialog(parent, "Import buildings", subtitle,
                                 "CityGML keeps measured walls and roofs. GeoJSON footprints are extruded from heights.")
    if len(paths) > 1:
        files = QLabel("\n".join(Path(path).name for path in paths[:12])
                       + (f"\n… and {len(paths) - 12} more" if len(paths) > 12 else ""))
        files.setObjectName("importFiles")
        files.setProperty("role", "muted")
        files.setToolTip("\n".join(paths))
        layout.addWidget(files)
        layout.addWidget(note("The settings below apply to every file. Each file is imported as its own job; "
                              "buildings keep stable IDs per file.", "faint"))
    form = form_layout()
    licence = LicenceBox()
    crs = CrsBox()
    form.addRow("Licence", licence)
    form.addRow("Source CRS", crs)
    height = None
    if citygml:
        height = HeightReference()
        form.addRow("Height reference", height)
        form.addRow("", note("Choose “Place each building on the terrain” or an offset when the file and the "
                             "elevation model use different height systems. Vienna city data uses Wiener Null.",
                             "faint"))
    layout.addLayout(form)
    layout.addWidget(dialog_buttons(dialog, "Import"))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    payloads = []
    for path in paths:
        payload = {"path": path, "licence": licence.value(), "crs": crs.value()}
        if height and Path(path).suffix.lower() in {".gml", ".xml", ".citygml"}:
            payload["vertical"] = height.value()
        payloads.append(payload)
    return payloads


def raster_dialog(parent, path: str, kind: str, native_bounds):
    """Return the raster import payload, or None when cancelled."""
    titles = {"elevation": "Import elevation", "orthoimage": "Import orthophoto"}
    dialog, layout = form_dialog(parent, titles[kind], Path(path).name,
                                 "Keep the prefilled bounds to use the file’s own georeferencing. Edited bounds "
                                 "place the image as a north-up rectangle in WGS 84.")
    form = form_layout()
    licence = LicenceBox()
    form.addRow("Licence", licence)
    layout.addLayout(form)
    group = QGroupBox("Bounds · WGS 84 degrees")
    grid = QGridLayout(group)
    grid.setHorizontalSpacing(10)
    fields = {}
    for name, value in zip(("West", "South", "East", "North"), native_bounds or [0.0] * 4):
        spin = QDoubleSpinBox()
        spin.setObjectName(name.lower())
        limit = 180 if name in {"West", "East"} else 90
        spin.setDecimals(9)
        spin.setRange(-limit, limit)
        spin.setValue(value)
        fields[name] = spin
    positions = {"North": (0, 1), "West": (1, 0), "East": (1, 2), "South": (2, 1)}
    for name, (row, column) in positions.items():
        cell = QVBoxLayout()
        caption = QLabel(name)
        caption.setProperty("role", "muted")
        cell.addWidget(caption)
        cell.addWidget(fields[name])
        grid.addLayout(cell, row, column)
    layout.addWidget(group)
    if kind == "elevation":
        layout.addWidget(note("Use a single-band raster with heights in metres. Terrain detail is set in "
                              "Project settings.", "faint"))
    layout.addWidget(dialog_buttons(dialog, "Import"))
    while dialog.exec() == QDialog.DialogCode.Accepted:
        try:
            region = Region(*(fields[key].value() for key in ("West", "South", "East", "North")))
        except ValueError as error:
            QMessageBox.warning(dialog, "Raster bounds", str(error))
            continue
        return {"path": path, "kind": kind, "licence": licence.value(), "crs": None, "bounds": region.values()}
    return None


def terrain_detail_box(value):
    box = QComboBox()
    for key, (label, samples, pixels) in TERRAIN_DETAIL.items():
        box.addItem(f"{label} · up to {samples:,} samples, {pixels:,} px imagery", key)
    box.setCurrentIndex(max(0, box.findData(value or DEFAULT_TERRAIN_DETAIL)))
    return box


def device_box(selected):
    box = QComboBox()
    box.addItem("CPU only", [])
    detected = cuda_devices()
    if detected:
        for device in detected:
            memory = f" · {device['memory_gb']:g} GB" if device["memory_gb"] else ""
            box.addItem(f"GPU {device['index']} · {device['name']}{memory}", [device["index"]])
        if len(detected) > 1:
            box.addItem("All detected GPUs", [device["index"] for device in detected])
    else:
        box.addItem("CUDA device 0 (not detected)", [0])
        box.addItem("CUDA device 1 (not detected)", [1])
        box.addItem("CUDA devices 0 and 1 (not detected)", [0, 1])
    index = box.findData(list(selected))
    if index < 0:
        box.addItem("Devices " + ", ".join(map(str, selected)), list(selected))
        index = box.count() - 1
    box.setCurrentIndex(index)
    return box


def section(text):
    widget = QLabel(text.upper())
    widget.setProperty("role", "section")
    widget.setContentsMargins(0, 8, 0, 0)
    return widget


def settings_dialog(parent, settings):
    """Return the changed settings, or None."""
    dialog, layout = form_dialog(parent, "Project settings", "Project settings")
    dialog.setMinimumWidth(560)
    form = form_layout()
    form.addRow(section("Project"))
    name = QLineEdit(settings["name"])
    form.addRow("Name", name)
    form.addRow("Projected CRS", QLabel(settings["crs"] or "Set by the first import"))

    form.addRow(section("Processing"))
    workers = QComboBox()
    for count in range(1, 9):
        workers.addItem(f"{count} parallel job{'s' if count > 1 else ''}", count)
    workers.setCurrentIndex(max(0, workers.findData(settings["cpu_workers"])))
    form.addRow("CPU jobs", workers)
    devices = device_box(settings.get("cuda_devices", []))
    form.addRow("GPU devices", devices)
    cores = os.cpu_count() or 1
    workers.setToolTip(f"{cores} CPU threads available")
    form.addRow("", note("AI window and door segmentation runs on these GPUs when set to automatic; other stages use the CPU.", "faint"))

    form.addRow(section("Terrain"))
    detail = terrain_detail_box(settings.get("terrain_detail"))
    form.addRow("Detail", detail)
    form.addRow("", note("Sampling never exceeds the source resolution. Changing the detail rebuilds the "
                         "terrain from the retained rasters.", "faint"))

    form.addRow(section("New buildings"))
    generation = settings["generation"]
    wall = ColorBox(WALL_COLORS, generation["wall_color"])
    roof = ColorBox(ROOF_COLORS, generation["roof_color"])
    form.addRow("Wall material", wall)
    form.addRow("Roof material", roof)
    layout.addLayout(form)
    layout.addSpacing(4)
    layout.addWidget(dialog_buttons(dialog, "Save"))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return {"name": name.text().strip() or settings["name"], "cpu_workers": workers.currentData(),
            "cuda_devices": devices.currentData(), "terrain_detail": detail.currentData(),
            "generation": {**generation, "wall_color": wall.value(), "roof_color": roof.value()}}


def generation_dialog(parent, count, stage, defaults, photo_count=0):
    """Return (stage, options), or None."""
    dialog, layout = form_dialog(parent, "Generate buildings",
                                 f"{count} building{'s' if count != 1 else ''} selected")
    form = form_layout()
    stages = QComboBox()
    for key, text in STAGES.items():
        stages.addItem(text, key)
    stages.setCurrentIndex(stages.findData(stage))
    form.addRow("Stage", stages)

    height_mode = QComboBox()
    height_mode.addItem("Use source heights only", False)
    height_mode.addItem("Estimate when the source has no height", True)
    height_mode.setCurrentIndex(1 if defaults["allow_estimates"] else 0)
    storeys = QComboBox()
    for count_storeys in range(1, 21):
        storeys.addItem(f"{count_storeys} storey{'s' if count_storeys > 1 else ''} · {count_storeys * 3} m",
                        float(count_storeys * 3))
    estimated = float(defaults["estimated_height"])
    index = storeys.findData(estimated)
    if index < 0:
        storeys.addItem(f"{estimated:g} m", estimated)
        index = storeys.count() - 1
    storeys.setCurrentIndex(index)
    wall = ColorBox(WALL_COLORS, defaults["wall_color"])
    roof = ColorBox(ROOF_COLORS, defaults["roof_color"])
    details = QComboBox()
    details.addItem("None", False)
    details.addItem("Inferred windows and doors (procedural estimate)", True)
    details.setCurrentIndex(1 if defaults["facade_details"] else 0)
    photos = QComboBox()
    photos.setObjectName("photos")
    photos.addItem("Wall material only", False)
    photos.addItem(f"Project street photographs ({photo_count})" if photo_count
                   else "Project street photographs (none downloaded)", True)
    photos.setCurrentIndex(1 if defaults.get("photo_facades") else 0)
    rows = {"height": [("Missing heights", height_mode), ("Estimated height", storeys)],
            "materials": [("Wall material", wall), ("Roof material", roof)],
            "photos": [("Façade photos", photos)],
            "details": [("Façade details", details)]}
    for section in rows.values():
        for text, widget in section:
            form.addRow(text, widget)
    hint = note("Procedural details apply to footprint extrusions only and are marked as estimates.", "faint")
    form.addRow("", hint)
    photo_hint = note("Street photographs within 70 m are ranked per façade by view angle, distance, occlusion "
                      "and resolution, aligned to building edges and projected onto the walls. Uncovered wall "
                      "areas keep the wall material.", "faint")
    form.addRow("", photo_hint)

    def refresh():
        current = stages.currentData()
        visible = {"height": current in {"all", "geometry"},
                   "materials": current in {"all", "geometry", "materials", "photos"},
                   "photos": current in {"all", "geometry"},
                   "details": current in {"all", "geometry", "details"}}
        for section, entries in rows.items():
            for _, widget in entries:
                form.setRowVisible(widget, visible[section])
        form.setRowVisible(storeys, visible["height"] and height_mode.currentData())
        form.setRowVisible(hint, visible["details"])
        form.setRowVisible(photo_hint, visible["photos"] or current == "photos")

    stages.currentIndexChanged.connect(refresh)
    height_mode.currentIndexChanged.connect(refresh)
    refresh()
    layout.addLayout(form)
    layout.addWidget(dialog_buttons(dialog, "Generate"))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    options = {"wall_color": wall.value(), "roof_color": roof.value(), "estimated_height": storeys.currentData(),
               "allow_estimates": bool(height_mode.currentData()), "facade_details": bool(details.currentData()),
               "photo_facades": stages.currentData() == "photos" or bool(photos.currentData())}
    return stages.currentData(), options


def heights_dialog(parent, sources, mismatch):
    """Choose a height reference for CityGML sources. Returns the setting or None."""
    direction = "below" if mismatch and mismatch["median"] > 0 else "above"
    summary = (f"Measured CityGML ground surfaces lie a median {abs(mismatch['median']):.1f} m {direction} the "
               "terrain, so the terrain can hide them." if mismatch else
               "Choose how the heights of imported CityGML buildings relate to the terrain.")
    dialog, layout = form_dialog(parent, "Building heights", "Align building heights", summary)
    form = form_layout()
    current = sources[0]["vertical"] if sources else None
    reference = HeightReference(current)
    form.addRow("Height reference", reference)
    names = ", ".join(source["filename"] for source in sources)
    form.addRow("Applies to", note(names, "muted"))
    layout.addLayout(form)
    layout.addWidget(note("The original files are re-imported from the project with the new reference. Building "
                          "IDs stay the same; generated buildings are marked as changed until you regenerate them.",
                          "faint"))
    layout.addWidget(note("Placing on the terrain shifts each building so its ground meets the lowest terrain "
                          "sample under its outline. The shift is recorded with each generated building.", "faint"))
    layout.addWidget(dialog_buttons(dialog, "Apply"))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return reference.value()


def orthophoto_dialog(parent, bounds, region_note=""):
    """Choose an orthophoto service. Returns {"provider", "custom"} or None."""
    dialog, layout = form_dialog(parent, "Download orthophoto", "Download orthophoto",
                                 "Tiles are cached in the project and mosaicked at the finest level the terrain "
                                 "detail setting allows.")
    form = form_layout()
    provider = QComboBox()
    provider.setObjectName("provider")
    centre = ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
    for key, item in ORTHO_PROVIDERS.items():
        west, south, east, north = item["coverage"]
        inside = west <= centre[0] <= east and south <= centre[1] <= north
        provider.addItem(item["label"] + ("" if inside else " — outside coverage"), key)
    provider.addItem("Custom XYZ tile service…", "custom")
    default = DEFAULT_ORTHO_PROVIDER
    west, south, east, north = ORTHO_PROVIDERS[default]["coverage"]
    if not (west <= centre[0] <= east and south <= centre[1] <= north):
        default = "s2cloudless-2016"
    provider.setCurrentIndex(provider.findData(default))
    form.addRow("Provider", provider)
    details = note("", "muted")
    form.addRow("", details)
    template = QLineEdit()
    template.setObjectName("template")
    template.setPlaceholderText("https://example.org/tiles/{z}/{x}/{y}.jpg")
    licence = LicenceBox()
    attribution = QLineEdit()
    attribution.setPlaceholderText("Attribution required by the provider")
    max_zoom = QSpinBox()
    max_zoom.setRange(1, 22)
    max_zoom.setValue(19)
    custom_rows = [("Tile template", template), ("Licence", licence), ("Attribution", attribution),
                   ("Finest zoom", max_zoom)]
    for label, widget in custom_rows:
        form.addRow(label, widget)
    layout.addLayout(form)
    layout.addWidget(note("Only use services whose terms permit downloading and caching for 3D scenes. "
                          "Missing tiles stay transparent; nothing is filled in.", "faint"))

    def update():
        key = provider.currentData()
        custom = key == "custom"
        for label, widget in custom_rows:
            widget.setVisible(custom)
            form.labelForField(widget).setVisible(custom)
        if custom:
            details.setText("XYZ tiles in Web Mercator (EPSG:3857), 256 px.")
        else:
            item = ORTHO_PROVIDERS[key]
            details.setText(f"{item['note']} Licence: {item['licence']}.")
    provider.currentIndexChanged.connect(update)
    update()
    buttons = dialog_buttons(dialog, "Download")
    layout.addWidget(buttons)
    if region_note:
        layout.insertWidget(1, note(region_note, "faint"))
    while dialog.exec() == QDialog.DialogCode.Accepted:
        key = provider.currentData()
        if key != "custom":
            return {"provider": key}
        if not template.text().strip().startswith("https://") or not all(
                part in template.text() for part in ("{z}", "{x}", "{y}")):
            QMessageBox.warning(dialog, "Custom tiles", "Enter an https:// template that contains {z}, {x} and {y}.")
            continue
        if not licence.value():
            QMessageBox.warning(dialog, "Custom tiles", "Enter the licence that permits downloading these tiles.")
            continue
        return {"provider": "custom", "custom": {"template": template.text().strip(), "licence": licence.value(),
                                                 "attribution": attribution.text().strip(),
                                                 "max_zoom": max_zoom.value()}}
    return None


def street_imagery_dialog(parent, area_km2):
    """Choose the image size for a Panoramax download. Returns {"size"} or None."""
    dialog, layout = form_dialog(parent, "Download street imagery", "Download street imagery",
                                 "Openly licensed street-level photographs from the Panoramax federation, with "
                                 "each contributor's position, heading and licence.")
    form = form_layout()
    size = QComboBox()
    size.setObjectName("size")
    for key, (label, _) in IMAGE_SIZES.items():
        size.addItem(label, key)
    size.setCurrentIndex(size.findData("sd"))
    form.addRow("Image size", size)
    form.addRow("Area", note(f"{area_km2:.2f} km² (up to {MAX_AREA_KM2:g} km² per download)", "muted"))
    layout.addLayout(form)
    layout.addWidget(note("Only photographs under open licences (CC BY-SA, CC BY, CC0, Etalab, ODbL) are kept. "
                          f"{STREET_ATTRIBUTION}.", "faint"))
    layout.addWidget(dialog_buttons(dialog, "Download"))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return {"size": size.currentData()}


def photo_dialog(parent, project, photo):
    """Show one street photograph with its reported metadata and licence."""
    dialog, layout = form_dialog(parent, "Street photograph", photo.get("producer") or "Street photograph")
    dialog.setMinimumWidth(560)
    image = QLabel()
    image.setAlignment(Qt.AlignmentFlag.AlignCenter)
    pixmap = QPixmap(str(project.file(photo["image"]))) if photo.get("image") else QPixmap()
    if pixmap.isNull():
        image.setText("Image not downloaded")
    else:
        image.setPixmap(pixmap.scaled(820, 520, Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation))
    layout.addWidget(image)
    form = form_layout()
    heading = photo.get("heading")
    rows = [("Captured", (photo.get("captured") or "Unknown").replace("T", " ")[:19]),
            ("Heading", f"{heading:.0f}° from north" if isinstance(heading, (int, float)) else "Not reported"),
            ("Position", f"{photo['lat']:.6f}, {photo['lon']:.6f}"
             + (f" · ±{photo['horizontal_accuracy_m']:g} m reported" if photo.get("horizontal_accuracy_m") else "")),
            ("Camera", photo.get("camera") or "Not reported"),
            ("Licence", photo.get("licence") or "Unknown"),
            ("Source", photo.get("instance") or "Panoramax")]
    for label, value in rows:
        field = QLabel(str(value))
        field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        field.setWordWrap(True)
        form.addRow(label, field)
    layout.addLayout(form)
    layout.addWidget(note(f"{STREET_ATTRIBUTION}. Photograph by {photo.get('producer') or 'a Panoramax contributor'}.",
                          "faint"))
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(dialog.reject)
    if photo.get("instance"):
        open_button = QPushButton("Open on Panoramax")
        buttons.addButton(open_button, QDialogButtonBox.ButtonRole.ActionRole)
        open_button.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl(f"https://api.panoramax.xyz/#focus=pic&pic={photo['id']}")))
    layout.addWidget(buttons)
    dialog.exec()


def attribution_dialog(parent, rows):
    """List every data source with provider, licence and attribution."""
    dialog, layout = form_dialog(parent, "Data sources", "Data sources and attribution",
                                 "Include these attributions wherever the scene, renders or exports are shared.")
    dialog.setMinimumSize(760, 420)
    table = QTreeWidget()
    table.setObjectName("attributions")
    table.setColumnCount(4)
    table.setHeaderLabels(["Data", "Provider", "Licence", "Attribution"])
    table.setRootIsDecorated(False)
    table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    table.setWordWrap(True)
    for row in rows:
        item = QTreeWidgetItem([str(value) for value in row])
        for column, value in enumerate(row):
            item.setToolTip(column, str(value))
        table.addTopLevelItem(item)
    header = table.header()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
    layout.addWidget(table, 1)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    copy = QPushButton("Copy attributions")
    buttons.addButton(copy, QDialogButtonBox.ButtonRole.ActionRole)

    def copy_text():
        lines = sorted({f"{row[1]} — {row[3]} ({row[2]})" for row in rows})
        QGuiApplication.clipboard().setText("\n".join(lines))
    copy.clicked.connect(copy_text)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if not rows:
        layout.insertWidget(2, note("No data has been imported yet.", "muted"))
    dialog.exec()
