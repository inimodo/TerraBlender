"""The "Project Files" panel: a tree of everything imported into, downloaded for and generated in a project.

`collect` reads the project database and directory and returns plain nodes; it runs in a background
thread so large projects (thousands of CityGML files, big tile caches) do not block the window.
`ProjectFilesPanel` shows the nodes in a tree with a filter, and opens files or their folders.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
    QWidget,
)

from .theme import icon

RASTER_KINDS = {"elevation": ("Elevation", "terrain"), "orthoimage": ("Orthophotos", "photo"), "map": ("Map data", "map")}
BUILDING_PROVIDERS = ("CityGML", "GeoJSON", "OpenStreetMap")


def node(name, *, detail="", path=None, size=None, icon_name=None, building=None, children=None, key=None):
    return {"name": name, "detail": detail, "path": path, "size": size, "icon": icon_name,
            "building": building, "children": children or [], "key": key or name}


def file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def folder_size(path: Path) -> tuple[int, int]:
    """Total bytes and file count below a folder."""
    total = count = 0
    stack = [path]
    while stack:
        try:
            entries = os.scandir(stack.pop())
        except OSError:
            continue
        with entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
                        count += 1
                    elif entry.is_symlink():
                        count += 1
                except OSError:
                    continue
    return total, count


def plural(count: int, word: str) -> str:
    return f"{count:,} {word}" + ("" if count == 1 else "s")


def human_size(value: int | None) -> str:
    if value is None:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:,.0f} {unit}" if unit == "B" else f"{value:,.1f} {unit}"
        value /= 1024
    return ""


def total(children) -> int | None:
    sizes = [child["size"] for child in children if child["size"] is not None]
    return sum(sizes) if sizes else None


def day(timestamp: str | None) -> str:
    return (timestamp or "")[:10]


def collect(project) -> list[dict]:
    """The project's files as a tree of nodes. Safe to run in a background thread."""
    root = project.path
    groups = []
    with project.connect() as connection:
        sources = [dict(row) for row in connection.execute(
            "SELECT id, kind, provider, path, metadata, imported FROM sources ORDER BY imported, path")]
        counts = dict(connection.execute("SELECT source_id, COUNT(*) FROM buildings GROUP BY source_id").fetchall())
        generated = [dict(row) for row in connection.execute(
            "SELECT a.version, a.building_id, a.path, a.created, b.name, b.external_id, b.active_version "
            "FROM assets a JOIN buildings b ON b.id = a.building_id ORDER BY b.name, a.created")]
        states = {row["key"]: json.loads(row["value"]) for row in connection.execute(
            "SELECT key, value FROM state WHERE key IN ('terrain', 'game_terrain', 'street_imagery', 'scene', 'placement')")}
        library = [dict(row) for row in connection.execute(
            "SELECT id, name, category, path, updated FROM library WHERE removed = 0 ORDER BY category, name")]

    # Imported and downloaded source files, as recorded with their provenance.
    by_provider = defaultdict(list)
    rasters = defaultdict(list)
    for source in sources:
        try:
            metadata = json.loads(source["metadata"])
        except ValueError:
            metadata = {}
        path = root / source["path"]
        name = metadata.get("filename") or Path(source["path"]).name
        if source["provider"] == "OpenStreetMap" and metadata.get("region"):
            # Overpass responses are stored under a checksum; name them by the area they cover.
            name = "Overpass " + ", ".join(f"{value:.4f}" for value in metadata["region"])
        facts = [part for part in (
            plural(counts.get(source["id"], 0), "building") if source["kind"] == "buildings" else None,
            source["provider"] if source["kind"] != "buildings" else None,
            metadata.get("crs"), metadata.get("licence"), f"imported {day(source['imported'])}") if part]
        item = node(name, detail=" · ".join(facts), path=str(path), size=file_size(path),
                    key=f"source:{source['id']}")
        item["buildings"] = counts.get(source["id"], 0)
        if source["kind"] == "buildings":
            by_provider[source["provider"]].append(item)
        else:
            rasters[source["kind"]].append(item)
    if by_provider:
        providers = sorted(by_provider, key=lambda p: (BUILDING_PROVIDERS.index(p) if p in BUILDING_PROVIDERS else 9, p))
        children = []
        for provider in providers:
            files = by_provider[provider]
            buildings = sum(f["buildings"] for f in files)
            children.append(node(provider, detail=f"{plural(len(files), 'file')} · {plural(buildings, 'building')}", size=total(files),
                                 icon_name="buildings", children=files, key=f"buildings:{provider}"))
        buildings = sum(counts.values())
        files = sum(len(group) for group in by_provider.values())
        groups.append(node("Building data", detail=f"{plural(files, 'file')} · {plural(buildings, 'building')}", size=total(children), icon_name="buildings",
                           children=children, key="buildings"))
    for kind, (title, icon_name) in RASTER_KINDS.items():
        files = rasters.pop(kind, [])
        if files:
            groups.append(node(title, detail=plural(len(files), "GeoTIFF file" if kind != "map" else "file"), size=total(files), icon_name=icon_name,
                               children=files, key=kind))
    for kind, files in sorted(rasters.items()):
        groups.append(node(kind.capitalize(), detail=plural(len(files), "file"), size=total(files), children=files, key=kind))

    # Street imagery catalogues and their downloaded photographs.
    catalogues = (states.get("street_imagery") or {}).get("catalogues", [])
    if catalogues:
        children = []
        for relative in catalogues:
            path = root / relative
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                document = {}
            document = document if isinstance(document, dict) else {}
            pictures = [p for p in document.get("items", []) if isinstance(p, dict) and p.get("image")]
            licences = document.get("licences") or sorted({p["licence"] for p in pictures if p.get("licence")})
            facts = [plural(len(pictures), "photo"), document.get("provider", "Panoramax"), *map(str, licences),
                     f"{document['failed']} failed" if document.get("failed") else None]
            facts = [fact for fact in facts if fact]
            children.append(node(Path(relative).name, detail=" · ".join(facts), path=str(path), size=file_size(path),
                                 icon_name="photo", key=f"catalogue:{relative}"))
        photos = root / "data" / "street_imagery"
        size, count = folder_size(photos)
        children.append(node("Photographs", detail=plural(count, "file"), path=str(photos), size=size, icon_name="folder",
                             key="street:photos"))
        groups.append(node("Street imagery", detail=plural(len(catalogues), "catalogue"), size=size, icon_name="photo",
                           children=children, key="street"))

    # Generated assets: terrain, buildings (one entry per version) and the Blender scene.
    outputs = []
    terrain = states.get("terrain") or {}
    if terrain.get("path"):
        path = root / terrain["path"]
        size, count = folder_size(path)
        outputs.append(node("Elevation samples", detail=plural(count, "file") + " · read from the source rasters", path=str(path),
                            size=size, icon_name="terrain", key="generated:samples"))
    made = states.get("game_terrain") or {}
    if made.get("path") and made["path"] != terrain.get("path"):
        path = root / made["path"]
        size, count = folder_size(path)
        outputs.append(node("Terrain", detail=plural(count, "file") + " · chunks, textures and heightmap", path=str(path), size=size,
                            icon_name="terrain", key="generated:terrain"))
    if generated:
        per_building = defaultdict(list)
        names = {}
        for row in generated:
            path = root / row["path"]
            size, _ = folder_size(path)
            active = row["version"] == row["active_version"]
            per_building[row["building_id"]].append(node(
                f"Version {day(row['created'])} {row['created'][11:16]}", detail="active" if active else "",
                path=str(path), size=size, building=row["building_id"], key=f"version:{row['version']}"))
            names[row["building_id"]] = ((row["name"] or "").strip() or (row["external_id"] or "").strip()
                                         or row["building_id"][:12])
        children = [node(names[identity], detail=plural(len(versions), "version"),
                         path=str(Path(versions[-1]["path"]).parent), size=total(versions), building=identity,
                         icon_name="buildings", children=versions, key=f"building:{identity}")
                    for identity, versions in per_building.items()]
        outputs.append(node("Buildings", detail=f"{len(children):,} generated · {plural(len(generated), 'version')}",
                            size=total(children), icon_name="generate", children=children, key="generated:buildings"))
    if library:
        children = []
        for asset in library:
            path = root / asset["path"]
            children.append(node(asset["name"], detail=f"{asset['category'].replace('_', ' ')} · updated {day(asset['updated'])}",
                                 path=str(path), size=folder_size(path)[0], key=f"library:{asset['id']}"))
        outputs.append(node("Asset library", detail=plural(len(children), "asset"), size=total(children), icon_name="library",
                            children=children, key="generated:library"))
    placed = states.get("placement") or {}
    if placed.get("path"):
        path = root / placed["path"]
        outputs.append(node("Placed assets", detail=f"{placed['count']:,} objects · {placed['plan_name']}", path=str(path),
                            size=folder_size(path)[0], icon_name="place", key="generated:placement"))
    scene = states.get("scene") or {}
    if scene.get("path"):
        path = root / scene["path"]
        outputs.append(node(Path(scene["path"]).name, detail=f"Blender scene · published {day(scene.get('published'))}",
                            path=str(path), size=file_size(path), icon_name="export", key="generated:scene"))
    if outputs:
        groups.append(node("Generated", detail="", size=total(outputs), icon_name="generate", children=outputs,
                           key="generated"))

    # Caches: downloads that are reused (tiles, Overpass responses, AI models).
    cache = root / "cache"
    children = []
    if cache.is_dir():
        for entry in sorted(cache.iterdir()):
            if entry.is_dir():
                size, count = folder_size(entry)
                children.append(node(entry.name, detail=plural(count, "file"), path=str(entry), size=size,
                                     icon_name="folder", key=f"cache:{entry.name}"))
    if children:
        groups.append(node("Caches", detail="downloads kept for reuse", size=total(children), icon_name="folder",
                           children=children, key="cache"))
    logs = root / "logs"
    if logs.is_dir():
        size, count = folder_size(logs)
        groups.append(node("Logs", detail=plural(count, "file"), path=str(logs), size=size, icon_name="log", key="logs"))
    return groups


class FilesLoader(QObject):
    ready = Signal(object, object)

    def start(self, project, token):
        def work():
            try:
                result = collect(project)
            except Exception as error:      # shown in the panel; never breaks the window
                result = error
            try:
                self.ready.emit(token, result)
            except RuntimeError:
                pass
        threading.Thread(target=work, daemon=True).start()


class ProjectFilesPanel(QWidget):
    """Tree of the project's imported, downloaded and generated files."""

    building_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None
        self.stale = False             # the project changed while the panel was hidden
        self.token = 0
        self.loading = False
        self.again = False
        self.loader = FilesLoader(self)
        self.loader.ready.connect(self.loaded)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        bar = QHBoxLayout()
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter files")
        self.filter.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self.apply_filter)
        bar.addWidget(self.filter, 1)
        self.refresh_button = QToolButton()
        self.refresh_button.setIcon(icon("retry"))
        self.refresh_button.setToolTip("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        bar.addWidget(self.refresh_button)
        folder = QToolButton()
        folder.setIcon(icon("folder"))
        folder.setToolTip("Open the project folder")
        folder.clicked.connect(lambda: self.project and self.open_path(self.project.path))
        bar.addWidget(folder)
        layout.addLayout(bar)
        self.tree = QTreeWidget()
        self.tree.setObjectName("projectFiles")
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Name", "Details", "Size"])
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.resizeSection(0, 250)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.context_menu)
        self.tree.itemDoubleClicked.connect(self.activate)
        layout.addWidget(self.tree, 1)
        self.status = QLabel("Open a project to see its files.")
        self.status.setProperty("muted", True)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    # ------------------------------------------------------------- loading
    def showEvent(self, event):
        super().showEvent(event)
        if self.stale:
            self.refresh()

    def set_project(self, project):
        self.project = project
        self.tree.clear()
        self.refresh()

    def refresh(self):
        if not self.project:
            return
        self.stale = False
        if self.loading:
            self.again = True           # one more pass once the running one finishes
            return
        self.loading = True
        self.token += 1
        self.status.setText("Reading project files…")
        self.loader.start(self.project, (self.token, self.project.path))

    def loaded(self, token, result):
        self.loading = False
        if self.again:
            self.again = False
            self.refresh()
            return
        if not self.project or token != (self.token, self.project.path):
            return
        if isinstance(result, Exception):
            self.status.setText(f"Project files could not be read: {result}")
            return
        expanded = self.expanded_keys()
        selected = self.tree.currentItem().data(0, Qt.ItemDataRole.UserRole + 1) if self.tree.currentItem() else None
        self.tree.setUpdatesEnabled(False)
        self.tree.clear()
        for group in result:
            item = self.add(group, None, expanded, selected)
            if not expanded:
                item.setExpanded(group["key"] in {"buildings", "generated"})
        self.tree.setUpdatesEnabled(True)
        self.apply_filter(self.filter.text())
        files = sum(self.count(group) for group in result)
        size = sum(group["size"] or 0 for group in result)
        self.status.setText(f"{files:,} entries · {human_size(size)} in {self.project.path}" if result
                            else "Nothing imported yet. Import building data or download data for the project area.")

    def count(self, entry):
        return 1 if not entry["children"] else sum(self.count(child) for child in entry["children"])

    def add(self, entry, parent, expanded, selected):
        item = QTreeWidgetItem([entry["name"], entry["detail"], human_size(entry["size"])])
        item.setData(0, Qt.ItemDataRole.UserRole, entry["path"])
        item.setData(0, Qt.ItemDataRole.UserRole + 1, entry["key"])
        item.setData(0, Qt.ItemDataRole.UserRole + 2, entry["building"])
        item.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tip = "\n".join(part for part in (entry["name"], entry["detail"], entry["path"]) if part)
        for column in range(3):
            item.setToolTip(column, tip)
        if entry["icon"]:
            item.setIcon(0, icon(entry["icon"]))
        if parent is None:
            self.tree.addTopLevelItem(item)
            font = item.font(0)
            font.setBold(True)
            item.setFont(0, font)
        else:
            parent.addChild(item)
        for child in entry["children"]:
            self.add(child, item, expanded, selected)
        if entry["key"] in expanded:
            item.setExpanded(True)
        if selected and entry["key"] == selected:
            self.tree.setCurrentItem(item)
        return item

    def expanded_keys(self):
        keys = set()
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if item.isExpanded():
                keys.add(item.data(0, Qt.ItemDataRole.UserRole + 1))
            stack.extend(item.child(i) for i in range(item.childCount()))
        return keys

    def apply_filter(self, text):
        text = text.strip().lower()

        def visit(item):
            own = not text or any(text in item.text(c).lower() for c in range(2))
            children = [visit(item.child(i)) for i in range(item.childCount())]
            visible = own or any(children)
            if own and text:                # a matching group shows all of its files
                for i in range(item.childCount()):
                    reveal(item.child(i))
            item.setHidden(not visible)
            if text and any(children):
                item.setExpanded(True)
            return visible

        def reveal(item):
            item.setHidden(False)
            for i in range(item.childCount()):
                reveal(item.child(i))

        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))

    # ------------------------------------------------------------- actions
    def open_path(self, path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def folder_of(self, path):
        path = Path(path)
        return path if path.is_dir() else path.parent

    def activate(self, item, column=0):
        building = item.data(0, Qt.ItemDataRole.UserRole + 2)
        if building:
            self.building_requested.emit(building)
            return
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if path:
            self.open_path(self.folder_of(path))

    def context_menu(self, position):
        item = self.tree.itemAt(position)
        if not item:
            return
        path = item.data(0, Qt.ItemDataRole.UserRole)
        building = item.data(0, Qt.ItemDataRole.UserRole + 2)
        menu = QMenu(self)
        if building:
            menu.addAction(icon("select"), "Select building", lambda: self.building_requested.emit(building))
        if path:
            if Path(path).is_file():
                menu.addAction("Open file", lambda: self.open_path(path))
            menu.addAction(icon("folder"), "Show in folder", lambda: self.open_path(self.folder_of(path)))
            menu.addAction("Copy path", lambda: QGuiApplication.clipboard().setText(path))
        if not menu.isEmpty():
            menu.exec(self.tree.viewport().mapToGlobal(position))
