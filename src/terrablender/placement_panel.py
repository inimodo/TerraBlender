"""The asset placement tool: choose a plan, decide which assets it uses, and adjust single objects."""

from __future__ import annotations

import json
import math

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMessageBox, QScrollArea,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from .detection import DETECTORS, KEEP_SCORE
from .dialogs import form_layout, note, section
from .library import library_assets
from .map_data import OBJECTS
from .panel_parts import JobStrip, plain_button, primary_button
from .placement import AUTO, NONE, PLACEMENT_PREFIX, active_plan
from .placement_plan import (PLAN_DEFAULTS, SOURCES, activate_plan, change_plan, create_plan, delete_plan, edit_items, inputs_key,
                             plans)
from .segmentation import DEVICES, installed
from .theme import dot, icon
from .workshop import combo


class PlacementPanel(QWidget):
    compile_requested = Signal(str)
    placement_changed = Signal()            # the output has to follow
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project, self.plan, self.key, self.item = None, None, None, None
        self.assets = []
        self.setMinimumWidth(360)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(8)
        title = QLabel("Asset placement")
        title.setProperty("role", "heading")
        outer.addWidget(title)
        row = QHBoxLayout()
        self.plans = combo([], None)
        self.plans.clear()
        self.plans.setAccessibleName("Placement plan")
        self.plans.setToolTip("The plan whose objects are placed in the output")
        self.plans.activated.connect(lambda _: self.activate())
        row.addWidget(self.plans, 1)
        for name, tip, callback in (("new", "New plan", self.new_plan), ("edit", "Rename plan", self.rename),
                                    ("delete", "Delete plan", self.delete)):
            button = QToolButton()
            button.setIcon(icon(name))
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            button.clicked.connect(lambda checked=False, callback=callback: self.guarded(callback))
            row.addWidget(button)
            setattr(self, f"{name}_button", button)
        outer.addLayout(row)
        self.status = note("", "muted")
        outer.addWidget(self.status)

        self.selection = QFrame()
        self.selection.setObjectName("card")
        box = QVBoxLayout(self.selection)
        box.setContentsMargins(10, 8, 10, 8)
        self.selection_text = note("")
        box.addWidget(self.selection_text)
        choice = QHBoxLayout()
        self.item_asset = QComboBox()
        self.item_asset.setAccessibleName("Asset at this place")
        self.item_asset.activated.connect(lambda _: self.guarded(self.replace_item))
        choice.addWidget(self.item_asset, 1)
        box.addLayout(choice)
        actions = QHBoxLayout()
        actions.addWidget(plain_button("Turn 15°", "retry", lambda: self.guarded(self.turn_item), "Turn clockwise"))
        actions.addWidget(plain_button("Remove here", "delete", lambda: self.guarded(self.remove_item),
                                       "Remove this object. It stays removed when the plan is compiled again"))
        box.addLayout(actions)
        self.selection.hide()
        outer.addWidget(self.selection)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        inner = QVBoxLayout(body)
        inner.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(body)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll, 1)
        inner.addWidget(section("Objects and their assets"))
        self.table = QTableWidget(len(OBJECTS), 3)
        self.table.setHorizontalHeaderLabels(["Object", "Found", "Asset"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setShowGrid(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        # The whole panel scrolls, so the table shows every row.
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setFixedHeight(30 * len(OBJECTS) + 34)
        self.categories, self.rules = {}, {}
        for index, (category, (text, color)) in enumerate(OBJECTS.items()):
            entry = QTableWidgetItem(dot(color), text)
            entry.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            entry.setToolTip("Search for this object when the plan is compiled")
            self.table.setItem(index, 0, entry)
            count = QTableWidgetItem("")
            count.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(index, 1, count)
            rule = combo([], None)
            rule.clear()
            rule.setAccessibleName(f"Asset for {text}")
            rule.activated.connect(lambda _, category=category: self.guarded(lambda: self.rule_changed(category)))
            self.table.setCellWidget(index, 2, rule)
            self.categories[category], self.rules[category] = entry, rule
        self.table.itemChanged.connect(lambda _: self.options_edited())
        inner.addWidget(self.table)
        inner.addWidget(section("Where objects come from"))
        form = form_layout()
        self.checks = {}

        def check(key, text, tip=""):
            widget = QCheckBox(text)
            widget.setToolTip(tip)
            widget.toggled.connect(lambda _: self.options_edited())
            self.checks[key] = widget
            form.addRow(widget)
        check("map", "OpenStreetMap map data", "Trees, lamps, benches and other mapped objects")
        check("photos", "Street photos · AI", "Recognises objects in the downloaded street photos and locates them on the ground")
        check("orthophoto", "Orthophoto · AI", "Recognises cars and tree crowns from above")
        self.fields = {
            "detector": combo([(f"{item['name']} · {item['note']}", key) for key, item in DETECTORS.items()], "standard"),
            "device": combo([(text, key) for key, text in DEVICES.items()], "auto"),
            "threshold": combo([("High · fewer mistakes", 0.45), ("Medium", 0.35), ("Low · finds more", 0.27)], 0.35),
            "views": combo([("1 photo is enough", 1), ("2 photos", 2), ("3 photos", 3)], 2),
        }
        for key, text in (("detector", "AI model"), ("device", "Run on"), ("threshold", "Certainty"), ("views", "Seen in at least")):
            form.addRow(text, self.fields[key])
            self.fields[key].activated.connect(lambda _: self.options_edited())
        inner.addLayout(form)
        ok, reason = installed()
        if not ok:
            inner.addWidget(note(reason, "faint"))
        inner.addWidget(section("Fill gaps with estimates"))
        form = form_layout()
        check("estimate_cars", "Parked cars on car parks and along streets")
        check("estimate_lamps", "Lamps along streets mapped as lit")
        check("estimate_forest", "Trees in mapped forests")
        inner.addLayout(form)
        inner.addWidget(note("Estimates do not come from observations. They are counted and marked separately.", "faint"))
        self.report = note("", "faint")
        inner.addWidget(self.report)

        self.job = JobStrip()
        outer.addWidget(self.job)
        self.restore = plain_button("Restore removed objects", "retry", lambda: self.guarded(self.restore_items))
        outer.addWidget(self.restore)
        self.button = primary_button("Compile plan", "place", lambda: self.guarded(self.compile))
        outer.addWidget(self.button)
        # Several quick changes are saved together.
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(400)
        self.save_timer.timeout.connect(lambda: self.guarded(self.save_options))

    def guarded(self, callback):
        try:
            return callback()
        except (ValueError, OSError, RuntimeError) as error:
            self.failed.emit(str(error))

    # ---- content
    def set_project(self, project):
        self.save_timer.stop()
        self.project, self.key = project, None
        self.show_item(None)
        self.refresh()

    def refresh(self):
        if not self.project or self.save_timer.isActive():
            return
        listed, active = plans(self.project), active_plan(self.project)
        self.assets = library_assets(self.project)
        self.plan = next((plan for plan in listed if plan["id"] == active), None)
        with self.project.connect() as connection:
            removed = connection.execute("SELECT COUNT(*) FROM placements WHERE plan_id = ? AND removed = 1", (active,)).fetchone()[0]
        outdated = bool(self.plan and self.plan["updated"] and self.plan["report"].get("inputs") != inputs_key(self.project))
        changed = bool(self.plan and self.plan["updated"] and self.compiled_part(self.plan["options"])
                       != self.compiled_part(self.plan["report"].get("options", {})))
        placed = self.project.state("placement") or {}
        key = json.dumps([listed, active, [(a["id"], a["name"], a["category"]) for a in self.assets], removed, outdated, placed])
        if key == self.key:
            return
        self.key = key
        with QSignalBlocker(self.plans):
            self.plans.clear()
            for plan in listed:
                self.plans.addItem(f"{plan['name']} · {plan['items']:,} objects" if plan["updated"] else f"{plan['name']} · not compiled",
                                   plan["id"])
            if not listed:
                self.plans.addItem("No plan yet")
            self.plans.setCurrentIndex(max(0, self.plans.findData(active)))
        for button in (self.edit_button, self.delete_button):
            button.setEnabled(self.plan is not None)
        self.show_options((self.plan or {}).get("options", PLAN_DEFAULTS), (self.plan or {}).get("report", {}))
        self.restore.setVisible(bool(removed))
        self.restore.setText(f"Restore {removed:,} removed object{'s' if removed != 1 else ''}")
        self.button.setText("Update plan" if self.plan and self.plan["updated"] else "Compile plan")
        self.status.setText(self.status_text(placed, outdated, changed))
        if self.item:
            self.show_item(self.item["id"])

    @staticmethod
    def compiled_part(options):
        """The options that need a new compilation; the choice of assets does not."""
        return {key: value for key, value in options.items() if key not in {"assets", "device"}}

    def status_text(self, placed, outdated, changed):
        if not self.plan:
            return "Compile a plan to find out where trees, lamps, cars and other objects stand."
        if not self.plan["updated"]:
            return "Compile this plan to find its objects."
        parts = []
        if outdated:
            parts.append("New data is available. Update the plan to use it.")
        elif changed:
            parts.append("The settings changed. Update the plan to apply them.")
        if placed.get("plan") == self.plan["id"]:
            text = f"{placed['count']:,} assets placed in the output."
            missing = placed.get("missing", {})
            if missing:
                kinds = ", ".join(f"{OBJECTS[key][0].lower()} ({value:,})" for key, value in sorted(missing.items(), key=lambda i: -i[1]))
                text += f" No library asset yet for: {kinds}."
            if placed.get("ungrounded"):
                text += f" {placed['ungrounded']:,} stand at height zero because there is no terrain there."
            parts.append(text)
        return " ".join(parts)

    def show_options(self, options, report):
        counts = report.get("counts", {})
        with QSignalBlocker(self.table):
            for index, category in enumerate(OBJECTS):
                self.categories[category].setCheckState(Qt.CheckState.Checked if category in options["categories"]
                                                        else Qt.CheckState.Unchecked)
                self.table.item(index, 1).setText(f"{counts[category]:,}" if counts.get(category) else "–")
                self.fill_rule(self.rules[category], category, options["assets"].get(category, AUTO))
        for key, widget in self.checks.items():
            with QSignalBlocker(widget):
                widget.setChecked(bool(options[key]))
        for key, widget in self.fields.items():
            with QSignalBlocker(widget):
                index = widget.findData(options[key])
                if index < 0:
                    widget.addItem(str(options[key]), options[key])
                    index = widget.count() - 1
                widget.setCurrentIndex(index)
        lines = []
        if report:
            sources = [f"{SOURCES[key]}: {value:,}" for key, value in report.get("sources", {}).items()]
            if sources:
                lines.append(" · ".join(sources))
            if report.get("estimates"):
                lines.append(f"{report['estimates']:,} of them are estimates")
            lines += report.get("notes", [])
        self.report.setText("Last result\n" + "\n".join(lines) if lines else "")

    def fill_rule(self, widget, category, rule):
        own = [asset for asset in self.assets if asset["category"] == category]
        with QSignalBlocker(widget):
            widget.clear()
            widget.addItem(f"Mix of all {len(own)}" if len(own) > 1 else own[0]["name"] if own else "No asset yet", AUTO)
            widget.addItem("Do not place", NONE)
            for asset in own + [asset for asset in self.assets if asset["category"] != category]:
                widget.addItem(("Only " if asset in own else "") + asset["name"], asset["id"])
            value = rule[0] if isinstance(rule, list) and rule else rule
            widget.setCurrentIndex(max(0, widget.findData(value)))

    # ---- plan
    def activate(self):
        if self.project and (plan_id := self.plans.currentData()):
            if self.save_timer.isActive():
                self.save_timer.stop()
                self.guarded(self.save_options)
            activate_plan(self.project, plan_id)
            self.show_item(None)
            self.refresh()
            self.placement_changed.emit()

    def ensure_plan(self):
        if self.plan is None:
            plan_id = create_plan(self.project, "Placement plan", self.options())
            activate_plan(self.project, plan_id)
            self.plan = next(plan for plan in plans(self.project) if plan["id"] == plan_id)
        return self.plan

    def new_plan(self):
        if not self.project:
            return
        name, ok = QInputDialog.getText(self, "New placement plan", "Name", text=f"Plan {len(plans(self.project)) + 1}")
        if ok:
            activate_plan(self.project, create_plan(self.project, name, self.options()))
            self.refresh()
            self.placement_changed.emit()

    def rename(self):
        if self.plan:
            name, ok = QInputDialog.getText(self, "Rename placement plan", "Name", text=self.plan["name"])
            if ok:
                change_plan(self.project, self.plan["id"], name=name)
                self.refresh()

    def delete(self):
        if self.plan and QMessageBox.question(self, "Delete placement plan", f"Delete “{self.plan['name']}” and your changes to its "
                                              "objects?") == QMessageBox.StandardButton.Yes:
            delete_plan(self.project, self.plan["id"])
            self.show_item(None)
            self.refresh()
            self.placement_changed.emit()

    def options(self):
        rules = {}
        for category, widget in self.rules.items():
            value = widget.currentData()
            if value not in {None, AUTO}:
                rules[category] = NONE if value == NONE else [value]
        return {"categories": [key for key, entry in self.categories.items() if entry.checkState() == Qt.CheckState.Checked],
                **{key: widget.isChecked() for key, widget in self.checks.items()},
                **{key: widget.currentData() for key, widget in self.fields.items()}, "assets": rules}

    def options_edited(self):
        if self.project:
            self.save_timer.start()

    def save_options(self):
        change_plan(self.project, self.ensure_plan()["id"], options=self.options())
        self.refresh()

    def rule_changed(self, category):
        if self.project:
            self.save_timer.stop()
            self.save_options()
            self.placement_changed.emit()

    def compile(self):
        if self.project:
            if self.save_timer.isActive() or self.plan is None:
                self.save_timer.stop()
                self.save_options()
            self.compile_requested.emit(self.plan["id"])

    # ---- single objects
    def show_item(self, identity):
        """Show an object that was clicked in the output view; None clears it."""
        self.item = None
        if identity and self.project and self.plan:
            with self.project.connect() as connection:
                row = connection.execute("SELECT * FROM placements WHERE plan_id = ? AND id = ? AND removed = 0",
                                         (self.plan["id"], identity)).fetchone()
            self.item = {**dict(row), "detail": json.loads(row["detail"])} if row else None
        self.selection.setVisible(self.item is not None)
        if not self.item:
            return
        item, detail = self.item, self.item["detail"]
        lines = [f"{OBJECTS[item['category']][0]} · {SOURCES[item['source']]}" + (" · estimate" if item["estimate"] else "")]
        if item["source"] in {"photos", "orthophoto"}:
            lines.append(f"{item['confidence']:.0%} certain" + (f" · seen in {detail['views']} photos" if detail.get("views") else ""))
        if detail.get("moved_to_kerb_m"):
            lines.append("Mapped on the road, moved to the kerb")
        if detail.get("note"):
            lines.append(detail["note"])
        self.selection_text.setText("\n".join(lines))
        with QSignalBlocker(self.item_asset):
            self.item_asset.clear()
            self.item_asset.addItem("Chosen by the plan", None)
            for asset in sorted(self.assets, key=lambda a: a["category"] != item["category"]):
                self.item_asset.addItem(asset["name"], asset["id"])
            self.item_asset.setCurrentIndex(max(0, self.item_asset.findData(item["asset_id"])))

    def change_item(self, **changes):
        if self.item:
            edit_items(self.project, self.plan["id"], [self.item["id"]], **changes)
            self.show_item(self.item["id"])
            self.placement_changed.emit()

    def replace_item(self):
        self.change_item(asset_id=self.item_asset.currentData())

    def turn_item(self):
        if self.item:
            self.change_item(turn=(self.item["turn"] + math.radians(15)) % (2 * math.pi))

    def remove_item(self):
        self.change_item(removed=1)
        self.refresh()

    def restore_items(self):
        with self.project.connect() as connection:
            ids = [row[0] for row in connection.execute("SELECT id FROM placements WHERE plan_id = ? AND removed = 1",
                                                        (self.plan["id"],))]
        edit_items(self.project, self.plan["id"], ids, removed=0)
        self.refresh()
        self.placement_changed.emit()


def placement_id(identity) -> str | None:
    return identity[len(PLACEMENT_PREFIX):] if isinstance(identity, str) and identity.startswith(PLACEMENT_PREFIX) else None


assert KEEP_SCORE <= 0.27
