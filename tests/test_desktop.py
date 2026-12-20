import json
import time

import pytest

from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from terrablender.project import Project
from terrablender.providers import import_buildings
from terrablender.region_picker import RegionPicker
from terrablender.ui import MainWindow


@pytest.fixture(autouse=True)
def isolated_preferences(tmp_path):
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "preferences"))


def wait_for(predicate, seconds=8):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(20)
    assert predicate()


@pytest.mark.parametrize("software_only", [False, True])
def test_desktop_renders_and_selects_buildings(tmp_path, monkeypatch, software_only):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    project = Project.create(tmp_path / "project")
    source = tmp_path / "footprints.geojson"
    source.write_text(json.dumps({
        "type": "Feature", "id": "town-hall", "properties": {"name": "Town Hall", "height": 11},
        "geometry": {"type": "Polygon", "coordinates": [[
            [11, 48], [11.00015, 48], [11.00015, 48.0001], [11, 48.0001], [11, 48],
        ]]},
    }), encoding="utf-8")
    import_buildings(project, source)
    window = MainWindow(project.path)
    window.source.software_only = software_only
    window.show()
    wait_for(lambda: window.building_list.topLevelItemCount() == 1)
    window.source.grab()
    identity = next(iter(window.buildings))
    vertices = window.source.meshes[0].vertices
    xs, ys, _ = window.source.projection(vertices.mean(axis=0, keepdims=True))
    click_at = QPoint(round(xs[0]), round(ys[0]))
    QTest.mouseClick(window.source, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, click_at)
    assert window.selected == {identity}
    assert window.generate_button.isEnabled()
    assert "Town Hall" in window.properties_text()
    assert "Source tag height" in window.properties_text()
    assert window.stack.currentIndex() == 1
    assert str(project.path) in window.recent_projects()
    assert not window.output.meshes
    picker = RegionPicker([10.99, 47.99, 11.01, 48.01], window)
    picker.show()
    picker.read_map()
    picker.submit("save")
    assert picker.bounds == [10.99, 47.99, 11.01, 48.01]
    assert picker.software_map.coordinates(QPointF(picker.software_map.width() / 2,
                                                  picker.software_map.height() / 2)) == (11.0, 48.0)
    window.close()
    app.processEvents()


def test_multi_file_raster_import_dialog(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QFileDialog
    from terrablender import ui

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    project = Project.create(tmp_path / "raster-ui")
    window = MainWindow()
    window.set_project(project)
    paths = ["first.tif", "second.tif"]
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: (paths, ""))
    monkeypatch.setattr(ui, "geographic_bounds", lambda path: [10., 48., 10.1, 48.1])
    submitted = []
    monkeypatch.setattr(window, "enqueue", lambda kind, payload: submitted.append(payload))
    monkeypatch.setattr("terrablender.dialogs.geographic_bounds", lambda path: [10., 48., 10.1, 48.1], raising=False)

    def edit(dialog):
        fields = {spin.objectName(): spin for spin in dialog.findChildren(QDoubleSpinBox)}
        assert fields["north"].value() == 48.1
        assert fields["south"].value() == 48.
        fields["east"].setValue(10.2 if submitted else 10.15)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", edit)
    window.import_dialog("import_raster", "elevation")
    assert [item["path"] for item in submitted] == paths
    assert [item["bounds"] for item in submitted] == [[10.,48.,10.15,48.1], [10.,48.,10.2,48.1]]
    window.thread_pool.waitForDone()
    app.processEvents()
    window.close()


def test_dropdown_dialogs_return_their_choices(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QComboBox, QDialog
    from terrablender import dialogs

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    reference = dialogs.HeightReference({"mode": "offset", "offset": 156.68})
    assert reference.mode.currentText().startswith("Vienna")
    assert reference.value() == {"mode": "offset", "offset": 156.68}
    reference.mode.setCurrentIndex(reference.mode.findData("terrain"))
    assert reference.value() == {"mode": "terrain", "offset": 0.0}
    reference.mode.setCurrentIndex(reference.mode.findData("custom"))
    reference.offset.setValue(-3.5)
    assert reference.value() == {"mode": "offset", "offset": -3.5}
    crs = dialogs.CrsBox()
    assert crs.value() is None
    crs.setCurrentIndex(crs.findData("EPSG:31256"))
    assert crs.value() == "EPSG:31256"
    crs.setEditText("EPSG:2154")
    assert crs.value() == "EPSG:2154"
    colors = dialogs.ColorBox(dialogs.WALL_COLORS, "#123456")
    assert colors.value() == "#123456"
    colors.setCurrentIndex(colors.findData(dialogs.WALL_COLORS["Red brick"]))
    assert colors.value() == dialogs.WALL_COLORS["Red brick"]

    project = Project.create(tmp_path / "settings")

    def choose(dialog):
        boxes = dialog.findChildren(QComboBox)
        detail = next(box for box in boxes if box.findData("preview") >= 0)
        detail.setCurrentIndex(detail.findData("preview"))
        workers = next(box for box in boxes if box.findData(3) >= 0 and box.count() == 8)
        workers.setCurrentIndex(workers.findData(3))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", choose)
    changes = dialogs.settings_dialog(None, project.settings())
    assert changes["terrain_detail"] == "preview"
    assert changes["cpu_workers"] == 3

    def generate(dialog):
        stage = next(box for box in dialog.findChildren(QComboBox) if box.findData("materials") >= 0)
        stage.setCurrentIndex(stage.findData("materials"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", generate)
    stage, options = dialogs.generation_dialog(None, 2, "all", project.settings()["generation"])
    assert stage == "materials"
    assert options["wall_color"] == project.settings()["generation"]["wall_color"]
    app.processEvents()


def test_height_mismatch_banner_and_alignment(tmp_path, monkeypatch):
    import numpy as np
    from PySide6.QtWidgets import QDialog
    from terrablender.terrain import import_raster, make_terrain
    from tests.test_heights import citygml, elevation

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    project = Project.create(tmp_path / "vienna")
    dem = elevation(tmp_path / "dgm.tif", np.full((120, 160), 170.0))
    source = import_raster(project, dem, "elevation", "fixture")
    directory = project.file("assets/terrain/manual")
    directory.mkdir()
    geometry = make_terrain(project, directory, {"elevation": [source]})
    with project.connect() as connection:
        connection.execute("INSERT INTO state(key, value) VALUES ('terrain', ?)", (json.dumps({
            "path": project.relative(directory), "sources": {"elevation": [source]},
            "coverage": geometry["coverage"]}),))
        project.touch(connection)
    import_buildings(project, citygml(tmp_path / "tile.gml"))
    window = MainWindow(project.path)
    window.show()
    wait_for(lambda: window.scene is not None and window.building_list.topLevelItemCount() == 3)
    assert window.notice.isVisible()
    assert "166.0 m below" in window.notice_text.text()
    assert window.terrain_badge.text().startswith("Terrain 1.0")
    assert "K vertices" in window.terrain_badge.text()
    submitted = []
    monkeypatch.setattr(window, "enqueue", lambda kind, payload, ids=None: submitted.append((kind, payload)))

    def choose(dialog):
        reference = dialog.findChild(dialogs_module().HeightReference)
        reference.mode.setCurrentIndex(reference.mode.findData("terrain"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", choose)
    window.align_heights()
    [(kind, payload)] = submitted
    assert kind == "import_buildings"
    assert payload["filename"] == "tile.gml"
    assert payload["vertical"] == {"mode": "terrain", "offset": 0.0}
    assert payload["path"].startswith(str(project.path))
    assert not window.notice.isVisible()
    window.thread_pool.waitForDone()
    window.close()
    app.processEvents()


def dialogs_module():
    from terrablender import dialogs

    return dialogs
