import json
import time

import pytest

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from terrablender.project import Project
from terrablender.providers import import_buildings
from terrablender.region_picker import RegionPicker
from terrablender.ui import MainWindow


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
    wait_for(lambda: window.building_list.count() == 1)
    window.source.grab()
    identity = next(iter(window.buildings))
    vertices = window.source.meshes[0].vertices
    xs, ys, _ = window.source.projection(vertices.mean(axis=0, keepdims=True))
    click_at = QPoint(round(xs[0]), round(ys[0]))
    QTest.mouseClick(window.source, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, click_at)
    assert window.selected == {identity}
    assert window.generate_button.isEnabled()
    assert "Town Hall" in window.inspector_text.toPlainText()
    assert "Source tag height" in window.inspector_text.toPlainText()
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

    def edit(dialog):
        fields = {dialog.layout().labelForField(spin).text(): spin for spin in dialog.findChildren(QDoubleSpinBox)}
        assert fields["North"].value() == 48.1
        assert fields["South"].value() == 48.
        fields["East"].setValue(10.2 if submitted else 10.15)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", edit)
    window.import_dialog("import_raster", "elevation")
    assert [item["path"] for item in submitted] == paths
    assert [item["bounds"] for item in submitted] == [[10.,48.,10.15,48.1], [10.,48.,10.2,48.1]]
    window.thread_pool.waitForDone()
    app.processEvents()
    window.close()
