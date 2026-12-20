import json
import time

from PySide6.QtCore import QPointF, Qt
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


def test_desktop_renders_and_selects_buildings(tmp_path, monkeypatch):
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
    window.show()
    wait_for(lambda: window.building_list.count() == 1)
    wait_for(lambda: bool(window.source.hits))
    identity, polygon = window.source.hits[-1]
    click_at = polygon.boundingRect().center().toPoint()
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
