import json
import time

import pytest
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox

from terrablender.area_map import AreaMap, TileLoader, geographic, mercator, project_layers
from terrablender.project import Project
from terrablender.providers import import_buildings
from terrablender.region_picker import RegionPicker, describe_area


@pytest.fixture(autouse=True)
def offscreen(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "preferences"))
    return QApplication.instance() or QApplication([])


def footprint_project(tmp_path):
    project = Project.create(tmp_path / "project")
    source = tmp_path / "footprints.geojson"
    source.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": f"b{i}", "properties": {"height": 10},
         "geometry": {"type": "Polygon", "coordinates": [[
             [16.37 + i * 0.001, 48.2], [16.3705 + i * 0.001, 48.2], [16.3705 + i * 0.001, 48.2004],
             [16.37 + i * 0.001, 48.2004], [16.37 + i * 0.001, 48.2]]]}}
        for i in range(3)]}), encoding="utf-8")
    import_buildings(project, source)
    return project


def test_project_layers_are_in_web_mercator(tmp_path):
    project = footprint_project(tmp_path)
    layers = project_layers(project)
    assert layers["count"] == 3
    points, offsets = layers["footprints"]
    assert len(offsets) == 4
    lon, lat = geographic(*points[0])
    assert lon == pytest.approx(16.37, abs=1e-6) and lat == pytest.approx(48.2, abs=1e-6)
    x0, y0, x1, y1 = layers["bounds"]
    assert geographic(x0, y0) == pytest.approx((16.37, 48.2), abs=1e-6)
    assert geographic(x1, y1) == pytest.approx((16.3725, 48.2004), abs=1e-6)


def test_drawing_moving_and_resizing_the_area():
    view = AreaMap()
    view.resize(800, 600)
    view.show()
    view.fit((*map(float, mercator(16.36, 48.19)), *map(float, mercator(16.38, 48.21))), 1.0)
    emitted = []
    view.changed.connect(emitted.append)

    def drag(start, end, button=Qt.MouseButton.LeftButton):
        QTest.mousePress(view, button, Qt.KeyboardModifier.NoModifier, start)
        QTest.mouseMove(view, end)
        QTest.mouseRelease(view, button, Qt.KeyboardModifier.NoModifier, end)

    drag(QPoint(200, 150), QPoint(600, 450))
    drawn = emitted[-1]
    west, north = geographic(*view.to_map(QPointF(200, 150)))
    east, south = geographic(*view.to_map(QPointF(600, 450)))
    assert drawn == pytest.approx([west, south, east, north], abs=1e-6)
    # Dragging the east edge widens the area only to the east.
    drag(QPoint(600, 300), QPoint(700, 300))
    assert emitted[-1][0] == pytest.approx(drawn[0]) and emitted[-1][2] > drawn[2]
    assert emitted[-1][1] == pytest.approx(drawn[1]) and emitted[-1][3] == pytest.approx(drawn[3])
    # Dragging inside moves it without changing its size.
    before = emitted[-1]
    drag(QPoint(400, 300), QPoint(450, 300))
    assert emitted[-1][2] - emitted[-1][0] == pytest.approx(before[2] - before[0])
    assert emitted[-1][0] > before[0]
    # Panning does not change the area; a click clears it.
    count = len(emitted)
    drag(QPoint(100, 100), QPoint(150, 120), Qt.MouseButton.RightButton)
    assert len(emitted) == count
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(20, 20))
    assert emitted[-1] == [] and view.bounds() is None
    view.grab()
    view.close()


def test_picker_syncs_fields_and_explains_the_osm_limit(tmp_path, monkeypatch):
    project = footprint_project(tmp_path)
    monkeypatch.setattr(TileLoader, "fetch", lambda self, key: self.failed.add(key))   # no network in tests
    picker = RegionPicker([16.36, 48.19, 16.38, 48.21], None, project=project, basemap="none")
    picker.resize(900, 700)
    picker.show()
    deadline = time.monotonic() + 8
    while picker.map.loading and time.monotonic() < deadline:
        QTest.qWait(20)
    assert not picker.map.loading and picker.map.footprints is not None
    assert "3 building footprints" in picker.legend.text()
    assert picker.findChild(QComboBox, "basemap").currentData() == "none"
    picker.grab()
    # Fields follow the map, and the map follows the fields.
    picker.map.set_bounds([16.37, 48.2, 16.375, 48.205])
    assert [field.value() for field in picker.fields] == pytest.approx([16.37, 48.2, 16.375, 48.205])
    picker.fields[2].setValue(16.38)
    assert picker.map.bounds()[2] == pytest.approx(16.38)
    assert "km²" in picker.size_label.text()
    checkbox = picker.findChild(QCheckBox, "autoOsm")
    assert checkbox.isEnabled()
    # Above the Overpass limit the option is disabled and the reason is shown inline, not as an error.
    picker.map.set_bounds([15.0, 47.5, 17.0, 48.5])
    assert not checkbox.isEnabled() and "too large for OpenStreetMap" in picker.size_label.text()
    picker.submit("download")
    assert picker.action is None and "up to 2,500 km²" in picker.error.text()
    picker.submit("save")
    assert picker.bounds == [15.0, 47.5, 17.0, 48.5] and picker.action == "save"


def test_describe_area():
    text, area = describe_area([16.37, 48.2, 16.38, 48.21])
    assert "km²" in text and area == pytest.approx(0.82, abs=0.02)
