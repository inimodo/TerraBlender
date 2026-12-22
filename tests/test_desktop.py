import json
import time

import pytest

from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from terrablender.project import Project
from terrablender.providers import import_buildings
from terrablender.area_map import geographic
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
    wait_for(lambda: window.listed_count() == 1)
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
    centre = picker.map.to_map(QPointF(picker.map.width() / 2, picker.map.height() / 2))
    assert geographic(*centre) == pytest.approx((11.0, 48.0), abs=1e-6)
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
    wait_for(lambda: window.scene is not None and window.listed_count() == 3)
    assert window.notice.isVisible()
    assert "166.0 m below" in window.notice_text.text()
    assert window.terrain_badge.text().startswith("Elevation 1.0")
    assert "K samples" in window.terrain_badge.text()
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


def test_street_photos_downloads_and_attribution(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QComboBox, QDialog, QPushButton, QToolButton
    from terrablender import dialogs, ui
    from tests.test_imagery import VIENNA

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    project = Project.create(tmp_path / "photos")
    path = tmp_path / "buildings.geojson"
    lon, lat = 16.3706, 48.2074
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"height": 12},
        "geometry": {"type": "Polygon", "coordinates": [[[lon, lat], [lon + 0.0002, lat], [lon + 0.0002, lat + 0.0001],
                                                          [lon, lat + 0.0001], [lon, lat]]]}}]}))
    import_buildings(project, path, licence="fixture")
    images = project.file("data/street_imagery/panoramax/images")
    images.mkdir(parents=True)
    from PIL import Image
    Image.new("RGB", (64, 48), (90, 90, 90)).save(images / "a-sd.jpg")
    record = {"id": "a", "lon": lon + 0.0001, "lat": lat - 0.0001, "heading": 0, "licence": "CC-BY-SA-4.0",
              "producer": "Tester", "image": project.relative(images / "a-sd.jpg"), "assets": {}}
    catalogue = project.file("data/street_imagery/panoramax/catalogue-test.json")
    catalogue.write_text(json.dumps({"provider": "Panoramax", "downloaded": 1, "licences": ["CC-BY-SA-4.0"],
                                     "items": [record]}))
    project.set_state("street_imagery", {"catalogues": [project.relative(catalogue)]})
    window = MainWindow(project.path)
    window.resize(1280, 820)
    window.show()
    wait_for(lambda: window.scene is not None and window.source.photos)
    assert "1 street photos" in window.status_counts.text()
    window.select_in_view(window.scene.buildings[0]["id"], False)
    assert "1 within 40 m" in window.properties_text()
    window.source.repaint()
    [(center, _)] = window.source.photo_hits
    opened = []
    monkeypatch.setattr(dialogs, "photo_dialog", lambda parent, project, photo: opened.append(photo["id"]))
    QTest.mouseClick(window.source, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center.toPoint())
    assert opened == ["a"]
    window.set_layer("photos", False)
    window.source.repaint()
    assert window.source.photo_hits == []

    # The real photo dialog and the attribution list render without errors.
    monkeypatch.undo()
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    shown = []
    monkeypatch.setattr(QDialog, "exec", lambda self: shown.append(self) or QDialog.DialogCode.Rejected)
    dialogs.photo_dialog(window, project, record)
    window.show_attributions()
    table = shown[-1].findChild(ui.QTreeWidget, "attributions")
    texts = [[table.topLevelItem(i).text(c) for c in range(4)] for i in range(table.topLevelItemCount())]
    assert ["Street imagery · 1 photographs", "Panoramax", "CC-BY-SA-4.0"] == texts[-1][:3]
    assert texts[0][2] == "fixture"

    # Download menu entries open the area picker with a matching primary button.
    submitted = []
    monkeypatch.setattr(window, "enqueue", lambda kind, payload, ids=None: submitted.append((kind, payload)))

    def pick(dialog):
        if isinstance(dialog, RegionPicker):
            primary = [b.text() for b in dialog.findChildren(QPushButton) if b.property("primary")]
            assert primary == [dialog.windowTitle()]
            assert dialog.findChild(QToolButton, "downloadMenu").menu().actions()
            for field, value in zip(dialog.fields, VIENNA):
                field.setValue(value)
            dialog.submit("orthophoto" if "orthophoto" in dialog.windowTitle() else "street")
            return QDialog.DialogCode.Accepted
        if dialog.windowTitle() == "Download orthophoto":
            combo = dialog.findChild(QComboBox, "provider")
            assert combo.currentData() == "basemap-at"
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", pick)
    window.download_actions["orthophoto"].trigger()
    window.download_actions["street"].trigger()
    assert [kind for kind, _ in submitted] == ["fetch_orthophoto", "fetch_street_imagery"]
    assert submitted[0][1]["provider"] == "basemap-at" and submitted[1][1]["size"] == "sd"
    assert submitted[0][1]["bounds"] == pytest.approx(VIENNA)
    window.thread_pool.waitForDone()
    window.close()
    app.processEvents()


def test_multi_file_building_import_area_outline_and_automatic_osm(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QCheckBox, QDialog, QFileDialog, QLabel
    from terrablender import dialogs
    from terrablender.viewport import SceneLoader

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    project = Project.create(tmp_path / "multi")
    window = MainWindow()
    window.set_project(project)
    paths = [str(tmp_path / name) for name in ("109082.gml", "109083.gml", "extra.geojson")]
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: (paths, ""))
    submitted = []
    monkeypatch.setattr(window, "enqueue", lambda kind, payload, ids=None: submitted.append((kind, payload)))
    shown = []

    def accept(dialog):
        shown.append(dialog)
        if isinstance(dialog, RegionPicker):
            checkbox = dialog.findChild(QCheckBox, "autoOsm")
            assert checkbox.isChecked()
            for field, value in zip(dialog.fields, (16.37, 48.20, 16.38, 48.21)):
                field.setValue(value)
            dialog.submit("save")
            return QDialog.DialogCode.Accepted
        dialog.findChild(dialogs.HeightReference).mode.setCurrentIndex(1)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", accept)
    window.import_dialog("import_buildings")
    # One dialog for all files; each file becomes its own import job with the shared settings.
    assert len(shown) == 1 and "3 files" in [label.text() for label in shown[0].findChildren(QLabel)]
    assert [payload["path"] for _, payload in submitted] == paths
    assert {payload["vertical"]["mode"] for _, payload in submitted[:2]} == {"terrain"}
    assert "vertical" not in submitted[2][1]

    # Saving the project area downloads OpenStreetMap buildings and map data for it.
    submitted.clear()
    window.choose_area()
    assert [kind for kind, _ in submitted] == ["fetch_osm", "fetch_map"]
    assert all(payload == {"bounds": pytest.approx([16.37, 48.20, 16.38, 48.21])} for _, payload in submitted)
    assert project.settings()["region"] == pytest.approx([16.37, 48.20, 16.38, 48.21])

    # The source view draws the saved area once a CRS exists.
    project.mutate_settings(lambda data: data.update(crs="EPSG:32633", origin=[600000.0, 5340000.0, 0.0]))
    snapshot = SceneLoader().read(project)
    assert snapshot.area is not None and snapshot.area.shape[1] == 3 and snapshot.bounds is not None
    width = snapshot.area[:, 0].max() - snapshot.area[:, 0].min()
    assert 700 < width < 800  # 0.01° of longitude at 48.2° N
    window.source.set_area(snapshot.area)
    window.source.frame(snapshot.bounds)
    window.source.resize(400, 300)
    image = window.source.grab().toImage()
    yellow = sum(1 for x in range(0, 400, 2) for y in range(0, 300, 2)
                 if image.pixelColor(x, y).red() > 200 and image.pixelColor(x, y).blue() < 140)
    assert yellow > 20
    window.thread_pool.waitForDone()
    window.close()
    app.processEvents()


def test_building_workshop_settings_and_auto_generate(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    QApplication.instance() or QApplication([])
    project = Project.create(tmp_path / "workshop")
    features = []
    for index in range(3):
        lon = 11 + index * 0.0003
        features.append({"type": "Feature", "id": f"house-{index}", "properties": {"name": f"House {index}", "height": 9},
                         "geometry": {"type": "Polygon", "coordinates": [[[lon, 48], [lon + 0.0001, 48],
                                                                          [lon + 0.0001, 48.0001], [lon, 48.0001],
                                                                          [lon, 48]]]}})
    source = tmp_path / "houses.geojson"
    source.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    import_buildings(project, source)
    window = MainWindow(project.path)
    monkeypatch.setattr(window, "ensure_worker", lambda: None)
    window.show()
    wait_for(lambda: window.listed_count() == 3)
    names = {row["name"]: identity for identity, row in window.buildings.items()}

    # Clicking a building opens the workshop with its source geometry.
    window.select_in_view(names["House 0"], False)
    workshop = window.workshop
    assert window.workshop_dock.isVisible()
    assert workshop.title.text() == "House 0" and workshop.generate_button.isEnabled()
    assert len(workshop.input_view.meshes) == 1 and not workshop.output_view.meshes
    assert "Not generated" in workshop.output_caption.text()

    # Every change is saved with the project and restored when it is opened again.
    stage = workshop.widgets["stage"]
    stage.setCurrentIndex(stage.findData("photos"))
    texel = workshop.widgets["texel_cm"]
    texel.setCurrentIndex(texel.findData(2.0))
    workshop.widgets["wall_color"].set_value("#9a5444")
    openings = workshop.widgets["openings"]
    openings.setCurrentIndex(openings.findData("photos"))
    depth = workshop.widgets["opening_depth_m"]
    depth.setCurrentIndex(depth.findData(0.3))
    balconies = workshop.widgets["balconies"]
    balconies.setCurrentIndex(balconies.findData("ai"))
    projection = workshop.widgets["balcony_depth_m"]
    projection.setCurrentIndex(projection.findData(1.6))
    workshop.emit_settings()
    saved = Project.open(project.path).settings()["generation"]
    assert saved["stage"] == "photos" and saved["texel_cm"] == 2.0 and saved["wall_color"] == "#9a5444"
    assert saved["openings"] == "photos" and saved["opening_depth_m"] == 0.3
    assert saved["balconies"] == "ai" and saved["balcony_depth_m"] == 1.6
    workshop.generate_button.click()
    [job] = project.jobs()
    payload = json.loads(job["payload"])
    assert job["building_id"] == names["House 0"] and payload["stage"] == "photos"
    assert payload["options"]["photo_facades"] and payload["options"]["texel_cm"] == 2.0

    # Auto generate waits for the running building, then queues the next one with the same settings.
    workshop.auto.click()
    assert Project.open(project.path).settings()["workshop"]["auto_generate"] is True
    assert len(project.jobs()) == 1
    with project.connect() as connection:
        connection.execute("UPDATE jobs SET state = 'succeeded'")
    window.refresh()
    jobs = project.jobs()
    assert len(jobs) == 2 and jobs[0]["building_id"] == names["House 1"]
    assert json.loads(jobs[0]["payload"])["options"]["wall_color"] == "#9a5444"
    assert window.selected == {names["House 1"]}
    with project.connect() as connection:
        connection.execute("UPDATE jobs SET state = 'succeeded'")
    window.refresh()
    assert project.jobs()[0]["building_id"] == names["House 2"]
    with project.connect() as connection:
        connection.execute("UPDATE jobs SET state = 'succeeded'")
    window.refresh()
    # Nothing is left: auto generate turns itself off and the setting is saved.
    assert len(project.jobs()) == 3 and not workshop.auto.isChecked()
    assert Project.open(project.path).settings()["workshop"]["auto_generate"] is False
    window.close()

    reopened = MainWindow(project.path)
    assert reopened.workshop.values()["texel_cm"] == 2.0
    assert reopened.workshop.values()["wall_color"] == "#9a5444"
    assert reopened.workshop.values()["stage"] == "photos"
    assert reopened.workshop.values()["openings"] == "photos" and reopened.workshop.values()["opening_depth_m"] == 0.3
    assert reopened.workshop.values()["balconies"] == "ai" and reopened.workshop.values()["balcony_depth_m"] == 1.6
    reopened.close()


def test_project_files_tab_lists_imported_assets(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QTreeWidget
    from terrablender.project_files import collect

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    project = Project.create(tmp_path / "files")
    source = tmp_path / "blocks.geojson"
    source.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": f"b{i}", "properties": {"name": f"Block {i}", "height": 9},
         "geometry": {"type": "Polygon", "coordinates": [[
             [11 + i * 0.001, 48], [11.0005 + i * 0.001, 48], [11.0005 + i * 0.001, 48.0004],
             [11 + i * 0.001, 48.0004], [11 + i * 0.001, 48]]]}} for i in range(2)]}), encoding="utf-8")
    import_buildings(project, source)
    (project.path / "cache" / "basemap" / "osm").mkdir(parents=True)
    (project.path / "cache" / "basemap" / "osm" / "tile.png").write_bytes(b"x" * 10)

    groups = {group["name"]: group for group in collect(project)}
    assert groups["Building data"]["detail"] == "1 file · 2 buildings"
    geojson = groups["Building data"]["children"][0]
    assert geojson["name"] == "GeoJSON" and geojson["children"][0]["name"] == "blocks.geojson"
    assert geojson["children"][0]["size"] == source.stat().st_size
    assert groups["Caches"]["children"][0]["detail"] == "1 file"

    window = MainWindow(project.path)
    window.show()
    assert window.tabifiedDockWidgets(window.buildings_dock) == [window.files_dock]
    window.files_dock.raise_()
    tree = window.files_panel.findChild(QTreeWidget, "projectFiles")
    wait_for(lambda: tree.topLevelItemCount() >= 2 and not window.files_panel.loading)
    names = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]
    assert names[0] == "Building data" and "Caches" in names
    window.files_panel.filter.setText("blocks")
    visible = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount()) if not tree.topLevelItem(i).isHidden()]
    assert visible == ["Building data"]
    wait_for(lambda: len(window.buildings) == 2)
    identity = next(iter(window.buildings))
    window.files_panel.building_requested.emit(identity)
    assert window.selected == {identity}
    window.close()
    app.processEvents()
