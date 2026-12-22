"""Map data, terrain tool, asset library, placement plans and the automatically updated Blender scene."""

import io
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from terrablender import providers
from terrablender.asset_templates import STARTER_SET, TEMPLATES, build_template, triangles_of
from terrablender.geo import WGS84
from terrablender.jobs import Worker
from terrablender.library import library_assets, update_asset
from terrablender.map_data import load_map
from terrablender.placement import plan_items
from terrablender.placement_plan import activate_plan, change_plan, compile_plan, create_plan, edit_items, plans
from terrablender.project import Project
from terrablender.terrain import elevation_at, load_grid

needs_blender = pytest.mark.skipif(not shutil.which("blender"), reason="Blender executable unavailable")
REGION = [16.4000, 48.2000, 16.4027, 48.2018]      # 200 × 200 m
GROUND = 160.0


def element(kind, identity, tags, points):
    if kind == "node":
        return {"type": "node", "id": identity, "tags": tags, "lon": points[0], "lat": points[1]}
    return {"type": "way", "id": identity, "tags": tags, "geometry": [{"lon": lon, "lat": lat} for lon, lat in points]}


ELEMENTS = [
    element("way", 1, {"highway": "residential", "width": "8", "name": "Main Street"}, [(16.4001, 48.2009), (16.4026, 48.2009)]),
    element("way", 2, {"landuse": "grass"}, [(16.4002, 48.2012), (16.4010, 48.2012), (16.4010, 48.2016), (16.4002, 48.2016),
                                             (16.4002, 48.2012)]),
    element("node", 10, {"natural": "tree", "height": "14"}, (16.4005, 48.2014)),
    element("node", 11, {"natural": "tree"}, (16.4008, 48.2014)),
    element("node", 12, {"highway": "street_lamp"}, (16.4015, 48.20097)),
    element("node", 13, {"amenity": "bench", "direction": "90"}, (16.4020, 48.2012)),
]


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def run(project):
    assert Worker(project).run_pending()
    failed = [(job["kind"], job["error"]) for job in project.jobs() if job["state"] == "failed"]
    assert not failed


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A project with an area, a sloping elevation model and downloaded map data."""
    project = Project.create(tmp_path / "world")
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda request, timeout: Response(json.dumps({"elements": ELEMENTS}).encode()))
    monkeypatch.setattr(providers, "OSM_PAUSE_S", 0)
    project.set_region(REGION)
    project.enqueue("fetch_map", {"bounds": REGION})
    run(project)
    crs = project.settings()["crs"]
    west, south, east, north = Transformer.from_crs(WGS84, crs, always_xy=True).transform_bounds(*REGION)
    path = tmp_path / "dem.tif"
    rows, columns = np.mgrid[0:300, 0:300]
    with rasterio.open(path, "w", driver="GTiff", width=300, height=300, count=1, dtype="float32", crs=crs,
                       transform=from_origin(west - 40, north + 40, 1, 1)) as target:
        target.write((GROUND + 0.05 * columns).astype(np.float32), 1)
    project.enqueue("import_raster", {"path": str(path), "kind": "elevation"})
    run(project)
    return project


def add_asset(project, template, name=None, **parameters):
    project.enqueue("library_asset", {"mode": "template", "template": template, "parameters": parameters, "colors": {},
                                      "name": name or TEMPLATES[template].label, "category": TEMPLATES[template].category})


def scene_facts(project):
    """What output/city.blend really contains, read with Blender."""
    script = (
        "import bpy, json; s = bpy.context.scene; bpy.context.view_layer.update(); out = {'scale': s['terrablender_scale'], "
        "'parts': sorted(c.get('terrablender_part') or c.name for c in s.collection.children), 'placed': {}, 'terrain': None}\n"
        "for o in s.objects:\n"
        "    if o.get('terrablender_placement'): out['placed'][o['terrablender_placement']] = [list(o.matrix_world.translation), "
        "o.matrix_world.to_scale()[0], o.data.name]\n"
        "z = [(o.matrix_world @ v.co).z for c in s.collection.children if c.get('terrablender_part') == 'terrain' "
        "for o in c.all_objects if o.type == 'MESH' for v in o.data.vertices]\n"
        "out['terrain'] = [min(z), max(z)] if z else None\n"
        "print('FACTS' + json.dumps(out))")
    result = subprocess.run(["blender", "--background", str(project.path / "output/city.blend"), "--python-exit-code", "1",
                             "--python-expr", script], capture_output=True, text=True, timeout=60,
                            env={**os.environ, "BLENDER_USER_RESOURCES": str(project.path / "cache/blender-user")})
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(next(line for line in result.stdout.splitlines() if line.startswith("FACTS"))[5:])


def test_map_data_is_a_source_layer(world):
    from terrablender.viewport import SceneLoader

    data = load_map(world)
    assert sorted(item["category"] for item in data.points) == ["bench", "street_lamp", "tree", "tree"]
    [road] = [line for line in data.lines if line["category"] == "road"]
    assert road["width"] == 8
    snapshot = SceneLoader().read(world)
    layers = {getattr(mesh, "layer", None) for mesh in snapshot.source}
    assert {"map_roads", "map_areas", "map_objects"} <= layers
    # Raw inputs never appear as results.
    assert snapshot.output == []


def test_every_template_is_a_closed_outward_solid():
    assert len(STARTER_SET) >= 20 and {entry[1] for entry in STARTER_SET} <= set(TEMPLATES)
    for name, template, parameters, colors in STARTER_SET:
        triangles, shades = triangles_of(*build_template(template, parameters, colors)[:2])
        assert len(triangles) == len(shades) > 10, name
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0, f"{name} is inside out"
        assert triangles[..., 2].min() == pytest.approx(0, abs=0.06), f"{name} does not stand on the ground"


@needs_blender
def test_generated_world_follows_every_change(world):
    from terrablender.viewport import SceneLoader

    project = world
    project.enqueue("generate_terrain", {"options": {"spacing": 2.0, "smoothing": "none", "chunk": 128, "roads": False}})
    run(project)
    record = project.state("game_terrain")
    assert record["report"]["chunks"] == 4
    ground = load_grid(project)
    game = project.file(record["path"])
    assert (game / "heightmap.png").is_file()
    facts = scene_facts(project)
    assert facts["parts"] == ["terrain"] and not facts["placed"]

    # A plan can exist before the assets; adding them later fills the output without compiling again.
    plan = create_plan(project, "Map", {"photos": False, "orthophoto": False, "estimate_cars": False, "estimate_lamps": False,
                                        "estimate_forest": False})
    activate_plan(project, plan)
    project.enqueue("update_plan", {"plan": plan})
    run(project)
    assert len(plan_items(project, plan)) == 4
    assert project.state("placement")["missing"] == {"tree": 2, "street_lamp": 1, "bench": 1}
    add_asset(project, next(key for key, item in TEMPLATES.items() if item.category == "tree"))
    add_asset(project, next(key for key, item in TEMPLATES.items() if item.category == "bench"))
    run(project)
    facts = scene_facts(project)
    assert len(facts["placed"]) == 3 and project.state("placement")["missing"] == {"street_lamp": 1}
    origin_z = {key: value[0][2] for key, value in facts["placed"].items()}
    for item in plan_items(project, plan):
        if item["category"] == "street_lamp":
            continue
        position, size, _ = facts["placed"][item["id"]]
        assert position[:2] == pytest.approx([item["x"], item["y"]], abs=0.01)
        assert origin_z[item["id"]] == pytest.approx(elevation_at(item["x"], item["y"], ground), abs=0.15)
    # The preview shows the same objects at the same places.
    from terrablender.placement import load_instances
    assert sum(len(mesh.identities) for mesh in load_instances(project, project.state("placement"))) == 3
    assert any(mesh.kind == "instances" for mesh in SceneLoader().read(project).output)

    # Copies share their mesh, so thousands of objects stay small.
    trees = [facts["placed"][item["id"]][2] for item in plan_items(project, plan) if item["category"] == "tree"]
    assert len(trees) == 2 and len(set(trees)) == 1

    # The game scale changes the Blender scene, not the project's coordinates; going back restores it exactly.
    height = facts["terrain"][1] - facts["terrain"][0]
    for scale in (4.0, 1.0):
        project.mutate_settings(lambda data: data.__setitem__("game_scale", scale))
        project.request_sync()
        run(project)
        scaled = scene_facts(project)
        assert scaled["scale"] == scale
        assert scaled["terrain"][1] - scaled["terrain"][0] == pytest.approx(height / scale, rel=1e-3)
        for key, (position, size, _) in facts["placed"].items():
            assert scaled["placed"][key][0] == pytest.approx([value / scale for value in position], abs=0.01)
            assert scaled["placed"][key][1] == pytest.approx(size / scale, rel=1e-3)

    # Removing one object survives a new compilation.
    tree = next(item for item in plan_items(project, plan) if item["category"] == "tree")
    edit_items(project, plan, [tree["id"]], removed=1)
    project.enqueue("update_plan", {"plan": plan})
    run(project)
    assert set(scene_facts(project)["placed"]) == set(facts["placed"]) - {tree["id"]}

    # Removing the asset removes its copies; the terrain part stays as it was.
    for asset in library_assets(project):
        update_asset(project, asset["id"], removed=1)
    project.request_sync()
    run(project)
    facts = scene_facts(project)
    assert facts["parts"] == ["terrain"] and not facts["placed"]


@needs_blender
def test_assets_before_the_first_result_do_not_fail(tmp_path):
    project = Project.create(tmp_path / "empty")
    add_asset(project, "car")
    run(project)
    [asset] = library_assets(project)
    directory = project.file(asset["path"])
    assert {"asset.blend", "asset.glb", "preview.npz", "asset.json"} <= {path.name for path in directory.iterdir()}
    assert not (project.path / "output/city.blend").exists()
    # Changing an asset keeps its identity and its earlier version.
    project.enqueue("library_asset", {"mode": "template", "template": "car", "parameters": {}, "colors": {},
                                      "name": "Taxi", "category": "car", "asset_id": asset["id"]})
    run(project)
    [changed] = library_assets(project)
    assert changed["id"] == asset["id"] and changed["name"] == "Taxi" and changed["version"] != asset["version"]
    assert directory.is_dir()
    # A model exported by another program can be imported at a chosen height.
    project.enqueue("library_asset", {"mode": "file", "path": str(directory / "asset.glb"), "name": "Imported", "category": "other",
                                      "height": 3.0, "turn": 0.0, "licence": "CC0 1.0"})
    run(project)
    imported = next(item for item in library_assets(project) if item["name"] == "Imported")
    width, depth, height = imported["settings"]["model"]["size_m"]
    assert height == pytest.approx(3.0, abs=0.01)
    project.enqueue("library_asset", {"mode": "adjust", "asset_id": imported["id"], "height": 1.5, "turn": math.pi / 2})
    run(project)
    adjusted = next(item for item in library_assets(project) if item["id"] == imported["id"])
    assert adjusted["settings"]["model"]["size_m"] == pytest.approx([depth / 2, width / 2, 1.5], abs=0.02)
    assert adjusted["settings"]["licence"] == "CC0 1.0" and adjusted["name"] == "Imported"


def test_plans_keep_identities_and_edits(world):
    options = {"photos": False, "orthophoto": False, "estimate_cars": False, "estimate_lamps": False, "estimate_forest": False}
    plan = create_plan(world, "First", options)
    compile_plan(world, plan, "job", lambda: None, lambda text: None)
    before = {item["id"]: item for item in plan_items(world, plan)}
    assert {item["source"] for item in before.values()} == {"openstreetmap"} and not any(item["estimate"] for item in before.values())
    bench = next(item for item in before.values() if item["category"] == "bench")
    assert bench["heading"] == pytest.approx(math.pi / 2)
    edit_items(world, plan, [bench["id"]], turn=0.5)
    compile_plan(world, plan, "job", lambda: None, lambda text: None)
    after = {item["id"]: item for item in plan_items(world, plan)}
    assert set(after) == set(before) and after[bench["id"]]["turn"] == 0.5
    change_plan(world, plan, options={**options, "categories": ["tree"]})
    compile_plan(world, plan, "job", lambda: None, lambda text: None)
    assert {item["category"] for item in plan_items(world, plan)} == {"tree"}
    other = create_plan(world, "Second", options)
    assert {entry["id"] for entry in plans(world)} == {plan, other}


def test_bridges_are_imported_as_structures(tmp_path):
    def surfaces(x0, y0, z0, x1, y1, z1):
        low = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
        high = [(x, y, z1) for x, y, _ in low]
        rings = [low[::-1], high] + [[low[i], low[(i + 1) % 4], high[(i + 1) % 4], high[i]] for i in range(4)]
        members = "".join("<gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing><gml:posList>"
                          + " ".join(str(value) for point in ring + ring[:1] for value in point)
                          + "</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>" for ring in rings)
        return f"<gml:MultiSurface>{members}</gml:MultiSurface>"

    path = tmp_path / "bridge.gml"
    path.write_text(f"""<CityModel xmlns="http://www.opengis.net/citygml/2.0" xmlns:gml="http://www.opengis.net/gml"
        xmlns:brid="http://www.opengis.net/citygml/bridge/2.0"><gml:boundedBy><gml:Envelope srsName="EPSG:31256"/></gml:boundedBy>
        <cityObjectMember><brid:Bridge gml:id="B1"><brid:lod2MultiSurface>{surfaces(4000, 341000, 5, 4040, 341008, 6)}
        </brid:lod2MultiSurface></brid:Bridge></cityObjectMember></CityModel>""", encoding="utf-8")
    project = Project.create(tmp_path / "bridges")
    providers.import_buildings(project, path)
    [bridge] = project.buildings()
    assert providers.STRUCTURE_LABELS[providers.structure_of(bridge["properties"])] == "Bridge"
    assert bridge["surfaces"] and bridge["maxx"] - bridge["minx"] == pytest.approx(40, abs=0.5)
    from terrablender.generation import generation_options
    options = generation_options(project, project.building(bridge["id"]), "all", {"openings": "ai", "balconies": "ai"})
    assert options["openings"] == options["balconies"] == "none"


def test_flying_speed_follows_the_wheel(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    from terrablender.viewport import FLY_SPEED_RANGE, Viewport

    app = QApplication.instance() or QApplication([])
    view = Viewport(source=True)
    changed = []
    view.fly_speed_changed.connect(changed.append)

    def scroll(steps):
        view.wheelEvent(QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 120 * steps), Qt.MouseButton.NoButton,
                                    Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
    distance = view.camera.distance
    scroll(1)
    assert view.camera.distance < distance and not changed      # not flying: the wheel zooms as before
    view.flying, distance, speed = True, view.camera.distance, view.flight_speed()
    scroll(1)
    assert view.flight_speed() > speed and view.camera.distance == distance and "m/s" in view.controls_text()
    scroll(-200)
    assert view.flight_speed() == FLY_SPEED_RANGE[0]
    assert app is not None


@needs_blender
def test_tools_in_the_window(world, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from terrablender.ui import MainWindow
    from tests.test_desktop import wait_for

    app = QApplication.instance() or QApplication([])
    window = MainWindow(world.path)
    window.show()
    wait_for(lambda: window.scene is not None)
    assert "chunks" in window.terrain_panel.estimate.text()
    # Settings are saved at once and shared with the generated scene.
    window.terrain_panel.scale.setValue(2.5)
    assert world.settings()["game_scale"] == 2.5 and window.output.scale == 2.5
    window.terrain_panel.widgets["spacing"].setCurrentIndex(window.terrain_panel.widgets["spacing"].findData(2.0))
    assert world.settings()["terrain_tool"]["spacing"] == 2.0
    window.start_worker = lambda *args: None        # the jobs run below, in this process
    submitted = []
    monkeypatch.setattr(window, "enqueue", lambda kind, payload, ids=None: submitted.append((kind, payload)))
    window.terrain_panel.button.click()
    window.placement_panel.checks["photos"].setChecked(False)
    window.placement_panel.button.click()
    assert [kind for kind, _ in submitted] == ["generate_terrain", "update_plan"]
    assert submitted[0][1]["options"]["spacing"] == 2.0
    [plan] = plans(world)
    assert plan["id"] == submitted[1][1]["plan"] and plan["options"]["photos"] is False
    window.library_panel.add_starter()
    assert len(submitted) == 2 + len(STARTER_SET)
    window.close()
    assert app is not None


@needs_blender
def test_buildings_generated_before_the_elevation_are_reported(world, tmp_path):
    from terrablender.generation import off_ground

    source = tmp_path / "house.geojson"
    source.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"height": 9, "name": "House"}, "geometry": {"type": "Polygon", "coordinates": [[
            [16.4012, 48.2003], [16.4014, 48.2003], [16.4014, 48.2005], [16.4012, 48.2005], [16.4012, 48.2003]]]}}]}))
    providers.import_buildings(world, source, licence="fixture")
    [house] = world.buildings()
    terrain = world.state("terrain")
    world.set_state("terrain", None)
    world.enqueue("generate", {"stage": "geometry"}, [house["id"]])
    run(world)
    world.set_state("terrain", terrain)
    found = off_ground(world, load_grid(world))
    assert found["ids"] == [house["id"]] and found["largest"] > 100
    world.enqueue("generate", {"stage": "geometry"}, [house["id"]])
    run(world)
    assert off_ground(world, load_grid(world)) is None
