"""The generated ground: recognition, materials, street geometry, layers, setup."""

import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import shapely
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_bounds

from terrablender import first_start, ground, ground_layers, ground_materials, ground_mesh, models, street_ground
from terrablender.facades import Camera as StreetCamera
from terrablender.geo import WGS84
from terrablender.ground import INDEX, Frame, Plan
from terrablender.ground_layouts import FORMATS, MATERIALS, layout
from tests.test_world import ELEMENTS, REGION, element, needs_blender, run, world

assert world        # the fixture

EXTRA = [element("node", 20, {"highway": "crossing", "crossing": "zebra"}, (16.4012, 48.2009)),
         element("way", 21, {"highway": "footway", "width": "2", "surface": "paving_stones"}, [(16.4018, 48.2004), (16.4018, 48.2015)]),
         element("way", 22, {"railway": "rail"}, [(16.4001, 48.2004), (16.4026, 48.2004)]),
         element("way", 23, {"natural": "sand"}, [(16.4020, 48.2013), (16.4024, 48.2013), (16.4024, 48.2015), (16.4020, 48.2015), (16.4020, 48.2013)])]


def edge_step(image):
    """Mean difference across the wrapped borders relative to that between neighbouring pixels inside."""
    image = image.reshape(*image.shape[:2], -1).astype(float)
    across = max(np.abs(image[0] - image[-1]).mean(), np.abs(image[:, 0] - image[:, -1]).mean())
    inside = max(np.abs(np.diff(image, axis=0)).mean(), np.abs(np.diff(image, axis=1)).mean())
    return across / max(inside, 1e-6)


def test_every_material_can_be_computed_and_tiles():
    for key in MATERIALS:
        maps = layout(key, 256)
        assert maps["albedo"].shape == (256, 256, 3) and maps["height"].shape == maps["roughness"].shape == (256, 256)
        assert edge_step(maps["albedo"]) < 3.5 and edge_step(maps["height"]) < 3.5, key
        assert all(np.isfinite(value).all() for value in maps.values())
    # The paving patterns really have the size they stand for.
    counts = {}
    for form in FORMATS:
        joints = layout("paving", 480, 0, form)["height"][20] < 0.35
        counts[form] = int((np.diff(joints.astype(int)) == 1).sum())
    assert counts["blocks"] > counts["slabs"] > counts["plates"]


def test_pictures_become_seamless_materials():
    rng = np.random.default_rng(1)
    smooth = ground_materials.blur(rng.random((256, 256, 3)).astype(np.float32), 3)
    margin = 16
    tile = np.pad(smooth, ((margin, margin), (margin, margin), (0, 0)), mode="wrap")
    # An image model keeps the layout but never repeats a margin exactly.
    painted = np.clip(tile + ground_materials.blur(rng.random(tile.shape).astype(np.float32), 2) * 0.1, 0, 1)
    result = ground_materials.seamless(painted, margin)
    assert result.shape == (256, 256, 3)
    assert edge_step(result) < 2 < edge_step(painted[margin:-margin, margin:-margin]) * 4
    # The colour is exactly the wanted one, and spots that would betray the repetition are weaker.
    spotted = result.copy()
    spotted[60:90, 60:90] *= 0.4
    target = np.array([0.2, 0.19, 0.17], np.float32)
    final = ground_materials.linear(ground_materials.finish_color(spotted, target, False))
    assert np.allclose(final.mean(axis=(0, 1)), target, atol=0.01)
    before, after = (image[65:85, 65:85].mean() / image.mean() for image in (ground_materials.linear(spotted), final))
    assert after > before * 1.5


def test_heights_follow_from_normals():
    size = 128
    x = np.arange(size) / size * 2 * np.pi
    height = np.sin(12 * x)[None] * np.sin(9 * x)[:, None]
    slope_y, slope_x = np.gradient(np.pad(height, 1, mode="wrap"))
    normal = np.dstack([-slope_x[1:-1, 1:-1], slope_y[1:-1, 1:-1], np.ones((size, size))])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    found = ground_materials.height_from_normals(normal.astype(np.float32))
    assert np.corrcoef(found.ravel(), height.ravel())[0, 1] > 0.98


def street_plan():
    road = shapely.LineString([(-60, 3), (70, 9)]).buffer(4)
    side = shapely.LineString([(10, 5), (14, 60)]).buffer(2)
    everything = shapely.union_all([road, side])
    return Plan(roads=everything, kerbed=road, covered=shapely.box(-30, 12, -10, 25), walks=[np.array([[-40.0, -30], [-38, 40]])],
                crossings=[{"x": 40.0, "y": 7.6, "tags": {"crossing": "zebra"}}], tracks=[(np.array([[-60.0, -20], [70, -24]]), False, 1.435)])


def chunk(west, east, streets, step=1.0):
    xs, ys = np.arange(west, east + step / 2, step), np.arange(50, -50 - step / 2, -step)
    xx, yy = np.meshgrid(xs, ys)
    heights = (100 + 0.03 * xx + 0.02 * yy + 0.3 * np.sin(xx / 9)).astype(np.float32)
    normals = np.tile(np.array([0, 0, 1], np.float32), (*heights.shape, 1))
    builder = ground_mesh.Builder()
    surface = ground_mesh.Surface(xs, ys, heights, normals)
    lowered = ground_mesh.ground_faces(builder, xs, ys, surface, streets)
    return builder.arrays(), heights, lowered, (xs, ys)


def test_kerbs_cut_a_closed_terrain():
    streets = ground_mesh.Streets.of(street_plan())
    left, heights, lowered, (xs, ys) = chunk(-50, 0, streets)
    right, *_ = chunk(0, 50, streets)
    # The carriageway lies one kerb lower, the rest of the terrain stays.
    drop = heights - lowered
    centre = np.argmin(np.abs(ys - 4)), np.argmin(np.abs(xs + 20))
    assert drop[centre] == pytest.approx(ground_mesh.KERB_M, abs=1e-4) and drop[-1].max() == 0
    # Every inner edge belongs to two faces, so there are no gaps, also along the kerb.
    edges = Counter()
    points = np.round(left["vertices"] * 500).astype(int)
    for faces in (left["faces"], left["triangles"]):
        for i in range(faces.shape[1]):
            for a, b in zip(points[faces[:, i]], points[faces[:, (i + 1) % faces.shape[1]]]):
                if tuple(a) != tuple(b):
                    edges[tuple(sorted((tuple(a), tuple(b))))] += 1
    limits = [(0, -50 * 500), (0, 0), (1, -50 * 500), (1, 50 * 500)]
    open_edges = [edge for edge, count in edges.items()
                  if count == 1 and not any(abs(edge[0][i] - v) < 2 and abs(edge[1][i] - v) < 2 for i, v in limits)]
    assert sum(np.linalg.norm(np.subtract(*edge)) / 500 for edge in open_edges) < 0.05
    # Neighbouring chunks share their border exactly.
    borders = [{tuple(p) for p in np.round(part["vertices"][np.abs(part["vertices"][:, 0]) < 1e-5] * 500).astype(int)} for part in (left, right)]
    assert borders[0] == borders[1] and len(borders[0]) > 101
    kerb = left["parts"] == ground_mesh.PART["kerb"]
    assert kerb.any() and len(left["parts"]) == len(left["faces"]) + len(left["triangles"])
    # All faces look up or, at the kerb, sideways.
    corners = left["vertices"][left["triangles"]]
    assert np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2].min() > -1e-6


def test_levelled_roads_do_not_tear_the_ground():
    from terrablender.game_terrain import Lattice

    lattice = Lattice((0, 0, 100, 100), {"dx": 1.0, "dy": 1.0, "columns": 1, "rows": 1, "cells_x": 100, "cells_y": 100})
    xs = np.arange(101)
    lattice.heights = np.tile(100 + 0.06 * xs, (101, 1)).astype(np.float32)           # a slope across two parallel ways
    roads = [{"xy": np.array([[30.0, 0], [30, 100]]), "width": 8.0}, {"xy": np.array([[38.0, 0], [38, 100]]), "width": 2.0}]
    assert lattice.level_roads(roads) == 2
    row = lattice.heights[50]
    assert np.ptp(row[27:34]) < 0.12 and row[30] == pytest.approx(101.8, abs=0.06)     # flat across the road
    assert np.abs(np.diff(row)).max() < 0.25 and row[60] == pytest.approx(103.6)        # no steps beside it


def test_kerbs_are_lowered_where_people_and_side_roads_cross():
    streets = ground_mesh.Streets.of(street_plan())
    boundary = streets.road.boundary
    walk = shapely.get_point(shapely.shortest_line(boundary, shapely.Point(-38.5, 8)), 0)
    side = shapely.get_point(shapely.shortest_line(boundary, shapely.Point(10.5, 10)), 0)
    normal = shapely.get_point(shapely.shortest_line(boundary, shapely.Point(-20, 9)), 0)
    drops = [float(streets.drop(np.array([p.x]), np.array([p.y]), np.array([False]))[0]) for p in (walk, side, normal)]
    assert drops[0] == pytest.approx(ground_mesh.KERB_M - ground_mesh.LIP_M, abs=0.01)
    assert drops[1] == pytest.approx(ground_mesh.KERB_M, abs=0.01) and drops[2] == 0


def test_tracks_and_markings_come_from_the_map():
    plan = street_plan()
    tracks = ground_mesh.Tracks(plan)
    assert len(tracks.sleepers) == pytest.approx(130 / 0.62, abs=3)
    builder = ground_mesh.Builder()
    tracks.build(builder, (-60, -50, 70, 50), lambda x, y: np.full(np.shape(x), 100.0))
    arrays = builder.arrays()
    rails = arrays["vertices"][np.unique(arrays["faces"][arrays["parts"] == ground_mesh.PART["rail"]])]
    assert rails[:, 2].max() == pytest.approx(100 + ground_mesh.RAIL_TOP, abs=1e-3)
    line = {"category": "road", "tags": {"highway": "tertiary", "lanes": "2"}, "xy": np.array([[-60.0, 3], [70, 9]]), "width": 8.0,
            "assumed_width": False, "id": "way/1"}
    streets = ground_mesh.Streets.of(plan)
    shapes = ground_mesh.marking_shapes(SimpleNamespace(lines=[line]), plan, streets)
    bars = [shape for shape in shapes if shape.area == pytest.approx(1.5, abs=0.01)]
    assert 6 <= len(bars) <= 8 and len(shapes) > len(bars)
    plan.crossings[0]["tags"] = {"crossing": "unmarked"}
    line["tags"] = {"highway": "residential"}
    assert ground_mesh.marking_shapes(SimpleNamespace(lines=[line]), plan, streets) == []


def small_ground():
    frame = Frame.over((0, 0, 40, 40), 0.2)
    labels = np.full(frame.shape, INDEX["paving"], np.uint8)
    labels[:, 100:] = INDEX["grass"]
    labels[150:152, 10:12] = INDEX["sand"]
    tint_frame = Frame.over((0, 0, 40, 40), 0.5)
    tint = np.ones((*tint_frame.shape, 3), np.float32)
    tint[:, :20] *= 0.8
    return ground.Ground(frame, labels, np.zeros_like(labels), tint_frame, tint, Plan(covered=shapely.Polygon()), {}, {})


def test_layers_describe_a_chunk_and_bake():
    result = small_ground()
    layers = ground_layers.chunk_layers(result, (0, 0, 20, 40))
    assert layers["keys"][0] == "paving" and layers["weights"].shape == (400, 200, len(layers["keys"]))
    assert np.abs(layers["weights"].sum(axis=2).astype(int) - 255).max() <= len(layers["keys"])
    # Both sides of a chunk border see the same mixture.
    north, south = (ground_layers.chunk_layers(result, bounds) for bounds in ((0, 20, 40, 40), (0, 0, 40, 20)))
    a = north["weights"][-1, :, north["keys"].index("paving")].astype(int)
    b = south["weights"][0, :, south["keys"].index("paving")].astype(int)
    assert np.abs(a - b).max() < 12
    maps = {key: layout(key, 128) for key in ("paving", "grass", "sand")}
    picture = ground_layers.bake(ground_layers.chunk_layers(result, (0, 0, 40, 40)), maps, (0, 0, 40, 40), 128)
    left, right = picture[20:100, 34:60, :3].mean(axis=(0, 1)), picture[20:100, 70:120, :3].mean(axis=(0, 1))
    assert right[1] > right[2] * 1.3 and abs(left[1] - left[2]) < 25           # green lawn, grey paving
    assert picture[20:100, 4:24, :3].mean() < left.mean() * 0.95               # darker where the photo is darker
    # More materials than a chunk can hold are replaced by similar ones.
    many = np.repeat(np.arange(len(ground.KEYS), dtype=np.uint8), 100).reshape(-1, 10)
    keys, labels = ground_layers.chosen_layers(many)
    assert len(keys) == ground_layers.MAX_LAYERS and set(np.unique(labels)) <= {INDEX[key] for key in keys}


def test_street_photos_show_the_ground_from_above():
    camera = StreetCamera(5.0, 3.0, 102.0, 0.7, projection="equirectangular", width=2048, height=1024)
    v, u = np.mgrid[0:1024, 0:2048]
    azimuth, elevation = (u + 0.5) / 2048 * 2 * np.pi - np.pi + 0.7, np.pi / 2 - (v + 0.5) / 1024 * np.pi
    distance = 2.0 / np.maximum(np.tan(-elevation), 1e-3)
    x, y = 5 + np.sin(azimuth) * distance, 3 + np.cos(azimuth) * distance
    # Ground tiles of one metre, black and white.
    board = np.where((np.floor(x) + np.floor(y)) % 2 == 0, 255, 0).astype(np.uint8)
    picture = np.dstack([board] * 3)
    square = street_ground.patch(picture, camera, 100.0, 5.5, 6.5, 0.0)
    steps = (np.arange(street_ground.PATCH_PX) + 0.5) / street_ground.PATCH_PX * street_ground.PATCH_M - street_ground.PATCH_M / 2
    expected = (np.floor(5.5 + steps[None]) + np.floor(6.5 - steps[:, None])) % 2 == 0
    assert ((square[..., 0] > 127) == expected).mean() > 0.95


def test_votes_need_agreement():
    def seen(place, surface, share=0.9, number=4):
        return [{"place": place, "surface": surface, "share": share, "sharp": 20, "file": f"{surface}{i}.jpg"} for i in range(number)]
    result = street_ground.summarise(seen("way/1", "sett") + seen("way/1", "asphalt", number=1) + seen("way/2", "sett") + seen("way/2", "asphalt")
                                     + seen("way/3", "-") + seen("way/4", "grass"))
    assert result["votes"] == {"way/1": "sett"} and len(result["patches"]["sett"]) == 6


def add_orthophoto(project, tmp_path, monkeypatch):
    """A 20 cm picture: grey ground, a green field in the north-west and a sandy patch."""
    crs = project.settings()["crs"]
    west, south, east, north = Transformer.from_crs(WGS84, crs, always_xy=True).transform_bounds(*REGION)
    rng = np.random.default_rng(2)
    image = np.full((1000, 1000, 3), (150, 148, 142), np.uint8)
    image[80:480, 80:480] = (92, 122, 62)
    image[700:800, 700:850] = (205, 184, 140)
    image = np.clip(image + rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)
    path = tmp_path / "photo.tif"
    with rasterio.open(path, "w", driver="GTiff", width=1000, height=1000, count=3, dtype="uint8", crs=crs,
                       transform=from_bounds(west, south, east, north, 1000, 1000)) as target:
        target.write(np.moveaxis(image, -1, 0))
    project.enqueue("import_raster", {"path": str(path), "kind": "orthoimage"})
    run(project)


@needs_blender
def test_ground_is_generated_from_all_sources(world, tmp_path, monkeypatch):
    from terrablender.gl_view import MeshRenderer
    from terrablender.terrain import read_grid
    from terrablender.viewport import STATUS_COLORS, load_terrain_meshes
    from tests.test_world import Response

    project = world
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: Response(json.dumps({"elements": ELEMENTS + EXTRA}).encode()))
    project.enqueue("fetch_map", {"bounds": REGION, "refresh": True})
    run(project)
    add_orthophoto(project, tmp_path, monkeypatch)
    options = {"spacing": 2.0, "chunk": 128, "material_px": 1024, "texture_px": 512}
    project.enqueue("generate_terrain", {"options": options})
    run(project)
    record = project.state("game_terrain")
    report = record["report"]
    shares = report["ground"]["materials"]
    assert shares["grass"] + shares.get("meadow", 0) > 0.12 and shares["asphalt"] > 0.03 and "ballast" in shares
    assert sum(report["ground"]["evidence"].values()) == pytest.approx(1, abs=0.01)
    assert report["markings"] >= 5 and report["kerb_m"] == ground_mesh.KERB_M
    # Without the models the result says so.
    assert any("colours only" in note for note in report["notes"]) and any("instead of AI" in note for note in report["notes"])
    folder = project.file(record["path"])
    assert (folder / "ground.png").is_file()
    grid = read_grid(folder)
    tile = grid["tiles"][0]
    with Image.open(folder / tile["layers"]["masks"][0]) as mask:
        assert mask.mode == "RGBA"
    # The output view draws the layers with the original materials.
    meshes = load_terrain_meshes(folder, grid)
    assert all(mesh.layers for mesh in meshes) and meshes[0].materials is meshes[-1].materials
    x, y = (meshes[0].vertices[:, i].mean() for i in (0, 1))

    class Camera:
        distance = 100

        def basis(self):
            return np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    camera = Camera()
    camera.x, camera.y, camera.z = float(x), float(y), float(meshes[0].vertices[:, 2].max()) + 60
    picture = MeshRenderer().render(meshes, camera, 320, 200, {}, set(), STATUS_COLORS)
    pixels = np.frombuffer(picture.constBits(), np.uint8).reshape(200, 320, 4)[..., :3].astype(int)
    assert pixels.std() > 5 and (pixels[..., 1] - pixels[..., 2] > 20).any()
    # Generating again uses the finished materials; changing one creates only that one.
    before = {key: item["path"] for key, item in ground_materials.materials(project).items()}
    monkeypatch.setattr(ground_materials, "ready", lambda: (False, "no models"))
    ground_materials_settings = {"grass": {"seed": 3}}
    project.mutate_settings(lambda data: data.__setitem__("ground_materials", ground_materials_settings))
    project.enqueue("generate_terrain", {"options": options})
    run(project)
    after = {key: item["path"] for key, item in ground_materials.materials(project).items()}
    assert {key for key in before if before[key] != after[key]} == {"grass"}
    assert (project.file(before["grass"]) / "material.json").is_file()       # the earlier version is still there


def test_painted_pictures_survive_an_interruption(tmp_path, monkeypatch):
    from terrablender.project import Project

    project = Project.create(tmp_path / "p")
    calls = []

    def paint(jobs, size, device, check_cancel, progress, cache):
        calls.append([job["key"] for job in jobs])
        for job in jobs:
            job["image"] = np.clip(job["maps"]["albedo"] * 0.9, 0, 1)

    def relief(jobs, *rest):
        for job in jobs:
            job["normal"] = np.dstack([np.zeros((256, 256, 2), np.float32), np.ones((256, 256), np.float32)])
    monkeypatch.setattr(ground_materials, "paint", paint)
    monkeypatch.setattr(ground_materials, "read_relief", relief)
    monkeypatch.setattr(ground_materials, "ready", lambda: (True, ""))
    monkeypatch.setattr("terrablender.segmentation.resolve_device", lambda *_: "cpu")
    options = {"material_px": 256, "engine": "ai"}
    records = ground_materials.create(project, {"paving": {"form": "blocks"}, "asphalt": {"color": [0.1, 0.1, 0.12]}}, options, lambda: None, lambda text: None)
    assert calls == [["paving", "asphalt"]] and records["paving"]["origin"] == "ai" and "20 cm" in records["paving"]["prompt"]
    assert set(ground_materials.materials(project)) == {"paving", "asphalt"}
    assert not ground_materials.outdated(project, records["paving"], options, "blocks")
    assert ground_materials.outdated(project, records["paving"], options, "slabs")
    assert ground_materials.outdated(project, records["asphalt"], {**options, "material_px": 512})
    # Own files replace a material and are read once.
    Image.fromarray(np.full((300, 300, 3), (90, 90, 200), np.uint8)).save(tmp_path / "blue_color.png")
    own = {"asphalt": {"files": {"color": str(tmp_path / "blue_color.png")}}}
    project.mutate_settings(lambda data: data.__setitem__("ground_materials", own))
    for _ in range(2):
        ground_materials.adopt_own_files(project, ["asphalt", "paving"], lambda text: None)
        path = ground_materials.materials(project)["asphalt"]["path"]
    record = ground_materials.materials(project)["asphalt"]
    assert record["origin"] == "own files" and record["path"] == path and record["color"][2] > record["color"][0]
    assert not ground_materials.outdated(project, record, options)
    project.mutate_settings(lambda data: data.__setitem__("ground_materials", {}))
    assert ground_materials.outdated(project, record, options)


def test_pictures_that_do_not_join_are_not_used(tmp_path, monkeypatch):
    from terrablender.project import Project

    project = Project.create(tmp_path / "p")
    seeds = Counter()

    def paint(jobs, size, device, check_cancel, progress, cache):
        for job in jobs:
            if "image" in job:
                continue
            seeds[job["key"]] += 1
            job["image"] = np.clip(job["maps"]["albedo"] * 0.9, 0, 1)
            if job["key"] == "grass" or job["key"] == "gravel" and "paint_seed" not in job:
                job["image"] = np.clip(job["image"] * np.linspace(0.4, 1.4, 256)[:, None, None], 0, 1).astype(np.float32)

    def relief(jobs, *rest):
        for job in jobs:
            job["normal"] = np.dstack([np.zeros((256, 256, 2), np.float32), np.ones((256, 256), np.float32)])
    monkeypatch.setattr(ground_materials, "paint", paint)
    monkeypatch.setattr(ground_materials, "read_relief", relief)
    monkeypatch.setattr(ground_materials, "ready", lambda: (True, ""))
    monkeypatch.setattr("terrablender.segmentation.resolve_device", lambda *_: "cpu")
    options = {"material_px": 256, "engine": "ai"}
    records = ground_materials.create(project, {key: {} for key in ("paving", "grass", "gravel", "water")}, options, lambda: None, lambda text: None)
    assert {key: record["origin"] for key, record in records.items()} == {"paving": "ai", "grass": "computed", "gravel": "ai", "water": "computed"}
    assert "Lawn" in records["grass"]["note"] and not records["water"]["note"] and not records["gravel"]["note"]
    assert seeds == {"paving": 1, "grass": 2, "gravel": 2}
    # They are finished: the next terrain does not try again.
    assert not any(ground_materials.outdated(project, record, options) for record in records.values())


def test_materials_are_changed_in_the_panel(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from terrablender.material_list import MaterialDialog, MaterialList, map_role

    app = QApplication.instance() or QApplication([])
    from terrablender.project import Project

    project = Project.create(tmp_path / "p")
    records = ground_materials.create(project, {"paving": {}, "kerb": {}}, {"material_px": 256, "engine": "layout"}, lambda: None, lambda text: None)
    widget = MaterialList()
    changes = []
    widget.changed.connect(lambda key, own: changes.append((key, own)))
    widget.set_data(project.path, records, {}, {"materials": {"paving": 0.6}, "evidence": {"seen": 0.5, "mapped": 0.5, "concluded": 0}}, None)
    assert widget.list.count() == 2 and "60%" in widget.list.item(0).text() and "50% seen" in widget.text.text()
    widget.another("paving")
    dialog = MaterialDialog("paving", {})
    dialog.form.setCurrentIndex(dialog.form.findData("plates"))
    dialog.description.setText("red bricks")
    widget.apply("paving", dialog.values())
    assert changes == [("paving", {"seed": 1}), ("paving", {"description": "red bricks", "form": "plates"})]
    dialog.set_files(["/x/Bricks_Color.jpg", "/x/Bricks_NormalGL.jpg", "/x/Bricks_Roughness.jpg"])
    assert set(dialog.values()["files"]) == {"color", "normal", "roughness"} and map_role("PavingStones_Displacement") == "height"
    assert app is not None


def test_setup_chooses_pytorch_and_finishes_once(tmp_path, monkeypatch, capsys):
    assert first_start.torch_build([], None) == "cpu"
    assert [first_start.torch_build(["RTX"], cuda) for cuda in (13.1, 12.8, 12.4, 11.8)] == ["cu130", "cu128", "cu126", "cpu"]
    assert first_start.fits("2.14.1+cu130", "cu128") and not first_start.fits("2.16.0+cpu", "cu130") and not first_start.fits(None, "cpu")
    assert {"torch", "torchvision", "transformers", "diffusers", "PySide6"} <= set(first_start.requirements())
    calls, versions = [], {"torch": "2.16.0+cpu"}

    def pip(*arguments):
        calls.append(arguments)
        for name in ["torch", "torchvision"] if "--index-url" in arguments else ["terrablender", *first_start.requirements()]:
            versions[name] = "2.14.1+cu130" if name == "torch" else "1.0"
        return True
    monkeypatch.setattr(first_start, "pip", pip)
    monkeypatch.setattr(first_start, "installed", versions.get)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert first_start.install_packages(["RTX 5080, 16 GB"], 13.0)
    assert "--force-reinstall" in calls[0] and calls[0][-1].endswith("/cu130") and calls[1][-1] == "." and calls[2] == ("check",)
    assert first_start.install_packages(["RTX 5080, 16 GB"], 13.0) and len(calls) == 3         # nothing left to do
    monkeypatch.setattr(first_start, "pip", lambda *arguments: False)
    versions.pop("scipy")
    assert not first_start.install_packages(["RTX 5080, 16 GB"], 13.0)


def test_start_script_is_complete():
    root = Path(first_start.__file__).parents[2]
    data = (root / "start.bat").read_bytes()
    assert data.count(b"\n") == data.count(b"\r\n")
    lines = [line.strip() for line in data.decode("ascii").splitlines()]
    labels = [line[1:] for line in lines if line.startswith(":")]
    assert len(labels) == len(set(labels))
    used = {match.group(1) for line in lines for match in re.finditer(r"(?:goto|call) :(\w+)", line)}
    assert used <= set(labels) and set(labels) - used <= {"check_dependencies", "launch"}      # reached by falling through
    assert sum("first_start.py" in line for line in lines) == 1 and not any("pip" in line.split() for line in lines)
    assert not list((root / "scripts").glob("*.bat"))


def test_setup_downloads_all_models_and_survives_failures(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(first_start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(first_start.shutil, "disk_usage", lambda path: SimpleNamespace(free=500e9))
    tried = Counter()

    def fetch(model_id, progress=None):
        tried[model_id] += 1
        if "shap" in model_id or tried[model_id] == 1:
            raise models.Unavailable("no network")
        folder = models.shared_folder() / f"models--{model_id.replace('/', '--')}" / "snapshots" / "x"
        folder.mkdir(parents=True)
        (folder / "weights").write_text("1")
        mark = models.finished(model_id)
        mark.parent.mkdir(exist_ok=True)
        mark.write_text("")
    monkeypatch.setattr(models, "fetch", fetch)
    monkeypatch.setenv("TERRABLENDER_MODELS", str(tmp_path / "weights"))
    assert not first_start.download_models()
    text = capsys.readouterr().out
    assert "Not downloaded: Shap-E (text), Shap-E (photo)" in text and tried["openai/shap-e"] == first_start.ATTEMPTS
    tried.clear()
    first_start.download_models()
    assert set(tried) == {"openai/shap-e", "openai/shap-e-img2img"}            # finished models are not touched again
    monkeypatch.setattr(first_start.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e9))
    tried.clear()
    assert not first_start.download_models() and not tried and "TERRABLENDER_MODELS" in capsys.readouterr().out
