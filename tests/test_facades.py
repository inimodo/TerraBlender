import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, box

from terrablender.facades import (Camera, Obstacles, evaluate, extract_facades, facade_uvs, project_facade, vertical_tilt,
                                  refine_pose, texture_size)
from terrablender.geometry import extrusion

WIDTH, DEPTH, HEIGHT = 20.0, 12.0, 15.0


def facade_pattern(u, z):
    """Ground-truth south façade: plaster with a grid of dark windows."""
    u, z = np.broadcast_arrays(u, z)
    window = ((u % 3.0) > 0.9) & ((u % 3.0) < 2.1) & ((z % 3.0) > 0.9) & ((z % 3.0) < 2.2)
    shade = 170 + 40 * np.sin(u * 0.7)
    rgb = np.stack([shade + 30, shade + 10, shade - 20], axis=-1)
    rgb[window] = (40, 50, 60)
    return rgb


def render(camera, width=960, height=720, lower=(0.0, 0.0, 0.0), upper=(WIDTH, DEPTH, HEIGHT)):
    """Ray-trace an axis-aligned building with a textured south wall, ground and sky."""
    forward, right, up = camera.basis()
    focal = max(width, height) / 2 / math.tan(camera.fov / 2)
    xs = (np.arange(width) + 0.5 - width / 2) / focal
    ys = (height / 2 - np.arange(height) - 0.5) / focal
    rays = forward + xs[None, :, None] * right + ys[:, None, None] * up
    origin = np.array([camera.x, camera.y, camera.z])
    image = np.empty((height, width, 3))
    image[:] = (200, 215, 235)                                          # sky
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ground = (lower[2] - origin[2]) / rays[..., 2]
        image[(t_ground > 0)] = (95, 95, 90)
        # Box intersection (slab method).
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        t1, t2 = (lower - origin) / rays, (upper - origin) / rays
        near, far = np.minimum(t1, t2).max(axis=-1), np.maximum(t1, t2).min(axis=-1)
    hit = (near < far) & (near > 0)
    points = origin + rays * near[..., None]
    south = hit & (np.abs(points[..., 1] - lower[1]) < 1e-3)
    image[hit & ~south] = (120, 110, 100)
    image[south] = facade_pattern(points[south][:, 0] - lower[0], points[south][:, 2] - lower[2])
    return np.clip(image, 0, 255).astype(np.uint8)


def test_facade_extraction_orientation_and_uvs():
    footprint = box(0, 0, WIDTH, DEPTH)
    geometry = extrusion(footprint, 0.0, HEIGHT).data()
    facades = extract_facades(geometry, footprint)
    assert len(facades) == 4
    south = next(f for f in facades if f.normal @ (0, -1) > 0.99)
    assert south.length == pytest.approx(WIDTH) and south.height == pytest.approx(HEIGHT)
    assert all(not footprint.contains(Point(*(f.centre()[:2] + f.normal))) for f in facades)
    uvs = facade_uvs(geometry, facades)
    corners = np.array(uvs[south.faces[0]])
    assert corners.min() == pytest.approx(0) and corners.max() == pytest.approx(1)
    # Reversed CityGML-like winding still yields outward normals.
    flipped = {**geometry, "faces": [list(reversed(face)) for face in geometry["faces"]]}
    assert {tuple(np.round(f.normal, 3)) for f in extract_facades(flipped, footprint)} == \
           {tuple(np.round(f.normal, 3)) for f in facades}


def test_ranking_prefers_frontal_unoccluded_views():
    footprint = box(0, 0, WIDTH, DEPTH)
    facades = extract_facades(extrusion(footprint, 0.0, HEIGHT).data(), footprint)
    south = next(f for f in facades if f.normal @ (0, -1) > 0.99)
    nothing = Obstacles.build([(footprint, HEIGHT)])
    frontal = Camera(10, -25, 1.6, 0.0, fov=math.radians(70), width=4000, height=3000)
    oblique = Camera(-12, -8, 1.6, math.radians(60), fov=math.radians(70), width=4000, height=3000)
    behind = Camera(10, 30, 1.6, math.radians(180), fov=math.radians(70), width=4000, height=3000)
    assert evaluate(south, behind, nothing) is None
    a, b = evaluate(south, frontal, nothing), evaluate(south, oblique, nothing)
    assert a["score"] > b["score"] > 0 and a["incidence_deg"] < 5
    # A 4 m wall between camera and façade hides its lower part.
    wall = Obstacles.build([(footprint, HEIGHT), (box(5, -12, 15, -11), 4.0)])
    hidden = evaluate(south, frontal, wall)
    assert hidden["unoccluded"] < a["unoccluded"] and hidden["score"] < a["score"]
    panorama = Camera(10, -25, 2.2, math.radians(200), projection="equirectangular", width=5760, height=2880)
    assert evaluate(south, panorama, nothing)["coverage"] == pytest.approx(1.0)


def test_pose_refinement_and_projection_recover_the_facade():
    footprint = box(0, 0, WIDTH, DEPTH)
    geometry = extrusion(footprint, 0.0, HEIGHT).data()
    south = next(f for f in extract_facades(geometry, footprint) if f.normal @ (0, -1) > 0.99)
    truth = Camera(7.0, -22.0, 1.7, math.radians(8), pitch=math.radians(14), fov=math.radians(72),
                   width=960, height=720)
    photo = render(truth)
    reported = Camera(7.0, -22.0, 1.6, truth.heading + math.radians(4.5), pitch=math.radians(9),
                      fov=truth.fov, width=960, height=720)
    obstacles = Obstacles.build([(footprint, HEIGHT)])
    refined, report = refine_pose(reported, Image.fromarray(photo), [(footprint, 0.0, HEIGHT)], obstacles)
    assert report["accepted"]
    assert abs(math.degrees(refined.heading - truth.heading)) < 0.6
    assert abs(math.degrees(refined.pitch - truth.pitch)) < 0.8

    def error(camera):
        rgba, used = project_facade(south, [(camera, photo.astype(np.float32), 1.0)], obstacles)
        height, width = rgba.shape[:2]
        u = south.start + (np.arange(width) + 0.5) / width * south.length
        z = south.top - (np.arange(height) + 0.5) / height * south.height
        expected = facade_pattern(u[None, :], z[:, None])  # the south wall's u runs west to east, like x
        seen = rgba[..., 3] > 0
        return float(np.abs(rgba[..., :3][seen].astype(float) - expected[seen]).mean()), seen.mean(), used

    def rgba_size(facade):
        width, height = texture_size(facade)
        return width * height

    refined_error, coverage, used = error(refined)
    reported_error, _, _ = error(reported)
    assert coverage > 0.9 and used[0] == round(coverage * rgba_size(south))
    assert refined_error < 18 < reported_error


@pytest.mark.skipif(not shutil.which("blender"), reason="Blender executable unavailable")
def test_vertical_vanishing_point_measures_pitch_and_roll():
    footprint = box(0, 0, WIDTH, DEPTH)
    obstacles = Obstacles.build([(footprint, HEIGHT)])
    for pitch, roll in ((14.0, 3.0), (5.0, -2.0)):
        truth = Camera(7.0, -22.0, 1.7, math.radians(8), pitch=math.radians(pitch), roll=math.radians(roll),
                       fov=math.radians(72), width=960, height=720)
        # Phones report no tilt: start level and let the photo's vertical lines measure it.
        reported = Camera(7.0, -22.0, 1.6, truth.heading + math.radians(4.5), fov=truth.fov, width=960, height=720)
        image = Image.fromarray(render(truth))
        measured_pitch, measured_roll, report = vertical_tilt(image, reported)
        assert abs(math.degrees(measured_pitch) - pitch) < 0.6 and abs(math.degrees(measured_roll) - roll) < 0.6
        assert report["lines"] >= 10
        refined, refinement = refine_pose(reported, image, [(footprint, 0.0, HEIGHT, False)], obstacles)
        # The measured tilt is kept even when the heading search finds no single clear match
        # (the windows repeat horizontally); the heading is then left as reported.
        assert "tilt" in refinement and abs(math.degrees(refined.pitch) - pitch) < 0.8
        if refinement["accepted"]:
            assert abs(math.degrees(refined.heading - truth.heading)) < 0.6
        else:
            assert refined.heading == reported.heading
        assert refinement["accepted"] or pitch < 10


@pytest.mark.parametrize("openings", [False, True])
def test_photographic_facade_generation(tmp_path, openings):
    from pyproj import Transformer
    from shapely.geometry import shape

    from terrablender.geo import WGS84
    from terrablender.jobs import Worker
    from terrablender.project import Project
    from terrablender.providers import import_buildings
    from terrablender.viewport import SceneLoader, TexturedMesh

    project = Project.create(tmp_path / "street")
    lon, lat, dlon, dlat = 16.3700, 48.2070, 0.00027, 0.00011
    source = tmp_path / "block.geojson"
    source.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"height": HEIGHT, "name": "Block"},
        "geometry": {"type": "Polygon", "coordinates": [[[lon, lat], [lon + dlon, lat], [lon + dlon, lat + dlat],
                                                          [lon, lat + dlat], [lon, lat]]]}}]}))
    import_buildings(project, source, licence="fixture")
    [row] = project.buildings()
    west, south, east, north = shape(json.loads(row["footprint"])).bounds
    settings = project.settings()
    camera = Camera((west + east) / 2 - 2, south - 20, 1.6, math.radians(3), pitch=math.radians(12),
                    fov=math.radians(72), width=960, height=720)
    photo = render(camera, lower=(west, south, 0.0), upper=(east, north, HEIGHT))
    images = project.file("data/street_imagery/panoramax/images")
    images.mkdir(parents=True)
    Image.fromarray(photo).save(images / "p1-sd.jpg", quality=95)
    origin_x, origin_y, _ = settings["origin"]
    photo_lon, photo_lat = Transformer.from_crs(settings["crs"], WGS84, always_xy=True).transform(
        camera.x + origin_x, camera.y + origin_y)
    catalogue = project.file("data/street_imagery/panoramax/catalogue-test.json")
    catalogue.write_text(json.dumps({"provider": "Panoramax", "downloaded": 1, "licences": ["CC-BY-SA-4.0"], "items": [{
        "id": "p1", "lon": photo_lon, "lat": photo_lat, "heading": 3.0, "field_of_view": 72,
        "projection": "perspective", "pitch": 12.0, "roll": 0.0, "licence": "CC-BY-SA-4.0", "producer": "Tester",
        "image": project.relative(images / "p1-sd.jpg"), "assets": {}}]}))
    project.set_state("street_imagery", {"catalogues": [project.relative(catalogue)]})
    project.enqueue("generate", {"stage": "photos", "options": {"openings": "photos" if openings else "none"}},
                    [row["id"]])
    assert Worker(project).run_pending()
    [job] = project.jobs()
    assert job["state"] == "succeeded", job["error"]
    [row] = project.buildings()
    options = json.loads(row["asset_settings"])
    report = options["photo_report"]
    assert report["textured_facades"] == 1 and report["photos"] == ["p1"]
    directory = project.file(row["asset_path"])
    full = json.loads((directory / "facade_photos.json").read_text())
    [facade] = full["textured_facades"]
    assert facade["coverage"] > 0.8 and facade["photos"][0]["photo"] == "p1"
    assert full["photos"]["p1"]["licence"] == "CC-BY-SA-4.0"
    texture = np.asarray(Image.open(project.file(facade["texture"])))
    assert texture.shape[2] == 4 and (texture[..., 3] > 0).mean() > 0.8
    preview = json.loads((directory / "preview.json").read_text())
    textured = [name for mesh in preview for name in mesh.get("textures", []) if name]
    assert textured and set(textured) == {Path(facade["texture"]).name}
    assert b"image/png" in (directory / "building.glb").read_bytes()
    scene = SceneLoader().read(project)
    assert any(isinstance(mesh, TexturedMesh) for mesh in scene.output)
    if not openings:
        assert "opening_report" not in options
        return
    # LoD3: windows of the photographed façade are cut into the wall with reveals and textured panes.
    detected = json.loads((directory / "openings.json").read_text())
    assert detected["estimate"] and options["opening_report"]["windows"] == detected["windows"] >= 12
    assert "estimated from photographs" in options["opening_report"]["summary"]
    for opening in detected["openings"]:
        # The block's windows are 1.2 m wide and 1.3 m tall on a 3 m grid (see facade_pattern).
        assert abs(opening["right"] - opening["left"] - 1.2) < 0.25 and abs(opening["top"] - opening["bottom"] - 1.3) < 0.25
    colors = {color for mesh in preview for color in mesh["colors"]}
    assert "#e7e3db" in colors                                  # frames
    assert "#cfc8bb" not in colors   # reveals and sills take the photographed wall colour
    # Glass panes keep the photograph of the window, on a glass material.
    assert any(color == "#415766" and name for mesh in preview
               for color, name in zip(mesh["colors"], mesh.get("textures", [None] * len(mesh["colors"]))))


def test_batched_pose_search_matches_single_poses():
    from terrablender.facades import alignment, alignments

    rng = np.random.default_rng(1)
    edges = rng.random((300, 400)).astype(np.float32)
    points = rng.normal(size=(5000, 3)) * [20, 20, 5] + [0, 30, 8]
    for projection, fov in (("perspective", math.radians(70)), ("equirectangular", None)):
        camera = Camera(1.0, -2.0, 1.6, 0.3, 0.05, 0.02, fov, projection, 800, 600)
        headings = camera.heading + np.radians(rng.uniform(-10, 10, 40))
        pitches = camera.pitch + np.radians(rng.uniform(-5, 5, 40))
        heights = rng.uniform(1, 3, 40)
        batch = alignments(camera, headings, pitches, heights, points, edges, 0.5)
        single = [alignment(Camera(**{**camera.__dict__, "heading": h, "pitch": p, "z": z}), points, edges, 0.5)
                  for h, p, z in zip(headings, pitches, heights)]
        assert np.allclose(batch, single, atol=1e-4)


def test_blending_matches_exposure_without_ghosting():
    footprint = box(0, 0, WIDTH, DEPTH)
    geometry = extrusion(footprint, 0.0, HEIGHT).data()
    south = next(f for f in extract_facades(geometry, footprint) if f.normal @ (0, -1) > 0.99)
    obstacles = Obstacles.build([(footprint, HEIGHT)])
    left = Camera(4.0, -14.0, 1.6, math.radians(-10), pitch=math.radians(25), fov=math.radians(80),
                  width=960, height=720)
    right = Camera(16.0, -14.0, 1.6, math.radians(10), pitch=math.radians(25), fov=math.radians(80),
                   width=960, height=720)
    bright = render(left).astype(np.float32)
    dark = render(right).astype(np.float32) * 0.7            # the second photograph is under-exposed
    views = [(left, bright, 1.0), (right, dark, 1.0)]
    hard, used = project_facade(south, views, obstacles, blend=False)
    soft, _ = project_facade(south, views, obstacles, blend=True)
    assert min(used) > 0 and (hard[..., 3] == soft[..., 3]).all()
    height, width = soft.shape[:2]
    u = south.start + (np.arange(width) + 0.5) / width * south.length
    z = south.top - (np.arange(height) + 0.5) / height * south.height
    expected = facade_pattern(u[None, :], z[:, None])
    seen = soft[..., 3] > 0
    error = {name: float(np.abs(image[..., :3][seen].astype(float) - expected[seen]).mean())
             for name, image in (("hard", hard), ("soft", soft))}
    # Colours of the darker photograph are matched to the brighter one, so the façade is closer to the truth.
    assert error["soft"] < error["hard"] * 0.6
    # Away from the seam each texel keeps one photograph: no ghosting from a second view.
    east = soft[:, int(width * 0.85):, :3][seen[:, int(width * 0.85):]].astype(float)
    truth = expected[:, int(width * 0.85):][seen[:, int(width * 0.85):]]
    assert np.abs(east - truth).mean() < 12


def test_photo_settings_are_validated_and_carried_into_generation(tmp_path):
    from terrablender.generation import generation_options
    from terrablender.photo_facades import PHOTO_DEFAULTS, photo_settings
    from terrablender.project import Project
    from terrablender.providers import import_buildings

    assert photo_settings({}) == PHOTO_DEFAULTS
    clamped = photo_settings({"photos_per_facade": 40, "photo_distance_m": 1, "texel_cm": 0.1,
                              "max_texture_px": 99999, "refine_poses": 0})
    assert clamped == {**PHOTO_DEFAULTS, "photos_per_facade": 8, "photo_distance_m": 10.0, "texel_cm": 1.0,
                       "max_texture_px": 8192, "refine_poses": False}
    project = Project.create(tmp_path / "settings")
    source = tmp_path / "one.geojson"
    source.write_text(json.dumps({"type": "Feature", "properties": {"height": 9}, "geometry": {
        "type": "Polygon", "coordinates": [[[11, 48], [11.0001, 48], [11.0001, 48.0001], [11, 48.0001], [11, 48]]]}}))
    import_buildings(project, source)
    project.mutate_settings(lambda data: data["generation"].update({"texel_cm": 2.0, "stage": "photos"}))
    [row] = project.buildings()
    options = generation_options(project, project.building(row["id"]), "all", {"photos_per_facade": 2})
    assert options["texel_cm"] == 2.0 and options["photos_per_facade"] == 2 and "stage" not in options


def test_openings_cut_into_synthetic_facade():
    """Detected windows match the drawn grid and are cut as recessed holes without losing wall area."""
    from terrablender.openings import apply_openings, detect_openings

    footprint = box(0, 0, WIDTH, DEPTH)
    data = extrusion(footprint, 0.0, HEIGHT).data()
    facades = extract_facades(data, footprint)
    south = next(facade for facade in facades if facade.normal @ (0, -1) > 0.99)
    width, height = texture_size(south)
    u = south.start + (np.arange(width) + 0.5) / width * south.length
    z = south.top - (np.arange(height) + 0.5) / height * south.height
    rgb = facade_pattern(u[None, :], z[:, None]).astype(np.uint8)
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])

    found = detect_openings(rgba, south)
    # Grid windows at least 0.25 m from the façade edges and above the ground floor sill limit.
    assert len(found) >= 25 and all(opening.kind == "window" for opening in found)
    for opening in found:
        assert abs(opening.width - 1.2) < 0.15 and abs(opening.height - 1.3) < 0.15
        assert abs((opening.left - south.start) % 3.0 - 0.9) < 0.15

    role = f"facade-{south.index}"
    uvs = facade_uvs(data, facades)
    roles, face_uv = list(data["roles"]), [None] * len(data["roles"])
    for face in south.faces:
        roles[face], face_uv[face] = role, uvs[face]
    cut, built = apply_openings({**data, "roles": roles, "face_uv": face_uv}, facades, found, 0.2,
                                {role: {"texture": "south.png", "base": "wall"}})
    vertices = np.asarray(cut["vertices"])

    def normal(face):
        points = vertices[face]
        return sum(np.cross(a, b) for a, b in zip(points, np.roll(points, -1, axis=0))) / 2

    walls = [normal(face) for face, name in zip(cut["faces"], cut["roles"]) if name == role]
    assert math.isclose(sum(np.linalg.norm(n) for n in walls),
                        WIDTH * HEIGHT - sum(o.width * o.height for o in built), rel_tol=1e-6)
    assert all(n[1] < 0 for n in walls)                    # the cut wall still faces outward
    assert cut["roles"].count(f"{role}-reveal") == 4 * len(built)
    assert cut["roles"].count(f"{role}-glass") >= len(built)
