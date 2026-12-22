import json
import math
import os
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


class FakeSegmenter:
    """Stands in for Grounding DINO and SAM 2: proposes the dark rectangles of a façade texture, plus a
    box around a whole group of windows and a low-fill box, which the pipeline must reject."""

    def detect(self, rgb, threshold, prompt="window. door."):
        import cv2

        from terrablender.segmentation import Candidate, merge

        dark = (rgb.mean(axis=2) < 90).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
        found = [Candidate("window", (int(x), int(y), int(x + w), int(y + h)), 0.6)
                 for x, y, w, h, area in stats[1:] if w > 5 and h > 5]
        if len(found) > 2:
            a, b = found[0].box, found[1].box
            found.append(Candidate("window", (min(a[0], b[0]) - 2, min(a[1], b[1]) - 2,
                                              max(a[2], b[2]) + 2, max(a[3], b[3]) + 2), 0.9))
        if "balcony" in prompt and found:
            # A balcony in front of the highest row of windows: slab 1 m below their sills.
            top_row = min(item.box[1] for item in found)
            row = sorted(item.box for item in found if abs(item.box[1] - top_row) < 12)
            row = row[len(row) // 2 - 1:]
            texel = 0.04
            x0, x1 = min(b[0] for b in row[:2]), max(b[2] for b in row[:2])
            y1 = max(b[3] for b in row[:2])
            found.append(Candidate("balcony", (x0 - round(0.3 / texel), y1 - round(0.4 / texel),
                                               x1 + round(0.3 / texel), y1 + round(1.0 / texel)), 0.5))
        return merge(found)

    def refine(self, rgb, candidates):
        from terrablender.segmentation import tighten

        mask = rgb.mean(axis=2) < 90
        return [tighten(candidate, mask) for candidate in candidates]


@pytest.mark.parametrize("openings", ["none", "photos", "ai", "ai-missing"])
def test_photographic_facade_generation(tmp_path, monkeypatch, openings):
    from terrablender import segmentation

    if openings == "ai":
        monkeypatch.setattr(segmentation, "installed", lambda: (True, ""))
        monkeypatch.setattr(segmentation, "resolve_device", lambda setting, devices=(): "cpu")
        monkeypatch.setattr(segmentation, "segmenter", lambda *args, **kwargs: FakeSegmenter())
    elif openings == "ai-missing":
        monkeypatch.setattr(segmentation, "installed", lambda: (False, "torch not installed."))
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
    mode = openings.removesuffix("-missing")
    project.enqueue("generate", {"stage": "photos", "options": {
        "openings": mode, "balconies": "ai" if mode == "ai" else "none"}},
                    [row["id"]])
    assert Worker(project).run_pending()
    [job] = [job for job in project.jobs() if job["kind"] == "generate"]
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
    if openings == "none":
        assert "opening_report" not in options
        return
    # LoD3: windows of the photographed façade are cut into the wall with reveals and textured panes.
    detected = json.loads((directory / "openings.json").read_text())
    assert detected["estimate"] and options["opening_report"]["windows"] == detected["windows"] >= 12
    summary = options["opening_report"]["summary"]
    if openings == "ai":
        # Group boxes are dropped; every model is named with its licence, and the job records its device.
        assert "AI estimate from photographs" in summary and "(AI estimate)" in detected["method"]
        assert {model["licence"] for model in detected["models"]} == {"Apache-2.0"}
        assert detected["device"] == "CPU" and job["device"] == "CPU" and detected["candidates"] >= 12
        # Balconies: built in front of the top floor, their windows turned into balcony doors.
        assert detected["balconies"]["balconies"] == 1 and detected["balconies"]["estimate"], detected["rejected"]
        assert detected["balconies"]["balcony_doors"] >= 1 and detected["doors"] >= 1
        assert "1 balcony (1.2 m deep, assumed)" in options["opening_report"]["balcony_summary"]
    else:
        assert "estimated from photographs" in summary
    if openings == "ai-missing":
        # Without PyTorch the result is labelled as image analysis, never as an AI result.
        assert "image analysis used" in summary and "torch not installed" in detected["fallback"]
        assert "models" not in detected
    for opening in (item for item in detected["openings"] if item["kind"] == "window"):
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


def test_segmentation_tiles_merge_and_outlines():
    from terrablender.segmentation import Candidate, merge, tighten, tiles

    # Tiles cover the whole image at native scale with overlap; small images are one tile.
    assert tiles(700, 500) == [(0, 0, 700, 500)]
    windows = tiles(2048, 900)
    covered = np.zeros((900, 2048), bool)
    for x0, y0, x1, y1 in windows:
        assert x1 - x0 <= 800 and y1 - y0 <= 900
        covered[y0:y1, x0:x1] = True
    assert covered.all()

    # Duplicates from overlapping tiles collapse; a box around a group of windows is dropped.
    a = Candidate("window", (10, 10, 40, 60), 0.8)
    b = Candidate("window", (60, 10, 90, 60), 0.7)
    duplicate = Candidate("window", (11, 11, 41, 61), 0.5)
    group = Candidate("window", (5, 5, 95, 65), 0.9)
    assert merge([a, b, duplicate, group]) == [a, b]

    # SAM's mask tightens the outline; a mask that fills little of its box keeps a low fill.
    mask = np.zeros((100, 100), bool)
    mask[15:55, 14:36] = True
    tight = tighten(Candidate("window", (10, 10, 40, 60), 0.8), mask)
    assert tight.box == (14, 15, 36, 55) and tight.refined and 0.5 < tight.fill < 0.7
    statue = np.zeros((100, 100), bool)
    statue[20:50, 22:26] = True
    assert tighten(Candidate("door", (10, 10, 40, 60), 0.8), statue).fill < 0.2


@pytest.mark.skipif(not os.environ.get("TERRABLENDER_MODEL_CACHE"),
                    reason="set TERRABLENDER_MODEL_CACHE to a folder with (or for) the AI models")
def test_real_segmentation_models():
    """Runs Grounding DINO and SAM 2 on a rendered photograph of the test block (slow, downloads models)."""
    from terrablender.openings import openings_from_candidates
    from terrablender.segmentation import resolve_device, segmenter

    footprint = box(0, 0, WIDTH, DEPTH)
    data = extrusion(footprint, 0.0, HEIGHT).data()
    south = next(facade for facade in extract_facades(data, footprint) if facade.normal @ (0, -1) > 0.99)
    width, height = texture_size(south)
    u = south.start + (np.arange(width) + 0.5) / width * south.length
    z = south.top - (np.arange(height) + 0.5) / height * south.height
    rgb = facade_pattern(u[None, :], z[:, None]).astype(np.uint8)
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    model = segmenter(resolve_device("auto"), Path(os.environ["TERRABLENDER_MODEL_CACHE"]))
    proposals = model.refine(rgb, model.detect(rgb, 0.2))
    found = openings_from_candidates(rgba, south, proposals, "high")
    assert len(found) >= 15


def test_balconies_from_candidates_geometry_and_doors():
    from terrablender.balconies import (SLAB_M, attach_doors, balcony_geometry, balconies_from_candidates,
                                        report)
    from terrablender.openings import Opening
    from terrablender.segmentation import Candidate

    footprint = box(0, 0, WIDTH, DEPTH)
    data = extrusion(footprint, 0.0, HEIGHT).data()
    south = next(facade for facade in extract_facades(data, footprint) if facade.normal @ (0, -1) > 0.99)
    texel = 0.04
    width, height = round(south.length / texel), round(south.height / texel)
    rgba = np.full((height, width, 4), 200, np.uint8)

    def pixels(left, bottom, right, top):
        return (round((left - south.start) / texel), round((south.top - top) / texel),
                round((right - south.start) / texel), round((south.top - bottom) / texel))

    candidates = [
        # A balcony box from slab to the top of the door behind it, on the second floor.
        Candidate("balcony", pixels(south.start + 2.0, 6.0, south.start + 5.0, 8.6), 0.5),
        # The same floor, a neighbour that overlaps: joined into one continuous balcony.
        Candidate("balcony", pixels(south.start + 4.9, 6.1, south.start + 7.0, 7.3), 0.4),
        Candidate("balcony", pixels(south.start + 8.0, 0.0, south.start + 11.0, 1.2), 0.6),   # ground: terrace
        Candidate("window", pixels(south.start + 12.0, 6.0, south.start + 13.0, 7.5), 0.8),   # not a balcony
    ]
    rejected = {}
    balconies = balconies_from_candidates(rgba, south, candidates, 1.2, rejected)
    assert len(balconies) == 1 and rejected == {"balcony height on the façade": 1}
    [balcony] = balconies
    assert abs(balcony.left - (south.start + 2.0)) < 0.05 and abs(balcony.right - (south.start + 7.0)) < 0.05
    assert abs(balcony.bottom - 6.0) < 0.1 and abs(balcony.top - (balcony.bottom + SLAB_M + 1.0)) < 0.1
    assert balcony.depth == 1.2

    # A window above the railing opens onto the balcony: it becomes a door down to the slab.
    door = Opening(south.index, "window", south.start + 3.0, south.start + 4.0, 7.0, 8.6, 0.8, 30.0)
    window = Opening(south.index, "window", south.start + 9.0, south.start + 10.0, 7.0, 8.4, 0.8, 30.0)
    assert attach_doors([door, window], balconies) == 1
    assert door.kind == "door" and abs(door.bottom - (balcony.bottom + SLAB_M)) < 1e-9 and window.kind == "window"

    # Slab and railing are closed boxes whose faces point away from their centres; the fronts are textured.
    mesh = balcony_geometry([south], balconies, {south.index: f"facade-{south.index}"})
    vertices = np.asarray(mesh["vertices"])
    assert set(mesh["roles"]) == {f"facade-{south.index}-balcony", f"facade-{south.index}-balcony-slab",
                                  f"facade-{south.index}-railing"}
    outward = np.array([*south.normal, 0.0])
    fronts = [face for face, role in zip(mesh["faces"], mesh["roles"]) if role.endswith("-balcony")]
    assert len(fronts) == 2 and all(uv for uv, role in zip(mesh["face_uv"], mesh["roles"]) if role.endswith("-balcony"))
    for face in fronts:
        points = vertices[face]
        normal = sum(np.cross(a, b) for a, b in zip(points, np.roll(points, -1, axis=0)))
        assert normal @ outward > 0
        assert abs((points - south.point(south.start, 0.0)) @ outward - 1.2).max() < 1e-6
    # Slab (no face against the wall), railing front and two railing sides (none against the wall):
    # every face points away from the centre of its own box.
    sizes, start = [5, 6, 5, 5], 0
    assert len(mesh["faces"]) == sum(sizes)
    for size in sizes:
        group = [vertices[face] for face in mesh["faces"][start:start + size]]
        centre = np.concatenate(group).mean(axis=0)
        for points in group:
            normal = sum(np.cross(a, b) for a, b in zip(points, np.roll(points, -1, axis=0)))
            assert normal @ (points.mean(axis=0) - centre) > 0
        start += size
    data = report(balconies, {"balconies": "ai", "balcony_depth_m": 1.2}, 1)
    assert data["estimate"] and data["depth_source"].startswith("setting") and data["balcony_doors"] == 1


def test_openings_skip_facades_at_the_wrong_scale():
    """Proposals that are mostly far too small mean the photograph does not show this wall: skip it."""
    from terrablender.openings import SCALE_SKIPPED, openings_from_candidates
    from terrablender.segmentation import Candidate

    footprint = box(0, 0, WIDTH, DEPTH)
    south = next(facade for facade in extract_facades(extrusion(footprint, 0.0, HEIGHT).data(), footprint)
                 if facade.normal @ (0, -1) > 0.99)
    rgba = np.full((round(south.height / 0.04), round(south.length / 0.04), 4), 200, np.uint8)
    tiny = [Candidate("window", (40 + 12 * i, 100, 46 + 12 * i, 108), 0.5) for i in range(20)]
    real = [Candidate("window", (100 + 75 * i, 200, 130 + 75 * i, 233), 0.6) for i in range(4)]
    rejected = {}
    assert openings_from_candidates(rgba, south, tiny + real, rejected=rejected) == []
    assert rejected[SCALE_SKIPPED] == 1
    assert len(openings_from_candidates(rgba, south, real)) == 4


@pytest.mark.parametrize("pitch, roll", [(0.0, 0.0), (18.0, -4.0), (-12.0, 6.0)])
def test_tilt_of_a_panorama_is_measured(pitch, roll):
    """Helmet cameras lean; the vertical edges of the houses around them show by how much."""
    from terrablender.facades import panorama_tilt

    width, height = 2048, 1024
    camera = Camera(0, 0, 2.2, math.radians(30), math.radians(pitch), math.radians(roll), None, "equirectangular", width, height)
    longitude, latitude = np.meshgrid(((np.arange(width) + 0.5) / width - 0.5) * 2 * math.pi, (0.5 - (np.arange(height) + 0.5) / height)
                                      * math.pi)
    forward, right, up = camera.basis()
    rays = ((np.cos(latitude) * np.cos(longitude))[..., None] * forward + (np.cos(latitude) * np.sin(longitude))[..., None] * right
            + np.sin(latitude)[..., None] * up)
    image = np.full((height, width), 210, np.uint8)
    # A street canyon: walls 6 m to the left and right with a window grid, 15 m high.
    with np.errstate(divide="ignore", invalid="ignore"):
        for side in (-1, 1):
            distance = side * 6 / rays[..., 0]
            along, z = distance * rays[..., 1], 2.2 + distance * rays[..., 2]
            wall = (distance > 0) & (z > 0) & (z < 15) & (np.abs(along) < 60)
            window = (along % 3 > 1) & (z % 3 > 1.2)
            image[wall] = np.where(window, 60, 150)[wall]
        image[(rays[..., 2] < 0) & (2.2 + 6 / np.abs(rays[..., 0]) * rays[..., 2] < 0)] = 95
    found = panorama_tilt(Image.fromarray(image))
    assert found is not None
    assert math.degrees(found[0]) == pytest.approx(pitch, abs=0.7) and math.degrees(found[1]) == pytest.approx(roll, abs=0.7)
    assert panorama_tilt(Image.new("L", (width, height), 128)) is None


def test_tilt_is_cached_and_respects_photo_rotation(tmp_path):
    """Phones store upright photos sideways with an EXIF note; the tilt belongs to the upright photo."""
    from terrablender.facades import measured_tilt

    camera = Camera(WIDTH / 2, -14.0, 1.6, 0.0, math.radians(8), math.radians(2), math.radians(65), "perspective", 960, 720)
    upright = Image.fromarray(render(camera))
    reported = Camera(**{**camera.__dict__, "pitch": 0.0, "roll": 0.0})
    exif = Image.Exif()
    exif[0x0112] = 6                                        # shown after a quarter turn clockwise
    upright.rotate(90, expand=True).save(tmp_path / "photo.jpg", quality=95, exif=exif)
    pitch, roll = measured_tilt(tmp_path / "photo.jpg", reported, tmp_path / "cache")
    assert math.degrees(pitch) == pytest.approx(8, abs=1) and math.degrees(roll) == pytest.approx(2, abs=1)
    (tmp_path / "photo.jpg").unlink()
    assert measured_tilt(tmp_path / "photo.jpg", reported, tmp_path / "cache") == pytest.approx([pitch, roll])
