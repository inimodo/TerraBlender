import json
import os
import shutil

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from terrablender.heights import building_shift, terrain_mismatch, vertical_setting
from terrablender.project import Project
from terrablender.providers import import_buildings
from terrablender.terrain import elevation_at, import_raster, make_terrain, read_grid


def citygml(path, srs="urn:ogc:def:crs,crs:EPSG::31256", ground=4.0, height=12.0, count=3, west=4500):
    buildings = []
    for index in range(count):
        x, y = west + index * 30, 341000
        ring = lambda z: " ".join(f"{px} {py} {z}" for px, py in
                                  ((x, y), (x + 10, y), (x + 10, y + 10), (x, y + 10), (x, y)))
        buildings.append(f"""
          <Building id="b{index}">
            <GroundSurface><Polygon><exterior><LinearRing><posList>{ring(ground)}</posList></LinearRing></exterior></Polygon></GroundSurface>
            <RoofSurface><Polygon><exterior><LinearRing><posList>{ring(ground + height)}</posList></LinearRing></exterior></Polygon></RoofSurface>
          </Building>""")
    path.write_text(f'<CityModel><Envelope srsName="{srs}"/>{"".join(buildings)}</CityModel>', encoding="utf-8")
    return path


def elevation(path, values, crs="EPSG:31256", origin=(4400, 341100), size=1.0):
    values = np.asarray(values, dtype=np.float32)
    with rasterio.open(path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0], count=1,
                       dtype="float32", crs=crs, transform=from_origin(*origin, size, size)) as target:
        target.write(values, 1)
    return path


def terrain_project(tmp_path, vertical=None, slope=False):
    project = Project.create(tmp_path / "vienna")
    y, x = np.mgrid[0:200, 0:200]
    heights = 170 + (0.05 * x if slope else 0 * x)
    dem = elevation(tmp_path / "dgm.tif", heights)
    source = import_raster(project, dem, "elevation", "fixture")
    directory = project.file("assets/terrain/fixture")
    directory.mkdir()
    make_terrain(project, directory, {"elevation": [source]})
    import_buildings(project, citygml(tmp_path / "tile.gml"), vertical=vertical)
    return project, read_grid(directory)


def test_compound_crs_keeps_source_heights(tmp_path):
    project = Project.create(tmp_path / "compound")
    import_buildings(project, citygml(tmp_path / "tile.gml", "urn:ogc:def:crs,crs:EPSG::31256,crs:EPSG::5778"))
    building = project.buildings()[0]
    heights = {point[2] for surface in json.loads(building["surfaces"]) for ring in surface["rings"] for point in ring}
    assert heights == {4.0, 16.0}
    metadata = json.loads(building["source_metadata"])
    assert metadata["vertical_crs"]
    assert "vertical" not in metadata


def test_mismatch_is_reported_and_terrain_mode_places_buildings(tmp_path):
    project, grid = terrain_project(tmp_path)
    mismatch = terrain_mismatch(project.buildings(), grid)
    assert mismatch["median"] == pytest.approx(166, abs=0.01)
    assert mismatch["count"] == 3

    before = sorted(row["id"] for row in project.buildings())
    retained = project.file(source_path(project, project.buildings()[0]))
    import_buildings(project, retained, vertical={"mode": "terrain"}, original_name="tile.gml")
    buildings = project.buildings()
    assert sorted(row["id"] for row in buildings) == before
    assert vertical_setting(buildings[0]["source_metadata"]) == {"mode": "terrain", "offset": 0.0}
    shift, note = building_shift(buildings[0], grid)
    assert shift == pytest.approx(166, abs=0.01)
    assert "terrain" in note
    assert terrain_mismatch(buildings, grid) is None


def source_path(project, building):
    with project.connect() as connection:
        return connection.execute("SELECT path FROM sources WHERE id = ?", (building["source_id"],)).fetchone()[0]


def test_offset_mode_and_lowest_terrain_sample(tmp_path):
    project, grid = terrain_project(tmp_path, vertical={"mode": "offset", "offset": 156.68})
    shift, note = building_shift(project.buildings()[0], grid)
    assert shift == pytest.approx(156.68)
    assert "+156.68" in note

    sloped, grid = terrain_project(tmp_path / "slope", vertical={"mode": "terrain"}, slope=True)
    building = next(row for row in sloped.buildings() if row["external_id"] == "b0")
    footprint_west = 4500 - 4400  # Metres from the raster's west edge.
    shift, _ = building_shift(building, grid)
    # The ground meets the lowest terrain sample under the outline (the west edge on this slope).
    assert shift + 4.0 == pytest.approx(170 + 0.05 * (footprint_west - 0.5), abs=0.06)


def test_reimport_keeps_ids_with_original_name(tmp_path):
    project = Project.create(tmp_path / "ids")
    original = citygml(tmp_path / "tile.gml")
    import_buildings(project, original)
    first = sorted(row["id"] for row in project.buildings())
    retained = project.file(source_path(project, project.buildings()[0]))
    import_buildings(project, retained, original_name="tile.gml", vertical={"mode": "offset", "offset": 10})
    assert sorted(row["id"] for row in project.buildings()) == first
    assert json.loads(project.buildings()[0]["source_metadata"])["filename"] == "tile.gml"


@pytest.mark.parametrize("detail, expected", [("high", 600), ("preview", 512)])
def test_terrain_keeps_source_resolution_up_to_detail_limit(tmp_path, detail, expected):
    project = Project.create(tmp_path / detail)
    project.mutate_settings(lambda data: data.update(terrain_detail=detail))
    y, x = np.mgrid[0:600, 0:600]
    dem = elevation(tmp_path / "fine.tif", 200 + 0.1 * x + np.sin(y / 3), crs="EPSG:32633",
                    origin=(600000, 5340600))
    source = import_raster(project, dem, "elevation", "fixture")
    directory = project.file("assets/terrain/fine")
    directory.mkdir()
    make_terrain(project, directory, {"elevation": [source]})
    grid = read_grid(directory)
    [tile] = grid["tiles"]
    assert tile["array"].shape == (expected, expected)
    assert tile["spacing"][0] == pytest.approx(600 / expected)
    with np.load(directory / tile["mesh"]) as arrays:
        assert len(arrays["vertices"]) == (expected + 2) ** 2
        assert arrays["normals"].shape == arrays["vertices"].shape
        assert np.allclose(np.linalg.norm(arrays["normals"], axis=1), 1, atol=1e-4)


def test_bilinear_elevation_between_samples(tmp_path):
    project = Project.create(tmp_path / "bilinear")
    y, x = np.mgrid[0:10, 0:10]
    dem = elevation(tmp_path / "ramp.tif", 100 + 2.0 * x, crs="EPSG:32633", origin=(600000, 5340010), size=10)
    source = import_raster(project, dem, "elevation", "fixture")
    directory = project.file("assets/terrain/ramp")
    directory.mkdir()
    make_terrain(project, directory, {"elevation": [source]})
    grid = read_grid(directory)
    west, south, east, north = grid["tiles"][0]["bounds"]
    middle = (south + north) / 2
    # Cell centres sit at 5 m, 15 m, ... with heights 100, 102, ...; 10 m lies halfway.
    assert elevation_at(west + 10, middle, grid) == pytest.approx(101, abs=0.05)
    assert elevation_at(west + 47.5, middle, grid) == pytest.approx(108.5, abs=0.05)


@pytest.mark.skipif(not shutil.which("blender"), reason="Blender executable unavailable")
def test_generation_and_terrain_rebuild_follow_height_reference(tmp_path):
    from terrablender.jobs import Worker

    project = Project.create(tmp_path / "pipeline")
    y, x = np.mgrid[0:200, 0:200]
    dem = elevation(tmp_path / "dgm.tif", 170 + 0 * x)
    project.enqueue("import_raster", {"path": str(dem), "kind": "elevation"})
    project.enqueue("import_buildings", {"path": str(citygml(tmp_path / "tile.gml")), "vertical": {"mode": "terrain"}})
    assert Worker(project).run_pending()
    first = project.buildings()[0]
    project.enqueue("generate", {}, [first["id"]])
    project.mutate_settings(lambda data: data.update(terrain_detail="preview"))
    project.enqueue("rebuild_terrain", {})
    assert Worker(project).run_pending()
    assert all(job["state"] == "succeeded" for job in project.jobs()), [job["error"] for job in project.jobs()]
    generated = next(row for row in project.buildings() if row["id"] == first["id"])
    settings = json.loads(generated["asset_settings"])
    assert settings["vertical_shift"] == pytest.approx(166, abs=0.01)
    assert settings["base_z"] == pytest.approx(170, abs=0.01)
    assert "Ground placed on the terrain" in settings["elevation_source"]
    preview = json.loads((project.file(generated["asset_path"]) / "preview.json").read_text())
    heights = [vertex[2] for mesh in preview for vertex in mesh["vertices"]]
    assert min(heights) == pytest.approx(170, abs=0.01)
    assert max(heights) == pytest.approx(182, abs=0.01)
    terrain = project.state("terrain")
    [resampled] = [job for job in project.jobs() if job["kind"] == "rebuild_terrain"]
    assert os.path.basename(terrain["path"]) == resampled["id"]
    # Raw elevation stays an input: the output only shows terrain made with the terrain tool.
    assert not project.state("game_terrain")


def test_import_saves_the_viewport_preview(tmp_path):
    from terrablender.preview_cache import PreviewCache, cache_directory

    project, _ = terrain_project(tmp_path, vertical={"mode": "terrain"})
    directory = project.file("assets/terrain/fixture")
    project.set_state("terrain", {"path": project.relative(directory), "sources": {}, "coverage": []})
    for path in cache_directory(project).glob("*.npz"):
        path.unlink()
    import_buildings(project, citygml(tmp_path / "tile.gml"), vertical={"mode": "terrain"})
    import_buildings(project, citygml(tmp_path / "second.gml", count=2, ground=9.0, west=4600))
    saved = sorted(path.name for path in cache_directory(project).glob("*.npz"))
    assert len(saved) == 2  # Written by the two imports, one per source.
    cache, messages = PreviewCache(), []
    try:
        triangles, owners, _, warnings = cache.load(project, project.building_summaries(), directory, messages.append)
        assert not messages and not warnings  # Nothing left for the viewport to build.
        for path in cache_directory(project).glob("*.npz"):
            path.unlink()
        rebuilt, rebuilt_owners, _, _ = PreviewCache().load(project, project.building_summaries(), directory)
    finally:
        cache.close()
    assert np.allclose(np.sort(triangles.reshape(-1)), np.sort(rebuilt.reshape(-1)))
    assert np.array_equal(np.bincount(owners), np.bincount(rebuilt_owners))
