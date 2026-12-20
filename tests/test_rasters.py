import io
import json

import numpy as np
from PIL import Image
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from terrablender.elevation_provider import download_elevation
from terrablender.project import Project
from terrablender.region_picker import coverage_frame
from terrablender.terrain import elevation_at, geographic_bounds, import_raster, make_terrain, read_grid, source_lists


def raster(path, height, crs, transform):
    with rasterio.open(path, 'w', driver='GTiff', width=12, height=12, count=1,
                       dtype='float32', crs=crs, transform=transform, nodata=-9999) as dataset:
        dataset.write(np.full((12, 12), height, dtype=np.float32), 1)


def test_separated_rasters_and_manual_placement(tmp_path):
    project = Project.create(tmp_path / "town")
    one, two = tmp_path / "one.tif", tmp_path / "two.tif"
    raster(one, 12, "EPSG:32632", from_origin(500000, 5350000, 3, 3))
    first = import_raster(project, one, "elevation", "fixture")
    settings = project.settings()
    raster(two, 31, None, from_origin(11, 23, 1, 1))
    w, s, e, n = geographic_bounds(one)
    bounds = [w + 0.02, s, e + 0.02, n]
    second = import_raster(project, two, "elevation", "fixture", bounds=bounds)
    with project.connect() as db:
        row = db.execute("SELECT path,metadata FROM sources WHERE id=?", (second,)).fetchone()
    retained = project.file(row["path"])
    assert geographic_bounds(retained) == pytest.approx(bounds)
    assert json.loads(retained.with_suffix(".bounds.json").read_text())["north"] == n
    assert geographic_bounds(two) is None
    project.set_region([w, s, e, n])
    destination = project.file("assets/terrain")
    sources = source_lists({"elevation": first})
    sources["elevation"].append(second)
    terrain = make_terrain(project, destination, sources, second)
    grid = read_grid(destination)
    project_xy = Transformer.from_crs(4326, settings["crs"], always_xy=True)

    def sample(lon, lat):
        x, y = project_xy.transform(lon, lat)
        return elevation_at(x-settings["origin"][0], y-settings["origin"][1], grid)

    center = (w+e)/2
    assert sample(center, (s+n)/2) == pytest.approx(12)
    assert sample(center+.02, (s+n)/2) == pytest.approx(31)
    assert sample(center+.01, (s+n)/2) is None
    frame = coverage_frame(project.settings()["region"], terrain["coverage"])
    assert frame.west == pytest.approx(w)
    assert frame.east == pytest.approx(bounds[2])
    assert project.settings()["region"] == [w,s,e,n]


def test_nodata_overlap_falls_back_to_first_tile(tmp_path):
    project = Project.create(tmp_path / "overlap")
    transform = from_origin(500000, 5350000, 3, 3)
    ids = []
    for index, height in enumerate([20, 42]):
        filename = tmp_path / f"{index}.tif"
        raster(filename, height, "EPSG:32632", transform)
        if index:
            with rasterio.open(filename, "r+") as dataset:
                values = dataset.read(1)
                values[:, :6] = -9999
                dataset.write(values, 1)
        ids.append(import_raster(project, filename, "elevation", "fixture"))
    directory = project.file("assets/terrain")
    make_terrain(project, directory, {"elevation":ids})
    grid = read_grid(directory)
    w, s, e, n = grid["tiles"][0]["bounds"]
    assert elevation_at(w+(e-w)/4, (s+n)/2, grid) == pytest.approx(20)
    assert elevation_at(w+3*(e-w)/4, (s+n)/2, grid) == pytest.approx(42)


def test_elevation_download_and_cache(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "download")
    output = io.BytesIO()
    Image.new("RGB", (256, 256), (128, 42, 128)).save(output, "PNG")
    calls = []

    def respond(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(output.getvalue())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    bounds = [11.01, 48.01, 11.011, 48.011]
    path, attribution = download_elevation(project, bounds, lambda: None)
    with rasterio.open(path) as dataset:
        assert dataset.crs.to_epsg() == 3857
        assert np.all(dataset.read(1) == 42.5)
    assert calls == attribution["urls"]
    previous = calls.copy()
    assert download_elevation(project, bounds, lambda: None)[0] == path
    assert calls == previous


def test_overlapping_rasters_form_one_seamless_surface(tmp_path):
    """Overlapping DEM tiles share one sample lattice; blocks split by the detail limit meet exactly."""
    project = Project.create(tmp_path / "seamless")
    size, overlap = 700, 40
    ids = []
    for index in range(2):
        left = 500000 + index * (size - overlap)
        columns = left + 0.5 + np.arange(size)
        surface = 200 + 20 * np.sin(columns / 70.0)[None, :] * np.ones((size, 1))
        path = tmp_path / f"dem-{index}.tif"
        with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=1, dtype="float32",
                           crs="EPSG:32632", transform=from_origin(left, 5350000, 1, 1)) as dataset:
            dataset.write(surface.astype(np.float32), 1)
        ids.append(import_raster(project, path, "elevation", "fixture"))
    project.mutate_settings(lambda data: data.update(terrain_detail="preview"))  # 512 samples per block side
    directory = project.file("assets/terrain")
    make_terrain(project, directory, {"elevation": ids})
    grid = read_grid(directory)
    tiles = grid["tiles"]
    # Each 700 m raster fits 512 samples (1.37 m); the 1,360 m wide union needs two blocks on that lattice.
    assert len(tiles) == 2
    assert len({tuple(np.round(tile["spacing"], 6)) for tile in tiles}) == 1
    edges = {}
    for tile in tiles:
        with np.load(directory / tile["mesh"]) as arrays:
            for vertex, normal in zip(arrays["vertices"], arrays["normals"]):
                edges.setdefault((round(float(vertex[0]), 3), round(float(vertex[1]), 3)), []).append(
                    (float(vertex[2]), normal))
    shared = [items for items in edges.values() if len(items) > 1]
    assert len(shared) == 512 + 2  # every vertex along the block seam
    assert max(max(z for z, _ in items) - min(z for z, _ in items) for items in shared) < 1e-3
    assert max(np.abs(items[0][1] - items[-1][1]).max() for items in shared) < 1e-3
    # Heights inside the overlap come from the measured surface, not a blend of two meshes.
    origin_x, origin_y, origin_z = project.settings()["origin"]
    x = 500000 + size - overlap / 2
    assert elevation_at(x - origin_x, 5350000 - 350 - origin_y, grid) + origin_z == pytest.approx(
        200 + 20 * np.sin(x / 70.0), abs=0.05)
