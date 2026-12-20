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
from terrablender.terrain import elevation_at, geographic_bounds, import_raster, make_terrain, source_lists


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
    grid = json.loads((destination / "grid.json").read_text())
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
    grid = json.loads((directory / "grid.json").read_text())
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
