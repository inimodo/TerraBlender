import io
import json
import urllib.error

import numpy as np
import pytest
import rasterio
import rasterio.warp
from PIL import Image

from terrablender.imagery_provider import download_orthophoto
from terrablender.project import Project
from terrablender.street_imagery import download_street_imagery, merge_catalogues
from terrablender.street_imagery import photo_positions

VIENNA = [16.3700, 48.2070, 16.3712, 48.2078]


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    """Downloads retry transient failures; tests do not wait between attempts."""
    monkeypatch.setattr("terrablender.tiles.RETRY_DELAYS", (0.0, 0.0))


def jpeg(color, size=(256, 256)):
    output = io.BytesIO()
    Image.new("RGB", size, color).save(output, "JPEG", quality=95)
    return output.getvalue()


class Response(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_orthophoto_mosaic_cache_and_missing_tiles(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "ortho")
    calls = []

    def respond(request, timeout):
        calls.append(request.full_url)
        assert request.get_header("User-agent").startswith("TerraBlender")
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 404, "Not found", {}, None)
        return Response(jpeg((0, 120, 200)))

    monkeypatch.setattr("urllib.request.urlopen", respond)
    path, provenance = download_orthophoto(project, VIENNA, "basemap-at", lambda: None, max_pixels=1024)
    assert provenance["zoom"] == 19
    assert provenance["licence"].startswith("CC BY 4.0")
    assert provenance["missing_tiles"] == 1
    assert provenance["tile_count"] == len(calls) > 1
    assert all(url.startswith("https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/") for url in calls)
    with rasterio.open(path) as dataset:
        assert dataset.crs.to_epsg() == 3857 and dataset.count == 3 and dataset.nodata == 0
        assert "basemap.at" in dataset.tags()["attribution"]
        pixels = dataset.read()
        bounds = rasterio.warp.transform_bounds(dataset.crs, "EPSG:4326", *dataset.bounds)
    # The 404 tile stays empty, never filled; measured black is lifted so it is not "no data".
    assert (pixels == 0).all(axis=0).any()
    valid = (pixels != 0).all(axis=0)
    assert valid.any() and abs(int(np.median(pixels[2][valid])) - 200) <= 3
    assert bounds[0] <= VIENNA[0] and bounds[2] >= VIENNA[2] and bounds[1] <= VIENNA[1] and bounds[3] >= VIENNA[3]
    assert bounds[2] - bounds[0] < (VIENNA[2] - VIENNA[0]) * 1.05
    count = len(calls)
    assert download_orthophoto(project, VIENNA, "basemap-at", lambda: None, max_pixels=1024)[0] == path
    assert len(calls) == count
    # A coarser limit picks a coarser level and reuses nothing it must not.
    _, coarse = download_orthophoto(project, VIENNA, "basemap-at", lambda: None, max_pixels=64)
    assert coarse["zoom"] < 19
    with pytest.raises(ValueError, match="does not cover"):
        download_orthophoto(project, [2.33, 48.85, 2.34, 48.86], "basemap-at", lambda: None)
    with pytest.raises(ValueError, match="https://"):
        download_orthophoto(project, VIENNA, "custom", lambda: None,
                            custom={"template": "http://x/{z}/{x}/{y}.png", "licence": "CC0", "attribution": ""})


def test_orthophoto_job_textures_terrain(tmp_path, monkeypatch):
    from terrablender.jobs import Worker

    project = Project.create(tmp_path / "job")
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: Response(jpeg((90, 140, 60))))
    project.enqueue("fetch_orthophoto", {"bounds": VIENNA, "provider": "s2cloudless-2016"})
    assert Worker(project).run_pending()
    [job] = project.jobs()
    assert job["state"] == "succeeded", job["error"]
    terrain = project.state("terrain")
    [source_id] = terrain["sources"]["orthoimage"]
    with project.connect() as connection:
        row = connection.execute("SELECT provider, metadata FROM sources WHERE id = ?", (source_id,)).fetchone()
    metadata = json.loads(row["metadata"])
    assert row["provider"].startswith("Sentinel-2 cloudless 2016")
    assert metadata["licence"] == "CC BY 4.0"
    assert "Copernicus Sentinel data 2016" in metadata["attribution"]
    grid = json.loads((project.file(terrain["path"]) / "grid.json").read_text())
    [tile] = grid["tiles"]
    assert (project.file(terrain["path"]) / tile["texture"]).is_file()


def feature(identifier, lon, lat, licence="CC-BY-SA-4.0", heading=90):
    return {"type": "Feature", "id": identifier, "collection": "c1",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"license": licence, "view:azimuth": heading, "datetime": "2026-07-11T14:49:04+00:00",
                           "geovisio:producer": "Tester", "geovisio:status": "ready",
                           "quality:horizontal_accuracy": 4.0,
                           "pers:interior_orientation": {"camera_manufacturer": "Acme", "camera_model": "One",
                                                         "field_of_view": 70}},
            "links": [{"rel": "license", "href": "https://spdx.org/licenses/CC-BY-SA-4.0.html"},
                      {"rel": "via", "href": "https://panoramax.example"}],
            "assets": {name: {"href": f"https://panoramax.example/{identifier}/{name}.jpg"}
                       for name in ("thumb", "sd", "hd")}}


def test_street_imagery_catalogue_licences_and_positions(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "street")
    pages = {
        "first": {"features": [feature("a", 16.3702, 48.2072), feature("b", 16.3705, 48.2074, "proprietary"),
                               feature("c", 16.3708, 48.2076, heading=None)],
                  "links": [{"rel": "next", "href": "https://api.panoramax.xyz/api/search?page=2"}]},
        "second": {"features": [feature("a", 16.3702, 48.2072), feature("d", 16.3710, 48.2077)], "links": []},
    }
    downloads = []

    def respond(request, timeout):
        url = request.full_url
        if url.startswith("https://api.panoramax.xyz/api/search"):
            return Response(json.dumps(pages["second" if "page=2" in url else "first"]).encode())
        downloads.append(url)
        if "/d/" in url:
            raise urllib.error.URLError("instance offline")
        return Response(jpeg((120, 120, 120), (64, 48)))

    monkeypatch.setattr("urllib.request.urlopen", respond)
    catalogue, report = download_street_imagery(project, VIENNA, lambda: None, size="sd")
    assert report["pictures"] == 3 and report["downloaded"] == 2 and report["failed"] == 1
    assert report["skipped_licence"] == 1 and report["licences"] == ["CC-BY-SA-4.0"]
    # The offline instance is tried three times (two retries), the others once.
    assert sorted(downloads) == [f"https://panoramax.example/{name}/sd.jpg" for name in "acddd"]
    stored = json.loads(catalogue.read_text())
    assert {item["id"]: bool(item["image"]) for item in stored["items"]} == {"a": True, "c": True, "d": False}
    assert stored["items"][0]["camera"] == "Acme One"
    # A second run reuses the downloaded images.
    downloads.clear()
    download_street_imagery(project, VIENNA, lambda: None, size="sd")
    assert downloads == ["https://panoramax.example/d/sd.jpg"] * 3
    pictures = merge_catalogues(project, [project.relative(catalogue)])
    assert [picture["id"] for picture in pictures] == ["a", "c"]
    project.mutate_settings(lambda settings: settings.update(crs="EPSG:31256", origin=[0.0, 340000.0, 0.0]))
    positions = photo_positions(pictures, project.settings(), None)
    assert positions.shape == (2, 4)
    assert np.isnan(positions[1, 3]) and positions[0, 3] == pytest.approx(np.pi / 2)
    assert np.isnan(positions[:, 2]).all()
    with pytest.raises(ValueError, match="smaller area"):
        download_street_imagery(project, [16.2, 48.1, 16.5, 48.3], lambda: None)


def test_orthophoto_download_retries_and_resumes(tmp_path, monkeypatch):
    """Timeouts are retried; tiles that still fail end the job with a clear message, and a retry
    downloads only those, reusing every tile that arrived."""
    from terrablender.geo import Region
    from terrablender.tiles import tile_window

    project = Project.create(tmp_path / "ortho")
    attempts, state = {}, {"dead": None, "offline": False}

    def respond(request, timeout):
        url = request.full_url
        attempts[url] = attempts.get(url, 0) + 1
        if state["offline"] or url == state["dead"]:
            raise urllib.error.URLError(TimeoutError("timed out"))
        if attempts[url] == 1:
            raise urllib.error.URLError(TimeoutError("timed out"))     # every tile fails once
        if attempts[url] == 2 and url.endswith("0.jpeg"):
            raise urllib.error.HTTPError(url, 503, "Busy", {"Retry-After": "0"}, None)
        return Response(jpeg((0, 120, 200)))

    monkeypatch.setattr("urllib.request.urlopen", respond)
    path, provenance = download_orthophoto(project, VIENNA, "basemap-at", lambda: None, max_pixels=1024)
    assert provenance["missing_tiles"] == 0 and path.is_file()

    # A tile that keeps timing out: the rest is downloaded and cached, the error names host and cause.
    other = tmp_path / "other"
    project = Project.create(other)
    attempts.clear()
    state["dead"] = sorted(f"https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/19/{y}/{x}.jpeg"
                           for x, y in tile_window(Region(*VIENNA), 19).tiles)[0]
    with pytest.raises(ConnectionError, match=r"1 of \d+ orthophoto tiles could not be downloaded from "
                                              r"mapsneu.wien.gv.at \(timed out: 1\).*retry the job"):
        download_orthophoto(project, VIENNA, "basemap-at", lambda: None, max_pixels=1024)
    assert attempts[state["dead"]] == 3
    state["dead"] = None
    before = dict(attempts)
    download_orthophoto(project, VIENNA, "basemap-at", lambda: None, max_pixels=1024)
    fetched_again = [url for url in attempts if attempts[url] != before.get(url, 0)]
    assert len(fetched_again) == 1

    # Offline: the download stops early instead of waiting for every tile.
    project = Project.create(tmp_path / "offline")
    attempts.clear()
    state["offline"] = True
    with pytest.raises(ConnectionError, match="could not be reached"):
        download_orthophoto(project, [16.36, 48.20, 16.38, 48.21], "basemap-at", lambda: None, max_pixels=4096)
    assert len(attempts) <= 16
