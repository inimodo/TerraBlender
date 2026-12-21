import io
import json
import urllib.parse

import pytest

from terrablender import providers
from terrablender.geo import Region
from terrablender.project import Project
from terrablender.providers import download_osm, import_buildings, osm_cells


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def square(identity, lon, lat, size=0.0002):
    ring = [(lon, lat), (lon + size, lat), (lon + size, lat + size), (lon, lat + size), (lon, lat)]
    return {"type": "way", "id": identity, "tags": {"building": "yes", "height": "12"},
            "geometry": [{"lon": x, "lat": y} for x, y in ring]}


def overpass(monkeypatch, *, too_large=()):
    """Serve one building per queried cell plus one that every cell returns."""
    requests = []

    def respond(request, timeout):
        query = urllib.parse.parse_qs(request.data.decode())["data"][0]
        south, west, north, east = map(float, query.split('way["building"](')[1].split(")")[0].split(","))
        requests.append((west, south, east, north))
        if any(abs(west - w) < 1e-9 and abs(south - s) < 1e-9 and abs(east - e) < 1e-9 for w, s, e in too_large):
            return Response(json.dumps({"elements": [], "remark": "runtime error: Query timed out"}).encode())
        elements = [square(2 + len(requests), (west + east) / 2, (south + north) / 2),
                    square(1, 16.0, 48.0)]
        return Response(json.dumps({"elements": elements}).encode())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    monkeypatch.setattr(providers, "OSM_PAUSE_S", 0)
    return requests


def test_large_area_is_downloaded_in_cached_cells(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "osm")
    region = Region(16.30, 48.17, 16.40, 48.23)  # About 49 km², beyond a single Overpass query.
    cells = osm_cells(region)
    assert len(cells) == 4 * 4 and all(cell.area_km2() <= 4.5 for cell in cells)
    requests = overpass(monkeypatch)
    messages = []
    merged = download_osm(project, region, progress=messages.append)
    document = json.loads(merged.read_text())
    assert len(requests) == 16 and messages[-1].endswith("cell 16 of 16")
    # The building every cell returned is kept once.
    assert len(document["elements"]) == 17
    message = import_buildings(project, merged, osm=True, region=region)
    assert message.startswith("Imported 17 buildings from OpenStreetMap")
    # Cells are cached: a second download makes no requests and gives the same merge.
    assert download_osm(project, region) == merged and len(requests) == 16
    with pytest.raises(ValueError, match="up to 2,500 km²"):
        download_osm(project, Region(15.0, 47.0, 16.0, 48.0))


def test_large_area_job_imports_part_by_part_and_resumes(tmp_path, monkeypatch):
    """A 700 km² area (the user's CityGML project) is downloaded and imported in 10 km parts."""
    from terrablender.jobs import Worker

    project = Project.create(tmp_path / "large")
    region = Region(16.18, 48.12, 16.56, 48.32)          # about 28 × 22 km, 620 km²
    assert 400 < region.area_km2() < 2500
    parts = providers.osm_parts(region)
    assert len(parts) == 3 * 3
    requests = overpass(monkeypatch)
    # The first part fails after its cells were cached: the job fails, and its retry resumes.
    calls = {"n": 0}
    original = providers.import_buildings

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk briefly unavailable")
        return original(*args, **kwargs)

    monkeypatch.setattr("terrablender.jobs.import_buildings", flaky)
    project.enqueue("fetch_osm", {"bounds": region.values()})
    assert Worker(project).run_pending()
    job = project.jobs()[0]
    assert job["state"] == "failed"
    before = len(requests)
    imported = {row["external_id"] for row in project.buildings()}
    assert "way/1" in imported and len(imported) > 2
    project.retry(job["id"])
    assert Worker(project).run_pending()
    job = [row for row in project.jobs() if row["state"] == "succeeded"][0]
    assert "in 9 parts" in job["progress"]
    # Only the parts that were never downloaded made new requests; finished parts were not re-imported.
    cells = sum(len(osm_cells(part)) for part in parts)
    assert len(requests) == cells and len(requests) > before
    assert calls["n"] == 9 + 1
    # Every cell's own building plus the one shared building, each once.
    assert len(project.buildings()) == cells + 1
    assert project.settings()["crs"]


def test_dense_cell_is_split(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "dense")
    region = Region(16.37, 48.20, 16.38, 48.21)
    requests = overpass(monkeypatch, too_large=[(16.37, 48.20, 16.38)])
    merged = download_osm(project, region)
    assert len(requests) == 1 + 4
    assert len(json.loads(merged.read_text())["elements"]) == 5


def test_osm_and_measured_buildings_do_not_duplicate(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "mixed")
    measured = tmp_path / "measured.geojson"
    measured.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"id": "surveyed", "height": 15},
        "geometry": {"type": "Polygon", "coordinates": [[[16.37001, 48.20001], [16.37019, 48.20001],
                                                         [16.37019, 48.20019], [16.37001, 48.20019],
                                                         [16.37001, 48.20001]]]}}]}))
    document = {"elements": [square(10, 16.37, 48.20), square(11, 16.371, 48.20), square(12, 16.372, 48.20)]}
    first = tmp_path / "first.json"
    first.write_text(json.dumps(document))
    import_buildings(project, measured, licence="fixture")
    message = import_buildings(project, first, osm=True, region=Region(16.369, 48.199, 16.373, 48.201))
    assert "Imported 2 buildings" in message and "1 already present" in message
    assert sorted(row["external_id"] for row in project.buildings()) == ["surveyed", "way/11", "way/12"]
    # A later measured import replaces the OpenStreetMap footprint it covers.
    later = tmp_path / "later.geojson"
    later.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"id": "surveyed-2", "height": 9},
        "geometry": {"type": "Polygon", "coordinates": [[[16.371, 48.20], [16.3712, 48.20], [16.3712, 48.2002],
                                                         [16.371, 48.2002], [16.371, 48.20]]]}}]}))
    message = import_buildings(project, later, licence="fixture")
    assert "Replaced 1 overlapping OpenStreetMap" in message
    assert sorted(row["external_id"] for row in project.buildings()) == ["surveyed", "surveyed-2", "way/12"]
    # The same building in a neighbouring tile file is imported once.
    neighbour = tmp_path / "neighbour.geojson"
    neighbour.write_text(measured.read_text())
    message = import_buildings(project, neighbour, licence="fixture")
    assert message == "All 1 buildings are already present from other sources."


def test_busy_servers_are_waited_for_and_untrusted_ones_skipped(tmp_path, monkeypatch):
    """The user's failure: overpass-api.de 502, kumi an error page, mail.ru an untrusted certificate."""
    import ssl
    import urllib.error

    project = Project.create(tmp_path / "busy")
    region = Region(16.37, 48.20, 16.40, 48.22)        # 2 × 2 cells
    calls = []
    state = {"busy_rounds": 2}

    def respond(request, timeout):
        server = request.full_url.split("/")[2]
        calls.append(server)
        if server == "maps.mail.ru":
            raise urllib.error.URLError(ssl.SSLCertVerificationError(
                "certificate verify failed: self-signed certificate in certificate chain"))
        if server == "overpass.kumi.systems":
            return Response(b"<html><body><p><strong style=\"color:#FF0000\">Error</strong>: rate_limited</p>")
        if server == "lz4.overpass-api.de" and state["busy_rounds"] <= 0:
            state.setdefault("first_ok", len(calls) - 1)
            query = urllib.parse.parse_qs(request.data.decode())["data"][0]
            south, west, north, east = map(float, query.split('way["building"](')[1].split(")")[0].split(","))
            return Response(json.dumps({"elements": [square(len(calls), (west + east) / 2,
                                                            (south + north) / 2)]}).encode())
        if server == "z.overpass-api.de":
            state["busy_rounds"] -= 1
        raise urllib.error.HTTPError(request.full_url, 502, "Bad Gateway", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", respond)
    monkeypatch.setattr(providers, "OSM_PAUSE_S", 0)
    messages = []
    merged = download_osm(project, region, progress=messages.append)
    assert len(json.loads(merged.read_text())["elements"]) == len(osm_cells(region)) == 4
    assert any("retry 2 of 5" in message for message in messages)
    # The untrusted server was tried once, then skipped for the rest of the download.
    assert calls.count("maps.mail.ru") == 1
    # Once lz4 answered, it was asked first for every following cell.
    assert calls[state["first_ok"]:] == ["lz4.overpass-api.de"] * 4

    # When every server stays down, the job ends with a readable message once the waits run out.
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: (_ for _ in ()).throw(
        urllib.error.HTTPError(request.full_url, 502, "Bad Gateway", {}, None)))
    with pytest.raises(ValueError) as failure:
        download_osm(project, Region(16.30, 48.10, 16.33, 48.12))
    text = str(failure.value)
    assert "HTTP 502 (busy)" in text and "overloaded or unreachable" in text and "Geofabrik" in text
