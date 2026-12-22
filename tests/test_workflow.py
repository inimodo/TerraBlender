import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from terrablender.geo import Region
from terrablender.geometry import measured_surfaces
from terrablender.jobs import Worker, file_digest
from terrablender.project import Project
from terrablender.providers import import_buildings, metres, osm_features


def write_footprints(path):
    features = []
    for index in range(3):
        x = 500100 + 18 * index
        y = 5350100
        ring = [[x, y], [x + 10, y], [x + 10, y + 8], [x, y + 8], [x, y]]
        features.append({"type": "Feature", "id": f"source-{index}",
                         "properties": {"name": f"Building {index + 1}", "height": 12 if index < 2 else None,
                                        "addr:street": "Test Street"},
                         "geometry": {"type": "Polygon", "coordinates": [ring]}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    return path


@pytest.fixture
def project_with_buildings(tmp_path):
    project = Project.create(tmp_path / "city")
    source = write_footprints(tmp_path / "buildings.geojson")
    [job_id] = project.enqueue("import_buildings", {"path": str(source), "crs": "EPSG:32632", "licence": "Test fixture"})
    assert Worker(project).run_pending()
    job = next(row for row in project.jobs() if row["id"] == job_id)
    assert job["state"] == "succeeded", job["error"]
    return project, source


def test_project_persistence_and_stable_ids(project_with_buildings):
    project, source = project_with_buildings
    original = project.buildings()
    assert len(original) == 3
    assert project.settings()["crs"] == "EPSG:32632"
    assert json.loads(original[0]["source_metadata"])["licence"] == "Test fixture"
    assert len(list((project.path / "data/imported").glob("*.geojson"))) == 1
    reopened = Project.open(project.path / "project.json")
    import_buildings(reopened, source, source_crs="EPSG:32632", licence="Test fixture")
    assert [row["id"] for row in reopened.buildings()] == [row["id"] for row in original]


def test_cancel_and_retry(project_with_buildings):
    project, _ = project_with_buildings
    third = project.buildings()[2]
    [job_id] = project.enqueue("generate", {}, [third["id"]])
    project.cancel(job_id)
    assert project.jobs()[0]["state"] == "cancelled"
    [retry_id] = project.retry(job_id)
    Worker(project).run_pending()
    retry = next(row for row in project.jobs() if row["id"] == retry_id)
    assert retry["state"] == "failed"
    assert "No source height" in retry["error"]
    assert project.buildings()[2]["active_version"] is None


def test_queue_pause_survives_reopen(tmp_path):
    project = Project.create(tmp_path / "queued")
    source = write_footprints(tmp_path / "surfaces.geojson")
    project.pause_queue(True)
    project.enqueue("import_buildings", {"path": str(source), "crs": "EPSG:32632"})
    reopened = Project.open(project.path)
    assert Worker(reopened).run_pending()
    assert reopened.jobs()[0]["state"] == "queued"
    reopened.pause_queue(False)
    assert Worker(reopened).run_pending()
    assert reopened.jobs()[0]["state"] == "succeeded"
    assert len(reopened.buildings()) == 3


def test_provider_units_and_regions():
    assert metres("10' 6\"") == pytest.approx(3.2004)
    assert metres("9,5 m") == 9.5
    assert metres("approx. 50m") is None
    region = Region(179.99, -0.01, -179.99, 0.01)
    assert region.center == (-180, 0)
    assert len(region.parts()) == 2
    assert 4 < region.area_km2() < 6


def test_osm_relation_preserves_courtyard():
    def coordinates(points):
        return [{"lon": x, "lat": y} for x, y in points]

    outside = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    inside = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75), (0.25, 0.25)]
    buildings, skipped = osm_features({"elements": [{"type": "relation", "id": 71, "members": [
        {"type": "way", "ref": 1, "role": "outer", "geometry": coordinates(outside[:3])},
        {"type": "way", "ref": 2, "role": "outer", "geometry": coordinates(outside[2:])},
        {"type": "way", "ref": 3, "role": "inner", "geometry": coordinates(inside)},
    ]}]})
    assert skipped == 0
    assert buildings[0].external_id == "relation/71"
    assert buildings[0].geometry.area == pytest.approx(0.75)


def test_citygml_keeps_wall_and_roof_elevations(tmp_path):
    source = tmp_path / "buildings.gml"
    surfaces = {
        "GroundSurface": "500100 5350100 230 500110 5350100 230 500110 5350108 230 500100 5350108 230 500100 5350100 230",
        "RoofSurface": "500100 5350100 242 500110 5350100 242 500110 5350108 242 500100 5350108 242 500100 5350100 242",
        "WallSurface": "500100 5350100 230 500110 5350100 230 500110 5350100 242 500100 5350100 242 500100 5350100 230",
    }
    shell = "".join(f"""
        <bldg:{role}><gml:Polygon><gml:exterior><gml:LinearRing>
            <gml:posList>{points}</gml:posList>
        </gml:LinearRing></gml:exterior></gml:Polygon></bldg:{role}>
    """ for role, points in surfaces.items())
    source.write_text(f"""
        <bldg:Building gml:id="surveyed-1" srsName="EPSG:32632"
            xmlns:bldg="http://www.opengis.net/citygml/building/2.0" xmlns:gml="http://www.opengis.net/gml">
            {shell}
        </bldg:Building>
    """, encoding="utf-8")
    project = Project.create(tmp_path / "citygml")
    import_buildings(project, source, licence="Test fixture")
    [building] = project.buildings()
    mesh = measured_surfaces(json.loads(building["surfaces"]))
    assert building["external_id"] == "surveyed-1"
    assert set(mesh.roles) == {"wall", "roof", "ground"}
    assert sorted({point[2] for point in mesh.vertices}) == [230, 242]


@pytest.mark.skipif(not shutil.which("blender"), reason="Blender executable unavailable")
def test_blender_scene_terrain_and_independent_regeneration(project_with_buildings, tmp_path, monkeypatch):
    project, _ = project_with_buildings
    raster = tmp_path / "elevation.tif"
    with rasterio.open(raster, "w", driver="GTiff", width=16, height=16, count=1, dtype="float32",
                       crs="EPSG:32632", transform=from_origin(500050, 5350200, 10, 10)) as target:
        target.write(np.full((16, 16), 230, dtype=np.float32), 1)
    project.enqueue("import_raster", {"path": str(raster), "kind": "elevation"})
    additional = tmp_path / "second-dem.tif"
    with rasterio.open(additional, "w", driver="GTiff", width=16, height=16, count=1, dtype="float32",
                       crs="EPSG:32632", transform=from_origin(500210, 5350200, 10, 10)) as target:
        target.write(np.full((16, 16), 285, dtype=np.float32), 1)
    project.enqueue("import_raster", {"path": str(additional), "kind": "elevation"})
    photo = tmp_path / "orthoimage.tif"
    pixels = np.array([48, 96, 144], dtype=np.uint8)[:, None, None] * np.ones((3, 16, 16), dtype=np.uint8)
    with rasterio.open(photo, "w", driver="GTiff", width=16, height=16, count=3, dtype="uint8",
                       crs="EPSG:32632", transform=from_origin(500050, 5350200, 10, 10)) as target:
        target.write(pixels)
    project.enqueue("import_raster", {"path": str(photo), "kind": "orthoimage"})
    first, second, _ = project.buildings()
    jobs = project.enqueue("generate", {"options": {"facade_details": True}}, [first["id"], second["id"]])
    project.enqueue("generate_terrain", {"options": {"spacing": 2.0, "smoothing": "none", "buildings": "none", "chunk": 512}})
    assert Worker(project).run_pending()
    assert all(row["state"] == "succeeded" for row in project.jobs()), [row["error"] for row in project.jobs()]
    first, second, _ = Project.open(project.path).buildings()
    assert first["active_version"] == jobs[0]
    from terrablender.viewport import SceneLoader
    snapshot = SceneLoader().read(Project.open(project.path))
    # The two DEMs touch, so they form one seamless terrain surface.
    [terrain_mesh] = [mesh for mesh in snapshot.output if mesh.building_id is None]
    heights = set(np.round(terrain_mesh.vertices[:, 2] + project.settings()["origin"][2], 1))
    assert {230.0, 285.0} <= heights and terrain_mesh.texture is not None
    assert not snapshot.warnings
    first_path = project.file(first["asset_path"])
    second_path = project.file(second["asset_path"])
    second_hash = file_digest(second_path / "building.blend")
    assert json.loads(first["asset_settings"])["base_z"] == pytest.approx(230)
    assert (first_path / "building.glb").read_bytes()[:4] == b"glTF"
    [material_job] = project.enqueue("generate", {"stage": "materials", "options": {"wall_color": "#124668"}}, [first["id"]])
    Worker(project).run_pending()
    first_updated, second_updated, _ = project.buildings()
    assert first_updated["active_version"] == material_job, project.jobs()[0]["error"]
    assert second_updated["active_version"] == second["active_version"]
    assert file_digest(second_path / "building.blend") == second_hash
    old_meshes = json.loads((first_path / "preview.json").read_text())
    new_meshes = json.loads((project.file(first_updated["asset_path"]) / "preview.json").read_text())
    assert [mesh["vertices"] for mesh in new_meshes] == [mesh["vertices"] for mesh in old_meshes]
    assert any("#124668" in mesh["colors"] for mesh in new_meshes)
    scene_path = project.path / "output/city.blend"
    scene_hash = file_digest(scene_path)
    script = (
        'import bpy; s=bpy.context.scene; '
        'assert s["terrablender_crs"] == "EPSG:32632"; '
        'assert len([c for c in s.collection.children if c.get("terrablender_id")]) == 2; '
        'assert len([c for c in s.collection.children if c.get("terrablender_part") == "terrain"]) == 1; '
        'assert any(i.packed_file for i in bpy.data.images); '
        'assert sum(o.get("terrablender_part") == "details" for o in s.objects) == 2'
    )
    result = subprocess.run(["blender", "--background", "--threads", "2", str(scene_path),
                             "--python-exit-code", "1", "--python-expr", script],
                            capture_output=True, text=True, timeout=60,
                            env={**os.environ, "BLENDER_USER_RESOURCES": str(project.path / "cache/blender-user")})
    assert result.returncode == 0, result.stdout + result.stderr

    monkeypatch.setenv("TERRABLENDER_BLENDER", str(tmp_path / "missing-blender"))
    project.enqueue("generate", {"stage": "geometry"}, [first["id"]])
    Worker(project).run_pending()
    assert next(job for job in project.jobs() if job["kind"] == "generate")["state"] == "failed"
    assert file_digest(scene_path) == scene_hash
    assert project.buildings()[0]["active_version"] == material_job


def test_citygml_single_component_crs(tmp_path):
    project = Project.create(tmp_path / "town")
    source = tmp_path / "tile.gml"
    source.write_text("""
        <CityModel>
          <Envelope srsName="urn:ogc:def:crs,crs:EPSG::31256"/>
          <Building id="building-1"><GroundSurface><Polygon><exterior><LinearRing>
            <posList>4500 341000 4 4510 341000 4 4510 341010 4 4500 341010 4 4500 341000 4</posList>
          </LinearRing></exterior></Polygon></GroundSurface></Building>
        </CityModel>
    """, encoding="utf-8")
    import_buildings(project, source)
    [building] = project.buildings()
    assert json.loads(building["source_metadata"])["crs"] == "EPSG:31256"
    assert project.settings()["crs"] == "EPSG:32633"


def test_nonplanar_surface_preserves_vertices_when_projection_crosses():
    ring = [[0, 0, 4], [-0.01, 0.02, 4], [-0.005, 0.01, 2], [-3, -1, 0], [0, 0, 4]]
    mesh = measured_surfaces([{"role": "roof", "rings": [ring]}])
    assert set(mesh.vertices) == set(map(tuple, ring))
    assert mesh.roles == ["roof", "roof"]


def test_repeated_citygml_triangle_is_emitted_once():
    ring = [[0, 0, 4], [3, 0, 4], [3, 4, 4], [0, 0, 4]]
    mesh = measured_surfaces([{"role": "roof", "rings": [points]} for points in (ring, ring[::-1])])
    assert len(mesh.faces) == len(mesh.roles) == 1
