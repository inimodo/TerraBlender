import json
import sqlite3

import numpy as np

from terrablender.jobs import Worker
from terrablender.preview_cache import PreviewCache, cache_directory
from terrablender.project import Project


def write_tile(path, column, count=4):
    features = []
    for index in range(count):
        x = 500000 + 100 * column + 20 * index
        ring = [[x, 5350000], [x + 10, 5350000], [x + 10, 5350008], [x, 5350008], [x, 5350000]]
        features.append({"type": "Feature", "id": f"tile-{column}-{index}", "properties": {"height": 10 + index},
                         "geometry": {"type": "Polygon", "coordinates": [ring]}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def import_tiles(tmp_path, tiles=3):
    project = Project.create(tmp_path / "many")
    for column in range(tiles):
        project.enqueue("import_buildings", {"path": str(write_tile(tmp_path / f"tile-{column}.geojson", column)),
                                             "crs": "EPSG:32632", "licence": "fixture"})
    assert Worker(project).run_pending()
    assert all(row["state"] == "succeeded" for row in project.jobs()), [row["error"] for row in project.jobs()]
    return project


def test_parallel_imports_and_bounds_queries(tmp_path):
    project = import_tiles(tmp_path)
    assert len(project.buildings()) == 12
    with sqlite3.connect(project.path / "project.db") as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    target = next(row for row in project.buildings() if row["external_id"] == "tile-1-0")
    box = (target["minx"] + 1, target["miny"] + 1, target["minx"] + 2, target["miny"] + 2)
    near = project.buildings_near(box, columns="b.external_id")
    assert [row["external_id"] for row in near] == ["tile-1-0"]
    assert len(project.buildings_near(box, margin=300)) == 12
    # The same tile imported again is recognised as already present.
    project.enqueue("import_buildings", {"path": str(tmp_path / "tile-0.geojson"), "crs": "EPSG:32632"})
    Worker(project).run_pending()
    assert len(project.buildings()) == 12


def test_version_one_project_gains_bounds(tmp_path):
    project = import_tiles(tmp_path, tiles=1)
    with sqlite3.connect(project.path / "project.db") as connection:
        for index in ("building_minx", "building_span"):
            connection.execute(f"DROP INDEX {index}")
        for column in ("minx", "miny", "maxx", "maxy"):
            connection.execute(f"ALTER TABLE buildings DROP COLUMN {column}")
        connection.execute("PRAGMA user_version = 1")
    reopened = Project.open(project.path)
    first = reopened.buildings()[0]
    assert first["minx"] is not None and first["maxx"] - first["minx"] > 9
    box = (first["minx"] + 1, first["miny"] + 1, first["minx"] + 2, first["miny"] + 2)
    assert len(reopened.buildings_near(box)) == 1


def test_preview_cache_round_trip(tmp_path):
    project = import_tiles(tmp_path, tiles=2)
    summaries = project.building_summaries()
    cache = PreviewCache()
    try:
        triangles, owners, mismatch, warnings = cache.load(project, summaries, None)
        assert not warnings and len(triangles) == len(owners) > 0
        assert set(owners.tolist()) == set(range(len(summaries)))
        files = sorted(path.name for path in cache_directory(project).glob("*.npz"))
        assert len(files) == 3  # Two sources and their combined scene file.
        # A reload reads the cache and maps owners onto the summaries in their current order.
        again, owners_again, _, _ = cache.load(project, list(reversed(summaries)), None)
        assert np.array_equal(again, triangles)
        assert np.array_equal(owners_again, len(summaries) - 1 - owners)
    finally:
        cache.close()
