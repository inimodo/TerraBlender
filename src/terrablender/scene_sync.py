"""What ``output/city.blend`` should contain, compared with what it contains.

Each part of the scene (one building, the terrain, the placed assets) has a key and a version. An update only
exchanges the parts whose version changed, so it stays quick in large projects and leaves collections that the
user added to the file in place.
"""

from __future__ import annotations

import json

from .game_terrain import game_scale
from .project import Project
from .terrain import source_lists


def building_parts(project: Project) -> dict[str, dict]:
    with project.connect() as connection:
        rows = connection.execute("""
            SELECT a.building_id, a.version, a.path, a.source_id FROM assets a
            JOIN buildings b ON b.active_version = a.version ORDER BY a.building_id
        """).fetchall()
    return {f"building:{row['building_id']}": {"version": row["version"], "source": row["source_id"],
                                               "file": f"{row['path']}/building.blend"} for row in rows}


def desired_parts(project: Project, placement: dict | None) -> dict[str, dict]:
    parts = building_parts(project)
    terrain = project.state("game_terrain")
    if terrain:
        parts["terrain"] = {"version": terrain["path"], "file": f"{terrain['path']}/terrain.blend"}
    if placement and placement["count"]:
        parts["placement"] = {"version": placement["version"], "placement": placement["path"]}
    return parts


def manifest(parts: dict[str, dict], scale: float) -> dict:
    return {"scale": scale, "parts": {key: part["version"] for key, part in parts.items()}}


def source_records(project: Project, parts: dict[str, dict]) -> dict:
    """Metadata of every source used by the scene."""
    ids = {part["source"] for part in parts.values() if part.get("source")}
    terrain = project.state("terrain")
    if terrain and "terrain" in parts:
        for listed in source_lists(terrain["sources"]).values():
            ids.update(listed)
    with project.connect() as connection:
        rows = connection.execute("SELECT id, kind, metadata FROM sources").fetchall()
    return {row["id"]: json.loads(row["metadata"]) for row in rows
            if row["id"] in ids or (row["kind"] == "map" and ("terrain" in parts or "placement" in parts))}


def scene_is_current(project: Project) -> bool:
    """A quick check for opening a project: do buildings, terrain and scale match the published scene?"""
    scene = project.state("scene") or {}
    published = scene.get("manifest")
    parts = desired_parts(project, project.state("placement"))
    if not parts:
        return True
    return bool(published) and (project.path / "output" / "city.blend").is_file() \
        and published == manifest(parts, game_scale(project.settings()))
