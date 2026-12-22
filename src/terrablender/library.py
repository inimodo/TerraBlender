"""The project's asset library: reusable objects such as cars, street lamps and trees.

Every saved change writes a new version folder (``assets/library/<id>/<version>``) with the Blender file, a GLB,
a preview mesh and its record, so earlier versions stay valid. The database row points to the current version.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import numpy as np

from .map_data import OBJECTS
from .project import Project, now, write_json

IMPORT_SUFFIXES = {".blend", ".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply"}
CATEGORIES = {**{key: label for key, (label, _) in OBJECTS.items()}, "other": "Other"}


def library_assets(project: Project, removed: bool = False) -> list[dict]:
    with project.connect() as connection:
        rows = connection.execute("SELECT * FROM library" + ("" if removed else " WHERE removed = 0")
                                  + " ORDER BY category, name, id").fetchall()
    return [{**dict(row), "settings": json.loads(row["settings"])} for row in rows]


def library_asset(project: Project, asset_id: str) -> dict | None:
    return next((asset for asset in library_assets(project, removed=True) if asset["id"] == asset_id), None)


def new_asset_id() -> str:
    return uuid.uuid4().hex


def update_asset(project: Project, asset_id: str, **changes) -> None:
    """Rename, recategorise, remove or restore an asset."""
    allowed = {"name", "category", "removed"}
    if set(changes) - allowed:
        raise ValueError("Only the name, category and removed flag can be changed directly.")
    with project.connect() as connection:
        for key, value in changes.items():
            connection.execute(f"UPDATE library SET {key} = ?, updated = ? WHERE id = ?", (value, now(), asset_id))
        project.touch(connection)


def preview_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(triangles N×3×3, colours N×3 as bytes) of an asset version."""
    with np.load(path / "preview.npz", allow_pickle=False) as arrays:
        return arrays["triangles"].astype(np.float32), arrays["colors"].astype(np.uint8)


def edit_file(project: Project, asset: dict) -> Path:
    """A working copy that can be changed in Blender; versions themselves are never edited in place."""
    directory = project.file(f"assets/library/{asset['id']}/edit")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "asset.blend"
    marker = directory / "version.json"
    current = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    if not path.is_file() or current.get("version") != asset["version"]:
        shutil.copy2(project.file(asset["path"]) / "asset.blend", path)
        write_json(marker, {"version": asset["version"], "saved": path.stat().st_mtime_ns})
    return path


def edited_assets(project: Project) -> list[dict]:
    """Assets whose working copy was saved in Blender since it was last taken over."""
    result = []
    for asset in library_assets(project):
        directory = project.path / "assets" / "library" / asset["id"] / "edit"
        path, marker = directory / "asset.blend", directory / "version.json"
        try:
            if path.stat().st_mtime_ns != json.loads(marker.read_text(encoding="utf-8"))["saved"]:
                result.append(asset)
        except (OSError, ValueError, KeyError):
            continue
    return result


def mark_taken(project: Project, asset_id: str, version: str, saved: int) -> None:
    write_json(project.file(f"assets/library/{asset_id}/edit/version.json"), {"version": version, "saved": saved})


def build_asset(project: Project, job: dict, blender, progress) -> dict:
    """Create a version from a template, a file, an AI mesh or the edited working copy."""
    payload = json.loads(job["payload"])
    asset_id = payload.get("asset_id") or new_asset_id()
    existing = library_asset(project, asset_id)
    name = (payload.get("name") or (existing or {}).get("name") or "Asset").strip()
    category = payload.get("category") or (existing or {}).get("category") or "other"
    if category not in CATEGORIES:
        raise ValueError(f"Unknown asset category {category!r}.")
    directory = project.file(f"assets/library/{asset_id}/{job['id']}")
    directory.mkdir(parents=True, exist_ok=True)
    mode = payload["mode"]
    settings = {**(existing or {}).get("settings", {}), "mode": mode}
    request, saved = {}, None
    if mode == "template":
        from .asset_templates import build_template

        progress("Building the model")
        geometry, colors, traits = build_template(payload["template"], payload.get("parameters", {}),
                                                  payload.get("colors", {}))
        request = {"geometry": geometry, "colors": colors}
        settings.update(template=payload["template"], parameters=payload.get("parameters", {}),
                        colors=payload.get("colors", {}), traits=traits, licence="Created with TerraBlender",
                        origin="Built-in template")
    elif mode in {"file", "edit", "adjust"}:
        if mode == "edit":
            source = project.file(f"assets/library/{asset_id}/edit/asset.blend")
            saved = source.stat().st_mtime_ns
            settings.update(edited=True)
        elif mode == "adjust":
            source = project.file(existing["path"]) / "asset.blend"         # turned or resized, otherwise unchanged
            settings["mode"] = existing["settings"].get("mode", mode)
        else:
            source = Path(payload["path"])
            if source.suffix.lower() not in IMPORT_SUFFIXES:
                raise ValueError("Import a .blend, .glb, .gltf, .fbx, .obj, .ply or .stl file.")
            settings = {"mode": mode, "origin": source.name, "licence": payload.get("licence") or
                        "Unspecified by the importer", "traits": payload.get("traits", {})}
        progress(f"Reading {source.name}")
        request = {"file": str(source), "height": payload.get("height"), "turn": payload.get("turn", 0.0),
                   "place": mode == "adjust" or mode == "file" and payload.get("place", True)}
    elif mode == "ai":
        from .asset_ai import create_mesh

        mesh, record = create_mesh(project, payload, directory, blender.check_cancel, progress, job["id"])
        request = {"file": str(mesh), "height": payload.get("height"), "turn": payload.get("turn", 0.0),
                   "place": True, "faces": payload.get("faces", 8000), "color": payload.get("color")}
        settings = {"mode": mode, "origin": record["model"], "licence": record["licence"], "traits": {}, "ai": record}
    else:
        raise ValueError(f"Unknown asset source {mode!r}.")
    blender.check_cancel()
    progress("Saving the Blender asset")
    blender.run("library", asset={"id": asset_id, "name": name, "category": category}, directory=str(directory),
                settings=settings, **request)
    for filename in ("asset.blend", "asset.glb", "preview.npz", "asset.json"):
        artifact = directory / filename
        if not artifact.is_file() or not artifact.stat().st_size:
            raise RuntimeError(f"Blender did not create {filename}.")
    settings["model"] = json.loads((directory / "asset.json").read_text(encoding="utf-8"))
    return {"id": asset_id, "name": name, "category": category, "version": job["id"],
            "path": project.relative(directory), "settings": settings, "saved": saved}


def save_asset(project: Project, connection, asset: dict) -> None:
    connection.execute("""
        INSERT INTO library(id, name, category, version, path, settings, created, updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET name = excluded.name, category = excluded.category, version = excluded.version,
            path = excluded.path, settings = excluded.settings, updated = excluded.updated
    """, (asset["id"], asset["name"], asset["category"], asset["version"], asset["path"],
          json.dumps(asset["settings"], ensure_ascii=False), now(), now()))
    if asset["saved"] is not None:
        mark_taken(project, asset["id"], asset["version"], asset["saved"])
