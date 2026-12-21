"""Cached, parallel source-view geometry for large projects.

The source view shows every imported building. Building those meshes is the slowest part of opening a large
project, so each building source (one imported file or download) gets its own compact triangle array, computed
in worker processes on all CPU cores and saved under ``cache/preview`` in the project. A source is recomputed
only when its buildings, its height reference or the terrain change, so reopening a project reads the saved
arrays instead of rebuilding a hundred thousand meshes.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import shape

from .geometry import approximate_footprint
from .heights import building_shift, ground_height, shifted, terrain_under, vertical_setting
from .project import Project
from .terrain import elevation_at, read_grid

CACHE_VERSION = 1
# Below this many buildings to compute, starting worker processes costs more than it saves.
PARALLEL_THRESHOLD = 3000
MISMATCH_SAMPLES = 50

_grids: dict = {}


def cache_directory(project: Project) -> Path:
    directory = project.file("cache/preview")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def source_key(source_id: str, metadata: str, ids: list[str], terrain: str | None) -> str:
    digest = hashlib.sha256()
    for part in (str(CACHE_VERSION), source_id, metadata or "", terrain or "", *sorted(ids)):
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()[:32]


def grid_for(terrain_directory: str | None):
    if not terrain_directory:
        return None
    if terrain_directory not in _grids:
        _grids.clear()  # One terrain at a time per process.
        _grids[terrain_directory] = read_grid(Path(terrain_directory))
    return _grids[terrain_directory]


def triangles(mesh_data: dict) -> np.ndarray:
    vertices = np.asarray(mesh_data["vertices"], dtype=np.float64)
    corners = [(face[0], face[i], face[i + 1]) for face in mesh_data["faces"] for i in range(1, len(face) - 1)]
    if not corners:
        return np.zeros((0, 3, 3), np.float32)
    return vertices[np.asarray(corners, dtype=np.intp)].astype(np.float32)


def build_source(project_path: str, source_id: str, terrain_directory: str | None, output: str) -> str:
    """Triangulate every building of one source and save the arrays. Runs in a worker process."""
    project = Project(project_path)
    grid = grid_for(terrain_directory)
    rows = project.buildings("WHERE b.source_id = ?", (source_id,),
                             columns="b.id, b.footprint, b.surfaces, b.height")
    ids, parts, owners, mismatch, failures = [], [], [], [], []
    for row in rows:
        try:
            footprint = shape(json.loads(row["footprint"]))
            sample = footprint.representative_point()
            base_z = elevation_at(sample.x, sample.y, grid) if grid else None
            building = row
            if row["surfaces"]:
                shift, _ = building_shift(row, grid)
                if shift:
                    building = {**row, "surfaces": json.dumps(shifted(json.loads(row["surfaces"]), shift))}
                elif grid and len(mismatch) < MISMATCH_SAMPLES and \
                        vertical_setting(row["source_metadata"])["mode"] == "source":
                    terrain = terrain_under(footprint, grid)
                    if terrain is not None:
                        mismatch.append(terrain - ground_height(json.loads(row["surfaces"])))
            mesh = triangles(approximate_footprint(building, base_z if base_z is not None else 0.0).data())
        except Exception as error:  # One damaged building must not hide the others.
            failures.append(f"{row['id']}: {error}")
            continue
        if not len(mesh):
            continue
        owners.append(np.full(len(mesh), len(ids), np.uint32))
        parts.append(mesh)
        ids.append(row["id"])
    target = Path(output)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as stream:
        np.savez(stream, ids=np.array(ids, dtype="U32"),
                 triangles=np.concatenate(parts) if parts else np.zeros((0, 3, 3), np.float32),
                 owners=np.concatenate(owners) if owners else np.zeros(0, np.uint32),
                 mismatch=np.array(mismatch, np.float64), failures=np.array(failures[:20], dtype=str))
        temporary = Path(stream.name)
    temporary.replace(target)
    return output


class PreviewCache:
    """Builds and loads the cached source geometry; owns a process pool sized to the machine."""

    def __init__(self):
        self.pool = None

    def executor(self):
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=max(1, os.cpu_count() or 1),
                                            mp_context=multiprocessing.get_context("spawn"))
        return self.pool

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None

    def load(self, project: Project, summaries: list[dict], terrain_directory: Path | None, progress=None):
        """Return (ids, triangles, owners, mismatch samples, warnings) for every building in summaries."""
        terrain = str(terrain_directory) if terrain_directory else None
        directory = cache_directory(project)
        by_source: dict[str, list[str]] = {}
        metadata: dict[str, str] = {}
        for row in summaries:
            by_source.setdefault(row["source_id"], []).append(row["id"])
            metadata[row["source_id"]] = row["source_metadata"]
        files = {source_id: directory / f"{source_key(source_id, metadata[source_id], ids, terrain)}.npz"
                 for source_id, ids in by_source.items()}
        missing = [source_id for source_id, path in files.items() if not path.is_file()]
        pending = sum(len(by_source[source_id]) for source_id in missing)
        if missing:
            if progress:
                progress(f"Preparing previews of {pending:,} buildings")
            arguments = [(str(project.path), source_id, terrain, str(files[source_id])) for source_id in missing]
            if pending >= PARALLEL_THRESHOLD and len(missing) > 1:
                futures = [self.executor().submit(build_source, *item) for item in arguments]
                for future in futures:
                    future.result()
            else:
                for item in arguments:
                    build_source(*item)
        index = {row["id"]: position for position, row in enumerate(summaries)}
        # One combined file per set of sources: reopening reads a single file instead of one per source.
        names = sorted(path.name for path in files.values())
        combined = directory / f"scene-{hashlib.sha256(json.dumps(names).encode()).hexdigest()[:32]}.npz"
        if not combined.is_file():
            ids, chunks, owner_chunks, mismatch, failures = [], [], [], [], []
            for path in files.values():
                with np.load(path, allow_pickle=False) as arrays:
                    if len(arrays["ids"]):
                        owner_chunks.append(arrays["owners"].astype(np.int64) + len(ids))
                        ids.extend(arrays["ids"].tolist())
                        chunks.append(arrays["triangles"])
                    mismatch.extend(arrays["mismatch"].tolist())
                    failures.extend(arrays["failures"].tolist())
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as stream:
                np.savez(stream, ids=np.array(ids, dtype="U32"),
                         triangles=np.concatenate(chunks) if chunks else np.zeros((0, 3, 3), np.float32),
                         owners=(np.concatenate(owner_chunks) if owner_chunks else np.zeros(0)).astype(np.uint32),
                         mismatch=np.array(mismatch, np.float64), failures=np.array(failures[:20], dtype=str))
                temporary = Path(stream.name)
            temporary.replace(combined)
        with np.load(combined, allow_pickle=False) as arrays:
            mapping = np.array([index.get(identity, -1) for identity in arrays["ids"].tolist()], dtype=np.int64)
            owners = mapping[arrays["owners"]] if len(mapping) else np.zeros(0, np.int64)
            keep = owners >= 0
            chunks = [arrays["triangles"][keep] if not keep.all() else arrays["triangles"]]
            owner_chunks = [owners[keep].astype(np.uint32)]
            mismatch = arrays["mismatch"].tolist()
            warnings = [f"Preview unavailable for building {item}" for item in arrays["failures"].tolist()]
        # Keep the cache to the current sources.
        current = {path.name for path in files.values()} | {combined.name}
        for stale in directory.glob("*.npz"):
            if stale.name not in current:
                stale.unlink(missing_ok=True)
        triangles_all = np.concatenate(chunks) if chunks else np.zeros((0, 3, 3), np.float32)
        owners_all = np.concatenate(owner_chunks) if owner_chunks else np.zeros(0, np.uint32)
        return triangles_all, owners_all, mismatch, warnings
