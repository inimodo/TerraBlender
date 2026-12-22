"""Persistent job execution and serialized Blender scene publication."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import sqlite3
import threading
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

from filelock import FileLock, Timeout

from . import generation
from .elevation_provider import download_elevation, ATTRIBUTION
from .generation import Blender, Cancelled
from .geo import Region, ensure_reference
from .imagery_provider import download_orthophoto
from .project import Project, now
from .providers import Endpoints, download_osm, import_buildings, osm_part_imported, osm_parts
from .street_imagery import download_street_imagery
from .terrain import detail_limits, import_raster, make_terrain, source_lists


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Jobs of these kinds run side by side; any other job runs alone.
PARALLEL_KINDS = {"generate", "import_buildings"}


def cpu_count() -> int:
    return max(1, os.cpu_count() or 1)


def count(pattern: str, message: str) -> int:
    found = re.search(pattern, message)
    return int(found.group(1)) if found else 0


class Worker:
    def __init__(self, project: Project):
        self.project = project
        self.scene_lock = threading.Lock()
        self.pool_lock = threading.Lock()
        self.pool = None

    def several_imports(self) -> bool:
        """Starting worker processes pays off only when more than one file is waiting."""
        if self.pool is not None:
            return True
        with self.project.connect() as connection:
            count = connection.execute("SELECT COUNT(*) FROM jobs WHERE kind = 'import_buildings' "
                                       "AND state IN ('queued', 'running')").fetchone()[0]
        return count > 1

    def process_pool(self):
        """Processes for CPU-heavy parsing, sized to the machine and shared by the running jobs."""
        with self.pool_lock:
            if self.pool is None:
                # Fresh interpreters: a forked child would inherit SQLite's lock state from other threads'
                # open connections, which can corrupt the database. Windows always starts processes this way.
                self.pool = ProcessPoolExecutor(max_workers=cpu_count(),
                                                mp_context=multiprocessing.get_context("spawn"))
            return self.pool

    def check_cancel(self, job_id: str) -> None:
        with self.project.connect() as connection:
            cancelled = connection.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if cancelled and cancelled[0]:
            raise Cancelled("Cancelled by the user.")

    def fetch_osm(self, job_id: str, region: Region, refresh: bool, check_cancel) -> str:
        """Download and import OpenStreetMap buildings, part by part for large areas.

        Each part is imported as soon as it is downloaded, so buildings appear while the rest is
        fetched, and the next part downloads while the current one imports (downloads themselves stay
        one request at a time). Parts already imported are skipped when an interrupted job is retried."""
        from concurrent.futures import ThreadPoolExecutor

        parts = osm_parts(region)
        endpoints = Endpoints()     # servers that answer are tried first for the following parts
        # One project CRS for the whole area, chosen from its centre rather than from the first part.
        ensure_reference(self.project, *region.center)
        imported = skipped = duplicates = empty = 0
        messages = []
        status = {"download": "", "import": ""}
        stopped = threading.Event()

        def show():
            try:
                self.job_progress(job_id, " · ".join(text for text in (status["import"], status["download"]) if text))
            except sqlite3.OperationalError:
                pass        # The database is busy with an import; the next update shows the progress.

        def label(index):
            return f"Part {index + 1} of {len(parts)} · " if len(parts) > 1 else ""

        def cancel_download():
            if stopped.is_set():
                raise Cancelled("The job stopped.")
            check_cancel()

        def download(index):
            def progress(message):
                status["download"] = label(index) + message
                show()
            path = download_osm(self.project, parts[index], refresh, cancel_download, progress, endpoints)
            status["download"] = ""
            return path

        with ThreadPoolExecutor(max_workers=1) as downloader:
            upcoming = downloader.submit(download, 0)
            try:
                for index in range(len(parts)):
                    path = upcoming.result()
                    check_cancel()
                    if index + 1 < len(parts):
                        upcoming = downloader.submit(download, index + 1)
                    if not refresh and osm_part_imported(self.project, path):
                        continue
                    status["import"] = f"{label(index)}Importing buildings"
                    show()
                    try:
                        message = import_buildings(self.project, path, osm=True, region=parts[index],
                                                   check_cancel=check_cancel)
                    except ValueError as error:
                        # Water, forest or fields: a part of a large area may have no buildings at all.
                        if len(parts) > 1 and ("no usable building" in str(error) or "No valid building" in str(error)):
                            empty += 1
                            continue
                        raise
                    finally:
                        status["import"] = ""
                    messages.append(message)
                    imported += count(r"Imported (\d+) buildings", message)
                    skipped += count(r"Skipped (\d+)", message)
                    duplicates += count(r"(\d+) already present", message) + count(r"All (\d+) buildings are already", message)
            finally:
                stopped.set()       # A download still running for a later part stops at its next check.
        if len(parts) == 1:
            return messages[0] if messages else "OpenStreetMap buildings for this area are already imported."
        summary = f"Imported {imported:,} buildings from OpenStreetMap in {len(parts)} parts. Skipped {skipped:,}."
        if duplicates:
            summary += f" {duplicates:,} already present from other sources."
        if empty:
            summary += f" {empty} parts had no buildings."
        return summary

    def job_progress(self, job_id: str, message: str) -> None:
        with self.project.connect() as connection:
            connection.execute("UPDATE jobs SET progress = ? WHERE id = ?", (message, job_id))

    def finish(self, job_id: str, state: str, message: str, error: str | None = None):
        with self.project.connect() as connection:
            connection.execute("""
                UPDATE jobs SET state = ?, progress = ?, error = ?, finished = ? WHERE id = ?
            """, (state, message, error, now(), job_id))
            self.project.touch(connection)

    def finalize_publication(self, job_id: str, payload: dict) -> None:
        asset = payload.get("asset")
        terrain = payload.get("terrain")
        with self.project.connect() as connection:
            if asset:
                connection.execute("INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?)", (
                    asset["version"], asset["building_id"], asset["source_id"], asset["path"],
                    json.dumps(asset["settings"]), now(),
                ))
                connection.execute("UPDATE buildings SET active_version = ? WHERE id = ?",
                                   (asset["version"], asset["building_id"]))
            if terrain:
                connection.execute("INSERT OR REPLACE INTO state(key, value) VALUES ('terrain', ?)",
                                   (json.dumps(terrain),))
            connection.execute("INSERT OR REPLACE INTO state(key, value) VALUES ('scene', ?)",
                               (json.dumps({"version": job_id, "path": "output/city.blend", "published": now()}),))
            connection.execute("""
                UPDATE jobs SET state = 'succeeded', progress = ?, finished = ? WHERE id = ?
            """, (payload["message"], now(), job_id))
            connection.execute("DELETE FROM publication WHERE job_id = ?", (job_id,))
            self.project.touch(connection)

    def recover_publication(self) -> None:
        with self.project.connect() as connection:
            row = connection.execute("SELECT * FROM publication WHERE slot = 1").fetchone()
        if row:
            payload = json.loads(row["payload"])
            pending = self.project.file(payload["pending"])
            output = self.project.file("output/city.blend")
            candidate = pending if pending.is_file() else output
            if not candidate.is_file() or file_digest(candidate) != payload["sha256"]:
                with self.project.connect() as connection:
                    connection.execute("DELETE FROM publication WHERE slot = 1")
                self.finish(row["job_id"], "failed", "Scene recovery failed", "The staged Blender scene is missing or damaged.")
                return
            if candidate == pending:
                pending.replace(output)
            self.finalize_publication(row["job_id"], payload)

    def publish(self, job: dict, blender: Blender, *, asset=None, terrain=None, message: str):
        job_id = job["id"]
        with self.scene_lock:
            self.check_cancel(job_id)
            with self.project.connect() as connection:
                if connection.execute("SELECT slot FROM publication").fetchone():
                    raise RuntimeError("Resolve the interrupted scene publication before assembling again.")
                assets = connection.execute("""
                    SELECT a.building_id, a.path, a.source_id FROM assets a
                    JOIN buildings b ON b.active_version = a.version ORDER BY a.building_id
                """).fetchall()
            versions = {row["building_id"]: dict(row) for row in assets}
            if asset:
                versions[asset["building_id"]] = asset
            current_terrain = terrain or self.project.state("terrain")
            files = [str(self.project.file(row["path"]) / "building.blend") for row in versions.values()]
            source_ids = {row["source_id"] for row in versions.values()}
            if current_terrain:
                files.append(str(self.project.file(current_terrain["path"]) / "terrain.blend"))
                for ids in source_lists(current_terrain["sources"]).values():
                    source_ids.update(ids)
            with self.project.connect() as connection:
                sources = {source_id: json.loads(connection.execute(
                    "SELECT metadata FROM sources WHERE id = ?", (source_id,)).fetchone()[0])
                    for source_id in sorted(source_ids)}
            pending = self.project.file(f"output/.pending-{job_id}.blend")
            self.job_progress(job_id, "Assembling Blender scene")
            blender.run("assemble", assets=files, output=str(pending), publication=job_id, sources=sources)
            record = {"asset": asset, "terrain": terrain, "pending": self.project.relative(pending),
                      "sha256": file_digest(pending), "message": message}
            with self.project.connect() as connection:
                updated = connection.execute("""
                    UPDATE jobs SET state = 'publishing', progress = 'Publishing scene'
                    WHERE id = ? AND state = 'running' AND cancel_requested = 0
                """, (job_id,))
                if not updated.rowcount:
                    pending.unlink(missing_ok=True)
                    raise Cancelled("Cancelled before scene publication.")
                connection.execute("INSERT INTO publication VALUES (1, ?, ?)", (job_id, json.dumps(record)))
            try:
                pending.replace(self.project.file("output/city.blend"))
            except OSError:
                # The previous canonical scene remains in place if replacement fails.
                with self.project.connect() as connection:
                    connection.execute("DELETE FROM publication WHERE job_id = ?", (job_id,))
                raise
            self.finalize_publication(job_id, record)

    def run_job(self, job: dict):
        job_id = job["id"]
        payload = json.loads(job["payload"])
        log_path = self.project.file(f"logs/{job_id}.log")

        def check_cancel():
            self.check_cancel(job_id)

        try:
            log_path.write_text(f"{now()}  {job['kind']}\n", encoding="utf-8")
            check_cancel()
            blender = Blender(self.project, job_id, check_cancel)
            match job["kind"]:
                case "fetch_osm":
                    message = self.fetch_osm(job_id, Region(*payload["bounds"]), payload.get("refresh", False),
                                             check_cancel)
                    self.finish(job_id, "succeeded", message)
                case "import_buildings":
                    self.job_progress(job_id, "Reading building data")
                    message = import_buildings(self.project, Path(payload["path"]), source_crs=payload.get("crs"),
                                               licence=payload.get("licence", ""),
                                               check_cancel=check_cancel, vertical=payload.get("vertical"),
                                               original_name=payload.get("filename"),
                                               pool=self.process_pool() if self.several_imports() else None)
                    self.finish(job_id, "succeeded", message)
                case "generate":
                    self.job_progress(job_id, "Generating building asset")
                    asset = generation.build(self.project, job, blender,
                                             lambda message: self.job_progress(job_id, message))
                    check_cancel()
                    self.publish(job, blender, asset=asset, message="Building and scene saved")
                case "import_raster" | "fetch_elevation" | "fetch_orthophoto":
                    if job["kind"] == "fetch_elevation":
                        self.job_progress(job_id, "Downloading elevation tiles")
                        path, attribution = download_elevation(self.project, payload["bounds"], check_cancel)
                        payload = {"kind": "elevation", "path": str(path), "attribution": attribution,
                                   "licence": ATTRIBUTION}
                    elif job["kind"] == "fetch_orthophoto":
                        self.job_progress(job_id, "Downloading orthophoto tiles")
                        _, pixel_limit = detail_limits(self.project.settings())
                        path, attribution = download_orthophoto(
                            self.project, payload["bounds"], payload.get("provider", "basemap-at"), check_cancel,
                            max_pixels=pixel_limit, custom=payload.get("custom"),
                            progress=lambda message: self.job_progress(job_id, message))
                        licence = attribution.pop("licence", None) or (
                            payload["custom"]["licence"] if payload.get("custom") else "")
                        payload = {"kind": "orthoimage", "path": str(path), "attribution": attribution,
                                   "licence": licence}
                    self.job_progress(job_id, "Aligning raster to project CRS")
                    source_id = import_raster(self.project, Path(payload["path"]), payload["kind"], payload.get("licence", ""),
                                              payload.get("bounds"), payload.get("attribution"))
                    previous = self.project.state("terrain", {"sources": {}})
                    sources = source_lists(previous["sources"])
                    existing = sources.get(payload["kind"], [])
                    sources[payload["kind"]] = [item for item in existing if item != source_id] + [source_id]
                    directory = self.project.file(f"assets/terrain/{job_id}")
                    directory.mkdir(exist_ok=True)
                    self.job_progress(job_id, "Resampling terrain")
                    geometry = make_terrain(self.project, directory, sources, source_id)
                    check_cancel()
                    self.job_progress(job_id, "Building Blender terrain")
                    blender.run("terrain", directory=str(directory), geometry=geometry)
                    record = {"path": self.project.relative(directory), "sources": sources, "coverage": geometry["coverage"]}
                    self.publish(job, blender, terrain=record, message="Terrain and scene saved")
                case "fetch_street_imagery":
                    self.job_progress(job_id, "Searching street imagery")
                    catalogue, report = download_street_imagery(
                        self.project, payload["bounds"], check_cancel, size=payload.get("size", "sd"),
                        progress=lambda message: self.job_progress(job_id, message))
                    previous = self.project.state("street_imagery", {"catalogues": []})
                    relative = self.project.relative(catalogue)
                    catalogues = [item for item in previous["catalogues"] if item != relative] + [relative]
                    self.project.set_state("street_imagery", {"catalogues": catalogues, "last": report})
                    message = f"{report['downloaded']} of {report['pictures']} photographs saved"
                    if report["failed"]:
                        message += f", {report['failed']} unavailable"
                    if report["skipped_licence"]:
                        message += f", {report['skipped_licence']} skipped (licence)"
                    self.finish(job_id, "succeeded", message)
                case "rebuild_terrain":
                    previous = self.project.state("terrain")
                    if not previous:
                        raise ValueError("Import an elevation raster or orthophoto first.")
                    sources = source_lists(previous["sources"])
                    directory = self.project.file(f"assets/terrain/{job_id}")
                    directory.mkdir(exist_ok=True)
                    self.job_progress(job_id, "Resampling terrain")
                    geometry = make_terrain(self.project, directory, sources)
                    check_cancel()
                    self.job_progress(job_id, "Building Blender terrain")
                    blender.run("terrain", directory=str(directory), geometry=geometry)
                    record = {"path": self.project.relative(directory), "sources": sources, "coverage": geometry["coverage"]}
                    self.publish(job, blender, terrain=record, message="Terrain rebuilt and scene saved")
                case "assemble":
                    self.publish(job, blender, message="Scene saved")
                case _:
                    raise ValueError(f"Unsupported job {job['kind']}.")
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"{now()}  Completed\n")
        except Cancelled as error:
            self.finish(job_id, "cancelled", "Cancelled", str(error))
        except Exception as error:
            with log_path.open("a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
            with self.project.connect() as connection:
                publication = connection.execute("SELECT job_id FROM publication WHERE slot = 1").fetchone()
            if publication and publication[0] == job_id:
                # Preserve the journal if the canonical scene was replaced but SQLite did not finish.
                raise
            self.finish(job_id, "failed", "Failed", str(error))

    def run_pending(self) -> bool:
        try:
            with FileLock(self.project.file("cache/worker.lock"), timeout=0):
                self.recover_publication()
                with self.project.connect() as connection:
                    interrupted = connection.execute("""
                        UPDATE jobs SET state = 'interrupted', finished = ?, progress = 'Worker stopped',
                                        error = 'The previous worker stopped before this job completed.'
                        WHERE state IN ('running', 'publishing')
                    """, (now(),))
                    if interrupted.rowcount:
                        self.project.touch(connection)
                try:
                    self.dispatch()
                finally:
                    if self.pool is not None:
                        self.pool.shutdown(cancel_futures=True)
                        self.pool = None
        except Timeout:
            return False
        return True

    def dispatch(self):
        generation_capacity = max(1, min(8, int(self.project.settings()["cpu_workers"])))
        # Imports wait on the process pool, so one thread per core keeps every core parsing.
        capacity = max(generation_capacity, cpu_count())
        with ThreadPoolExecutor(max_workers=capacity) as pool:
            running = {}
            while True:
                for future in list(running):
                    if future.done():
                        future.result()
                        del running[future]
                with self.project.connect() as connection:
                    job = connection.execute("SELECT * FROM jobs WHERE state = 'queued' ORDER BY rowid LIMIT 1").fetchone()
                    paused = connection.execute("SELECT value FROM state WHERE key = 'queue_paused'").fetchone()
                    if paused and json.loads(paused[0]):
                        job = None
                    limit = generation_capacity if job and job["kind"] == "generate" else capacity
                    same_building = job and job["building_id"] and any(
                        item["building_id"] == job["building_id"] for item in running.values())
                    compatible = job and (not running or (job["kind"] in PARALLEL_KINDS and all(
                        item["kind"] == job["kind"] for item in running.values())))
                    if job and len(running) < limit and not same_building and compatible:
                        claimed = connection.execute("""
                            UPDATE jobs SET state = 'running', started = ?, progress = 'Starting'
                            WHERE id = ? AND state = 'queued'
                        """, (now(), job["id"]))
                        if claimed.rowcount:
                            self.project.touch(connection)
                            connection.commit()
                            running[pool.submit(self.run_job, dict(job))] = dict(job)
                        continue
                if not running:
                    break
                wait(running, return_when=FIRST_COMPLETED)
