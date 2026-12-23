"""Persistent job execution and serialized Blender scene publication."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import sqlite3
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

from filelock import FileLock, Timeout

from . import detection, game_terrain, generation, library, placement, placement_plan, scene_sync, segmentation
from .elevation_provider import download_elevation, ATTRIBUTION
from .generation import Blender, Cancelled
from .geo import Region, ensure_reference
from .imagery_provider import download_orthophoto
from .map_data import fetch_map
from .project import Project, now
from .providers import Endpoints, download_osm, import_buildings, osm_part_imported, osm_parts
from .street_imagery import download_street_imagery
from .terrain import detail_limits, import_raster, make_terrain, source_lists


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Jobs of these kinds run side by side; any other job runs alone.
PARALLEL_KINDS = {"generate", "import_buildings", "library_asset"}
# Scene updates wait until other work is done, but not longer than this, so a long queue still shows results.
SYNC_KIND = "sync_scene"
SYNC_WAIT_S = 45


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
            if "placement" in payload:
                connection.execute("INSERT OR REPLACE INTO state(key, value) VALUES ('placement', ?)",
                                   (json.dumps(payload["placement"]),))
            connection.execute("INSERT OR REPLACE INTO state(key, value) VALUES ('scene', ?)",
                               (json.dumps({"version": job_id, "path": "output/city.blend", "published": now(),
                                            "manifest": payload.get("manifest")}),))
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

    def activate(self, job_id: str, message: str, write) -> None:
        """Record a finished result and complete its job in one transaction, then update the Blender scene."""
        with self.project.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            updated = connection.execute("""
                UPDATE jobs SET state = 'succeeded', progress = ?, finished = ?
                WHERE id = ? AND state = 'running' AND cancel_requested = 0
            """, (message, now(), job_id))
            if not updated.rowcount:
                raise Cancelled("Cancelled before the result was saved.")
            write(connection)
            self.project.touch(connection)
        self.project.request_sync()

    def store_state(self, key: str, value):
        def write(connection):
            connection.execute("INSERT OR REPLACE INTO state(key, value) VALUES (?, ?)", (key, json.dumps(value)))
        return write

    def sync_scene(self, job: dict, blender: Blender, rebuild: bool = False) -> None:
        """Bring output/city.blend up to date with the generated terrain, buildings and placed assets."""
        job_id = job["id"]
        with self.scene_lock:
            self.check_cancel(job_id)
            with self.project.connect() as connection:
                if connection.execute("SELECT slot FROM publication").fetchone():
                    raise RuntimeError("Resolve the interrupted scene publication before updating the scene again.")
            self.job_progress(job_id, "Placing assets")
            placed = placement.resolve(self.project)
            parts = scene_sync.desired_parts(self.project, placed)
            scale = game_terrain.game_scale(self.project.settings())
            wanted = scene_sync.manifest(parts, scale)
            output = self.project.file("output/city.blend")
            published = (self.project.state("scene") or {}).get("manifest")
            if not parts and not output.is_file():
                self.activate_quietly(job_id, "Nothing to write yet: create the terrain, generate a building or place assets", placed)
                return
            if published == wanted and output.is_file() and not rebuild:
                self.activate_quietly(job_id, "The Blender scene is up to date", placed)
                return
            before = (published or {}).get("parts", {})
            changed = [key for key, version in wanted["parts"].items() if before.get(key) != version]
            removed = [key for key in before if key not in wanted["parts"]]
            incremental = bool(published) and output.is_file() and not rebuild
            pending = self.project.file(f"output/.pending-{job_id}.blend")
            self.job_progress(job_id, f"Updating {len(changed):,} of {len(parts):,} scene parts" if incremental
                              else f"Building the scene from {len(parts):,} parts")
            blender.run("sync", base=str(output) if incremental else None, output=str(pending), publication=job_id, scale=scale,
                        sources=scene_sync.source_records(self.project, parts),
                        parts=[{"key": key, "version": part["version"],
                                "file": str(self.project.file(part["file"])) if part.get("file") else None,
                                "placement": self.placement_request(part) if part.get("placement") else None}
                               for key, part in parts.items()])
            message = "Blender scene updated · " + self.scene_summary(parts, placed, scale, len(removed))
            record = {"placement": placed, "manifest": wanted, "pending": self.project.relative(pending),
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
                self.replace_scene(pending, output)
            except OSError as error:
                # The previous scene remains in place if replacement fails.
                pending.unlink(missing_ok=True)
                with self.project.connect() as connection:
                    connection.execute("DELETE FROM publication WHERE job_id = ?", (job_id,))
                raise RuntimeError(f"output/city.blend could not be replaced; another program may be using it. {error}") from error
            self.finalize_publication(job_id, record)

    @staticmethod
    def replace_scene(pending: Path, output: Path) -> None:
        for attempt in range(5):
            try:
                pending.replace(output)
                return
            except PermissionError:
                if attempt == 4:        # Windows refuses while another program reads the file.
                    raise
                time.sleep(1)

    def activate_quietly(self, job_id: str, message: str, placed: dict | None) -> None:
        """Nothing changed in the scene: only the job and the placement record are written."""
        with self.project.connect() as connection:
            connection.execute("INSERT OR REPLACE INTO state(key, value) VALUES ('placement', ?)", (json.dumps(placed),))
        self.finish(job_id, "succeeded", message)

    def placement_request(self, part: dict) -> dict:
        directory = self.project.file(part["placement"])
        record = json.loads((directory / "placement.json").read_text(encoding="utf-8"))
        return {"arrays": str(directory / "placement.npz"), "plan": record["plan_name"],
                "assets": [{**asset, "file": str(self.project.file(asset["path"]) / "asset.blend")}
                           for asset in record["assets"]]}

    @staticmethod
    def scene_summary(parts, placed, scale, removed) -> str:
        buildings = sum(key.startswith("building:") for key in parts)
        listed = [text for text in ("terrain" if "terrain" in parts else "",
                                    f"{buildings:,} building{'s' if buildings != 1 else ''}" if buildings else "",
                                    f"{placed['count']:,} placed assets" if placed and placed["count"] else "") if text]
        text = ", ".join(listed) or "empty"
        if scale != 1:
            text += f" · scale {game_terrain.scale_text(scale)}"
        missing = sum((placed or {}).get("missing", {}).values())
        if missing:
            text += f" · {missing:,} planned objects have no library asset yet"
        return text + (f" · {removed:,} parts removed" if removed else "")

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

                    def write(connection):
                        connection.execute("INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?)", (
                            asset["version"], asset["building_id"], asset["source_id"], asset["path"],
                            json.dumps(asset["settings"]), now()))
                        connection.execute("UPDATE buildings SET active_version = ? WHERE id = ?",
                                           (asset["version"], asset["building_id"]))
                    self.activate(job_id, "Building saved", write)
                case "fetch_map":
                    message = fetch_map(self.project, Region(*payload["bounds"]), payload.get("refresh", False),
                                        check_cancel, lambda message: self.job_progress(job_id, message))
                    self.finish(job_id, "succeeded", message)
                case "generate_terrain":
                    options = game_terrain.terrain_options(self.project, payload.get("options"))
                    directory = self.project.file(f"assets/terrain/{job_id}")
                    directory.mkdir(exist_ok=True)
                    signature = game_terrain.signature(self.project, options)
                    if options["surface"] == "ground" and segmentation.installed()[0]:
                        device = segmentation.resolve_device(options["device"], self.project.settings().get("cuda_devices", []))
                        with self.project.connect() as connection:
                            connection.execute("UPDATE jobs SET device = ? WHERE id = ?",
                                               ("CPU" if device == "cpu" else f"GPU {device.split(':')[1]}", job_id))
                    geometry = game_terrain.generate(self.project, directory, options, check_cancel,
                                                     lambda message: self.job_progress(job_id, message))
                    self.job_progress(job_id, "Building the Blender terrain")
                    blender.run("terrain", directory=str(directory), geometry=geometry)
                    report = geometry["report"]
                    self.activate(job_id, " · ".join(["Terrain generated", report["layout"], *report["notes"]]),
                                  self.store_state("game_terrain", {
                                      "path": self.project.relative(directory), "options": options, "created": now(),
                                      "signature": signature, "report": report}))
                case "library_asset":
                    self.job_progress(job_id, "Preparing the asset")
                    item = library.build_asset(self.project, job, blender,
                                               lambda message: self.job_progress(job_id, message))
                    check_cancel()
                    size = item["settings"]["model"]["size_m"]
                    self.activate(job_id, f"{item['name']} saved · {size[0]:.2f} × {size[1]:.2f} × {size[2]:.2f} m · "
                                          f"{item['settings']['model']['faces']:,} faces",
                                  lambda connection: library.save_asset(self.project, connection, item))
                case "update_plan":
                    try:
                        message = placement_plan.compile_plan(self.project, payload["plan"], job_id, check_cancel,
                                                              lambda message: self.job_progress(job_id, message))
                    finally:
                        detection.release()
                    self.finish(job_id, "succeeded", message)
                    if placement.active_plan(self.project) == payload["plan"]:
                        self.project.request_sync()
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
                    record = {"path": self.project.relative(directory), "sources": sources, "coverage": geometry["coverage"]}
                    self.project.set_state("terrain", record)
                    self.finish(job_id, "succeeded", "Elevation saved" if payload["kind"] == "elevation" else "Orthophoto saved")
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
                    record = {"path": self.project.relative(directory), "sources": sources, "coverage": geometry["coverage"]}
                    self.project.set_state("terrain", record)
                    self.finish(job_id, "succeeded", "Elevation data resampled")
                case "sync_scene" | "assemble":
                    self.sync_scene(job, blender, rebuild=job["kind"] == "assemble")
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
            text = str(error)
            if isinstance(error, MemoryError):
                text = f"Not enough memory for this step. Close other programs or choose a smaller project area. {text}"
            self.finish(job_id, "failed", "Failed", text)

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
        with ThreadPoolExecutor(max_workers=capacity + 1) as pool:
            running = {}
            while True:
                for future in list(running):
                    if future.done():
                        future.result()
                        del running[future]
                job = self.claim(running, generation_capacity, capacity)
                if job:
                    running[pool.submit(self.run_job, job)] = job
                    continue
                if not running:
                    break
                wait(running, timeout=5, return_when=FIRST_COMPLETED)

    def claim(self, running: dict, generation_capacity: int, capacity: int) -> dict | None:
        """The next job that may start beside the running ones, marked as running."""
        others = [item for item in running.values() if item["kind"] != SYNC_KIND]
        with self.project.connect() as connection:
            paused = connection.execute("SELECT value FROM state WHERE key = 'queue_paused'").fetchone()
            if paused and json.loads(paused[0]):
                return None
            job = connection.execute("SELECT * FROM jobs WHERE state = 'queued' AND kind != ? ORDER BY rowid LIMIT 1",
                                     (SYNC_KIND,)).fetchone()
            sync = connection.execute("SELECT *, (julianday('now') - julianday(created)) * 86400 AS age FROM jobs "
                                      "WHERE state = 'queued' AND kind = ? ORDER BY rowid LIMIT 1", (SYNC_KIND,)).fetchone()
            syncing = len(others) < len(running)
            if sync and not syncing and ((not job and not others) or sync["age"] > SYNC_WAIT_S):
                chosen = sync
            else:
                if not job:
                    return None
                limit = generation_capacity if job["kind"] == "generate" else capacity
                same_building = job["building_id"] and any(item["building_id"] == job["building_id"] for item in others)
                compatible = not running or (job["kind"] in PARALLEL_KINDS and all(
                    item["kind"] == job["kind"] for item in others)) or (syncing and not others and job["kind"] != "assemble")
                if len(others) >= limit or same_building or not compatible:
                    return None
                chosen = job
            claimed = connection.execute("""
                UPDATE jobs SET state = 'running', started = ?, progress = 'Starting' WHERE id = ? AND state = 'queued'
            """, (now(), chosen["id"]))
            if not claimed.rowcount:
                return None
            self.project.touch(connection)
            return dict(chosen)
