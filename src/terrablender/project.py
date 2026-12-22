"""Portable project directories, their SQLite data, and job state."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


DIRECTORIES = (
    "data/elevation", "data/orthophotos", "data/osm", "data/citygml", "data/imported",
    "assets/buildings", "assets/terrain", "assets/roads", "assets/vegetation", "assets/library", "assets/placements",
    "cache", "output/textures", "output/tiles", "logs",
)
SCHEMA = """
CREATE TABLE sources (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, provider TEXT NOT NULL,
    path TEXT NOT NULL, metadata TEXT NOT NULL, imported TEXT NOT NULL
);
CREATE TABLE buildings (
    id TEXT PRIMARY KEY, external_id TEXT NOT NULL, name TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES sources(id), footprint TEXT NOT NULL,
    properties TEXT NOT NULL, surfaces TEXT, height REAL, height_source TEXT,
    active_version TEXT REFERENCES assets(version),
    minx REAL, miny REAL, maxx REAL, maxy REAL
);
CREATE INDEX building_minx ON buildings(minx);
CREATE INDEX building_source ON buildings(source_id);
CREATE INDEX building_span ON buildings((maxx - minx));
CREATE TABLE assets (
    version TEXT PRIMARY KEY, building_id TEXT NOT NULL REFERENCES buildings(id),
    source_id TEXT NOT NULL REFERENCES sources(id), path TEXT NOT NULL,
    settings TEXT NOT NULL, created TEXT NOT NULL
);
CREATE TABLE jobs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, building_id TEXT REFERENCES buildings(id),
    payload TEXT NOT NULL, state TEXT NOT NULL, progress TEXT NOT NULL DEFAULT '',
    device TEXT NOT NULL DEFAULT 'CPU', error TEXT,
    created TEXT NOT NULL, started TEXT, finished TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX job_state ON jobs(state);
CREATE INDEX job_building ON jobs(building_id);
CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE publication (
    slot INTEGER PRIMARY KEY CHECK (slot = 1), job_id TEXT NOT NULL REFERENCES jobs(id),
    payload TEXT NOT NULL
);
PRAGMA user_version = 2;
"""
# The asset library and its placement plans; also added to projects created before they existed.
LIBRARY_SCHEMA = """
CREATE TABLE IF NOT EXISTS library (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, version TEXT NOT NULL,
    path TEXT NOT NULL, settings TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL,
    removed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, options TEXT NOT NULL, report TEXT NOT NULL DEFAULT '{}',
    created TEXT NOT NULL, updated TEXT
);
CREATE TABLE IF NOT EXISTS placements (
    plan_id TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE, id TEXT NOT NULL, category TEXT NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, heading REAL NOT NULL, size REAL NOT NULL DEFAULT 1, source TEXT NOT NULL,
    confidence REAL NOT NULL, estimate INTEGER NOT NULL, detail TEXT NOT NULL DEFAULT '{}',
    removed INTEGER NOT NULL DEFAULT 0, asset_id TEXT, turn REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (plan_id, id)
) WITHOUT ROWID;
"""

JOB_LABELS = {
    "import_buildings": "Import buildings",
    "fetch_elevation": "Download elevation",
    "fetch_osm": "Download OpenStreetMap buildings",
    "fetch_orthophoto": "Download orthophoto",
    "fetch_street_imagery": "Download street imagery",
    "import_raster": "Import raster",
    "generate": "Generate building",
    "rebuild_terrain": "Resample elevation data",
    "fetch_map": "Download OpenStreetMap map data",
    "generate_terrain": "Generate terrain",
    "library_asset": "Create library asset",
    "update_plan": "Compile placement plan",
    "sync_scene": "Update Blender scene",
    "assemble": "Rebuild Blender scene",
}
TERMINAL_STATES = {"succeeded", "failed", "cancelled", "interrupted"}


DATABASE_VERSION = 2


def migrate_bounds(connection: sqlite3.Connection) -> None:
    """Version 2 stores footprint bounds so imports and area queries avoid reading every building."""
    from shapely.geometry import shape

    connection.execute("BEGIN IMMEDIATE")
    for column in ("minx", "miny", "maxx", "maxy"):
        connection.execute(f"ALTER TABLE buildings ADD COLUMN {column} REAL")
    rows = connection.execute("SELECT id, footprint FROM buildings").fetchall()
    connection.executemany("UPDATE buildings SET minx = ?, miny = ?, maxx = ?, maxy = ? WHERE id = ?",
                           [(*shape(json.loads(row[1])).bounds, row[0]) for row in rows])
    connection.execute("CREATE INDEX IF NOT EXISTS building_minx ON buildings(minx)")
    connection.execute("CREATE INDEX IF NOT EXISTS building_source ON buildings(source_id)")
    connection.execute(f"PRAGMA user_version = {DATABASE_VERSION}")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, data: Any) -> None:
    """Replace a JSON file after its complete new contents have been written."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False, prefix=".write-"
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Project:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()

    @classmethod
    def create(cls, path: str | Path, name: str | None = None) -> Project:
        project = cls(path)
        project.path.mkdir(parents=True, exist_ok=True)
        if any(project.path.iterdir()):
            raise ValueError("Choose an empty directory for a new project.")
        for directory in DIRECTORIES:
            (project.path / directory).mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(project.path / "project.db") as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA + LIBRARY_SCHEMA)
        write_json(project.path / "project.json", {
            "version": 1,
            "name": name or project.path.name,
            "created": now(),
            "crs": None,
            "origin": None,
            "region": None,
            "providers": {"buildings": "OpenStreetMap"},
            "cpu_workers": 2,
            "cuda_devices": [],
            "terrain_detail": "high",
            "generation": {
                "estimated_height": 9.0,
                "allow_estimates": False,
                "wall_color": "#b0a18c",
                "roof_color": "#66534c",
                "facade_details": False,
                "photo_facades": False,
            },
        })
        return project

    @classmethod
    def open(cls, path: str | Path) -> Project:
        path = Path(path).expanduser()
        project = cls(path.parent if path.name == "project.json" else path)
        if not (project.path / "project.db").is_file():
            raise ValueError("The selected directory does not contain a TerraBlender project.")
        if project.settings().get("version") != 1:
            raise ValueError("This project uses an unsupported format version.")
        with project.connect() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (1, DATABASE_VERSION):
                raise ValueError("This project uses an unsupported database version.")
            if version == 1:
                migrate_bounds(connection)
            connection.execute("CREATE INDEX IF NOT EXISTS building_span ON buildings((maxx - minx))")
            for statement in LIBRARY_SCHEMA.split(";"):
                connection.execute(statement)
        for directory in DIRECTORIES:
            (project.path / directory).mkdir(parents=True, exist_ok=True)
        # Before the terrain tool existed, imported rasters were built into the scene directly. That terrain
        # stays in the output until a new one is generated.
        terrain = project.state("terrain")
        if terrain and not project.state("game_terrain") and (project.path / terrain["path"] / "terrain.blend").is_file():
            project.set_state("game_terrain", {"path": terrain["path"], "options": None, "imported": True,
                                               "report": {"notes": ["Imported terrain from before the terrain tool"]}})
        return project

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path / "project.db", timeout=20)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def settings(self) -> dict:
        try:
            return json.loads((self.path / "project.json").read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ValueError("The selected directory does not contain project.json.") from error

    def mutate_settings(self, update) -> dict:
        # Serialize writes across the UI and import workers using the project database.
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            settings = self.settings()
            update(settings)
            write_json(self.path / "project.json", settings)
        return settings

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.path).as_posix()

    def file(self, relative_path: str) -> Path:
        path = (self.path / relative_path).resolve()
        if not path.is_relative_to(self.path):
            raise ValueError("A project file points outside the project directory.")
        return path

    def state(self, key: str, default: Any = None) -> Any:
        with self.connect() as connection:
            row = connection.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def revision(self) -> int:
        return self.state("view_revision", 0)

    def set_state(self, key: str, value: Any) -> None:
        with self.connect() as connection:
            connection.execute("INSERT OR REPLACE INTO state(key, value) VALUES (?, ?)", (key, json.dumps(value)))
            self.touch(connection)

    def pause_queue(self, paused: bool) -> None:
        with self.connect() as connection:
            connection.execute("INSERT OR REPLACE INTO state(key, value) VALUES ('queue_paused', ?)",
                               (json.dumps(paused),))

    @staticmethod
    def touch(connection: sqlite3.Connection) -> None:
        connection.execute("""
            INSERT INTO state(key, value) VALUES ('view_revision', '1')
            ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1
        """)

    BUILDING_QUERY = """
        SELECT {columns}, a.path AS asset_path, a.settings AS asset_settings,
               a.source_id AS asset_source, j.state AS job_state,
               j.error AS job_error, s.provider, s.metadata AS source_metadata
        FROM buildings b
        JOIN sources s ON s.id = b.source_id
        LEFT JOIN assets a ON a.version = b.active_version
        LEFT JOIN (SELECT building_id, MAX(rowid) AS latest FROM jobs
                   WHERE building_id IS NOT NULL GROUP BY building_id) l ON l.building_id = b.id
        LEFT JOIN jobs j ON j.rowid = l.latest
        {where}
        ORDER BY b.name, b.id
    """
    SUMMARY_COLUMNS = ("b.id, b.external_id, b.name, b.source_id, b.properties, b.height, b.height_source, "
                       "b.active_version, b.minx, b.miny, b.maxx, b.maxy, "
                       "b.surfaces IS NOT NULL AS has_surfaces")

    def buildings(self, where: str = "", parameters=(), columns: str = "b.*") -> list[dict]:
        """Full building rows, including footprints and measured surfaces."""
        with self.connect() as connection:
            rows = connection.execute(self.BUILDING_QUERY.format(columns=columns, where=where),
                                      parameters).fetchall()
        return [dict(row) for row in rows]

    def building_summaries(self) -> list[dict]:
        """Every building without its geometry, for lists, statuses and the scene index."""
        with self.connect() as connection:
            rows = connection.execute(self.BUILDING_QUERY.format(columns=self.SUMMARY_COLUMNS, where=""))
            return [dict(row) for row in rows]

    def building(self, building_id: str) -> dict | None:
        rows = self.buildings("WHERE b.id = ?", (building_id,))
        return rows[0] if rows else None

    def buildings_near(self, bounds, margin: float = 0.0, where: str = "", parameters=(),
                       columns: str = "b.*") -> list[dict]:
        """Full rows of buildings whose footprint bounds intersect bounds expanded by margin (project metres)."""
        west, south, east, north = bounds
        west, south, east, north = west - margin, south - margin, east + margin, north + margin
        with self.connect() as connection:
            # The expression index answers this without reading the building rows.
            span = connection.execute("SELECT MAX(maxx - minx) FROM buildings").fetchone()[0] or 0.0
        clause = ("WHERE b.minx BETWEEN ? AND ? AND b.maxx >= ? AND b.miny <= ? AND b.maxy >= ?"
                  + (f" AND ({where})" if where else ""))
        return self.buildings(clause, (west - span, east, west, north, south, *parameters), columns)

    def enqueue(self, kind: str, payload: dict, building_ids: list[str] | None = None) -> list[str]:
        if kind not in JOB_LABELS:
            raise ValueError(f"Unknown job kind {kind}.")
        if kind == "generate" and not building_ids:
            raise ValueError("Select at least one building.")
        jobs = []
        with self.connect() as connection:
            for building_id in dict.fromkeys(building_ids or [None]):
                job_id = uuid.uuid4().hex
                connection.execute("""
                    INSERT INTO jobs (id, kind, building_id, payload, state, created)
                    VALUES (?, ?, ?, ?, 'queued', ?)
                """, (job_id, kind, building_id, json.dumps(payload, allow_nan=False), now()))
                jobs.append(job_id)
            self.touch(connection)
        return jobs

    def request_sync(self) -> str | None:
        """Queue one update of the Blender scene, unless one is already waiting."""
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM jobs WHERE kind = 'sync_scene' AND state = 'queued'").fetchone():
                return None
            job_id = uuid.uuid4().hex
            connection.execute("INSERT INTO jobs (id, kind, payload, state, created) VALUES (?, 'sync_scene', '{}', "
                               "'queued', ?)", (job_id, now()))
            self.touch(connection)
        return job_id

    def jobs(self) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT j.*, b.name AS building_name FROM jobs j
                LEFT JOIN buildings b ON b.id = j.building_id ORDER BY j.rowid DESC
            """).fetchall()
        return [dict(row) for row in rows]

    def cancel(self, job_id: str) -> None:
        with self.connect() as connection:
            connection.execute("""
                UPDATE jobs SET state = 'cancelled', finished = ?, progress = 'Cancelled'
                WHERE id = ? AND state = 'queued'
            """, (now(), job_id))
            connection.execute("""
                UPDATE jobs SET cancel_requested = 1, progress = 'Cancelling'
                WHERE id = ? AND state = 'running'
            """, (job_id,))
            self.touch(connection)

    def retry(self, job_id: str) -> list[str]:
        with self.connect() as connection:
            job = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not job or job["state"] not in {"failed", "cancelled", "interrupted"}:
            raise ValueError("Only failed, cancelled or interrupted jobs can be retried.")
        return self.enqueue(job["kind"], json.loads(job["payload"]),
                            [job["building_id"]] if job["building_id"] else None)

    def set_region(self, bounds: list[float]) -> None:
        from .geo import Region

        region = Region(*bounds)
        self.mutate_settings(lambda data: data.update(region=region.values()))
        with self.connect() as connection:
            self.touch(connection)  # Views redraw the project area.
