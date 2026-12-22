"""Turns the active placement plan and the asset library into concrete object positions.

``resolve`` is deterministic: the same plan, library and terrain always give the same placement, and adding an
asset to the library only changes the share of objects that the new asset takes over. The result is one folder
with the arrays that both Blender and the output view read, so the two always agree.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from .library import library_assets, preview_mesh
from .project import Project, write_json
from .terrain import game_grid, heights_at, load_grid

PLACEMENT_PREFIX = "placement:"
AUTO, NONE = "auto", "none"


def number(*parts) -> int:
    """A stable pseudo-random integer for these identities."""
    return int.from_bytes(hashlib.blake2b("\0".join(map(str, parts)).encode(), digest_size=8).digest(), "big")


def fraction(*parts) -> float:
    return number(*parts) / 2 ** 64


def choose(item: dict, candidates: list[dict]) -> dict:
    """The asset for one object. Each object ranks the assets by its own fixed order, so a new asset only takes
    over the objects that rank it first and all others keep theirs."""
    wanted = item["detail"].get("leaf_type")
    if wanted:
        matching = [asset for asset in candidates if asset["settings"].get("traits", {}).get("leaf_type") == wanted]
        candidates = matching or candidates
    return max(candidates, key=lambda asset: number(item["id"], asset["id"]))


def active_plan(project: Project) -> str | None:
    return (project.state("active_plan") or {}).get("plan")


def plan_items(project: Project, plan_id: str, removed: bool = False) -> list[dict]:
    with project.connect() as connection:
        rows = connection.execute("SELECT * FROM placements WHERE plan_id = ?" + ("" if removed else " AND removed = 0")
                                  + " ORDER BY id", (plan_id,)).fetchall()
    return [{**dict(row), "detail": json.loads(row["detail"])} for row in rows]


def resolve(project: Project) -> dict | None:
    """The placement of the active plan, written to ``assets/placements`` when it changed."""
    plan_id = active_plan(project)
    if not plan_id:
        return None
    with project.connect() as connection:
        plan = connection.execute("SELECT name, options FROM plans WHERE id = ?", (plan_id,)).fetchone()
    if not plan:
        return None
    mapping = json.loads(plan["options"]).get("assets", {})
    assets = {asset["id"]: asset for asset in library_assets(project)}
    by_category: dict[str, list] = {}
    for asset in assets.values():
        by_category.setdefault(asset["category"], []).append(asset)
    chosen, missing = [], {}
    for item in plan_items(project, plan_id):
        asset = assets.get(item["asset_id"]) if item["asset_id"] else None
        if asset is None:
            rule = mapping.get(item["category"], AUTO)
            if rule == NONE:
                continue
            candidates = by_category.get(item["category"], []) if rule == AUTO else \
                [assets[identity] for identity in rule if identity in assets]
            if not candidates:
                missing[item["category"]] = missing.get(item["category"], 0) + 1
                continue
            asset = choose(item, candidates)
        chosen.append((item, asset))
    used = sorted({asset["id"] for _, asset in chosen})
    index = {identity: position for position, identity in enumerate(used)}
    xy = np.array([(item["x"], item["y"]) for item, _ in chosen], np.float64).reshape(-1, 2)
    z = np.full(len(xy), np.nan)
    for grid in (game_grid(project), load_grid(project)):
        open_ = np.isnan(z)
        if grid and open_.any():
            z[open_] = heights_at(xy[open_, 0], xy[open_, 1], grid)
    grounded = np.isfinite(z)
    sizes = np.empty(len(chosen))
    for position, (item, asset) in enumerate(chosen):
        # A known height, else a known crown width, sets the size; the shape of the asset stays.
        height, crown = item["detail"].get("height_m"), item["detail"].get("crown_m")
        width, depth, tall = asset["settings"].get("model", {}).get("size_m", [0, 0, 0])
        if height and tall > 0:
            sizes[position] = np.clip(height / tall, 0.2, 5)
        elif crown and width + depth > 0:
            sizes[position] = np.clip(2 * crown / (width + depth), 0.3, 3)
        else:
            sizes[position] = item["size"]
    arrays = {"asset": np.array([index[asset["id"]] for _, asset in chosen], np.int32),
              "position": np.column_stack([xy, np.where(grounded, z, 0.0)]).astype(np.float64),
              "heading": np.array([item["heading"] + item["turn"] for item, _ in chosen], np.float64),
              "scale": sizes, "ids": np.array([item["id"] for item, _ in chosen], dtype=np.str_)}
    listed = [{key: assets[identity][key] for key in ("id", "name", "category", "version", "path")} for identity in used]
    digest = hashlib.sha256(json.dumps([plan_id, [(entry["id"], entry["version"], entry["name"]) for entry in listed]]).encode())
    for name in sorted(arrays):
        digest.update(arrays[name].tobytes())
    version = digest.hexdigest()[:24]
    directory = project.file(f"assets/placements/{version}")
    record = {"version": version, "path": project.relative(directory), "plan": plan_id, "plan_name": plan["name"],
              "count": len(chosen), "assets": listed, "missing": missing, "ungrounded": int((~grounded).sum())}
    if not (directory / "placement.json").is_file():
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "placement.npz", **arrays)
        write_json(directory / "placement.json", record)
    return record


class InstancedAsset:
    """All placed copies of one library asset in the output view."""

    kind = "instances"
    building_id = None
    colors = ()
    INSTANCE = np.dtype([("place", "f4", 4), ("heading", "f4"), ("number", "u4")])
    MIN_PIXELS = 1.2                # smaller objects are not drawn
    SOFTWARE_INSTANCES = 150

    def __init__(self, triangles, colors, positions, headings, scales, ids):
        first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        normals = np.cross(first, second)
        lengths = np.linalg.norm(normals, axis=1)
        shade = np.clip(0.74 + 0.30 * (normals @ np.array([-0.35, -0.45, 0.82], np.float32))
                        / np.where(lengths > 0, lengths, 1), 0.5, 1.0)
        self.shaded = np.clip(colors * shade[:, None], 0, 255).astype(np.uint8)
        self.shapes = triangles
        self.triangles = np.concatenate([triangles, np.repeat(self.shaded[:, None, :] / 255, 3, axis=1)], axis=2) \
            .astype(np.float32)
        self.vertices = np.asarray(positions, np.float64)
        self.radius = float(np.linalg.norm(triangles.reshape(-1, 3), axis=1).max()) if len(triangles) else 1.0
        self.instances = np.empty(len(positions), self.INSTANCE)
        self.instances["place"][:, :3] = positions
        self.instances["place"][:, 3] = scales
        self.instances["heading"] = headings
        self.instances["number"] = np.arange(len(positions))
        self.identities = [PLACEMENT_PREFIX + identity for identity in ids]
        self.numbers = {identity: position for position, identity in enumerate(self.identities)}

    def __len__(self):
        return len(self.instances)

    def selected_number(self, selected) -> int:
        return next((self.numbers[identity] for identity in selected if identity in self.numbers), 0xffffffff)

    def visible(self, camera, focal: float) -> np.ndarray:
        """The instances in front of the camera that are large enough to see."""
        forward, _, _ = camera.basis()
        relative = self.vertices - (camera.x, camera.y, camera.z)
        depth = relative @ forward
        size = self.radius * self.instances["place"][:, 3]
        distance = np.maximum(np.linalg.norm(relative, axis=1), 0.1)
        return self.instances[(depth > -size) & (2 * size * focal / distance > self.MIN_PIXELS)]

    def nearest(self, camera):
        """Triangles, colours and identities of the closest instances, for the painter fallback."""
        distance = np.linalg.norm(self.vertices - (camera.x, camera.y, camera.z), axis=1)
        chosen = np.argsort(distance)[:self.SOFTWARE_INSTANCES]
        s, c = np.sin(self.instances["heading"][chosen]), np.cos(self.instances["heading"][chosen])
        turn = np.zeros((len(chosen), 3, 3))
        turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1], turn[:, 2, 2] = c, s, -s, c, 1
        points = np.einsum("nij,tkj->ntki", turn, self.shapes) * self.instances["place"][chosen, 3][:, None, None, None]
        points += self.vertices[chosen][:, None, None, :]
        return (points.reshape(-1, 3, 3), np.tile(self.shaded, (len(chosen), 1)),
                [self.identities[index] for index in chosen for _ in range(len(self.shapes))])


def load_instances(project: Project, record: dict) -> list[InstancedAsset]:
    with np.load(project.file(record["path"]) / "placement.npz", allow_pickle=False) as arrays:
        data = {name: arrays[name] for name in arrays.files}
    result = []
    for index, asset in enumerate(record["assets"]):
        chosen = data["asset"] == index
        triangles, colors = preview_mesh(project.file(asset["path"]))
        result.append(InstancedAsset(triangles, colors, data["position"][chosen], data["heading"][chosen],
                                     data["scale"][chosen], data["ids"][chosen].tolist()))
    return result
