"""Prepare individual building meshes and supervise background Blender processes."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path

from shapely.geometry import shape

from .geometry import extrusion, facade_panels, measured_surfaces
from .heights import building_shift, shifted
from .providers import structure_of
from .openings import (AI_METHOD, AI_THRESHOLD, OPENING_DEFAULTS, SCALE_SKIPPED, apply_openings, detect_openings,
                       opening_settings, openings_from_candidates, report as opening_report,
                       summary as opening_summary, wall_color, weld)
from . import balconies as balcony_module
from .balconies import BALCONY_DEFAULTS, attach_doors, balcony_geometry, balcony_settings, region_color
from .photo_facades import PHOTO_DEFAULTS, photo_settings, summary as photo_summary, texture_building
from .project import Project, write_json
from .system import NO_WINDOW, find_blender
from .terrain import elevation_at, load_grid


class Cancelled(RuntimeError):
    pass


def reference(project: Project) -> dict:
    settings = project.settings()
    return {key: settings[key] for key in ("name", "crs", "origin")}


class Blender:
    def __init__(self, project: Project, job_id: str, check_cancel):
        self.project = project
        self.job_id = job_id
        self.check_cancel = check_cancel
        self.log = project.file(f"logs/{job_id}.log")

    def run(self, operation: str, **payload):
        path = self.project.file(f"cache/{self.job_id}-{operation}.json")
        write_json(path, {"operation": operation, "reference": reference(self.project), **payload})
        executable = find_blender()
        if not executable:
            raise RuntimeError("Blender 4.3 or later is required. Install it or set TERRABLENDER_BLENDER "
                               "to the full path of the Blender executable.")
        resources = self.project.file("cache/blender-user")
        resources.mkdir(exist_ok=True)
        settings = self.project.settings()
        available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 2
        threads = max(1, min(4, available_cpus // settings["cpu_workers"]))
        args = [executable, "--background", "--factory-startup", "--threads", str(threads),
                "--python-exit-code", "1", "--python", str(Path(__file__).with_name("blender_worker.py")),
                "--", str(path)]
        variables = {**os.environ, "BLENDER_USER_RESOURCES": str(resources), "CUDA_VISIBLE_DEVICES": ""}
        with self.log.open("a", encoding="utf-8") as log:
            log.write(f"\nBlender {operation}\n")
            log.flush()
            with subprocess.Popen(args, cwd=self.project.path, env=variables, stdout=log,
                                  stderr=subprocess.STDOUT, creationflags=NO_WINDOW) as process:
                try:
                    while True:
                        self.check_cancel()
                        try:
                            code = process.wait(0.25)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                except BaseException:
                    process.terminate()
                    try:
                        process.wait(2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise
        if code:
            with self.log.open("rb") as log:
                log.seek(max(0, self.log.stat().st_size - 4000))
                tail = log.read().decode(errors="replace").splitlines()
            error = next((line for line in reversed(tail) if "Error:" in line or "Exception:" in line), "")
            raise RuntimeError(f"Blender {operation} failed with exit code {code}. {error}".strip())


STALE_GROUND_M = 1.5


def off_ground(project: Project, grid) -> dict | None:
    """Generated buildings that no longer stand on the elevation data, for example because it was added later."""
    if not grid:
        return None
    ids, largest = [], 0.0
    for row in project.buildings("WHERE b.active_version IS NOT NULL",
                                 columns="b.id, b.footprint, b.surfaces IS NOT NULL AS has_surfaces"):
        settings = json.loads(row["asset_settings"]) if row["asset_settings"] else {}
        if "base_z" not in settings:
            continue
        if row["has_surfaces"] and "Ground placed on the terrain" not in settings.get("elevation_source", ""):
            continue        # measured surfaces keep their own heights
        point = shape(json.loads(row["footprint"])).representative_point()
        ground = elevation_at(point.x, point.y, grid)
        if ground is not None and abs(ground - settings["base_z"]) > STALE_GROUND_M:
            ids.append(row["id"])
            largest = max(largest, abs(ground - settings["base_z"]))
    return {"ids": ids, "largest": largest} if ids else None


def generation_options(project: Project, building: dict, stage: str, changes: dict) -> dict:
    if stage not in {"all", "geometry", "materials", "details", "photos"}:
        raise ValueError("Choose a supported generation stage.")
    defaults = {"photo_facades": False, **PHOTO_DEFAULTS, **OPENING_DEFAULTS, **BALCONY_DEFAULTS, **project.settings()["generation"]}
    defaults.pop("stage", None)
    existing = json.loads(building["asset_settings"]) if building.get("asset_settings") else {}
    if stage in {"materials", "details"}:
        if not existing:
            raise ValueError("Generate the building geometry first.")
        fields = {"wall_color", "roof_color"} if stage == "materials" else {"facade_details"}
        options = {**existing, **{key: changes[key] for key in fields if key in changes}}
    else:
        options = {**defaults, **{key: value for key, value in existing.items() if key in defaults}, **changes}
        if stage == "photos":
            options["photo_facades"] = True
        footprint = shape(json.loads(building["footprint"]))
        sample = footprint.representative_point()
        grid = load_grid(project)
        elevation = elevation_at(sample.x, sample.y, grid)
        mesh_source = "CityGML surfaces" if building["surfaces"] else "Footprint extrusion with a flat roof"
        height = building["height"]
        height_source = building["height_source"]
        vertical_shift = 0.0
        if building["surfaces"]:
            vertical_shift, note = building_shift(building, grid)
            elevations = [point[2] for surface in json.loads(building["surfaces"])
                          for ring in surface["rings"] for point in ring]
            elevation = min(elevations) + vertical_shift
            height = max(elevations) - min(elevations)
            height_source = "Imported CityGML surface coordinates"
            elevation_source = "Imported CityGML surface coordinates" + (f" · {note}" if note else "")
        else:
            elevation_source = "Elevation raster" if elevation is not None else "Project datum plane (no DEM sample)"
            if not height:
                if not options["allow_estimates"]:
                    raise ValueError("No source height is available. Enable estimated height for this selection to generate it.")
                height = float(options["estimated_height"])
                height_source = "User-authorized estimated height"
        if not height or not math.isfinite(height) or not 0 < height <= 2000:
            raise ValueError("Building height must be greater than zero and at most 2,000 metres.")
        options.update(base_z=elevation if elevation is not None else 0.0, height=height, vertical_shift=vertical_shift,
                       height_source=height_source, mesh_source=mesh_source, elevation_source=elevation_source)
    options.update(photo_settings(options))
    options.update(opening_settings(options))
    options.update(balcony_settings(options))
    if structure_of(building["properties"]):
        options.update(openings="none", balconies="none", facade_details=False)     # Bridges have no windows.
    for field in ("wall_color", "roof_color"):
        if not re.fullmatch(r"#[\da-fA-F]{6}", options[field]):
            raise ValueError("Wall and roof colors must use the #RRGGBB format.")
    if options["mesh_source"] == "CityGML surfaces" and options["facade_details"]:
        if stage == "details":
            raise ValueError("Procedural façade details require a footprint extrusion.")
        options["facade_details"] = False
    return options


def photo_geometry(project, building, data, footprint, options, directory, check_cancel, progress=lambda message: None):
    """Add photographed façade materials and UVs to the mesh data; record what was used.
    Returns (data, options, façades, rectified textures by façade index)."""
    result = texture_building(project, building, data, footprint, options, directory, load_grid(project),
                              check_cancel, progress)
    report = result["report"]
    write_json(directory / "facade_photos.json", report)
    textured = report.get("textured_facades", [])
    options = {**options, "photo_report": {
        "summary": photo_summary(report), "textured_facades": len(textured), "facades": report["facades"],
        "photos": sorted(report.get("photos", {})), "report": project.relative(directory / "facade_photos.json"),
        "refined_poses": sum(1 for pose in report.get("photos", {}).values() if pose["refinement"]["accepted"]),
        "measured_tilts": sum(1 for pose in report.get("photos", {}).values() if "tilt" in pose["refinement"]),
    }}
    if "materials" in result:
        data = {**data, "roles": result["roles"], "face_uv": result["face_uv"], "materials": result["materials"]}
    return data, options, result.get("facades", []), result.get("textures", {})


PANE_BASES = {"glass": "window", "door": "door"}


def model_cache(project: Project) -> Path:
    """AI model weights live in the project, like every other download, and are reused."""
    path = project.path / "cache" / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def detect_all(project, facades, textures, settings, job_id=None, progress=lambda message: None):
    """Openings and balconies on every photographed façade: (openings, balconies, method, extras).

    AI segmentation falls back to image analysis when PyTorch, Transformers or the models are not
    available; the report says so, so a fallback is never mistaken for an AI result. Balconies need
    AI segmentation and are left out when it is unavailable."""
    count = f"{len(textures)} façade{'s' if len(textures) != 1 else ''}"
    sensitivity = settings["opening_sensitivity"]
    want_openings, want_balconies = settings["openings"] != "none", settings["balconies"] == "ai"
    extra = {}
    if settings["openings"] == "ai" or want_balconies:
        from . import segmentation

        try:
            ok, reason = segmentation.installed()
            if not ok:
                raise segmentation.Unavailable(reason)
            device = segmentation.resolve_device(settings["opening_device"], project.settings().get("cuda_devices", []))
            label = "CPU" if device == "cpu" else f"GPU {device.split(':')[1]}"
            if job_id:
                with project.connect() as connection:
                    connection.execute("UPDATE jobs SET device = ? WHERE id = ?", (label, job_id))
            progress(f"Loading window and door models on the {label}")
            model = segmentation.segmenter(device, model_cache(project), settings["opening_refine"], progress)
            prompt = segmentation.BALCONY_PROMPT if want_balconies else segmentation.PROMPT
            found, balconies, rejected, candidates = [], [], {}, 0
            for number, facade in enumerate([facade for facade in facades if facade.index in textures], 1):
                progress(f"Segmenting façade {number} of {len(textures)} on the {label}")
                rgba = textures[facade.index]
                proposals = model.detect(rgba[..., :3], AI_THRESHOLD[sensitivity], prompt=prompt)
                proposals = model.refine(rgba[..., :3], proposals)
                candidates += len(proposals)
                skipped = rejected.get(SCALE_SKIPPED, 0)
                if settings["openings"] == "ai":
                    found.extend(openings_from_candidates(
                        rgba, facade, [item for item in proposals if item.label != "balcony"], sensitivity,
                        rejected=rejected))
                elif want_openings:
                    found.extend(detect_openings(rgba, facade, sensitivity))
                if want_balconies and rejected.get(SCALE_SKIPPED, 0) == skipped:
                    balconies.extend(balcony_module.balconies_from_candidates(
                        rgba, facade, proposals, settings["balcony_depth_m"], rejected))
            if settings["openings"] == "ai":
                method = AI_METHOD.format(refine=" with outlines refined by SAM 2" if settings["opening_refine"] else "")
            else:
                from .openings import METHOD as method
            extra = {**segmentation.model_record(settings["opening_refine"], label, prompt),
                     "candidates": candidates, "rejected": rejected}
            return found, balconies, method, extra
        except segmentation.Unavailable as error:
            extra = {"fallback": f"AI segmentation unavailable, image analysis used instead: {error}"}
            if want_balconies:
                extra["balcony_note"] = "Balconies need AI segmentation, which is unavailable"
            progress("AI segmentation unavailable: using image analysis")
    found = []
    if want_openings:
        progress(f"Detecting windows and doors on {count}")
        for facade in facades:
            if facade.index in textures:
                found.extend(detect_openings(textures[facade.index], facade, sensitivity))
    from .openings import METHOD
    return found, [], METHOD, extra


def opening_geometry(project, data, options, directory, facades, textures, progress=lambda message: None,
                     job_id=None):
    """Detect windows, doors and balconies in the façade textures and build them into the mesh (LoD3)."""
    settings = {**opening_settings(options), **balcony_settings(options)}
    balconies, doors = [], 0
    if not textures:
        result = {"method": "", "estimate": True, "settings": settings, "facades_searched": 0, "detected": 0,
                  "windows": 0, "doors": 0, "facades_with_openings": 0, "openings": [],
                  "note": "No photographed façades: turn on façade photographs to detect openings"}
    else:
        found, balconies, method, extra = detect_all(project, facades, textures, settings, job_id, progress)
        # Windows behind a balcony railing are balcony doors reaching down to the slab.
        doors = attach_doors(found, balconies)
        progress(f"Cutting {len(found)} openings into the walls"
                 + (f" and adding {len(balconies)} balconies" if balconies else ""))
        materials = dict(data.get("materials") or {})
        cut, built = apply_openings(data, facades, found, settings["opening_depth_m"], materials)
        by_index = {facade.index: facade for facade in facades}
        photo_roles = {}
        for role in materials:
            if role.startswith("facade-") and role.count("-") == 1:
                photo_roles[int(role.split("-")[1])] = role
        if balconies:
            extra_geometry = balcony_geometry(facades, balconies, photo_roles)
            offset = len(cut["vertices"])
            cut = weld({"vertices": cut["vertices"] + extra_geometry["vertices"],
                        "faces": cut["faces"] + [[index + offset for index in face] for face in extra_geometry["faces"]],
                        "roles": cut["roles"] + extra_geometry["roles"],
                        "face_uv": cut["face_uv"] + extra_geometry["face_uv"]})
        for role in set(cut["roles"]):
            base_role, _, kind = role.rpartition("-")
            if role.endswith("-balcony-slab"):
                base_role, kind = role[:-len("-balcony-slab")], "balcony-slab"
            if base_role not in materials:
                continue
            index = int(base_role.rsplit("-", 1)[1])
            if kind in PANE_BASES or kind == "balcony":
                materials[role] = {"texture": materials[base_role]["texture"],
                                   "base": PANE_BASES.get(kind, "balcony")}
            elif kind in {"reveal", "sill", "balcony-slab"}:
                # Reveals, sills and slabs take the photographed wall colour of their façade where known.
                color = wall_color(textures[index], by_index[index], built) if index in textures else None
                materials[role] = {"base": kind, **({"color": color} if color else {})}
            elif kind == "railing":
                items = [item for item in balconies if item.facade == index]
                colors = [region_color(textures[index], by_index[index], item.left, item.right,
                                       item.bottom + balcony_module.SLAB_M, item.top) for item in items]
                colors = [color for color in colors if color]
                color = colors[0] if colors else None
                materials[role] = {"base": "railing", **({"color": color} if color else {})}
        data = {**data, **cut, "materials": materials}
        result = opening_report(built, len(found), len(textures), settings, method, extra)
        result["balconies"] = balcony_module.report(balconies, settings, doors) if settings["balconies"] == "ai" else None
    write_json(directory / "openings.json", result)
    report = {"summary": opening_summary(result) if settings["openings"] != "none" else "", "windows": result["windows"], "doors": result["doors"],
              "estimate": True, "method": result["method"], "fallback": result.get("fallback", ""),
              "models": [model["name"] for model in result.get("models", [])], "device": result.get("device", "CPU"),
              "report": project.relative(directory / "openings.json")}
    if settings["balconies"] == "ai":
        report["balconies"] = len(balconies)
        report["balcony_summary"] = (balcony_module.summary(result["balconies"]) if result.get("balconies")
                                     else result.get("balcony_note", "no balconies found"))
    options = {**options, "opening_report": report}
    return data, options


def build(project: Project, job: dict, blender: Blender, progress=lambda message: None) -> dict:
    with project.connect() as connection:
        row = connection.execute("""
            SELECT b.*, a.path AS asset_path, a.settings AS asset_settings,
                   a.source_id AS asset_source, s.provider, s.metadata AS source_metadata
            FROM buildings b JOIN sources s ON s.id = b.source_id
            LEFT JOIN assets a ON a.version = b.active_version WHERE b.id = ?
        """, (job["building_id"],)).fetchone()
    if not row:
        raise ValueError("This building is no longer in the project.")
    building = dict(row)
    payload = json.loads(job["payload"])
    stage = payload.get("stage", "all")
    options = generation_options(project, building, stage, payload.get("options", {}))
    reuse = stage in {"materials", "details"}
    if reuse and stage == "details" and building["source_id"] != building["asset_source"]:
        raise ValueError("The footprint has changed. Regenerate geometry before changing details.")
    if reuse and building["asset_source"] != building["source_id"]:
        source_id = building["asset_source"]
        with project.connect() as connection:
            source = connection.execute("SELECT provider, metadata FROM sources WHERE id = ?", (source_id,)).fetchone()
        provenance = {**json.loads(source["metadata"]), "provider": source["provider"]}
    else:
        source_id = building["source_id"]
        provenance = {**json.loads(building["source_metadata"]), "provider": building["provider"]}
    directory = project.file(f"assets/buildings/{building['id']}/{job['id']}")
    directory.mkdir(parents=True, exist_ok=True)
    footprint = shape(json.loads(building["footprint"]))
    geometry = None
    if not reuse:
        geometry = (measured_surfaces(shifted(json.loads(building["surfaces"]), options.get("vertical_shift", 0.0)))
                    if building["surfaces"]
                    else extrusion(footprint, options["base_z"], options["height"]))
    data = geometry.data() if geometry else None
    if data and options.get("photo_facades"):
        progress("Texturing façades from street photographs")
        data, options, facades, textures = photo_geometry(project, building, data, footprint, options, directory,
                                                          blender.check_cancel, progress)
    elif not reuse:
        options.pop("photo_report", None)
        facades, textures = [], {}
    if data and (options.get("openings") in {"photos", "ai"} or options.get("balconies") == "ai"):
        data, options = opening_geometry(project, data, options, directory, facades, textures, progress, job["id"])
    elif not reuse:
        options.pop("opening_report", None)
    details = None
    has_openings = bool(options.get("opening_report", {}).get("windows") or options.get("opening_report", {}).get("doors"))
    if options["facade_details"] and options["mesh_source"].startswith("Footprint") and stage != "materials" \
            and not has_openings:
        details = facade_panels(footprint, options["base_z"], options["height"]).data()
    progress("Building the Blender asset")
    blender.run("asset", building={"id": building["id"], "name": building["name"], "provenance": provenance},
                stage=stage, options=options, directory=str(directory), details=details,
                previous_asset=str(project.file(building["asset_path"]) / "building.blend") if reuse else None,
                geometry=data)
    for filename in ("building.blend", "building.glb", "preview.json"):
        artifact = directory / filename
        if not artifact.is_file() or not artifact.stat().st_size:
            raise RuntimeError(f"Blender did not create {filename}.")
    preview = json.loads((directory / "preview.json").read_text(encoding="utf-8"))
    with (directory / "building.glb").open("rb") as glb:
        if not any(mesh["faces"] for mesh in preview) or glb.read(4) != b"glTF":
            raise RuntimeError("Blender produced an incomplete asset or preview.")
    return {"version": job["id"], "building_id": building["id"], "source_id": source_id,
            "path": project.relative(directory), "settings": options}
