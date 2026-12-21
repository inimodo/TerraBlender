"""Texture one building's façades from the project's street photographs."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import shape

from .facades import (EYE_HEIGHT, MAX_DISTANCE_M, MAX_TEXTURE_PX, PHOTOS_PER_FACADE, TEXEL_M, Obstacles, camera_for,
                      evaluate, extract_facades, facade_uvs, project_facade, refine_pose)
from .heights import building_shift
from .street_imagery import merge_catalogues, photo_positions
from .terrain import elevation_at

MAX_PHOTO_PX = 4096
MIN_TEXTURE_COVERAGE = 0.02

# Façade settings, editable per generation and stored with each building version.
PHOTO_DEFAULTS = {"photos_per_facade": PHOTOS_PER_FACADE, "photo_distance_m": MAX_DISTANCE_M,
                  "texel_cm": TEXEL_M * 100, "max_texture_px": MAX_TEXTURE_PX, "refine_poses": True,
                  "blend_photos": True}


def photo_settings(options: dict) -> dict:
    """Validated façade settings from generation options."""
    values = {**PHOTO_DEFAULTS, **{key: options[key] for key in PHOTO_DEFAULTS if options.get(key) is not None}}
    values["photos_per_facade"] = int(min(8, max(1, values["photos_per_facade"])))
    values["photo_distance_m"] = float(min(150.0, max(10.0, values["photo_distance_m"])))
    values["texel_cm"] = float(min(20.0, max(1.0, values["texel_cm"])))
    values["max_texture_px"] = int(min(8192, max(256, values["max_texture_px"])))
    values["refine_poses"] = bool(values["refine_poses"])
    values["blend_photos"] = bool(values["blend_photos"])
    return values


def building_extent(row, grid):
    """(footprint, bottom, top, measured) in project metres, or None when the height is unknown.
    measured is True for CityGML surfaces and False for extruded footprint heights."""
    footprint = shape(json.loads(row["footprint"]))
    if row["surfaces"]:
        shift, _ = building_shift(row, grid) if grid else (0.0, None)
        heights = [point[2] for surface in json.loads(row["surfaces"]) for ring in surface["rings"] for point in ring]
        return footprint, min(heights) + shift, max(heights) + shift, True
    if not row["height"]:
        return None
    sample = footprint.representative_point()
    base = elevation_at(sample.x, sample.y, grid) if grid else None
    base = base if base is not None else 0.0
    return footprint, base, base + row["height"], False


def load_photo(project, photo):
    with Image.open(project.file(photo["image"])) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if max(image.size) > MAX_PHOTO_PX:
            image.thumbnail((MAX_PHOTO_PX, MAX_PHOTO_PX), Image.Resampling.LANCZOS)
        return image.copy()


def texture_building(project, building, geometry: dict, footprint, options: dict, directory, grid,
                     check_cancel=lambda: None, progress=lambda message: None) -> dict:
    """Write façade textures into directory/textures and return the Blender geometry additions and report."""
    settings_used = photo_settings(options)
    distance = settings_used["photo_distance_m"]
    report = {"photos_near": 0, "photos_without_pose": 0, "photos_missing_image": 0, "facades": 0,
              "textured_facades": [], "method": "Street photographs projected onto façade planes",
              "settings": settings_used}
    street = project.state("street_imagery")
    facades = extract_facades(geometry, footprint)
    report["facades"] = len(facades)
    if not street or not street.get("catalogues") or not facades:
        report["note"] = "No street imagery in the project" if facades else "No vertical walls to texture"
        return {"report": report}
    settings = project.settings()
    pictures = merge_catalogues(project, street["catalogues"])
    positions = photo_positions(pictures, settings, grid)
    near = [index for index, (x, y, _, _) in enumerate(positions)
            if footprint.distance(shape({"type": "Point", "coordinates": (x, y)})) <= distance]
    report["photos_near"] = len(near)
    if not near:
        report["note"] = f"No street photographs within {distance:g} m"
        return {"report": report}

    # Outlines of this and neighbouring buildings with known heights, for occlusion and pose refinement.
    outlines = [(footprint, options["base_z"], options["base_z"] + options["height"], bool(building["surfaces"]))]
    for row in project.buildings_near(footprint.bounds, distance * 1.5):
        if row["id"] == building["id"]:
            continue
        extent = building_extent(row, grid)
        if extent and extent[0].distance(footprint) <= distance * 1.5:
            outlines.append(extent)
    obstacles = Obstacles.build([(geometry_, top) for geometry_, _, top, _ in outlines])
    report["occluders"] = len(outlines) - 1

    cameras = {}
    for index in near:
        photo = pictures[index]
        if not photo.get("image") or not project.file(photo["image"]).is_file():
            report["photos_missing_image"] += 1
            continue
        with Image.open(project.file(photo["image"])) as image:
            size = ImageOps.exif_transpose(image).size
        x, y, ground, _ = positions[index]
        if not np.isfinite(ground):
            ground = options["base_z"]
        camera = camera_for(photo, (x, y), ground, size)
        if camera is None:
            report["photos_without_pose"] += 1
            continue
        cameras[photo["id"]] = (photo, camera)

    ranking = {}
    for facade in facades:
        candidates = []
        for identity, (_, camera) in cameras.items():
            quality = evaluate(facade, camera, obstacles, distance)
            if quality:
                candidates.append((quality["score"], identity, quality))
        candidates.sort(reverse=True)
        ranking[facade.index] = candidates[:settings_used["photos_per_facade"]]
    used = sorted({identity for candidates in ranking.values() for _, identity, _ in candidates})
    images, poses = {}, {}

    def match(identity):
        photo, camera = cameras[identity]
        image = load_photo(project, photo)
        if settings_used["refine_poses"]:
            refined, refinement = refine_pose(camera, image, outlines, obstacles)
        else:
            refined, refinement = camera, {"method": "Reported pose", "accepted": False,
                                           "reason": "Pose refinement turned off"}
        return identity, camera, refined, refinement, np.asarray(image, dtype=np.float32)

    # Each photograph is matched independently, so all cores work on them at once.
    progress(f"Matching {len(used)} camera{'s' if len(used) != 1 else ''}")
    workers = max(1, min(len(used), os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(match, identity) for identity in used]
        try:
            results = []
            for count, future in enumerate(futures):
                check_cancel()
                results.append(future.result())
                progress(f"Matched camera {count + 1}/{len(used)}")
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        for identity, camera, refined, refinement, pixels in results:
            cameras[identity] = (cameras[identity][0], refined)
            images[identity] = pixels
            poses[identity] = {"reported": camera.pose(), "used": refined.pose(), "refinement": refinement,
                               "assumed_camera_height_m": None if refinement["accepted"]
                               else EYE_HEIGHT[camera.projection]}

    textures = directory / "textures"
    roles = list(geometry["roles"])
    face_uv = [None] * len(roles)
    uvs = facade_uvs(geometry, facades)
    materials = {}
    rectified = {}
    for facade in facades:
        check_cancel()
        candidates = ranking[facade.index]
        if not candidates:
            continue
        progress(f"Projecting façade {facade.index + 1}/{len(facades)}")
        views = []
        for score, identity, _ in candidates:
            # Re-evaluate with the refined pose; a refined camera may no longer see this façade.
            quality = evaluate(facade, cameras[identity][1], obstacles, distance)
            if quality:
                views.append((cameras[identity][1], images[identity], quality["score"]))
        if not views:
            continue
        rgba, counts = project_facade(facade, views, obstacles, texel_m=settings_used["texel_cm"] / 100,
                                      max_px=settings_used["max_texture_px"], blend=settings_used["blend_photos"])
        coverage = float((rgba[..., 3] > 0).mean())
        if coverage < MIN_TEXTURE_COVERAGE:
            continue
        textures.mkdir(exist_ok=True)
        rectified[facade.index] = rgba
        path = textures / f"facade-{facade.index}.png"
        Image.fromarray(rgba, "RGBA").save(path, optimize=False, compress_level=4)
        role = f"facade-{facade.index}"
        for face in facade.faces:
            roles[face] = role
            face_uv[face] = uvs[face]
        materials[role] = {"texture": str(path), "base": "wall"}
        contributions = [{"photo": identity, "score": round(score, 4), "texels": texels,
                          **{key: value for key, value in quality.items() if key != "score"}}
                         for (score, identity, quality), texels in zip(candidates, counts)]
        report["textured_facades"].append({**facade.summary(), "texture": project.relative(path),
                                           "coverage": round(coverage, 3), "photos": contributions})
    report["photos"] = {identity: {"producer": cameras[identity][0].get("producer"),
                                   "licence": cameras[identity][0].get("licence"),
                                   "captured": cameras[identity][0].get("captured"),
                                   "instance": cameras[identity][0].get("instance"), **poses[identity]}
                        for identity in used}
    if not materials:
        report["note"] = "Nearby photographs do not show this building's façades"
        return {"report": report}
    return {"report": report, "roles": roles, "face_uv": face_uv, "materials": materials, "facades": facades,
            "textures": rectified}


def summary(report: dict) -> str:
    textured = len(report.get("textured_facades", []))
    if not textured:
        return report.get("note", "No façade textured")
    photos = len(report.get("photos", {}))
    refined = sum(1 for pose in report.get("photos", {}).values() if pose["refinement"]["accepted"])
    tilted = sum(1 for pose in report.get("photos", {}).values() if "tilt" in pose["refinement"])
    mean = np.mean([facade["coverage"] for facade in report["textured_facades"]])
    return (f"{textured} of {report['facades']} façades from {photos} photograph{'s' if photos != 1 else ''} "
            f"({mean:.0%} mean coverage, {refined} pose{'s' if refined != 1 else ''} refined, "
            f"tilt measured in {tilted})")
