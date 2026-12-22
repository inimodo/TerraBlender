"""Creates the seamless ground materials of a project and keeps them in ``assets/materials``.

A material is generated in four steps. Its construction (slab sizes, joints, stones) is drawn at true scale by
``ground_layouts``. FLUX.2 klein turns the drawing into a photographic surface; when street photos of the place show the
material, the clearest one goes along as a reference. The result is made seamless, freed of large blotches and set to
the colour measured in the orthophoto. Finally Marigold reads the relief, from which normals and heights follow. Without
the models the drawing itself is used, so the terrain never depends on them.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import models
from .ground_layouts import FORMATS, MATERIALS, blur, layout, lit, normals, rgb
from .project import Project, now, write_json

PAINTER = "black-forest-labs/FLUX.2-klein-4B"
RELIEF = "prs-eth/marigold-normals-v1-1"
SIZES = {1024: "High · 1,024 px", 2048: "Very high · 2,048 px (16 GB GPU)"}
STEPS = 4
FILES = ("color_height.png", "normal_roughness.png", "thumb.jpg", "material.json")
# Materials whose elements stay exactly where the drawing puts them; their relief is taken from it as well.
BUILT = {"slabs", "setts", "kerb"}
# Painted waves run in one direction and never join at the borders, so water uses the computed ones.
COMPUTED = {"water"}
SEAM_LIMIT = 2.2


def ready() -> tuple[bool, str]:
    missing = [name for name in ("torch", "transformers", "diffusers") if importlib.util.find_spec(name) is None]
    if missing:
        return False, f"{', '.join(missing)} not installed. Run start.bat to complete the setup."
    return True, ""


def prompt_for(key: str, description: str = "", with_photo: bool = False, form: str | None = None) -> str:
    text = (f"Top-down orthographic photograph of {description or (FORMATS[form][2] if form else None) or MATERIALS[key].prompt}. Material scan for a texture library: "
            "camera exactly vertical, flat even overcast light, no cast shadows, no perspective, uniform coverage without any single "
            "eye-catching feature, sharp focus, natural muted colours. ")
    if MATERIALS[key].layout in BUILT:
        text += "Keep the exact layout, size and position of every element of the first image."
    else:
        text += "Keep the scale and density of the first image."
    if with_photo:
        text += " Give it the kind of material, colour and wear seen in the second image."
    return text


# ---------------------------------------------------------------- image operations

def cheapest_cut(cost: np.ndarray) -> np.ndarray:
    """For every row the column of the path from top to bottom with the least total cost."""
    total = cost.copy()
    for row in range(1, len(total)):
        above = np.pad(total[row - 1], 1, constant_values=np.inf)
        total[row] += np.minimum(np.minimum(above[:-2], above[1:-1]), above[2:])
    path = np.empty(len(total), int)
    path[-1] = total[-1].argmin()
    for row in range(len(total) - 2, -1, -1):
        low = max(0, path[row + 1] - 1)
        path[row] = low + total[row, low:path[row + 1] + 2].argmin()
    return path


def close_seam(image: np.ndarray, margin: int) -> np.ndarray:
    """Crop ``margin`` on both sides of an image drawn beyond its borders so that the left edge continues the right one.

    Both margins show the same part of the material. They are joined along the line where they differ least."""
    size = image.shape[1] - 2 * margin
    own, other = image[:, size:size + margin], image[:, :margin]           # the last columns of the tile, two versions
    if size < margin:
        raise ValueError("The margin must be smaller than the tile.")
    difference = blur(((own - other) ** 2).sum(axis=2), 1.0)
    edge = max(3, margin // 10)
    difference[:, :edge] += difference.max() + 1
    difference[:, -edge:] += difference.max() + 1
    cut = cheapest_cut(difference)[:, None]
    weight = np.clip((np.arange(margin)[None] - cut) / 3 + 0.5, 0, 1)[..., None]
    result = image[:, margin:margin + size].copy()
    own = image[:, size:size + margin]
    result[:, size - margin:] = own * (1 - weight) + other * weight
    return result


def seamless(image: np.ndarray, margin: int) -> np.ndarray:
    across = close_seam(image, margin)
    return close_seam(across.transpose(1, 0, 2), margin).transpose(1, 0, 2)


def seam_strength(tile: np.ndarray) -> float:
    """How much stronger the picture changes near the joined borders than elsewhere; about 1 when the seam is invisible."""
    size = tile.shape[0]
    broad, step, zone = blur(tile.astype(np.float32), size / 100), max(2, size // 64), size // 12
    strength = []
    for image in (broad, broad.transpose(1, 0, 2)):
        change = np.abs(np.roll(image, -step, 0) - np.roll(image, step, 0)).mean(axis=(1, 2))
        near = max(change[:3].max(), change[-zone:].max())
        strength.append(near / max(np.percentile(change[zone:-zone], 98), 1e-4))
    return float(max(strength))


def linear(values: np.ndarray) -> np.ndarray:
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0, 1)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055).astype(np.float32)


def finish_color(image: np.ndarray, target: np.ndarray, natural: bool) -> np.ndarray:
    """An sRGB picture without large blotches (they would show the repetition) and with a given mean linear colour."""
    values = linear(image)
    level = values.mean(axis=2, keepdims=True)
    broad = blur(np.repeat(level, 3, axis=2), image.shape[0] / 18)
    values = values * (level.mean() / np.maximum(broad, 1e-3)) ** 0.92
    # Stains and bright patches are softened: the same spot every few metres would give the repetition away.
    spots = np.log(np.maximum(blur(values.mean(axis=2), image.shape[0] / 90), 1e-3))
    spots -= np.median(spots)
    calm = 0.16 * np.tanh(spots / 0.16)
    values = values * np.exp(calm - spots)[..., None]
    # Hue differences between stones are kept but calmed; image models exaggerate them.
    gray = values.mean(axis=2, keepdims=True)
    mean = values.mean(axis=(0, 1)) / values.mean()
    # Rusty or mossy areas of a stony ground stand out like stains, so they come closer to the mean hue.
    hue = blur((values / np.maximum(gray, 1e-3)).astype(np.float32), image.shape[0] / 40)
    values = values * (mean / np.maximum(hue, 1e-3)) ** 0.75
    gray = values.mean(axis=2, keepdims=True)
    values = gray * (mean + (values / np.maximum(gray, 1e-4) - mean) * (0.75 if natural else 0.45))
    values *= target / np.maximum(values.mean(axis=(0, 1)), 1e-4)
    # Bright spots are compressed so that a dark target colour keeps its contrast without clipping.
    return to_srgb(np.clip(values, 0.004, 0.9))


def height_from_normals(normal: np.ndarray, waves: float = 2.5) -> np.ndarray:
    """The periodic surface whose slopes fit the normals best (Frankot and Chellappa), as 0–1.

    Waves of which fewer than about ``waves`` fit into the picture are left out: they are errors of the estimate."""
    size = normal.shape[0]
    z = np.maximum(normal[..., 2], 0.25)
    p, q = -normal[..., 0] / z, normal[..., 1] / z           # slopes along columns and rows
    p, q = p - p.mean(), q - q.mean()
    fy, fx = np.meshgrid(np.fft.fftfreq(size) * 2j * np.pi, np.fft.rfftfreq(size) * 2j * np.pi, indexing="ij")
    square = np.abs(fx) ** 2 + np.abs(fy) ** 2
    square[0, 0] = 1
    spectrum = (np.conj(fx) * np.fft.rfft2(p) + np.conj(fy) * np.fft.rfft2(q)) / square
    spectrum *= 1 - np.exp(-square / (2 * (2 * np.pi * waves / size) ** 2))
    height = np.fft.irfft2(spectrum, s=(size, size))
    low, high = np.percentile(height, [0.5, 99.5])
    return np.clip((height - low) / max(high - low, 1e-9), 0, 1).astype(np.float32)


def detail_height(image: np.ndarray, sigma: float) -> np.ndarray:
    """Relief guessed from brightness: small things that are lighter than their surroundings stand out."""
    gray = linear(image).mean(axis=2)
    ratio = np.log(np.maximum(blur(gray, 0.8), 1e-3)) - np.log(np.maximum(blur(gray, sigma), 1e-3))
    return np.clip(0.5 + ratio / (4 * ratio.std() + 1e-6), 0, 1).astype(np.float32)


# ---------------------------------------------------------------- models

def release(device: str) -> None:
    gc.collect()
    if device != "cpu":
        import torch

        torch.cuda.empty_cache()


def paint(jobs: list[dict], size: int, device: str, check_cancel, progress, cache: Path) -> None:
    """Fill ``image`` of every job (key, prompt, layout picture, optional photo, seed) with the model's picture.

    Pictures are kept in ``cache``, so an interrupted job continues where it stopped."""
    for job in jobs:
        parts = [PAINTER, STEPS, size, job.get("paint_seed", job["seed"]), job["prompt"]]
        digest = hashlib.sha256(json.dumps(parts).encode() + job["drawing"].tobytes() + (job["photo"].tobytes() if job["photo"] is not None else b""))
        job["file"] = cache / f"{job['key']}-{digest.hexdigest()[:20]}.png"
        if job["file"].is_file():
            with Image.open(job["file"]) as image:
                job["image"] = np.asarray(image.convert("RGB")).astype(np.float32) / 255
    jobs = [job for job in jobs if "image" not in job]
    if not jobs:
        return
    cache.mkdir(parents=True, exist_ok=True)
    import torch
    from diffusers import Flux2KleinPipeline

    folder = str(models.fetch(PAINTER, progress))
    dtype = torch.bfloat16
    progress("Loading FLUX.2 klein")
    # The text model and the image model are used one after the other, so that 16 GB of memory are enough.
    pipeline = Flux2KleinPipeline.from_pretrained(folder, transformer=None, vae=None, torch_dtype=dtype)
    pipeline.text_encoder.to(device)
    with torch.inference_mode():
        for job in jobs:
            check_cancel()
            job["words"] = pipeline.encode_prompt(prompt=job["prompt"], device=device)[0]
    del pipeline
    release(device)
    pipeline = Flux2KleinPipeline.from_pretrained(folder, text_encoder=None, tokenizer=None, torch_dtype=dtype)
    pipeline.set_progress_bar_config(disable=True)
    pipeline.to(device)
    try:
        for number, job in enumerate(jobs):
            label = MATERIALS[job["key"]].label

            def step(_, index, __, values):
                check_cancel()
                progress(f"Creating material {number + 1} of {len(jobs)} · {label} · step {index + 1} of {STEPS}")
                return values
            pixels = size
            while True:
                margin = pixels // 16
                drawing = job["drawing"] if pixels == size else cv2.resize(job["drawing"], (pixels, pixels), interpolation=cv2.INTER_AREA)
                wide = np.pad(drawing, ((margin, margin), (margin, margin), (0, 0)), mode="wrap")
                pictures = [Image.fromarray(np.round(wide * 255).astype(np.uint8))]
                if job.get("photo") is not None:
                    pictures.append(Image.fromarray(job["photo"]))
                progress(f"Creating material {number + 1} of {len(jobs)} · {label}")
                try:
                    with torch.inference_mode():
                        result = pipeline(image=pictures, prompt_embeds=job["words"], height=pictures[0].height, width=pictures[0].width,
                                          num_inference_steps=STEPS, guidance_scale=1.0, callback_on_step_end=step,
                                          generator=torch.Generator("cpu").manual_seed(job.get("paint_seed", job["seed"]))).images[0]
                    break
                except torch.OutOfMemoryError:
                    release(device)
                    if pixels <= 512:
                        raise
                    pixels //= 2
                    progress(f"{label}: not enough GPU memory, using {pixels:,} px")
            job["image"] = np.clip(seamless(np.asarray(result.convert("RGB")).astype(np.float32) / 255, margin), 0, 1)
            staged = job["file"].with_suffix(".part")
            Image.fromarray(np.round(job["image"] * 255).astype(np.uint8)).save(staged, format="PNG")
            staged.replace(job["file"])
    finally:
        del pipeline
        release(device)


def read_relief(jobs: list[dict], device: str, check_cancel, progress) -> None:
    """Fill ``normal`` of every job with the surface directions Marigold sees in its picture."""
    import torch
    from diffusers import MarigoldNormalsPipeline

    folder = str(models.fetch(RELIEF, progress))
    pipeline = MarigoldNormalsPipeline.from_pretrained(folder, variant="fp16", torch_dtype=torch.float16 if device != "cpu" else torch.float32)
    pipeline.set_progress_bar_config(disable=True)
    pipeline.to(device)
    try:
        for number, job in enumerate(jobs):
            check_cancel()
            progress(f"Reading the relief of material {number + 1} of {len(jobs)} · {MATERIALS[job['key']].label}")
            size = 768
            # The picture continues around its borders, where the model is less reliable; most of that is cut off again.
            margin, spare = 40, 104
            small = cv2.resize(job["image"], (size, size), interpolation=cv2.INTER_AREA)
            wide = np.pad(small, ((margin + spare,) * 2, (margin + spare,) * 2, (0, 0)), mode="wrap")
            with torch.inference_mode():
                found = pipeline(Image.fromarray(np.round(wide * 255).astype(np.uint8)), num_inference_steps=4, ensemble_size=1,
                                 processing_resolution=0, generator=torch.Generator("cpu").manual_seed(0)).prediction[0]
            job["normal"] = seamless(np.asarray(found, np.float32)[spare:-spare, spare:-spare], margin)
    finally:
        del pipeline
        release(device)


# ---------------------------------------------------------------- store

def materials(project: Project) -> dict:
    """The current material records by key; entries whose files are gone are left out."""
    return {key: record for key, record in (project.state("ground_materials") or {}).items()
            if key in MATERIALS and all((project.file(record["path"]) / name).is_file() for name in FILES[:2])}


def pattern(project: Project, key: str, seen: dict) -> str | None:
    """The laying pattern: the one chosen by the user, else the one recognised in street photos."""
    form = own_settings(project, key).get("form") or seen.get(key)
    return form if key == "paving" and form in FORMATS else None


def outdated(project: Project, record: dict, options: dict, form: str | None = None) -> bool:
    """Whether a material has to be made again for the current settings. Own files are kept."""
    own = own_settings(project, record["key"])
    if own.get("files"):
        return False
    if record["origin"] == "own files":
        return True
    wants_ai = options.get("engine", "ai") == "ai" and ready()[0]
    return ((record.get("engine", record["origin"]) == "ai") != wants_ai or record.get("wanted_size", record["size"]) != int(options.get("material_px", 1024))
            or record.get("seed", 0) != int(own.get("seed", 0)) or record.get("description", "") != own.get("description", "")
            or record.get("form") != form)


def own_settings(project: Project, key: str) -> dict:
    return project.settings().get("ground_materials", {}).get(key, {})


def target_color(key: str, measured=None) -> np.ndarray:
    """Mean linear colour: between the material's usual colour and the one measured in the orthophoto."""
    usual = linear(rgb(MATERIALS[key].color))
    if measured is None:
        return usual
    ratio = np.clip(np.asarray(measured, np.float32) / usual, 0.4, 2.5)
    return usual * ratio ** 0.5


def save_material(project: Project, key: str, maps: dict, record: dict) -> dict:
    """Write one version of a material; versions are never overwritten."""
    material = MATERIALS[key]
    path = f"assets/materials/{key}/{uuid.uuid4().hex}"
    folder = project.file(path)
    folder.mkdir(parents=True)
    height, rough = maps["height"], maps["roughness"]
    normal = normals(blur(height, 0.6), material.relief_m, material.tile_m)

    def eight(values):
        return np.round(np.clip(values, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.dstack([eight(maps["albedo"]), eight(height)])).save(folder / FILES[0], compress_level=3)
    Image.fromarray(np.dstack([eight(normal * 0.5 + 0.5), eight(rough)])).save(folder / FILES[1], compress_level=3)
    shown = lit({"albedo": maps["albedo"], "height": height}, material.relief_m, material.tile_m)
    Image.fromarray(eight(shown)).resize((256, 256), Image.Resampling.LANCZOS).save(folder / FILES[2], quality=90)
    record = {"path": path, "key": key, "tile_m": material.tile_m, "relief_m": material.relief_m, "size": int(height.shape[0]),
              "color": [round(float(v), 5) for v in linear(maps["albedo"]).mean(axis=(0, 1))], "created": now(), **record}
    write_json(folder / FILES[3], record)
    return record


def roughness(key: str, image: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Slightly smoother where the surface is worn and bright, rougher in joints and shade."""
    gray = linear(image).mean(axis=2)
    return np.clip(base - 0.10 * np.clip(gray / max(gray.mean(), 1e-4) - 1, -1, 1) * (key != "water"), 0.03, 1)


def create(project: Project, wanted: dict, options: dict, check_cancel, progress) -> dict:
    """Create the materials in ``wanted`` ({key: {"color": measured or None, "photo": file or None}}); returns new records.

    ``options``: ``device``, ``material_px`` and ``engine`` ("ai" or "layout"). Finished materials are activated one by one."""
    size = int(options.get("material_px", 1024))
    ok, reason = ready()
    use_ai = options.get("engine", "ai") == "ai" and ok
    jobs = []
    for number, (key, details) in enumerate(wanted.items()):
        check_cancel()
        progress(f"Drawing the layout of {MATERIALS[key].label} · {number + 1} of {len(wanted)}")
        own = own_settings(project, key)
        seed = int(own.get("seed", 0))
        form = details.get("form")
        maps = layout(key, size, seed, form)
        photo = None
        if use_ai and details.get("photo"):
            with Image.open(details["photo"]) as image:
                photo = np.asarray(image.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS))
        jobs.append({"key": key, "seed": seed, "maps": maps, "photo": photo, "form": form, "color": details.get("color"),
                     "prompt": prompt_for(key, own.get("description", ""), photo is not None, form),
                     "drawing": lit(maps, MATERIALS[key].relief_m, MATERIALS[key].tile_m), "reference": details.get("photo")})
    computed = record = {"origin": "computed", "licence": "Created with TerraBlender"}
    if use_ai and jobs:
        from .segmentation import resolve_device

        device = resolve_device(options.get("device", "auto"), project.settings().get("cuda_devices", []))
        try:
            waiting = [job for job in jobs if job["key"] not in COMPUTED or own_settings(project, job["key"]).get("description")]
            for attempt in range(2):        # A picture whose borders do not join gets a second try.
                paint(waiting, size, device, check_cancel, progress, project.file("cache/ground/painted"))
                waiting = [job for job in waiting if seam_strength(job["image"]) > SEAM_LIMIT]
                for job in waiting:
                    del job["image"]
                    job["paint_seed"] = job["seed"] + 1000
                    job["note"] = f"the AI picture of {MATERIALS[job['key']].label} did not join at its borders"
                if not waiting:
                    break
            painted = [job for job in jobs if "image" in job]
            if painted:
                read_relief(painted, device, check_cancel, progress)
        except models.Unavailable as error:
            reason = str(error)
            for job in jobs:
                job.pop("image", None)
            use_ai = False
    if use_ai and jobs:
        record = {"origin": "ai", "model": PAINTER, "relief_model": RELIEF, "licence": "AI-generated with FLUX.2 klein 4B (Apache-2.0)",
                  "device": device, "steps": STEPS}
    result = {}
    for number, job in enumerate(jobs):
        check_cancel()
        key, maps = job["key"], job["maps"]
        material = MATERIALS[key]
        progress(f"Saving material {number + 1} of {len(jobs)} · {material.label}")
        target = target_color(key, job["color"])
        picture = job.get("image", maps["albedo"])
        pixels = picture.shape[0]
        if pixels != size:
            maps = {name: cv2.resize(value, (pixels, pixels), interpolation=cv2.INTER_AREA) for name, value in maps.items()}
        height = maps["height"]
        if "image" in job:
            normal = cv2.resize(job["normal"], (pixels, pixels), interpolation=cv2.INTER_CUBIC)
            seen = height_from_normals(normal, 14)
            fine = detail_height(picture, pixels / 60)
            height = 0.6 * height + 0.15 * seen + 0.25 * fine if material.layout in BUILT else 0.55 * seen + 0.45 * fine
            low, high = np.percentile(height, [0.5, 99.5])
            height = np.clip((height - low) / max(high - low, 1e-6), 0, 1).astype(np.float32)
        final = {"albedo": finish_color(picture, target, material.natural), "height": height,
                 "roughness": roughness(key, picture, maps["roughness"])}
        result[key] = save_material(project, key, final, {
            **(record if "image" in job else computed), "engine": "ai" if use_ai else "layout", "seed": job["seed"], "wanted_size": size, "form": job["form"], "description": own_settings(project, key).get("description", ""), "prompt": job["prompt"] if "image" in job else None,
            "reference_photo": Path(job["reference"]).name if job["photo"] is not None else None,
            "note": "" if "image" in job or options.get("engine") == "layout" else job.get("note", "") if use_ai else reason})
        project.set_state("ground_materials", {**(project.state("ground_materials") or {}), key: result[key]})
    return result


def adopt(project: Project, key: str, files: dict) -> dict:
    """Use the user's own seamless texture files: ``color`` and optionally ``normal``, ``roughness`` and ``height``."""
    def read(name, mode):
        with Image.open(files[name]) as image:
            picture = image.convert(mode)
            side = min(4096, max(256, 2 ** round(np.log2(picture.width))))
            return np.asarray(picture.resize((side, side), Image.Resampling.LANCZOS)).astype(np.float32) / 255
    color = read("color", "RGB")
    side = color.shape[0]

    def fitted(values):
        return values if values.shape[0] == side else cv2.resize(values, (side, side), interpolation=cv2.INTER_AREA)
    if files.get("height"):
        height = fitted(read("height", "L"))
    elif files.get("normal"):
        height = height_from_normals(fitted(read("normal", "RGB")) * 2 - 1)
    else:
        height = detail_height(color, side / 60)
    rough = fitted(read("roughness", "L")) if files.get("roughness") else np.full((side, side), MATERIALS[key].roughness, np.float32)
    return save_material(project, key, {"albedo": color, "height": height, "roughness": rough},
                         {"origin": "own files", "files": {name: Path(path).name for name, path in files.items() if path},
                          "licence": "Unspecified by the importer"})


def adopt_own_files(project: Project, keys, progress) -> None:
    """Bring texture files chosen in the settings into the project, once per choice."""
    for key in keys:
        files = own_settings(project, key).get("files")
        record = (project.state("ground_materials") or {}).get(key)
        if files and not (record and record.get("chosen") == files and (project.file(record["path"]) / FILES[0]).is_file()):
            progress(f"Reading your texture files for {MATERIALS[key].label}")
            missing = [name for name, path in files.items() if path and not Path(path).is_file()]
            if missing or not files.get("color"):
                raise ValueError(f"{MATERIALS[key].label}: the chosen {' and '.join(missing) or 'colour'} file is missing. Choose it again "
                                 "or go back to the generated material.")
            record = {**adopt(project, key, files), "chosen": files}
            project.set_state("ground_materials", {**(project.state("ground_materials") or {}), key: record})


def load_maps(project: Project, record: dict) -> dict:
    folder = project.file(record["path"])
    with Image.open(folder / FILES[0]) as image:
        first = np.asarray(image).astype(np.float32) / 255
    with Image.open(folder / FILES[1]) as image:
        second = np.asarray(image).astype(np.float32) / 255
    return {"albedo": first[..., :3], "height": first[..., 3], "normal": second[..., :3] * 2 - 1, "roughness": second[..., 3]}


def describe(record: dict | None) -> str:
    if not record:
        return "Not created yet"
    if record["origin"] == "ai":
        return "AI" + (" · with a local photo" if record.get("reference_photo") else "")
    return {"computed": "Computed", "own files": "Own files"}[record["origin"]]

