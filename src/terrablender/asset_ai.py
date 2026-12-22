"""Creates library models from a photo or a description with a local, openly licensed model.

Shap-E (MIT) runs through Hugging Face Diffusers on a GPU with about 5 GB of memory, or slowly on the CPU. Its
shapes are coarse and invented by the model, not measured, so every result is recorded as AI-made and can be
refined in Blender. Models made elsewhere can be imported as files instead.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

MODELS = {
    "text": {"id": "openai/shap-e", "name": "Shap-E (text)", "licence": "MIT", "download_gb": 1.8},
    "photo": {"id": "openai/shap-e-img2img", "name": "Shap-E (photo)", "licence": "MIT", "download_gb": 2.1},
}
STEPS = 64
GUIDANCE = {"text": 15.0, "photo": 3.0}
INSTALL_HINT = 'Install the AI packages with: pip install "terrablender[ai]" (NVIDIA GPUs: install PyTorch with CUDA first).'


def installed() -> tuple[bool, str]:
    missing = [name for name in ("torch", "transformers", "diffusers") if importlib.util.find_spec(name) is None]
    return (False, f"{', '.join(missing)} not installed. {INSTALL_HINT}") if missing else (True, "")


def isolate(rgb: np.ndarray, label: str, device: str, cache: Path, progress) -> np.ndarray:
    """The named object on white, square and centred, which is the kind of picture the model knows."""
    from PIL import Image

    from . import detection

    progress(f"Finding the {label} in the photo")
    try:
        finder = detection.detector("standard", device, cache, progress)
        found = finder.find(rgb, f"{label}.", lambda phrase: "object", tile=max(rgb.shape[:2]))
        if not found:
            raise ValueError(f"No {label} was recognised in the photo. Use a photo that shows one object clearly, or change "
                             "the description.")
        # The largest confident find is the subject; others stand in the background.
        best = max(found, key=lambda hit: hit["score"] * ((hit["box"][2] - hit["box"][0]) * (hit["box"][3] - hit["box"][1])) ** 0.5)
        mask = finder.masks(rgb, [best["box"]])[0]
    finally:
        detection.release()
    rows, columns = np.nonzero(mask)
    if len(rows) < 400:
        raise ValueError(f"The {label} is too small in the photo.")
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    cut = np.where(mask[top:bottom, left:right, None], rgb[top:bottom, left:right], 255).astype(np.uint8)
    side = int(max(cut.shape[:2]) * 1.25)
    canvas = np.full((side, side, 3), 255, np.uint8)
    y, x = (side - cut.shape[0]) // 2, (side - cut.shape[1]) // 2
    canvas[y:y + cut.shape[0], x:x + cut.shape[1]] = cut
    return np.asarray(Image.fromarray(canvas).resize((512, 512), Image.LANCZOS))


def write_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> None:
    data = np.empty(len(vertices), [("p", "<f4", 3), ("c", "u1", 3)])
    data["p"], data["c"] = vertices, colors
    index = np.empty(len(faces), [("n", "u1"), ("i", "<i4", 3)])
    index["n"], index["i"] = 3, faces
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\n"
              "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    path.write_bytes(header.encode() + data.tobytes() + index.tobytes())


def create_mesh(project, payload: dict, directory: Path, check_cancel, progress, job_id: str) -> tuple[Path, dict]:
    """Run the model; returns the mesh file and a record of how it was made."""
    ok, reason = installed()
    if not ok:
        raise RuntimeError(f"AI creation is unavailable: {reason}")
    import torch
    from diffusers import ShapEImg2ImgPipeline, ShapEPipeline
    from diffusers.pipelines.shap_e.renderer import ShapERenderer

    from .segmentation import resolve_device

    kind = "photo" if payload.get("photo") else "text"
    description = (payload.get("prompt") or "").strip()
    if not description:
        raise ValueError("Describe the object in a few words.")
    device = resolve_device(payload.get("device", "auto"), project.settings().get("cuda_devices", []))
    with project.connect() as connection:
        connection.execute("UPDATE jobs SET device = ? WHERE id = ?",
                           ("CPU" if device == "cpu" else f"GPU {device.split(':')[1]}", job_id))
    cache = project.file("cache/models")
    cache.mkdir(parents=True, exist_ok=True)
    subject = description
    if kind == "photo":
        from PIL import Image

        with Image.open(payload["photo"]) as image:
            image = image.convert("RGB")
            image.thumbnail((1600, 1600))
            picture = isolate(np.asarray(image), description, device, cache, progress)
        subject = Image.fromarray(picture)
        subject.save(directory / "input.png")
    check_cancel()
    model = MODELS[kind]
    pipeline_class = ShapEImg2ImgPipeline if kind == "photo" else ShapEPipeline
    # Half precision on GPUs; the small half-precision files are used in both cases.
    options = {"cache_dir": str(cache), "variant": "fp16", "use_safetensors": True,
               "torch_dtype": torch.float16 if device != "cpu" else torch.float32}

    def load(local):
        # The renderer's safetensors copy lacks the tables that build the mesh; diffusers reads the complete
        # file as plain weights, without running code from it.
        renderer = ShapERenderer.from_pretrained(model["id"], subfolder="shap_e_renderer", local_files_only=local,
                                                 cache_dir=str(cache), use_safetensors=False, torch_dtype=options["torch_dtype"])
        return pipeline_class.from_pretrained(model["id"], shap_e_renderer=renderer, local_files_only=local, **options)
    progress(f"Loading {model['name']}")
    try:
        try:
            pipeline = load(True)
        except (OSError, ValueError):
            progress(f"Downloading {model['name']} into the project cache (about {model['download_gb']} GB, first use)")
            pipeline = load(False)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"{model['name']} could not be loaded: {error}") from error
    seed, steps = int(payload.get("seed", 0)), int(payload.get("steps", STEPS))
    try:
        pipeline = pipeline.to(device)
        pipeline.set_progress_bar_config(disable=True)
        done = 0

        def step(module, arguments, output):
            nonlocal done
            done += 1
            check_cancel()
            progress(f"Shaping the model · step {min(done, steps)} of {steps}")
        hook = pipeline.prior.register_forward_hook(step)
        try:
            with torch.inference_mode():
                mesh = pipeline(subject, guidance_scale=GUIDANCE[kind], num_inference_steps=steps, output_type="mesh",
                                generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        finally:
            hook.remove()
        vertices, faces = mesh.verts.float().cpu().numpy(), mesh.faces.cpu().numpy()
        colors = np.stack([mesh.vertex_channels[name].float().cpu().numpy() for name in "RGB"], axis=1)
    finally:
        del pipeline
        if device != "cpu":
            torch.cuda.empty_cache()
    if len(faces) < 20 or not np.isfinite(vertices).all():
        raise RuntimeError("The model returned no usable shape. Try another description, photo or variant.")
    # The decoder returns linear colours; the file stores them as displayed.
    colors = np.clip(colors, 0, 1)
    colors = np.where(colors <= 0.0031308, colors * 12.92, 1.055 * colors ** (1 / 2.4) - 0.055)
    path = directory / "generated.ply"
    write_ply(path, vertices, faces, np.round(colors * 255).astype(np.uint8))
    record = {"model": model["name"], "model_id": model["id"], "licence": f"AI-generated with {model['name']} ({model['licence']})",
              "prompt": description, "seed": seed, "steps": steps, "device": device}
    if kind == "photo":
        record["photo"] = Path(payload["photo"]).name
    return path, record
