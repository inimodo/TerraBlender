"""The local AI models TerraBlender uses, and the folder they are kept in.

``start.bat`` downloads all of them once. They are shared by every project, because together they take more than
30 GB. Weights that an earlier version downloaded into a project are used from there. This module only needs the
standard library, so the setup can read it before anything is installed.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    licence: str
    purpose: str
    download_gb: float
    files: tuple = ()               # patterns of the files to download; empty: all


HALF = ("*.json", "*.txt", "*fp16.safetensors")
MODELS = {model.id: model for model in (
    Model("IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet", "FLAIR-HUB land cover", "Etalab-2.0",
          "Terrain: recognises the ground in orthophotos", 0.4, ("*.safetensors", "*.yaml")),
    Model("google/siglip2-base-patch16-256", "SigLIP 2", "Apache-2.0",
          "Terrain: names the pavement seen in street photos", 1.5, ("*.json", "*.safetensors")),
    Model("black-forest-labs/FLUX.2-klein-4B", "FLUX.2 klein 4B", "Apache-2.0", "Terrain: creates the ground materials", 16.0,
          ("model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*")),
    Model("prs-eth/marigold-normals-v1-1", "Marigold normals", "OpenRAIL++-M", "Terrain: relief of the ground materials", 2.6, HALF),
    Model("IDEA-Research/grounding-dino-base", "Grounding DINO base", "Apache-2.0",
          "Façades and placement: finds windows, doors and street objects", 0.9, ("*.json", "*.txt", "*.safetensors")),
    Model("openmmlab-community/mm_grounding_dino_large_all", "MM Grounding DINO large", "Apache-2.0",
          "Placement: the thorough detector", 1.4, ("*.json", "*.txt", "*.safetensors")),
    Model("facebook/sam2.1-hiera-small", "SAM 2.1 small", "Apache-2.0", "Outlines of detected objects", 0.2,
          ("*.json", "*.safetensors")),
    Model("openai/shap-e", "Shap-E (text)", "MIT", "Assets from words", 1.8,
          ("*.json", "*.txt", "*fp16.safetensors", "shap_e_renderer/*.bin")),
    Model("openai/shap-e-img2img", "Shap-E (photo)", "MIT", "Assets from a photo", 2.1,
          ("*.json", "*.txt", "*fp16.safetensors", "shap_e_renderer/*.bin")),
)}


class Unavailable(RuntimeError):
    """A model is neither on this computer nor downloadable right now."""


def shared_folder() -> Path:
    """TERRABLENDER_MODELS, or ``models`` in the TerraBlender folder, or the user's data folder."""
    configured = os.environ.get("TERRABLENDER_MODELS")
    if configured:
        return Path(configured).expanduser()
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").is_file():
        return checkout / "models"
    base = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else os.environ.get("XDG_CACHE_HOME")
    return Path(base or Path.home() / ".cache") / "TerraBlender" / "models"


def stored(folder: Path, model_id: str) -> bool:
    snapshots = Path(folder) / f"models--{model_id.replace('/', '--')}" / "snapshots"
    return snapshots.is_dir() and any(any(item.iterdir()) for item in snapshots.iterdir() if item.is_dir())


def folder(model_id: str, project_cache: Path | str | None = None) -> str:
    """The Hugging Face cache folder that holds a model, or should receive it."""
    shared = shared_folder()
    if not stored(shared, model_id) and project_cache and stored(Path(project_cache), model_id):
        return str(project_cache)
    return str(shared)


def finished(model_id: str) -> Path:
    """A note next to the weights that their download was completed."""
    return shared_folder() / "complete" / f"{model_id.replace('/', '--')}.txt"


def available(model_id: str) -> bool:
    return finished(model_id).is_file() and stored(shared_folder(), model_id)


def fetch(model_id: str, progress=lambda message: None) -> Path:
    """The model's files, from disk when complete, else downloaded; interrupted downloads continue."""
    from huggingface_hub import snapshot_download

    model = MODELS[model_id]
    options = {"cache_dir": folder(model_id), "allow_patterns": list(model.files) or None}
    mark = finished(model_id)
    if mark.is_file():
        try:
            return Path(snapshot_download(model_id, local_files_only=True, **options))
        except (OSError, ValueError):
            pass
    progress(f"Downloading {model.name} (about {model.download_gb:g} GB, once for all projects)")
    try:
        path = Path(snapshot_download(model_id, **options))
    except Exception as error:      # Network, server and disk problems come as many different types.
        raise Unavailable(f"{model.name} could not be downloaded: {str(error).splitlines()[0] if str(error) else type(error).__name__}") from error
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text("\n".join(model.files), encoding="utf-8")
    return path
