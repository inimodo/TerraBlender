"""Setup that ``start.bat`` runs before every start: Python packages, PyTorch for the graphics card and the AI models.

The first run installs and downloads everything; later runs find the setup complete within a second. Run with the
environment's Python. Only the standard library is used until the packages are installed.

Settings (environment variables): TERRABLENDER_MODELS chooses the model folder, TERRABLENDER_SKIP_MODELS=1 postpones
the downloads (each model is then downloaded when it is first needed), TERRABLENDER_TORCH_INDEX sets the PyTorch source.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
TORCH_INDEX = "https://download.pytorch.org/whl/"
# Oldest CUDA version a driver must support, and the PyTorch build that then fits best.
BUILDS = ((13.0, "cu130"), (12.8, "cu128"), (12.0, "cu126"))
ATTEMPTS = 4


def say(text: str = "") -> None:
    print(text, flush=True)


def graphics_cards() -> tuple[list[str], float | None]:
    """Names of the NVIDIA cards and the newest CUDA version their driver supports."""
    program = shutil.which("nvidia-smi")
    if not program:
        return [], None
    try:
        names = subprocess.run([program, "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        status = subprocess.run([program], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return [], None
    if names.returncode:
        return [], None
    found = re.search(r"CUDA Version:\s*(\d+\.\d+)", status.stdout)
    return [line.strip() for line in names.stdout.splitlines() if line.strip()], float(found[1]) if found else None


def torch_build(cards: list[str], cuda: float | None) -> str:
    if not cards:
        return "cpu"
    return next((name for lowest, name in BUILDS if (cuda or 0) >= lowest), "cpu")


def installed(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def fits(version: str | None, build: str) -> bool:
    """Whether an installed PyTorch can use this computer's graphics cards. Any CUDA build is kept."""
    return bool(version) and (build == "cpu" or "+cu" in version)


def requirements() -> list[str]:
    project = tomllib.loads((CHECKOUT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return [re.split(r"[^A-Za-z0-9_.-]", line, maxsplit=1)[0] for line in project["dependencies"]]


def pip(*arguments: str) -> bool:
    return subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *arguments], cwd=CHECKOUT).returncode == 0


def fingerprint(build: str) -> str:
    return hashlib.sha256((CHECKOUT / "pyproject.toml").read_bytes() + f"{build} {sys.version}".encode()).hexdigest()


def install_packages(cards: list[str], cuda: float | None) -> bool:
    build = torch_build(cards, cuda)
    note = Path(sys.prefix) / "terrablender-setup.json"
    try:
        known = json.loads(note.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    current = fingerprint(build)
    if known.get("setup") == current and installed("terrablender") and all(installed(name) for name in requirements()):
        return True
    if cards:
        say(f"Graphics cards: {', '.join(cards)}")
        if build == "cpu":
            say("The NVIDIA driver is too old for the AI models. Update it and start again to use the graphics card.")
    else:
        say("No NVIDIA graphics card found: the AI models will run on the processor, which is slow.")
    if not fits(installed("torch"), build) or not installed("torchvision"):
        say(f"Installing PyTorch ({build})...")
        index = os.environ.get("TERRABLENDER_TORCH_INDEX") or TORCH_INDEX + build
        # A processor-only build has to be replaced even when its version number is the same.
        again = ["--force-reinstall", "--no-deps"] if installed("torch") else []
        if not pip("install", "--no-input", *again, "torch", "torchvision", "--index-url", index):
            say("PyTorch could not be installed. Check the internet connection and start again.")
            return False
    say("Installing TerraBlender and its Python packages...")
    if not pip("install", "--no-input", "--editable", ".") or not pip("check"):
        say("The Python packages could not be installed. Check the internet connection and start again.")
        return False
    note.write_text(json.dumps({"setup": current, "torch": build, "cards": cards}), encoding="utf-8")
    return True


def download_models() -> bool:
    """Download what is missing. A failure does not stop the start: the models are fetched again when they are needed."""
    sys.path.insert(0, str(CHECKOUT / "src"))
    importlib.invalidate_caches()
    from terrablender import models

    missing = [model for model in models.MODELS.values() if not models.available(model.id)]
    if not missing:
        return True
    folder = models.shared_folder()
    if os.environ.get("TERRABLENDER_SKIP_MODELS") == "1":
        say(f"{len(missing)} AI models are not downloaded yet (TERRABLENDER_SKIP_MODELS is set).")
        return False
    folder.mkdir(parents=True, exist_ok=True)
    total = sum(model.download_gb for model in missing)
    say()
    say(f"Downloading {len(missing)} AI models, about {total:.0f} GB, to {folder}")
    say("This happens once. You can close this window at any time: the download continues with the next start.")
    free = shutil.disk_usage(folder).free / 1e9
    if free < total + 2:
        say(f"Only {free:.0f} GB are free on this drive. Free some space, or set TERRABLENDER_MODELS to a folder on another drive.")
        return False
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    failed = []
    for number, model in enumerate(missing, 1):
        say(f"\n[{number}/{len(missing)}] {model.name} · {model.download_gb:g} GB · {model.licence}\n      {model.purpose}")
        for attempt in range(1, ATTEMPTS + 1):
            try:
                models.fetch(model.id)
                break
            except KeyboardInterrupt:
                raise
            except Exception as error:      # Any network, server or disk problem.
                say(f"      {type(error).__name__}: {str(error).splitlines()[0] if str(error) else 'download failed'}")
                if attempt < ATTEMPTS:
                    time.sleep(3 * attempt)
        else:
            failed.append(model.name)
    if failed:
        say(f"\nNot downloaded: {', '.join(failed)}. TerraBlender starts without them and tries again when they are needed.")
    return not failed


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    cards, cuda = graphics_cards()
    if not install_packages(cards, cuda):
        return 1
    try:
        download_models()
    except KeyboardInterrupt:
        say("\nDownload paused. It continues with the next start.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
