"""Platform helpers: Blender discovery, GPU detection and quiet subprocesses."""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path


# Keep worker, Blender and probe processes from opening console windows on Windows.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def background_flags() -> dict:
    if sys.platform == "win32":
        return {"creationflags": NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def memory() -> tuple[float, float] | None:
    """Installed and free memory in bytes, or None when the system does not tell."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                    (name, ctypes.c_uint64) for name in ("total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended")]
            status = Status()
            status.length = ctypes.sizeof(Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return float(status.total), float(status.free)
        with open("/proc/meminfo", encoding="ascii") as file:
            values = {line.split(":")[0]: float(line.split()[1]) * 1024 for line in file}
        return values["MemTotal"], values["MemAvailable"]
    except (OSError, KeyError, ValueError, AttributeError):
        return None


def version_key(path: str) -> tuple:
    return tuple(int(part) for part in re.findall(r"\d+", Path(path).parent.name)) or (0,)


def find_blender() -> str | None:
    """Return a Blender executable from TERRABLENDER_BLENDER, PATH or the standard install folders."""
    configured = os.environ.get("TERRABLENDER_BLENDER")
    if configured:
        return shutil.which(configured) or (configured if Path(configured).is_file() else None)
    found = shutil.which("blender")
    if found:
        return found
    candidates = []
    if sys.platform == "win32":
        for root in {os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramW6432", ""),
                     os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")}:
            if root:
                candidates += glob.glob(os.path.join(root, "Blender Foundation", "Blender*", "blender.exe"))
        steam = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                             "Steam", "steamapps", "common", "Blender", "blender.exe")
        candidates += [steam] if os.path.isfile(steam) else []
    elif sys.platform == "darwin":
        candidates += ["/Applications/Blender.app/Contents/MacOS/Blender"]
    candidates = [path for path in candidates if os.path.isfile(path)]
    return max(candidates, key=version_key) if candidates else None


@lru_cache(maxsize=1)
def cuda_devices() -> tuple[dict, ...]:
    """Detected NVIDIA devices as dictionaries with index, name and memory in GiB."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return ()
    try:
        output = subprocess.run(
            [executable, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    devices = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            try:
                memory = round(float(parts[2]) / 1024, 1)
            except ValueError:
                memory = None
            devices.append({"index": int(parts[0]), "name": parts[1], "memory_gb": memory})
    return tuple(devices)


def user_log_directory() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Logs"
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    directory = base / "TerraBlender"
    directory.mkdir(parents=True, exist_ok=True)
    return directory
