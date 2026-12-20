<p align="center">
  <img src="logo.svg" alt="TerraBlender" width="360">
</p>

# TerraBlender

TerraBlender is a Python desktop application for turning geographic building and raster data into an editable, georeferenced Blender scene. The source and output views share the project's metric coordinate system. Building geometry, generation settings, source attribution and job history travel with the project directory.

## Install and start

### Windows

Double-click `start.bat` in the complete TerraBlender folder. It uses Windows Package Manager (`winget`) to install Python 3.14 and Blender when compatible installations are missing. It installs the Python dependencies into `.venv` and opens TerraBlender. The first run needs internet access and Windows may ask for permission to install Blender. Later launches reuse the environment when the dependencies are current.

If `winget` is unavailable, install 64-bit Python 3.11 or later and Blender 4.3 or later first. You can set `TERRABLENDER_BLENDER` to `blender.exe` at a custom location. [Python for Windows](https://www.python.org/downloads/windows/) · [Blender](https://www.blender.org/download/)

To reopen a project from Command Prompt, run `start.bat "C:\Projects\My Town"`.

### Linux

Use Python 3.11 or later and Blender 4.3 or later. Make `blender` available on `PATH` or set `TERRABLENDER_BLENDER` to its executable. Launch from a graphical session with Qt's platform dependencies installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
terrablender
```

To reopen a specific project, run `terrablender /path/to/project`.

## Build a scene

1. Select **New** and choose an empty directory. Use **Open** to restore a project.
2. Select **Import data** and load a GeoJSON polygon dataset or a CityGML file with explicit ground, wall and roof surfaces. GeoJSON defaults to longitude and latitude in WGS 84. Enter the source CRS for other coordinates. CityGML import expects X/Y/Z coordinate order.
3. Optionally select **Area** to choose geographic bounds or download OpenStreetMap buildings through Overpass. The map uses bundled Natural Earth land outlines and works offline. Overpass requires internet access to `overpass-api.de` and accepts areas up to 25 km². The project reuses a saved response for the same bounds.
4. Optionally import an elevation GeoTIFF in metres and a georeferenced orthophoto. TerraBlender aligns both to the project's local coordinates and retains the original inputs. When importing a replacement terrain, regenerate buildings whose base elevation should follow the new terrain.
5. Select buildings in the source view or in the building list. Ctrl-click adds or removes individual buildings. Filter the list by street when source addresses include a street. Choose **Generate selected** and enable a height estimate only if needed. The job queue shows progress, failures and the assigned device.
6. Open `output/city.blend` in Blender or use **Export** to copy the scene or the selected building's GLB. The scene keeps separate editable building collections and stores the CRS, origin and source attribution. **Regenerate stage** offers geometry, materials and inferred façade details for individual buildings.

Use the middle mouse button to pan and the wheel to zoom in either 3D view. Right-click enters mouse-look. Move with W/A/S/D, change elevation with Q/E, hold Shift to move faster and press Esc to release the mouse. **Top view** frames the project again.

## Scope and data quality

Footprint generation currently produces flat-roof extrusions. Source heights, estimates from tagged levels, user-authorized fallback heights and procedural façade details carry distinct provenance. CityGML imports use the supplied surfaces where available. Terrain with missing samples retains gaps. The application preserves previously published assets if a job fails and keeps original downloads and imports under `data/`.

The current workflow runs on the CPU. Street-image acquisition, Texture2LoD3 integration, photographic texturing, AI reconstruction, production mesh LODs, live CUDA scheduling and Unity validation remain on the project plan.

## Validate

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

The suite covers project persistence, stable building IDs, area selection, job control, desktop selection and Blender scene assembly with independent regeneration. The Blender integration test requires Blender on `PATH`.

See the project plan, development instructions and progress log. [TASK.md](TASK.md) · [AGENTS.md](AGENTS.md) · [PROGRESS.md](PROGRESS.md)
