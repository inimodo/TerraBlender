# TerraBlender — Progress

## 2026-12-20 — Initial planning

- Completed: agreed on the project-based architecture, two 3D viewports, independent building generation, Texture2LoD3 integration and Blender output.
- Files: AGENTS.md, TASK.md, README.me, logo.svg, PROGRESS.md.
- Tests: documentation only; no application code or runtime tested yet.
- Known issues: worldwide data availability, image alignment, model licences and Texture2LoD3 integration must be validated during implementation.
- Next: M1 — project storage, schema, import and job infrastructure.

## 2026-12-20 — First runnable desktop application

- Completed portable projects, a persistent CPU job queue, source and output viewports, region and building selection, and independent building generation. Added local GeoJSON, CityGML and GeoTIFF imports and a cached OpenStreetMap provider. The project keeps stable IDs, source attribution and asset versions. Generation writes editable Blender collections, per-building GLB files and previews from the Blender meshes.
- Added the `src/terrablender` application package and offline map assets, `pyproject.toml`, `.gitignore` and the test suite. Updated `README.md` and marked milestones M1 through M3 in `TASK.md`.
- Eight tests passed with Python 3.12 and Blender 4.3.2. The tests verified project reopening, queue control, CityGML surfaces, desktop selection, georeferenced terrain with a packed orthophoto, and independent material regeneration. Failure testing confirmed that the previous Blender scene and valid assets survived a failed job. The package wheel built successfully.
- The Cloud proxy denied the Overpass endpoint. The environment draft contains the install and startup instructions and the required hostname for review. Cloud's QtWebEngine sandbox rejected the WebGL renderer during a separate probe. The tested offline software map remains available.
- Next, validate a live Overpass import after the environment policy is updated. Continue M4 with additional providers and street imagery. Photographic façades, local AI, GPU scheduling, production LODs and Unity validation remain on the project plan.
