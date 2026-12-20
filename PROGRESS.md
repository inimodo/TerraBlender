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

## 2026-12-20 — Windows launcher

- Added `start.bat` to find or install Python and Blender, install the project's Python dependencies into `.venv`, and launch TerraBlender. Later launches reuse the environment when its dependencies are current. Added Windows line-ending configuration in `.gitattributes` and usage instructions in `README.md`.
- Verified Windows x64 wheel resolution for Python 3.14 and the Python and Blender package IDs in the official Windows Package Manager manifests. Checked the launcher probes, CLI entry point and installed dependencies in Cloud. All eight application tests passed.
- A native Windows run remains to be verified, including automatic installation through Windows Package Manager on a fresh machine.

## 2026-12-20 — Faster viewports, raster coverage and elevation downloads

- Replaced per-frame CPU polygon sorting with retained OpenGL mesh buffers, depth testing and visible-surface picking in both viewports. Kept the Qt fallback and added a reproducible viewport benchmark. On Cloud Mesa llvmpipe the 128×128 terrain benchmark took 14.8 ms per frame versus 558.8 ms with the Qt fallback (medians, one viewport).
- Updated raster import, terrain generation, scene publication, Blender assembly and area selection. Each TIFF has editable WGS 84 bounds and a bounds sidecar. Manual placement creates a geotagged project copy. Additional rasters expand the mosaic with per-source provenance, visible coverage outlines and support for legacy single-raster projects.
- Continued M4 with a cached Mapzen elevation provider, available through the Area dialog. The Cloud network policy returned HTTP 403 for the public bucket. Tile decoding, georeferencing and cache reuse were tested with a known Terrarium tile fixture.
- Updated the dependencies, README, roadmap, desktop and Blender integration tests. All 13 tests passed, including multi-file bounds entry, coverage, overlaps, gaps, both viewport paths and reopening a Blender scene with two DEMs and a packed orthophoto. The application wheel built successfully. Windows x64 wheels resolved for the new OpenGL dependency. Performance on a physical Windows GPU remains unmeasured.
- Next: verify a live terrain download with bucket access and continue M4 with orthophoto and street-imagery providers.

## 2026-12-20 — CityGML import and mesh validation

- Updated providers.py and geo.py to recognize single-component EPSG references wrapped in compound CRS syntax and reuse the coordinate transformer across buildings. Updated geometry.py to try alternate projections for narrow 3D surfaces and emit shared triangles once.
- Verified the supplied 109082.gml through the project worker. All 145 buildings imported and previewed without warnings. Blender validated all 145 meshes and exported building 004236 to the project scene. Added synthetic regression cases in tests/test_workflow.py.
- Future CityGML files with rings that intersect in every projection still require source geometry repair.
