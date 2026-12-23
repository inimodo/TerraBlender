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

## 2026-12-20 — Terrain detail, CityGML heights, redesigned interface and Windows 11

- Feedback addressed: a 1 m elevation GeoTIFF was shown at much lower detail; imported CityGML buildings were not visible; fixed options needed dropdowns; the interface needed a more professional design, a logo and an icon; Windows 11 needed better support.
- Terrain: terrain was capped at 128 × 128 samples and built with Python loops. It is now a vectorised grid at the source resolution, up to a selectable detail level (Preview 512, Standard 1,024, High 2,048 by default, Full 4,096 samples per tile side; orthophotos up to 16,384 px). Elevations, mesh, UVs and gradient normals are stored as `.npy`/`.npz`. Blender builds the mesh from the same arrays with `foreach_set`. The preview draws it with smooth hillshading, a mipmapped orthophoto texture and 4× MSAA. Elevation sampling is bilinear. A new **Rebuild terrain** job resamples the terrain after a detail change. Version 1 terrain grids still load.
- Missing buildings: CityGML heights stay in the file's height system. In a reproduction with Vienna-style data (EPSG:31256, ground ~4–16 m, consistent with Wiener Null) and a DEM at ~170 m, the buildings sat 136–166 m below the terrain and were hidden by it. This is most likely the cause of the reported problem but is not confirmed with the user's files. CityGML imports now offer a height reference: use the file's heights, place each building on the terrain (ground at the lowest terrain sample under its outline), the Vienna Wiener Null → Adriatic offset (+156.68 m) or a custom offset. The choice is stored with the source. The applied shift is recorded in each asset's elevation provenance. A banner reports measured buildings that sit far from the terrain. **Align heights** re-imports the retained file with stable building IDs. Compound CRS references now transform only the horizontal component, so no geoid conversion happens silently. Scene loading also catches any per-building failure instead of dropping all buildings.
- Interface: new menu bar (File, Data, Generate, View, Help), icon toolbar, start page with recent projects, dockable Buildings and Jobs panels with a status filter, property table, status dots, layer toggles per view, north arrow, status-bar badges (CRS, terrain spacing and vertices, renderer, counts) and a crash dialog with a log file. New theme (`theme.py`), 26 line icons, a new app icon (`resources/terrablender.svg/.ico/.png`) and wordmark logos (`logo.svg`, `logo-dark.svg`). Dialogs moved to `dialogs.py`. Dropdowns now cover licences, source CRS, height reference, CPU jobs, GPU devices (detected with `nvidia-smi`), terrain detail, generation stage, missing-height handling, storey-based estimated height, wall and roof materials (with a custom color picker) and façade details. Window layout and recent projects persist in an INI file.
- Windows 11: taskbar AppUserModelID, dark title bar and caption colour through DWM, Segoe UI Variable, pass-through high-DPI scaling with the viewports rendered at the device pixel ratio (picking verified at 150 % and 200 %), no console windows for the worker, Blender or `nvidia-smi`, and Blender discovery in Program Files. `start.bat` launches with `pythonw.exe` and adds a Start menu shortcut with the icon. `TERRABLENDER_CONSOLE=1` keeps the console.
- Files: `terrain.py`, `gl_view.py`, `viewport.py`, `heights.py` (new), `providers.py`, `generation.py`, `jobs.py`, `project.py`, `blender_worker.py`, `ui.py`, `dialogs.py` (new), `theme.py` (new), `system.py` (new), `__main__.py`, `resources/` (new), `scripts/build_icons.py` (new), `benchmarks/viewport.py`, `start.bat`, `pyproject.toml`, `README.md`, `logo.svg`, `logo-dark.svg` (new), `tests/test_heights.py` (new), `tests/test_desktop.py`, `tests/test_rasters.py`.
- Tests: 26 passed with Python 3.13. Blender integration ran through a bpy 5.3.1 module shim, because no Blender executable is available in Cloud. Coverage includes height references, horizontal-only compound CRS, mismatch detection, resolution limits, bilinear sampling, a terrain rebuild, generation with a vertical shift, dropdown dialogs and the height banner. The Blender terrain for a 1,500 × 1,500 m, 1 m DEM matched the preview arrays exactly (2.17 M vertices, coordinates and UVs). The full import took about 6 s and the scene loads in 1.7 s. Viewport benchmark on Cloud llvmpipe: 90 ms per frame at 512², 784 ms at 2,048².
- Known issues: not run on a physical Windows 11 machine, so the DWM title bar, Start menu shortcut, `pythonw` launch and GPU frame times are unverified. Blender 4.3 compatibility of the new terrain builder rests on stable mesh APIs but was only exercised with bpy 5.3. The user's own 1 m GeoTIFF and `109082.gml` were not available here. Confirm that the Wiener Null preset or **Place on terrain** fixes their scene. Very large terrains render slowly on software OpenGL; use a lower detail level there.
- Next: confirm both fixes with the user's data on Windows 11. Then continue M4 with orthophoto and street-imagery providers.

## 2026-12-20 — Orthophoto and street-imagery downloads (M4)

- Feedback: the UI redesign was approved. The user reports that CityGML buildings still do not appear in the source view; they deferred that issue and asked to continue the roadmap. It remains open (see Known issues).
- Orthophotos: new `imagery_provider.py` downloads Web Mercator tiles from basemap.at Orthofoto (Austria, about 0.3 m, CC BY 4.0), Sentinel-2 cloudless 2016 by EOX (worldwide, 10 m, CC BY 4.0; later non-commercial years are excluded) or a custom `https://` XYZ template with a required licence. It picks the finest zoom that fits the terrain detail's texture limit and 1,024 tiles. The tiles are mosaicked into a cropped EPSG:3857 RGB GeoTIFF with licence and attribution tags. The GeoTIFF is imported as an orthophoto source of the terrain through a new `fetch_orthophoto` job. Tiles and mosaics are cached per provider and level. Missing (404) tiles stay transparent, nodata 0. Measured black is lifted by one level so it is not mistaken for nodata.
- Street imagery: new `street_imagery.py` queries the Panoramax federation (`api.panoramax.xyz`, no key). It pages through results for areas up to 4 km² and up to 2,000 photographs. Only open licences are kept (CC BY-SA, CC BY, CC0, Etalab, LO, ODbL); others are counted and skipped. It downloads thumbnail, 2,048 px or original JPEGs over four connections. It stores a catalogue with each photograph's reported position, heading, time, camera, accuracy, licence, producer and hosting instance. An unreachable instance only marks its photographs as unavailable. The new job is `fetch_street_imagery`, and its state lists the catalogues.
- Shared `tiles.py` adds Web Mercator windows, a cached fetcher with missing-tile markers and size limits, and a small parallel fetcher.
- Interface:
  - A **Download** toolbar menu and **Data → Download open data** offer OSM buildings, elevation, orthophoto and street imagery.
  - In the area picker, the separate download buttons became a **Download** menu with a primary button for the chosen download.
  - New provider and image-size dialogs.
  - The source view shows street-photo camera positions with heading wedges in a **Street photos** layer. Clicking a marker opens the photograph with its metadata, licence, attribution and a Panoramax link.
  - Building properties list photographs within 40 m, and the status bar counts photographs.
  - **Data sources and attribution** (Data and Help menus) lists every source's provider, licence and attribution and copies them.
  - New download, camera and source icons.
- Files:
  - New: `tiles.py`, `imagery_provider.py`, `street_imagery.py`, `resources/icons/download*.svg`, `camera*.svg`, `source*.svg`, `tests/test_imagery.py`.
  - Changed: `jobs.py`, `project.py` (`set_state`, job labels), `viewport.py`, `ui.py`, `dialogs.py`, `region_picker.py`, `tests/test_desktop.py`, `README.md`, `TASK.md`.
- Tests:
  - All 30 passed.
  - New tests cover the orthophoto mosaic, a 404 tile, cache reuse, zoom selection, the coverage and template checks, and the orthophoto job texturing the terrain with recorded licence and attribution.
  - They also cover street-imagery paging, de-duplication, licence filtering, an offline instance, image reuse, the area limit and local photo positions.
  - On the desktop side, they cover the photo layer, marker picking, layer hiding, the nearby-photo property, the attribution table, and the download menu flows for both providers.
- Live checks from Cloud, for Vienna Stephansplatz (about 0.4 × 0.3 km):
  - basemap.at at zoom 19 (70 tiles, 11.6 s; a repeat run used the cache).
  - Sentinel-2 cloudless at zoom 14.
  - Panoramax: 46 of 46 CC BY-SA photographs at 2,048 px through the worker. The screenshot shows the textured terrain with camera markers.
  - `maps1`–`maps4.wien.gv.at` are blocked by the Cloud proxy, so the provider uses `mapsneu.wien.gv.at`.
- Known issues:
  - **CityGML buildings are still not visible for the user.** The cause is unconfirmed. The Wiener Null / place-on-terrain options from the previous session may not have been applied, or the file differs from the tested structure. The user's `109082.gml`, the GeoTIFF and the worker log are needed to diagnose it.
  - Photo markers are drawn as an overlay, so terrain and buildings do not hide them.
  - Positions and headings are the contributors' values; camera matching is M5.
  - The Panoramax web link uses the meta-catalogue viewer and was not verified in a browser.
- Next:
  - Diagnose the CityGML visibility with the user's data.
  - Then start M5: per-building ranking of street photographs by distance, heading and visibility, followed by camera matching.

## 2026-12-20 — Photographic façades (M5)

- Completed:
  - **Façade planes:** `facades.py` groups the wall faces of each building mesh into façade planes, using normal angle and plane offset. The footprint decides the outward side, and each plane gets per-corner UVs.
  - **Cameras:**
    - Perspective and 360° equirectangular cameras are built from Panoramax metadata.
    - The field of view comes from the camera metadata, or from the EXIF 35 mm focal length; the source is recorded.
    - A photo is skipped when it has no heading or field of view.
  - **Ranking:** photographs are ranked per façade by sampled coverage, incidence angle, distance and pixels per metre. 2D occlusion uses neighbouring building outlines with known heights.
  - **Camera matching:**
    - Pitch and roll are measured from the vertical vanishing point, using OpenCV line segments, RANSAC and SVD.
    - Heading (±10°) and camera height are then searched coarse to fine against the edges of the building outlines.
    - A refinement is accepted only inside the search range, when clearly better than the reported pose, and when distinct from the runner-up. Otherwise the reported heading and position are kept.
    - Eave lines are used only for measured (CityGML) heights.
  - **Projection:** Texture2LoD3-style projection at up to 4 cm per texel and 2,048 px. For each texel, the best unoccluded view wins; texels no photograph sees are transparent and show the wall colour.
  - **Generation and Blender:**
    - New generation stage `photos`, and a **Façade photos** option in the generation dialog.
    - The Blender worker builds "Photo façade" materials with packed textures over the wall colour, and per-corner UVs.
    - Each version writes `facade_photos.json` with the photos used, their licence and producer, reported and used poses, refinement and coverage.
  - **Preview:** the output view draws textured façades with a new textured shader. The building properties show a façade-photo summary.
  - **Data:**
    - The photo catalogue records projection, field-of-view source, pitch and roll.
    - `photo_positions` moved into `street_imagery.py`.
    - Overpass now falls back to `overpass.kumi.systems` and `maps.mail.ru` on errors, and records which endpoint answered.
- Files:
  - New: `facades.py`, `photo_facades.py`, `tests/test_facades.py`.
  - Changed: `street_imagery.py`, `generation.py`, `blender_worker.py`, `gl_view.py`, `viewport.py`, `dialogs.py`, `ui.py`, `project.py`, `providers.py`, `pyproject.toml` (adds `opencv-python-headless`), `tests/test_imagery.py`, `tests/test_workflow.py`, `README.md`, `TASK.md`.
- Tests:
  - All 35 passed, with the Blender integration running on the bpy 5.3.1 shim.
  - New tests on synthetic ray-traced façade photographs cover:
    - façade orientation and UVs;
    - ranking with occlusion;
    - pose refinement from a 4.5° heading error and a 9° pitch error: the pitch error after refinement is under 0.8°, and the projection error falls from 63.6 to 2.5 grey levels;
    - vanishing-point pitch and roll within 0.6°;
    - an end-to-end `photos` generation whose GLB embeds the texture and whose output preview is textured.
- Live validation at Vienna Stephansplatz:
  - Inputs: 143 OSM buildings and 46 Panoramax photographs. Only 17 photographs have a heading and field of view; 29 iPhone photographs lack a field of view.
  - The `photos` stage ran for 15 buildings in 26.5 s. Seven buildings received textures, for example Stephansdom (11 façades, 89% mean coverage), Haas-Haus (7) and Zwettlhof (4).
  - Tilt was measured in every perspective photo used. On the courtyard photo it gave +11.5°, against a reported 2°, and the outline overlay then followed the façade base.
  - An earlier wrong Domherrenhof texture (sky and street from a spurious −10° pose) is now correct.
- Known issues:
  - Textures are flat projections. People, vehicles and street furniture in front of a wall are painted onto it.
  - OSM heights can put roofs or sky into the top of a texture.
  - Only one photograph wins per texel: there is no seam blending or exposure matching.
  - Many crowd-sourced photos lack a field of view and are skipped.
  - Heading refinement is often rejected on repeating façades, which is conservative by design.
  - Texture2LoD3's own code (Semantic-SAM, rectification) is not used because its licence is unverified.
  - CityGML visibility for the user remains open and needs their file and log.
- Next:
  - Occluder masking (people, vehicles) on the GPU with an openly licensed segmentation model.
  - Multi-view blending.
  - Confirming the CityGML issue with the user's data.
  - Then M6.

## 2026-12-20 — Multi-file building import, project area outline, seamless terrain, automatic OSM

- Feedback addressed:
  - Import several `.gml` files at once.
  - Mark the project area in the source (left) view.
  - Remove the visible overlap of elevation GeoTIFFs.
  - Download OpenStreetMap buildings automatically for the project area. The download failed with "Choose an area of at most 25 km² per Overpass download".
- Completed:
  - **Multi-file building import:**
    - **Import → Buildings or CityGML** accepts several files.
    - One dialog lists them and applies its licence, CRS and height reference to each. Each file runs as its own job.
    - A building with the same ID in another file of a neighbouring CityGML tile is skipped when footprints overlap by 80% or more.
  - **Project area in the source view:**
    - The saved WGS 84 area is drawn as a dashed yellow outline draped on the terrain, labelled "Project area". There is a **Layers → Project area** toggle.
    - **Frame project** includes the area.
    - Saving the area redraws the views.
  - **Seamless terrain:**
    - **Cause:** overlapping rasters were cut into separate strips at every raster edge. Each strip padded its own edges and had its own colour ramp, so the overlaps showed as bands.
    - **Fix:**
      - Rasters that overlap or touch now form a cluster sampled on one shared lattice.
      - The lattice is split into blocks of at most the detail limit. Each block is warped with two extra cells of context.
      - Edge vertices and normals average the cells either side of the edge, so neighbouring blocks match exactly.
      - The preview uses one colour ramp for all tiles.
    - The 1 m detail is unchanged: the limit still applies per source raster.
  - **OpenStreetMap downloads:**
    - The limit is now 400 km² (was 25). Larger areas are split into ~2 × 2 km cells, fetched one at a time with a pause, and each cached by query.
    - Cells Overpass cannot answer (runtime error) are split into quarters.
    - Busy or unreachable servers are retried with backoff. A failed job keeps the saved cells, so retrying resumes.
    - Cells are merged with duplicate ways and relations removed, and job progress shows the cell count.
    - The area dialog's option **Download OpenStreetMap buildings when saving the area** (default on, stored as `auto_osm`) queues the download for the saved project area.
    - OSM footprints overlapping CityGML or GeoJSON buildings by half or more are skipped. Later measured imports replace overlapping OSM footprints without generated assets or jobs.
- Files: `terrain.py`, `viewport.py`, `providers.py`, `jobs.py`, `ui.py`, `dialogs.py`, `region_picker.py`, `project.py`, `README.md`; tests `tests/test_osm.py` (new), `tests/test_rasters.py`, `tests/test_desktop.py`, `tests/test_workflow.py`.
- Tests:
  - All 40 passed.
  - **New:** 49 km² cell download, merge, cache and import; splitting a dense cell; the 400 km² limit; OSM/measured deduplication both ways plus a CityGML tile twin; overlapping 1 m DEMs giving one lattice with matching seam heights (< 1 mm) and normals; multi-file dialog payloads, automatic OSM on save, and the outline drawn in the source view.
  - **Updated:** the Blender workflow test, because two touching DEMs now produce one terrain object.
  - **Reproduction:** four overlapping 400 m DEM tiles. Before: 10 strips with visible bands. After: one seamless tile; with Preview detail, 4 blocks with seam height differences of 0.015 mm.
  - **Live:** a 3 × 3 km area of central Vienna downloaded in 4 cells (6,019 buildings, 125 s including retries after Overpass 504s and connection resets).
- Known issues:
  - Very large areas take a while: 400 km² is about 100 cells.
  - Overpass availability varies.
  - The outline is drawn as an overlay, so hills do not hide it.
  - The CityGML visibility problem reported earlier still needs the user's file and log.
- Next: confirm with the user's data on Windows 11, then continue M5 with occluder masking and multi-view blending.

## 2026-12-21 — Fast loading of large projects (1,400 CityGML files)

- Completed:
  - **Imports:**
    - Several queued imports now run in parallel on all CPU cores. Each file is parsed and reprojected in its own process (`prepare_import`, spawn pool), then written to the database serially (`commit_import`).
    - Duplicate checks query only nearby buildings through indexed footprint bounds (`buildings_near`) instead of loading the whole project for every file.
    - Each import reuses its coordinate transformer, and the cancel check no longer queries the database per feature.
  - **Database version 2:** footprint bounds columns, plus indexes on `minx`, source and footprint span. Version 1 projects migrate when opened.
  - **Preview cache** (`preview_cache.py`):
    - Building previews are prepared once per source, on all cores, and saved to `cache/preview`. They are merged into one scene file, so a reopen reads a single file.
    - Building summaries no longer load footprints or surfaces.
  - **Source view:**
    - All buildings are drawn as one batch from one vertex buffer.
    - Status and selection colours come from a state texture, and picking uses owner IDs.
    - The software fallback draws the nearest 40,000 triangles.
  - **Interface:**
    - The building list is a virtual table model with a debounced search.
    - The jobs table updates incrementally and shows the newest 500 jobs.
    - The scene reload is throttled while jobs run on very large projects.
    - Loading progress appears in the status bar.
  - **Other:** façade neighbours and area selection use the bounds query.
- Files:
  - Changed: `project.py`, `providers.py`, `jobs.py`, `viewport.py`, `gl_view.py`, `ui.py`, `photo_facades.py`, `README.md`.
  - New: `preview_cache.py` and `tests/test_performance.py`.
  - Updated: `tests/test_desktop.py`.
- Tests:
  - All 43 tests passed, and pyflakes is clean.
  - New tests cover parallel imports with an integrity check, bounds queries, re-import deduplication, v1→v2 migration and preview cache reuse when the summary order changes.
  - Benchmark on 4 cores with software OpenGL, using 1,400 synthetic CityGML tiles (140,000 buildings, 538 MB):

    | | Before | After |
    |---|---|---|
    | Import, 80 files | 25.8 s | 3.1 s |
    | Import, 1,400 files | — | 52 s, constant time per file, database integrity ok |
    | First open | — | 28 s |
    | Later opens | — | 4.3 s |
    | Search | — | 0.3 s |
    | Select 11,100 listed buildings | — | 0.5 s |

  - Frames take about 0.3 s with software rendering of 2.2 million triangles; a hardware GPU draws the batch in one call.
- Known issues:
  - Output-view previews of generated buildings are still built per building.
  - Building summaries take about 1 s at 140,000 buildings.
  - The preview cache uses about 110 MB for 140,000 buildings.
- Next:
  - Measure on the user's Windows 11 machine with the real 1,400 files.
  - Batch the output-view previews.

## 2026-12-21 — Building workshop, auto generate and faster Texture2LoD3 façades

- Completed:
  - **Building panel (`workshop.py`):**
    - Clicking a building opens a dock with two linked orbit previews: **Input · LoD2**, the source surfaces coloured by orientation, and **Output · LoD3 target**, the generated Blender asset with its photo textures.
    - A summary of the result and inline dropdowns for every generation setting.
    - Every change is saved to `project.json` (`generation`, `workshop`) and restored when the project opens.
    - The panel shows job progress and status-aware messages (queued, generating, failed).
  - **Auto generate:**
    - When the shown building's job finishes, the next pending building is queued with the same settings and selected.
    - Order: the building list's order, search and filter, or the nearest pending building.
    - One building at a time. Buildings with any generation job are skipped, even before the scene reloads.
    - It respects a paused queue, turns itself off when nothing is left and resumes after reopening.
  - **Texture2LoD3 façade stage:**
    - Pose search scores all candidate poses of a scan in one vectorised pass (`alignments`).
    - Visibility tests solve each silhouette position once and only test outline edges near the ray fan.
    - Together these take three Stephansplatz buildings from 19.5 s to 6.9 s, with identical accepted poses.
    - Blending: other photographs are colour-matched to the dominant photograph, and only seams cross-fade (a Gaussian band of about 6 texels). An earlier whole-area weighted blend ghosted misregistered photographs and was rejected.
    - New per-generation settings, validated and recorded in `facade_photos.json`: candidates per façade, search radius, texel size, largest texture, pose refinement and seam blending.
    - Job progress reports texturing, camera matching, façade projection and the Blender step.
  - **Interface:** a visible toggle style for auto generate.
- Files:
  - New: `workshop.py`.
  - Changed: `ui.py`, `viewport.py` (empty-text and control-hint hooks), `facades.py`, `photo_facades.py`, `generation.py`, `jobs.py`, `theme.py`, `README.md`, `TASK.md`.
  - Tests: `tests/test_facades.py`, `tests/test_desktop.py`.
- Tests:
  - All 47 pass, and pyflakes is clean.
  - New:
    - batched and single pose scores agree for both projections;
    - blending matches exposure (error below 0.6× the hard-seam texture) without ghosting away from seams;
    - façade settings are clamped and carried through `generation_options`;
    - desktop workshop: preview, saved settings, generate, three-building auto chain, auto-off at the end and settings restored after reopening.
  - **Manual:** in the app with the real worker and Blender, auto generate produced three buildings in list order with the saved wall colour.
- Known issues:
  - Windows, doors and balconies are not modelled as geometry yet (M6). The LoD3 label marks the target, and the caption states what was generated.
  - People and vehicles in front of walls are still painted onto façades.
  - Auto generate runs one building at a time, even with several CPU workers.
- Next:
  - Occluder masking.
  - Opening detection for LoD3 geometry (M6).
  - Optionally run auto generate on several buildings in parallel.



## 2026-12-21 — M6: window and door geometry

- Completed:
  - **Opening detection (`openings.py`, new):** on each rectified façade texture, dark rectangles are found against the local background (median spread, morphology, connected components), their edges snapped to image edges within a limited reach, and filtered by metric size, aspect, fill, contrast and a minimum sill height. Door-sized openings at the ground become doors. Template matching completes rows (verified by contrast; repeats only on detected rows or ≥3 repeats above 3 m). Rows and columns are regularised and overlaps removed.
  - **Geometry:** openings are cut from each wall face (shapely difference, retriangulated in the face plane), with reveals, frame ring, a pane that keeps the photograph (`facade-N-glass` / `facade-N-door`) and a five-face sill. Reveals and sills use the façade's median photographed wall colour.
  - **Provenance:** `openings.json` lists every opening and marks the result `estimate: true` with the method; the Blender object carries `terrablender_openings`; summaries say "(estimated from photographs)". Procedural details are skipped when openings exist.
  - **Building panel:** new "Windows and doors · LoD3" section (Openings, Sensitivity, Reveal depth), saved like all other settings. Previews use a grid so input and output keep equal size. Properties list the openings.
- Files: new `openings.py`; changed `photo_facades.py` (returns rectified textures), `generation.py`, `blender_worker.py`, `workshop.py`, `ui.py`, `README.md`, `TASK.md`; tests `tests/test_facades.py`, `tests/test_desktop.py`.
- Tests: all 49 pass, pyflakes clean. New: synthetic façade (≥25 of 30 windows within 0.15 m, wall area exactly reduced by the openings, outward normals, four reveals per opening); photographic generation with openings (sizes, frames, textured glass); workshop opening settings saved and restored.
- Manual: Domherrenhof (Vienna e2e project) generated 40 windows on 2 façades; the close render shows recessed windows with frames and sills on the photo texture. On other Vienna façades the detector is precise on plain plaster, partial on a white building and finds nothing on a façade with sky-reflecting glass.
- Known issues: low recall on reflective or bright glass, shop fronts and occluded façades; a few false positives on glazed walls and chimneys; no balconies; occluders are still painted onto façades.
- Next: optional GPU segmentation backend (e.g. SAM 2 with a text-prompted detector) for openings, balconies, occluder masking.


## 2026-12-21 — M6: AI window and door segmentation

- Completed:
  - **`segmentation.py` (new, AI module):** Grounding DINO base (prompt "window. door.") detects openings tile by tile at native 800 px scale with 30 % overlap; boxes cut by inner tile borders are discarded, duplicates merged by NMS, and boxes enclosing two or more others (bays, shop fronts) dropped. SAM 2.1 small segments each box, tightening the outline and measuring fill. Both Apache 2.0, loaded lazily through PyTorch/Transformers, half precision on CUDA, one shared instance per device with a lock, weights cached in `<project>/cache/models` (local files first, download once).
  - **Device selection:** Automatic (project GPUs alternating, else CPU), CPU only, GPU 0, GPU 1. The job's Device column shows where it ran.
  - **`openings.py`:** `openings_from_candidates` applies the metric rules (sizes, sill, edges, coverage, SAM fill) and records rejection reasons; template completion for AI results only adds matches on floors *and* columns with detections. New settings `opening_device`, `opening_refine`; modes renamed: AI segmentation, Image analysis.
  - **Fallback:** without PyTorch/Transformers or models, image analysis runs and the summary and `openings.json` say so (`fallback`), never labelled as AI.
  - **Report:** `openings.json` names models, licences, device, prompt, proposal count and rejections; properties show models and device. Building panel: Run on, Outlines, install hint.
  - `pyproject.toml` extra `ai`; `scripts/install_ai.bat` installs CUDA (or CPU) PyTorch into the Windows environment.
- Results (CPU, 8 real Vienna façade textures from the e2e project): AI segmentation finds nearly all windows on the white Stephansplatz block where image analysis found about half, and removes the image-analysis false positives on the cathedral's glazing; SAM rejected the statue niche that the detector called a door. Domherrenhof end to end: 63 windows (was 40) from 112 proposals (rejected: 10 at façade edges, 8 by size, 2 not compact), about 10 s per façade on CPU.
- Files: new `segmentation.py`, `scripts/install_ai.bat`; changed `openings.py`, `generation.py`, `workshop.py`, `ui.py`, `dialogs.py`, `pyproject.toml`, `README.md`, `TASK.md`; tests `tests/test_facades.py`.
- Tests: 52 pass, 1 skipped (real models, opt-in with `TERRABLENDER_MODEL_CACHE`; passes locally on CPU). New: AI generation through a stand-in segmenter (group box rejected, models/licences/device recorded), fallback labelling without PyTorch, tiling/merge/SAM tightening.
- Known issues: GPU path not run on GPU hardware here (no CUDA device in the development container); speed and VRAM on the 2×16 GB target unmeasured. Arched/Gothic windows above 3.8 m are skipped. Model downloads are per project (≈1.1 GB) by the project-storage rule. Some signs and shop-front panes still pass as windows.
- Next: measure on the GPUs; balconies; occluder masking (the same detector can find people, vehicles and trees).


## 2026-12-21 — M6: balconies

- Completed:
  - **`balconies.py` (new):** `Balcony` (façade, left, right, slab bottom, railing top, depth, score). `balconies_from_candidates` keeps detector boxes labelled "balcony" that are 0.9–16 m wide, 0.6–4.5 m tall, at least 2 m above the ground, inside the façade and fully photographed. Boxes that also cover the door behind are cut to a 1 m railing. `regularise` aligns floors and edges and joins touching balconies on a floor. `attach_doors` turns windows behind a railing into balcony doors when, extended to the slab, they reach door height. `balcony_geometry` builds an 18 cm slab, a railing front and two railing sides as outward-facing boxes; the fronts carry the façade texture's UVs, sides and slab take sampled photo colours.
  - **Detection:** one detector pass with "window. door. balcony."; balconies are merged only among themselves (they legitimately enclose windows) and are not refined by SAM 2.
  - **Depth is a setting** (0.3–2 m, default 1.2 m): the report states `depth_source: setting (not measured)` and the summary says "assumed". Balconies need AI segmentation; without it the report says so.
  - **Safeguards against misprojected textures:** a façade whose window proposals are mostly (≥60 % of ≥15) of impossible size is skipped for openings and balconies, recorded as "façade skipped: photograph scale inconsistent". Row completion stays inside the detected grid and adds at most as many windows as were detected.
  - Building panel: Balconies and Projection rows, saved like all other settings; properties and output caption show the balcony summary. Blender: balcony, slab and railing materials.
- Files: new `balconies.py`; changed `segmentation.py`, `openings.py`, `generation.py`, `workshop.py`, `ui.py`, `blender_worker.py`, `README.md`, `TASK.md`; tests `tests/test_facades.py`, `tests/test_desktop.py`.
- Tests: 54 pass, 1 skipped (real models). New: candidates to balconies (terrace rejected, overlapping boxes joined, railing height), balcony doors, outward-facing closed parts with textured fronts, report labelling; end-to-end AI generation with a balcony and a balcony door; wrong-scale façade skipped; balcony settings saved and restored.
- Real data: a new test project in Vienna's Nordbahnviertel (63 OSM buildings via the OSM API because all Overpass servers failed, 100 Panoramax photos). Grounding DINO finds balconies in the raw panoramas. But most façade textures there are misprojected: the 360° helmet-camera photos put sky, street perspective or neighbouring buildings onto the walls. The pipeline then builds balconies and windows where the wrong photo shows them (e.g. staggered balconies taken from a building seen in perspective). The Stephansplatz benchmark is unchanged (same counts as before).
- Known issues: façade projection quality for these panorama sequences (pose/heading) is the limiting factor for real-world openings and balconies; the scale check catches only grossly wrong textures. Loggias are built as projecting balconies. Balcony railings are opaque panels showing the photograph.
- Next: diagnose and fix façade projection for 360° sequences (heading/pitch refinement, rejecting views that do not show the wall); then occluder masking.


## 2026-12-21 — Download robustness (orthophoto timeout)

- User report: **Download → Orthophoto** failed with `URLError: [WinError 10060]` (a connection timeout) and a raw traceback. basemap.at answered normally from the development container (about 0.7 s per tile), so it was a transient network timeout on the user's side; one failed tile ended the whole job.
- Completed:
  - `tiles.open_url`: every tile, photo, catalogue and elevation request retries timeouts, dropped connections and HTTP 408/425/429/5xx twice (after 2 s and 6 s), honouring Retry-After up to a minute.
  - Orthophoto: a tile that still fails no longer stops the download. The other tiles are fetched and cached, then the job fails with a readable message ("N of M orthophoto tiles could not be downloaded from <host> (timed out: N) … retry the job to fetch the rest"). **Retry** downloads only the missing tiles. If the first 16 tiles all fail, the job stops at once: "<host> could not be reached (timed out) … check the internet connection, a firewall or proxy". No partial orthophoto is written.
  - Elevation tiles and the Panoramax catalogue use the same retries, with a readable error.
- Files: `tiles.py`, `imagery_provider.py`, `elevation_provider.py`, `street_imagery.py`, `tests/test_imagery.py`.
- Tests: 55 pass, 1 skipped. New: retry after timeouts and a 503, a persistently failing tile (clear error, only that tile refetched on retry), early stop when offline. Manual: real basemap.at download of 70 tiles in 11 s.


## 2026-12-21 — Area map and Project Files tab

- User request: a 2D top-down map in **Choose area** to select the project area, and a "Project Files" tab with a tree of all imported assets. The user also reported an OpenStreetMap error from **Choose area** that "does not make sense".
- The OpenStreetMap error: saving the area always tried to download OpenStreetMap buildings, also in projects whose buildings came from CityGML. For a large area (e.g. the 1,400-file import) it showed a warning popup that the area was larger than the 400 km² Overpass limit. Fixes:
  - automatic OpenStreetMap download now defaults to off when the project already holds buildings (the choice is still saved per project);
  - above 400 km² the option is disabled and the reason is shown inline under the area size instead of a popup.
- Completed:
  - New `area_map.py`: native Qt top-down map in Web Mercator. It shows the project's terrain and orthophoto textures, building footprints, raster outlines and street photo positions over Natural Earth land, with an optional background (Project data only (offline), OpenStreetMap, basemap.at map or orthophoto). Tiles download in the background, are cached in `cache/basemap/` and credited on the map. The choice is saved in project settings (`area_basemap`).
  - Drawing: drag to draw; drag edges, corners or inside to adjust; right- or middle-drag pans; the wheel zooms at the cursor; Delete clears. Live size readout ("520 × 445 m · 0.23 km²"), two-way sync with the W/S/E/N fields, Fit area / Fit project data / Whole world, Use visible map.
  - Project layers are read in a background thread. With 140,000 footprints (1,400-file test project) the layers take about 6 s in the background; the footprints are pre-rendered into an image there. Drawing switches to per-footprint vectors below 8,000 visible footprints, and the project layers are cached between repaints, so repaints take 2–20 ms (was 1.8 s).
  - Removed the MapLibre/QtWebEngine map (`map/index.html`, `region.js`, MapLibre JS/CSS and licence). `land.js` stays for the offline background.
  - New `project_files.py` and a **Project Files** dock tabbed with **Buildings** (also in View). The tree shows: building data by provider (files, building counts, CRS, licence, import date); elevation and orthophoto GeoTIFFs; street imagery catalogues and photographs; generated terrain, building versions (active marked) and the Blender scene; caches; and logs, each with its size. It is read in a background thread and refreshed when the project changes (or when the tab is next shown). Expanded groups and the selection are kept. Filter, double-click to open the folder or select a generated building, and a context menu (Open file, Show in folder, Copy path).
- Files: new `area_map.py`, `project_files.py`, `tests/test_area_map.py`; rewritten `region_picker.py`; changed `ui.py`, `map/THIRD_PARTY.md`, `README.md`, `TASK.md`, `tests/test_desktop.py`; removed MapLibre files.
- Tests: 60 pass, 1 skipped. New: project layers in Web Mercator; drawing, resizing, moving, panning and clearing the area by mouse; field and map sync; inline OSM limit; Project Files tree contents, filter, building selection and tab placement. Manual: screenshots on the Stephansplatz and Nordbahnviertel projects (orthophoto, footprints and photos align with OpenStreetMap). A window layout saved before this change still gets the new tab. Project Files reads the 1,400-file project in 0.14 s (warm cache).
- Known issues: OpenStreetMap tiles follow the OSMF tile usage policy (light, cached interactive use); heavy use should switch to basemap.at or offline. The map does not support areas across the date line.
- Next: façade projection for 360° sequences (from the previous entry).


## 2026-12-21 — OpenStreetMap downloads for large project areas

- User report: **Download → OpenStreetMap buildings** failed for a 732 km² project area with a raw `ValueError` ("OpenStreetMap downloads are limited to 400 km²"). The download menu queued the job without checking the area; the limit was only enforced when the job ran.
- Completed:
  - The limit is raised from 400 to 2,500 km² (about 625 Overpass queries, run one at a time, within the public servers' fair-use guidance).
  - Areas larger than about 10 × 10 km are downloaded and imported in parts (`osm_parts`). Each part is imported as soon as it is downloaded, so buildings appear while the rest loads and memory stays bounded. The job shows "Part 3 of 9 · Downloading … cell 12 of 25".
  - A failed or cancelled job resumes on **Retry**: cells are cached, and parts already imported are skipped (matched by the checksum of their merged download). Parts without buildings (water, forest) are skipped rather than failing the job. The project CRS is chosen from the centre of the whole area.
  - The area dialog refuses an OpenStreetMap download above 2,500 km² inline, suggesting a smaller area or a local GeoJSON extract, so no failing job is queued.
  - `fetch_osm` has its own job handler (`Worker.fetch_osm`); `import_buildings` is unchanged for files.
- Files: `providers.py`, `jobs.py`, `region_picker.py`, `README.md`, `tests/test_osm.py`, `tests/test_area_map.py`.
- Tests: 61 pass, 1 skipped. New: a 620 km² job imported in 9 parts, failing in part 3 and resuming on retry without re-downloading or re-importing finished parts; the dialog refuses an oversized download. Overpass is not reachable from the development container, so a live download of a large area remains to be checked on the user's machine.
- Known issues: a 700 km² area takes roughly 200 requests (10–20 minutes) on the public servers. For whole cities a local extract (e.g. Geofabrik, converted to GeoJSON) is faster.

## 2026-12-21 — Overpass overload handling

- User report: an OpenStreetMap download stopped after 5 of 20 cells. overpass-api.de answered HTTP 502 (busy), overpass.kumi.systems returned an error page instead of JSON, and maps.mail.ru failed TLS verification ("self-signed certificate in certificate chain"). A cell was retried only three times within about 24 s, so a short overload ended the job.
- Completed:
  - Busy servers are waited for: 15, 30, 60, 120 and 240 s (about 8 minutes per cell), with progress "Overpass servers busy; retry 2 of 5 in 30 s (cell 6 of 20)". Cancelling also cancels the wait.
  - The two overpass-api.de servers (`lz4`, `z`) are tried directly after the balancer, so a 502 from one reaches the other. A server that answers is tried first for the following cells and parts; a busy one moves to the back.
  - A server whose certificate this computer does not trust is tried once, then skipped for the rest of the job ("certificate not trusted on this computer"). Retrying cannot fix it.
  - Error pages are read for their reason ("rate_limited", "runtime error …"). A query timeout on a dense cell splits the cell, as before.
  - Single-cell areas now get the same retries.
  - When the servers stay down, the job ends with a readable message: the reason per server, how long it waited, how many cells are saved (Retry continues from there), and the suggestion of a local Geofabrik extract.
- Files: `providers.py`, `jobs.py`, `README.md`, `tests/test_osm.py`.
- Tests: 62 pass, 1 skipped. New: a replay of the reported failure (502, error page, untrusted certificate) that recovers after two busy rounds, skips the untrusted server and keeps using the server that answered; a readable error when every server stays down.
- Known issues: the public Overpass servers can be overloaded for long periods. Not verified live: Overpass is blocked from the development container. Only instances listed in the OpenStreetMap wiki are used.

## 2026-12-22 — Import performance: CityGML and OpenStreetMap

- **Building previews:** triangulation is vectorized across all buildings of a source. Triangles and convex quads are taken directly. Other surfaces, including those with holes, are triangulated in one constrained-Delaunay call and mapped back to their own 3D vertices. Only surfaces whose projection is invalid use the exact per-surface path. On 2,500 real Vienna buildings this took 3.4 s instead of 19.8 s, with the same 5 failures (invalid source rings) and matching output: one building is re-triangulated with an equal area.
- **CityGML import:**
  - The parser resolves tag names once per document and uses C-level tag filters.
  - All surface rings of a file are reprojected in one call.
  - The import worker builds the file's previews and saves them under the key the viewport reads. Imported buildings no longer wait for a separate "Preparing previews" pass.
  - The viewport keeps per-source previews in memory while imports run and writes the combined scene file only once the sources stop changing. Reloads wait at least three times their last duration.
  - Preview files from the last 10 minutes are not removed as stale, because an import may be committing.
- **OpenStreetMap import:**
  - Ways are parsed, reprojected (one call), validated, serialized (`to_geojson`) and overlap-checked against measured buildings in bulk, with bounding-box pre-filtering.
  - Overpass answers are no longer parsed into polygons twice.
  - Large-area jobs download the next part while the current part imports. Requests to the public servers stay one at a time with the same pauses, and a stopped job stops its prefetch.
- **Measured on 4 cores, no GPU:**
  - 55 real Vienna LoD2 tiles (1 GB, 8,259 buildings) in the desktop app: jobs done at 18.8 s and scene ready at 21.9 s (before: 19.2 s and 45.6 s).
  - Worker only: 15.6 s including previews; the scene then loads in 0.5 s.
  - 60,000 synthetic OSM footprints over the same area: 8.1 s (before: 21.2 s), with identical results (48,972 imported, 11,028 duplicates of CityGML buildings).
- **Files:**
  - `src/terrablender/preview_cache.py`, `providers.py`, `geo.py`, `jobs.py`, `ui.py`.
  - `tests/test_heights.py`: new test that an import saves the viewport preview and that it equals a rebuild, with terrain-based heights.
  - `README.md`.
- **Tests:** 63 passed, 1 skipped; pyflakes clean.
- **Known issues:**
  - XML parsing is now the floor for CityGML, at about 0.5 s per 37 MB file per core with the standard C parser.
  - In the offscreen benchmark, the remaining UI pauses come from the software renderer; the GPU path was not measurable in Cloud.
  - Live Overpass downloads were not measurable because the host is blocked in Cloud.
- **Next:** profile on the user's 1,400-tile project and a Windows GPU machine; consider lxml parsing and a binary surface format if parsing remains the bottleneck.

## 2026-12-22 — World-creation workflow: map data, terrain tool, assets, placement, automatic Blender scene

- Request: easier flying, a source view with all raw inputs, an output view with generated results only, no manual Blender export, a terrain tool with a 1:X scale, generation of bridges and other large structures, an asset library and asset placement plans that can be updated later. The user also allowed any number of local AI models. `TASK.md` now records this workflow.
- Flying: the wheel sets the speed (shown in the view, shared by both views, saved between sessions). All other controls are unchanged.
- Source view: OpenStreetMap roads, railways, water, green areas, trees and street furniture (`fetch_map` job, `map_data.py`, `map_view.py`) as separate layers. Choosing a project area downloads them together with the buildings. The orthophoto can be hidden.
- Output view: only generated terrain, buildings and placed assets. The raw elevation no longer appears there. Projects made before this version keep their terrain in the output until it is generated again.
- Automatic scene: `scene_sync.py` compares wanted and published parts; a coalesced `sync_scene` job exchanges only changed parts in `output/city.blend` and keeps collections the user added. The previous file stays when an update fails.
- Terrain tool: `game_terrain.py` (even grid, chunks, smoothing, gap filling with a reported share, ground under buildings, levelled roads, orthophoto or map-painted texture, 16-bit heightmap). The game scale is applied when the Blender scene is written; project coordinates stay in real metres.
- CityGML: bridges, tunnels and other constructions are imported and generated without windows or balconies. Geometry without semantic surfaces is read, using the finest level of detail.
- Asset library: `asset_templates.py` (20 templates, 23 starter assets), import of 3D files, editing in Blender with automatic update on save, and AI creation with Shap-E (`asset_ai.py`). Shap-E replaced the first choice, TripoSG, whose source was not available here; Hunyuan3D is not used because its licence excludes the EU.
- Placement: `placement_plan.py` compiles plans from map data, street photos (Grounding DINO boxes, triangulated sight lines) and the orthophoto, with separately marked estimates. Object identities are stable, so edits survive updates. `placement.py` assigns assets; adding an asset does not need a new compilation. `detection.py` offers a standard and a large detector and caches detections per image.
- Interface: Terrain, Building, Assets and Placement panels as tabs on the left, matching toolbar buttons (Ctrl+1 to Ctrl+4), progress of the latest job in each panel, scene status above the output view, editing of single placed objects by clicking them. A banner lists generated buildings that no longer stand on the ground after elevation data changed. Layouts saved by earlier versions are ignored once. Combo boxes show an arrow.
- Changed as well: `viewport.py`, `gl_view.py` (map and instanced drawing), `terrain.py`, `generation.py`, `project.py`, `jobs.py`, `blender_worker.py`, `providers.py`, `segmentation.py`, `region_picker.py`, `project_files.py`, `workshop.py`, `theme.py`, `ui.py`, `pyproject.toml` (`diffusers` in the `ai` extra), `scripts/install_ai.bat`, README and tests.
- Camera tilt of 360° photos: `facades.panorama_tilt` measures it from vertical image lines and caches it per photo. Helmet panoramas in Vienna lean by 2° to 20° although their metadata reports none. Placement and façade matching use it. Photos with an EXIF rotation are now read upright in placement.
- Shap-E: the renderer is read from the complete weights file (weights only, no code execution), because its safetensors copy lacks the tables that build the mesh. Height and direction of imported and AI assets can be changed later under **Change…** (`adjust` mode).
- **Tests:** 76 passed, 1 skipped; pyflakes clean. New: `tests/test_world.py` (9 tests), panorama tilt, tilt cache with EXIF rotation.
- **Checks on real Vienna data (4 CPU cores, no GPU, Blender as the `bpy` module):**
  - Terrain 7.8 s, 23 starter assets about 10 s, placement plan with 1,065 objects 0.1 s, scale change 1.1 s, one regenerated building with scene update 1.7 s.
  - The whole workflow was run in the real window (offscreen) on a project from before this version: map download, terrain, starter library, plan, asset saved outside the app, scale 1:3. All jobs succeeded.
  - AI plan from 12 panoramas and 9 orthophoto tiles: 39 objects. The 5 photographed street lamps are 1 to 12 m from mapped ones, median 3.2 m (7.3 m over 7 lamps without tilt). This is a small sample.
  - Façade camera matching on 8 panoramas, with and without measured tilt: the same single match is accepted; the starting pose fits clearly better in 2 and slightly worse in 6. No façade improvement is claimed.
  - Shap-E made a usable bench from the words "a park bench" in 12 steps, 102 s on the CPU. The photo mode was not run.
- **Known issues:**
  - Not tested here: CUDA devices, Windows, the Blender desktop app (saving was simulated) and the large detector's speed. Memory figures in the interface are estimates.
  - Objects from street photos can be several metres off, because the photo positions themselves are. A photo find within 10 m of a mapped object of the same kind counts as that object, so a real second one nearby is left out.
  - Shap-E shapes are coarse. TripoSG was considered but not included.
  - Roads are part of the terrain texture and grading; there is no separate road or kerb geometry.
- **Next:** run on the user's GPU machine with real Blender; check detections in more areas; improve photo positions; road and kerb geometry; LODs and collision shapes for assets.

## 2026-12-22 — AI ground: materials generated from all sources, one-click setup

- Request: everything is installed by `start.bat`, with no extra scripts. The terrain must not show the orthophoto as it is. It must be generated from OpenStreetMap, orthophoto, CityGML and elevation together, with AI and in high quality.
- **Plan change:** AI model weights are kept once in a shared folder (`models` in the TerraBlender folder, or `TERRABLENDER_MODELS`) instead of in each project, because the setup runs before a project exists and they take about 27 GB. Weights already downloaded into a project are still used. All other data stays in the project.
- **Setup:** `start.bat` runs `first_start.py`: PyTorch build matching the NVIDIA driver, all packages, all models. Complete steps are skipped (0.1 s), interrupted downloads resume, and a failed download does not stop the start. `scripts/install_ai.bat` and the `ai` extra are gone.
- **Recognition** (`ground.py`, `landcover.py`, `orthophoto.py`, `street_ground.py`): every 0.2 m cell gets one of 17 materials and the reason: seen, mapped or concluded. Sources are FLAIR-HUB land cover on the orthophoto, OpenStreetMap roads, areas and surface tags, building outlines, steepness, and pavement recognised in street photos (SigLIP 2 on views straightened to the ground). The sun direction is measured, so shadows are not mistaken for dark ground.
- **Materials** (`ground_layouts.py`, `ground_materials.py`): a computed pattern in true size is painted by FLUX.2 klein, its relief is read by Marigold, then it is made seamless, freed of stains and matched to the local colour. Without AI the computed patterns are used and the report says so. Own texture files can replace any material.
- **Model** (`ground_mesh.py`, `ground_layers.py`): kerbs with ramps, rails with sleepers, zebra crossings and lane lines as geometry in closed chunks; up to 8 material layers per chunk, combined by height with a tint from the orthophoto. Blender and the output view use the same rule.
- **Interface:** surface settings and a material list with thumbnails, area shares and evidence in the Terrain panel (`material_list.py`): another variant, own words, paving pattern, own files. The orthophoto, map colours and plain surface remain available.
- Changed as well: `map_data.py` (crossings, road areas, more ground tags; projects made before need one new map download to get crossings), `game_terrain.py`, `blender_worker.py`, `gl_view.py`, `viewport.py`, `terrain.py`, `terrain_panel.py`, `ui.py`, `jobs.py`, `models.py` (new), `segmentation.py`, `asset_ai.py`, `generation.py`, `placement_plan.py`, `pyproject.toml`, README, TASK.
- **Road levelling:** heights now blend smoothly between neighbouring roads. Before, they jumped where the nearest road changed, which made the ground ten times rougher than the elevation data.
- **AI pictures are checked:** a picture whose borders do not join (score above 2.2; the 19 good ones scored 0.9 to 1.4, the bad one 6.1) gets a second attempt, then the computed pattern with a note. Water always uses computed waves unless it has its own description.
- **Tests:** 93 passed, 1 skipped; pyflakes clean. New: `tests/test_ground.py` (17 tests), `tests/conftest.py` (tests never download models).
- **Checks on real Vienna data (530 × 450 m, 4 CPU cores, no GPU):**
  - The complete job in the real worker with AI models: 12 materials at 512 px, of which 6 pictures were already painted, took about 27 minutes on the CPU. With finished materials the terrain and the scene update take about 50 s.
  - Ground: 40 % seen, 42 % mapped, 17 % concluded. 60 of 100 street photos were usable; they named the pavement correctly where the map also has it, except for one conflict, where the map wins.
  - `city.blend` rendered with Cycles and the output view agree. The street has continuous rails and kerbs, and the paving blocks are 20 cm.
  - Setup: run in a fresh environment with real `pip` and one real model download; the second start needed 0.1 s. The package sets for Windows (CPU, CUDA 12.6, 12.8 and 13.0) resolve.
- **Known issues:**
  - Not tested here: `start.bat` on Windows, CUDA devices, and AI materials at the default 1,024 px. Memory on a 16 GB card is planned for (models run one after the other, with a smaller size as fallback), not measured.
  - Zebra crossings and lane lines are covered by tests only. The Vienna test project has older map data without crossings, and the public map servers were not reachable for a new download.
  - Kerb height, rail profile, sleepers and marking patterns are usual dimensions. Road widths without a map tag are assumed.
  - The test area only has coarse elevation data (about 26 m), so its small-scale relief is not real detail.
- **Next:** run on the GPU computer, compare 1,024 and 2,048 px materials, check more areas (old town, countryside), grass and plants as geometry, roof materials with the same method.

## 2026-12-23 — Terrain generation for large areas

- **Reported error:** terrain generation stopped with `Unable to allocate 5.53 GiB for an array with shape (38528, 38528)`. For a project area of roughly 700 km² the ground cells are several metres wide, and the land-cover step enlarged each block of them back to 20 cm pixels. One block needed more than 80 GB.
- **Recognition** (`ground.py`, `landcover.py`, `orthophoto.py`): the model now reads the original orthophoto in pictures of about 2,000 pixels per side, whatever the area. Very large areas are read at up to 0.4 m per pixel (CPU: 0.6 m). Finished blocks are kept, so an interrupted run continues. Less free graphics memory leads to smaller batches instead of a failure. Where an orthophoto has pixels of more than 2 m, its colours are used and the report says so; on real data the model agreed with its 20 cm reading in only 36–46 % of the places at 3.4 m. The finest orthophoto wins where several overlap.
- **Limits:** up to 250 million ground cells with 64 GB of memory (before 60 million; computers with less memory keep 60 or 120 million). Shadows, steepness and colours are computed in strips or on limited rasters. Mask sizes follow the cell size and a total budget.
- **Plan change:** kerbs, rails and markings are only built for areas up to 30 km²; larger terrains show streets as materials. The panel states cell size and this limit before generation, the report afterwards.
- **Faster:** road areas of a city are joined in tiles on all cores; chunks are written in parallel (15 s to 6 s for 16 chunks, identical files); Blender loads each picture once and copies finished shaders (80 chunks: about 190 s to 7 s, node trees compared and identical).
- Out-of-memory errors now say what to do (`jobs.py`).
- Files: `ground.py`, `landcover.py`, `orthophoto.py`, `ground_layers.py`, `ground_mesh.py`, `game_terrain.py`, `blender_worker.py`, `terrain_panel.py`, `jobs.py`, `system.py`, `tests/test_ground.py`, README.
- **Tests:** 99 passed, 1 skipped; pyflakes clean. New tests cover block sizes and alignment, continuing after an interruption, coarse orthophotos, size limits, tiled road areas, streets divided among chunks, and the panel's hint.
- **Checks** (4 CPU cores, 15 GB of memory, no GPU):
  - A 27 × 27 km test city made of repeated Vienna data (204,000 buildings, 528,000 lines) with an orthophoto of 3.3 m: complete in 607 s before the faster road step, at most 9 GB of memory, 729 chunks. Blender file 62 s, output view 48 s.
  - The same city with an orthophoto of 0.6 m, continued after an interruption: complete, at most 8.6 GB of memory, no picture larger than 2,248 × 2,248 pixels.
  - The Vienna project (530 × 450 m) with the AI models gives the same ground as before in 99.2 % of the picture.
- **Known issues:** not tested on Windows, on a CUDA device, or with 250 million cells (this computer uses 60 million; about 25 GB are expected). The land-cover network itself was replaced by a colour rule in the 27 km test.
- **Next:** finer orthophotos for large areas (download in parts), so that the AI model can also read a whole city.

## 2026-12-23 — Streets that touch walls and borders

- **Reported error:** terrain generation after an OpenStreetMap import stopped with `'GeometryCollection' object has no attribute 'exterior'`. Where a street exactly touches a building wall or the border of the area, cutting it leaves lines and points beside the areas. The change for large areas earlier today let them through.
- **Fix** (`geo.py`, `ground.py`, `ground_mesh.py`): `clipped` cuts shapes and drops what only touches; `polygons` returns only polygons for any input. Road areas, sidewalks, kerbs and the streets of each chunk use them.
- **Tests:** 101 passed, 1 skipped; pyflakes clean. New: shapes that only touch, and streets along walls, project border and chunk borders.
- **Checks:** 380 random cities whose streets share edges with houses, borders and chunks, from painting to kerbs, rails and markings: no errors, and the ground of every chunk is complete. The earlier code failed in 24 of the first 80, partly in the kerb step that follows the reported error. The Vienna project with real map data generates with computed materials.
- **Known issues:** not run with the user's own map data, on Windows or on a CUDA device.
