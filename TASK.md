# TerraBlender — Project plan

## Goal

Generate a detailed, game-ready 3D recreation of any selected town or geographic region using freely available geographic and photographic data. Prioritize street-level appearance and editable, engine-independent Blender output for later use in Unity or other engines. No raw LiDAR processing is required.

## Workflow (user decision, 2026-12-22)

TerraBlender is a world-creation tool. Input data (elevation, orthophotos, buildings, OpenStreetMap, street photos) is collected and shown raw in the source view. The user then creates the world step by step, and only generated results appear in the output view:

1. **Terrain tool:** game-ready terrain from the available data, and the 1:X game scale (Größenverhältnis) for the whole output. The ground is generated, not photographed: orthophoto, OpenStreetMap, CityGML, elevation and street photos are combined into a raster of materials, local AI models create seamless PBR materials for it, and kerbs, rails and markings are geometry.
2. **Building tool:** houses, bridges and other large CityGML structures (Texture2LoD3 pipeline).
3. **Asset library:** the user's own small and movable objects (cars, trash cans, poles, traffic lights, trees), saved per project.
4. **Asset placement:** selectable placement plans compiled from orthophotos, street photos and OpenStreetMap. Plans and assets can be updated at any time and the output follows.

`output/city.blend` is never exported by hand: every change updates it in the background. Every tool reports its progress in the Jobs panel.

All setup happens in `start.bat`: Python, Blender, packages and AI models. No extra scripts. AI model weights are shared by all projects in one folder (about 27 GB); everything else stays in the project directory.

## Core application

- Python desktop UI (PySide6), with a functional layout and minimal decoration.
- New/open project: let users choose a working directory; keep the project portable and self-contained.
- Select a geographic area on an interactive map, or import user-provided data.
- Left 3D viewport: default top-down view of elevation, orthophotos, OpenStreetMap map data and low-LoD building shapes; red = pending, green = generated. Indicate selection, processing and failures distinctly.
- Right 3D viewport: show only generated results (terrain, buildings, placed assets) as in the current Blender output.
- Both views support selection and mouse-look fly mode (right-click, W/A/S/D, Q/E, wheel sets the speed, Shift; Esc releases the mouse).
- Select one building, a set of buildings, a street or a region. Generate or regenerate geometry, textures or details independently.
- Show a persistent job queue, per-building status, source coverage, progress, errors and GPU assignment.

## Project storage

    project/
      project.json                 # Settings, CRS, origin, region, providers
      project.db                   # SQLite: building IDs, jobs, versions, provenance
      data/
        elevation/ orthophotos/ osm/ citygml/ street_imagery/
      assets/
        buildings/<stable-id>/     # Geometry, textures, metadata, versions
        terrain/<version>/         # Chunks, textures, heightmap, report
        library/<asset-id>/        # The user's assets, with versions
        placements/<version>/      # Resolved positions of placed assets
      cache/
        camera_poses/ segmentation/ depth_maps/
      output/
        city.blend                 # Canonical assembled scene
        textures/ tiles/
      logs/

All downloaded and user-imported inputs live inside the project. Preserve original sources and attribution. Keep valid assets when jobs fail; use versioned or atomic replacements and resumable jobs. Use a shared projected metric CRS and local origin to avoid large coordinate precision problems.

## Data sources

| Layer | Preferred | Fallback |
|---|---|---|
| Building geometry | Open municipal LoD2 / CityGML | OSM, Overture footprints, heights and roof tags |
| Terrain | National/regional elevation rasters | Copernicus DEM or other available DEM |
| Roofs | LoD2 geometry, aerial orthophotos | Surface-height rasters, estimated/procedural roofs |
| Façades | Mapillary, KartaView | User photos, procedural materials, AI completion |
| Roads and vegetation | OSM, open municipal datasets | Land-cover data and procedural placement |

Use provider adapters, caching, rate limits and coverage checks. Support finished elevation rasters even when derived from LiDAR, without requiring point-cloud processing. Keep licence and provenance records; worldwide coverage and detail vary.

## Per-building generation pipeline

1. **Acquire:** Find the footprint, base geometry, height/roof data, aerial imagery and nearby street images; preserve IDs and metadata.
2. **Align:** Transform sources into the project CRS, estimate/refine camera poses with COLMAP/OpenCV as needed, evaluate visibility, occlusion and image quality.
3. **Geometry:** Convert LoD2 geometry or generate walls/roofs from footprints, elevations and tags (Blender, Trimesh, Shapely).
4. **Texture2LoD3:** Integrate its façade matching, rectification, Semantic-SAM extraction and projection methods as a modular stage. Adapt its research code and input formats for supported open imagery providers. Validate reuse licences and replace incomplete dependencies as needed.
5. **Detail:** Use multi-view texturing/OpenMVS, SAM 2/Grounding DINO and optional depth estimation to locate and reconstruct windows, doors, balconies and other visible features. Use procedural rules for repeatable architectural details.
6. **Materials:** Bake UVs and photo textures; estimate PBR maps. Optionally upscale or fill missing areas with locally licensed AI models. Mark estimated detail explicitly.
7. **Game assets:** Generate clean meshes, configurable texture resolution, render LODs, simple collision meshes, and stable material identifiers.
8. **Publish:** Save the building asset and generation record, update its status, assemble the Blender scene and refresh the output preview. Regeneration affects only the selected stages and dependent assets.

## Technical stack

- UI: PySide6; a native top-down Qt map of the project's data for area selection (optional cached OpenStreetMap or basemap.at background); ModernGL or a suitable Qt-compatible 3D renderer for dual viewports.
- GIS: GDAL/Rasterio, GeoPandas, Shapely, PyProj; CityGML conversion as needed.
- Reconstruction: Texture2LoD3, COLMAP, OpenCV, OpenMVS/MVS-Texturing.
- Local AI: PyTorch/CUDA; evaluate SAM 2, Grounding DINO, Depth Anything V2, Real-ESRGAN and optional image inpainting. Verify model compatibility, memory needs and licences before enabling.
- Jobs: multiprocessing workers, SQLite queue, configurable GPU scheduling, pause/cancel/retry and crash recovery.
- Export: background Blender processes using bpy, canonical .blend with editable collections, materials and geographic metadata. Generate per-asset GLB previews from the same Blender assets; serialize final scene writes.
- Hardware target: RTX 5080 (16 GB), second RTX 5060-series GPU (16 GB as specified), 64 GB RAM. Treat VRAM as per-device; schedule independent tasks on each GPU. Use CPU for GIS and other suitable stages.

## Implementation milestones

- [x] **M1 — Foundation:** Project creation/opening, storage schema, data import, logging, worker queue, configuration.
- [x] **M2 — Source view:** Map region selection, terrain loading, low-LoD buildings, top-down and fly camera, selection and status colors.
- [x] **M3 — Output view:** Individual building geometry generation, .blend assembly, GLB export, preview from Blender meshes and materials, output sync, per-building updates and regeneration.
- [ ] **M4 — Data adapters:** Download/cache open building, terrain, orthophoto and street imagery; align coordinates and report coverage.
  - Implemented cached OSM buildings, Mapzen elevation, orthophoto (basemap.at, Sentinel-2 cloudless 2016, custom XYZ) and Panoramax street-imagery downloads with provider licences and an attribution list, multi-raster import, alignment, map coverage outlines and per-building street-photo coverage. Remaining: live verification of Overpass and Mapzen with network access, and a national DEM provider for 1 m terrain downloads.
- [ ] **M5 — Photographic façades:** Camera matching, visibility ranking, Texture2LoD3 integration and high-resolution texture projection; validate on a street of 10–20 buildings.
  - 2026-12-20: Ranking, occlusion, camera matching (vanishing-point tilt plus outline-edge heading and height search), Texture2LoD3-style projection, Blender materials and textured output preview are done. Validated on 15 buildings at Vienna Stephansplatz with Panoramax photos. Open: more photos with field of view, multi-photo blending, and removing occluders such as people and vehicles.
  - 2026-12-21: Building workshop panel with LoD2 input and textured output previews, saved per-project generation settings and auto generate; façade texturing 2.8× faster (batched pose search, visibility pruning); exposure matching with seam-only blending. Open: occluder removal and window/door geometry (M6).
  - 2026-12-21: Window and door geometry from rectified façade photographs: detection, row completion, regularisation, recessed cuts with reveals, frames, textured panes and sills; labelled as estimates in `openings.json`. Open: AI segmentation backend, balconies, occluder masking.
  - 2026-12-21: AI window and door segmentation (Grounding DINO + SAM 2, local, GPU or CPU) with configurable device, project-local model cache and labelled fallback to image analysis.
  - 2026-12-21: Balconies from AI segmentation: slab and railing geometry with photographed fronts, balcony doors, projection as a labelled setting; scale-consistency check skips misprojected façades. Open: façade projection quality for 360° helmet-camera sequences (Nordbahnviertel test).
- [ ] **M6 — Game detail:** Local AI segmentation, window/door/balcony geometry, PBR materials, roof textures, missing-detail completion, LODs and collision meshes.
- [ ] **M7 — City scale:** Roads, vegetation, street furniture, geographic tiles, multi-GPU scheduling, recovery and large-area performance.
  - 2026-12-22: Map data in the source view, terrain tool with chunks, heightmap and game scale, asset library (templates, 3D files, Blender editing, Shap-E), placement plans (OpenStreetMap, street photos and orthophoto with Grounding DINO, labelled estimates), bridges and other CityGML structures, automatic incremental `city.blend`. Open: LODs and collision for assets, traffic sign types, validation of detections on more areas and on CUDA devices.
  - 2026-12-22: AI ground: material raster from all sources with evidence per cell, generated PBR materials, layered terrain material in Blender and the output view, kerbs, ramps, rails and markings. Open: run on CUDA devices.
- [ ] **M8 — Release:** Test Blender output and Unity interchange, document install/setup, providers, limitations and project portability.

## Acceptance criteria

Select a building in the source view and generate it. Its status becomes green only after its valid asset is saved and displayed in the output view. Reopen the project and see the same state. Regenerate one stage of one building without rebuilding unrelated assets. Export a georeferenced, editable Blender scene that can be used to prepare a street-level game environment.

Exact reconstruction depends on available imagery and geometry. Preserve source evidence and separate verified features from AI estimates.
