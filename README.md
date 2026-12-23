<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo-dark.svg">
    <img src="logo.svg" alt="TerraBlender" width="420">
  </picture>
</p>

# TerraBlender

TerraBlender is a Python desktop application for turning geographic building and raster data into an editable, georeferenced Blender scene. The source and output views share the project's metric coordinate system. Building geometry, generation settings, source attribution and job history travel with the project directory.

## Install and start

### Windows

Double-click `start.bat` in the complete TerraBlender folder. That is the whole setup; there are no other scripts to run. The first start:

1. installs Python 3.14 and Blender with Windows Package Manager (`winget`) if no compatible version is found;
2. installs the Python packages into `.venv`, with the PyTorch build that matches your NVIDIA driver, or the CPU build without one;
3. downloads the AI models, about 27 GB, into the `models` folder;
4. opens TerraBlender.

The first start needs internet access and about 45 GB of free disk space, and Windows may ask for permission to install Blender. Later starts skip everything that is complete. An interrupted model download resumes. If a model cannot be downloaded, TerraBlender still opens, uses its simpler methods and says so in the results; the next start tries again.

| Variable, set before `start.bat` | Effect |
|---|---|
| `TERRABLENDER_MODELS` | Another folder for the AI models, for example on a larger drive |
| `TERRABLENDER_SKIP_MODELS=1` | Starts without downloading models |
| `TERRABLENDER_TORCH_INDEX` | Another PyTorch package index |

On Windows 11 the first launch adds **TerraBlender** to the Start menu with its own icon. The application runs without a console window, uses a dark title bar and groups under its own taskbar icon. It renders the 3D views at the display's scale factor. Background jobs and Blender also run without console windows. Unexpected errors open a dialog and are written to `%LOCALAPPDATA%\TerraBlender\terrablender.log`. Set `TERRABLENDER_CONSOLE=1` before running `start.bat` to keep the console attached for troubleshooting. TerraBlender finds Blender in `TERRABLENDER_BLENDER`, on `PATH`, or under `Program Files\Blender Foundation`.

If `winget` is unavailable, install 64-bit Python 3.11 or later and Blender 4.3 or later first. You can set `TERRABLENDER_BLENDER` to `blender.exe` at a custom location. [Python for Windows](https://www.python.org/downloads/windows/) · [Blender](https://www.blender.org/download/)

To reopen a project from Command Prompt, run `start.bat "C:\Projects\My Town"`.

### Linux

Use Python 3.11 or later and Blender 4.3 or later. Make `blender` available on `PATH` or set `TERRABLENDER_BLENDER` to its executable. Launch from a graphical session with Qt's platform dependencies installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python src/terrablender/first_start.py
terrablender
```

`first_start.py` does the same setup as on Windows: it chooses the PyTorch build and downloads the AI models.

To reopen a specific project, run `terrablender /path/to/project`.

## How it works

TerraBlender turns collected data into a 3D city for a game. The **source** view shows the raw input: elevation, orthophoto, building shapes, OpenStreetMap map data and street photo positions. The **output** view shows only what was generated. The buttons in the toolbar follow the order of the work:

1. **Terrain** creates the ground and sets the game scale (1:X).
2. **Buildings** generates houses, bridges and other large structures.
3. **Assets** holds your library of small objects, such as cars, lamps, trees and trash cans.
4. **Placement** puts those assets where the data shows them.

You never export by hand: `output/city.blend` is updated in the background after every change. The dot above the output view shows whether it is up to date, and each step appears in the **Jobs** panel.

## Build a scene

1. Select **New project** and choose an empty folder, or open a project from the start page's recent list or **File → Open recent**.
2. Select **Import → Buildings or CityGML** and load GeoJSON polygon datasets or CityGML files with explicit ground, wall and roof surfaces. You can select several files at once. One dialog sets the licence, CRS and height reference for all of them, and each file is imported as its own job. A building that appears in two neighbouring CityGML tiles, with the same ID and footprint, is imported once. Choose the licence and source CRS from the dropdowns, or type any other value. GeoJSON defaults to longitude and latitude in WGS 84. CityGML import expects X/Y/Z coordinate order and keeps the file's heights unchanged. For a compound CRS, only the horizontal part is transformed.
3. For CityGML, choose a **Height reference**:
   - **Use heights from the file** keeps the measured heights.
   - **Place each building on the terrain** shifts each building so its ground surface meets the lowest terrain sample under its outline.
   - **Vienna · Wiener Null → Adriatic** adds 156.68 m. Vienna's city survey heights use Wiener Null, while national elevation models use the Adriatic datum.
   - **Custom offset** adds a value you enter.

   TerraBlender records the choice with the source and the applied shift with every generated building. When measured buildings sit far above or below the terrain, a banner explains the mismatch. **Align heights…** in the banner, or **Data → Align building heights**, re-imports the retained file with another reference. Building IDs stay the same.
4. Select **Choose area** to set the project area on a top-down map of the project: terrain and orthophoto textures, building footprints, raster outlines and street photo positions. Drag to draw the area; drag its edges, corners or inside to adjust it; right-drag pans and the wheel zooms. The size and area are shown as you draw. Choose an OpenStreetMap or basemap.at street map as background, or **Project data only** to work offline; tiles are cached in the project. Projects that already hold buildings do not download OpenStreetMap buildings by default, and areas larger than 2,500 km² are saved without them. The source view draws the saved area as a dashed yellow outline on the terrain; hide it with **Layers → Project area**.

   With **Download OpenStreetMap buildings and map data when saving the area** checked (the default for projects without buildings), saving the area downloads its buildings, roads, green areas, trees and street furniture through Overpass. Areas up to 2,500 km² are fetched in cells of about 2 × 2 km, one request at a time. Areas larger than about 10 × 10 km are downloaded and imported in parts of that size, so buildings appear part by part and memory use stays bounded; a retried job skips parts that are already imported. A 700 km² area takes roughly 200 requests and 10–20 minutes. Busy servers are retried, and each cell is cached, so a repeated or interrupted download only fetches the missing cells. Buildings imported from CityGML or GeoJSON take precedence: OpenStreetMap footprints that overlap them by at least half are skipped. A later CityGML or GeoJSON import replaces the overlapping OpenStreetMap footprints that have not been generated yet.
5. Select **Import → Elevation GeoTIFF** or **Orthophoto GeoTIFF**. You can select several files. Confirm the north, south, east and west bounds for each file in WGS 84 decimal degrees. Keep the prefilled values to preserve the embedded projection. Edited bounds place the image as a north-up geographic rectangle. TerraBlender retains the original, saves the bounds beside the project TIFF and geotags a separate copy for manual placement. New rasters expand the terrain and map coverage. Rasters that overlap or touch are sampled on one shared grid, so the terrain is one seamless surface without visible seams or overlap strips. The newest valid samples take priority in overlaps. Buildings keep their existing base elevations until you regenerate them.
6. Select buildings in the source view or in the **Buildings** panel. Ctrl-click adds or removes individual buildings. Search by name, street or ID and filter by status. Choose **Generate**, then pick the stage, height handling, wall and roof materials and façade details from dropdowns. The **Jobs** panel shows progress, failures and the assigned device.
   The **Project Files** tab next to **Buildings** lists everything in the project as a tree: imported and downloaded building files (by CityGML, GeoJSON or OpenStreetMap, with building counts, CRS and licence), elevation and orthophoto GeoTIFFs, street imagery catalogues and photographs, generated terrain, building versions and the Blender scene, caches and logs, each with its size. Filter by name, double-click to open the file's folder, or double-click a generated building to select it. Right-click for **Open file**, **Show in folder** and **Copy path**.
7. Open the automatically updated `output/city.blend` with **Export → Open city.blend in Blender**, or use **Export** to save a copy of the scene or the selected building's GLB. The scene keeps separate editable building collections and stores the CRS, origin and source attribution. **Generate → Regenerate** rebuilds geometry, materials or inferred façade details for individual buildings.

### Terrain detail

Elevation is sampled at the source resolution up to the limit chosen in **Project settings → Terrain detail**:

| Detail | Elevation samples per tile side | Orthophoto pixels per tile side |
|---|---|---|
| Preview | 512 | 2,048 |
| Standard | 1,024 | 4,096 |
| High (default) | 2,048 | 8,192 |
| Full source resolution | 4,096 | 16,384 |

The limit applies to each source raster's extent. Overlapping or adjacent rasters share the finest resulting spacing and are split into blocks of at most that many samples, whose edges match exactly. A 1 m elevation model covering up to 2 km per side keeps its 1 m spacing at the default level. Changing the detail rebuilds the terrain from the retained rasters (**Data → Resample elevation data**). The status bar shows the finest sample spacing and sample count. These samples are the input of the terrain tool; missing samples remain gaps in the source view.

### Terrain tool and game scale

Open **Terrain** (Ctrl+1), choose the settings and select **Generate terrain**. The tool resamples the elevation to an even grid and splits it into equal chunks that a game can load one by one.

| Setting | Effect |
|---|---|
| Area | The project area, or all elevation data |
| Point spacing | Distance between vertices; the panel shows the resulting vertex count |
| Smoothing | Removes noise of the elevation model |
| Chunk size | Side length of one terrain piece |
| Under buildings | Closes gaps under walls, levels the ground, or leaves it as it is |
| Level roads | Makes roads flat across their width (needs OpenStreetMap map data) |
| Texture | AI ground materials (default), the orthophoto itself, colours painted from the map data, or a plain material |
| Kerbs | Lowers mapped roads by 12 cm between kerb stones |
| Street photos | Uses street photos to recognise the pavement |
| Created by | AI models, or computed patterns without AI |
| Detail | Pixels per material tile |
| Compute | GPU or CPU for the AI models |
| Baked | Size of the picture per chunk for engines without layered materials |

#### AI ground materials

The orthophoto is evidence for what the ground is, not its texture. Generation has four steps:

1. **Recognise.** The area is divided into a raster of small cells. An aerial land cover model (FLAIR-HUB) reads the orthophoto: lawn, bare soil, pavement, trees, roofs and more. OpenStreetMap adds roads, paths, tracks, squares, sports fields and `surface` tags; CityGML adds building outlines; the elevation model adds steepness. A second model (SigLIP 2) names the pavement in street photos that were straightened into views from above. Each cell gets one of 17 materials. Ground hidden under trees, cars and shadows is concluded from its surroundings.
2. **Create materials.** For each material the area needs, TerraBlender computes a pattern in true size, for example 20 cm paving blocks. FLUX.2 klein paints it photorealistically, Marigold reads its relief, and the result becomes a seamless tile with colour, normal, roughness and height maps. Average colours come from the orthophoto of your area. A picture that cannot be made seamless is replaced by the computed pattern, and the report says so.
3. **Build the model.** Kerb stones, ramps at crossings and paths, rails and sleepers, zebra crossings and lane lines are real geometry. Projects whose map data was downloaded with an earlier version need one new download (**Data → Download open data**) to receive crossings.
4. **Combine.** Each chunk holds masks of its materials and a soft tint from the orthophoto. Materials interlock by height, so grass grows out of joints. Blender and the output view use the same rule.

The panel lists the materials with thumbnails, the area each covers and how the ground is known: **seen** in photos, **mapped**, or **concluded**. For each material you can create another variant, describe it in your own words, choose the paving pattern, or use your own texture files (for example a CC0 material set with colour, normal, roughness and displacement). Finished materials are reused, and earlier versions are kept in `assets/materials`.

**Large areas.** The size of the area decides how fine the ground is:

| Area | Ground cells with 64 GB of memory | Streets |
| --- | --- | --- |
| up to about 3 × 3 km | 0.2 m | kerbs, rails, markings |
| 5 × 5 km | about 0.3 m | kerbs, rails, markings |
| more than 30 km² | 0.35 m and more | drawn as materials, no kerbs, rails or markings |
| 700 km² | about 1.7 m | as above |

Computers with less memory use larger cells. The orthophoto is also limited by its download: a photo with pixels of more than 2 m is read by its colours, because the AI model cannot recognise anything in it. The panel states the cell size before you start, and the report repeats it. For a game with streets seen from the ground, choose an area of up to about 3 × 3 km. An interrupted recognition continues where it stopped.

Positions come from the data. Kerb height, rail profile, sleeper spacing and marking patterns are usual dimensions, not measurements, and the paint and stones of a material are generated, not photographed.

Gaps in the elevation data are interpolated, and the report states their share. The terrain folder also holds `heightmap.png` (16 bit) and `heightmap.json` for engines that build terrain from a heightmap. The panel says when newer data or settings are waiting.

**Game scale** sets how many real metres become one metre in the game. At 1:2, a 100 m street is 50 m long in `city.blend`. The scale applies to terrain, buildings and assets together, and you can change it at any time. The views keep showing real metres, and the output view shows the scale beside its grid size. The copied GLB files of single buildings stay at 1:1.

### Asset library

Open **Assets** (Ctrl+3). **Add starter set** creates 23 simple objects. **New asset** offers three ways to make your own:

- **From a template:** 20 shapes, such as cars, lamps, trees, benches and signs, with adjustable sizes and colours and a live preview.
- **From a 3D file:** GLB, glTF, FBX, OBJ, STL, PLY or BLEND.
- **With AI from words or a photo:** [Shap-E](https://huggingface.co/openai/shap-e) (MIT licence) runs on your computer. Its shapes are coarse, so use it for small objects and drafts. Models from other generators can be added as 3D files.

**Blender** opens the selected asset for editing. Each time you save there, the library and all placed copies are updated. Every asset has a kind, which decides where placement plans use it. Assets are stored in `assets/library`; earlier versions are kept.

### Asset placement

Open **Placement** (Ctrl+4) and select **Compile plan**. The plan lists where objects stand, from three kinds of evidence:

- **OpenStreetMap:** mapped trees, lamps, benches, trash cans, traffic lights and more.
- **Street photos · AI:** Grounding DINO recognises objects in the street photos; sight lines from several photos locate them on the ground.
- **Orthophoto · AI:** recognises cars and trees from above.

Optional **estimates** fill gaps: parked cars on car parks and along streets, lamps along lit streets, and trees in mapped forests. They are not observations and are counted and marked separately.

A project can hold several plans; choose the one to use at the top. In the table, choose which kinds to place and with which asset: a mix of all assets of that kind, one asset, or none. New or changed assets and choices appear in the output without compiling the plan again. **Update plan** adds newly collected data and keeps the identity of known objects, so your edits stay.

Click a placed object in the output view to replace, turn or remove it. Removed objects stay removed when the plan is updated, and **Restore** brings them back.

Copies share their mesh in `city.blend`, so thousands of objects stay small. They are linked duplicates in the collection **Placed assets**, one group per asset.

### The Blender scene

Only parts that changed are exchanged in `output/city.blend`: single buildings, the terrain or the placed assets. Collections you add to the file yourself stay in place. Changes you make to generated objects there are replaced when that object is generated again. If Blender or another program locks the file, the update fails with a message and the previous file stays; use **Retry** in the **Jobs** panel. **Generate → Rebuild Blender scene** writes the file from scratch.

When elevation data arrives after buildings were generated, a banner lists the buildings that no longer stand on the ground and offers to generate them again.

### Navigate the 3D views

Use the middle mouse button to pan and the wheel to zoom in either 3D view. Right-click enters mouse-look. Move with W/A/S/D, change elevation with Q/E, set the flying speed with the mouse wheel, hold Shift to move faster and press Esc to release the mouse. The view shows the current speed; it is kept for both views and the next session. **Frame** (Home) frames the project from above. Each view's **Layers** menu hides single layers. The source view offers elevation, orthophoto (off shows the plain relief), building shapes, roads, areas and objects from OpenStreetMap, street photos and the project area. The output view offers terrain, terrain textures, buildings and placed assets. **View → Link cameras** moves both views together.

Terrain uses smooth normals, hillshading from the north-west and the orthophoto as a mipmapped texture. Without an orthophoto, terrain uses hypsometric colouring. Views use 4× multisampling when the graphics driver supports it.

### Download open data

**Download** in the toolbar, **Data → Download open data** or the **Download** menu in the area picker opens the map. Choose the area, then confirm. Downloads run as jobs, are cached under `data/` in the project and are reused for the same area.

| Data | Provider | Licence | Limits |
| --- | --- | --- | --- |
| Buildings | OpenStreetMap through Overpass (`overpass-api.de` and its `lz4` and `z` servers, with `overpass.kumi.systems` and `maps.mail.ru` as fallbacks; busy servers are waited for up to about 8 minutes per cell) | ODbL | 2,500 km², in 2 km cells and 10 km parts |
| Map data: roads, railways, water, green areas, trees, street furniture | OpenStreetMap through Overpass, as above | ODbL | as above |
| Elevation | [Mapzen Terrain Tiles](https://registry.opendata.aws/terrain-tiles/), zoom 12 (`elevation-tiles-prod.s3.amazonaws.com`) | Attribution per source | 16 tiles |
| Orthophoto | [basemap.at](https://basemap.at) Orthofoto, Austria, about 0.3 m (`mapsneu.wien.gv.at`) | CC BY 4.0 | 1,024 tiles, terrain-detail texture limit |
| Orthophoto | [Sentinel-2 cloudless 2016](https://s2maps.eu) by EOX, worldwide, 10 m (`tiles.maps.eox.at`) | CC BY 4.0 | as above |
| Orthophoto | Custom XYZ tile template you enter, with its licence | as entered | as above |
| Street imagery | [Panoramax](https://panoramax.fr) federation (`api.panoramax.xyz` and the instances that host the photos) | CC BY-SA 4.0 and other open licences | 4 km², 2,000 photos |

Orthophotos are mosaicked at the finest zoom level that fits the texture limit of the current **terrain detail**. They become an orthophoto source of the terrain, like an imported GeoTIFF. Tiles the provider does not have stay transparent. Later Sentinel-2 cloudless years are non-commercial and are not offered.

Street imagery keeps each photograph's reported position, heading, capture time, camera, accuracy and licence. Photographs under licences other than CC BY-SA, CC BY, CC0, Etalab or ODbL are skipped. Choose thumbnails, standard 2,048 px images or originals. The source view shows camera positions as blue markers with a heading wedge. Click a marker to view the photograph, its metadata and a link to Panoramax. Each building's properties list the number of photographs within 40 m. Use **Layers → Street photos** to hide the markers.

**Data → Data sources and attribution** lists every source's provider, licence and required attribution, and copies them for reuse. Blue outlines on the area map show the bounds of published raster sources.

### Building workshop

Click a building in either 3D view or in the **Buildings** list to open the **Building** panel (**View → Building**). It shows:

- **Input · LoD2:** the building's source geometry. CityGML buildings show their measured surfaces; other buildings show the footprint extruded to the source height.
- **Output · LoD3:** the generated Blender asset with its photographic façade textures and, when enabled, window and door geometry. Below the preview, a summary lists what was generated, for example how many façades are textured, from how many photographs, and how many windows and doors were cut.

Both previews rotate together: drag to rotate, scroll to zoom, middle-drag to pan and double-click to frame the building.

Below the previews are all generation settings:

- stage, missing heights, wall and roof materials and procedural façade details;
- the façade photograph settings described in the next section;
- the window and door settings described in **Windows and doors (LoD3)**.

Every change is saved in the project's `project.json` at once, and the next generation, the generation dialog and the next session use it. **Generate building** queues the shown building.

**Auto generate** continues with the next building as soon as the current one is finished, using the same settings. It works one building at a time. Choose the next building with the dropdown:

- **Next pending in the building list** follows the list's current order, search and status filter.
- **Nearest pending building** continues with the closest pending building, which works well along a street.

The panel shows which building comes next. Auto generate stops by itself when no pending building is left. It skips buildings that already failed or were generated, and it pauses while the job queue is paused. The setting is saved with the project, so an interrupted run continues when you open the project again.

### Photographic façades

After downloading street imagery, set **Façade photos** to *Project street photographs* in the Building panel or the generation dialog. You can also select buildings and choose **Generate → Regenerate photographic façades…**. For each building, TerraBlender:

1. Groups the wall faces into façade planes.
2. Ranks the photographs within the search radius of each façade by coverage, viewing angle, distance and resolution. Views blocked by neighbouring buildings with known heights are excluded.
3. Refines each photograph's camera.
   - Pitch and roll are measured from the vanishing point of the photograph's vertical lines.
   - Heading and camera height are matched to the edges of the building outlines.
   - A refinement is kept only when the match is clearly better than the reported pose and unique. Otherwise the contributor's heading and position are kept.
   - Eave lines are used only for measured (CityGML) heights.
4. Projects the best photographs onto each façade. Each texel keeps the best photograph that sees it, so photographs never ghost over each other. With seam blending, colours of the other photographs are matched to the one covering most of the façade, and seams cross-fade over a few texels. The material keeps the wall colour wherever no photograph sees the wall.

| Setting | Options | Default |
|---|---|---|
| Candidates | 1–8 photographs per façade | 4 |
| Search radius | 30–150 m | 70 m |
| Resolution | 2, 4, 8 or 16 cm per texel | 4 cm |
| Largest texture | 1,024–8,192 px | 2,048 px |
| Camera poses | refine from building edges, or use the reported poses | refine |
| Seams | match colours and blend seams, or best photograph per texel | blend |

The job's progress shows the current step. The pose search scores all candidate poses of a scan at once, which made façade texturing about 2.8 times faster in the reference test.

Each building version records in `facade_photos.json` the photographs used, their licence and producer, the reported and used camera poses, refinement scores, per-façade coverage and the façade settings used. The output view shows the textured façades from the Blender scene. 360° panoramas are supported. Photographs without a heading or field of view are skipped and counted. The projection follows the idea of Texture2LoD3; its code is not included because its licence is not stated.

Projected textures are flat: balconies, statues and anything in front of the wall (people, vehicles, trees) are painted onto the plane. Inaccurate building heights in OpenStreetMap can put roofs or sky into the top of a texture.

The 3D views use OpenGL 3.3 when available and keep geometry in graphics memory during camera movement. Systems without a working OpenGL context use the Qt software renderer with a reduced terrain grid. To measure repaint time on your machine, run `python benchmarks/viewport.py --size 2048` in the project environment. Add `--software` to compare the fallback. Use a lower terrain detail on integrated graphics.

### Windows and doors (LoD3)

With façade photographs turned on, choose how **Openings** are found in the Building panel:

- **AI segmentation · GPU or CPU** (recommended): an open-vocabulary detector, [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base), proposes windows and doors in each rectified façade texture, tile by tile at its native resolution. [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-small) then segments every proposal, which tightens the outline and rejects boxes that do not hold a compact opening, such as statues in niches or signs. Both models are Apache 2.0 licensed and run locally.
- **Image analysis · CPU**: dark rectangles against the local wall brightness, snapped to image edges. It needs no extra packages but misses windows with bright or reflective glass.

Both then apply the same rules: plausible metric window and door sizes, a minimum sill height, a fully photographed opening and distance from the façade edges. Door-sized openings that reach the ground become doors. Rows are completed by matching detected windows elsewhere on the façade (with AI segmentation only on floors and columns that already have detections), aligned to shared floor heights and columns, and freed of overlaps. Each opening is cut into the wall with a recessed reveal, a frame, a pane that keeps the photograph (glass or door material) and a window sill. Reveals and sills take the façade's photographed wall colour.

| Setting | Options | Effect |
|---|---|---|
| Openings | None, AI segmentation, Image analysis | Turns window and door geometry on. Without photographed façades nothing is cut, and the summary says so. |
| Sensitivity | Low, Medium, High | Detector confidence (AI) or contrast (image analysis) needed for an opening. Higher finds more and risks false openings. |
| Run on | Automatic, CPU only, GPU 0, GPU 1 | AI only. Automatic uses the GPUs chosen in **Project settings**, alternating between them, and the CPU when no CUDA device is available. |
| Outlines | Refine with SAM 2, Detector boxes only | AI only. Without SAM 2 it is faster, but statues and signs are not filtered out. |
| Reveal | 10, 20, 30, 45 cm | Depth of the recess behind the wall surface. |
| Balconies | None, Detect with AI segmentation | Adds balcony slabs and railings. |
| Projection | 0.3 (railing only), 0.8, 1.2, 1.6, 2 m | How far balconies project from the wall: assumed, not measured. |

The AI packages and models come with the setup (see [AI models](#ai-models)). On the CPU, a façade takes about 10 seconds. A CUDA GPU runs the models in half precision and should be many times faster, but this has not been measured on GPU hardware yet. Each GPU loads the models once and serves one façade at a time. If the packages or models are missing, generation uses image analysis instead and says so in the summary and the report.

Openings are **estimates, not measurements**. `generation/<building>/openings.json` lists every opening with its façade, kind, position, size, score and contrast. For AI segmentation it also names the models, their licences, the device, the number of proposals and why proposals were rejected. The Blender object carries the summary in its `terrablender_openings` property, and the building's properties show the models and device. When openings are cut, procedural façade details are skipped for that building.

**Balconies.** Set **Balconies** to *Detect with AI segmentation* (it needs the AI packages, also when openings use image analysis). The detector then also looks for balconies, in the same pass. For each balcony that is at least 2 m above the ground, fully photographed and of plausible size, TerraBlender builds:

- a slab, 18 cm thick, at the photographed floor height;
- a railing, as photographed up to 1 m above the slab (a balcony box that also covers the door behind it is cut to that height);
- railing sides back to the wall.

Balconies on one floor that touch are joined; floors and edges are aligned across the façade. The fronts of slab and railing keep the photograph, so glass, bars and solid parapets look as photographed; sides take colours sampled from the photograph. A window behind a balcony that reaches door height when extended to the slab becomes a balcony door.

A street photograph shows a balcony's width and height but not how far it projects, so the projection comes from the **Projection** setting (0.3 m, railing only, to 2 m; default 1.2 m). `openings.json` lists every balcony with its position, the assumed depth and `"depth_source": "setting (not measured)"`, and the summary says "assumed". Recessed balconies (loggias) are built as projecting balconies.

Limits: openings are rectangles, so arched and Gothic windows taller than 3.8 m are skipped rather than cut as boxes. Windows at the edge of a photograph, behind trees or vehicles, and shop fronts are often missed. 

### AI models

All models run on your computer; no data is sent to a service. They are kept once for all projects, in `models` inside the TerraBlender folder.

| Model | Used for | Licence | Download |
|---|---|---|---|
| [FLAIR-HUB land cover](https://huggingface.co/IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet) | Terrain: recognises the ground in orthophotos | Etalab-2.0 | 0.4 GB |
| [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-256) | Terrain: names the pavement seen in street photos | Apache-2.0 | 1.5 GB |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Terrain: creates the ground materials | Apache-2.0 | 16 GB |
| [Marigold normals](https://huggingface.co/prs-eth/marigold-normals-v1-1) | Terrain: relief of the ground materials | OpenRAIL++-M | 2.6 GB |
| [Grounding DINO base](https://huggingface.co/IDEA-Research/grounding-dino-base) | Façades and placement: finds windows, doors and street objects | Apache-2.0 | 0.9 GB |
| [MM Grounding DINO large](https://huggingface.co/openmmlab-community/mm_grounding_dino_large_all) | Placement: the thorough detector | Apache-2.0 | 1.4 GB |
| [SAM 2.1 small](https://huggingface.co/facebook/sam2.1-hiera-small) | Outlines of detected objects | Apache-2.0 | 0.2 GB |
| [Shap-E (text)](https://huggingface.co/openai/shap-e) | Assets from words | MIT | 1.8 GB |
| [Shap-E (photo)](https://huggingface.co/openai/shap-e-img2img) | Assets from a photo | MIT | 2.1 GB |

### Large projects

TerraBlender is built for projects with thousands of CityGML tiles and hundreds of thousands of buildings:

- **Parallel imports.** When several files are queued, each CPU core parses and reprojects one file in its own process. The project database receives the results one file at a time. Duplicate checks use indexed footprint bounds, so import time per file stays constant as the project grows.
- **Previews built during import.** Each import worker also triangulates its file's buildings for the source view and saves them in `cache/preview`, so buildings appear as soon as their file is imported. Triangulation is vectorized across all buildings of a file. While imports run, the view reloads at a pace set by how long a reload takes, and keeps finished files in memory.
- **Preview cache.** Later opens read one combined cached file instead of every building's geometry. The cache is rebuilt automatically for a source when its buildings, terrain or height reference change. You can delete the folder at any time.
- **OpenStreetMap.** Footprints are parsed, reprojected and checked for overlaps with measured buildings in bulk. Large areas download the next part while the current part imports; requests to the public servers stay one at a time.
- **One draw call.** The source view draws all buildings of the project in one batch. Selection and status colours change without rebuilding geometry. The building list loads rows only as they scroll into view.
- **Older projects** are upgraded automatically on first open. This adds the bounds index and takes a few seconds for large projects.

Measured on a 4-core machine without a GPU:
- 55 real Vienna LoD2 tiles (1 GB, 8,259 buildings): imported and shown in the desktop app in 22 s (previously 46 s).
- 1,400 synthetic CityGML tiles (140,000 buildings, 538 MB): imported in 52 s; later opens take about 4 s.
- 60,000 OpenStreetMap footprints next to those 8,259 CityGML buildings: imported in 8 s (previously 21 s), with 11,028 overlapping footprints left out in favour of the measured buildings.

## Scope and data quality

Footprint generation currently produces flat-roof extrusions. Source heights, estimates from tagged levels, user-authorized fallback heights and procedural façade details carry distinct provenance. CityGML imports use the supplied surfaces where available and include bridges, tunnels and other constructions. Terrain with missing samples retains gaps. The application preserves previously published assets if a job fails and keeps original downloads and imports under `data/`.

GIS imports, building generation, photographic texturing and Blender jobs run on the CPU; the AI models run on the GPU or CPU. Production mesh LODs, live CUDA scheduling and Unity validation remain on the project plan.

## Validate

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

The suite covers project persistence, stable building IDs, area selection, job control, desktop selection, dropdown dialogs, terrain resolution, CityGML height references and Blender scene assembly with independent regeneration. The Blender integration tests require Blender on `PATH`.

The application icon is drawn in `src/terrablender/resources/terrablender.svg`. After editing it, run `python scripts/build_icons.py` to regenerate the Windows `.ico` and the PNG.

See the project plan, development instructions and progress log. [TASK.md](TASK.md) · [AGENTS.md](AGENTS.md) · [PROGRESS.md](PROGRESS.md)
