# TerraBlender — Agent instructions

- Read TASK.md and PROGRESS.md before starting work. Follow the project plan and user instructions.
- Keep the interface functional, compact and responsive. Heavy processing must run outside the UI thread.
- Keep modules independent: project storage, data providers, GIS, viewports, generation, AI, Blender export and job scheduling.
- Keep each building independently selectable, regeneratable and exportable. Preserve its stable ID, provenance, settings and other buildings' assets.
- Save state, inputs, caches, generated assets and logs inside the selected project directory. Reuse existing downloads and valid cached results.
- Use Blender as the canonical output. Keep the output preview consistent with the exported scene and preserve geographic alignment.
- Prefer free, local and openly licensed tools and data. Respect provider limits and licences. Never fabricate missing data or silently represent inferred details as measured geometry.
- Design for two independent CUDA devices with 16 GB VRAM each. Make GPU selection configurable and allow CPU-only operation for supported stages.
- Validate changes with relevant tests. Handle missing data, interrupted jobs and failures gracefully; do not silently overwrite valid assets.
- **Update PROGRESS.md after every meaningful work session** with date, completed work, files changed, tests/results, known issues and next steps. Record any plan changes or blockers.
- Always push directly into remote main. User can overwrite this rulse temporarly.
