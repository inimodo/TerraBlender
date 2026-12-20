"""Measure single-viewport repaint time on a synthetic terrain grid."""

import argparse
import statistics
import time

import numpy as np
from PySide6.QtWidgets import QApplication

from terrablender.terrain import grid_mesh
from terrablender.viewport import TerrainMesh, Viewport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1024, help="Elevation samples per side (default 1024)")
    parser.add_argument("--software", action="store_true", help="Measure the Qt polygon fallback")
    options = parser.parse_args()
    app = QApplication([])
    y, x = np.indices((options.size, options.size), dtype=np.float32)
    heights = 30 * np.sin(x / 90) * np.cos(y / 120) + 2 * np.sin(x / 7) * np.cos(y / 5)
    extent = float(options.size)
    bounds = (0.0, 0.0, extent, extent)
    vertices, faces, uv, normals = grid_mesh(heights, bounds, (0.0, 0.0), normals=True)
    step = max(1, options.size // 96)
    coarse = grid_mesh(heights[::step, ::step], bounds, (0.0, 0.0), normals=True)
    mesh = TerrainMesh.create(vertices, faces, uv, None, coarse, normals)
    viewport = Viewport(source=True)
    viewport.software_only = options.software
    viewport.resize(1280, 800)
    frame = tuple(vertices.min(axis=0)), tuple(vertices.max(axis=0))
    viewport.set_scene([mesh], {}, frame)
    viewport.frame(frame)
    viewport.show()
    app.processEvents()
    viewport.grab()  # Upload buffers before timing.
    timings = []
    for _ in range(20):
        viewport.camera.yaw += 0.01
        start = time.perf_counter()
        viewport.grab()
        timings.append((time.perf_counter() - start) * 1000)
    print(f"{viewport.renderer_name} | {options.size}² samples, {len(vertices):,} vertices | "
          f"median {statistics.median(timings):.1f} ms per frame")


if __name__ == "__main__":
    main()
