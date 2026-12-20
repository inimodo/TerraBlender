"""Measure single-viewport repaint time on a synthetic 128-by-128 terrain."""

import argparse
import statistics
import time

import numpy as np
from PySide6.QtWidgets import QApplication

from terrablender.viewport import DisplayMesh, Viewport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--software", action="store_true", help="Measure the Qt polygon fallback")
    options = parser.parse_args()
    app = QApplication([])
    y, x = np.indices((128, 128))
    vertices = np.stack((x, y, 3 * np.sin(x / 12) * np.cos(y / 16)), axis=-1).reshape(-1, 3)
    corners = (y[:-1, :-1] * 128 + x[:-1, :-1]).ravel()
    faces = np.stack((corners, corners + 1, corners + 129, corners + 128), axis=1).tolist()
    mesh = DisplayMesh.create(None, {"vertices": vertices, "faces": faces}, ["#777d67"] * len(faces))
    viewport = Viewport(source=True)
    viewport.software_only = options.software
    viewport.resize(650, 520)
    bounds = vertices.min(axis=0), vertices.max(axis=0)
    viewport.set_scene([mesh], {}, bounds)
    viewport.frame(bounds)
    viewport.show()
    app.processEvents()
    timings = []
    for _ in range(20):
        viewport.camera.yaw += 0.01
        start = time.perf_counter()
        viewport.grab()
        timings.append((time.perf_counter() - start) * 1000)
    backend = viewport.renderer.device if viewport.renderer else "Qt software polygons"
    print(f"{backend} | median {statistics.median(timings):.1f} ms per frame")


if __name__ == "__main__":
    main()
