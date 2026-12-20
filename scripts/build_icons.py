"""Rasterize the TerraBlender SVG icon into the Windows .ico and a PNG.

Run after editing src/terrablender/resources/terrablender.svg:

    python scripts/build_icons.py
"""

import io
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QBuffer, QByteArray, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

RESOURCES = Path(__file__).resolve().parents[1] / "src" / "terrablender" / "resources"
SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def render(renderer: QSvgRenderer, size: int) -> Image.Image:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    renderer.render(painter)
    painter.end()
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return Image.open(io.BytesIO(bytes(data))).convert("RGBA")


def main() -> int:
    app = QGuiApplication(sys.argv[:1])
    renderer = QSvgRenderer(str(RESOURCES / "terrablender.svg"))
    if not renderer.isValid():
        raise SystemExit("The SVG icon could not be read.")
    images = [render(renderer, size) for size in SIZES]
    images[-1].save(RESOURCES / "terrablender.png")
    # Each size is rendered from vectors rather than downscaled from 256 px.
    images[-1].save(RESOURCES / "terrablender.ico", format="ICO", sizes=[(s, s) for s in SIZES],
                    append_images=images[:-1])
    del app
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
