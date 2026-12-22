"""Small parts shared by the tool panels."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QPushButton, QVBoxLayout, QWidget

from .dialogs import note
from .theme import icon

ACTIVE = {"queued", "running", "publishing"}


def primary_button(text, icon_name, callback):
    button = QPushButton(text)
    button.setProperty("primary", True)
    button.setIcon(icon(icon_name, accent=True))
    button.clicked.connect(lambda: callback())
    return button


def plain_button(text, icon_name, callback, tip=""):
    button = QPushButton(text)
    if icon_name:
        button.setIcon(icon(icon_name))
    button.setToolTip(tip)
    button.setAutoDefault(False)
    button.clicked.connect(lambda: callback())
    return button


class JobStrip(QWidget):
    """The state of a tool's latest job: progress while it runs, the reason when it failed."""

    cancel_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.job = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        row = QHBoxLayout()
        self.text = note("", "muted")
        row.addWidget(self.text, 1)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(lambda: self.job and self.cancel_requested.emit(self.job["id"]))
        row.addWidget(self.cancel)
        layout.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(4)
        layout.addWidget(self.bar)
        self.set_job(None)

    def set_job(self, job: dict | None):
        self.job = job
        active = bool(job) and job["state"] in ACTIVE
        failed = bool(job) and job["state"] in {"failed", "interrupted"}
        self.setVisible(active or failed)
        self.bar.setVisible(active)
        self.cancel.setVisible(bool(job) and job["state"] in {"queued", "running"})
        if active:
            self.text.setText("Waiting in the queue" if job["state"] == "queued" else job["progress"])
            done = share(job["progress"]) if job["state"] == "running" else None
            self.bar.setRange(0, 0 if done is None else 1000)
            if done is not None:
                self.bar.setValue(round(done * 1000))
        elif failed:
            self.text.setText(f"Failed: {job['error']}")


def share(text: str) -> float | None:
    """The completed share in a message such as "Street photo 12 of 300"."""
    import re

    found = re.search(r"([\d,]+) of ([\d,]+)", text or "")
    if not found:
        return None
    done, total = (int(value.replace(",", "")) for value in found.groups())
    return min(1.0, done / total) if total else None


def thumbnail(triangles: np.ndarray, colors: np.ndarray, size: int = 96) -> QPixmap:
    """A small picture of an asset from its front right."""
    image = QImage(size * 2, size * 2, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    if len(triangles):
        yaw, pitch = math.radians(215), math.radians(-18)
        forward = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
        right = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
        up = np.cross(right, forward)
        points = triangles.astype(np.float64)
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        shade = np.clip(0.66 + 0.36 * (normals @ (-0.35, -0.45, 0.82)) / np.where(lengths > 0, lengths, 1), 0.35, 1.05)
        x, y, depth = points @ right, points @ up, (points @ forward).mean(axis=1)
        span = max(np.ptp(x), np.ptp(y), 1e-6)
        scale = size * 2 * 0.86 / span
        x = (x - (x.min() + x.max()) / 2) * scale + size
        y = size - (y - (y.min() + y.max()) / 2) * scale
        facing = normals @ forward < 0
        order = np.argsort(-depth)
        order = order[facing[order]]
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for index in order:
            color = QColor(*np.clip(colors[index] * shade[index], 0, 255).astype(int).tolist())
            painter.setPen(color)
            painter.setBrush(color)
            painter.drawPolygon(QPolygonF([QPointF(x[index, i], y[index, i]) for i in range(3)]))
        painter.end()
    pixmap = QPixmap.fromImage(image)
    pixmap.setDevicePixelRatio(2)
    return pixmap
