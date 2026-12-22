"""Parametric starting models for the asset library.

Each template is built from simple solids in metres with the origin on the ground, facing north (+Y). The same
geometry feeds the live preview in the asset editor and the Blender asset, so what is shown is what is saved.
All designs are generic originals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class Solid:
    """Collects faces with material roles."""

    def __init__(self):
        self.vertices, self.faces, self.roles = [], [], []

    def add(self, points, faces, role):
        """Add one closed solid; its faces are turned outwards."""
        points = np.asarray(points, float)
        middle, volume = points.mean(axis=0), 0.0
        for face in faces:
            corners = points[list(face)] - middle
            for i in range(1, len(face) - 1):
                volume += np.dot(corners[0], np.cross(corners[i], corners[i + 1]))
        if volume < 0:
            faces = [tuple(reversed(face)) for face in faces]
        start = len(self.vertices)
        self.vertices += [tuple(float(value) for value in point) for point in points]
        self.faces += [[start + index for index in face] for face in faces]
        self.roles += [role] * len(faces)

    def data(self):
        return {"vertices": self.vertices, "faces": self.faces, "roles": self.roles}

    def box(self, center, size, role, taper=(1.0, 1.0), shift=(0.0, 0.0)):
        """A box standing on ``center`` (x, y, bottom z); the top can be smaller and moved."""
        x, y, z = center
        w, d, h = size[0] / 2, size[1] / 2, size[2]
        tw, td = w * taper[0], d * taper[1]
        sx, sy = shift
        points = [(x - w, y - d, z), (x + w, y - d, z), (x + w, y + d, z), (x - w, y + d, z),
                  (x + sx - tw, y + sy - td, z + h), (x + sx + tw, y + sy - td, z + h),
                  (x + sx + tw, y + sy + td, z + h), (x + sx - tw, y + sy + td, z + h)]
        self.add(points, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], role)

    def tube(self, start, end, radius, role, sides=8, end_radius=None):
        """A cylinder or cone between two points."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        end_radius = radius if end_radius is None else end_radius
        axis = (end - start) / max(np.linalg.norm(end - start), 1e-9)
        side = np.cross(axis, (0, 0, 1) if abs(axis[2]) < 0.9 else (1, 0, 0))
        side /= np.linalg.norm(side)
        other = np.cross(axis, side)
        angles = np.arange(sides) * 2 * math.pi / sides
        ring = np.outer(np.cos(angles), side) + np.outer(np.sin(angles), other)
        points = [*(start + ring * radius), *(end + ring * end_radius)]
        faces = [(i, (i + 1) % sides, sides + (i + 1) % sides, sides + i) for i in range(sides)]
        self.add(points, faces + [tuple(reversed(range(sides))), tuple(range(sides, 2 * sides))], role)

    def lathe(self, profile, role, sides=10, center=(0.0, 0.0)):
        """A solid of revolution around a vertical axis from (radius, z) pairs, bottom to top."""
        angles = np.arange(sides) * 2 * math.pi / sides
        points, faces = [], []
        for radius, z in profile:
            points += [(center[0] + radius * math.cos(a), center[1] + radius * math.sin(a), z) for a in angles]
        for level in range(len(profile) - 1):
            for i in range(sides):
                j = (i + 1) % sides
                faces.append((level * sides + i, level * sides + j, (level + 1) * sides + j, (level + 1) * sides + i))
        faces += [tuple(reversed(range(sides))), tuple(range((len(profile) - 1) * sides, len(profile) * sides))]
        self.add(points, faces, role)

    def blob(self, center, radius, role, seed=0, rings=5, sides=8, flat=1.0, rough=0.16):
        """An irregular rounded crown."""
        random = np.random.default_rng(seed)
        points = [(center[0], center[1], center[2] - radius * flat)]
        for ring in range(1, rings):
            angle = math.pi * ring / rings
            for i in range(sides):
                turn = 2 * math.pi * (i + 0.5 * (ring % 2)) / sides
                r = radius * (1 + random.uniform(-rough, rough))
                points.append((center[0] + r * math.sin(angle) * math.cos(turn),
                               center[1] + r * math.sin(angle) * math.sin(turn), center[2] - r * flat * math.cos(angle)))
        points.append((center[0], center[1], center[2] + radius * flat))
        faces = [(0, 1 + (i + 1) % sides, 1 + i) for i in range(sides)]
        for ring in range(rings - 2):
            base = 1 + ring * sides
            for i in range(sides):
                j = (i + 1) % sides
                a, b, c, d = base + i, base + j, base + sides + j, base + sides + i
                faces += [(a, b, c), (a, c, d)]
        last, top = 1 + (rings - 2) * sides, len(points) - 1
        faces += [(last + i, last + (i + 1) % sides, top) for i in range(sides)]
        self.add(points, faces, role)

    def loft(self, sections, role, caps=True):
        """Skin between closed cross-sections with equal point counts."""
        count = len(sections[0])
        points = [point for section in sections for point in section]
        faces = []
        for level in range(len(sections) - 1):
            for i in range(count):
                j = (i + 1) % count
                faces.append((level * count + i, level * count + j, (level + 1) * count + j, (level + 1) * count + i))
        if caps:
            faces += [tuple(reversed(range(count))), tuple(range((len(sections) - 1) * count, len(sections) * count))]
        self.add(points, faces, role)


@dataclass
class Parameter:
    key: str
    label: str
    default: float
    low: float
    high: float
    step: float = 0.1
    unit: str = "m"


@dataclass
class Template:
    label: str
    category: str
    build: object
    parameters: list
    colors: dict
    traits: dict = field(default_factory=dict)


def car(p):
    s = Solid()
    length, width, height = p["length"], p["width"], p["height"]
    wheel = 0.31
    sill, belt = 0.24, height * 0.60
    half = length / 2

    def section(y, low, high, w, inset=0.90):
        w /= 2
        return [(-w * inset, y, low), (w * inset, y, low), (w, y, low + (high - low) * 0.35), (w * 0.96, y, high),
                (-w * 0.96, y, high), (-w, y, low + (high - low) * 0.35)]
    van = p["roof"] > 0.62
    bonnet = belt * 0.93
    s.loft([section(-half, sill + 0.12, belt * 0.92, width * 0.90), section(-half + 0.18, sill, belt * 0.98, width),
            section(-length * 0.1, sill, belt, width), section(length * 0.17, sill, belt, width),
            section(half - 0.35, sill, bonnet * 0.93, width * 0.98), section(half, sill + 0.10, bonnet * 0.72, width * 0.84)],
           "paint")
    # Cabin: glass band with a painted roof on slim pillars.
    back = -half + (0.10 if van else 0.45)
    front = back + length * (p["roof"] + 0.18)
    front = min(front, half - 0.75)
    top_back, top_front = back + (0.06 if van else 0.42), front - 0.72
    base_w, roof_w = width * 0.92, width * 0.76
    roof = height - 0.05

    def band(z, w, y0, y1):
        return [(-w / 2, y0, z), (w / 2, y0, z), (w / 2, y1, z), (-w / 2, y1, z)]
    s.loft([band(belt - 0.02, base_w, back, front), band(roof, roof_w, top_back, top_front)], "glass")
    s.loft([band(roof - 0.01, roof_w * 1.03, top_back - 0.03, top_front + 0.05),
            band(height, roof_w * 0.92, top_back + 0.10, top_front - 0.08)], "paint")
    middle = (top_back + top_front) / 2
    for side in (-1, 1):
        for low_y, high_y, thickness in ((back + 0.03, top_back + 0.02, 0.07), (front - 0.03, top_front - 0.02, 0.06),
                                         (middle, middle, 0.09)):
            s.tube((side * base_w / 2 * 1.002, low_y, belt - 0.02), (side * roof_w / 2 * 1.01, high_y, roof), thickness / 2,
                   "paint", 5)
        s.box((side * (width / 2 + 0.06), front - 0.42, belt + 0.02), (0.14, 0.10, 0.12), "paint")
        axle = length * 0.29
        for y in (-axle, axle):
            x = side * (width / 2 - 0.11)
            s.tube((x - side * 0.10, y, wheel), (x + side * 0.115, y, wheel), wheel, "tyre", 14)
            s.tube((x + side * 0.11, y, wheel), (x + side * 0.125, y, wheel), wheel * 0.62, "metal", 10)
        s.box((side * width * 0.33, half - 0.07, bonnet * 0.62), (width * 0.2, 0.08, 0.11), "light")
        s.box((side * width * 0.36, -half + 0.03, belt * 0.72), (width * 0.14, 0.05, 0.14), "rear_light")
    s.box((0, half - 0.045, sill + 0.14), (width * 0.5, 0.08, 0.12), "tyre")
    s.box((0, -half + 0.02, sill + 0.28), (0.52, 0.05, 0.12), "plate")
    s.box((0, half - 0.01, sill + 0.29), (0.52, 0.05, 0.11), "plate")
    return s


def trash_can(p):
    s = Solid()
    r, h = p["diameter"] / 2, p["height"]
    lift = p["post"]
    if lift > 0.05:
        s.tube((0, -r - 0.05, 0), (0, -r - 0.05, lift + h * 0.8), 0.035, "metal")
        s.box((0, -r, lift + h * 0.55), (0.08, 0.1, 0.06), "metal")
    s.lathe([(r * 0.85, lift), (r, lift + h * 0.12), (r, lift + h * 0.80)], "body", 14)
    for z in (0.30, 0.55):
        s.lathe([(r * 1.02, lift + h * z), (r * 1.02, lift + h * (z + 0.04))], "metal", 14)
    s.lathe([(r * 0.8, lift + h * 0.80), (r * 0.8, lift + h * 0.90)], "opening", 14)
    s.lathe([(r * 1.06, lift + h * 0.90), (r * 1.02, lift + h * 0.96), (r * 0.5, lift + h)], "body", 14)
    return s


def container(p):
    s = Solid()
    w, d, h = p["width"], p["depth"], p["height"]
    s.box((0, 0, 0.14), (w * 0.88, d * 0.82, h * 0.78 - 0.14), "body", (1 / 0.9, 1 / 0.86))
    s.box((0, 0, h * 0.78), (w * 1.02, d * 1.0, 0.05), "metal")
    s.box((0, 0, h * 0.78 + 0.05), (w, d, h * 0.22 - 0.05), "lid", (0.94, 0.55), (0, -d * 0.12))
    for x in (-1, 1):
        for y in (-1, 1):
            s.tube((x * w * 0.36 - 0.03, y * d * 0.32, 0.08), (x * w * 0.36 + 0.03, y * d * 0.32, 0.08), 0.08, "tyre", 8)
            s.tube((x * w * 0.36, y * d * 0.32, 0.08), (x * w * 0.36, y * d * 0.32, 0.2), 0.02, "metal", 5)
        s.tube((x * w * 0.5, 0, h * 0.62), (x * (w * 0.5 + 0.09), 0, h * 0.62), 0.035, "metal", 6)
    s.box((0, d * 0.44, h * 0.45), (w * 0.3, 0.02, h * 0.18), "label")
    return s


def street_lamp(p):
    s = Solid()
    h, arm = p["height"], p["arm"]
    s.tube((0, 0, 0), (0, 0, min(1.0, h * 0.2)), 0.10, "metal", 10, 0.09)
    s.tube((0, 0, min(1.0, h * 0.2)), (0, 0, h - 0.25), 0.07, "metal", 8, 0.045)
    heads = (1,) if p["heads"] < 1.5 else (1, -1)
    if arm > 0.05:
        for side in heads:
            s.tube((0, 0, h - 0.3), (0, side * arm * 0.55, h - 0.05), 0.04, "metal", 6)
            s.tube((0, side * arm * 0.55, h - 0.05), (0, side * arm, h), 0.035, "metal", 6)
            s.box((0, side * (arm + 0.22), h - 0.02), (0.24, 0.62, 0.09), "metal", (0.7, 0.85))
            s.box((0, side * (arm + 0.24), h - 0.05), (0.18, 0.46, 0.03), "light")
    else:
        s.lathe([(0.05, h - 0.25), (0.15, h - 0.12)], "metal", 10)
        s.lathe([(0.15, h - 0.12), (0.21, h + 0.02), (0.20, h + 0.22)], "light", 10)
        s.lathe([(0.24, h + 0.22), (0.16, h + 0.31), (0.03, h + 0.38)], "metal", 10)
    return s


def lamp_heads(s, x, y, z, role="body"):
    s.box((x, y, z), (0.30, 0.22, 0.90), role)
    for index, light in enumerate(("green", "yellow", "red")):
        height = z + 0.17 + index * 0.28
        s.tube((x, y + 0.11, height), (x, y + 0.125, height), 0.10, light, 10)
        s.box((x, y + 0.18, height + 0.09), (0.24, 0.16, 0.02), role)


def traffic_light(p):
    s = Solid()
    h, arm = p["height"], p["arm"]
    s.tube((0, 0, 0), (0, 0, h), 0.065, "metal", 10, 0.055)
    lamp_heads(s, 0, 0.17, h - 0.95)
    if arm > 0.3:
        top = max(h, 5.2) + 0.45
        s.tube((0, 0, h), (0, 0, top), 0.065, "metal", 10)
        s.tube((0, 0, top - 0.05), (arm, 0, top), 0.05, "metal", 8)
        lamp_heads(s, arm - 0.15, 0.17, top - 0.6)
    # Pedestrian signal and push button.
    s.box((0.17, 0, min(2.2, h - 1.2)), (0.22, 0.2, 0.46), "body")
    s.tube((0.285, 0, min(2.2, h - 1.2) + 0.34), (0.292, 0, min(2.2, h - 1.2) + 0.34), 0.08, "red", 8)
    s.tube((0.285, 0, min(2.2, h - 1.2) + 0.13), (0.292, 0, min(2.2, h - 1.2) + 0.13), 0.08, "green", 8)
    s.box((0, 0.085, 1.0), (0.09, 0.07, 0.16), "yellow")
    return s


def traffic_sign(p):
    s = Solid()
    h, size, sides = p["height"], p["size"] / 2, int(round(p["sides"]))
    s.tube((0, 0, 0), (0, 0, h), 0.03, "metal", 8)
    z = h - size - 0.05
    count = 20 if sides > 8 else max(3, sides)
    turn = math.pi / 2 if count == 3 else math.pi / count + (math.pi / 2 if count % 2 else 0)

    def plate(radius, y0, y1, role):
        ring = [(radius * math.cos(turn + 2 * math.pi * i / count), z + radius * math.sin(turn + 2 * math.pi * i / count))
                for i in range(count)]
        points = [(x, y0, zz) for x, zz in ring] + [(x, y1, zz) for x, zz in ring]
        faces = [tuple(range(count)), tuple(reversed(range(count, 2 * count)))]
        faces += [(i, count + i, count + (i + 1) % count, (i + 1) % count) for i in range(count)]
        s.add(points, faces, role)
    plate(size, 0.03, 0.045, "border")
    plate(size * 0.78, 0.045, 0.052, "face")
    return s


def bench(p):
    s = Solid()
    length, depth = p["length"], 0.45
    for x in (-length * 0.38, length * 0.38):
        s.box((x, 0.12, 0), (0.06, 0.06, 0.42), "metal")
        s.box((x, -0.18, 0), (0.06, 0.06, 0.42), "metal")
        s.box((x, 0, 0.40), (0.06, depth, 0.04), "metal")
        if p["back"] >= 0.5:
            s.box((x, -0.2, 0.42), (0.06, 0.05, 0.45), "metal", shift=(0, -0.09))
    for index in range(4):
        s.box((0, -0.17 + index * 0.115, 0.44), (length, 0.095, 0.035), "wood")
    if p["back"] >= 0.5:
        for index in range(3):
            s.box((0, -0.205 - index * 0.026, 0.55 + index * 0.12), (length, 0.035, 0.095), "wood")
    return s


def bollard(p):
    s = Solid()
    r, h = p["diameter"] / 2, p["height"]
    s.lathe([(r * 1.25, 0), (r * 1.25, 0.05), (r, 0.08), (r, h * 0.78)], "body", 12)
    s.lathe([(r * 1.01, h * 0.78), (r * 1.01, h * 0.88)], "band", 12)
    s.lathe([(r, h * 0.88), (r, h * 0.95), (r * 0.6, h)], "body", 12)
    return s


def hydrant(p):
    s = Solid()
    h = p["height"]
    r = h * 0.13
    s.lathe([(r * 1.5, 0), (r * 1.5, h * 0.06), (r, h * 0.08), (r, h * 0.72)], "body", 12)
    s.lathe([(r * 1.3, h * 0.72), (r * 1.3, h * 0.78), (r * 1.05, h * 0.90), (r * 0.35, h * 0.97), (r * 0.3, h)], "cap", 12)
    s.tube((-r * 1.7, 0, h * 0.55), (r * 1.7, 0, h * 0.55), r * 0.5, "cap", 10)
    s.tube((0, r * 0.9, h * 0.5), (0, r * 1.7, h * 0.5), r * 0.62, "cap", 10)
    return s


def post_box(p):
    s = Solid()
    w, d, h = p["width"], p["depth"], p["height"]
    foot = h * 0.42
    s.box((0, 0, 0), (0.09, 0.09, foot), "metal")
    s.box((0, 0, 0), (w * 0.6, d * 0.6, 0.03), "metal")
    s.box((0, 0, foot), (w, d, h - foot - 0.08), "body")
    s.box((0, 0, h - 0.08), (w * 1.04, d * 1.04, 0.08), "body", (0.9, 0.7))
    s.box((0, d / 2 + 0.004, h - 0.24), (w * 0.7, 0.02, 0.05), "opening")
    s.box((0, d / 2 + 0.002, foot + (h - foot) * 0.25), (w * 0.5, 0.012, (h - foot) * 0.25), "label")
    return s


def bicycle_stand(p):
    s = Solid()
    count, gap = int(round(p["count"])), p["spacing"]
    for index in range(count):
        x = (index - (count - 1) / 2) * gap
        points = [(x, -0.38, 0), (x, -0.38, 0.65), (x, -0.25, 0.80), (x, 0.25, 0.80), (x, 0.38, 0.65), (x, 0.38, 0)]
        for a, b in zip(points, points[1:]):
            s.tube(a, b, 0.025, "metal", 8)
    return s


def bus_shelter(p):
    s = Solid()
    w, d, h = p["width"], p["depth"], p["height"]
    for x in (-w / 2, w / 2):
        for y in (-d / 2, d / 2 - 0.25):
            s.box((x, y, 0), (0.08, 0.08, h - 0.1), "metal")
    s.box((0, 0.05, h - 0.12), (w + 0.25, d + 0.3, 0.12), "metal")
    s.box((0, -d / 2, 0.15), (w - 0.1, 0.02, h - 0.35), "glass")
    for x in (-w / 2, w / 2):
        s.box((x, -0.12, 0.15), (0.02, d - 0.35, h - 0.35), "glass")
    s.box((0, -d / 2 + 0.28, 0.43), (w * 0.6, 0.34, 0.05), "wood")
    for x in (-w * 0.24, w * 0.24):
        s.box((x, -d / 2 + 0.28, 0), (0.05, 0.25, 0.43), "metal")
    s.tube((w / 2 + 0.55, d / 2 - 0.2, 0), (w / 2 + 0.55, d / 2 - 0.2, 2.7), 0.035, "metal", 8)
    s.box((w / 2 + 0.55, d / 2 - 0.2, 2.25), (0.45, 0.04, 0.45), "sign")
    return s


def cabinet(p):
    s = Solid()
    w, d, h = p["width"], p["depth"], p["height"]
    s.box((0, 0, 0), (w * 0.98, d * 0.98, 0.12), "base")
    s.box((0, 0, 0.12), (w, d, h - 0.17), "body")
    s.box((0, 0, h - 0.05), (w * 1.05, d * 1.1, 0.05), "body", (0.95, 0.9))
    for x in (-w / 4, w / 4):
        s.box((x, d / 2 + 0.004, 0.18), (w * 0.44, 0.012, h - 0.32), "door")
        s.box((x * 0.25, d / 2 + 0.016, h * 0.5), (0.03, 0.02, 0.12), "base")
    return s


def advertising_column(p):
    s = Solid()
    r, h = p["diameter"] / 2, p["height"]
    s.lathe([(r * 1.08, 0), (r * 1.08, 0.25), (r, 0.30)], "base", 20)
    s.lathe([(r, 0.30), (r, h - 0.45)], "poster", 20)
    s.lathe([(r * 1.12, h - 0.45), (r * 1.12, h - 0.33), (r * 0.8, h - 0.15), (r * 0.15, h)], "base", 20)
    return s


def utility_pole(p):
    s = Solid()
    h = p["height"]
    s.tube((0, 0, 0), (0, 0, h), 0.15, "wood", 10, 0.10)
    s.box((0, 0.08, h - 0.8), (p["arm"], 0.1, 0.12), "wood")
    for x in (-0.45, -0.2, 0.2, 0.45):
        s.lathe([(0.04, h - 0.68), (0.05, h - 0.6), (0.02, h - 0.52)], "insulator", 6, (x * p["arm"], 0.08))
    return s


def fountain(p):
    s = Solid()
    r, h = p["diameter"] / 2, p["height"]
    s.lathe([(r, 0), (r, 0.45), (r * 0.93, 0.50)], "stone", 24)
    s.lathe([(r * 0.90, 0.50), (r * 0.90, 0.505)], "water", 24)
    s.lathe([(r * 0.16, 0.5), (r * 0.10, h * 0.5), (r * 0.12, h * 0.62)], "stone", 12)
    s.lathe([(r * 0.12, h * 0.62), (r * 0.42, h * 0.70), (r * 0.44, h * 0.74)], "stone", 16)
    s.lathe([(r * 0.08, h * 0.74), (r * 0.05, h * 0.92), (r * 0.09, h)], "stone", 10)
    return s


def broadleaf_tree(p):
    s = Solid()
    h, crown, seed = p["height"], p["crown"] / 2, int(p["shape"])
    random = np.random.default_rng(seed)
    clear = h * p["trunk"]
    s.tube((0, 0, 0), (0, 0, clear + crown * 0.4), max(0.06, h * 0.018), "bark", 7, max(0.04, h * 0.011))
    middle = (clear + h) / 2
    reach = max(0.3, (h - clear) / 2)
    s.blob((0, 0, middle), crown * 0.80, "leaves", seed, flat=min(1.6, reach / (crown * 0.80)))
    for index in range(5):
        turn = 2 * math.pi * (index + random.uniform(-0.2, 0.2)) / 5
        z = middle + reach * random.uniform(-0.40, 0.35)
        radius = crown * random.uniform(0.42, 0.55)
        center = (math.cos(turn) * (crown - radius), math.sin(turn) * (crown - radius), z)
        s.tube((0, 0, clear * 0.95), (center[0] * 0.7, center[1] * 0.7, z - radius * 0.3), 0.05, "bark", 5, 0.03)
        s.blob(center, radius, "leaves", seed + index + 1, rings=4, sides=7, flat=0.9)
    return s


def conifer_tree(p):
    s = Solid()
    h, r = p["height"], p["crown"] / 2
    clear = h * p["trunk"]
    s.tube((0, 0, 0), (0, 0, h * 0.7), max(0.05, h * 0.015), "bark", 7, 0.03)
    layers = max(4, int(h / 1.6))
    for index in range(layers):
        low = clear + (h - clear) * index / layers * 0.93
        radius = r * (1 - index / layers) ** 0.85 + 0.08
        top = min(h, low + (h - clear) / layers * 2.1)
        s.lathe([(radius, low), (radius * 0.96, low + 0.06), (0.03, top)], "leaves", 9,
                (0.03 * math.sin(index * 2.1), 0.03 * math.cos(index * 1.7)))
    return s


def hedge_block(p):
    s = Solid()
    w, d, h = p["length"], p["depth"], p["height"]
    s.box((0, 0, 0), (w, d, h * 0.85), "body", (1.0, 1.06))
    s.box((0, 0, h * 0.85), (w, d * 1.06, h * 0.15), "body", (0.96, 0.8))
    return s


P = Parameter
TEMPLATES = {
    "car": Template("Car", "car", car, [
        P("length", "Length", 4.35, 3.2, 6.2), P("width", "Width", 1.80, 1.5, 2.2, 0.05),
        P("height", "Height", 1.48, 1.2, 2.6, 0.05), P("roof", "Cabin length", 0.50, 0.35, 0.80, 0.05, "")],
        {"paint": "#7d8790", "glass": "#26323c", "tyre": "#1d1e20", "metal": "#b8bdc2", "light": "#f4f1e2",
         "rear_light": "#a3201d", "plate": "#e9e9e4"}),
    "van": Template("Van", "car", car, [
        P("length", "Length", 5.1, 4.2, 7.0), P("width", "Width", 1.95, 1.7, 2.3, 0.05),
        P("height", "Height", 2.10, 1.7, 3.0, 0.05), P("roof", "Cabin length", 0.70, 0.63, 0.80, 0.05, "")],
        {"paint": "#e6e7e5", "glass": "#26323c", "tyre": "#1d1e20", "metal": "#b8bdc2", "light": "#f4f1e2",
         "rear_light": "#a3201d", "plate": "#e9e9e4"}),
    "trash_can": Template("Trash can", "waste_basket", trash_can, [
        P("height", "Bin height", 0.75, 0.4, 1.3, 0.05), P("diameter", "Diameter", 0.42, 0.25, 0.9, 0.02),
        P("post", "Height above ground", 0.30, 0.0, 0.8, 0.05)],
        {"body": "#d9772b", "metal": "#8a8f94", "opening": "#1f2123"}),
    "container": Template("Waste container", "recycling", container, [
        P("width", "Width", 1.35, 0.5, 2.6, 0.05), P("depth", "Depth", 1.05, 0.5, 1.6, 0.05),
        P("height", "Height", 1.42, 0.9, 1.9, 0.05)],
        {"body": "#4d6b57", "lid": "#b33a34", "metal": "#9ba0a4", "tyre": "#1d1e20", "label": "#e4e4de"}),
    "street_lamp": Template("Street lamp", "street_lamp", street_lamp, [
        P("height", "Height", 7.0, 3.0, 14.0, 0.5), P("arm", "Arm length", 1.2, 0.0, 3.5),
        P("heads", "Lamp heads", 1, 1, 2, 1, "")],
        {"metal": "#70777d", "light": "#fff1c9"}),
    "traffic_light": Template("Traffic light", "traffic_light", traffic_light, [
        P("height", "Height", 3.5, 2.8, 5.0), P("arm", "Arm over the road", 0.0, 0.0, 8.0, 0.5)],
        {"metal": "#7a8086", "body": "#23272b", "green": "#25b06b", "yellow": "#f0b429", "red": "#d93a32"}),
    "traffic_sign": Template("Traffic sign", "traffic_sign", traffic_sign, [
        P("height", "Height", 2.6, 1.8, 4.0), P("size", "Sign size", 0.65, 0.4, 1.2, 0.05),
        P("sides", "Corners (9 = round)", 9, 3, 9, 1, "")],
        {"metal": "#8a9096", "border": "#c4262e", "face": "#f2f2ee"}),
    "bench": Template("Bench", "bench", bench, [
        P("length", "Length", 1.8, 1.0, 3.5), P("back", "Backrest (0 or 1)", 1, 0, 1, 1, "")],
        {"wood": "#8a6242", "metal": "#4b5055"}),
    "bollard": Template("Bollard", "bollard", bollard, [
        P("height", "Height", 0.95, 0.4, 1.4, 0.05), P("diameter", "Diameter", 0.12, 0.06, 0.6, 0.02)],
        {"body": "#4a4f54", "band": "#e8e8e3"}),
    "hydrant": Template("Fire hydrant", "hydrant", hydrant, [P("height", "Height", 0.95, 0.5, 1.5, 0.05)],
                        {"body": "#c22f2b", "cap": "#a42824"}),
    "post_box": Template("Post box", "post_box", post_box, [
        P("width", "Width", 0.45, 0.3, 0.9, 0.05), P("depth", "Depth", 0.32, 0.2, 0.7, 0.02),
        P("height", "Height", 1.35, 1.0, 1.8, 0.05)],
        {"body": "#f0b81c", "metal": "#6e7479", "opening": "#1f2123", "label": "#f5f4ee"}),
    "bicycle_stand": Template("Bicycle stand", "bicycle_stand", bicycle_stand, [
        P("count", "Hoops", 4, 1, 20, 1, ""), P("spacing", "Spacing", 0.8, 0.5, 1.5)], {"metal": "#9aa0a5"}),
    "bus_shelter": Template("Bus shelter", "bus_stop", bus_shelter, [
        P("width", "Width", 3.6, 2.0, 8.0), P("depth", "Depth", 1.5, 1.0, 2.5), P("height", "Height", 2.5, 2.2, 3.2)],
        {"metal": "#565d63", "glass": "#a9c1c9", "wood": "#8a6242", "sign": "#f2c230"}),
    "cabinet": Template("Street cabinet", "street_cabinet", cabinet, [
        P("width", "Width", 1.2, 0.4, 2.5), P("depth", "Depth", 0.4, 0.2, 0.9, 0.05), P("height", "Height", 1.3, 0.7, 2.0)],
        {"body": "#9a9f98", "door": "#a5aaa3", "base": "#5d605c"}),
    "advertising_column": Template("Advertising column", "advertising", advertising_column, [
        P("height", "Height", 3.3, 2.2, 5.0), P("diameter", "Diameter", 1.25, 0.8, 2.0, 0.05)],
        {"base": "#55695a", "poster": "#d8cfb8"}),
    "utility_pole": Template("Utility pole", "utility_pole", utility_pole, [
        P("height", "Height", 8.5, 5.0, 16.0, 0.5), P("arm", "Crossarm", 1.8, 0.6, 3.5)],
        {"wood": "#6f5a45", "insulator": "#c9d3d1"}),
    "fountain": Template("Fountain", "fountain", fountain, [
        P("diameter", "Diameter", 4.0, 1.0, 14.0, 0.5), P("height", "Height", 2.4, 1.0, 7.0)],
        {"stone": "#b5ada0", "water": "#5f93ad"}),
    "broadleaf_tree": Template("Broadleaf tree", "tree", broadleaf_tree, [
        P("height", "Height", 9.0, 2.5, 30.0, 0.5), P("crown", "Crown width", 5.5, 1.0, 20.0, 0.5),
        P("trunk", "Clear trunk share", 0.28, 0.1, 0.6, 0.02, ""), P("shape", "Shape variant", 1, 1, 99, 1, "")],
        {"bark": "#5f4d3e", "leaves": "#5b7d3c"}, {"leaf_type": "broadleaved"}),
    "conifer_tree": Template("Conifer", "tree", conifer_tree, [
        P("height", "Height", 12.0, 2.5, 40.0, 0.5), P("crown", "Crown width", 4.5, 1.0, 14.0, 0.5),
        P("trunk", "Clear trunk share", 0.10, 0.02, 0.5, 0.02, "")],
        {"bark": "#594534", "leaves": "#36573a"}, {"leaf_type": "needleleaved"}),
    "hedge": Template("Hedge", "other", hedge_block, [
        P("length", "Length", 2.0, 0.5, 10.0, 0.5), P("depth", "Depth", 0.6, 0.3, 2.0), P("height", "Height", 1.4, 0.4, 4.0)],
        {"body": "#4e6f3a"}),
}

# One click gives a project something to place; each entry is an ordinary library asset afterwards.
STARTER_SET = [
    ("Compact car, grey", "car", {"length": 4.1}, {}),
    ("Saloon, dark blue", "car", {"length": 4.7, "height": 1.45, "roof": 0.45}, {"paint": "#26364f"}),
    ("Estate, white", "car", {"length": 4.6, "roof": 0.60}, {"paint": "#dfe1df"}),
    ("Small car, red", "car", {"length": 3.7, "width": 1.68, "height": 1.5}, {"paint": "#9c2b27"}),
    ("Delivery van", "van", {}, {}),
    ("Street lamp with arm", "street_lamp", {}, {}),
    ("Traffic light", "traffic_light", {}, {}),
    ("Round sign", "traffic_sign", {}, {}),
    ("Trash can on post", "trash_can", {}, {}),
    ("Waste container", "container", {}, {}),
    ("Bench with back", "bench", {}, {}),
    ("Bollard", "bollard", {}, {}),
    ("Fire hydrant", "hydrant", {}, {}),
    ("Post box", "post_box", {}, {}),
    ("Bicycle hoops", "bicycle_stand", {}, {}),
    ("Bus shelter", "bus_shelter", {}, {}),
    ("Street cabinet", "cabinet", {}, {}),
    ("Advertising column", "advertising_column", {}, {}),
    ("Utility pole", "utility_pole", {}, {}),
    ("Fountain", "fountain", {}, {}),
    ("Broadleaf tree A", "broadleaf_tree", {"shape": 3}, {}),
    ("Broadleaf tree B", "broadleaf_tree", {"height": 11.0, "crown": 7.0, "shape": 8}, {"leaves": "#6b8a42"}),
    ("Conifer", "conifer_tree", {}, {}),
]


def build_template(key: str, parameters: dict | None = None, colors: dict | None = None):
    """(geometry, colours by role, traits). Values outside a parameter's range are limited to it."""
    if key not in TEMPLATES:
        raise ValueError(f"Unknown asset template {key!r}.")
    template = TEMPLATES[key]
    values = {}
    for item in template.parameters:
        value = float((parameters or {}).get(item.key, item.default))
        if not math.isfinite(value):
            raise ValueError(f"{item.label} must be a number.")
        values[item.key] = min(item.high, max(item.low, value))
    geometry = template.build(values).data()
    return geometry, {**template.colors, **{k: v for k, v in (colors or {}).items() if k in template.colors}}, template.traits


def triangles_of(geometry: dict, colors: dict) -> tuple[np.ndarray, np.ndarray]:
    """(triangles, colours) as the views draw them."""
    vertices = np.asarray(geometry["vertices"], np.float32)
    corners, roles = [], []
    for face, role in zip(geometry["faces"], geometry["roles"]):
        for i in range(1, len(face) - 1):
            corners.append((face[0], face[i], face[i + 1]))
            roles.append(role)
    palette = {role: tuple(bytes.fromhex(color[1:])) for role, color in colors.items()}
    return vertices[np.asarray(corners)], np.array([palette[role] for role in roles], np.uint8)
