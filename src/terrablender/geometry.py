"""Convert imported shapes into indexed meshes in project-local metres."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon, shape
from shapely.geometry.polygon import orient

from .geo import polygons


@dataclass
class Mesh:
    vertices: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    roles: list = field(default_factory=list)
    _indices: dict = field(default_factory=dict)

    def add(self, points, role):
        indices = []
        for point in points:
            coordinate = tuple(round(float(value), 5) for value in point)
            if coordinate not in self._indices:
                self._indices[coordinate] = len(self.vertices)
                self.vertices.append(coordinate)
            indices.append(self._indices[coordinate])
        if len(set(indices)) >= 3:
            self.faces.append(indices)
            self.roles.append(role)

    def data(self) -> dict:
        return {"vertices": self.vertices, "faces": self.faces, "roles": self.roles}


def flat_faces(mesh: Mesh, polygon: Polygon, z: float, role: str, reverse: bool = False) -> None:
    for triangle in constrained_delaunay_triangles(polygon).geoms:
        points = list(orient(triangle, sign=-1.0 if reverse else 1.0).exterior.coords)[:-1]
        mesh.add([(x, y, z) for x, y in points], role)


def extrusion(footprint, base_z: float, height: float) -> Mesh:
    mesh = Mesh()
    for part in polygons(footprint):
        polygon = orient(part)
        flat_faces(mesh, polygon, base_z + height, "roof")
        flat_faces(mesh, polygon, base_z, "ground", reverse=True)
        for ring in [polygon.exterior, *polygon.interiors]:
            for (x1, y1), (x2, y2) in zip(ring.coords, list(ring.coords)[1:]):
                mesh.add([(x1, y1, base_z), (x2, y2, base_z), (x2, y2, base_z + height),
                          (x1, y1, base_z + height)], "wall")
    return mesh


def measured_surfaces(surfaces: list[dict]) -> Mesh:
    mesh = Mesh()
    seen = set()
    for surface in surfaces:
        rings = surface["rings"]
        outer = rings[0]
        # Drop the axis with the largest normal component so vertical walls retain area.
        normal = [0.0, 0.0, 0.0]
        for a, b in zip(outer, outer[1:] + outer[:1]):
            for axis in range(3):
                j, k = (axis + 1) % 3, (axis + 2) % 3
                normal[axis] += (a[j] - b[j]) * (a[k] + b[k])
        drop = max(range(3), key=lambda axis: abs(normal[axis]))
        if abs(normal[drop]) < 1e-8:
            continue
        # Narrow, non-planar rings can cross in one projection only. Try the
        # remaining planes without modifying or interpolating any 3D vertices.
        for drop in sorted(range(3), key=lambda axis: abs(normal[axis]), reverse=True):
            if abs(normal[drop]) < 1e-8:
                continue
            j, k = (drop + 1) % 3, (drop + 2) % 3
            projected = [[(point[j], point[k]) for point in ring] for ring in rings]
            original = {key: point for ring, plane in zip(rings, projected) for key, point in zip(plane, ring)}
            if len(original) != len({tuple(point) for ring in rings for point in ring}):
                continue
            area = Polygon(projected[0], projected[1:])
            if area.is_valid and not area.is_empty:
                break
        else:
            raise ValueError("An imported CityGML surface has invalid rings.")
        for triangle in constrained_delaunay_triangles(area).geoms:
            points = list(orient(triangle, sign=normal[drop]).exterior.coords)[:-1]
            vertices = [original[point] for point in points]
            # Adjacent CityGML parts can repeat a shared triangle with reversed winding.
            key = frozenset(tuple(point) for point in vertices)
            if key not in seen:
                mesh.add(vertices, surface["role"])
                seen.add(key)
    if not mesh.faces:
        raise ValueError("The CityGML building does not contain usable surfaces.")
    return mesh


def facade_panels(footprint, base_z: float, height: float) -> Mesh:
    """Place explicitly inferred windows and a door on a footprint extrusion."""
    mesh = Mesh()
    for part in polygons(footprint):
        points = list(orient(part).exterior.coords)
        edges = sorted(zip(points, points[1:]), key=lambda edge: math.dist(*edge), reverse=True)
        for edge_index, ((x1, y1), (x2, y2)) in enumerate(edges):
            distance = math.hypot(x2 - x1, y2 - y1)
            if distance < 2.6:
                continue
            dx, dy = (x2 - x1) / distance, (y2 - y1) / distance

            def panel(center, width, bottom, top, role):
                def point(along, elevation):
                    return x1 + dx * along + dy * 0.035, y1 + dy * along - dx * 0.035, elevation

                left, right = center - width / 2, center + width / 2
                mesh.add([point(left, bottom), point(right, bottom), point(right, top), point(left, top)], role)

            columns = min(40, max(1, int(distance // 3.2)))
            for floor in range(min(30, int(height // 2.7))):
                for col in range(columns):
                    center = (col + 0.5) * distance / columns
                    z = base_z + floor * 2.7
                    if edge_index == 0 and col == columns // 2 and floor == 0:
                        panel(center, 1.0, z + 0.03, z + 2.15, "door")
                    else:
                        panel(center, 1.2, z + 0.9, z + 2.1, "window")
    return mesh


def approximate_footprint(building: dict, base_z: float) -> Mesh:
    footprint = shape(json.loads(building["footprint"]))
    if building["surfaces"]:
        return measured_surfaces(json.loads(building["surfaces"]))
    if building["height"]:
        return extrusion(footprint, base_z, building["height"])
    mesh = Mesh()
    for part in polygons(footprint):
        flat_faces(mesh, part, base_z + 0.08, "footprint")
    return mesh
