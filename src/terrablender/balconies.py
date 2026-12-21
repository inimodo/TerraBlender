"""LoD3 balconies: detected in rectified façade photographs and built as slab and railing geometry.

A rectified façade texture shows where a balcony is along the wall and at which height its slab and
railing are, but not how far it projects: a photograph taken from the street does not measure depth.
The projection is therefore a setting, and every balcony is recorded as an estimate together with the
depth that was assumed. The railing's front keeps the photograph, so glass, bars and solid parapets
look as photographed; slab and railing sides take colours sampled from the photograph.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

BALCONY_DEFAULTS = {"balconies": "none", "balcony_depth_m": 1.2}
BALCONY_MODES = {"none": "None", "ai": "Detect with AI segmentation"}
BALCONY_DEPTHS = (0.3, 0.8, 1.2, 1.6, 2.0)
BALCONY_WIDTH_M = (0.9, 16.0)
BALCONY_HEIGHT_M = (0.6, 4.5)
MIN_BALCONY_FLOOR_M = 2.0       # lower "balconies" are terraces, porches or shop canopies
SLAB_M = 0.18
RAILING_M = 1.0                 # assumed railing height when the photograph shows a door behind it
RAILING_THICKNESS_M = 0.05
SNAP_M = 0.35
METHOD = ("Balconies segmented in projected street photographs by an open-vocabulary detector (Grounding DINO); "
          "width, floor height and railing from the photograph, projection from the depth setting (AI estimate)")


@dataclass
class Balcony:
    facade: int
    left: float                 # along-wall coordinates (metres, the façade's u)
    right: float
    bottom: float               # slab underside (absolute height, metres)
    top: float                  # railing top
    depth: float                # projection from the wall: a setting, not a measurement
    score: float

    @property
    def width(self):
        return self.right - self.left

    def summary(self):
        return {key: round(value, 3) if isinstance(value, float) else value for key, value in asdict(self).items()}


def balcony_settings(options: dict) -> dict:
    values = {**BALCONY_DEFAULTS, **{key: options[key] for key in BALCONY_DEFAULTS if options.get(key) is not None}}
    values["balconies"] = values["balconies"] if values["balconies"] in BALCONY_MODES else "none"
    values["balcony_depth_m"] = float(min(2.5, max(0.2, float(values["balcony_depth_m"]))))
    return values


def balconies_from_candidates(rgba: np.ndarray, facade, candidates, depth: float,
                              rejected: dict | None = None) -> list[Balcony]:
    """Metric balconies from detector candidates labelled "balcony" (texture pixel boxes)."""
    height, width = rgba.shape[:2]
    texel_u, texel_z = facade.length / width, facade.height / height
    covered = rgba[..., 3] > 127
    rejected = {} if rejected is None else rejected

    def reject(reason):
        rejected[f"balcony {reason}"] = rejected.get(f"balcony {reason}", 0) + 1

    found = []
    for candidate in candidates:
        if candidate.label != "balcony":
            continue
        x0, y0, x1, y1 = candidate.box
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        left, right = facade.start + x0 * texel_u, facade.start + x1 * texel_u
        top, bottom = facade.top - y0 * texel_z, facade.top - y1 * texel_z
        if not (BALCONY_WIDTH_M[0] <= right - left <= BALCONY_WIDTH_M[1]
                and BALCONY_HEIGHT_M[0] <= top - bottom <= BALCONY_HEIGHT_M[1]):
            reject("size")
            continue
        if bottom - facade.bottom < MIN_BALCONY_FLOOR_M or top > facade.top - 0.2:
            reject("height on the façade")
            continue
        if left < facade.start + 0.1 or right > facade.end - 0.1:
            reject("façade edge")
            continue
        if covered[y0:y1, x0:x1].mean() < 0.95:
            reject("not fully photographed")
            continue
        # Detector boxes often include the door behind the railing: keep the railing's height.
        railing_top = bottom + SLAB_M + RAILING_M if top - bottom > SLAB_M + RAILING_M + 0.4 else top
        found.append(Balcony(facade.index, left, right, bottom, railing_top, depth, round(float(candidate.score), 3)))
    return regularise(found)


def clusters(values, tolerance):
    order = np.argsort(values)
    groups, current = [], []
    for index in order:
        if current and values[index] - values[current[0]] > tolerance:
            groups.append(current)
            current = []
        current.append(index)
    if current:
        groups.append(current)
    return groups


def regularise(balconies: list[Balcony]) -> list[Balcony]:
    """Align slabs to shared floor heights and edges to shared columns, and join overlaps on a floor."""
    for attribute in ("bottom", "left", "right"):
        values = np.array([getattr(item, attribute) for item in balconies])
        for group in clusters(values, SNAP_M):
            if len(group) > 1:
                median = float(np.median(values[group]))
                for index in group:
                    setattr(balconies[index], attribute, median)
    joined = []
    for item in sorted(balconies, key=lambda value: (value.facade, value.bottom, value.left)):
        last = joined[-1] if joined else None
        if last and last.facade == item.facade and abs(last.bottom - item.bottom) < SNAP_M \
                and item.left < last.right + 0.05:
            last.right = max(last.right, item.right)
            last.top = max(last.top, item.top)
            last.score = max(last.score, item.score)
        else:
            joined.append(item)
    for item in joined:
        item.top = max(item.top, item.bottom + SLAB_M + 0.3)
    return joined


def attach_doors(openings, balconies: list[Balcony]) -> int:
    """Windows that open onto a balcony are balcony doors: the railing hides their lower part, so they
    are extended down to the slab and built as doors. Returns how many were changed."""
    changed = 0
    for opening in openings:
        if opening.kind != "window":
            continue
        for balcony in balconies:
            overlap = min(opening.right, balcony.right) - max(opening.left, balcony.left)
            slab_top = balcony.bottom + SLAB_M
            if balcony.facade == opening.facade and overlap > 0.6 * opening.width \
                    and slab_top - 0.3 <= opening.bottom <= balcony.top + 0.3:
                if opening.top - slab_top >= 1.8:
                    # Door-height down to the slab: a balcony door. Shorter windows stay as detected.
                    opening.bottom = slab_top
                    opening.kind = "door"
                    changed += 1
                break
    return changed


# --------------------------------------------------------------------------- geometry

def cuboid(result, facade, u0, u1, z0, z1, o0, o1, role, front_role=None):
    """An axis-aligned box in façade coordinates (u along the wall, z up, o outwards from the wall).

    (u, z, o) is right-handed because u runs to the right seen from outside, so each face below is
    counter-clockwise seen from outside. The front face (o = o1) can take its own role and the façade
    texture's UVs, so it shows what the photograph shows at that place."""
    from .openings import add_face, facade_uv

    normal = np.array([*facade.normal, 0.0])

    def point(u, z, o):
        return facade.point(u, z) + normal * o

    faces = [
        ([(u0, z0, o1), (u1, z0, o1), (u1, z1, o1), (u0, z1, o1)], "front"),
        ([(u0, z0, o0), (u0, z1, o0), (u1, z1, o0), (u1, z0, o0)], "back"),
        ([(u0, z1, o0), (u0, z1, o1), (u1, z1, o1), (u1, z1, o0)], "top"),
        ([(u0, z0, o0), (u1, z0, o0), (u1, z0, o1), (u0, z0, o1)], "bottom"),
        ([(u1, z0, o0), (u1, z1, o0), (u1, z1, o1), (u1, z0, o1)], "right"),
        ([(u0, z0, o0), (u0, z0, o1), (u0, z1, o1), (u0, z1, o0)], "left"),
    ]
    for corners, side in faces:
        if side == "back" and o0 <= 1e-6:
            continue        # against the wall: never visible
        world = [point(u, z, o) for u, z, o in corners]
        if side == "front" and front_role:
            add_face(result, world, front_role, [facade_uv(facade, u, z) for u, z, _ in corners])
        else:
            add_face(result, world, role)


def balcony_geometry(facades, balconies: list[Balcony], texture_roles: dict) -> dict:
    """Slab and railing meshes for the balconies. texture_roles maps a façade index to its photo role;
    without a photograph the parts use plain balcony materials."""
    result = {"vertices": [], "faces": [], "roles": [], "face_uv": []}
    by_index = {facade.index: facade for facade in facades}
    for balcony in balconies:
        facade = by_index.get(balcony.facade)
        if facade is None:
            continue
        photo = texture_roles.get(balcony.facade)
        front = f"{photo}-balcony" if photo else None
        slab = f"{photo}-balcony-slab" if photo else "balcony-slab"
        railing = f"{photo}-railing" if photo else "railing"
        l, r, b, d = balcony.left, balcony.right, balcony.bottom, balcony.depth
        t, s = RAILING_THICKNESS_M, b + SLAB_M
        cuboid(result, facade, l, r, b, s, 0.0, d, slab, front)
        cuboid(result, facade, l, r, s, balcony.top, d - t, d, railing, front)
        if d > 2 * t + 0.05:
            cuboid(result, facade, l, l + t, s, balcony.top, 0.0, d - t, railing)
            cuboid(result, facade, r - t, r, s, balcony.top, 0.0, d - t, railing)
    return result


def region_color(rgba: np.ndarray, facade, left, right, bottom, top) -> str | None:
    """Median photographed colour of a façade region, as #rrggbb."""
    height, width = rgba.shape[:2]
    x0 = int((left - facade.start) / facade.length * width)
    x1 = int(np.ceil((right - facade.start) / facade.length * width))
    y0 = int((facade.top - top) / facade.height * height)
    y1 = int(np.ceil((facade.top - bottom) / facade.height * height))
    patch = rgba[max(0, y0):y1, max(0, x0):x1]
    pixels = patch[..., :3][patch[..., 3] > 127]
    if len(pixels) < 20:
        return None
    return "#%02x%02x%02x" % tuple(int(value) for value in np.median(pixels, axis=0))


def report(balconies: list[Balcony], settings: dict, doors: int) -> dict:
    return {"method": METHOD, "estimate": True, "depth_source": "setting (not measured)", "settings": settings,
            "balconies": len(balconies), "balcony_doors": doors,
            "facades_with_balconies": len({item.facade for item in balconies}),
            "items": [item.summary() for item in balconies]}


def summary(data: dict) -> str:
    count = data.get("balconies", 0)
    if not count:
        return "no balconies found"
    return f"{count} balcon{'ies' if count != 1 else 'y'} ({data['settings']['balcony_depth_m']:g} m deep, assumed)"
