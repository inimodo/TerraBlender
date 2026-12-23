"""Blender-side entry point. Run only with Blender's bundled Python."""

import json
import sys
from pathlib import Path

import bpy


COLORS = {"ground": "#756c5b", "terrain": "#777d67", "window": "#415766", "door": "#51463d", "frame": "#e7e3db",
          "door-frame": "#3f342b", "sill": "#cfc8bb",
          "balcony": "#bdb6aa", "balcony-slab": "#cfc8bb", "railing": "#4f4f4c"}


def linear_color(color):
    rgb = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    return tuple(value / 12.92 if value < 0.04045 else ((value + 0.055) / 1.055) ** 2.4
                 for value in rgb) + (1.0,)


def make_material(name, color, role, texture=None):
    material = bpy.data.materials.new(name)
    material.diffuse_color = linear_color(color)
    material["terra_color"] = color
    material["terrablender_role"] = role
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = material.diffuse_color
    shader.inputs["Roughness"].default_value = 0.28 if role == "window" else 0.78
    if texture:
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(texture, check_existing=True)
        node.image.pack()
        material["terrablender_texture"] = Path(texture).name
        mix = material.node_tree.nodes.new("ShaderNodeMixRGB")
        mix.name = "TerraBlender base mix"
        mix.inputs[1].default_value = material.diffuse_color
        material.node_tree.links.new(node.outputs["Alpha"], mix.inputs[0])
        material.node_tree.links.new(node.outputs["Color"], mix.inputs[2])
        material.node_tree.links.new(mix.outputs[0], shader.inputs["Base Color"])
    return material


def make_mesh(name, geometry, collection, materials):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(geometry["vertices"], [], geometry["faces"])
    mesh.update()
    if mesh.validate():
        raise ValueError(f"Blender corrected invalid geometry for {name}.")
    material_indices = {}
    for role, material in materials.items():
        material_indices[role] = len(mesh.materials)
        mesh.materials.append(material)
    uv = mesh.uv_layers.new(name="UVMap").data
    face_uv = geometry.get("face_uv") or [None] * len(geometry["faces"])
    for face, role, corners in zip(mesh.polygons, geometry["roles"], face_uv):
        face.material_index = material_indices[role]
        for corner, loop_index in enumerate(face.loop_indices):
            vertex_index = mesh.loops[loop_index].vertex_index
            x, y, z = mesh.vertices[vertex_index].co
            if corners:
                # Façade texture space: from_pydata keeps each face's corner order.
                coordinates = corners[corner]
            elif geometry.get("uv"):
                coordinates = geometry["uv"][vertex_index]
            elif abs(face.normal.z) > 0.5:
                coordinates = (x, y)
            elif abs(face.normal.x) > abs(face.normal.y):
                coordinates = (y, z)
            else:
                coordinates = (x, z)
            uv[loop_index].uv = coordinates
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def new_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def metadata(scene, request):
    geo = request["reference"]
    scene["terrablender_crs"] = geo["crs"] or "Unspecified"
    scene["terrablender_origin"] = geo["origin"] or [0.0, 0.0, 0.0]
    scene["terrablender_project"] = geo["name"]


def preview(objects, path):
    meshes = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        material = obj.data.materials
        entry = {
            "name": obj.name,
            "vertices": [list(obj.matrix_world @ vertex.co) for vertex in obj.data.vertices],
            "faces": [list(face.vertices) for face in obj.data.polygons],
            "colors": [material[face.material_index].get("terra_color", "#999999") for face in obj.data.polygons],
        }
        textures = [material[face.material_index].get("terrablender_texture") for face in obj.data.polygons]
        if any(textures) and obj.data.uv_layers:
            layer = obj.data.uv_layers.active.data
            entry["textures"] = textures
            entry["face_uv"] = [[list(layer[index].uv) for index in face.loop_indices] if texture else None
                                for face, texture in zip(obj.data.polygons, textures)]
        meshes.append(entry)
    if not meshes:
        raise ValueError("The Blender asset contains no mesh objects.")
    path.write_text(json.dumps(meshes, separators=(",", ":")), encoding="utf-8")


def save(path):
    result = bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    if result != {"FINISHED"} or not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Blender could not save {path.name}.")


def build_asset(request):
    building = request["building"]
    identity = building["id"]
    stage = request["stage"]
    directory = Path(request["directory"])
    options = request["options"]
    if stage in {"materials", "details"}:
        bpy.ops.wm.open_mainfile(filepath=request["previous_asset"], load_ui=False)
        scene = bpy.context.scene
        collection = next(child for child in scene.collection.children if child.get("terrablender_id") == identity)
    else:
        scene = new_scene()
        collection = bpy.data.collections.new(f"{building['name']} [{identity[:8]}]")
        scene.collection.children.link(collection)
    metadata(scene, request)
    collection["terrablender_id"] = identity
    collection["terrablender_provenance"] = json.dumps(building["provenance"], ensure_ascii=False)
    collection["terrablender_parameters"] = json.dumps(options, ensure_ascii=False)
    colors = {**COLORS, "wall": options["wall_color"], "roof": options["roof_color"], "reveal": options["wall_color"]}
    if stage in {"all", "geometry", "photos"}:
        photo_materials = request["geometry"].get("materials") or {}
        materials = {}
        for role in sorted(set(request["geometry"]["roles"])):
            if role in photo_materials:
                base = photo_materials[role]["base"]
                entry = photo_materials[role]
                name = role.replace("facade-", "Photo façade ").replace("-", " ")
                materials[role] = make_material(name, entry.get("color", colors[base]), base, entry.get("texture"))
            else:
                materials[role] = make_material(role.title(), colors[role], role)
        obj = make_mesh(building["name"], request["geometry"], collection, materials)
        obj["terrablender_id"] = identity
        obj["terrablender_part"] = "shell"
        obj["terrablender_height_source"] = options["height_source"]
        obj["terrablender_elevation_source"] = options["elevation_source"]
        if options.get("photo_report"):
            obj["terrablender_facade_photos"] = json.dumps(options["photo_report"], ensure_ascii=False)
        if options.get("opening_report"):
            # Windows and doors are image-analysis estimates, not measured geometry.
            obj["terrablender_openings"] = json.dumps(options["opening_report"], ensure_ascii=False)
    elif stage == "materials":
        for obj in collection.objects:
            for material in obj.data.materials:
                role = material.get("terrablender_role") or material.name.lower().split(".")[0]
                if role in {"wall", "roof", "reveal"}:
                    color = colors[role]
                    material["terra_color"] = color
                    material.diffuse_color = linear_color(color)
                    material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = material.diffuse_color
                    mix = material.node_tree.nodes.get("TerraBlender base mix")
                    if mix:
                        # Photographed façades show the wall material where no photograph reaches.
                        mix.inputs[1].default_value = material.diffuse_color
    if stage in {"all", "geometry", "photos", "details"}:
        for obj in list(collection.objects):
            if obj.get("terrablender_part") == "details":
                bpy.data.objects.remove(obj, do_unlink=True)
        details = request.get("details")
        if details and details["faces"]:
            materials = {role: make_material(role.title(), colors[role], role)
                         for role in sorted(set(details["roles"]))}
            obj = make_mesh(f"{building['name']} · inferred façade details", details, collection, materials)
            obj["terrablender_id"] = identity
            obj["terrablender_part"] = "details"
            obj["terrablender_detail_source"] = "Procedural estimate"
    for obj in collection.objects:
        for material in obj.data.materials:
            if "terrablender_role" not in material:
                material["terrablender_role"] = material.name.lower().split(".")[0]
    bpy.context.view_layer.update()
    save(directory / "building.blend")
    result = bpy.ops.export_scene.gltf(filepath=str(directory / "building.glb"),
                                       export_format="GLB", export_extras=True)
    if result != {"FINISHED"}:
        raise RuntimeError("Blender could not export the building GLB.")
    preview(collection.objects, directory / "preview.json")


PLAIN = {"rail": ("Rail steel", "#6b6966", 0.45, 0.85), "sleeper": ("Concrete sleeper", "#8d877d", 0.9, 0.0),
         "marking": ("Road marking", "#d6d5d0", 0.6, 0.0)}
TERRAIN_PARTS = ("ground", "kerb", "rail", "sleeper", "marking")
HEIGHT_SHARE, BLEND, TINT_RANGE = 0.35, 0.18, 2.0       # the rule of ground_layers.blend_weights


class Nodes:
    """Short notation for shader nodes."""

    def __init__(self, material):
        self.tree = material.node_tree
        self.column = 0

    def add(self, kind, **settings):
        node = self.tree.nodes.new(kind)
        node.location = (-1800 + 30 * (self.column % 40), 600 - 45 * self.column)
        self.column += 1
        for name, value in settings.items():
            setattr(node, name, value)
        return node

    def put(self, socket, value):
        if hasattr(value, "is_output"):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, operation, a, b=0.0):
        node = self.add("ShaderNodeMath", operation=operation)
        self.put(node.inputs[0], a)
        self.put(node.inputs[1], b)
        return node.outputs[0]

    def vector(self, operation, a, b=None, scale=None):
        node = self.add("ShaderNodeVectorMath", operation=operation)
        self.put(node.inputs[0], a)
        if b is not None:
            self.put(node.inputs[1], b)
        if scale is not None:
            self.put(node.inputs["Scale"], scale)
        return node.outputs[0]

    def image(self, path, data, vector=None, extension="REPEAT", name=None):
        node = self.add("ShaderNodeTexImage", extension=extension)
        node.image = packed_image(path, data)
        if name:
            node.name = name
        if vector is not None:
            self.put(node.inputs["Vector"], vector)
        return node.outputs["Color"], node.outputs["Alpha"]

    def mapped(self, vector, scale, offset, name=None):
        node = self.add("ShaderNodeMapping")
        self.put(node.inputs["Vector"], vector)
        place(node, scale, offset)
        if name:
            node.name = name
        return node.outputs[0]

    def mix(self, factor, a, b):
        return self.vector("ADD", self.vector("SCALE", a, scale=self.math("SUBTRACT", 1.0, factor)), self.vector("SCALE", b, scale=factor))


def place(node, scale, offset):
    node.inputs["Location"].default_value = (*offset, 0)
    node.inputs["Scale"].default_value = (*scale, 1)


def packed_image(path, data, loaded={}):
    """An image stored in the scene. Changing its settings decodes it again, so every file is loaded once."""
    if path not in loaded:
        image = bpy.data.images.load(path, check_existing=True)
        image.alpha_mode = "CHANNEL_PACKED"
        image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        if not image.packed_file:
            image.pack()
        loaded[path] = image
    return loaded[path]


def tile_images(entry):
    return str(Path(entry["path"]) / "color_height.png"), str(Path(entry["path"]) / "normal_roughness.png")


def finish_surface(nodes, material, color, normal, roughness):
    """Connect colour (linear), encoded normal and roughness with the shader."""
    shader = material.node_tree.nodes.get("Principled BSDF")
    nodes.put(shader.inputs["Base Color"], color)
    nodes.put(shader.inputs["Roughness"], roughness)
    if normal is not None:
        bump = nodes.add("ShaderNodeNormalMap", space="TANGENT")
        bump.uv_map = "UVMap"
        nodes.put(bump.inputs["Color"], normal)
        nodes.put(shader.inputs["Normal"], bump.outputs[0])


def ground_places(terrain, library):
    """Scale and offset of each texture mapping in a chunk, by node name: patterns continue across chunk borders."""
    west, south, east, north = terrain["bounds"]
    result = {"Patches": ((east - west, north - south), (west, south))}
    for key in terrain["layers"]["keys"]:
        tile = library[key]["tile_m"]
        scale = (east - west) / tile, (north - south) / tile
        result[key] = scale, (west / tile % 1, south / tile % 1)
        result[f"{key} shifted"] = scale, ((west / tile + 0.37) % 1, (south / tile + 0.61) % 1)
    return result


def ground_material(name, terrain, library, finished):
    """The chunk's materials, combined by its masks and the relief of each material.

    Chunks with the same materials have the same nodes: ``finished`` keeps one of each kind, and a copy only needs its
    own masks and offsets. Building every node again takes minutes for a city."""
    layers, places = terrain["layers"], ground_places(terrain, library)
    kind = (*layers["keys"], len(layers["masks"]))
    if kind in finished:
        material = finished[kind].copy()
        material.name = name
        nodes = material.node_tree.nodes
        for number, path in enumerate(layers["masks"]):
            nodes[f"Mask {number + 1}"].image = packed_image(path, True)
        nodes["Tint"].image = packed_image(layers["tint"], True)
        for label, (scale, offset) in places.items():
            if label in nodes:
                place(nodes[label], scale, offset)
        return material
    material = make_material(name, COLORS["terrain"], "terrain")
    material["terrablender_layers"] = json.dumps(terrain["layers"]["keys"])
    finished[kind] = material
    nodes = Nodes(material)
    uv = nodes.add("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
    weights = []
    for number, path in enumerate(layers["masks"]):
        color, alpha = nodes.image(path, True, uv, "EXTEND", f"Mask {number + 1}")
        split = nodes.add("ShaderNodeSeparateColor")
        nodes.put(split.inputs[0], color)
        weights += [*split.outputs[:3], alpha]
    noise = nodes.add("ShaderNodeTexNoise", noise_dimensions="2D")
    nodes.put(noise.inputs["Vector"], nodes.mapped(uv, *places["Patches"], "Patches"))
    noise.inputs["Scale"].default_value = 0.35
    noise.inputs["Detail"].default_value = 2.0
    patch = nodes.math("MINIMUM", nodes.math("MAXIMUM", nodes.math("MULTIPLY", nodes.math("SUBTRACT", noise.outputs[0], 0.44), 8.0), 0.0), 1.0)
    found = []
    for key, weight in zip(layers["keys"], weights):
        entry = library[key]
        where = nodes.mapped(uv, *places[key], key)
        color_file, normal_file = tile_images(entry)
        color, height = nodes.image(color_file, False, where)
        normal, rough = nodes.image(normal_file, True, where)
        if entry.get("natural"):
            # A second, shifted copy in irregular patches hides the repetition.
            other = nodes.mapped(uv, *places[f"{key} shifted"], f"{key} shifted")
            second, second_height = nodes.image(color_file, False, other)
            second_normal, _ = nodes.image(normal_file, True, other)
            color, normal = nodes.mix(patch, color, second), nodes.mix(patch, normal, second_normal)
            height = nodes.math("ADD", nodes.math("MULTIPLY", height, nodes.math("SUBTRACT", 1.0, patch)), nodes.math("MULTIPLY", second_height, patch))
        strength = nodes.math("MINIMUM", nodes.math("MULTIPLY", weight, 8.0), 1.0)
        relief = nodes.math("MULTIPLY", nodes.math("MULTIPLY", nodes.math("SUBTRACT", height, 0.5), HEIGHT_SHARE), strength)
        # Absent materials fall below every present one.
        absent = nodes.math("LESS_THAN", weight, 0.004)
        found.append((nodes.math("SUBTRACT", nodes.math("ADD", weight, relief), nodes.math("MULTIPLY", absent, 2.0)), color, normal, rough))
    top = found[0][0]
    for item in found[1:]:
        top = nodes.math("MAXIMUM", top, item[0])
    floor = nodes.math("SUBTRACT", top, BLEND)
    shares = [nodes.math("MAXIMUM", nodes.math("SUBTRACT", item[0], floor), 0.0) for item in found]
    total = shares[0]
    for share in shares[1:]:
        total = nodes.math("ADD", total, share)
    color = normal = rough = None
    for share, (_, own_color, own_normal, own_rough) in zip(shares, found):
        part = nodes.math("DIVIDE", share, total)
        values = nodes.vector("SCALE", own_color, scale=part), nodes.vector("SCALE", own_normal, scale=part), nodes.math("MULTIPLY", own_rough, part)
        color = values[0] if color is None else nodes.vector("ADD", color, values[0])
        normal = values[1] if normal is None else nodes.vector("ADD", normal, values[1])
        rough = values[2] if rough is None else nodes.math("ADD", rough, values[2])
    tint, _ = nodes.image(layers["tint"], True, uv, "EXTEND", "Tint")
    color = nodes.vector("MULTIPLY", color, nodes.vector("SCALE", tint, scale=TINT_RANGE))
    finish_surface(nodes, material, color, normal, rough)
    return material


def part_material(part, library, shared):
    """Kerbs, rails, sleepers and markings: one material each for the whole terrain."""
    if part in shared:
        return shared[part]
    if part == "kerb" and "kerb" in library:
        entry = library["kerb"]
        material = make_material("Kerb stone", "#a29f99", "terrain")
        nodes = Nodes(material)
        uv = nodes.add("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
        where = nodes.mapped(uv, (1 / entry["tile_m"],) * 2, (0, 0))
        color_file, normal_file = tile_images(entry)
        color, _ = nodes.image(color_file, False, where)
        _, rough = nodes.image(normal_file, True, where)
        finish_surface(nodes, material, color, None, rough)
    else:
        label, color, rough, metal = PLAIN.get(part, ("Kerb stone", "#a29f99", 0.7, 0.0))
        material = make_material(label, color, "terrain")
        shader = material.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["Metallic"].default_value = metal
    shared[part] = material
    return material


def grid_object(name, path, collection, material, origin=None, other_materials=None):
    """Create a large terrain mesh from arrays without per-vertex Python loops."""
    import numpy as np

    with np.load(path, allow_pickle=False) as arrays:
        vertices, faces, uv = arrays["vertices"], arrays["faces"], arrays["uv"]
        triangles = arrays["triangles"] if "triangles" in arrays.files else np.zeros((0, 3), np.int32)
        parts = arrays["parts"] if "parts" in arrays.files else None
        normals = arrays["normals"] if parts is not None else None
    if origin:
        # Chunks have their own origin (south-west corner), as game engines expect.
        vertices = vertices.astype(np.float64) - np.asarray(origin)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
    corners = faces.shape[1]
    indices = np.concatenate([faces.ravel(), triangles.ravel()]).astype(np.int32)
    mesh.loops.add(len(indices))
    mesh.loops.foreach_set("vertex_index", indices)
    mesh.polygons.add(len(faces) + len(triangles))
    mesh.polygons.foreach_set("loop_start", np.concatenate([
        np.arange(0, faces.size, corners, dtype=np.int32), faces.size + np.arange(0, triangles.size, 3, dtype=np.int32)]).astype(np.int32))
    mesh.update(calc_edges=True)
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", uv[indices].astype(np.float32).ravel())
    if mesh.validate():
        raise ValueError(f"Blender corrected invalid terrain geometry for {name}.")
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.materials.append(material)
    if parts is not None:
        slots = np.zeros(len(TERRAIN_PARTS), np.int32)
        for part in np.unique(parts):
            if part:
                slots[part] = len(mesh.materials)
                mesh.materials.append(other_materials(TERRAIN_PARTS[part]))
        mesh.polygons.foreach_set("material_index", slots[parts])
    mesh.update()
    if normals is not None:
        # The terrain's own normals: smooth across chunks and unaffected by kerbs.
        mesh.normals_split_custom_set_from_vertices(normals.tolist())
    obj = bpy.data.objects.new(name, mesh)
    if origin:
        obj.location = origin
    collection.objects.link(obj)
    return obj


def build_terrain(request):
    scene = new_scene()
    metadata(scene, request)
    collection = bpy.data.collections.new("Terrain")
    scene.collection.children.link(collection)
    if request["geometry"].get("report"):
        collection["terrablender_report"] = json.dumps(request["geometry"]["report"], ensure_ascii=False)
    library, shared, finished = request["geometry"].get("materials") or {}, {}, {}
    if library:
        collection["terrablender_ground_materials"] = json.dumps(library, ensure_ascii=False)
    for index, terrain in enumerate(request["geometry"]["tiles"]):
        if terrain.get("layers"):
            material = ground_material(f"Ground {index + 1}", terrain, library, finished)
        else:
            material = make_material("Terrain", COLORS["terrain"], "terrain", terrain["texture"])
        name = terrain.get("name") or ("Terrain" if index == 0 else f"Terrain {index + 1}")
        if "mesh" in terrain:
            obj = grid_object(name, terrain["mesh"], collection, material, terrain.get("origin"),
                              lambda part: part_material(part, library, shared))
        else:
            obj = make_mesh(name, terrain, collection, {"terrain": material})
        obj["terrablender_elevation_source"] = terrain["elevation_source"]
        obj["terrablender_sources"] = json.dumps(terrain["sources"])
        if terrain.get("spacing"):
            obj["terrablender_sample_spacing_m"] = list(terrain["spacing"])
    bpy.context.view_layer.update()
    save(Path(request["directory"]) / "terrain.blend")


def scale_objects(objects, factor):
    """Scale about the project origin; children follow their parents."""
    from mathutils import Matrix

    if factor == 1:
        return
    scaling = Matrix.Diagonal((factor, factor, factor, 1.0))
    for obj in objects:
        if obj.parent is None:
            obj.matrix_basis = scaling @ obj.matrix_basis


def remove_collection(collection):
    for obj in list(collection.all_objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for child in list(collection.children_recursive):
        bpy.data.collections.remove(child)
    bpy.data.collections.remove(collection)


def append_collections(filename):
    with bpy.data.libraries.load(filename, link=False) as (available, imported):
        imported.collections = available.collections
    return [collection for collection in imported.collections if collection is not None]


def place_assets(request, collection):
    """Copies of the library objects that share their mesh data, one group per asset."""
    import numpy as np
    from mathutils import Matrix

    with np.load(request["arrays"], allow_pickle=False) as arrays:
        which, positions, headings, scales, ids = (arrays[name].tolist() for name in
                                                   ("asset", "position", "heading", "scale", "ids"))
    templates, groups = [], []
    masters = []
    for asset in request["assets"]:
        loaded = append_collections(asset["file"])
        masters += loaded
        children = {child for collection_ in loaded for child in collection_.children_recursive}
        objects = [obj for collection_ in loaded if collection_ not in children for obj in collection_.all_objects]
        templates.append([(obj, world_matrix(obj)) for obj in objects if obj.type != "EMPTY"])
        group = bpy.data.collections.new(asset["name"])
        group["terrablender_asset"] = asset["id"]
        group["terrablender_category"] = asset["category"]
        collection.children.link(group)
        groups.append(group)
    for index, position, heading, size, identity in zip(which, positions, headings, scales, ids):
        # Headings run clockwise from north (+Y); Blender turns counter-clockwise.
        matrix = Matrix.Translation(position) @ Matrix.Rotation(-heading, 4, "Z") @ Matrix.Diagonal((size, size, size, 1.0))
        for obj, own in templates[index]:
            placed = obj.copy()         # shares the mesh
            placed.parent = None
            placed.matrix_basis = matrix @ own
            placed["terrablender_placement"] = identity
            groups[index].objects.link(placed)
    for collection_ in masters:
        if collection_.name in bpy.data.collections:
            remove_collection(collection_)


def world_matrix(obj):
    """The object's place in its file; matrix_world is not evaluated for objects outside a scene."""
    matrix = obj.matrix_basis.copy()
    while obj.parent is not None:
        matrix = obj.parent.matrix_basis @ obj.matrix_parent_inverse @ matrix
        obj = obj.parent
    return matrix


def sync(request):
    """Exchange the changed parts of the scene. Collections without a TerraBlender tag are the user's own."""
    scene = None
    if request["base"]:
        try:
            bpy.ops.wm.open_mainfile(filepath=request["base"], load_ui=False)
            scene = bpy.context.scene
            if "terrablender_scale" not in scene:
                scene = None
        except RuntimeError as error:
            print(f"The previous scene could not be opened and is rebuilt: {error}")
    if scene is None:
        scene = new_scene()
    factor = 1.0 / request["scale"]
    previous = scene.get("terrablender_scale", request["scale"])
    metadata(scene, request)
    scene["terrablender_publication"] = request["publication"]
    scene["terrablender_scale"] = request["scale"]
    scene["terrablender_sources"] = json.dumps(request["sources"], ensure_ascii=False)
    wanted = {part["key"]: part for part in request["parts"]}
    present = set()
    for collection in list(scene.collection.children):
        key = collection.get("terrablender_part")
        if key is None:
            continue
        if key in wanted and key not in present and collection.get("terrablender_version") == wanted[key]["version"]:
            present.add(key)
            scale_objects(collection.all_objects, previous / request["scale"])
        else:
            remove_collection(collection)
    for key, part in wanted.items():
        if key in present:
            continue
        if part["placement"]:
            collection = bpy.data.collections.new("Placed assets")
            collection["terrablender_plan"] = part["placement"]["plan"]
            place_assets(part["placement"], collection)
            added = [collection]
        else:
            added = append_collections(part["file"])
            inner = {child for collection in added for child in collection.children_recursive}
            added = [collection for collection in added if collection not in inner]
        for collection in added:
            collection["terrablender_part"] = key
            collection["terrablender_version"] = part["version"]
            scene.collection.children.link(collection)
            scale_objects(collection.all_objects, factor)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.context.view_layer.update()
    save(Path(request["output"]))


PREVIEW_FACES = 5000
IMPORTERS = {".glb": "gltf", ".gltf": "gltf", ".fbx": "fbx", ".obj": "obj", ".stl": "stl", ".ply": "ply"}


def import_objects(path, scene):
    """Bring a model file into the scene and return its objects."""
    path = Path(path)
    if path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        scene = bpy.context.scene
        return scene, list(scene.objects)
    before = set(bpy.data.objects)
    match IMPORTERS[path.suffix.lower()]:
        case "gltf":
            bpy.ops.import_scene.gltf(filepath=str(path))
        case "fbx":
            bpy.ops.import_scene.fbx(filepath=str(path))
        case "obj":
            bpy.ops.wm.obj_import(filepath=str(path))
        case "stl":
            bpy.ops.wm.stl_import(filepath=str(path))
        case "ply":
            bpy.ops.wm.ply_import(filepath=str(path))
    return scene, [obj for obj in bpy.data.objects if obj not in before]


def base_color(material, cache):
    """(linear colour, image pixels or None) of a material's base colour, without using image files twice."""
    import numpy as np

    if material is None:
        return (0.6, 0.6, 0.6), None
    if material.name in cache:
        return cache[material.name]
    color, pixels = tuple(material.diffuse_color[:3]), None
    shader = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None) \
        if material.use_nodes and material.node_tree else None
    if shader:
        socket = shader.inputs["Base Color"]
        color = tuple(socket.default_value[:3])
        node = socket.links[0].from_node if socket.links else None
        seen = 0
        while node is not None and node.type != "TEX_IMAGE" and seen < 8:
            linked = next((item for item in node.inputs if item.links), None)
            node = linked.links[0].from_node if linked else None
            seen += 1
        if node is not None and node.image and node.image.size[0]:
            image = node.image
            pixels = np.array(image.pixels[:], np.float32).reshape(image.size[1], image.size[0], image.channels)
    cache[material.name] = color, pixels
    return cache[material.name]


def srgb(values):
    import numpy as np

    values = np.clip(values, 0, 1)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055)


def mesh_preview(objects, path):
    """Triangles with one colour each, as the views draw them; returns the face count."""
    import numpy as np

    graph = bpy.context.evaluated_depsgraph_get()
    triangles, colors, cache, faces = [], [], {}, 0
    for obj in objects:
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            continue
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        if mesh is None or not mesh.polygons:
            continue
        mesh.calc_loop_triangles()
        count = len(mesh.loop_triangles)
        faces += len(mesh.polygons)
        points = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", points)
        matrix = np.array(evaluated.matrix_world)
        points = points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        corner = np.empty(count * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", corner)
        loops = np.empty(count * 3, np.int32)
        mesh.loop_triangles.foreach_get("loops", loops)
        slot = np.empty(count, np.int32)
        mesh.loop_triangles.foreach_get("material_index", slot)
        color = np.full((count, 3), 0.6, np.float32)
        uv = None
        if mesh.uv_layers.active:
            uv = np.empty(len(mesh.loops) * 2, np.float32)
            mesh.uv_layers.active.data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)[loops].reshape(-1, 3, 2).mean(axis=1) % 1.0
        painted = mesh.color_attributes.active_color if len(mesh.color_attributes) else None
        for index in np.unique(slot):
            material = mesh.materials[index] if index < len(mesh.materials) else None
            plain, pixels = base_color(material, cache)
            chosen = slot == index
            if pixels is not None and uv is not None:
                height, width = pixels.shape[:2]
                at = uv[chosen]
                color[chosen] = pixels[(at[:, 1] * (height - 1)).astype(int), (at[:, 0] * (width - 1)).astype(int), :3]
            else:
                color[chosen] = srgb(np.array(plain))
        if painted is not None and all(item is None for _, item in cache.values()) and any(
                material and material.use_nodes and any(node.type in {"VERTEX_COLOR", "ATTRIBUTE"}
                                                        for node in material.node_tree.nodes) for material in mesh.materials):
            values = np.empty(len(painted.data) * 4, np.float32)
            painted.data.foreach_get("color_srgb", values)
            color = values.reshape(-1, 4)[loops if painted.domain == "CORNER" else corner, :3].reshape(-1, 3, 3).mean(axis=1)
        triangles.append(points[corner].reshape(-1, 3, 3))
        colors.append(np.clip(color * 255, 0, 255).astype(np.uint8))
        evaluated.to_mesh_clear()
    if not triangles:
        raise ValueError("The asset contains no visible mesh.")
    triangles, colors = np.concatenate(triangles).astype(np.float32), np.concatenate(colors)
    np.savez_compressed(path, triangles=triangles, colors=colors)
    return faces


def mesh_bounds(objects):
    """World bounds of the evaluated meshes."""
    import numpy as np

    graph = bpy.context.evaluated_depsgraph_get()
    corners = []
    for obj in objects:
        if obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            evaluated = obj.evaluated_get(graph)
            matrix = np.array(evaluated.matrix_world)
            corners.append(np.array([tuple(corner) for corner in evaluated.bound_box]) @ matrix[:3, :3].T + matrix[:3, 3])
    if not corners:
        raise ValueError("The file contains no mesh.")
    corners = np.concatenate(corners)
    return corners.min(axis=0), corners.max(axis=0)


def library(request):
    """Save one library asset: its own .blend, a GLB and the preview mesh."""
    from mathutils import Matrix

    asset, directory = request["asset"], Path(request["directory"])
    scene = new_scene()
    if request.get("geometry"):
        geometry = request["geometry"]
        holder = bpy.data.collections.new(asset["name"])
        scene.collection.children.link(holder)
        materials = {role: make_material(role.replace("_", " ").title(), request["colors"][role], role)
                     for role in sorted(set(geometry["roles"]))}
        for role, material in materials.items():
            shader = material.node_tree.nodes.get("Principled BSDF")
            shader.inputs["Roughness"].default_value = {"glass": 0.08, "paint": 0.3, "metal": 0.4, "light": 0.2}.get(role, 0.8)
            shader.inputs["Metallic"].default_value = 0.8 if role == "metal" else 0.0
            if role == "light":
                shader.inputs["Emission Color"].default_value = material.diffuse_color
                shader.inputs["Emission Strength"].default_value = 0.5
        objects = [make_mesh(asset["name"], geometry, holder, materials)]
    else:
        scene, objects = import_objects(request["file"], scene)
    kept = []
    for obj in objects:
        if obj.type == "CAMERA":
            bpy.data.objects.remove(obj, do_unlink=True)
        else:
            kept.append(obj)
    objects = kept
    bpy.context.view_layer.update()
    faces = sum(len(obj.data.polygons) for obj in objects if obj.type == "MESH")
    if request.get("faces") and faces > request["faces"]:
        for obj in objects:
            if obj.type == "MESH":
                modifier = obj.modifiers.new("Reduce", "DECIMATE")
                modifier.ratio = request["faces"] / faces
        apply_modifiers(objects)
    if request.get("color"):
        material = make_material("Surface", request["color"], "surface")
        for obj in objects:
            if obj.type == "MESH" and not obj.data.materials and not len(obj.data.color_attributes):
                obj.data.materials.append(material)
    for obj in objects:
        # Scans and AI models carry their colours in the vertices; a material shows and exports them.
        if obj.type == "MESH" and not any(obj.data.materials) and len(obj.data.color_attributes):
            material = bpy.data.materials.new(f"{obj.name} colours")
            material.use_nodes = True
            node = material.node_tree.nodes.new("ShaderNodeVertexColor")
            node.layer_name = obj.data.color_attributes[0].name
            shader = material.node_tree.nodes["Principled BSDF"]
            material.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
            shader.inputs["Roughness"].default_value = 0.7
            obj.data.materials.clear()
            obj.data.materials.append(material)
    if request.get("place"):
        # Stand the model on the ground at the origin, turned and sized as asked.
        roots = [obj for obj in objects if obj.parent is None]
        turn = Matrix.Rotation(-request["turn"], 4, "Z")
        for obj in roots:
            obj.matrix_basis = turn @ obj.matrix_basis
        bpy.context.view_layer.update()
        low, high = mesh_bounds(objects)
        size = request["height"] / max(high[2] - low[2], 1e-6) if request.get("height") else 1.0
        move = Matrix.Diagonal((size, size, size, 1.0)) @ Matrix.Translation(
            (-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]))
        for obj in roots:
            obj.matrix_basis = move @ obj.matrix_basis
        bpy.context.view_layer.update()
    # Everything belongs to one collection, which the city scene copies.
    collection = bpy.data.collections.new(asset["name"])
    for obj in objects:
        for user in list(obj.users_collection):
            user.objects.unlink(obj)
        collection.objects.link(obj)
    for other in list(bpy.data.collections):
        if other is not collection and not other.all_objects:
            bpy.data.collections.remove(other)
    scene.collection.children.link(collection)
    collection["terrablender_asset"] = asset["id"]
    collection["terrablender_category"] = asset["category"]
    collection["terrablender_settings"] = json.dumps(request["settings"], ensure_ascii=False)
    for image in bpy.data.images:
        if image.source == "FILE" and not image.packed_file:
            try:
                image.pack()
            except RuntimeError as error:
                print(f"The image {image.name} could not be packed: {error}")
    bpy.context.view_layer.update()
    low, high = (corner.tolist() for corner in mesh_bounds(objects))
    faces = mesh_preview(objects, directory / "preview.npz")
    if faces > PREVIEW_FACES:
        # The views draw many copies: they get a reduced mesh, the asset itself stays complete.
        reduced = []
        for obj in objects:
            if obj.type == "MESH":
                modifier = obj.modifiers.new("Preview", "DECIMATE")
                modifier.ratio = PREVIEW_FACES / faces
                reduced.append((obj, modifier))
        bpy.context.view_layer.update()
        mesh_preview(objects, directory / "preview.npz")
        for obj, modifier in reduced:
            obj.modifiers.remove(modifier)
        bpy.context.view_layer.update()
    save(directory / "asset.blend")
    if bpy.ops.export_scene.gltf(filepath=str(directory / "asset.glb"), export_format="GLB",
                                 export_apply=True) != {"FINISHED"}:
        raise RuntimeError("Blender could not export the asset GLB.")
    (directory / "asset.json").write_text(json.dumps({
        "size_m": [round(high[axis] - low[axis], 4) for axis in range(3)], "low": low, "high": high, "faces": faces,
        "objects": len(objects)}), encoding="utf-8")


def apply_modifiers(objects):
    """Replace meshes by their evaluated form."""
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        if obj.type == "MESH" and obj.modifiers:
            mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph))
            obj.modifiers.clear()
            obj.data = mesh


if __name__ == "__main__":
    specification = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    {"asset": build_asset, "terrain": build_terrain, "sync": sync,
     "library": library}[specification["operation"]](specification)
