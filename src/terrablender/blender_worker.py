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


def grid_object(name, path, collection, material):
    """Create a large terrain mesh from arrays without per-vertex Python loops."""
    import numpy as np

    with np.load(path, allow_pickle=False) as arrays:
        vertices, faces, uv = arrays["vertices"], arrays["faces"], arrays["uv"]
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
    corners = faces.shape[1]
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, corners, dtype=np.int32))
    mesh.update(calc_edges=True)
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", uv[faces.ravel()].astype(np.float32).ravel())
    if mesh.validate():
        raise ValueError(f"Blender corrected invalid terrain geometry for {name}.")
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def build_terrain(request):
    scene = new_scene()
    metadata(scene, request)
    collection = bpy.data.collections.new("Terrain")
    scene.collection.children.link(collection)
    for index, terrain in enumerate(request["geometry"]["tiles"]):
        material = make_material("Terrain", COLORS["terrain"], "terrain", terrain["texture"])
        name = "Terrain" if index == 0 else f"Terrain {index + 1}"
        if "mesh" in terrain:
            obj = grid_object(name, terrain["mesh"], collection, material)
        else:
            obj = make_mesh(name, terrain, collection, {"terrain": material})
        obj["terrablender_elevation_source"] = terrain["elevation_source"]
        obj["terrablender_sources"] = json.dumps(terrain["sources"])
        if terrain.get("spacing"):
            obj["terrablender_sample_spacing_m"] = list(terrain["spacing"])
    bpy.context.view_layer.update()
    save(Path(request["directory"]) / "terrain.blend")


def assemble(request):
    scene = new_scene()
    metadata(scene, request)
    scene["terrablender_publication"] = request["publication"]
    scene["terrablender_sources"] = json.dumps(request["sources"], ensure_ascii=False)
    for filename in request["assets"]:
        with bpy.data.libraries.load(filename, link=False) as (available, imported):
            imported.collections = available.collections
        for collection in imported.collections:
            if collection is not None:
                scene.collection.children.link(collection)
    if not scene.objects:
        raise ValueError("Generate a building or import terrain before assembling a scene.")
    bpy.context.view_layer.update()
    save(Path(request["output"]))


if __name__ == "__main__":
    specification = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    {"asset": build_asset, "terrain": build_terrain, "assemble": assemble}[specification["operation"]](specification)
