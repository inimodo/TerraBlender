"""Retained OpenGL geometry, depth-tested rendering and building picking.

Buildings use flat per-face colors, or photographed façade textures. Terrain uses indexed grids with smooth
normals, hillshade lighting and the orthophoto as a mipmapped texture, so a
1 m elevation model keeps its relief in the preview.
"""

import sys

import moderngl
import numpy as np
from PySide6.QtGui import QImage


def triangle_buffer(vertices, faces, colors, shade):
    # Blender emits triangles and convex quads for the supported mesh generators.
    triangles = []
    owners = []
    for index, face in enumerate(faces):
        for corner in range(1, len(face) - 1):
            triangles.append((face[0], face[corner], face[corner + 1]))
            owners.append(index)
    positions = vertices[np.asarray(triangles)].astype("f4")
    palette = {color: tuple(bytes.fromhex(color[1:])) for color in set(colors)}
    rgb = np.array([palette[color] for color in colors]) / 255 if colors else np.ones((len(faces), 3))
    packed = np.empty((*positions.shape[:2], 6), dtype="f4")
    packed[:, :, :3] = positions
    packed[:, :, 3:] = (rgb * shade[:, None])[owners, None, :]
    return packed


CAMERA = """
uniform vec3 eye, right_axis, up_axis, forward_axis;
uniform vec2 projection;
uniform float near;
vec4 project(vec3 position) {
    vec3 d = position - eye;
    float z = dot(d, forward_axis);
    return vec4(projection * vec2(dot(d, right_axis), -dot(d, up_axis)), z - 2.0 * near, z);
}
"""

FLAT_VERTEX = "#version 330\n" + CAMERA + """
in vec3 position, color;
uniform vec3 tint;
out vec3 rgb;
void main() {
    gl_Position = project(position);
    rgb = color * tint;
}
"""

FLAT_FRAGMENT = """#version 330
in vec3 rgb;
uniform float selected;
out vec4 pixel;
void main() {
    pixel = vec4(mix(rgb, vec3(1.0, 0.85, 0.45), selected), 1.0);
}
"""

TERRAIN_VERTEX = "#version 330\n" + CAMERA + """
in vec3 position, normal;
in vec2 uv;
out vec3 v_normal;
out vec2 v_uv;
out float v_height;
void main() {
    gl_Position = project(position);
    v_normal = normal;
    v_uv = uv;
    v_height = position.z;
}
"""

TERRAIN_FRAGMENT = """#version 330
in vec3 v_normal;
in vec2 v_uv;
in float v_height;
uniform sampler2D photo;
uniform bool textured;
uniform vec2 height_range;
out vec4 pixel;
vec3 ramp(float t) {
    vec3 low = vec3(0.34, 0.43, 0.33), mid = vec3(0.63, 0.62, 0.47), high = vec3(0.86, 0.84, 0.78);
    return t < 0.5 ? mix(low, mid, t * 2.0) : mix(mid, high, t * 2.0 - 1.0);
}
void main() {
    vec3 n = normalize(v_normal);
    // Cartographic hillshade: sun from the north-west at 45 degrees.
    float lambert = max(dot(n, normalize(vec3(-0.5, 0.5, 0.7071))), 0.0);
    vec3 base;
    float light;
    vec4 photo_pixel = textured ? texture(photo, v_uv) : vec4(0.0);
    if (photo_pixel.a > 0.5) {
        base = photo_pixel.rgb;
        light = 0.62 + 0.48 * lambert;
    } else {
        float span = max(height_range.y - height_range.x, 0.01);
        base = ramp(clamp((v_height - height_range.x) / span, 0.0, 1.0));
        light = 0.30 + 0.85 * lambert;
    }
    pixel = vec4(base * light, 1.0);
}
"""

# The generated ground: the rule of ground_layers.blend_weights, evaluated per pixel with the original materials.
GROUND_VERTEX = "#version 330\n" + CAMERA + """
in vec3 position, normal;
in vec2 uv;
in float part;
out vec3 v_normal, v_position;
out vec2 v_uv;
flat out int v_part;
void main() {
    gl_Position = project(position);
    // Rails and markings lie on the ground; a small bias keeps them visible from far away.
    if (part > 1.5) gl_Position.z -= 0.0004 * gl_Position.w;
    v_normal = normal;
    v_position = position;
    v_uv = uv;
    v_part = int(part + 0.5);
}
"""

GROUND_FRAGMENT = """#version 330
in vec3 v_normal, v_position;
in vec2 v_uv;
flat in int v_part;
uniform vec3 eye;
uniform sampler2DArray colors, reliefs;
uniform sampler2D mask0, mask1, tint;
uniform int count, layer[8], kerb;
uniform float tile_m[8];
uniform bool natural[8];
uniform float kerb_tile;
out vec4 pixel;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
vec3 to_linear(vec3 c) { return pow(c, vec3(2.2)); }
void main() {
    vec3 n = normalize(v_normal);
    vec3 base;
    float shine = 0.0;
    if (v_part == 0) {
        vec4 m0 = texture(mask0, v_uv), m1 = texture(mask1, v_uv);
        float weights[8] = float[8](m0.r, m0.g, m0.b, m0.a, m1.r, m1.g, m1.b, m1.a);
        float score[8];
        vec4 color[8], relief[8];
        vec2 place = mod(v_position.xy, 1024.0);
        vec2 dx = dFdx(v_position.xy), dy = dFdy(v_position.xy);
        float patches = clamp((noise(v_position.xy * 0.35) - 0.44) * 8.0, 0.0, 1.0);
        float top = -10.0;
        for (int i = 0; i < count; i++) {
            score[i] = -2.0;
            if (weights[i] < 0.004) continue;
            vec2 at = v_position.xy / tile_m[i];
            vec2 gx = dx / tile_m[i], gy = dy / tile_m[i];
            color[i] = textureGrad(colors, vec3(at.x, -at.y, layer[i]), vec2(gx.x, -gx.y), vec2(gy.x, -gy.y));
            relief[i] = textureGrad(reliefs, vec3(at.x, -at.y, layer[i]), vec2(gx.x, -gx.y), vec2(gy.x, -gy.y));
            if (natural[i] && patches > 0.0) {
                at += vec2(0.37, 0.61);
                color[i] = mix(color[i], textureGrad(colors, vec3(at.x, -at.y, layer[i]), vec2(gx.x, -gx.y), vec2(gy.x, -gy.y)), patches);
                relief[i] = mix(relief[i], textureGrad(reliefs, vec3(at.x, -at.y, layer[i]), vec2(gx.x, -gx.y), vec2(gy.x, -gy.y)), patches);
            }
            score[i] = weights[i] + 0.35 * (color[i].a - 0.5) * min(1.0, weights[i] * 8.0);
            top = max(top, score[i]);
        }
        base = vec3(0.0);
        vec3 bump = vec3(0.0);
        float total = 0.0, rough = 0.0;
        for (int i = 0; i < count; i++) {
            float share = max(score[i] - top + 0.18, 0.0);
            if (share <= 0.0) continue;
            base += to_linear(color[i].rgb) * share;
            bump += (relief[i].rgb * 2.0 - 1.0) * share;
            rough += relief[i].a * share;
            total += share;
        }
        base = base / total * texture(tint, v_uv).rgb * 2.0;
        bump = normalize(bump / total);
        n = normalize(vec3(n.xy + bump.xy * 1.2, n.z * bump.z));
        shine = 1.0 - rough / total;
    } else if (v_part == 1) {
        base = kerb >= 0 ? to_linear(texture(colors, vec3(v_uv.x / kerb_tile, -v_uv.y / kerb_tile, kerb)).rgb) : vec3(0.35, 0.34, 0.31);
    } else if (v_part == 2) {
        base = vec3(0.098, 0.096, 0.094); shine = 0.5;
    } else if (v_part == 3) {
        base = vec3(0.27, 0.245, 0.21);
    } else {
        base = vec3(0.66, 0.655, 0.62);
    }
    vec3 sun = normalize(vec3(-0.5, 0.5, 0.95));
    float lambert = max(dot(n, sun), 0.0);
    vec3 half_way = normalize(sun + normalize(eye - v_position));
    float gloss = pow(max(dot(n, half_way), 0.0), 60.0) * smoothstep(0.35, 0.95, shine);
    vec3 light = vec3(0.42, 0.45, 0.50) * (0.6 + 0.4 * n.z) + vec3(1.02, 0.97, 0.88) * lambert;
    pixel = vec4(pow(clamp(base * light + gloss * 0.6, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""

TEXTURED_VERTEX = "#version 330\n" + CAMERA + """
in vec3 position, color;
in vec2 uv;
out vec3 rgb;
out vec2 v_uv;
void main() {
    gl_Position = project(position);
    rgb = color;
    v_uv = uv;
}
"""

TEXTURED_FRAGMENT = """#version 330
in vec3 rgb;
in vec2 v_uv;
uniform sampler2D photo;
uniform float selected;
uniform float shade_scale;
out vec4 pixel;
void main() {
    vec4 texel = texture(photo, v_uv);
    // Photographed texels keep their colour; uncovered wall areas show the wall material.
    vec3 base = texel.a > 0.5 ? texel.rgb * shade_scale : rgb;
    pixel = vec4(mix(base, vec3(1.0, 0.85, 0.45), selected), 1.0);
}
"""

PICK_VERTEX = "#version 330\n" + CAMERA + """
in vec3 position;
void main() { gl_Position = project(position); }
"""

PICK_FRAGMENT = """#version 330
uniform vec3 id_color;
out vec4 pixel;
void main() { pixel = vec4(id_color, 1.0); }
"""

# Every source building in one draw call; a texture row of 4,096 buildings holds status colour and selection.
STATE_WIDTH = 4096

BATCH_VERTEX = "#version 330\n" + CAMERA + """
in vec3 position;
in float shade;
in uint owner;
uniform sampler2D state;
out vec3 rgb;
out float chosen;
void main() {
    gl_Position = project(position);
    vec4 value = texelFetch(state, ivec2(int(owner % 4096u), int(owner / 4096u)), 0);
    rgb = value.rgb * shade;
    chosen = value.a;
}
"""

BATCH_FRAGMENT = """#version 330
in vec3 rgb;
in float chosen;
out vec4 pixel;
void main() {
    pixel = vec4(mix(rgb, vec3(1.0, 0.85, 0.45), chosen * 0.6), 1.0);
}
"""

BATCH_PICK_VERTEX = "#version 330\n" + CAMERA + """
in vec3 position;
in uint owner;
uniform uint offset;
flat out uint index;
void main() {
    gl_Position = project(position);
    index = owner + offset;
}
"""

BATCH_PICK_FRAGMENT = """#version 330
flat in uint index;
out vec4 pixel;
void main() {
    pixel = vec4(float(index & 255u), float((index >> 8) & 255u), float((index >> 16) & 255u), 255.0) / 255.0;
}
"""


# Map features lie on the terrain: moving them slightly towards the viewer keeps them from flickering.
MAP_VERTEX = "#version 330\n" + CAMERA + """
in vec3 position;
in vec4 color;
out vec4 rgba;
void main() {
    vec4 place = project(position);
    place.z -= 0.004 * place.w;
    gl_Position = place;
    rgba = color;
}
"""

MAP_FRAGMENT = """#version 330
in vec4 rgba;
out vec4 pixel;
void main() { pixel = rgba; }
"""

# Placed library assets: one mesh drawn at many positions, turned clockwise from north.
INSTANCE_PLACE = """
in vec4 place;
in float heading;
in uint number;
vec3 world(vec3 p) {
    float s = sin(heading), c = cos(heading);
    return place.xyz + place.w * vec3(p.x * c + p.y * s, p.y * c - p.x * s, p.z);
}
"""

INSTANCE_VERTEX = "#version 330\n" + CAMERA + INSTANCE_PLACE + """
in vec3 position, color;
uniform uint chosen;
out vec3 rgb;
void main() {
    gl_Position = project(world(position));
    rgb = number == chosen ? mix(color, vec3(1.0, 0.85, 0.45), 0.6) : color;
}
"""

INSTANCE_FRAGMENT = """#version 330
in vec3 rgb;
out vec4 pixel;
void main() { pixel = vec4(rgb, 1.0); }
"""

INSTANCE_PICK_VERTEX = "#version 330\n" + CAMERA + INSTANCE_PLACE + """
in vec3 position;
uniform uint offset;
flat out uint index;
void main() {
    gl_Position = project(world(position));
    index = number + offset;
}
"""


class MeshRenderer:
    def __init__(self):
        options = {"backend": "egl"} if sys.platform.startswith("linux") else {}
        self.ctx = moderngl.create_standalone_context(**options)
        self.meshes = {}
        self.targets = []
        self.size = None
        self.samples = 0
        self.identities = []
        self.scene = None
        self.libraries = {}
        with self.ctx:
            self.device = self.ctx.info["GL_RENDERER"]
            self.max_texture = int(self.ctx.info.get("GL_MAX_TEXTURE_SIZE", 8192))
            self.max_samples = int(self.ctx.info.get("GL_MAX_SAMPLES", 0))
            self.flat = self.ctx.program(vertex_shader=FLAT_VERTEX, fragment_shader=FLAT_FRAGMENT)
            self.terrain = self.ctx.program(vertex_shader=TERRAIN_VERTEX, fragment_shader=TERRAIN_FRAGMENT)
            self.ground = self.ctx.program(vertex_shader=GROUND_VERTEX, fragment_shader=GROUND_FRAGMENT)
            self.textured = self.ctx.program(vertex_shader=TEXTURED_VERTEX, fragment_shader=TEXTURED_FRAGMENT)
            self.picker = self.ctx.program(vertex_shader=PICK_VERTEX, fragment_shader=PICK_FRAGMENT)
            self.batch = self.ctx.program(vertex_shader=BATCH_VERTEX, fragment_shader=BATCH_FRAGMENT)
            self.batch_picker = self.ctx.program(vertex_shader=BATCH_PICK_VERTEX,
                                                 fragment_shader=BATCH_PICK_FRAGMENT)
            self.map = self.ctx.program(vertex_shader=MAP_VERTEX, fragment_shader=MAP_FRAGMENT)
            self.instanced = self.ctx.program(vertex_shader=INSTANCE_VERTEX, fragment_shader=INSTANCE_FRAGMENT)
            self.instance_picker = self.ctx.program(vertex_shader=INSTANCE_PICK_VERTEX,
                                                    fragment_shader=BATCH_PICK_FRAGMENT)

    def resources(self, mesh):
        key = id(mesh)
        if key in self.meshes:
            return self.meshes[key]
        released = []
        if getattr(mesh, "kind", "flat") == "batch":
            count = len(mesh.owners)
            vertices = np.empty(count * 3, dtype=[("position", "f4", 3), ("shade", "f4"), ("owner", "u4")])
            vertices["position"] = mesh.triangles.reshape(-1, 3)
            vertices["shade"] = np.repeat(mesh.shade, 3)
            vertices["owner"] = np.repeat(mesh.owners, 3)
            buffer = self.ctx.buffer(vertices.tobytes())
            vao = self.ctx.vertex_array(self.batch, [(buffer, "3f 1f 1u", "position", "shade", "owner")])
            pick = self.ctx.vertex_array(self.batch_picker, [(buffer, "3f 4x 1u", "position", "owner")])
            rows = max(1, -(-len(mesh.ids) // STATE_WIDTH))
            state = self.ctx.texture((STATE_WIDTH, rows), 4)
            state.filter = moderngl.NEAREST, moderngl.NEAREST
            entry = {"vao": vao, "pick": pick, "texture": None, "state": state, "version": None,
                     "release": [vao, pick, buffer, state]}
            self.meshes[key] = mesh, entry
            return mesh, entry
        if mesh.kind == "map":
            count = len(mesh.triangles)
            vertices = np.empty(count * 3, dtype=[("position", "f4", 3), ("color", "u1", 4)])
            vertices["position"] = mesh.triangles.reshape(-1, 3)
            vertices["color"] = np.repeat(mesh.rgba, 3, axis=0)
            buffer = self.ctx.buffer(vertices.tobytes())
            vao = self.ctx.vertex_array(self.map, [(buffer, "3f 4f1", "position", "color")])
            entry = {"vao": vao, "pick": None, "texture": None, "release": [vao, buffer]}
            self.meshes[key] = mesh, entry
            return mesh, entry
        if mesh.kind == "instances":
            buffer = self.ctx.buffer(np.ascontiguousarray(mesh.triangles, dtype="f4"))
            places = self.ctx.buffer(reserve=max(1, len(mesh)) * mesh.INSTANCE.itemsize, dynamic=True)
            vao = self.ctx.vertex_array(self.instanced, [
                (buffer, "3f 3f", "position", "color"), (places, "4f 1f 1u /i", "place", "heading", "number")])
            pick = self.ctx.vertex_array(self.instance_picker, [
                (buffer, "3f 12x", "position"), (places, "4f 1f 1u /i", "place", "heading", "number")])
            entry = {"vao": vao, "pick": pick, "texture": None, "places": places, "drawn": 0,
                     "release": [vao, pick, buffer, places]}
            self.meshes[key] = mesh, entry
            return mesh, entry
        if getattr(mesh, "kind", "flat") == "textured":
            buffer = self.ctx.buffer(np.ascontiguousarray(mesh.buffer, dtype="f4"))
            vao = self.ctx.vertex_array(self.textured, [(buffer, "3f 3f 2f", "position", "color", "uv")])
            pick = self.ctx.vertex_array(self.picker, [(buffer, "3f 20x", "position")])
            texture = self.texture(mesh.texture)
            entry = {"vao": vao, "pick": pick, "texture": texture, "release": [vao, pick, buffer, texture]}
            self.meshes[key] = mesh, entry
            return mesh, entry
        if getattr(mesh, "kind", "flat") == "terrain":
            vertex_data = np.ascontiguousarray(np.hstack([mesh.vertices, mesh.normals, mesh.uv]), dtype="f4")
            buffer = self.ctx.buffer(vertex_data)
            indices = self.ctx.buffer(np.ascontiguousarray(mesh.indices, dtype="u4"))
            vao = self.ctx.vertex_array(self.terrain, [(buffer, "3f 3f 2f", "position", "normal", "uv")],
                                        index_buffer=indices, index_element_size=4)
            pick = self.ctx.vertex_array(self.picker, [(buffer, "3f 12x 8x", "position")],
                                         index_buffer=indices, index_element_size=4)
            texture = self.texture(mesh.texture) if mesh.texture is not None else None
            released = [vao, pick, buffer, indices] + ([texture] if texture else [])
            entry = {"vao": vao, "pick": pick, "texture": texture, "release": released}
            if mesh.layers is not None:
                parts = self.ctx.buffer(np.ascontiguousarray(mesh.parts, dtype="f4"))
                ground = self.ctx.vertex_array(self.ground, [(buffer, "3f 3f 2f", "position", "normal", "uv"), (parts, "1f", "part")],
                                               index_buffer=indices, index_element_size=4)
                images = [self.texture(image) for image in (*mesh.layers["masks"], mesh.layers["tint"])]
                entry.update(ground=ground, images=images)
                released += [ground, parts, *images]
        else:
            buffer = self.ctx.buffer(np.ascontiguousarray(mesh.triangles, dtype="f4"))
            vao = self.ctx.simple_vertex_array(self.flat, buffer, "position", "color")
            pick = self.ctx.vertex_array(self.picker, [(buffer, "3f 12x", "position")])
            entry = {"vao": vao, "pick": pick, "texture": None, "release": [vao, pick, buffer]}
        self.meshes[key] = mesh, entry
        return mesh, entry

    def library(self, materials):
        """The ground materials as two texture arrays, uploaded once for all chunks."""
        key = id(materials)
        if key not in self.libraries:
            arrays = []
            for images in (materials.colors, materials.reliefs):
                count, height, width, _ = images.shape
                array = self.ctx.texture_array((width, height, count), 4, np.ascontiguousarray(images).tobytes())
                array.build_mipmaps()
                array.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
                array.repeat_x = array.repeat_y = True
                try:
                    array.anisotropy = 8.0
                except Exception:
                    pass
                arrays.append(array)
            self.libraries[key] = materials, arrays
        return self.libraries[key][1]

    def draw_ground(self, mesh, entry):
        program, layers, materials = self.ground, mesh.layers, mesh.materials
        for unit, array in enumerate(self.library(materials)):
            array.use(unit)
        program["colors"].value, program["reliefs"].value = 0, 1
        masks, tint = entry["images"][:-1], entry["images"][-1]
        for unit, (name, image) in enumerate((("mask0", masks[0]), ("mask1", masks[-1]), ("tint", tint)), 2):
            image.use(unit)
            program[name].value = unit
        keys = layers["keys"][:8]
        numbers = [materials.keys.index(key) for key in keys]
        fill = [0] * (8 - len(keys))
        program["count"].value = len(keys)
        program["layer"].value = numbers + fill
        program["tile_m"].value = [materials.tiles[i] for i in numbers] + [1.0] * len(fill)
        program["natural"].value = [materials.natural[i] for i in numbers] + [False] * len(fill)
        kerb = materials.keys.index("kerb") if "kerb" in materials.keys else -1
        program["kerb"].value = kerb
        program["kerb_tile"].value = materials.tiles[kerb] if kerb >= 0 else 1.0
        entry["ground"].render()

    def texture(self, image):
        if max(image.shape[:2]) > self.max_texture:
            from PIL import Image

            scale = self.max_texture / max(image.shape[:2])
            size = (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale)))
            image = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))
        # Image rows run top to bottom; texture coordinates start at the bottom.
        texture = self.ctx.texture((image.shape[1], image.shape[0]), 4, np.ascontiguousarray(image[::-1]).tobytes())
        texture.build_mipmaps()
        texture.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
        texture.repeat_x = texture.repeat_y = False
        try:
            texture.anisotropy = 8.0
        except Exception:
            pass
        return texture

    def prune(self, meshes):
        active = {id(mesh) for mesh in meshes}
        for key in self.meshes.keys() - active:
            _, entry = self.meshes.pop(key)
            for resource in entry["release"]:
                resource.release()
        used = {id(mesh.materials) for mesh in meshes if getattr(mesh, "materials", None) is not None}
        for key in self.libraries.keys() - used:
            for array in self.libraries.pop(key)[1]:
                array.release()

    def allocate(self, width, height):
        if self.size == (width, height):
            return
        for resource in reversed(self.targets):
            resource.release()
        self.size = width, height
        self.samples = 4 if self.max_samples >= 4 else 0
        while True:
            try:
                color = self.ctx.renderbuffer(self.size, 4, samples=self.samples)
                depth = self.ctx.depth_renderbuffer(self.size, samples=self.samples)
                self.fbo = self.ctx.framebuffer([color], depth)
                break
            except moderngl.Error:
                if not self.samples:
                    raise
                self.samples = 0
        resolved = self.ctx.renderbuffer(self.size, 4)
        self.output = self.ctx.framebuffer([resolved])
        pick_color = self.ctx.renderbuffer(self.size, 4)
        pick_depth = self.ctx.depth_renderbuffer(self.size)
        self.pick_fbo = self.ctx.framebuffer([pick_color], pick_depth)
        self.targets = [color, depth, self.fbo, resolved, self.output, pick_color, pick_depth, self.pick_fbo]

    def set_camera(self, program, camera, width, height):
        forward, right, up = camera.basis()
        for name, value in (("eye", (camera.x, camera.y, camera.z)), ("right_axis", right),
                            ("up_axis", up), ("forward_axis", forward)):
            program[name].value = tuple(float(v) for v in value)
        focal = 1.88 * min(width, height)
        program["projection"].value = focal / width, focal / height
        # Scale the near plane with the view distance to keep depth precision over large terrain.
        program["near"].value = float(min(25.0, max(0.05, camera.distance * 0.002)))

    def update_state(self, mesh, entry, statuses, selected, status_colors, version):
        if version is not None and entry["version"] == version:
            return
        rgba = mesh.state_colors(statuses, selected, status_colors)
        padded = np.zeros((entry["state"].height * STATE_WIDTH, 4), np.uint8)
        padded[:len(rgba)] = rgba
        entry["state"].write(padded.tobytes())
        entry["version"] = version

    def render(self, meshes, camera, width, height, statuses, selected, status_colors, state_version=None, imagery=True):
        with self.ctx:
            self.allocate(width, height)
            self.prune(meshes)
            self.scene = meshes, camera, width, height
            self.fbo.use()
            self.fbo.clear(0.0, 0.0, 0.0, 0.0)
            self.ctx.enable_only(moderngl.DEPTH_TEST)
            for program in (self.flat, self.terrain, self.ground, self.textured, self.batch, self.map, self.instanced):
                self.set_camera(program, camera, width, height)
            # Map features are translucent and drawn last, over everything they do not lie behind.
            for mesh in sorted(meshes, key=lambda mesh: mesh.kind == "map"):
                _, entry = self.resources(mesh)
                if mesh.kind == "map":
                    self.ctx.enable(moderngl.BLEND)
                    self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA,
                                           moderngl.ONE, moderngl.ONE)
                    entry["vao"].render()
                    self.ctx.disable(moderngl.BLEND)
                    continue
                if mesh.kind == "instances":
                    places = mesh.visible(camera, 0.94 * min(width, height))
                    entry["drawn"] = len(places)
                    if len(places):
                        entry["places"].write(places.tobytes())
                        self.instanced["chosen"].value = mesh.selected_number(selected)
                        entry["vao"].render(instances=len(places))
                    continue
                if mesh.kind == "batch":
                    self.update_state(mesh, entry, statuses, selected, status_colors, state_version)
                    entry["state"].use(1)
                    self.batch["state"].value = 1
                    entry["vao"].render()
                    continue
                if getattr(mesh, "kind", "flat") == "terrain":
                    if imagery and "ground" in entry:
                        self.draw_ground(mesh, entry)
                        continue
                    self.terrain["textured"].value = imagery and entry["texture"] is not None
                    self.terrain["height_range"].value = mesh.height_range
                    if entry["texture"]:
                        entry["texture"].use(0)
                        self.terrain["photo"].value = 0
                    entry["vao"].render()
                    continue
                identity = mesh.building_id
                if getattr(mesh, "kind", "flat") == "textured":
                    entry["texture"].use(0)
                    self.textured["photo"].value = 0
                    self.textured["shade_scale"].value = 1.0
                    self.textured["selected"].value = 0.28 if identity in selected else 0.0
                    entry["vao"].render()
                    continue
                color = "#ffffff" if mesh.colors else status_colors[statuses.get(identity, "Pending")]
                self.flat["tint"].value = tuple(channel / 255 for channel in bytes.fromhex(color[1:]))
                self.flat["selected"].value = 0.6 if identity in selected else 0.0
                entry["vao"].render()
            self.ctx.copy_framebuffer(self.output, self.fbo)
            pixels = self.output.read(components=4)
        return QImage(pixels, width, height, width * 4, QImage.Format.Format_RGBA8888).copy()

    def pick(self, x, y):
        """Render building identities for the last frame and read the pixel under the cursor."""
        if not self.scene or not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            return None
        # The projection flips Y, so framebuffer rows already match widget rows.
        meshes, camera, width, height = self.scene
        with self.ctx:
            self.pick_fbo.use()
            self.pick_fbo.clear(0.0, 0.0, 0.0, 0.0)
            self.ctx.enable_only(moderngl.DEPTH_TEST)
            self.set_camera(self.picker, camera, width, height)
            self.set_camera(self.batch_picker, camera, width, height)
            self.set_camera(self.instance_picker, camera, width, height)
            self.identities = [None]
            for mesh in meshes:
                _, entry = self.resources(mesh)
                if mesh.kind == "map":
                    continue
                if mesh.kind == "instances":
                    self.instance_picker["offset"].value = len(self.identities)
                    self.identities.extend(mesh.identities)
                    if entry["drawn"]:
                        entry["pick"].render(instances=entry["drawn"])
                    continue
                if mesh.kind == "batch":
                    self.batch_picker["offset"].value = len(self.identities)
                    self.identities.extend(mesh.ids)
                    entry["pick"].render()
                    continue
                identity = mesh.building_id
                index = len(self.identities) if identity else 0
                if identity:
                    self.identities.append(identity)
                self.picker["id_color"].value = tuple(((index >> bits) & 255) / 255 for bits in (0, 8, 16))
                entry["pick"].render()
            pixel = self.pick_fbo.read(viewport=(x, y, 1, 1), components=3, alignment=1)
        index = int.from_bytes(pixel, "little")
        return self.identities[index] if index < len(self.identities) else None
