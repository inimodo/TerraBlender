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
        with self.ctx:
            self.device = self.ctx.info["GL_RENDERER"]
            self.max_texture = int(self.ctx.info.get("GL_MAX_TEXTURE_SIZE", 8192))
            self.max_samples = int(self.ctx.info.get("GL_MAX_SAMPLES", 0))
            self.flat = self.ctx.program(vertex_shader=FLAT_VERTEX, fragment_shader=FLAT_FRAGMENT)
            self.terrain = self.ctx.program(vertex_shader=TERRAIN_VERTEX, fragment_shader=TERRAIN_FRAGMENT)
            self.textured = self.ctx.program(vertex_shader=TEXTURED_VERTEX, fragment_shader=TEXTURED_FRAGMENT)
            self.picker = self.ctx.program(vertex_shader=PICK_VERTEX, fragment_shader=PICK_FRAGMENT)

    def resources(self, mesh):
        key = id(mesh)
        if key in self.meshes:
            return self.meshes[key]
        released = []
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
        else:
            buffer = self.ctx.buffer(np.ascontiguousarray(mesh.triangles, dtype="f4"))
            vao = self.ctx.simple_vertex_array(self.flat, buffer, "position", "color")
            pick = self.ctx.vertex_array(self.picker, [(buffer, "3f 12x", "position")])
            entry = {"vao": vao, "pick": pick, "texture": None, "release": [vao, pick, buffer]}
        self.meshes[key] = mesh, entry
        return mesh, entry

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

    def render(self, meshes, camera, width, height, statuses, selected, status_colors):
        with self.ctx:
            self.allocate(width, height)
            self.prune(meshes)
            self.scene = meshes, camera, width, height
            self.fbo.use()
            self.fbo.clear(0.0, 0.0, 0.0, 0.0)
            self.ctx.enable_only(moderngl.DEPTH_TEST)
            for program in (self.flat, self.terrain, self.textured):
                self.set_camera(program, camera, width, height)
            for mesh in meshes:
                _, entry = self.resources(mesh)
                if getattr(mesh, "kind", "flat") == "terrain":
                    self.terrain["textured"].value = entry["texture"] is not None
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
            self.identities = [None]
            for mesh in meshes:
                _, entry = self.resources(mesh)
                identity = mesh.building_id
                index = len(self.identities) if identity else 0
                if identity:
                    self.identities.append(identity)
                self.picker["id_color"].value = tuple(((index >> bits) & 255) / 255 for bits in (0, 8, 16))
                entry["pick"].render()
            pixel = self.pick_fbo.read(viewport=(x, y, 1, 1), components=3, alignment=1)
        index = int.from_bytes(pixel, "little")
        return self.identities[index] if index < len(self.identities) else None
