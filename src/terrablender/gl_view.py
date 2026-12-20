"""Retained OpenGL geometry, depth-tested color rendering and building picking."""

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


class MeshRenderer:
    def __init__(self):
        options = {"backend": "egl"} if sys.platform.startswith("linux") else {}
        self.ctx = moderngl.create_standalone_context(**options)
        self.meshes = {}
        self.targets = []
        self.size = None
        self.identities = []
        with self.ctx:
            self.device = self.ctx.info["GL_RENDERER"]
            self.program = self.ctx.program(vertex_shader="""#version 330
                in vec3 position, color;
                uniform vec3 eye, right_axis, up_axis, forward_axis, tint;
                uniform vec2 projection;
                out vec3 rgb;
                void main() {
                    vec3 d = position - eye;
                    float z = dot(d, forward_axis);
                    gl_Position = vec4(projection * vec2(dot(d,right_axis), -dot(d,up_axis)), z-0.2, z);
                    rgb = color * tint;
                }
            """, fragment_shader="""#version 330
                in vec3 rgb;
                uniform vec3 id_color;
                uniform float selected;
                layout(location=0) out vec4 pixel;
                layout(location=1) out vec4 pick;
                void main() {
                    pixel = vec4(mix(rgb, vec3(1.,.85,.45), selected), 1.);
                    pick = vec4(id_color, 1.);
                }
            """)

    def render(self, meshes, camera, width, height, statuses, selected, status_colors):
        with self.ctx:
            if self.size != (width, height):
                for resource in reversed(self.targets):
                    resource.release()
                self.size = width, height
                color, pick = [self.ctx.renderbuffer(self.size, 4) for _ in range(2)]
                depth = self.ctx.depth_renderbuffer(self.size)
                self.fbo = self.ctx.framebuffer([color, pick], depth)
                self.targets = [color, pick, depth, self.fbo]
            self.fbo.use()
            self.fbo.clear()
            self.ctx.enable_only(moderngl.DEPTH_TEST)
            active = {id(mesh) for mesh in meshes}
            for key in self.meshes.keys() - active:
                _, vao, buffer = self.meshes.pop(key)
                vao.release()
                buffer.release()
            forward, right, up = camera.basis()
            uniforms = self.program
            for name, value in (("eye", (camera.x, camera.y, camera.z)), ("right_axis", right),
                                ("up_axis", up), ("forward_axis", forward)):
                uniforms[name].value = tuple(value)
            focal = 1.88 * min(width, height)
            uniforms["projection"].value = focal / width, focal / height
            self.identities = [None]
            for mesh in meshes:
                key = id(mesh)
                if key not in self.meshes:
                    buffer = self.ctx.buffer(mesh.triangles)
                    vao = self.ctx.simple_vertex_array(uniforms, buffer, "position", "color")
                    self.meshes[key] = mesh, vao, buffer
                identity = mesh.building_id
                index = len(self.identities) if identity else 0
                if identity:
                    self.identities.append(identity)
                uniforms["id_color"].value = tuple(((index >> bits) & 255) / 255 for bits in (0, 8, 16))
                color = "#ffffff" if mesh.colors else status_colors[statuses.get(identity, "Pending")]
                uniforms["tint"].value = tuple(channel / 255 for channel in bytes.fromhex(color[1:]))
                uniforms["selected"].value = 0.6 if identity in selected else 0.
                self.meshes[key][1].render()
            pixels = self.fbo.read(components=4)
        return QImage(pixels, width, height, width * 4, QImage.Format.Format_RGBA8888).copy()

    def pick(self, x, y):
        if not self.size or not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            return None
        with self.ctx:
            pixel = self.fbo.read(viewport=(x, y, 1, 1), attachment=1, components=3, alignment=1)
        return self.identities[int.from_bytes(pixel, "little")]
