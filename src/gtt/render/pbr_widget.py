"""OpenGL 3.3 Core Cook-Torrance GGX PBR viewport with vertex displacement and lighting presets."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QImage,
    QMatrix4x4,
    QMouseEvent,
    QPainter,
    QSurfaceFormat,
    QVector3D,
    QWheelEvent,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from gtt.core.io import make_preview_proxy
from gtt.core.models import LightingPreset, MapType, NormalFormat
from gtt.render.meshes import MESH_SUBDIVISIONS, build_mesh

_GL_TRIANGLES = 0x0004
_GL_DEPTH_TEST = 0x0B71
_GL_FLOAT = 0x1406
_GL_COLOR_BUFFER_BIT = 0x4000
_GL_DEPTH_BUFFER_BIT = 0x0100

_VERT_SHADER = """#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;
layout(location = 3) in vec3 aTangent;
layout(location = 4) in vec3 aDispNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMat;
uniform float uUvScale;
uniform sampler2D uHeightMap;
uniform int uHasHeight;
uniform float uDisplacementScale;

out vec3 vWorldPos;
out vec2 vTexCoord;
out mat3 vTBN;

void main() {
    vec2 uv = aTexCoord * uUvScale;
    vec3 displacedPos = aPos;
    if (uHasHeight == 1 && uDisplacementScale > 0.0001) {
        float h = textureLod(uHeightMap, uv, 0.0).r;
        displacedPos += aDispNormal * ((h - 0.5) * uDisplacementScale);
    }

    vec4 worldPos = uModel * vec4(displacedPos, 1.0);
    vWorldPos = worldPos.xyz;
    vTexCoord = uv;

    vec3 N = normalize(uNormalMat * aNormal);
    vec3 T = normalize(uNormalMat * aTangent);
    T = normalize(T - dot(T, N) * N);
    vec3 B = cross(N, T);
    vTBN = mat3(T, B, N);

    gl_Position = uProj * uView * worldPos;
}
"""

_FRAG_SHADER = """#version 330 core
in vec3 vWorldPos;
in vec2 vTexCoord;
in mat3 vTBN;

out vec4 FragColor;

uniform sampler2D uAlbedoMap;
uniform sampler2D uNormalMap;
uniform sampler2D uRoughnessMap;
uniform sampler2D uMetallicMap;
uniform sampler2D uAoMap;
uniform sampler2D uEmissionMap;
uniform sampler2D uHeightMap;
uniform sampler2D uOpacityMap;

uniform int uHasNormal;
uniform int uHasHeight;
uniform int uHasOpacity;
uniform int uFlipGreen;
uniform float uNormalStrength;
uniform float uDisplacementScale;

uniform vec3 uCameraPos;
uniform vec3 uLightDir;
uniform float uEnvIntensity;
uniform int uLightPreset;

const float PI = 3.14159265359;

vec3 srgbToLinear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 linearToSrgb(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
}

vec3 acesToneMap(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           geometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 evalDirectLight(vec3 N, vec3 V, vec3 L, vec3 lightColor, vec3 albedo, float metallic, float roughness, vec3 F0) {
    vec3 H = normalize(V + L);
    float NDF = distributionGGX(N, H, roughness);
    float G = geometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 numerator = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    vec3 specular = numerator / denominator;

    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);
    float NdotL = max(dot(N, L), 0.0);
    return (kD * albedo / PI + specular) * lightColor * NdotL;
}

vec3 sampleProceduralEnv(vec3 dir, float roughness) {
    float t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ground = vec3(0.08, 0.08, 0.10);
    vec3 horizon = vec3(0.32, 0.36, 0.44);
    vec3 zenith = vec3(0.55, 0.72, 0.95);
    vec3 sunCol = vec3(1.0, 0.96, 0.90);

    if (uLightPreset == 1) {
        ground = vec3(0.16, 0.14, 0.11);
        horizon = vec3(0.55, 0.68, 0.85);
        zenith = vec3(0.32, 0.62, 1.05);
        sunCol = vec3(1.15, 1.04, 0.86);
    } else if (uLightPreset == 2) {
        ground = vec3(0.03, 0.03, 0.04);
        horizon = vec3(0.11, 0.14, 0.22);
        zenith = vec3(0.16, 0.24, 0.42);
        sunCol = vec3(0.85, 0.92, 1.15);
    }

    vec3 sky = mix(ground, mix(horizon, zenith, smoothstep(0.45, 0.95, t)), smoothstep(0.25, 0.65, t));
    float sunDot = max(dot(normalize(dir), normalize(uLightDir)), 0.0);
    float sunPow = mix(96.0, 4.0, roughness);
    vec3 sunSpec = sunCol * pow(sunDot, sunPow) * mix(1.4, 0.25, roughness);
    return sky + sunSpec;
}

void main() {
    if (uHasOpacity == 1) {
        float opa = texture(uOpacityMap, vTexCoord).r;
        if (opa < 0.5) {
            discard;
        }
    }

    vec3 albedo = srgbToLinear(texture(uAlbedoMap, vTexCoord).rgb);
    float roughness = clamp(texture(uRoughnessMap, vTexCoord).r, 0.04, 1.0);
    float metallic = clamp(texture(uMetallicMap, vTexCoord).r, 0.0, 1.0);
    float ao = clamp(texture(uAoMap, vTexCoord).r, 0.0, 1.0);
    vec3 emission = srgbToLinear(texture(uEmissionMap, vTexCoord).rgb);

    vec3 N = normalize(vTBN[2]);
    if (uHasNormal == 1) {
        vec3 nSample = texture(uNormalMap, vTexCoord).xyz * 2.0 - 1.0;
        if (uFlipGreen == 1) {
            nSample.y = -nSample.y;
        }
        nSample.xy *= uNormalStrength;
        N = normalize(vTBN * normalize(nSample));
    } else if (uHasHeight == 1 && uDisplacementScale > 0.0001) {
        vec2 texel = 1.0 / max(vec2(textureSize(uHeightMap, 0)), vec2(1.0));
        float hL = texture(uHeightMap, vTexCoord - vec2(texel.x, 0.0)).r;
        float hR = texture(uHeightMap, vTexCoord + vec2(texel.x, 0.0)).r;
        float hD = texture(uHeightMap, vTexCoord - vec2(0.0, texel.y)).r;
        float hU = texture(uHeightMap, vTexCoord + vec2(0.0, texel.y)).r;
        float bumpGain = clamp(uDisplacementScale * 18.0, 0.4, 3.0);
        vec3 hNorm = normalize(vec3((hL - hR) * bumpGain, (hD - hU) * bumpGain, 1.0));
        N = normalize(vTBN * hNorm);
    }

    vec3 V = normalize(uCameraPos - vWorldPos);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    vec3 keyL = normalize(uLightDir);
    vec3 rimL = normalize(vec3(-uLightDir.x, 0.55, -uLightDir.z));

    vec3 keyColor = vec3(2.8, 2.7, 2.55);
    vec3 rimColor = vec3(0.75, 0.90, 1.25);
    if (uLightPreset == 1) {
        keyColor = vec3(3.4, 3.05, 2.55);
        rimColor = vec3(0.65, 0.85, 1.35);
    } else if (uLightPreset == 2) {
        keyColor = vec3(1.9, 2.05, 2.45);
        rimColor = vec3(1.65, 1.85, 2.4);
    }

    vec3 Lo = vec3(0.0);
    Lo += evalDirectLight(N, V, keyL, keyColor, albedo, metallic, roughness, F0);
    Lo += evalDirectLight(N, V, rimL, rimColor, albedo, metallic, roughness, F0);

    vec3 R = reflect(-V, N);
    vec3 F = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    vec3 irradiance = sampleProceduralEnv(N, 0.9);
    vec3 prefiltered = sampleProceduralEnv(R, roughness);
    vec3 ambient = (kD * albedo * irradiance + F * prefiltered) * ao * uEnvIntensity;

    vec3 color = ambient + Lo + emission;
    color = acesToneMap(color);
    color = linearToSrgb(color);
    FragColor = vec4(color, 1.0);
}
"""


def _array_to_qimage(arr: np.ndarray) -> QImage:
    clipped = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    h, w, c = clipped.shape
    if c == 3:
        alpha = np.full((h, w, 1), 255, dtype=np.uint8)
        rgba = np.ascontiguousarray(np.concatenate([clipped, alpha], axis=2))
    else:
        rgba = np.ascontiguousarray(clipped[:, :, :4])
    return QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


class PbrGLViewport(QOpenGLWidget):
    """Full-bleed OpenGL 3.3 Core PBR renderer with height displacement and lighting presets."""

    _DEFAULTS: dict[MapType, tuple[int, int, int]] = {
        MapType.ALBEDO: (140, 140, 140),
        MapType.NORMAL: (128, 128, 255),
        MapType.ROUGHNESS: (128, 128, 128),
        MapType.METALLIC: (0, 0, 0),
        MapType.AO: (255, 255, 255),
        MapType.EMISSION: (0, 0, 0),
        MapType.HEIGHT: (128, 128, 128),
        MapType.OPACITY: (255, 255, 255),
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)

        self._gl_ready = False
        self._gl_error = ""
        self._program: Optional[QOpenGLShaderProgram] = None
        self._uniforms: dict[str, int] = {}
        self._vao: Optional[QOpenGLVertexArrayObject] = None
        self._vbo: Optional[QOpenGLBuffer] = None
        self._textures: dict[MapType, QOpenGLTexture] = {}
        self._pending_maps: dict[MapType, Optional[np.ndarray]] = {}
        self._has_normal = False
        self._has_height = False
        self._has_opacity = False
        self._normal_format = NormalFormat.DIRECTX

        self._shape = "Sphere"
        self._subdivision: int = 1
        self._mesh_data = build_mesh(self._shape, self._subdivision)
        self._vertex_count = len(self._mesh_data)

        self._yaw = 35.0
        self._pitch = 20.0
        self._distance = 3.1
        self._pan_target = QVector3D(0.0, 0.0, 0.0)
        self._light_azimuth = 45.0
        self._env_intensity = 0.85
        self._displacement_scale = 0.08
        self._displacement_enabled = True
        self._uv_scale = 1.0
        self._light_preset = LightingPreset.STUDIO_SOFTBOX
        self._last_pos = None
        self._drag_button: Optional[Qt.MouseButton] = None
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setToolTip("Left-Drag: Orbit • Right-Drag: Pan • Shift+Drag: Light • Wheel: Zoom • F: Reset")

        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(16)
        self._spin_timer.timeout.connect(self._on_turntable_tick)

    def set_turntable(self, enabled: bool) -> None:
        if enabled:
            if not self._spin_timer.isActive():
                self._spin_timer.start()
        else:
            self._spin_timer.stop()

    def _on_turntable_tick(self) -> None:
        if self._last_pos is None:
            self._yaw = (self._yaw + 0.45) % 360.0
            self.update()

    @property
    def vertex_count(self) -> int:
        return self._vertex_count

    @property
    def subdivision(self) -> int:
        return self._subdivision

    def _rebuild_mesh(self) -> None:
        self._mesh_data = build_mesh(self._shape, self._subdivision)
        self._vertex_count = len(self._mesh_data)
        if self._gl_ready:
            self.makeCurrent()
            self._upload_mesh()
            self.doneCurrent()
        self.update()

    def set_shape(self, shape: str) -> None:
        if shape == self._shape:
            return
        self._shape = shape
        self._rebuild_mesh()

    def set_subdivision(self, level: int) -> None:
        clamped = max(MESH_SUBDIVISIONS[0], min(MESH_SUBDIVISIONS[-1], int(level)))
        if clamped == self._subdivision:
            return
        self._subdivision = clamped
        self._rebuild_mesh()

    def set_uv_scale(self, scale: float) -> None:
        self._uv_scale = scale
        self.update()

    def set_displacement_scale(self, scale: float) -> None:
        self._displacement_scale = scale
        self.update()

    def set_displacement_enabled(self, enabled: bool) -> None:
        self._displacement_enabled = bool(enabled)
        self.update()

    def set_light_azimuth(self, deg: float) -> None:
        self._light_azimuth = deg
        self.update()

    def set_lighting_preset(self, preset: LightingPreset) -> None:
        self._light_preset = preset
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 35.0
        self._pitch = 20.0
        self._distance = 3.1
        self._pan_target = QVector3D(0.0, 0.0, 0.0)
        self.update()

    def update_material(self, maps: dict[MapType, Optional[np.ndarray]], normal_format: NormalFormat) -> None:
        self.set_material_maps(maps, normal_format)

    def set_material_maps(self, maps: dict[MapType, Optional[np.ndarray]], normal_format: NormalFormat) -> None:
        self._pending_maps = dict(maps)
        self._has_normal = maps.get(MapType.NORMAL) is not None
        self._has_height = maps.get(MapType.HEIGHT) is not None
        self._has_opacity = maps.get(MapType.OPACITY) is not None
        self._normal_format = normal_format
        if self._gl_ready:
            self.makeCurrent()
            self._upload_pending_textures()
            self.doneCurrent()
        self.update()

    def initializeGL(self) -> None:
        ctx = self.context()
        if ctx is None or not ctx.isValid():
            self._gl_ready = False
            self._gl_error = "OpenGL context unavailable."
            return
        try:
            f = ctx.functions()
            f.initializeOpenGLFunctions()
            f.glEnable(_GL_DEPTH_TEST)

            prog = QOpenGLShaderProgram(self)
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERT_SHADER):
                raise RuntimeError(prog.log())
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FRAG_SHADER):
                raise RuntimeError(prog.log())
            if not prog.link():
                raise RuntimeError(prog.log())
            self._program = prog

            uniform_names = (
                "uModel",
                "uView",
                "uProj",
                "uNormalMat",
                "uUvScale",
                "uDisplacementScale",
                "uHasHeight",
                "uCameraPos",
                "uLightDir",
                "uEnvIntensity",
                "uLightPreset",
                "uHasNormal",
                "uHasOpacity",
                "uFlipGreen",
                "uNormalStrength",
                "uAlbedoMap",
                "uNormalMap",
                "uRoughnessMap",
                "uMetallicMap",
                "uAoMap",
                "uEmissionMap",
                "uHeightMap",
                "uOpacityMap",
            )
            self._uniforms = {name: prog.uniformLocation(name) for name in uniform_names}

            self._vao = QOpenGLVertexArrayObject(self)
            self._vao.create()
            self._vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self._vbo.create()

            self._upload_mesh()
            self._upload_pending_textures()
            self._gl_ready = True
        except Exception as exc:
            self._gl_ready = False
            self._gl_error = f"3D Preview unavailable: {exc}"

    def _upload_mesh(self) -> None:
        if self._vao is None or self._vbo is None or self._program is None:
            return
        self._vao.bind()
        self._vbo.bind()
        raw = self._mesh_data.tobytes()
        self._vbo.allocate(raw, len(raw))

        stride = 14 * 4
        self._program.bind()
        self._program.enableAttributeArray(0)
        self._program.setAttributeBuffer(0, _GL_FLOAT, 0, 3, stride)
        self._program.enableAttributeArray(1)
        self._program.setAttributeBuffer(1, _GL_FLOAT, 3 * 4, 3, stride)
        self._program.enableAttributeArray(2)
        self._program.setAttributeBuffer(2, _GL_FLOAT, 6 * 4, 2, stride)
        self._program.enableAttributeArray(3)
        self._program.setAttributeBuffer(3, _GL_FLOAT, 8 * 4, 3, stride)
        self._program.enableAttributeArray(4)
        self._program.setAttributeBuffer(4, _GL_FLOAT, 11 * 4, 3, stride)
        self._program.release()
        self._vbo.release()
        self._vao.release()

    def _create_texture_from_qimage(self, qimg: QImage) -> QOpenGLTexture:
        tex = QOpenGLTexture(qimg.mirrored(False, True))
        tex.setWrapMode(QOpenGLTexture.WrapMode.Repeat)
        tex.setMinMagFilters(
            QOpenGLTexture.Filter.LinearMipMapLinear,
            QOpenGLTexture.Filter.Linear,
        )
        return tex

    def _upload_pending_textures(self) -> None:
        for mt, rgb_default in self._DEFAULTS.items():
            old = self._textures.pop(mt, None)
            if old is not None and old.isCreated():
                old.destroy()
            arr = self._pending_maps.get(mt)
            if arr is not None:
                proxy = make_preview_proxy(arr, max_dim=1024, map_type=mt)
                qimg = _array_to_qimage(proxy)
            else:
                qimg = QImage(1, 1, QImage.Format.Format_RGBA8888)
                qimg.setPixelColor(0, 0, QColor(*rgb_default, 255))
            self._textures[mt] = self._create_texture_from_qimage(qimg)

    def resizeGL(self, w: int, h: int) -> None:
        if not self._gl_ready or self.context() is None:
            return
        dpr = self.devicePixelRatioF()
        self.context().functions().glViewport(0, 0, max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))

    def paintGL(self) -> None:
        if not self._gl_ready or self._program is None or self._vao is None:
            painter = QPainter(self)
            painter.fillRect(self.rect(), Qt.GlobalColor.black)
            painter.setPen(Qt.GlobalColor.lightGray)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._gl_error or "3D OpenGL preview unavailable in this environment.",
            )
            painter.end()
            return

        f = self.context().functions()
        if self._light_preset == LightingPreset.OUTDOOR_SUN:
            f.glClearColor(0.14, 0.14, 0.14, 1.0)
        elif self._light_preset == LightingPreset.DARK_RIM:
            f.glClearColor(0.05, 0.05, 0.05, 1.0)
        else:
            f.glClearColor(0.09, 0.09, 0.09, 1.0)
        f.glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)

        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        cam_x = self._distance * math.cos(pitch_r) * math.sin(yaw_r)
        cam_y = self._distance * math.sin(pitch_r)
        cam_z = self._distance * math.cos(pitch_r) * math.cos(yaw_r)
        cam_pos = self._pan_target + QVector3D(cam_x, cam_y, cam_z)

        model = QMatrix4x4()
        view = QMatrix4x4()
        view.lookAt(cam_pos, self._pan_target, QVector3D(0.0, 1.0, 0.0))

        proj = QMatrix4x4()
        aspect = max(1, self.width()) / float(max(1, self.height()))
        proj.perspective(42.0, aspect, 0.1, 50.0)

        az = math.radians(self._light_azimuth)
        light_dir = QVector3D(math.cos(az), 0.75, math.sin(az)).normalized()

        self._program.bind()
        u = self._uniforms
        self._program.setUniformValue(u["uModel"], model)
        self._program.setUniformValue(u["uView"], view)
        self._program.setUniformValue(u["uProj"], proj)
        self._program.setUniformValue(u["uNormalMat"], model.normalMatrix())
        self._program.setUniformValue1f(u["uUvScale"], float(self._uv_scale))
        self._program.setUniformValue1f(u["uDisplacementScale"], float(self._displacement_scale))
        self._program.setUniformValue1i(u["uHasHeight"], 1 if (self._has_height and self._displacement_enabled) else 0)
        self._program.setUniformValue(u["uCameraPos"], cam_pos)
        self._program.setUniformValue(u["uLightDir"], light_dir)
        self._program.setUniformValue1f(u["uEnvIntensity"], float(self._env_intensity))
        self._program.setUniformValue1i(u["uLightPreset"], self._light_preset.shader_index)
        self._program.setUniformValue1i(u["uHasNormal"], 1 if self._has_normal else 0)
        self._program.setUniformValue1i(u["uHasOpacity"], 1 if self._has_opacity else 0)
        self._program.setUniformValue1i(u["uFlipGreen"], 1 if self._normal_format == NormalFormat.DIRECTX else 0)
        self._program.setUniformValue1f(u["uNormalStrength"], 1.0)

        unit_order = (
            (MapType.ALBEDO, "uAlbedoMap"),
            (MapType.NORMAL, "uNormalMap"),
            (MapType.ROUGHNESS, "uRoughnessMap"),
            (MapType.METALLIC, "uMetallicMap"),
            (MapType.AO, "uAoMap"),
            (MapType.EMISSION, "uEmissionMap"),
            (MapType.HEIGHT, "uHeightMap"),
            (MapType.OPACITY, "uOpacityMap"),
        )
        for unit, (mt, uniform_name) in enumerate(unit_order):
            tex = self._textures.get(mt)
            if tex is not None:
                tex.bind(unit)
            self._program.setUniformValue1i(u[uniform_name], unit)

        self._vao.bind()
        f.glDrawArrays(_GL_TRIANGLES, 0, self._vertex_count)
        self._vao.release()

        self._program.release()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
            Qt.MouseButton.MiddleButton,
        ):
            self._last_pos = event.position()
            self._drag_button = event.button()
            if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is not None:
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            if self._drag_button == Qt.MouseButton.LeftButton and (event.buttons() & Qt.MouseButton.LeftButton):
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self._light_azimuth = (self._light_azimuth + delta.x() * 0.6) % 360.0
                else:
                    self._yaw = (self._yaw + delta.x() * 0.5) % 360.0
                    self._pitch = max(-85.0, min(85.0, self._pitch + delta.y() * 0.5))
                self.update()
                event.accept()
            elif self._drag_button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) and (
                event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton)
            ):
                yaw_r = math.radians(self._yaw)
                pitch_r = math.radians(self._pitch)
                fwd = QVector3D(
                    -math.cos(pitch_r) * math.sin(yaw_r),
                    -math.sin(pitch_r),
                    -math.cos(pitch_r) * math.cos(yaw_r),
                ).normalized()
                right = QVector3D.crossProduct(fwd, QVector3D(0.0, 1.0, 0.0)).normalized()
                cam_up = QVector3D.crossProduct(right, fwd).normalized()
                world_per_px = (2.0 * self._distance * math.tan(math.radians(21.0))) / max(1, self.height())
                pan_delta = (-right * delta.x() + cam_up * delta.y()) * world_per_px
                nxt = self._pan_target + pan_delta
                self._pan_target = QVector3D(
                    max(-6.0, min(6.0, nxt.x())),
                    max(-6.0, min(6.0, nxt.y())),
                    max(-6.0, min(6.0, nxt.z())),
                )
                self.update()
                event.accept()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_pos = None
        self._drag_button = None
        self.unsetCursor()
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        step = -0.25 if event.angleDelta().y() > 0 else 0.25
        self._distance = max(1.5, min(6.0, self._distance + step))
        self.update()

    def cleanup(self) -> None:
        self._spin_timer.stop()
        if not self._gl_ready:
            return
        self.makeCurrent()
        for tex in self._textures.values():
            if tex.isCreated():
                tex.destroy()
        self._textures.clear()
        if self._vbo is not None and self._vbo.isCreated():
            self._vbo.destroy()
        if self._vao is not None and self._vao.isCreated():
            self._vao.destroy()
        self.doneCurrent()
        self._gl_ready = False
