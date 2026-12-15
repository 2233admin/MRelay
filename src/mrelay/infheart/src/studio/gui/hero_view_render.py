"""大师运镜 with several heroes: each hero panel's own camera and its offscreen picture of the scene.

``PanelCamera`` frames a lane's subject for one panel (its own aspect and projection) and orbits it slowly;
``PanelTarget`` renders the scene from that camera into a ``GPUOffScreen`` the ImGui overlay draws as a texture.
The picture comes from a private 3D view (``preview_view.borrow_view``) in Solid shading, so the user's own view,
its render engine and its settings stay untouched. Rendering runs on the Studio's modal TIMER only: on Blender 5.2+
a ``draw_view3d`` nested in the POST_PIXEL draw deadlocks the next native frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, radians, tan
from typing import TYPE_CHECKING

import gpu
from mathutils import Matrix, Quaternion, Vector

from . import preview_video_still
from .camera_director import STYLES, _grow, subject_points, view_rotation, yaw_pitch
from .preview_view import Setting, borrow_view
from .scene_focus import _host_context, _view
from .scene_focus_geometry import fit_points
from .texture import TexturePool

if TYPE_CHECKING:
    from bpy.types import Context, SpaceView3D

    from ..agent.visibility.director import Subject

# Vertical field of view of a panel camera.
FOV = radians(38.)
# Degrees per second each lane kind orbits its subject (slow, like the single camera's wait and observe shots).
ORBIT = {"think": 2., "observe": 5., "act": 3., "shot": 0., "wait": 4.}
# How fast a panel camera catches up with a new framing (per second).
FOLLOW = 3.5
# Panels start turned this far from the main view's heading, so neighbours do not look alike (degrees).
OFFSETS = (0., 32., -32., 64., -64., 96.)
PITCH_RANGE = (radians(14.), radians(38.))


@dataclass(frozen=True)
class MainView:
    """What the main 3D view shows now: where panels with nothing to frame look, and its clip range."""

    rotation: tuple
    location: tuple
    distance: float
    clip_start: float
    clip_end: float


def read_main_view(context: Context) -> MainView:
    view = _view(context)
    space = context.space_data
    return MainView(tuple(view.view_rotation), tuple(view.view_location), float(view.view_distance),
                    float(space.clip_start), float(space.clip_end))


def perspective(aspect: float, near: float, far: float) -> Matrix:
    fy = 1. / tan(FOV * .5)
    fx = fy / max(1e-6, aspect)
    return Matrix(((fx, 0., 0., 0.), (0., fy, 0., 0.),
                   (0., 0., -(far + near) / (far - near), -2. * far * near / (far - near)), (0., 0., -1., 0.)))


class PanelCamera:
    """One panel's camera: frames its lane's subject from a heading of its own and turns slowly around it."""

    def __init__(self, order: int) -> None:
        self.offset = radians(OFFSETS[order % len(OFFSETS)])
        self.yaw = 0.
        self.pitch = 0.
        self.location: tuple = (0., 0., 0.)
        self.distance = 10.
        self.ready = False
        self.view_matrix = Matrix.Identity(4)
        self.projection = Matrix.Identity(4)

    @property
    def matrix(self) -> Matrix:
        return self.projection @ self.view_matrix

    def step(self, subject: Subject, kind: str, size: tuple[int, int], main: MainView, dt: float, *,
             reduced: bool) -> None:
        width, height = size
        if not self.ready:
            yaw, pitch = yaw_pitch(main.rotation)
            self.yaw = yaw + self.offset
            self.pitch = max(PITCH_RANGE[0], min(PITCH_RANGE[1], pitch))
        elif not reduced:
            self.yaw += radians(ORBIT.get(kind, 2.)) * dt
        rotation = view_rotation(self.yaw, self.pitch)
        fy = 1. / tan(FOV * .5)
        fx = fy * height / max(1, width)
        style = STYLES.get(kind, STYLES["think"])
        location, distance = main.location, main.distance
        points = _grow(subject_points(subject), style.grow) if not subject.empty else []
        if points:
            try:
                fit = fit_points(points, rotation, "PERSP", (width, height), (0., 0., width, height), (fx, fy),
                                 margin=max(.24, style.margin), minimum_distance=.4, near=main.clip_start)
                if isfinite(fit.distance) and fit.distance > 0 and all(isfinite(v) for v in fit.location):
                    location, distance = fit.location, min(fit.distance, main.clip_end * .45)
            except ValueError:
                pass
        if not self.ready or reduced:
            self.location, self.distance = tuple(location), distance
        else:
            k = 1. - exp(-max(0., dt) * FOLLOW)
            self.location = tuple(a + (b - a) * k for a, b in zip(self.location, location))
            self.distance += (distance - self.distance) * k
        self.ready = True
        eye = (Matrix.Translation(Vector(self.location)) @ Quaternion(rotation).to_matrix().to_4x4()
               @ Matrix.Translation((0., 0., self.distance)))
        self.view_matrix = eye.inverted()
        self.projection = perspective(width / max(1, height), max(1e-4, main.clip_start), max(main.clip_end, 1.))

    def project(self, point: tuple, size: tuple[float, float]) -> tuple[float, float] | None:
        """A world point in the panel's picture, top-left origin; None behind the camera."""
        clip = self.matrix @ Vector((point[0], point[1], point[2], 1.))
        if clip.w <= 1e-6:
            return None
        return (clip.x / clip.w * .5 + .5) * size[0], (.5 - clip.y / clip.w * .5) * size[1]


def panel_look(main: SpaceView3D | None) -> list[Setting]:
    """Solid shading for the panels: the main view's solid colours when it shows Solid, textures otherwise."""
    light, color_type, background, color = "STUDIO", "TEXTURE", "THEME", (.05, .05, .06)
    if main is not None and main.shading.type == "SOLID":
        shading = main.shading
        light, color_type = str(shading.light), str(shading.color_type)
        background, color = str(shading.background_type), tuple(shading.background_color)
    look: list[Setting] = [("shading", "type", "SOLID"), ("shading", "light", light),
                           ("shading", "color_type", color_type), ("shading", "show_shadows", False),
                           ("shading", "show_cavity", False), ("shading", "show_object_outline", False),
                           ("shading", "show_xray", False), ("shading", "show_backface_culling", False),
                           ("shading", "background_type", background)]
    if background == "VIEWPORT":
        look.append(("shading", "background_color", color))
    return look + [("shading", "use_dof", False), ("shading", "use_compositor", "DISABLED"),
                   ("overlay", "show_overlays", False), ("space", "show_gizmo", False),
                   ("space", "show_object_viewport_mesh", True)]


class PanelTarget:
    """A panel's offscreen picture and the ImGui texture id it is drawn with."""

    def __init__(self) -> None:
        self.offscreen: gpu.types.GPUOffScreen | None = None
        self.texture_id = 0
        self.frames = 0

    @property
    def size(self) -> tuple[int, int]:
        target = self.offscreen
        return (target.width, target.height) if target is not None else (0, 0)

    def render(self, context: Context, size: tuple[int, int], camera: PanelCamera, look: list[Setting]) -> None:
        """Draw the scene from ``camera``; the modal TIMER only (never inside a draw callback)."""
        width, height = size
        replacement = self.offscreen is None or self.size != (width, height)
        target = gpu.types.GPUOffScreen(width, height) if replacement else self.offscreen
        try:
            # Each offscreen draw frees the video textures of the scene; hold them still while panels show.
            preview_video_still.hold()
            with _host_context(context) as host, borrow_view(look) as (space, region):
                target.draw_view3d(host.scene, host.view_layer, space, region, camera.view_matrix, camera.projection,
                                   do_color_management=True, draw_background=True)
        except Exception:
            if replacement:
                target.free()
            raise
        if replacement:
            self.free()
            self.offscreen = target
            texture = target.texture_color
            self.texture_id = id(texture)
            TexturePool.TEXTURE_ID_MAP[self.texture_id] = texture
        self.frames += 1

    def free(self) -> None:
        if self.texture_id:
            TexturePool.TEXTURE_ID_MAP.pop(self.texture_id, None)
            self.texture_id = 0
        if self.offscreen is not None:
            try:
                self.offscreen.free()
            except (ReferenceError, RuntimeError):
                pass
            self.offscreen = None


def keep_video_stills() -> None:
    """Panels are on screen this frame: keep the video stills a little longer."""
    preview_video_still.keep()


__all__ = ["MainView", "PanelCamera", "PanelTarget", "keep_video_stills", "panel_look", "perspective",
           "read_main_view"]
