"""Blender helpers shared by the Phase 1 scripts: model loading, render setup, cameras."""

from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

from geometry import DCM_B_BLENDER, FloatArray, box_centre, camera_basis, in_box

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "cloudsat.glb"
KEYPOINTS_PATH = ROOT / "model" / "keypoints_B.json"
VIEWS_DIR = ROOT / "results" / "model_views"
SCENE_PATH = ROOT / "results" / "cloudsat_keypoints.blend"

# Bus shell limits in Blender coordinates. They exclude the wings, feed boom, horns and
# reflector shroud, and a small part at y = 0 that reaches x = -0.797, since all of these
# belong to the BUS object or overlap it.
BUS_LIMITS = {"x": (-0.79, 0.79), "y": (-0.81, 0.81), "z": (-0.60, 1.21)}

IMAGE_SIZE = 1600
ORTHO_SCALE_M = 6.4
CAMERA_DISTANCE_M = 10.0


def load_model() -> list[bpy.types.Object]:
    """Reset Blender and import the GLB; return the scene's mesh objects."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(MODEL_PATH))
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def world_vertices(obj: bpy.types.Object) -> FloatArray:
    """Return an object's vertices in Blender world coordinates, shape (n, 3)."""
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def bus_origin(bus_vertices: FloatArray) -> FloatArray:
    """Return the B frame origin: the centre of the bus shell's bounding box."""
    return box_centre(bus_vertices[in_box(bus_vertices, BUS_LIMITS)])


def setup_render() -> tuple[bpy.types.Scene, bpy.types.Object]:
    """Configure a CPU Cycles scene with a transparent film and an orthographic camera."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 64
    scene.cycles.seed = 0
    scene.render.resolution_x = scene.render.resolution_y = IMAGE_SIZE
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"

    world = bpy.data.worlds.new("uniform")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.2
    scene.world = world

    camera = bpy.data.cameras.new("view")
    camera.type = "ORTHO"
    camera.ortho_scale = ORTHO_SCALE_M
    camera.clip_end = 2.0 * CAMERA_DISTANCE_M
    camera_object = bpy.data.objects.new("view", camera)
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object
    return scene, camera_object


def place_camera(camera_object: bpy.types.Object, view: str, origin: FloatArray) -> None:
    """Point the camera at the B origin along a view, with an explicit basis."""
    right, up, back = (axis @ DCM_B_BLENDER for axis in camera_basis(view))
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2] = right, up, back
    matrix[:3, 3] = origin + CAMERA_DISTANCE_M * back
    camera_object.matrix_world = Matrix(matrix.tolist())
    bpy.context.view_layer.update()


def view_filename(view: str) -> str:
    """Return the image filename of a view, e.g. view_plusX.png."""
    return f"view_{'plus' if view[0] == '+' else 'minus'}{view[1]}.png"
