"""Save a .blend of the model with the keypoints and B frame, for checking in the Blender GUI.

Keypoints are small always-on-top spheres, named in the viewport. Textures are packed, so
the file opens without the glTF importer or numpy.

Run from the project root, then open the result. Under WSLg, Blender's Wayland backend
crashes, so the bad socket name makes it fall back to X11:
    .venv/bin/python blender/build_scene.py
    WAYLAND_DISPLAY=no-such-socket blender results/cloudsat_keypoints.blend
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from mathutils import Matrix, Vector

from geometry import DCM_B_BLENDER, FloatArray, from_b
from scene import KEYPOINTS_PATH, SCENE_PATH, bus_origin, load_model, world_vertices

MARKER_RADIUS_M = 0.035
AXIS_DISPLAY_SIZE_M = 1.0
VIEW_DIRECTION_BLENDER = (1.0, -1.0, -0.6)
VIEW_DISTANCE_M = 11.0


def marker_material() -> bpy.types.Material:
    """Return a bright, unlit-looking material for the keypoint spheres."""
    material = bpy.data.materials.new("keypoint")
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.75, 0.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 4.0
    material.diffuse_color = (1.0, 0.75, 0.0, 1.0)
    return material


def add_keypoints(keypoints: list[dict], points_blender: FloatArray) -> None:
    """Add one named, always-on-top sphere per keypoint in a 'keypoints' collection."""
    collection = bpy.data.collections.new("keypoints")
    bpy.context.scene.collection.children.link(collection)
    material = marker_material()
    for keypoint, position in zip(keypoints, points_blender):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=MARKER_RADIUS_M, location=tuple(position))
        sphere = bpy.context.object
        sphere.name = f"{keypoint['id']:02d} {keypoint['name']}"
        sphere.data.materials.append(material)
        sphere.show_name = True
        sphere.show_in_front = True
        for owner in list(sphere.users_collection):
            owner.objects.unlink(sphere)
        collection.objects.link(sphere)


def add_b_frame(origin: FloatArray) -> None:
    """Add an arrow empty that shows the B frame's origin and axes."""
    frame = bpy.data.objects.new("B frame", None)
    frame.empty_display_type = "ARROWS"
    frame.empty_display_size = AXIS_DISPLAY_SIZE_M
    frame.show_name = True
    frame.show_in_front = True
    matrix = np.eye(4)
    matrix[:3, :3] = DCM_B_BLENDER.T
    matrix[:3, 3] = origin
    frame.matrix_world = Matrix(matrix.tolist())
    bpy.context.scene.collection.objects.link(frame)


def frame_viewports(origin: FloatArray) -> None:
    """Point every 3D viewport at the model, textured in solid mode.

    Material preview hangs the viewport under WSLg's D3D12 OpenGL driver.
    """
    rotation = Vector(VIEW_DIRECTION_BLENDER).to_track_quat("Z", "Y")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.shading.type = "SOLID"
            space.shading.color_type = "TEXTURE"
            space.overlay.show_extras = True
            space.region_3d.view_location = Vector(origin)
            space.region_3d.view_rotation = rotation
            space.region_3d.view_distance = VIEW_DISTANCE_M


def main() -> None:
    """Build the review scene and save it with packed textures."""
    objects = load_model()
    origin = bus_origin(world_vertices(next(o for o in objects if o.name == "BUS")))
    keypoints = json.loads(KEYPOINTS_PATH.read_text(encoding="utf-8"))["keypoints"]

    add_keypoints(keypoints, from_b([k["p_B"] for k in keypoints], origin))
    add_b_frame(origin)
    frame_viewports(origin)
    bpy.ops.object.select_all(action="DESELECT")

    bpy.ops.file.pack_all()
    SCENE_PATH.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(SCENE_PATH))
    print(f"Saved {SCENE_PATH}")


if __name__ == "__main__":
    main()
