"""Propose 11 keypoints from the mesh vertices and save them in the B frame.

Each keypoint is the extreme vertex of a mesh subset along a support direction, so the
selection is repeatable. The exception is the reflector centre, which has no guaranteed
vertex and is a ray hit on the surface at the centre of the rim.

Run from the project root: .venv/bin/python blender/pick_keypoints.py
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from mathutils import Vector

from geometry import (
    DCM_B_BLENDER,
    DCM_BLENDER_GLTF,
    FloatArray,
    box_centre,
    in_box,
    pick_vertex,
    symmetry_residuals,
    to_b,
)
from scene import BUS_LIMITS, KEYPOINTS_PATH, MODEL_PATH, ROOT, bus_origin, load_model, world_vertices

# Limits and directions are in Blender coordinates, as measured from the mesh.
# The rim's x limit excludes the feed boom's foil, which shares its height range.
RIM_LIMITS = {"x": (-0.84, 1.0), "z": (-1.12, -0.89)}
FEED_BOOM_LIMITS = {"x": (-1.0, -0.4), "z": (-1.80, -1.15)}

# (name, part, object, limits, support direction). Names give the B-frame signs: mx_py_mz
# is -x, +y, -z. Three -z corners, one +z corner and a rim point off the y = 0 plane stop
# the set mapping onto itself. Ids follow this order, with the dish centre and antenna last.
VERTEX_PICKS = [
    ("bus_corner_mx_py_mz", "bus", "BUS", BUS_LIMITS, (1, 1, 0.5)),
    ("bus_corner_px_py_mz", "bus", "BUS", BUS_LIMITS, (-1, 1, 0.5)),
    ("bus_corner_px_my_mz", "bus", "BUS", BUS_LIMITS, (-1, -1, 0.5)),
    ("bus_corner_mx_my_pz", "bus", "BUS", BUS_LIMITS, (1, -1, -0.5)),
    ("panel_tip_py_px", "solar_panel", "shiny_panel", {}, (-1, 1, -0.5)),
    ("panel_tip_py_mx", "solar_panel", "shiny_panel", {}, (1, 1, 0.5)),
    ("panel_tip_my_px", "solar_panel", "shiny_panel", {}, (-1, -1, -0.5)),
    ("panel_tip_my_mx", "solar_panel", "shiny_panel", {}, (1, -1, 0.5)),
    ("dish_rim", "radar_dish", "foil_gold", RIM_LIMITS, (1, 1, -0.5)),
]
ANTENNA_PICK = ("antenna_tip", "antenna", "BUS", FEED_BOOM_LIMITS, (0, 0.01, -1))


def reflector_centre(rim_vertices: FloatArray) -> tuple[FloatArray, str]:
    """Return the first surface hit along +Z at the rim's centre, and the object hit."""
    centre = box_centre(rim_vertices)
    start = Vector((centre[0], centre[1], -5.0))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    hit, location, _, _, obj, _ = bpy.context.scene.ray_cast(depsgraph, start, Vector((0, 0, 1)))
    if not hit:
        raise RuntimeError("the ray at the rim centre missed the model")
    return np.array(location), obj.name


def collect_picks(vertices: dict[str, FloatArray]) -> list[tuple[str, str, FloatArray, dict]]:
    """Return (name, part, Blender position, source) for all 11 keypoints, in id order."""
    picks = []
    for name, part, obj, limits, direction in VERTEX_PICKS + [ANTENNA_PICK]:
        index = pick_vertex(vertices[obj], limits, direction)
        picks.append((name, part, vertices[obj][index], {"object": obj, "vertex_index": index}))

    rim = vertices["foil_gold"][in_box(vertices["foil_gold"], RIM_LIMITS)]
    centre, hit_object = reflector_centre(rim)
    picks.insert(-1, ("dish_centre", "radar_dish", centre, {"object": hit_object, "ray_hit": True}))
    return picks


def build_output(picks: list, points_b: FloatArray, origin: FloatArray) -> dict:
    """Assemble the keypoints_B.json document."""
    pairwise = np.linalg.norm(points_b[:, None] - points_b[None], axis=2)
    rotation_residual, reflection_residual = symmetry_residuals(points_b)
    return {
        "model": MODEL_PATH.relative_to(ROOT).as_posix(),
        "model_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "units": "metres",
        "frame_B": {
            "definition": {
                "origin": "centre of the bus box (geometric, not the centre of mass)",
                "+Z_B": "radar boresight: the reflector paraboloid's axis, from the bus outward",
                "+Y_B": "solar array axis",
                "+X_B": "Y_B x Z_B, on the feed-boom side; not a statement about the ram direction",
            },
            "transform": "p_B = dcm_B_X @ (p_X - origin_X)",
            "origin_blender": origin.tolist(),
            "dcm_B_blender": DCM_B_BLENDER.tolist(),
            "origin_gltf": (origin @ DCM_BLENDER_GLTF).tolist(),
            "dcm_B_gltf": (DCM_B_BLENDER @ DCM_BLENDER_GLTF).tolist(),
        },
        "keypoints": [
            {"id": i, "name": name, "part": part, "p_B": p_b.round(6).tolist(), "source": source}
            for i, ((name, part, _, source), p_b) in enumerate(zip(picks, points_b), start=1)
        ],
        "checks": {
            "min_pairwise_distance_m": round(float(pairwise[np.triu_indices(len(points_b), 1)].min()), 4),
            "best_symmetric_rotation_residual_m": round(rotation_residual, 4),
            "best_symmetric_reflection_residual_m": round(reflection_residual, 4),
        },
    }


def main() -> None:
    """Pick the keypoints, write the JSON and print a summary table."""
    objects = load_model()
    vertices = {o.name: world_vertices(o) for o in objects}
    origin = bus_origin(vertices["BUS"])

    picks = collect_picks(vertices)
    points_b = to_b(np.array([p[2] for p in picks]), origin)
    output = build_output(picks, points_b, origin)
    KEYPOINTS_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print(f"\nB origin in Blender coordinates: {origin.round(4).tolist()}")
    print(f"{'id':>2}  {'name':<22}{'x_B':>8}{'y_B':>8}{'z_B':>8}  source")
    for keypoint in output["keypoints"]:
        x, y, z = keypoint["p_B"]
        print(f"{keypoint['id']:>2}  {keypoint['name']:<22}{x:>8.3f}{y:>8.3f}{z:>8.3f}  {keypoint['source']}")
    print(f"\nChecks: {output['checks']}")
    print(f"Saved {KEYPOINTS_PATH}")


if __name__ == "__main__":
    main()
