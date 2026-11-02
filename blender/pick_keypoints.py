"""Propose 11 keypoints from the mesh vertices and save them in the B frame.

Each keypoint is the extreme vertex of a mesh subset along a support direction, so the
selection is repeatable. The exception is the horn mouth centre, which is empty space:
it is the centre of a circle fitted to the mouth's rim vertices.

Run from the project root: .venv/bin/python blender/pick_keypoints.py
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from geometry import (
    DCM_B_BLENDER,
    DCM_BLENDER_GLTF,
    FloatArray,
    extreme_slab,
    fit_circle_3d,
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
# The horn nearer the dish, of the two on the +X_B side. The axis is the mouth's outward
# normal. The 42 rim vertices lie within about 1 mm of the mouth plane and the next vertices
# are 375 mm back, so a 10 mm slab selects them without depending on the axis's exact value.
HORN_LIMITS = {"x": (-1.3, -0.82), "z": (-0.25, 0.25)}
HORN_AXIS = (-0.803, 0.464, -0.374)
HORN_RIM_SLAB_M = 0.01

# (name, part, object, limits, support direction). Names give the B-frame signs: mx_py_mz
# is -x, +y, -z. Three -z corners, one +z corner and a rim point off the y = 0 plane stop
# the set mapping onto itself. Ids follow this order, with the horn centre inserted as 10.
PICKS = [
    ("bus_corner_mx_py_mz", "bus", "BUS", BUS_LIMITS, (1, 1, 0.5)),
    ("bus_corner_px_py_mz", "bus", "BUS", BUS_LIMITS, (-1, 1, 0.5)),
    ("bus_corner_px_my_mz", "bus", "BUS", BUS_LIMITS, (-1, -1, 0.5)),
    ("bus_corner_mx_my_pz", "bus", "BUS", BUS_LIMITS, (1, -1, -0.5)),
    ("panel_tip_py_px", "solar_panel", "shiny_panel", {}, (-1, 1, -0.5)),
    ("panel_tip_py_mx", "solar_panel", "shiny_panel", {}, (1, 1, 0.5)),
    ("panel_tip_my_px", "solar_panel", "shiny_panel", {}, (-1, -1, -0.5)),
    ("panel_tip_my_mx", "solar_panel", "shiny_panel", {}, (1, -1, 0.5)),
    ("dish_rim", "radar_dish", "foil_gold", RIM_LIMITS, (1, 1, -0.5)),
    ("antenna_tip", "antenna", "BUS", FEED_BOOM_LIMITS, (0, 0.01, -1)),
]


def collect_picks(vertices: dict[str, FloatArray]) -> list[tuple[str, str, FloatArray, dict]]:
    """Return (name, part, Blender position, source) for all 11 keypoints, in id order."""
    picks = []
    for name, part, obj, limits, direction in PICKS:
        index = pick_vertex(vertices[obj], limits, direction)
        picks.append((name, part, vertices[obj][index], {"object": obj, "vertex_index": index}))

    horn = vertices["BUS"][in_box(vertices["BUS"], HORN_LIMITS)]
    rim = extreme_slab(horn, HORN_AXIS, HORN_RIM_SLAB_M)
    centre, radius = fit_circle_3d(rim)
    source = {"object": "BUS", "circle_fit_vertices": len(rim), "radius_m": round(radius, 4)}
    picks.insert(-1, ("horn_mouth_centre", "horn_antenna", centre, source))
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
