"""Export the model's feature edges in the B frame, for drawing it over images.

A feature edge borders a single face, or two faces at a sharp angle. The full wireframe would be too
dense to read. The glTF import splits vertices along hard edges, so they are merged first.

Run from the project root: .venv/bin/python blender/export_edges.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bpy  # noqa: F401, needed before bmesh
import bmesh
import numpy as np

from geometry import to_b
from scene import bus_origin, load_model, world_vertices

EDGES_PATH = Path(__file__).resolve().parent.parent / "model" / "edges_B.npz"
FEATURE_ANGLE_RAD = np.deg2rad(60.0)
MERGE_DISTANCE_M = 1e-4


def feature_edges(obj, origin: np.ndarray) -> np.ndarray:
    """Return an object's feature edges in B, shape (n, 2, 3)."""
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.transform(obj.matrix_world)
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=MERGE_DISTANCE_M)
    segments = []
    for edge in mesh.edges:
        if len(edge.link_faces) != 2 or edge.calc_face_angle(0.0) > FEATURE_ANGLE_RAD:
            segments.append([list(edge.verts[0].co), list(edge.verts[1].co)])
    mesh.free()
    return to_b(np.array(segments).reshape(-1, 3), origin).reshape(-1, 2, 3)


def main() -> None:
    """Write the edges of every part of the model."""
    objects = load_model()
    origin = bus_origin(world_vertices(next(o for o in objects if o.name == "BUS")))
    parts = [feature_edges(obj, origin) for obj in objects]
    for obj, part in zip(objects, parts):
        print(obj.name, len(part))
    edges = np.concatenate(parts).astype(np.float32)
    np.savez_compressed(EDGES_PATH, edges=edges)
    print(f"{len(edges)} edges, {EDGES_PATH.stat().st_size / 1e3:.0f} kB, B limits {edges.min(axis=(0, 1))} to {edges.max(axis=(0, 1))}")


if __name__ == "__main__":
    main()
