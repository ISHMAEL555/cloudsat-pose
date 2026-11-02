"""Print the model's objects and render six orthographic reference views.

Run from the project root: .venv/bin/python blender/inspect_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np

from geometry import VIEWS, FloatArray, to_b
from scene import (
    VIEWS_DIR,
    bus_origin,
    load_model,
    place_camera,
    setup_render,
    view_filename,
    world_vertices,
)


def fmt(vector: FloatArray) -> str:
    """Format a 3-vector with fixed precision and signs."""
    return "[" + ", ".join(f"{x:+.3f}" for x in vector) + "]"


def print_box(label: str, points: FloatArray) -> None:
    """Print the min and max corners of the points' bounding box."""
    print(f"  bbox {label:<8}min {fmt(points.min(axis=0))}  max {fmt(points.max(axis=0))}")


def main() -> None:
    """Print every object's size and bounding box, then render the six views."""
    objects = load_model()
    vertices = {o.name: world_vertices(o) for o in objects}
    origin = bus_origin(vertices["BUS"])

    print(f"\nB origin in Blender coordinates: {fmt(origin)} m")
    print("Boxes are axis-aligned, in metres, from the world-space vertices.\n")
    for obj in objects:
        world = vertices[obj.name]
        print(f"{obj.name}  (mesh {obj.data.name}, {len(world)} vertices)")
        print(f"  dimensions    {fmt(world.max(axis=0) - world.min(axis=0))}")
        print_box("Blender", world)
        print_box("B", to_b(world, origin))

    everything = np.vstack(list(vertices.values()))
    print("\nWHOLE MODEL")
    print(f"  dimensions    {fmt(everything.max(axis=0) - everything.min(axis=0))}")
    print_box("Blender", everything)
    print_box("B", to_b(everything, origin))

    VIEWS_DIR.mkdir(parents=True, exist_ok=True)
    scene, camera = setup_render()
    for view in VIEWS:
        place_camera(camera, view, origin)
        scene.render.filepath = str(VIEWS_DIR / view_filename(view))
        bpy.ops.render.render(write_still=True)
    print(f"\nSaved {len(VIEWS)} views to {VIEWS_DIR}")


if __name__ == "__main__":
    main()
