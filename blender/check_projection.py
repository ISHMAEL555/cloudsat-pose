"""Check that project() matches the renders: compare vertex bounds with each silhouette.

Run inspect_model.py first. Exits non-zero if any view is off by more than MAX_ERROR_PX.

Run from the project root: .venv/bin/python blender/check_projection.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np

from geometry import VIEWS, project, silhouette_error, to_b
from render_keypoints import load_rgba
from scene import (
    IMAGE_SIZE,
    ORTHO_SCALE_M,
    VIEWS_DIR,
    bus_origin,
    load_model,
    view_filename,
    world_vertices,
)

MAX_ERROR_PX = 2.0
ALPHA_THRESHOLD = 0.5


def main() -> int:
    """Print the error per view and return a process exit code."""
    objects = load_model()
    vertices = {o.name: world_vertices(o) for o in objects}
    points_b = to_b(np.vstack(list(vertices.values())), bus_origin(vertices["BUS"]))

    print(f"\nBlender {bpy.app.version_string}: silhouette vs projected vertex bounds")
    errors = {}
    for view in VIEWS:
        mask = load_rgba(VIEWS_DIR / view_filename(view))[..., 3] > ALPHA_THRESHOLD
        pixels = project(points_b, view, IMAGE_SIZE, ORTHO_SCALE_M)
        errors[view] = silhouette_error(mask, pixels)
        print(f"  {view}: {errors[view]:.2f} px")

    worst = max(errors.values())
    print(f"Worst {worst:.2f} px, limit {MAX_ERROR_PX:.1f} px: {'PASS' if worst <= MAX_ERROR_PX else 'FAIL'}")
    return 0 if worst <= MAX_ERROR_PX else 1


if __name__ == "__main__":
    sys.exit(main())
