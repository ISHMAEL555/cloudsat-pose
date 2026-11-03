"""Render a 60 s, 10 Hz torque-free tumble of CloudSat, with truth in data/sequence/truth.csv.

The chaser does not rotate, so the star field and sun stay fixed for the whole sequence.
Only the sensor noise and blur change per frame. Existing frames are skipped.

Run from the project root: .venv/bin/python blender/render_sequence.py
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bpy
import numpy as np

from compositing import apply_sensor_effects, composite, space_background
from geometry import from_b, to_b
from labels import load_labels
from pose.attitude import beta_to_dcm
from pose.camera import bounding_box, body_to_camera, intrinsics_from_blender, project_points
from render_dataset import (
    DATA_DIR,
    HEIGHT,
    LENS_MM,
    SENSOR_WIDTH_MM,
    WIDTH,
    place_camera,
    place_sun,
    render_rgba,
    rounded,
    setup_scene,
    visibility,
    write_image,
)
from sampling import FRAME_MARGIN_PX
from scene import KEYPOINTS_PATH, bus_origin, load_model, world_vertices
from sequence import FRAMES, sample_fixed_sun, sample_trajectory, stays_in_frame, write_truth

SEED = 20260
RENDER_SAMPLES = 16
MAX_TRAJECTORY_TRIES = 20
LOG_EVERY = 25


def static_star_field(rng: np.random.Generator) -> np.ndarray:
    """Draw one star field for the sequence, redrawing the pure black backgrounds."""
    while True:
        background = space_background(rng, HEIGHT, WIDTH)
        if background.any():
            return background


def main() -> None:
    """Write the truth table, then render the frames that do not exist yet."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=FRAMES, help="Render only the first N frames")
    parser.add_argument("--out", default="sequence", help="Folder under data/")
    args = parser.parse_args()

    out_dir = DATA_DIR / args.out
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "labels.jsonl"
    labels = load_labels(labels_path)

    objects = load_model()
    origin = bus_origin(world_vertices(next(o for o in objects if o.name == "BUS")))
    vertices_b = to_b(np.vstack([world_vertices(o) for o in objects]), origin)
    keypoints_b = np.array(
        [k["p_B"] for k in json.loads(KEYPOINTS_PATH.read_text(encoding="utf-8"))["keypoints"]]
    )
    keypoints_blender = from_b(keypoints_b, origin)
    k = intrinsics_from_blender(LENS_MM, SENSOR_WIDTH_MM, WIDTH, HEIGHT)

    rng = np.random.default_rng(SEED)
    for _ in range(MAX_TRAJECTORY_TRIES):
        trajectory = sample_trajectory(rng)
        if stays_in_frame(trajectory, k, WIDTH, HEIGHT, vertices_b, FRAME_MARGIN_PX):
            break
    else:
        raise RuntimeError("no trajectory stayed in frame")
    sun = sample_fixed_sun(rng)
    background = static_star_field(rng)
    write_truth(trajectory, out_dir / "truth.csv")

    scene, camera, sun_object, ambient = setup_scene("cycles", RENDER_SAMPLES)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    with tempfile.TemporaryDirectory() as temporary_dir, labels_path.open("a", encoding="utf-8") as labels_file:
        temporary = Path(temporary_dir) / "render.png"
        for frame in range(args.frames):
            name = f"{frame:06d}.png"
            image_path = images_dir / name
            if image_path.exists() and name in labels:
                continue

            beta, r_c = trajectory.betas[frame], trajectory.positions[frame]
            dcm_bc = beta_to_dcm(beta)
            camera_position = place_camera(camera, dcm_bc, r_c, origin)
            place_sun(sun_object, ambient, sun, dcm_bc)
            bpy.context.view_layer.update()

            if not image_path.exists():
                scene.cycles.seed = frame
                rgba = render_rgba(scene, temporary)
                noise_rng = np.random.default_rng([SEED, frame])
                write_image(apply_sensor_effects(composite(rgba, background), noise_rng), image_path)

            if name not in labels:
                pixels = project_points(k, body_to_camera(keypoints_b, dcm_bc, r_c))
                mesh_pixels = project_points(k, body_to_camera(vertices_b, dcm_bc, r_c))
                record = {
                    "image": name,
                    "beta_BC": rounded(beta, 8),
                    "r_C": rounded(r_c),
                    "keypoints_uv": rounded(pixels, 3),
                    "visibility": visibility(scene, depsgraph, pixels, keypoints_blender, camera_position),
                    "bbox_uv": rounded(bounding_box(mesh_pixels), 3),
                    "sun_direction_C": rounded(sun.direction_c),
                    "back_lit": False,
                }
                labels_file.write(json.dumps(record) + "\n")
                labels_file.flush()
                labels[name] = record

            if (frame + 1) % LOG_EVERY == 0:
                print(f"{frame + 1}/{args.frames}", flush=True)
    print(f"Saved {args.frames} frames and truth.csv to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
