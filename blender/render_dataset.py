"""Render labelled synthetic images of CloudSat on procedural space backgrounds.

The model stays fixed in the scene and the camera moves, which gives the same images as
moving the model. Each image's randomness comes from its own seed, so a resumed run gives
the same data as an uninterrupted one. Existing images are skipped.

Run from the project root:
    .venv/bin/python blender/render_dataset.py --split train --count 5000
    .venv/bin/python blender/render_dataset.py --split check_cycles --sample-key check \
        --count 20 --engine cycles
"""

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bpy
import cv2
import numpy as np
from mathutils import Matrix, Vector

from compositing import apply_sensor_effects, composite, space_background
from geometry import DCM_B_BLENDER, FloatArray, from_b, silhouette_error, to_b
from labels import load_labels
from pose.attitude import beta_to_dcm
from pose.camera import (
    bounding_box,
    blender_camera_pose_in_b,
    body_to_camera,
    in_frame,
    intrinsics_from_blender,
    project_points,
)
from sampling import Sun, sample_pose, sample_sun
from scene import KEYPOINTS_PATH, ROOT, bus_origin, load_model, world_vertices

WIDTH = 640
HEIGHT = 480
# With the model's 2.99 m bounding radius this keeps it in frame at 10 m, at any attitude.
LENS_MM = 39.0
SENSOR_WIDTH_MM = 36.0
DATA_DIR = ROOT / "data"
ENGINES = {"cycles": "CYCLES", "eevee": "BLENDER_EEVEE"}
RENDER_SAMPLES = {"cycles": 16, "eevee": 16}
OCCLUSION_OFFSET_M = 0.01
VISIBLE, OCCLUDED, OUT_OF_FRAME = 2, 1, 0
LOG_EVERY = 25


@contextlib.contextmanager
def quiet_stdout():
    """Silence Blender's per-render console output at the file descriptor level."""
    sys.stdout.flush()
    saved = os.dup(1)
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def setup_scene(engine: str, samples: int) -> tuple:
    """Configure the render engine, camera, sun and world; return (scene, camera, sun, ambient)."""
    scene = bpy.context.scene
    scene.render.engine = ENGINES[engine]
    if engine == "cycles":
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    else:
        scene.eevee.taa_render_samples = samples
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"

    world = bpy.data.worlds.new("ambient")
    world.use_nodes = True
    ambient = world.node_tree.nodes["Background"]
    ambient.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    scene.world = world

    camera = bpy.data.cameras.new("camera")
    camera.lens = LENS_MM
    camera.sensor_width = SENSOR_WIDTH_MM
    camera.sensor_fit = "HORIZONTAL"
    camera.clip_start = 0.1
    camera.clip_end = 200.0
    camera_object = bpy.data.objects.new("camera", camera)
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object

    sun = bpy.data.lights.new("sun", "SUN")
    sun.angle = np.deg2rad(0.53)
    sun_object = bpy.data.objects.new("sun", sun)
    scene.collection.objects.link(sun_object)
    return scene, camera_object, sun_object, ambient


def place_camera(camera_object, dcm_bc: FloatArray, r_c: FloatArray, origin: FloatArray) -> FloatArray:
    """Set the Blender camera from a pose; return its position in Blender coordinates."""
    position_b, axes_b = blender_camera_pose_in_b(dcm_bc, r_c)
    matrix = np.eye(4)
    matrix[:3, :3] = DCM_B_BLENDER.T @ axes_b
    position = from_b(position_b, origin)
    matrix[:3, 3] = position
    camera_object.matrix_world = Matrix(matrix.tolist())
    return position


def place_sun(sun_object, ambient, sun: Sun, dcm_bc: FloatArray) -> None:
    """Point the sun and set its strength; a sun object shines along its local -Z."""
    toward_sun = DCM_B_BLENDER.T @ dcm_bc @ sun.direction_c
    sun_object.rotation_mode = "QUATERNION"
    sun_object.rotation_quaternion = Vector(toward_sun).to_track_quat("Z", "Y")
    sun_object.data.energy = sun.strength
    ambient.inputs[1].default_value = sun.ambient


def visibility(
    scene, depsgraph, pixels: FloatArray, points_blender: FloatArray, camera_position: FloatArray
) -> list[int]:
    """Return each keypoint's flag: 2 visible, 1 in frame but occluded, 0 out of frame."""
    flags = []
    framed = in_frame(pixels, WIDTH, HEIGHT)
    for point, is_framed in zip(points_blender, framed):
        if not is_framed:
            flags.append(OUT_OF_FRAME)
            continue
        to_camera = camera_position - point
        distance = float(np.linalg.norm(to_camera))
        direction = to_camera / distance
        start = point + OCCLUSION_OFFSET_M * direction
        hit = scene.ray_cast(depsgraph, Vector(start), Vector(direction), distance=distance)[0]
        flags.append(OCCLUDED if hit else VISIBLE)
    return flags


def render_rgba(scene, path: Path) -> FloatArray:
    """Render to a temporary PNG and return it as a float RGBA array."""
    scene.render.filepath = str(path)
    with quiet_stdout():
        bpy.ops.render.render(write_still=True)
    bgra = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return bgra[..., [2, 1, 0, 3]].astype(np.float64) / 255.0


def write_image(rgb: FloatArray, path: Path) -> None:
    """Write an RGB float image as an 8-bit PNG, atomically."""
    temporary = path.with_suffix(".tmp.png")
    cv2.imwrite(str(temporary), (rgb[..., ::-1] * 255.0 + 0.5).astype(np.uint8))
    os.replace(temporary, path)


def rounded(values, digits: int = 6) -> list:
    """Return an array as nested lists of rounded floats."""
    return np.round(values, digits).tolist()


def main() -> None:
    """Render the requested images, skipping those that already exist."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--engine", choices=ENGINES, default="cycles")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--sample-key", help="Seed key; defaults to the split name")
    args = parser.parse_args()

    split_dir = DATA_DIR / args.split
    images_dir = split_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_path = split_dir / "labels.jsonl"
    labels = load_labels(labels_path)
    seed_key = zlib.crc32((args.sample_key or args.split).encode())

    objects = load_model()
    vertices = np.vstack([world_vertices(o) for o in objects])
    origin = bus_origin(world_vertices(next(o for o in objects if o.name == "BUS")))
    vertices_b = to_b(vertices, origin)
    radius_m = float(np.linalg.norm(vertices_b, axis=1).max())
    document = json.loads(KEYPOINTS_PATH.read_text(encoding="utf-8"))
    keypoints_b = np.array([k["p_B"] for k in document["keypoints"]])
    keypoints_blender = from_b(keypoints_b, origin)

    k = intrinsics_from_blender(LENS_MM, SENSOR_WIDTH_MM, WIDTH, HEIGHT)
    (DATA_DIR / "K.json").write_text(
        json.dumps(
            {
                "K": k.tolist(),
                "width": WIDTH,
                "height": HEIGHT,
                "lens_mm": LENS_MM,
                "sensor_width_mm": SENSOR_WIDTH_MM,
                "pixel_convention": "OpenCV: (0, 0) is the centre of the top-left pixel",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    samples = args.samples or RENDER_SAMPLES[args.engine]
    scene, camera, sun_object, ambient = setup_scene(args.engine, samples)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    rendered, times, silhouette_errors = 0, [], []
    with tempfile.TemporaryDirectory() as temporary_dir, labels_path.open(
        "a", encoding="utf-8"
    ) as labels_file, (split_dir / "progress.log").open("a", encoding="utf-8") as log:
        temporary = Path(temporary_dir) / "render.png"
        for index in range(args.count):
            name = f"{index:06d}.png"
            image_path = images_dir / name
            if image_path.exists() and name in labels:
                continue

            rng = np.random.default_rng([seed_key, index])
            beta, r_c = sample_pose(rng, k, WIDTH, HEIGHT, radius_m, vertices_b)
            sun = sample_sun(rng)
            dcm_bc = beta_to_dcm(beta)
            camera_position = place_camera(camera, dcm_bc, r_c, origin)
            place_sun(sun_object, ambient, sun, dcm_bc)
            bpy.context.view_layer.update()

            pixels = project_points(k, body_to_camera(keypoints_b, dcm_bc, r_c))
            mesh_pixels = project_points(k, body_to_camera(vertices_b, dcm_bc, r_c))

            if not image_path.exists():
                started = time.perf_counter()
                if args.engine == "cycles":
                    scene.cycles.seed = index
                rgba = render_rgba(scene, temporary)
                times.append(time.perf_counter() - started)
                # silhouette_error measures from pixel edges; OpenCV pixels sit half a pixel in.
                silhouette_errors.append(silhouette_error(rgba[..., 3] > 0.5, mesh_pixels + 0.5))
                background = space_background(rng, HEIGHT, WIDTH)
                write_image(apply_sensor_effects(composite(rgba, background), rng), image_path)
                rendered += 1

            if name not in labels:
                record = {
                    "image": name,
                    "beta_BC": rounded(beta, 8),
                    "r_C": rounded(r_c),
                    "keypoints_uv": rounded(pixels, 3),
                    "visibility": visibility(scene, depsgraph, pixels, keypoints_blender, camera_position),
                    "bbox_uv": rounded(bounding_box(mesh_pixels), 3),
                    "sun_direction_C": rounded(sun.direction_c),
                    "back_lit": sun.back_lit,
                }
                labels_file.write(json.dumps(record) + "\n")
                labels_file.flush()
                labels[name] = record

            if rendered and rendered % LOG_EVERY == 0:
                recent = float(np.mean(times[-LOG_EVERY:]))
                left = (args.count - index - 1) * recent
                line = f"{time.strftime('%H:%M:%S')} {index + 1}/{args.count} {recent:.2f} s/image, {left / 3600:.2f} h left"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()

    if not times:
        print(f"Nothing to render: {args.count} images already exist in {split_dir}", flush=True)
        return
    summary = {
        "engine": args.engine,
        "samples": samples,
        "rendered": rendered,
        "seconds_per_image_mean": round(float(np.mean(times)), 3),
        "silhouette_error_px_max": round(float(np.max(silhouette_errors)), 3),
        "silhouette_error_px_median": round(float(np.median(silhouette_errors)), 3),
    }
    (split_dir / "timing.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SUMMARY {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
