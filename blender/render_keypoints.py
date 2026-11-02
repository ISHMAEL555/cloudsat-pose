"""Overlay the numbered keypoints and B axes on the six reference views.

A filled marker is visible from that view; a hollow marker is hidden behind the model.
Run inspect_model.py and pick_keypoints.py first.

Run from the project root: .venv/bin/python blender/render_keypoints.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from mathutils import Vector

from geometry import DCM_B_BLENDER, VIEWS, FloatArray, camera_basis, from_b, project
from scene import (
    IMAGE_SIZE,
    KEYPOINTS_PATH,
    ORTHO_SCALE_M,
    VIEWS_DIR,
    bus_origin,
    load_model,
    view_filename,
    world_vertices,
)

GLYPHS = {
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    "+": "00000 00100 00100 11111 00100 00100 00000",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
}

BACKGROUND = np.array([0.42, 0.47, 0.53])
MARKER = np.array([1.0, 0.85, 0.0])
INK = np.array([0.0, 0.0, 0.0])
PAPER = np.array([1.0, 1.0, 1.0])
AXIS_COLOURS = {
    "X": np.array([0.9, 0.1, 0.1]),
    "Y": np.array([0.1, 0.75, 0.1]),
    "Z": np.array([0.15, 0.3, 1.0]),
}
AXIS_LENGTH_M = 0.6
MARKER_RADIUS = 11
TEXT_SCALE = 3


def load_rgba(path: Path) -> FloatArray:
    """Load a PNG into a top-down float RGBA array."""
    image = bpy.data.images.load(str(path))
    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(height, width, 4)[::-1]


def save_rgb(rgb: FloatArray, path: Path) -> None:
    """Write a top-down float RGB array as a PNG."""
    height, width = rgb.shape[:2]
    image = bpy.data.images.new("overlay", width, height, alpha=False)
    rgba = np.dstack((rgb, np.ones((height, width))))[::-1]
    image.pixels.foreach_set(rgba.astype(np.float32).ravel())
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def disc(canvas: FloatArray, u: float, v: float, radius: int, colour: FloatArray) -> None:
    """Fill a disc on the canvas."""
    rows, cols = np.ogrid[: canvas.shape[0], : canvas.shape[1]]
    canvas[(cols - u) ** 2 + (rows - v) ** 2 <= radius**2] = colour


def line(canvas: FloatArray, start, end, colour: FloatArray, width: int = 2) -> None:
    """Draw a straight line on the canvas, clipped at the edges."""
    steps = int(np.ceil(np.linalg.norm(np.subtract(end, start)))) + 1
    for u, v in np.linspace(start, end, steps):
        col, row = int(round(u)), int(round(v))
        if width <= row < canvas.shape[0] - width and width <= col < canvas.shape[1] - width:
            canvas[row - width : row + width, col - width : col + width] = colour


def text_size(label: str, scale: int = TEXT_SCALE) -> tuple[int, int]:
    """Return the (width, height) in pixels of a label."""
    return (6 * len(label) - 1) * scale, 7 * scale


def text(canvas, label: str, u: int, v: int, colour, scale: int = TEXT_SCALE, box=None) -> None:
    """Draw text with its top-left corner at (u, v), optionally on a filled box."""
    width, height = text_size(label, scale)
    if box is not None:
        canvas[max(v - 4, 0) : v + height + 4, max(u - 4, 0) : u + width + 4] = box
    for index, character in enumerate(label):
        for row, bits in enumerate(GLYPHS[character].split()):
            for col, bit in enumerate(bits):
                if bit == "1":
                    top, left = v + row * scale, u + (6 * index + col) * scale
                    canvas[top : top + scale, left : left + scale] = colour


def is_visible(point_blender: FloatArray, toward_camera: FloatArray) -> bool:
    """Cast a ray from just off the point toward the camera; a hit means it is hidden."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    direction = Vector(toward_camera)
    start = Vector(point_blender) + 0.01 * direction
    return not bpy.context.scene.ray_cast(depsgraph, start, direction)[0]


def overlaps(a: tuple, b: tuple) -> bool:
    """Return whether two (left, top, width, height) rectangles intersect."""
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def place_labels(centres: FloatArray, sizes: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Greedily place each label on the free spot closest to its marker."""
    diameter = 2 * MARKER_RADIUS
    taken = [(u - MARKER_RADIUS, v - MARKER_RADIUS, diameter, diameter) for u, v in centres]
    placed = []
    angles = np.deg2rad(np.arange(0, 360, 30))
    for (u, v), (width, height) in zip(centres, sizes):
        for radius, angle in ((r, a) for r in range(26, 300, 18) for a in angles):
            left = int(u + radius * np.cos(angle) - width / 2)
            top = int(v + radius * np.sin(angle) - height / 2)
            spot = (left - 5, top - 5, width + 10, height + 10)
            inside = min(spot[:2]) >= 0 and max(left + width, top + height) < IMAGE_SIZE
            if inside and not any(overlaps(spot, other) for other in taken):
                taken.append(spot)
                placed.append((left, top))
                break
        else:
            placed.append((int(u) + 14, int(v) + 14))
    return placed


def draw_axes(canvas: FloatArray, view: str) -> None:
    """Draw the B axes that are not pointing along the view direction."""
    origin_pixel = project(np.zeros((1, 3)), view, IMAGE_SIZE, ORTHO_SCALE_M)[0]
    for axis, unit in zip("XYZ", np.eye(3)):
        tip = project((AXIS_LENGTH_M * unit)[None], view, IMAGE_SIZE, ORTHO_SCALE_M)[0]
        if np.linalg.norm(tip - origin_pixel) > 1.0:
            line(canvas, origin_pixel, tip, AXIS_COLOURS[axis])
            text(canvas, axis, int(tip[0]) + 8, int(tip[1]) - 10, PAPER, box=AXIS_COLOURS[axis])


def draw_keypoints(canvas: FloatArray, pixels: FloatArray, labels: list[str], visible: list[bool]) -> None:
    """Draw the numbered markers: filled if visible, hollow if hidden."""
    sizes = [text_size(label) for label in labels]
    spots = place_labels(pixels, sizes)
    for (u, v), (left, top), label, size, seen in zip(pixels, spots, labels, sizes, visible):
        line(canvas, (u, v), (left + size[0] / 2, top + size[1] / 2), INK, width=1)
        disc(canvas, u, v, MARKER_RADIUS, INK)
        disc(canvas, u, v, MARKER_RADIUS - 2, MARKER if seen else PAPER)
        if not seen:
            disc(canvas, u, v, MARKER_RADIUS - 6, INK)
        text(canvas, label, left, top, INK, box=MARKER if seen else PAPER)


def main() -> None:
    """Write one overlay per view, plus a contact sheet of all six."""
    objects = load_model()
    origin = bus_origin(world_vertices(next(o for o in objects if o.name == "BUS")))
    keypoints = json.loads(KEYPOINTS_PATH.read_text(encoding="utf-8"))["keypoints"]
    points_b = np.array([k["p_B"] for k in keypoints])
    labels = [str(k["id"]) for k in keypoints]

    panels = {}
    print("\nHidden keypoints per view (drawn hollow):")
    for view in VIEWS:
        rgba = load_rgba(VIEWS_DIR / view_filename(view))
        canvas = np.where(rgba[..., 3:] > 0, rgba[..., :3], BACKGROUND).copy()

        toward_camera = camera_basis(view)[2] @ DCM_B_BLENDER
        visible = [is_visible(p, toward_camera) for p in from_b(points_b, origin)]

        draw_axes(canvas, view)
        draw_keypoints(canvas, project(points_b, view, IMAGE_SIZE, ORTHO_SCALE_M), labels, visible)
        text(canvas, view, 24, 24, INK, scale=7, box=PAPER)
        save_rgb(canvas, VIEWS_DIR / view_filename(view).replace("view_", "keypoints_"))
        panels[view] = canvas
        print(f"  {view}: {[k['id'] for k, seen in zip(keypoints, visible) if not seen]}")

    sheet = np.vstack([np.hstack([panels[f"{s}{a}"] for a in "XYZ"]) for s in "+-"])
    save_rgb(sheet[::2, ::2], VIEWS_DIR / "keypoints_overview.png")
    print(f"Saved overlays to {VIEWS_DIR}")


if __name__ == "__main__":
    main()
