"""Pinhole camera maths for the OpenCV C frame (+z boresight, +x right, +y down).

Pixel coordinates follow OpenCV: (u, v) = (0, 0) is the centre of the top-left pixel, so
the principal point of a centred sensor is ((w - 1) / 2, (h - 1) / 2) and the image spans
-0.5 <= u < w - 0.5.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# The Blender camera looks along -Z with +Y up. This maps its axes to C: v_C = [C, cam] v_cam.
DCM_C_BLENDER_CAM = np.diag([1.0, -1.0, -1.0])


def intrinsics_from_blender(lens_mm: float, sensor_width_mm: float, width: int, height: int) -> FloatArray:
    """Return K for a Blender camera with a horizontal sensor fit and square pixels."""
    focal_px = lens_mm / sensor_width_mm * width
    return np.array(
        [
            [focal_px, 0.0, (width - 1) / 2.0],
            [0.0, focal_px, (height - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )


def blender_camera_pose_in_b(dcm_bc: FloatArray, r_c: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the Blender camera's position and its axes [B, cam], both in B.

    r_C points from the camera to the B origin, in C.
    """
    return -dcm_bc @ r_c, dcm_bc @ DCM_C_BLENDER_CAM


def body_to_camera(points_b: FloatArray, dcm_bc: FloatArray, r_c: FloatArray) -> FloatArray:
    """Return points given in B as positions in the C frame."""
    return points_b @ dcm_bc + r_c


def project_points(k: FloatArray, points_c: FloatArray) -> FloatArray:
    """Project points in the C frame to (u, v) pixels."""
    normalised = points_c[:, :2] / points_c[:, 2:]
    return normalised @ k[:2, :2].T + k[:2, 2]


def in_frame(pixels: FloatArray, width: int, height: int) -> NDArray[np.bool_]:
    """Return a mask of the pixels that fall inside the image."""
    u, v = pixels[:, 0], pixels[:, 1]
    return (u >= -0.5) & (u < width - 0.5) & (v >= -0.5) & (v < height - 0.5)


def bounding_box(pixels: FloatArray) -> FloatArray:
    """Return [u_min, v_min, u_max, v_max] of the pixels."""
    return np.concatenate((pixels.min(axis=0), pixels.max(axis=0)))


def projected_radius_px(k: FloatArray, radius_m: float, range_m: float) -> float:
    """Return the on-axis image radius in pixels of a sphere at a range."""
    return float(k[0, 0] * radius_m / np.sqrt(range_m**2 - radius_m**2))


def position_at_pixel(k: FloatArray, u: float, v: float, range_m: float) -> FloatArray:
    """Return the C-frame point at a range along the ray through a pixel."""
    ray = np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0])
    return range_m * ray / np.linalg.norm(ray)
