"""Numpy-only geometry for the Phase 1 scripts: the B frame, projection, keypoint checks.

The B frame is derived from the mesh:

    origin  centre of the bus box (geometric, not the centre of mass)
    +Z_B    radar boresight: the reflector paraboloid's axis, from the bus outward
            (Blender -Z)
    +Y_B    solar array axis (Blender +Y)
    +X_B    Y_B x Z_B, on the feed-boom side (Blender -X)

    p_B = [B, Blender] (p_blender - origin)

The sign of +X_B is a geometric label; the model does not encode the ram direction.
"""

import itertools

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

DCM_B_BLENDER = np.diag([-1.0, 1.0, -1.0])
# The glTF importer maps (x, y, z)_gltf to (x, -z, y)_blender.
DCM_BLENDER_GLTF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

# name: (camera position direction in B, image-up direction in B)
VIEWS = {
    "+X": ((1, 0, 0), (0, 0, -1)),
    "-X": ((-1, 0, 0), (0, 0, -1)),
    "+Y": ((0, 1, 0), (0, 0, -1)),
    "-Y": ((0, -1, 0), (0, 0, -1)),
    "+Z": ((0, 0, 1), (1, 0, 0)),
    "-Z": ((0, 0, -1), (1, 0, 0)),
}


def in_box(points: FloatArray, limits: dict[str, tuple[float, float]]) -> NDArray[np.bool_]:
    """Return a mask of the points inside an {axis: (low, high)} box."""
    mask = np.ones(len(points), dtype=bool)
    for axis, (low, high) in limits.items():
        coordinate = points[:, "xyz".index(axis)]
        mask &= (coordinate >= low) & (coordinate <= high)
    return mask


def box_centre(points: FloatArray) -> FloatArray:
    """Return the centre of the points' axis-aligned bounding box."""
    return 0.5 * (points.min(axis=0) + points.max(axis=0))


def to_b(points: ArrayLike, origin: FloatArray) -> FloatArray:
    """Transform points from Blender world coordinates to the B frame."""
    return (np.asarray(points, dtype=float) - origin) @ DCM_B_BLENDER.T


def from_b(points: ArrayLike, origin: FloatArray) -> FloatArray:
    """Transform points from the B frame to Blender world coordinates."""
    return np.asarray(points, dtype=float) @ DCM_B_BLENDER + origin


def camera_basis(view: str) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return a view's (right, up, toward-camera) unit vectors, in B."""
    position, up = (np.array(v, dtype=float) for v in VIEWS[view])
    return np.cross(up, position), up, position


def project(points_b: ArrayLike, view: str, image_size: int, ortho_scale: float) -> FloatArray:
    """Project B-frame points orthographically to (u, v) pixels; v grows downward."""
    right, up, _ = camera_basis(view)
    points_b = np.asarray(points_b, dtype=float)
    scale = image_size / ortho_scale
    u = 0.5 * image_size + scale * points_b @ right
    v = 0.5 * image_size - scale * points_b @ up
    return np.column_stack((u, v))


def silhouette_error(mask: NDArray[np.bool_], pixels: FloatArray) -> float:
    """Return the largest gap in pixels between a mask's bounds and projected points' bounds."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    # Pixel i covers [i, i + 1), so a mask's far edge is one past its last index.
    mask_bounds = np.array([cols[0], cols[-1] + 1, rows[0], rows[-1] + 1], dtype=float)
    point_bounds = np.array(
        [pixels[:, 0].min(), pixels[:, 0].max(), pixels[:, 1].min(), pixels[:, 1].max()]
    )
    return float(np.abs(mask_bounds - point_bounds).max())


def pick_vertex(
    vertices: FloatArray, limits: dict[str, tuple[float, float]], direction: ArrayLike
) -> int:
    """Return the index of the extreme vertex along a direction, inside a box."""
    candidates = np.flatnonzero(in_box(vertices, limits))
    if candidates.size == 0:
        raise ValueError(f"no vertices inside {limits}")
    support = vertices[candidates] @ np.asarray(direction, dtype=float)
    return int(candidates[np.argmax(support)])


def extreme_slab(points: FloatArray, direction: ArrayLike, thickness: float) -> FloatArray:
    """Return the points within a thickness of the extreme point along a direction."""
    heights = points @ np.asarray(direction, dtype=float)
    return points[heights >= heights.max() - thickness]


def fit_circle_3d(points: FloatArray) -> tuple[FloatArray, float]:
    """Return the (centre, radius) of the least-squares circle through near-planar points."""
    mean = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - mean)
    in_plane = (points - mean) @ vt[:2].T
    design = np.column_stack((2.0 * in_plane, np.ones(len(points))))
    solution, *_ = np.linalg.lstsq(design, (in_plane**2).sum(axis=1), rcond=None)
    centre = mean + solution[:2] @ vt[:2]
    return centre, float(np.sqrt(solution[2] + solution[0] ** 2 + solution[1] ** 2))


def triangle_area(triangle: FloatArray) -> float:
    """Return the area of a triangle given as a (3, 3) array."""
    edges = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    return float(0.5 * np.linalg.norm(edges))


def symmetry_residuals(points: FloatArray) -> tuple[float, float]:
    """Return the smallest residuals of any non-identity map of the set onto itself.

    Maps the three most spread points onto every ordered triple with the best rotation
    or reflection, and scores the worst nearest-neighbour distance of the whole set.
    Returns (rotation residual, reflection residual) in metres. A rotation residual well
    above the keypoint localisation error means the set fixes the pose uniquely.
    """
    triples = itertools.combinations(range(len(points)), 3)
    anchors = list(max(triples, key=lambda t: triangle_area(points[list(t)])))
    anchor_mean = points[anchors].mean(axis=0)
    centred = points[anchors] - anchor_mean
    best = {1: np.inf, -1: np.inf}
    for images in itertools.permutations(range(len(points)), 3):
        image_mean = points[list(images)].mean(axis=0)
        u, _, vt = np.linalg.svd(centred.T @ (points[list(images)] - image_mean))
        for sign in (1, -1):
            d = np.diag([1.0, 1.0, sign * np.sign(np.linalg.det(vt.T @ u.T))])
            mapped = (points - anchor_mean) @ (vt.T @ d @ u.T).T + image_mean
            distances = np.linalg.norm(mapped[:, None] - points[None], axis=2)
            if sign == 1 and np.array_equal(distances.argmin(axis=1), np.arange(len(points))):
                continue
            best[sign] = min(best[sign], float(distances.min(axis=1).max()))
    return best[1], best[-1]
