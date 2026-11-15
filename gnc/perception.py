"""Rendered perception for Phase 7c: Blender -> YOLO -> PnP in the loop (docs/gnc_7c_design.md, 3).

Each frame is made exactly as the training data was (blender/render_dataset.py): Cycles RGBA through a
PNG, composited over a star background, blurred and noised (blender/compositing.py), written as an
8-bit image; here the 8-bit image stays in memory and goes straight to the frozen YOLO weights, then
to the frozen PnP setting with the calibrated R. The output is the 7b `PnpMeasurement`, so navigation
does not know where its measurements come from.

Blender (bpy), torch and ultralytics are imported only when a renderer or detector is built, so the
rest of gnc/ and its tests run without them. One Blender scene and one YOLO model are kept per
process and reused across runs.
"""

import hashlib
import json
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from filter import mekf
from gnc.config import ROOT, load_yaml
from gnc.measurement_model import PnpMeasurement
from pose.attitude import beta_to_dcm, dcm_to_beta
from pose.camera import body_to_camera, in_frame, intrinsics_from_blender, project_points
from pose.pnp_ransac import solve_pose

FloatArray = NDArray[np.float64]
BLENDER_DIR = ROOT / "blender"
PIXEL_CENTRE_OFFSET = 0.5  # YOLO predicts in corner-origin pixels (pose/eval_keypoints.py)
GROSS_ATTITUDE_DEG = 10.0  # the Phase 4 / Phase 6 gross definition, for the logs only
GROSS_RANGE_FRACTION = 0.05
_CACHE: dict[str, Any] = {}


def _blender_modules() -> dict[str, Any]:
    """Import the Phase 2 Blender helpers once per process."""
    if "blender" not in _CACHE:
        if str(BLENDER_DIR) not in sys.path:
            sys.path.insert(0, str(BLENDER_DIR))
        import bpy  # noqa: PLC0415
        import compositing  # noqa: PLC0415
        import render_dataset  # noqa: PLC0415
        import sampling  # noqa: PLC0415
        import scene  # noqa: PLC0415

        _CACHE["blender"] = {"bpy": bpy, "compositing": compositing, "render": render_dataset, "sampling": sampling, "scene": scene}
    return _CACHE["blender"]


@dataclass
class Renderer:
    """The Blender scene of the CloudSat model with the 7c render settings."""

    scene: Any
    camera: Any
    sun_object: Any
    ambient: Any
    origin: FloatArray
    k_matrix: FloatArray
    width: int
    height: int
    temporary: Path


def renderer(cfg: dict[str, Any]) -> Renderer:
    """Return this process's renderer, building the scene on first use."""
    if "renderer" in _CACHE:
        return _CACHE["renderer"]
    mods = _blender_modules()
    bpy, rd, sc = mods["bpy"], mods["render"], mods["scene"]
    objects = sc.load_model()
    origin = sc.bus_origin(sc.world_vertices(next(o for o in objects if o.name == "BUS")))
    scene, camera, sun_object, ambient = rd.setup_scene(cfg["engine"], int(cfg["samples"]))
    scene.render.use_persistent_data = bool(cfg["persistent_data"])
    if int(cfg.get("threads", 0)) > 0:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = int(cfg["threads"])
    if cfg["denoise_on_gpu"]:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = cfg["compute_device_type"]
        prefs.get_devices()
        for device in prefs.devices:
            device.use = device.type == cfg["compute_device_type"]
        scene.cycles.denoising_use_gpu = True
    k = intrinsics_from_blender(rd.LENS_MM, rd.SENSOR_WIDTH_MM, rd.WIDTH, rd.HEIGHT)
    temporary = Path(tempfile.mkdtemp(prefix="gnc7c_")) / "render.png"
    _CACHE["renderer"] = Renderer(scene, camera, sun_object, ambient, origin, k, rd.WIDTH, rd.HEIGHT, temporary)
    return _CACHE["renderer"]


def render_rgba(r: Renderer, dcm_bc: FloatArray, r_c: FloatArray, sun_c: FloatArray, strength: float, ambient: float, seed: int) -> FloatArray:
    """Render the model at a relative pose with a Sun direction in C; return RGBA floats in [0, 1]."""
    mods = _blender_modules()
    rd, sampling = mods["render"], mods["sampling"]
    sun = sampling.Sun(np.asarray(sun_c, dtype=float) / np.linalg.norm(sun_c), float(strength), float(ambient), False)
    rd.place_camera(r.camera, dcm_bc, r_c, r.origin)
    rd.place_sun(r.sun_object, r.ambient, sun, dcm_bc)
    mods["bpy"].context.view_layer.update()
    r.scene.cycles.seed = int(seed)
    return rd.render_rgba(r.scene, r.temporary)


def image_uint8(rgba: FloatArray, background: FloatArray, rng: np.random.Generator) -> NDArray[np.uint8]:
    """Return the BGR 8-bit image the training pipeline would have written (render_dataset.write_image)."""
    comp = _blender_modules()["compositing"]
    rgb = comp.apply_sensor_effects(comp.composite(rgba, background), rng)
    return (rgb[..., ::-1] * 255.0 + 0.5).astype(np.uint8)


def file_sha256(path: Path) -> str:
    """Return the sha256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Detector:
    """The frozen YOLO model and the frozen PnP settings."""

    model: Any
    detection_conf: float
    imgsz: int
    device: str
    threshold_mode: str
    min_inliers: int
    ransac_seed: int


def detector(cfg: dict[str, Any]) -> Detector:
    """Return this process's detector, loading the weights on first use after checking their hash."""
    if "detector" in _CACHE:
        return _CACHE["detector"]
    final = load_yaml(ROOT / cfg["final_config"])
    weights = ROOT / final["weights"]["path"]
    if file_sha256(weights) != final["weights"]["sha256"]:
        raise ValueError(f"{weights} does not match the sha256 frozen in {cfg['final_config']}")
    from ultralytics import YOLO  # noqa: PLC0415

    model = YOLO(str(weights))
    _CACHE["detector"] = Detector(
        model, float(final["weights"]["detection_conf"]), int(final["weights"]["imgsz"]), str(cfg["device"]),
        str(final["pnp"]["threshold_mode"]), int(final["pnp"]["min_inliers"]), int(final["pnp"]["ransac_seed"]),
    )
    return _CACHE["detector"]


def detect(d: Detector, image_bgr: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray, FloatArray] | None:
    """Return (keypoints in OpenCV pixels, confidences, box) of the one detection, or None."""
    result = d.model.predict(source=image_bgr, imgsz=d.imgsz, conf=d.detection_conf, max_det=1, verbose=False, device=d.device)[0]
    if not len(result.boxes):
        return None
    uv = result.keypoints.xy[0].cpu().numpy().astype(float) - PIXEL_CENTRE_OFFSET
    conf = result.keypoints.conf[0].cpu().numpy().astype(float)
    box = result.boxes.xyxy[0].cpu().numpy().astype(float) - PIXEL_CENTRE_OFFSET
    return uv, conf, box


@dataclass
class FrameRecord:
    """What the perception saw on one frame, beyond the measurement, for the logs."""

    detected: bool
    keypoints_confident: int
    back_lit: bool
    raw_nees: float
    total_s: float = 0.0  # the whole observe call, rendering included
    render_s: float = 0.0  # Blender, compositing and sensor effects: the camera's stand-in, not flight software
    detect_s: float = 0.0  # YOLO (GNC-PERF-01)
    pnp_s: float = 0.0  # PnP (GNC-PERF-01)
    uv: FloatArray | None = None  # 7d: the detected keypoints (OpenCV pixels) for the flip hypothesis and the degraded mode
    conf: FloatArray | None = None
    inliers: NDArray[np.bool_] | None = None  # the frozen PnP's final inlier set (all False if it failed)
    box_diagonal_px: float = float("nan")


@dataclass
class RenderedCamera:
    """One run's camera: its lighting draws, star background, seeds and frame counter."""

    render_cfg: dict[str, Any]
    detector_cfg: dict[str, Any]
    points_b: FloatArray
    strength: float
    ambient: float
    background: FloatArray
    run_seed: int
    back_lit_cone_deg: float
    attitude_inflation: float
    position_inflation: float
    report_inflated_r: bool
    keep_every: int
    frames_dir: Path | None
    frame: int = 0
    last: FrameRecord = field(default_factory=lambda: FrameRecord(False, 0, False, float("nan")))


def from_config(perception: dict[str, Any], errors: dict[str, Any], points_b: FloatArray, run_seed: int, frames_dir: Path | None = None) -> RenderedCamera:
    """Build one run's camera; the lighting draws use their own random stream (design note, section 11)."""
    rng = np.random.default_rng([run_seed, 7])
    lighting_cfg = perception["lighting"]
    comp = _blender_modules()["compositing"]
    r = renderer(perception["renderer"])
    lit = errors["lighting"]
    return RenderedCamera(
        render_cfg=perception["renderer"],
        detector_cfg=perception["detector"],
        points_b=np.asarray(points_b, dtype=float),
        strength=float(rng.uniform(*lighting_cfg["sun_strength"])),
        ambient=float(rng.uniform(*lighting_cfg["ambient"])),
        background=comp.space_background(rng, r.height, r.width),
        run_seed=int(run_seed),
        back_lit_cone_deg=float(lighting_cfg["back_lit_cone_deg"]),
        attitude_inflation=float(lit["attitude_inflation"]),
        position_inflation=float(lit["position_inflation"]),
        report_inflated_r=bool(lit["report_inflated_r"]),
        keep_every=int(perception["frames"]["keep_every"]),
        frames_dir=frames_dir,
    )


def reported_r(camera: RenderedCamera, covariance: FloatArray, back_lit: bool) -> FloatArray:
    """Return the R handed to the filters: the calibrated R, inflated on back-lit frames (7b review D3)."""
    if not (back_lit and camera.report_inflated_r):
        return covariance
    scales = np.r_[np.full(3, np.sqrt(camera.attitude_inflation)), np.full(3, np.sqrt(camera.position_inflation))]
    return covariance * np.outer(scales, scales)


def observe(camera: RenderedCamera, t: float, beta_bc: FloatArray, r_c: FloatArray, sun_c: FloatArray, eclipse: bool) -> PnpMeasurement:
    """Render the frame for the true pose, detect, solve PnP; return the measurement."""
    start = time.perf_counter()
    camera.frame += 1
    dcm_bc = beta_to_dcm(beta_bc)
    r = renderer(camera.render_cfg)
    pixels = project_points(r.k_matrix, body_to_camera(camera.points_b, dcm_bc, r_c))
    in_view = int(in_frame(pixels, r.width, r.height).sum())
    blank = np.full(6, np.nan)
    back_lit = bool(sun_c[2] >= np.cos(np.deg2rad(camera.back_lit_cone_deg)) * np.linalg.norm(sun_c))
    camera.last = FrameRecord(False, 0, back_lit, float("nan"))
    if eclipse:  # no Sun: nothing to see (7c scenarios avoid it; 7d handles it)
        return PnpMeasurement(t, None, None, None, False, "failed", blank, in_view)
    rgba = render_rgba(r, dcm_bc, r_c, sun_c, camera.strength, camera.ambient, camera.frame)
    image = image_uint8(rgba, camera.background, np.random.default_rng([camera.run_seed, camera.frame]))
    camera.last.render_s = time.perf_counter() - start
    if camera.frames_dir is not None and camera.keep_every > 0 and camera.frame % camera.keep_every == 0:
        import cv2  # noqa: PLC0415

        camera.frames_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(camera.frames_dir / f"{camera.frame:06d}.png"), image)
    d = detector(camera.detector_cfg)
    t_detect = time.perf_counter()
    found = detect(d, image)
    detect_s = time.perf_counter() - t_detect
    render_s = camera.last.render_s
    if found is None:
        camera.last = FrameRecord(False, 0, back_lit, float("nan"), time.perf_counter() - start, render_s, detect_s, 0.0)
        return PnpMeasurement(t, None, None, None, False, "failed", blank, in_view)
    uv, conf, box = found
    diagonal = float(np.hypot(box[2] - box[0], box[3] - box[1]))
    t_pnp = time.perf_counter()
    result = solve_pose(camera.points_b, uv, conf, r.k_matrix, diagonal, d.threshold_mode, d.min_inliers, np.random.default_rng(d.ransac_seed))
    pnp_s = time.perf_counter() - t_pnp
    camera.last = FrameRecord(True, int((conf > 0.5).sum()), back_lit, float("nan"), time.perf_counter() - start, render_s, detect_s, pnp_s,
                              uv, conf, result.inliers.copy(), diagonal)
    if not result.success:
        return PnpMeasurement(t, None, None, None, False, "failed", blank, in_view)
    beta_m = dcm_to_beta(result.dcm_bc)
    error = np.r_[mekf.attitude_error(beta_m, beta_bc), result.r_c - r_c]
    covariance = reported_r(camera, result.covariance, back_lit)
    camera.last.raw_nees = float(error @ np.linalg.solve(result.covariance, error))
    gross = np.rad2deg(np.linalg.norm(error[:3])) > GROSS_ATTITUDE_DEG or np.linalg.norm(error[3:]) > GROSS_RANGE_FRACTION * np.linalg.norm(r_c)
    return PnpMeasurement(t, beta_m, result.r_c.copy(), covariance, True, "gross" if gross else "ok", error, in_view)


def frames_metadata(camera: RenderedCamera) -> dict[str, Any]:
    """Return the run's lighting draws, for the run directory."""
    return {"sun_strength": camera.strength, "ambient": camera.ambient, "run_seed": camera.run_seed}


def write_metadata(camera: RenderedCamera, path: Path) -> None:
    """Write the lighting draws next to the run's provenance."""
    path.write_text(json.dumps(frames_metadata(camera), indent=1), encoding="utf-8")
