"""Characterize the 7c perception by range, and check the renderer against the training data's (7c note, 2, 5, 6.2).

    .venv/bin/python -m gnc.perception_bench range --frames 200
    .venv/bin/python -m gnc.perception_bench equivalence --poses 50

`range`: frames at fixed ranges with a random attitude, the target near the boresight (as in the
approach), the dataset's Sun model (blender/sampling.py, 10% back-lit) and a new star background per
frame; YOLO and the frozen PnP; per range the detection and solve rates, the gross share (attitude
> 10 deg or position > 5% of range) and the errors of the rest. The start-range rule of the note:
the farthest range with gross < 5% and median attitude error < 5 deg, capped at 40 m.

`equivalence` (GNC-SW-03): the same poses rendered with the training data's CPU denoiser and with the
7c GPU denoiser; pixel difference on the target and the keypoint error of YOLO on both. Passes when
the median keypoint-error difference is within 0.2 px.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from filter import mekf
from gnc import perception
from gnc.config import CONFIG_DIR, ROOT, load_yaml
from gnc.navigation import load_keypoints
from pose.attitude import beta_to_dcm, dcm_to_beta, random_beta
from pose.camera import body_to_camera, project_points
from pose.pnp_ransac import solve_pose

OUT = ROOT / "results" / "gnc" / "perception_7c"
FIGURES = ROOT / "results" / "figures" / "gnc_7c"
RANGES_M = (13.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0)
GROSS_LIMIT = 0.05
ATTITUDE_LIMIT_DEG = 5.0
RANGE_CAP_M = 40.0
KEYPOINT_TOLERANCE_PX = 0.2


def pose_near_boresight(rng: np.random.Generator, range_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a random attitude and a position on the boresight within about 1 deg, at the range."""
    offset = rng.normal(0.0, 0.01, 2)
    direction = np.array([offset[0], offset[1], 1.0])
    return random_beta(rng), range_m * direction / np.linalg.norm(direction)


def frame(cfg: dict[str, Any], points_b: np.ndarray, beta: np.ndarray, r_c: np.ndarray, rng: np.random.Generator, seed: int) -> dict[str, Any]:
    """Render, detect and solve one frame; return its errors against the truth."""
    mods = perception._blender_modules()  # noqa: SLF001  (the bench uses the same scene as the loop)
    r = perception.renderer(cfg["renderer"])
    sun = mods["sampling"].sample_sun(rng)
    dcm_bc = beta_to_dcm(beta)
    rgba = perception.render_rgba(r, dcm_bc, r_c, sun.direction_c, sun.strength, sun.ambient, seed)
    background = mods["compositing"].space_background(rng, r.height, r.width)
    image = perception.image_uint8(rgba, background, rng)
    found = perception.detect(perception.detector(cfg["detector"]), image)
    out: dict[str, Any] = {"back_lit": bool(sun.back_lit), "detected": found is not None, "solved": False}
    if found is None:
        return out
    uv, conf, box = found
    truth_uv = project_points(r.k_matrix, body_to_camera(points_b, dcm_bc, r_c))
    good = conf > 0.5
    out["keypoint_px"] = float(np.median(np.linalg.norm(uv[good] - truth_uv[good], axis=1))) if good.any() else float("nan")
    diagonal = float(np.hypot(box[2] - box[0], box[3] - box[1]))
    d = perception.detector(cfg["detector"])
    result = solve_pose(points_b, uv, conf, r.k_matrix, diagonal, d.threshold_mode, d.min_inliers, np.random.default_rng(d.ransac_seed))
    if not result.success:
        return out
    error = np.r_[mekf.attitude_error(dcm_to_beta(result.dcm_bc), beta), result.r_c - r_c]
    range_m = float(np.linalg.norm(r_c))
    out.update(
        solved=True,
        attitude_deg=float(np.rad2deg(np.linalg.norm(error[:3]))),
        boresight=float(error[5] / range_m),
        lateral=float(np.hypot(error[3], error[4]) / range_m / np.sqrt(2.0)),
        bearing_deg=float(np.rad2deg(np.arccos(np.clip(result.r_c @ r_c / np.linalg.norm(result.r_c) / range_m, -1.0, 1.0)))),
    )
    out["gross"] = bool(out["attitude_deg"] > perception.GROSS_ATTITUDE_DEG or np.linalg.norm(error[3:]) > perception.GROSS_RANGE_FRACTION * range_m)
    return out


def characterize(cfg: dict[str, Any], frames: int, seed: int = 7100) -> dict[str, Any]:
    """Run the range sweep and apply the start-range rule."""
    points_b = load_keypoints()
    rng = np.random.default_rng(seed)
    rows = {}
    index = 0
    for range_m in RANGES_M:
        outs = []
        for _ in range(frames):
            beta, r_c = pose_near_boresight(rng, range_m)
            outs.append(frame(cfg, points_b, beta, r_c, rng, index))
            index += 1
        solved = [o for o in outs if o["solved"]]
        clean = [o for o in solved if not o["gross"]]

        def rms(key: str) -> float:
            return float(np.sqrt(np.mean([o[key] ** 2 for o in clean]))) if clean else float("nan")

        rows[range_m] = {
            "frames": frames, "detected": sum(o["detected"] for o in outs), "solved": len(solved),
            "gross_share": (len(solved) - len(clean)) / max(1, len(solved)),
            "attitude_median_deg": float(np.median([o["attitude_deg"] for o in solved])) if solved else float("nan"),
            "attitude_rms_deg": rms("attitude_deg"), "boresight_rms": rms("boresight"), "lateral_rms": rms("lateral"),
            "boresight_mean": float(np.mean([o["boresight"] for o in clean])) if clean else float("nan"),
            "bearing_median_deg": float(np.median([o["bearing_deg"] for o in solved])) if solved else float("nan"),
            "keypoint_median_px": float(np.nanmedian([o.get("keypoint_px", np.nan) for o in outs if o["detected"]])),
            "back_lit_frames": sum(o["back_lit"] for o in outs),
        }
        print(range_m, json.dumps(rows[range_m]), flush=True)
    usable = [r for r, v in rows.items() if v["gross_share"] < GROSS_LIMIT and v["attitude_median_deg"] < ATTITUDE_LIMIT_DEG]
    contiguous = 0.0
    for range_m in RANGES_M:  # the farthest range up to which every range passes
        if range_m in usable:
            contiguous = range_m
        else:
            break
    return {"rows": rows, "rule_range_m": contiguous, "start_range_m": min(contiguous, RANGE_CAP_M)}


def equivalence(cfg: dict[str, Any], poses: int, seed: int = 7200) -> dict[str, Any]:
    """GNC-SW-03: training renderer (CPU denoise) against the 7c renderer (GPU denoise), same poses and seeds."""
    points_b = load_keypoints()
    r = perception.renderer(cfg["renderer"])
    mods = perception._blender_modules()  # noqa: SLF001
    d = perception.detector(cfg["detector"])
    rng = np.random.default_rng(seed)
    pixel, keypoint = [], []
    for i in range(poses):
        beta, r_c = pose_near_boresight(rng, float(rng.uniform(13.0, 40.0)))
        sun = mods["sampling"].sample_sun(rng)
        background = mods["compositing"].space_background(rng, r.height, r.width)
        noise_seed = int(rng.integers(1 << 30))
        truth_uv = project_points(r.k_matrix, body_to_camera(points_b, beta_to_dcm(beta), r_c))
        images, errors = [], []
        for gpu in (False, True):
            r.scene.cycles.denoising_use_gpu = gpu
            rgba = perception.render_rgba(r, beta_to_dcm(beta), r_c, sun.direction_c, sun.strength, sun.ambient, i)
            images.append(rgba)
            image = perception.image_uint8(rgba, background, np.random.default_rng(noise_seed))
            found = perception.detect(d, image)
            if found is None:
                errors.append(np.nan)
                continue
            uv, conf, _ = found
            good = conf > 0.5
            errors.append(float(np.median(np.linalg.norm(uv[good] - truth_uv[good], axis=1))) if good.any() else np.nan)
        r.scene.cycles.denoising_use_gpu = bool(cfg["renderer"]["denoise_on_gpu"])
        mask = (images[0][..., 3] > 0.5) | (images[1][..., 3] > 0.5)
        pixel.append(float(np.abs(images[0][..., :3] - images[1][..., :3])[mask].mean() * 255.0))
        keypoint.append(errors[1] - errors[0])
    difference = float(np.nanmedian(np.abs(keypoint)))
    return {"poses": poses, "pixel_mean_abs_grey": float(np.mean(pixel)), "pixel_worst_pose_grey": float(np.max(pixel)),
            "keypoint_abs_diff_median_px": difference, "keypoint_diff_mean_px": float(np.nanmean(keypoint)),
            "tolerance_px": KEYPOINT_TOLERANCE_PX, "passes": bool(difference <= KEYPOINT_TOLERANCE_PX)}


def range_table(result: dict[str, Any]) -> str:
    """Return the Markdown table of the range sweep."""
    lines = ["| Range | detected | solved | gross | attitude median / RMS | boresight RMS (bias) | lateral RMS | bearing median | keypoint median |",
             "|---|---|---|---|---|---|---|---|---|"]
    for range_m, v in result["rows"].items():
        lines.append(
            f"| {float(range_m):.0f} m | {v['detected']}/{v['frames']} | {v['solved']}/{v['frames']} | {100 * v['gross_share']:.1f}% | "
            f"{v['attitude_median_deg']:.2f} / {v['attitude_rms_deg']:.2f} deg | {100 * v['boresight_rms']:.2f}% ({100 * v['boresight_mean']:+.2f}%) | "
            f"{100 * v['lateral_rms']:.3f}% | {v['bearing_median_deg']:.3f} deg | {v['keypoint_median_px']:.2f} px |")
    lines.append("")
    lines.append(f"Rule (gross < 5%, median attitude < 5 deg, every range up to it): {result['rule_range_m']:.0f} m; start range with the 40 m cap: **{result['start_range_m']:.0f} m**.")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run one of the two checks and write its results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("check", choices=("range", "equivalence"))
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--poses", type=int, default=50)
    args = parser.parse_args()
    cfg = load_yaml(CONFIG_DIR / "perception.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.check == "range":
        result = characterize(cfg, args.frames)
        (OUT / "range.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        (FIGURES / "perception_range.md").write_text(range_table(result), encoding="utf-8")
        print(range_table(result))
    else:
        result = equivalence(cfg, args.poses)
        (OUT / "equivalence.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        (FIGURES / "render_equivalence.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
