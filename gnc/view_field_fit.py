"""Fit and validate the 7d view-field generator against the 7c rendered runs (docs/gnc_7d_design.md, 3.2).

    .venv/bin/python -m gnc.view_field_fit build            # field from the sweep -> results/gnc/view_sweep/field.npz
    .venv/bin/python -m gnc.view_field_fit fit              # a and tau on the 7c tuning runs (6000-6005)
    .venv/bin/python -m gnc.view_field_fit validate         # acceptance on the 7c held-out runs

`fit` normalises each rendered frame's raw PnP error by the field at the frame's true geometry,
(error - mean) / scatter, and fits the pooled autocorrelation of that residual with the 7c estimator:
its correlated fraction gives a = 1 - fraction and its time constant gives tau. The 7c tuning logs
predate the true-pose columns, so their roll is unknown: the field is averaged over roll and only the
roll-invariant components (attitude in B, boresight) are used.

`validate` replays the generator along each held-out run's recorded geometry and compares the 7c
statistics with the acceptance rule fixed in the note: tau within a factor 2, correlated fraction
within 0.1, dropout lengths' 90th percentile within a factor 2, and a no-solution share >= 0.5 at the
views where 6104 and 6107 lost the solution.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from gnc import view_field as vf
from gnc import view_sweep as vs
from gnc.config import ROOT
from gnc.error_model_7c import fit_time_structure

FloatArray = NDArray[np.float64]
RESULTS = ROOT / "results" / "gnc"
FIELD_PATH = vs.OUT / "field.npz"
FIT_PATH = RESULTS / "view_field_fit.json"
TUNING_SETS = ("tuning_7c_spin0", "tuning_7c_spin2_r2")
HELDOUT_SETS = ("heldout_7c_spin0", "heldout_7c_spin2", "heldout_7c_backlit")
DT = 0.1
DROPOUT_WINDOWS = {("heldout_7c_spin0", 6104): (556.0, 599.5), ("heldout_7c_spin0", 6107): (874.5, 909.7)}
ACCEPT = {"tau_factor": 2.0, "fraction_difference": 0.1, "dropout_p90_factor": 2.0, "dropout_share": 0.5}


def samples_from_sweep(directory: Path = vs.OUT) -> dict[str, FloatArray]:
    """Read every sweep shard and return the arrays `view_field.build` takes."""
    table = pl.concat([pl.read_parquet(p) for p in sorted(directory.glob("shard_*.parquet"))], how="diagonal_relaxed")
    view = table.select(["view_x", "view_y", "view_z"]).to_numpy()
    roll, range_m = table["roll"].to_numpy(), table["range_m"].to_numpy()
    raw = table.select([f"err_{i}" for i in range(6)]).to_numpy()
    error = np.array([vf.normalised_error(e, r, m) if np.all(np.isfinite(e)) else np.full(6, np.nan) for e, r, m in zip(raw, roll, range_m, strict=True)])
    confident = np.sum(np.nan_to_num(table.select([f"conf_{i}" for i in range(11)]).to_numpy()) > 0.5, axis=1)
    solved = table["solved"].to_numpy().astype(bool)
    degraded = table["detected"].to_numpy().astype(bool) & ~solved & np.isin(confident, [4, 5])
    return {"view": view, "roll": roll, "range_m": range_m, "solved": solved,
            "gross": table["gross"].to_numpy().astype(bool), "error": error, "degraded": degraded}


def build_field() -> vf.ViewField:
    """Build the field on the sweep's own grid and save it."""
    rolls = 2.0 * np.pi * (np.arange(vs.ROLLS) + 0.5) / vs.ROLLS
    f = vf.build(samples_from_sweep(), vs.fibonacci_sphere(vs.DIRECTIONS), rolls, np.asarray(vs.RANGES_M))
    vf.save(f, FIELD_PATH)
    return f


def run_frames(run_dir: Path) -> dict[str, FloatArray]:
    """Return one rendered run's frames: time, geometry (view, roll, range), measured flag, raw error, mode."""
    from pose.attitude import beta_to_dcm  # noqa: PLC0415

    f = pl.read_parquet(run_dir / "log.parquet").filter(pl.col("keypoints_confident").is_not_null())
    error = f.select([f"meas_err_{a}" for a in ("ax", "ay", "az", "x", "y", "z")]).to_numpy()
    if "true_beta_BC_0" not in f.columns:  # 7c tuning logs predate the true-pose columns: no roll
        views = f.select([f"view_B_{a}" for a in "xyz"]).to_numpy()
        return {"t": f["t"].to_numpy(), "view": views, "roll": np.full(len(f), np.nan), "range_m": f["range_m"].to_numpy(),
                "measured": f["nav_measured"].to_numpy().astype(bool), "error": error, "mode": f["mode"].to_numpy()}
    beta = f.select([f"true_beta_BC_{i}" for i in range(4)]).to_numpy()
    r_c = f.select([f"true_r_C_{a}" for a in "xyz"]).to_numpy()
    views, rolls = zip(*(vs.view_and_roll(beta_to_dcm(b), r) for b, r in zip(beta, r_c, strict=True)), strict=True)
    return {"t": f["t"].to_numpy(), "view": np.asarray(views), "roll": np.asarray(rolls), "range_m": np.linalg.norm(r_c, axis=1),
            "measured": f["nav_measured"].to_numpy().astype(bool), "error": error, "mode": f["mode"].to_numpy()}


def residuals(f: vf.ViewField, frames: dict[str, FloatArray]) -> FloatArray:
    """Return (normalised error - field mean) / field scatter per frame and component (NaN where unsolved)."""
    out = np.full((len(frames["t"]), 6), np.nan)
    for i in np.flatnonzero(frames["measured"]):
        roll = frames["roll"][i]
        known = bool(np.isfinite(roll))
        q = vf.query(f, frames["view"][i], roll if known else None, frames["range_m"][i])
        out[i] = (vf.normalised_error(frames["error"][i], roll if known else 0.0, frames["range_m"][i]) - q["mean"]) / q["scatter"]
        if not known:
            out[i, 3:5] = np.nan  # the lateral components need the roll; attitude (in B) and boresight do not
    return out


def fit(f: vf.ViewField, run_dirs: list[Path]) -> dict[str, Any]:
    """Return the generator's a and tau from the residuals of the tuning runs, per component and pooled."""
    per_component = []
    series = [residuals(f, run_frames(d)) for d in run_dirs]
    for c in range(6):
        per_component.append(fit_time_structure([s[:, c] for s in series]))
    fraction = float(np.nanmean([p["fraction"] for p in per_component]))  # NaN components (no roll) drop out
    tau = float(np.nanmedian([p["tau_s"] for p in per_component]))
    return {"white_fraction": float(np.clip(1.0 - fraction, 0.0, 1.0)), "tau_s": tau, "per_component": per_component, "runs": [str(d) for d in run_dirs]}


def generated_series(f: vf.ViewField, frames: dict[str, FloatArray], white_fraction: float, tau_s: float, seed: int,
                     threshold_tau_s: float | None = None) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Replay the generator along a run's recorded geometry; return its errors and its measured flags."""
    rng = np.random.default_rng([seed, 9])
    state = vf.new_state(rng, white_fraction, tau_s, threshold_tau_s)
    errors = np.full((len(frames["t"]), 6), np.nan)
    measured = np.zeros(len(frames["t"]), dtype=bool)
    for i in range(len(frames["t"])):
        roll = frames["roll"][i] if np.isfinite(frames["roll"][i]) else None
        kind, e = vf.draw(f, state, rng, DT, frames["view"][i], roll, frames["range_m"][i])
        measured[i] = kind != "failed"
        errors[i] = e
    return errors, measured


def dropout_lengths_s(measured: NDArray[np.bool_], modes: NDArray[np.str_]) -> list[float]:
    """Return the lengths of the runs of unsolved frames that start before any abort, in seconds."""
    out, start = [], None
    for i, ok in enumerate(np.r_[measured, True]):
        if not ok and start is None and (i >= len(modes) or modes[i] != "ABORT"):
            start = i
        if ok and start is not None:
            out.append((i - start) * DT)
            start = None
    return out


def statistics(errors: list[FloatArray], measured: list[NDArray[np.bool_]], modes: list[NDArray[np.str_]], ranges: list[FloatArray]) -> dict[str, float]:
    """Return the 7c statistics of a set of runs: time structure of the boresight error, dropout p90 and longest."""
    boresight = [e[:, 5] / r for e, r in zip(errors, ranges, strict=True)]
    time = fit_time_structure(boresight)
    lengths = [x for m, md in zip(measured, modes, strict=True) for x in dropout_lengths_s(m, md)]
    return {"tau_s": time["tau_s"], "fraction": time["fraction"], "lag1": time["lag1"],
            "dropout_p90_s": float(np.percentile(lengths, 90)) if lengths else 0.0, "dropout_longest_s": float(max(lengths, default=0.0))}


THRESHOLD_TAUS_S = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def fit_threshold(f: vf.ViewField, params: dict[str, Any], run_dirs: list[Path], seed: int = 8300) -> dict[str, Any]:
    """Return the failure threshold's time constant (revision 3) fitted on the tuning runs.

    Rule, fixed before it ran: the grid value whose generated dropout p90 is closest, in log ratio, to the
    tuning runs' rendered dropout p90 (dropouts that start before any abort)."""
    frames = [run_frames(d) for d in run_dirs]
    lengths = [x for fr in frames for x in dropout_lengths_s(fr["measured"], fr["mode"])]
    rendered = float(np.percentile(lengths, 90)) if lengths else 0.0
    table = {}
    for tau_u in THRESHOLD_TAUS_S:
        generated = [generated_series(f, fr, params["white_fraction"], params["tau_s"], seed + i, tau_u)[1] for i, fr in enumerate(frames)]
        lens = [x for g, fr in zip(generated, frames, strict=True) for x in dropout_lengths_s(g, fr["mode"])]
        table[tau_u] = float(np.percentile(lens, 90)) if lens else 0.0
    best = min(table, key=lambda k: abs(np.log(max(table[k], 0.05) / max(rendered, 0.05))))
    return {"threshold_tau_s": best, "rendered_dropout_p90_s": rendered, "generated_p90_by_tau_s": table}


def validate(f: vf.ViewField, params: dict[str, Any], seed: int = 8100) -> dict[str, Any]:
    """Compare the generator with each held-out set and check the two spin-0 dropout views; return the verdicts."""
    out: dict[str, Any] = {"params": {k: params.get(k) for k in ("white_fraction", "tau_s", "threshold_tau_s")}, "sets": {}, "dropout_views": {}}
    for name in HELDOUT_SETS:
        runs = sorted((RESULTS / name).glob("seed_*"))
        frames = [run_frames(d) for d in runs]
        rendered = statistics([fr["error"] for fr in frames], [fr["measured"] for fr in frames], [fr["mode"] for fr in frames], [fr["range_m"] for fr in frames])
        generated = [generated_series(f, fr, params["white_fraction"], params["tau_s"], seed + i, params.get("threshold_tau_s")) for i, fr in enumerate(frames)]
        model = statistics([g[0] for g in generated], [g[1] for g in generated], [fr["mode"] for fr in frames], [fr["range_m"] for fr in frames])
        verdict = {
            "tau": bool(1.0 / ACCEPT["tau_factor"] <= model["tau_s"] / rendered["tau_s"] <= ACCEPT["tau_factor"]),
            "fraction": bool(abs(model["fraction"] - rendered["fraction"]) <= ACCEPT["fraction_difference"]),
            "dropout_p90": bool(rendered["dropout_p90_s"] == 0.0 and model["dropout_p90_s"] == 0.0
                                or 0.0 < model["dropout_p90_s"] and 1.0 / ACCEPT["dropout_p90_factor"] <= model["dropout_p90_s"] / max(rendered["dropout_p90_s"], 1e-9) <= ACCEPT["dropout_p90_factor"]),
        }
        out["sets"][name] = {"rendered": rendered, "generator": model, "pass": verdict}
        for (set_name, seed_id), (t0, t1) in DROPOUT_WINDOWS.items():
            if set_name != name:
                continue
            fr = run_frames(RESULTS / name / f"seed_{seed_id}")
            window = (fr["t"] >= t0) & (fr["t"] <= t1)
            shares = [vf.query(f, fr["view"][i], fr["roll"][i], fr["range_m"][i])["fail_share"] for i in np.flatnonzero(window)]
            share = float(np.nanmedian(shares))
            out["dropout_views"][f"{set_name}/{seed_id}"] = {"median_fail_share": share, "pass": bool(share >= ACCEPT["dropout_share"])}
    out["pass"] = bool(all(all(s["pass"].values()) for s in out["sets"].values()) and all(v["pass"] for v in out["dropout_views"].values()))
    return out


def main() -> None:
    """Command line: build, fit or validate."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build", "fit", "validate"))
    args = parser.parse_args()
    if args.command == "build":
        f = build_field()
        print(json.dumps({"nodes": int(f.weight.size), "empty_nodes": int(np.sum(~np.isfinite(f.weight))), "mean_fail_share": float(np.nanmean(f.fail_share))}, indent=1))
        return
    f = vf.load(FIELD_PATH)
    if args.command == "fit":
        runs = [d for s in TUNING_SETS for d in sorted((RESULTS / s).glob("seed_*"))]
        params = fit(f, runs)
        params.update(fit_threshold(f, params, runs))
        FIT_PATH.write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(json.dumps({k: params[k] for k in ("white_fraction", "tau_s", "threshold_tau_s", "rendered_dropout_p90_s", "generated_p90_by_tau_s")}, indent=1))
        return
    result = validate(f, json.loads(FIT_PATH.read_text(encoding="utf-8")))
    (RESULTS / "view_field_validation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
