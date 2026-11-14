"""Measure the PnP error structure in closed-loop logs and compare it with the 7b model (7c note, 4).

    .venv/bin/python -m gnc.error_model_7c --runs results/gnc/tuning_7c_spin0 results/gnc/tuning_7c_spin2

Works on rendered and synthetic logs alike (the paired runs), from the columns the navigation logs
every frame: the raw error (meas_err_*), its NEES against the reported R, the viewing direction in B,
the range, the lighting flags and the frame outcome. Estimators:

- fractions and bias: RMS and mean of the boresight and lateral errors over range, per range band;
- time structure: the autocorrelation of each run's normalised boresight error at lags 1-30 frames,
  fitted with f exp(-k dt / tau) (a first-order Gauss-Markov part f plus white noise);
- orientation dependence f_o: per run and component, the share of variance explained by the real
  spherical harmonics of degree <= 2 of the viewing direction (gnc/measurement_model.harmonics);
  only runs whose viewing direction moves (a tumbling target) count;
- rates: gross (attitude > 10 deg or position > 5% of range) and failed frames per band.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from gnc.config import ROOT, load_yaml
from gnc.measurement_model import harmonics

FloatArray = NDArray[np.float64]
DT = 0.1
BANDS_M = ((12.0, 15.0), (15.0, 20.0), (20.0, 25.0), (25.0, 32.0))
MAX_LAG = 30
COLUMNS = ["t", "mode", "range_m", "nav_kind", "nav_accepted", "back_lit", "raw_nees"] + [f"meas_err_{a}" for a in ("ax", "ay", "az", "x", "y", "z")] + [f"view_B_{a}" for a in "xyz"]


def load(run_dir: Path) -> pl.DataFrame:
    """Read the error columns of one run."""
    return pl.read_parquet(run_dir / "log.parquet", columns=COLUMNS)


def fit_time_structure(series: list[FloatArray]) -> dict[str, float]:
    """Fit autocorrelation(k) = f exp(-k dt / tau), k >= 1, to the pooled autocorrelation of the series."""
    lags = np.arange(1, MAX_LAG + 1)
    acf = np.zeros(MAX_LAG)
    weight = 0
    for x in series:
        x = x[np.isfinite(x)]
        if x.size < 10 * MAX_LAG:
            continue
        x = (x - x.mean()) / x.std()
        acf += np.array([np.mean(x[k:] * x[:-k]) for k in lags]) * x.size
        weight += x.size
    if weight == 0:
        return {"lag1": float("nan"), "fraction": float("nan"), "tau_s": float("nan")}
    acf /= weight
    best = (np.inf, np.nan, np.nan)
    for tau in np.linspace(0.2, 30.0, 300):  # least squares in f for each tau
        shape = np.exp(-lags * DT / tau)
        f = float(shape @ acf / (shape @ shape))
        residual = float(np.sum((acf - f * shape) ** 2))
        if residual < best[0]:
            best = (residual, f, tau)
    return {"lag1": float(acf[0]), "fraction": float(best[1]), "tau_s": float(best[2])}


def orientation_share(errors: FloatArray, views: FloatArray) -> float:
    """Return the share of the variance of one error series explained by the degree <= 2 harmonics of the view."""
    keep = np.isfinite(errors) & np.all(np.isfinite(views), axis=1)
    if keep.sum() < 200:
        return float("nan")
    basis = np.array([harmonics(v, 9) for v in views[keep]])
    y = errors[keep] - errors[keep].mean()
    coef, *_ = np.linalg.lstsq(basis[:, 1:], y, rcond=None)  # the constant is the mean, removed above
    return float(1.0 - np.var(y - basis[:, 1:] @ coef) / np.var(y))


def view_moves(views: FloatArray) -> bool:
    """Return whether the viewing direction sweeps more than 30 deg over the run (a tumbling target)."""
    v = views[np.all(np.isfinite(views), axis=1)]
    return bool(v.size and np.degrees(np.arccos(np.clip(v @ v.mean(axis=0) / np.linalg.norm(v.mean(axis=0)), -1, 1))).max() > 30.0)


def summarise(frames: list[pl.DataFrame]) -> dict[str, Any]:
    """Return the measured error structure of a set of runs."""
    out: dict[str, Any] = {"runs": len(frames), "bands": {}}
    rows = pl.concat(frames)
    kinds = rows["nav_kind"].to_numpy()
    ranges = rows["range_m"].to_numpy()
    back_lit = rows["back_lit"].to_numpy().astype(bool)
    for lo, hi in BANDS_M:
        band = (ranges >= lo) & (ranges < hi)
        for label, light in (("normal", ~back_lit), ("back_lit", back_lit)):
            sel = band & light
            if sel.sum() < 50:
                continue
            ok = sel & (kinds == "ok")
            r = ranges[ok]
            e = {a: rows[f"meas_err_{a}"].to_numpy()[ok] for a in ("ax", "ay", "az", "x", "y", "z")}
            valid = sel & (kinds != "failed")
            out["bands"][f"{lo:g}-{hi:g} {label}"] = {
                "frames": int(sel.sum()),
                "boresight_rms": float(np.sqrt(np.mean((e["z"] / r) ** 2))),
                "boresight_bias": float(np.mean(e["z"] / r)),
                "lateral_rms": [float(np.sqrt(np.mean((e["x"] / r) ** 2))), float(np.sqrt(np.mean((e["y"] / r) ** 2)))],
                "attitude_rms_deg": float(np.degrees(np.sqrt(np.mean(e["ax"] ** 2 + e["ay"] ** 2 + e["az"] ** 2)))),
                "raw_nees_mean": float(np.nanmean(rows["raw_nees"].to_numpy()[ok])),
                "failed_share": float(np.mean(kinds[sel] == "failed")),
                "gross_share": float(np.mean(kinds[valid] == "gross")) if valid.any() else float("nan"),
            }
    out["time"] = fit_time_structure([f["meas_err_z"].to_numpy() / f["range_m"].to_numpy() for f in frames])
    shares: dict[str, list[float]] = {a: [] for a in ("ax", "ay", "az", "x", "y", "z")}
    for f in frames:
        ok = f.filter(pl.col("nav_kind") == "ok")
        views = ok.select([f"view_B_{a}" for a in "xyz"]).to_numpy()
        if not view_moves(views):
            continue
        for a in shares:
            values = ok[f"meas_err_{a}"].to_numpy()
            if a in ("x", "y", "z"):
                values = values / ok["range_m"].to_numpy()
            shares[a].append(orientation_share(values, views))
    out["orientation_share"] = {a: (float(np.nanmean(v)) if v else float("nan")) for a, v in shares.items()}
    out["orientation_runs"] = len(shares["z"])
    out["dropouts"] = dropout_summary(frames)
    return out


THRESHOLDS_S = (1.5, 3.0, 5.0, 10.0)


def episodes(kinds: NDArray[np.str_], modes: NDArray[np.str_], accepted: NDArray[np.bool_]) -> list[tuple[int, str]]:
    """Return (length in frames, mode at its end) of every run of frames without an accepted measurement."""
    out, start = [], None
    bad = ~accepted
    for i, b in enumerate(bad):
        if b and start is None:
            start = i
        if (not b or i == len(bad) - 1) and start is not None:
            end = i if not b else i + 1
            out.append((end - start, str(modes[end - 1])))
            start = None
    return out


def dropout_summary(frames: list[pl.DataFrame]) -> dict[str, Any]:
    """Dropouts (no accepted frame) by mode, and how many runs each vision-loss threshold would have
    aborted; only APPROACH and HOLD count, as in the mode manager."""
    lengths = {"INIT": [], "APPROACH": [], "HOLD": [], "ABORT": []}
    would_abort = {t: 0 for t in THRESHOLDS_S}
    for f in frames:
        eps = episodes(f["nav_kind"].to_numpy(), f["mode"].to_numpy(), f["nav_accepted"].to_numpy().astype(bool))
        for length, mode in eps:
            lengths.setdefault(mode, []).append(length)
        guided = [length for length, mode in eps if mode in ("APPROACH", "HOLD")]
        for t in THRESHOLDS_S:
            if any(length * DT >= t for length in guided):
                would_abort[t] += 1
    return {
        "runs": len(frames),
        "episodes": {m: {"count": len(v), "longest_s": DT * max(v) if v else 0.0, "over_1.5_s": sum(1 for x in v if x * DT >= 1.5)} for m, v in lengths.items()},
        "runs_aborted_by_threshold_s": {str(t): n for t, n in would_abort.items()},
    }


def model_values(errors: dict[str, Any]) -> dict[str, Any]:
    """Return the 7b model's values for the comparison table."""
    return {"tau_s": errors["time_correlation"]["tau_s"], "fraction": errors["time_correlation"]["correlated_fraction"],
            "orientation": errors["orientation_field"]["fraction"], "range_bias": errors["range_bias"]["fraction_of_range"],
            "failures": errors["failures"]["normal"], "gross": errors["outliers"]["gross"]["normal"]}


def table(measured: dict[str, dict[str, Any]], errors: dict[str, Any]) -> str:
    """Return the Markdown comparison of each measured set with the 7b model."""
    model = model_values(errors)
    names = list(measured)
    lines = ["| Quantity | 7b model | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]

    def row(label: str, model_text: str, fn) -> None:
        lines.append(f"| {label} | {model_text} | " + " | ".join(fn(measured[n]) for n in names) + " |")

    row("time constant tau", f"{model['tau_s']} s", lambda m: f"{m['time']['tau_s']:.1f} s")
    row("correlated fraction", f"{model['fraction']}", lambda m: f"{m['time']['fraction']:.2f}")
    row("lag-1 autocorrelation", "-", lambda m: f"{m['time']['lag1']:.2f}")
    row("orientation share, boresight / attitude x", f"{model['orientation']}", lambda m: f"{m['orientation_share']['z']:.2f} / {m['orientation_share']['ax']:.2f} ({m['orientation_runs']} runs)")
    bands = sorted({b for m in measured.values() for b in m["bands"]})
    for b in bands:
        def cell(m, b=b):
            v = m["bands"].get(b)
            if v is None:
                return "-"
            return (f"bore {100 * v['boresight_rms']:.2f}% ({100 * v['boresight_bias']:+.2f}%), lat {100 * v['lateral_rms'][0]:.2f}/{100 * v['lateral_rms'][1]:.2f}%, "
                    f"att {v['attitude_rms_deg']:.2f} deg, NEES {v['raw_nees_mean']:.1f}, fail {100 * v['failed_share']:.1f}%, gross {100 * v['gross_share']:.1f}%")
        row(f"band {b} m", "bore 1.72% (+0.30%), lat 0.35/0.27%, att 3.21 deg, fail 2.5%, gross 1.4% (val, 10-40 m)", cell)
    return "\n".join(lines) + "\n"


def main() -> None:
    """Measure each given set of runs and write the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "gnc" / "error_model_7c")
    args = parser.parse_args()
    measured = {}
    for d in args.runs:
        frames = [load(p) for p in sorted(d.glob("seed_*")) if (p / "log.parquet").exists()]
        if frames:
            measured[d.name] = summarise(frames)
    errors = load_yaml(ROOT / "configs" / "gnc" / "errors.yaml")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "measured.json").write_text(json.dumps(measured, indent=1), encoding="utf-8")
    text = table(measured, errors)
    (args.out / "table.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
