"""Figures and requirement tables for docs/gnc_7b_results.md from the 7b Monte Carlo directories.

    .venv/bin/python -m gnc.plots_7b
"""

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gnc import consistency  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"
OUT = ROOT / "results" / "figures" / "gnc_7b"
DT = 0.1
BANDS = ((0.0, 15.0), (15.0, 30.0), (30.0, 60.0), (60.0, 1e9))
SERIES = ["t", "range_m", "mode", "nav_initialised", "nav_kind", "nav_accepted", "nav_cw_accepted", "nees_pose", "nees_trans", "nis_mekf", "nis_cw",
          "pointing_err_deg"] + [f"{n}_{a}" for n in ("v_err_H", "rho_err_C", "sig_rho_H", "rho_err_H") for a in "xyz"]


def logs(directory: Path) -> list[pl.DataFrame]:
    """Read every seed's log of one Monte Carlo directory."""
    return [pl.read_parquet(p / "log.parquet", columns=SERIES) for p in sorted(directory.glob("seed_*")) if (p / "log.parquet").exists()]


def on_grid(frames: list[pl.DataFrame], column: str, mask_fn=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (times, runs x steps) of one column on the common 10 Hz grid, NaN where absent or masked."""
    steps = max(int(round(f["t"][-1] / DT)) + 1 for f in frames)
    grid = np.full((len(frames), steps), np.nan)
    for i, f in enumerate(frames):
        index = np.round(f["t"].to_numpy() / DT).astype(int)
        values = f[column].to_numpy().astype(float)
        keep = f["nav_initialised"].to_numpy()
        if mask_fn is not None:
            keep = keep & mask_fn(f)
        grid[i, index[keep]] = values[keep]
    return np.arange(steps) * DT, grid


def clean(f: pl.DataFrame) -> np.ndarray:
    """Frames that held a clean measurement the MEKF accepted: the NIS population."""
    return (f["nav_kind"].to_numpy() == "ok") & f["nav_accepted"].to_numpy()


def consistency_figure(frames: list[pl.DataFrame], title: str, path: Path) -> dict[str, dict[str, float]]:
    """Plot the four ensemble series and return their inside / above / below shares over the guided phase."""
    guided = lambda f: np.isin(f["mode"].to_numpy(), ["APPROACH", "HOLD"])  # noqa: E731
    panels = (
        ("nees_pose", 6, "MEKF NEES (dalpha, domega)", guided),
        ("nees_trans", 6, "CW EKF NEES (rho_H, v_H)", guided),
        ("nis_mekf", 6, "MEKF NIS, clean accepted frames", lambda f: guided(f) & clean(f)),
        ("nis_cw", 3, "CW EKF NIS, clean accepted frames", lambda f: guided(f) & clean(f) & f["nav_cw_accepted"].to_numpy()),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    shares = {}
    for axis, (column, dof, label, mask) in zip(axes.flat, panels):
        times, grid = on_grid(frames, column, mask)
        result = consistency.ensemble(grid, dof)
        consistency.plot(axis, times, result, label)
        axis.set_title(f"{label}, N = {len(frames)}", fontsize=9)
        axis.legend(fontsize=7, loc="upper right")
        shares[column] = {"inside": result.inside, "above": result.above, "below": result.below,
                          "mean": float(np.nanmean(grid)), "median_of_step_means": float(np.nanmedian(result.mean))}
    for axis in axes[1]:
        axis.set_xlabel("time from start [s]")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return shares


def velocity_figure(groups: dict[str, list[pl.DataFrame]], limit: float, path: Path) -> None:
    """Empirical exceedance of the per-axis velocity error over the guided samples, per scenario."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for name, frames in groups.items():
        for k, axis in enumerate(axes):
            values = np.concatenate([np.abs(f[f"v_err_H_{'xyz'[k]}"].to_numpy()[f["nav_initialised"].to_numpy() & np.isin(f["mode"].to_numpy(), ["APPROACH", "HOLD"])]) for f in frames])
            ordered = np.sort(values)
            exceed = 1.0 - np.arange(1, ordered.size + 1) / ordered.size
            axis.semilogy(1e3 * ordered, np.maximum(exceed, 1e-6), lw=1.0, label=name)
    for k, axis in enumerate(axes):
        axis.axvline(1e3 * limit, color="r", lw=0.8, ls="--", label="GNC-NAV-06, 5 mm/s")
        axis.axhline(0.003, color="k", lw=0.6, ls=":", label="0.3% (99.7th percentile)")
        axis.set_xlabel(f"|v error|, {'xyz'[k]}_H [mm/s]")
        axis.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("fraction of samples exceeding")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def error_figure(frame: pl.DataFrame, title: str, path: Path) -> None:
    """Position error per H axis of one run with the filter's 1-sigma, and the pointing error."""
    f = frame.filter(pl.col("nav_initialised"))
    t = f["t"].to_numpy()
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    for axis, a in zip(axes[:3], "xyz"):
        sigma = f[f"sig_rho_H_{a}"].to_numpy()
        axis.fill_between(t, -sigma, sigma, color="#9a9a9a", alpha=0.35, lw=0, label="CW EKF 1 sigma")
        axis.plot(t, f[f"rho_err_H_{a}"].to_numpy(), lw=0.6, label="estimate - truth")
        axis.set_ylabel(f"{a}_H [m]")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[3].plot(frame["t"].to_numpy(), frame["pointing_err_deg"].to_numpy(), lw=0.6)
    axes[3].axhline(2.0, color="r", ls="--", lw=0.8, label="GNC-CTL-01, 2 deg")
    axes[3].set_ylabel("pointing [deg]")
    axes[3].set_yscale("log")
    axes[3].legend(fontsize=7)
    axes[3].grid(alpha=0.3, which="both")
    axes[3].set_xlabel("time from start [s]")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def sweep_figure(points: list[tuple[float, list[float]]], limit: float, path: Path) -> None:
    """Worst-axis and per-axis velocity 99.7th percentile against the orientation-field fraction."""
    points = sorted(points)
    f_o = [p[0] for p in points]
    values = np.array([p[1] for p in points])
    fig, axis = plt.subplots(figsize=(6, 3.8))
    for k in range(3):
        axis.plot(f_o, 1e3 * values[:, k], "o-", lw=1, label=f"{'xyz'[k]}_H")
    axis.axhline(1e3 * limit, color="r", ls="--", lw=0.8, label="5 mm/s")
    axis.axvline(0.20, color="k", ls=":", lw=0.8, label="main case f_o = 0.20")
    axis.set_xlabel("orientation-field fraction f_o")
    axis.set_ylabel("99.7th percentile |v error| [mm/s]")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pooled_p997(frames: list[pl.DataFrame]) -> list[float]:
    """Per-axis 99.7th percentile of |v error| in H over all guided samples of all runs."""
    out = []
    for a in "xyz":
        values = np.concatenate([np.abs(f[f"v_err_H_{a}"].to_numpy()[f["nav_initialised"].to_numpy() & np.isin(f["mode"].to_numpy(), ["APPROACH", "HOLD"])]) for f in frames])
        out.append(float(np.percentile(values, 99.7)))
    return out


def pooled_by_range(frames: list[pl.DataFrame]) -> dict[str, list[float]]:
    """Per-axis 99.7th percentile of |v error| in H over the guided samples, by range band (NaN, 0 if empty)."""
    out = {}
    for lo, hi in BANDS:
        values = []
        for f in frames:
            mask = f["nav_initialised"].to_numpy() & np.isin(f["mode"].to_numpy(), ["APPROACH", "HOLD"])
            r = f["range_m"].to_numpy()
            mask &= (r >= lo) & (r < hi)
            values.append(np.column_stack([np.abs(f[f"v_err_H_{a}"].to_numpy()[mask]) for a in "xyz"]))
        stacked = np.concatenate(values)
        if stacked.shape[0] == 0:
            out[f"{lo:g}-{hi:g}"] = [float("nan")] * 3 + [0]
            continue
        out[f"{lo:g}-{hi:g}"] = [float(np.percentile(stacked[:, k], 99.7)) for k in range(3)] + [int(stacked.shape[0])]
    return out


def main() -> None:
    """Write every 7b figure and the consistency and velocity numbers to results/gnc/report_7b.json."""
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    groups = {}
    for name in ("heldout_7b_spin0", "heldout_7b_spin2", "heldout_7b_backlit", "confirm_7b_spin2", "confirm_7b_backlit_aware_r"):
        directory = RUNS / name
        if not (directory / "summaries.json").exists():  # only completed sets
            continue
        frames = logs(directory)
        if name.startswith("heldout"):
            groups[name.replace("heldout_7b_", "")] = frames
        report[name] = {"consistency": consistency_figure(frames, f"{name}: ensemble consistency", OUT / f"consistency_{name}.png"),
                        "v_p997_m_s": pooled_p997(frames), "v_p997_by_range_m_s": pooled_by_range(frames), "runs": len(frames)}
        error_figure(frames[0], f"{name}, first seed: position error and pointing", OUT / f"errors_{name}.png")
    if groups:
        velocity_figure(groups, 5e-3, OUT / "velocity_exceedance.png")
    sweep = []
    for name, f_o in (("sweep_7b_fo0p0", 0.0), ("sweep_7b_fo0p03", 0.03), ("heldout_7b_spin2", 0.20), ("sweep_7b_fo0p5", 0.5)):
        directory = RUNS / name
        if (directory / "summaries.json").exists():
            values = report.get(name, {}).get("v_p997_m_s") or pooled_p997(logs(directory))
            sweep.append((f_o, values))
            report.setdefault("sweep", {})[str(f_o)] = values
    if sweep:
        sweep_figure(sweep, 5e-3, OUT / "fo_sweep.png")
    (RUNS / "report_7b.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
