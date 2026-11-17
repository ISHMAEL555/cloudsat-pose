"""Figures for docs/gnc_7a_results.md from the run directories under results/gnc/.

    .venv/bin/python -m gnc.plots_7a
"""

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gnc import cw  # noqa: E402
from gnc.config import load_configs, mean_motion  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"
OUT = ROOT / "results" / "figures" / "gnc_7a"


def load(name: str) -> pl.DataFrame:
    """Read one run's log."""
    return pl.read_parquet(RUNS / name / "log.parquet")


def trajectory(log: pl.DataFrame, corridor_deg: float, r_ko: float, hold: np.ndarray, path: Path) -> None:
    """Plot the x-y and z-y planes with the corridor and keep-out sphere."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    y = np.linspace(-105.0, 0.0, 200)
    tan = np.tan(np.deg2rad(corridor_deg))
    for ax, lateral, label in ((axes[0], "x", "x_H radial [m]"), (axes[1], "z", "z_H cross-track [m]")):
        ax.plot(log["y"], log[lateral], lw=1.2, label="chaser")
        ax.fill_between(y, -y * tan, y * tan, color="green", alpha=0.08, label="corridor 10 deg")
        ax.add_patch(plt.Circle((0.0, 0.0), r_ko, color="red", alpha=0.25, label="keep-out 7 m"))
        ax.plot(hold[1], hold[0] if lateral == "x" else hold[2], "k+", ms=10, label="hold 13 m")
        ax.set_xlabel("y_H along-track [m]")
        ax.set_ylabel(label)
        ax.set_xlim(-105.0, 10.0)
        ax.set_ylim(-20.0, 20.0)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def range_and_rate(log: pl.DataFrame, path: Path) -> None:
    """Range and range rate against time, with the MPC reference and the mode changes."""
    t = log["t"].to_numpy() / 60.0
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    axes[0].plot(t, log["range_m"], label="range")
    axes[0].plot(t, -log["ref_y"].to_numpy(), "--", lw=0.9, label="MPC reference")
    axes[0].set_ylabel("range [m]")
    rate = np.gradient(log["range_m"].to_numpy(), log["t"].to_numpy())
    axes[1].plot(t, rate, lw=0.9, label="range rate")
    axes[1].set_ylabel("range rate [m/s]")
    axes[1].set_xlabel("time [min]")
    modes = log["mode"].to_numpy()
    for i in np.flatnonzero(modes[1:] != modes[:-1]) + 1:
        for ax in axes:
            ax.axvline(t[i], color="grey", ls=":", lw=1)
        axes[0].text(t[i], axes[0].get_ylim()[1] * 0.9, modes[i], fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pointing_and_thrust(log: pl.DataFrame, path: Path) -> None:
    """Pointing error, thruster total, and the three delta-v lines."""
    t = log["t"].to_numpy() / 60.0
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    axes[0].plot(t, log["pointing_err_deg"], lw=0.9)
    axes[0].axhline(2.0, color="red", ls=":", label="GNC-CTL-01: 2 deg")
    axes[0].set_ylabel("pointing error [deg]")
    axes[1].plot(t, log["thrust_total"], lw=0.6)
    axes[1].set_ylabel("total thrust [N]")
    axes[2].plot(t, log["dv_total"], label="total")
    axes[2].plot(t, log["dv_trans"], label="translational")
    axes[2].plot(t, log["dv_total"].to_numpy() - log["dv_trans"].to_numpy(), label="attitude + overhead")
    axes[2].set_ylabel("delta-v [m/s]")
    axes[2].set_xlabel("time [min]")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def mpc_health(log: pl.DataFrame, path: Path) -> None:
    """MPC solve time and slack."""
    t = log["t"].to_numpy() / 60.0
    solved = log.filter(pl.col("solve_ms") > 0.0)
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    axes[0].plot(solved["t"].to_numpy() / 60.0, solved["solve_ms"], ".", ms=2)
    axes[0].set_ylabel("MPC solve [ms]")
    axes[1].semilogy(t, np.maximum(log["slack"].to_numpy(), 1e-12), lw=0.8)
    axes[1].set_ylabel("max slack [m]")
    axes[1].set_xlabel("time [min]")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def abort_case(log: pl.DataFrame, n: float, r_ko: float, path: Path, title: str) -> None:
    """The abort: burn and 120 s of drift from the log, then the closed form for two orbits."""
    active = log["burn_active"].to_numpy()
    first = int(np.flatnonzero(active)[0])
    last = int(np.flatnonzero(active)[-1]) + 1
    xi = log.select(["x", "y", "z", "vx", "vy", "vz"]).to_numpy()
    t = log["t"].to_numpy()
    horizon = np.linspace(0.0, 2.0 * 2.0 * np.pi / n, 4000)
    drift = cw.relative_orbit(n, xi[last], horizon)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, span in ((axes[0], None), (axes[1], 60.0)):
        ax.plot(drift[:, 1], drift[:, 0], lw=1.0, label="closed form, two orbits after the burn")
        ax.plot(xi[: last, 1], xi[: last, 0], "k", lw=0.8, label="before and during the burn (log)")
        ax.plot(xi[first:last, 1], xi[first:last, 0], "r.", ms=4, label="burn")
        ax.add_patch(plt.Circle((0.0, 0.0), r_ko, color="red", alpha=0.25, label="keep-out"))
        ax.set_xlabel("y_H along-track [m]")
        ax.set_ylabel("x_H radial [m]")
        ax.grid(alpha=0.3)
        if span is not None:
            ax.set_xlim(-span, 10.0)
            ax.set_ylim(-10.0, span)
            ax.set_title("first minutes after the burn", fontsize=9)
    axes[0].legend(fontsize=7)
    window = slice(max(first - 100, 0), min(last + 300, len(t)))
    axes[2].plot(t[window] - t[first], log["burn_remaining"].to_numpy()[window] * 1e3, label="remaining delta-v [mm/s]")
    axes[2].plot(t[window] - t[first], log["thrust_total"].to_numpy()[window], label="total thrust [N]")
    axes[2].set_xlabel("time from burn start [s]")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    distance = np.linalg.norm(drift[:, :3], axis=1)
    fig.suptitle(f"{title}: minimum distance over two orbits {distance.min():.1f} m", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    """Write every figure."""
    OUT.mkdir(parents=True, exist_ok=True)
    configs = load_configs()
    n = mean_motion(configs.scenario)
    r_ko = configs.scenario["constraints"]["keep_out_radius_m"]
    hold = np.asarray(configs.scenario["hold"]["rho_hold_H_m"], dtype=float)
    nominal = load("nominal_7a")
    trajectory(nominal, configs.scenario["constraints"]["corridor_half_angle_deg"], r_ko, hold, OUT / "trajectory.png")
    range_and_rate(nominal, OUT / "range_rate.png")
    pointing_and_thrust(nominal, OUT / "pointing_thrust_dv.png")
    mpc_health(nominal, OUT / "mpc.png")
    abort_case(load("abort_approach"), n, r_ko, OUT / "abort_approach.png", "Abort at 30 m during the approach")
    abort_case(load("abort_hold"), n, r_ko, OUT / "abort_hold.png", "Abort 60 s into HOLD")
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
