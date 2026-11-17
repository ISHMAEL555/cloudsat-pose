"""Figures for docs/gnc_7d_results.md and the Phase 7 report.

    .venv/bin/python -m gnc.plots_7d

keep_out_chain: run 11003 of the revision-7 Monte Carlo, the class-B chain that ends in the keep-out
zone. It plots range, true and estimated along-track velocity, and the frames the CW EKF accepted.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"
OUT = ROOT / "results" / "figures" / "gnc_7d"


def keep_out_chain(run_dir: Path, path: Path, before_s: float = 90.0) -> None:
    """Range, along-track velocity (truth and the CW EKF's estimate) and CW acceptance around the abort."""
    summary = json.loads((run_dir / "summary.json").read_text())
    t_abort = summary["abort_entered_s"]
    log = pl.read_parquet(run_dir / "log.parquet").filter(pl.col("t") > t_abort - before_s)
    t = log["t"].to_numpy()
    v_true = log["vy"].to_numpy()
    v_est = v_true + log["v_err_H_y"].to_numpy()  # the error is estimate minus truth
    fig, (ax_r, ax_v, ax_a) = plt.subplots(3, 1, figsize=(7.0, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0, 0.45]})
    ax_r.plot(t, log["range_m"].to_numpy(), color="k", lw=1.0)
    ax_r.axhline(7.0, color="#d62728", lw=0.8, ls="--", label="keep-out radius")
    ax_r.set_ylabel("range (m)")
    ax_r.legend(fontsize=7)
    ax_v.plot(t, 100 * v_true, color="k", lw=1.0, label="truth")
    ax_v.plot(t, 100 * v_est, color="#35a7ff", lw=1.0, label="CW EKF estimate")
    ax_v.set_ylabel("along-track velocity (cm/s)\n+ = toward the target")
    ax_v.legend(fontsize=7)
    accepted = log["nav_cw_accepted"].to_numpy().astype(bool)
    measured = log["nav_measured"].to_numpy().astype(bool)
    ax_a.plot(t[measured], np.full(measured.sum(), 0.0), "|", ms=6, color="#999999")
    ax_a.plot(t[accepted], np.full(accepted.sum(), 1.0), "|", ms=6, color="#2ca02c")
    ax_a.set_yticks([0.0, 1.0], ["PnP solution", "CW accepted"], fontsize=7)
    ax_a.set_ylim(-0.6, 1.6)
    ax_a.set_xlabel("time (s)")
    for ax in (ax_r, ax_v, ax_a):
        ax.axvline(t_abort, color="#d62728", lw=0.8)
    ax_r.set_title(f"{run_dir.parent.name} {run_dir.name}: vision-loss abort at {t_abort:.0f} s, closest {summary['min_distance_m']:.2f} m", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    """Write the 7d figures that exist for the runs on disk."""
    run = RUNS / "mc_7d_r7_spin0" / "seed_11003"
    if run.exists():
        keep_out_chain(run, OUT / "keep_out_chain_11003.png")
        print(OUT / "keep_out_chain_11003.png", f"{np.round((OUT / 'keep_out_chain_11003.png').stat().st_size / 1e3)} kB")


if __name__ == "__main__":
    main()
