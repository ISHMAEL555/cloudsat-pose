"""The diagnosis of the NIS-divergence aborts (docs/gnc_7f_design.md, section 2).

    .venv/bin/python -m gnc.nis_diagnosis_7f replay SET [SET ...]
    .venv/bin/python -m gnc.nis_diagnosis_7f probe SET:SCENARIO:SEED [...]

`replay` runs the 7d NIS window (7d note 4.4, as changed by note 18 item 3) offline on each logged run, up
to its abort or end, under four input rules: as coded; flagged frames left out; the window cleared when INIT
ends (no latch); both; and frames that updated the MEKF with all six rows only (flagged frames count
when the CW EKF accepted them, `fdir_nav.position_update_allowed`). It gives the first trigger and the
largest window mean in INIT and after it.

`probe` reruns one seed with a probe on `fdir_nav.rows_nis` (it changes no state). For every frame in
`filters_with_fdir` it records the frame time, the NIS of the position rows and of the attitude rows (the
marginal blocks of the innovation covariance) and the MEKF's predicted position and PnP-error state. It
then reports, for the 50 accepted frames of the trigger window and the 50 before the flag went up, the
position error against the truth of the frames, the MEKF and the CW EKF.
Writes results/gnc/nis_diagnosis_7f.json (replay) or nis_probe_7f.json (probe).
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gnc"
FloatArray = NDArray[np.float64]
SIZE, BOUND = 50, 13.7  # the 7d/7e window (nav.yaml nis_window_frames, scenario nis_bound)
VARIANTS = {"as coded": ("none", False), "flag out": ("flagged", False), "no INIT latch": ("none", True), "both": ("flagged", True),
            "full rows": ("position rows not used", False)}  # name: (frames left out, reset at INIT end)


def replay_window(nis: FloatArray, mode: list[str], excluded: NDArray[np.bool_], reset_init: bool,
                  size: int = SIZE, bound: float = BOUND) -> dict[str, Any]:
    """Replay the NIS window over one run's steps.

    nis: the MEKF NIS of each step, NaN where the step had no accepted frame; mode: the mode the step
    started in; excluded: steps left out of the window. With nothing excluded and no reset this is
    `fdir_nav.nis_window_step`: the first step whose mean over the last `size` finite values exceeds
    `bound`, in any mode. `reset_init` clears the window when
    INIT ends and does not count a trigger in INIT. Returns the trigger step (None if none) and the largest
    window mean in INIT and after it, up to the trigger.
    """
    window: list[float] = []
    peak = {"INIT": 0.0, "after": 0.0}
    previous = None
    for k, value in enumerate(nis):
        if reset_init and previous == "INIT" and mode[k] != "INIT":
            window = []
        previous = mode[k]
        if not np.isfinite(value) or excluded[k]:
            continue
        window = (window + [float(value)])[-size:]
        if len(window) < size:
            continue
        mean = float(np.mean(window))
        key = "INIT" if mode[k] == "INIT" else "after"
        peak[key] = max(peak[key], mean)
        if mean > bound and not (reset_init and mode[k] == "INIT"):
            return {"trigger_step": k, "trigger_mode": mode[k], "trigger_mean": mean, "peak": peak}
    return {"trigger_step": None, "trigger_mode": None, "trigger_mean": None, "peak": peak}


def step_inputs(log: pl.DataFrame) -> tuple[FloatArray, list[str], dict[str, NDArray[np.bool_]]]:
    """Return the window's inputs from a log: the NIS of accepted frames, the mode each step started in
    (the logged mode is after the step's transitions) and the exclusion masks of VARIANTS."""
    nis = np.where(log["nav_accepted"].to_numpy(), log["nis_mekf"].fill_null(np.nan).to_numpy(), np.nan)
    logged = log["mode"].to_list()
    flag, cw_accepted = log["nav_flag"].to_numpy(), log["nav_cw_accepted"].to_numpy()
    masks = {"none": np.zeros(len(nis), dtype=bool), "flagged": flag, "position rows not used": flag & ~cw_accepted}
    return nis, [logged[0]] + logged[:-1], masks


def replay_run(run: Path) -> dict[str, Any]:
    """Replay the four variants on one run, up to its abort or end."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    end = summary["abort_entered_s"] if summary["final_mode"] == "ABORT" else summary["duration_s"]
    log = pl.read_parquet(run / "log.parquet", columns=["t", "mode", "nis_mekf", "nav_accepted", "nav_flag", "nav_cw_accepted"]).filter(pl.col("t") <= end + 1e-6)
    nis, mode, masks = step_inputs(log)
    t = log["t"].to_numpy()
    out = {"run": f"{run.parent.name}/{run.name}", "abort_reason": summary.get("abort_reason") or None, "end_s": float(end)}
    for name, (left_out, reset_init) in VARIANTS.items():
        result = replay_window(nis, mode, masks[left_out], reset_init)
        result["trigger_s"] = None if result["trigger_step"] is None else float(t[result["trigger_step"]])
        out[name] = result
    return out


def replay_report(sets: list[str]) -> dict[str, Any]:
    """Replay every run of the given sets; count triggers per variant and the quiet runs' largest windows."""
    runs = [r for s in sets for r in sorted((RUNS / s).glob("seed_*")) if (r / "log.parquet").exists()]
    with Pool(6) as pool:
        rows = pool.map(replay_run, runs)
    nis_aborts = [r for r in rows if r["abort_reason"] == "NIS divergence"]
    totals = {}
    for name in VARIANTS:
        fired = [r for r in rows if r[name]["trigger_step"] is not None]
        quiet = np.array([r[name]["peak"]["after"] for r in rows if r[name]["trigger_step"] is None] or [0.0])
        totals[name] = {"triggers": len(fired), "of_nis_aborts": sum(r[name]["trigger_step"] is not None for r in nis_aborts),
                        "in_other_runs": sum(r["abort_reason"] != "NIS divergence" for r in fired),
                        "quiet_peak_after_init": float(quiet.max()), "quiet_peak_after_init_p99": float(np.percentile(quiet, 99))}
    return {"sets": sets, "runs": len(rows), "nis_aborts": len(nis_aborts), "variants": totals,
            "nis_abort_runs": [{k: r[k] for k in ("run", "end_s", "as coded", "full rows")} for r in nis_aborts]}


def probe_run(scenario: str, seed: int) -> FloatArray:
    """Rerun one seed with the rows_nis probe; return rows (t, NIS position rows, NIS attitude rows, MEKF r (3),
    MEKF PnP-error position (3)), one per frame that reached the MEKF gate."""
    from gnc import config, fdir_nav, navigation, sim  # noqa: PLC0415

    records: list[tuple[float, ...]] = []
    context: dict[str, float | None] = {"t": None}
    rows_nis, filters_with_fdir = fdir_nav.rows_nis, fdir_nav.filters_with_fdir

    def probe(state: Any, y: FloatArray, fraction: float, covariance: FloatArray, rows: NDArray[np.int_]) -> float:
        value = rows_nis(state, y, fraction, covariance, rows)
        if context["t"] is not None and np.array_equal(rows, fdir_nav.POSITION_ROWS):
            attitude = rows_nis(state, y, fraction, covariance, fdir_nav.ATTITUDE_ROWS)
            records.append((context["t"], value, attitude, *state.r, *state.error[3:6]))
            context["t"] = None  # the first call of the step is the gate's coasting NIS
        return value

    def filters(nav: Any, truth: Any, meas: Any, *args: Any) -> Any:
        context["t"] = float(meas.t)
        try:
            return filters_with_fdir(nav, truth, meas, *args)
        finally:
            context["t"] = None

    fdir_nav.rows_nis, fdir_nav.filters_with_fdir, navigation.fdir_nav.filters_with_fdir = probe, filters, filters
    try:
        sim.run(config.load_configs(config.CONFIG_DIR / f"scenario_{scenario}.yaml"), seed=seed)
    finally:
        fdir_nav.rows_nis, fdir_nav.filters_with_fdir, navigation.fdir_nav.filters_with_fdir = rows_nis, filters_with_fdir, filters_with_fdir
    return np.array(records)


def position_errors(frames: pl.DataFrame) -> dict[str, float]:
    """Median position errors (m) against the truth of the frames, the MEKF and the CW EKF, and the median
    NIS split, over some joined accepted frames."""
    truth = frames.select([f"true_r_C_{a}" for a in "xyz"]).to_numpy()
    norm = lambda cols: np.linalg.norm(frames.select(cols).to_numpy(), axis=1)  # noqa: E731
    return {"frame_m": float(np.median(norm([f"meas_err_{a}" for a in "xyz"]))),
            "mekf_m": float(np.median(np.linalg.norm(frames.select([f"mekf_r_{a}" for a in "xyz"]).to_numpy() - truth, axis=1))),
            "cw_m": float(np.median(norm([f"rho_err_C_{a}" for a in "xyz"]))),
            "nis": float(frames["nis_mekf"].mean()), "nis_position_rows": float(frames["nis_pos"].mean()),
            "nis_attitude_rows": float(frames["nis_att"].mean()), "flag_share": float(frames["nav_flag"].mean()),
            "attitude_error_deg": float(frames["att_err_deg"].median())}


def probe_report(run: Path, records: FloatArray) -> dict[str, Any]:
    """Join a probe to its logged run and describe the trigger window and the 50 frames before the flag."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    end = summary["abort_entered_s"]
    probe = pl.DataFrame({"tk": np.round(records[:, 0], 2), "nis_pos": records[:, 1], "nis_att": records[:, 2],
                          **{f"mekf_r_{a}": records[:, 3 + i] for i, a in enumerate("xyz")}})
    log = pl.read_parquet(run / "log.parquet").with_columns(pl.col("t").round(2).alias("tk")).join(probe, on="tk", how="left")
    accepted = log.filter(pl.col("nav_accepted") & pl.col("nis_mekf").is_not_nan() & (pl.col("t") <= end + 1e-6))
    means = np.convolve(accepted["nis_mekf"].to_numpy(), np.ones(SIZE) / SIZE, mode="valid")
    first = int(np.argmax(means > BOUND))
    flag = accepted["nav_flag"].to_numpy()
    up = first + SIZE - 1
    while up > 0 and flag[up - 1]:
        up -= 1
    window, before = accepted.slice(first, SIZE), accepted.slice(max(up - SIZE, 0), min(SIZE, up))
    return {"run": f"{run.parent.name}/{run.name}", "abort_s": float(end), "trigger_s": float(window["t"][-1]),
            "trigger_mode": window["mode"][-1], "flag_up_s_before_trigger": float(window["t"][-1] - accepted["t"][up]),
            "window": position_errors(window), "before_flag": position_errors(before)}


def main() -> None:
    """Command line: replay or probe."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("replay", "probe"))
    parser.add_argument("items", nargs="+", help="replay: SET; probe: SET:SCENARIO:SEED")
    args = parser.parse_args()
    if args.command == "replay":
        out = replay_report(args.items)
        (RUNS / "nis_diagnosis_7f.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out["variants"], indent=1))
        return
    reports = []
    for item in args.items:
        name, scenario, seed = item.split(":")
        reports.append(probe_report(RUNS / name / f"seed_{seed}", probe_run(scenario, int(seed))))
        r = reports[-1]
        print(f"{r['run']}: trigger {r['trigger_s']:.1f} s ({r['trigger_mode']}); window frame {r['window']['frame_m']:.2f} m, "
              f"MEKF {r['window']['mekf_m']:.2f} m, CW {r['window']['cw_m']:.2f} m; NIS rows att {r['window']['nis_attitude_rows']:.2f} pos {r['window']['nis_position_rows']:.2f}")
    (RUNS / "nis_probe_7f.json").write_text(json.dumps(reports, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
