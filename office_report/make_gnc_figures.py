"""Closed-loop figures of the engineering report, drawn from the run directories under results/gnc/.

Same style and printed widths as the pose-pipeline figures (make_pose_figures.py), so the report has one
figure language. Writes office_report/figures/gnc_*.pdf and office_report/generated/gnc_values.json.

Run from the project root:  .venv/bin/python office_report/make_gnc_figures.py
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnc import cw  # noqa: E402
from gnc.config import load_configs, mean_motion  # noqa: E402

RUNS = ROOT / "results" / "gnc"
FIG = ROOT / "office_report" / "figures"
GEN = ROOT / "office_report" / "generated"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)

W, HW = 6.3, 3.1
BLUE, GREY, RED, GREEN, AMBER, BAND = "#1f5fbf", "#8a8a8a", "#c62828", "#2e7d32", "#a15c00", "#c9d8ef"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.0, "figure.constrained_layout.use": True,
})
values: dict = {}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def log(path):
    return pl.read_parquet(RUNS / path / "log.parquet")


def summaries(setname):
    return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(RUNS / setname / "seed_*" / "summary.json")))]


def panel(ax, text):
    ax.text(0.0, 1.02, text, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def mode_spans(t, mode):
    spans, start = [], 0
    for i in range(1, len(mode) + 1):
        if i == len(mode) or mode[i] != mode[start]:
            spans.append((mode[start], t[start], t[i - 1]))
            start = i
    return spans


def fig_trajectory():
    d = log("nominal_7a")
    configs = load_configs()
    corridor = np.tan(np.deg2rad(configs.scenario["constraints"]["corridor_half_angle_deg"])) if "corridor_half_angle_deg" in configs.scenario["constraints"] else np.tan(np.deg2rad(10))
    y = np.linspace(-105, 0, 200)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.55), sharey=True)
    for ax, comp, label in ((axes[0], "x", "Radial $x_H$ (m)"), (axes[1], "z", "Cross-track $z_H$ (m)")):
        ax.fill_between(y, -y * corridor, y * corridor, color=BAND, alpha=0.7, lw=0, label="10$^\\circ$ corridor")
        ax.add_patch(plt.Circle((0, 0), 7, color=RED, alpha=0.22, lw=0, label="7 m keep-out"))
        ax.plot(d["y"], d[comp], color=BLUE, lw=1.2, label="chaser")
        ax.plot(d["y"][0], d[comp][0], "o", color=BLUE, ms=4)
        ax.plot(-13, 0, "k+", ms=9, mew=1.4, label="hold point")
        ax.set_xlabel("Along-track $y_H$ (m)")
        ax.set_xlim(-105, 8)
        ax.set_ylim(-21, 21)
        ax.set_aspect("auto")
    axes[0].set_ylabel("Offset from V-bar (m)")
    panel(axes[0], "(a) Radial against along-track")
    panel(axes[1], "(b) Cross-track against along-track")
    axes[0].legend(loc="lower left", ncol=2, fontsize=7)
    save(fig, "gnc_trajectory")


def fig_nominal():
    d = log("nominal_7a")
    t = d["t"].to_numpy() / 60.0
    mode = d["mode"].to_numpy()
    rng = d["range_m"].to_numpy()
    rate = np.gradient(rng, d["t"].to_numpy())
    rate = np.convolve(rate, np.ones(50) / 50, mode="same")
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.3), sharex=True)
    a = axes.flat
    a[0].plot(t, rng, color=BLUE, label="range")
    a[0].plot(t, -d["ref_y"].to_numpy(), color="k", ls="--", lw=0.8, label="MPC reference")
    a[0].set_ylabel("Range (m)")
    a[0].legend()
    a[1].plot(t, rate, color=BLUE)
    a[1].axhline(-0.1, color="k", ls=":", lw=0.8)
    a[1].set_ylabel("Range rate (m/s)")
    a[2].plot(t, d["pointing_err_deg"], color=BLUE)
    a[2].axhline(2.0, color=RED, ls="--", lw=0.8, label="2$^\\circ$ requirement")
    a[2].set_ylabel("Pointing error ($^\\circ$)")
    a[2].set_yscale("log")
    a[2].set_ylim(1e-3, 12)
    a[2].legend()
    a[3].plot(t, d["dv_total"], color=BLUE, label="total")
    a[3].plot(t, d["dv_trans"], color=GREY, label="translation")
    a[3].set_ylabel("Cumulative $\\Delta v$ (m/s)")
    a[3].legend()
    for ax in a:
        for m, t0, t1 in mode_spans(t, mode):
            if m == "HOLD":
                ax.axvspan(t0, t1, color="#e8f3e8", lw=0, zorder=0)
            elif m == "INIT":
                ax.axvspan(t0, t1, color="#eeeeee", lw=0, zorder=0)
    axes[1, 0].set_xlabel("Time (min)")
    axes[1, 1].set_xlabel("Time (min)")
    for ax, s in zip(a, "abcd"):
        panel(ax, f"({s})")
    save(fig, "gnc_nominal")
    values["nominal"] = {"hold_entered_min": float(t[np.argmax(mode == "HOLD")]), "duration_min": float(t[-1])}


def propagate(row_state, n, seconds, step=5.0):
    xi = np.array(row_state, dtype=float)
    out = [xi.copy()]
    phi = cw.cw_stm(n, step)
    for _ in range(int(seconds / step)):
        xi = phi @ xi
        out.append(xi.copy())
    return np.array(out)


def fig_aborts():
    configs = load_configs()
    n = mean_motion(configs.scenario)
    T = 2 * np.pi / n
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    colours = {"abort_approach": BLUE, "abort_hold": GREEN}
    labels = {"abort_approach": "approach, 30 m", "abort_hold": "HOLD"}
    stats = {}
    for name in ("abort_approach", "abort_hold"):
        d = log(name)
        s = json.loads((RUNS / name / "summary.json").read_text())
        t_abort = s["abort_entered_s"]
        last = d.row(d.height - 1, named=True)
        xi = [last["x"], last["y"], last["z"], last["vx"], last["vy"], last["vz"]]
        tail = propagate(xi, n, 2 * T)
        full = np.vstack([np.column_stack([d["x"], d["y"], d["z"]]), tail[:, :3]])
        dist = np.linalg.norm(full, axis=1)
        stats[name] = {"min_distance_two_orbits_m": float(dist.min()), "abort_s": t_abort}
        axes[0].plot(full[:, 1], full[:, 0], color=colours[name], lw=0.9, label=labels[name])
        win = d.filter((pl.col("t") >= t_abort) & (pl.col("t") <= t_abort + 60))
        axes[1].plot(win["t"] - t_abort, win["thrust_total"], color=colours[name])
        axes[2].plot(win["t"] - t_abort, win["burn_remaining"] * 1e3 if win["burn_remaining"].max() < 1 else win["burn_remaining"], color=colours[name])
    axes[0].add_patch(plt.Circle((0, 0), 7, color=RED, alpha=0.25, lw=0))
    axes[0].plot(0, 0, "k.", ms=3)
    axes[0].set_xlabel("Along-track $y_H$ (m)")
    axes[0].set_ylabel("Radial $x_H$ (m)")
    axes[0].legend(loc="lower right", fontsize=6.5)
    axes[1].set_xlabel("Time from trigger (s)")
    axes[1].set_ylabel("Total thrust (N)")
    axes[2].set_xlabel("Time from trigger (s)")
    axes[2].set_ylabel("Remaining $\\Delta v$ (mm/s)")
    panel(axes[0], "(a) Two orbits after the burn")
    panel(axes[1], "(b) Thrust")
    panel(axes[2], "(c) Closure of the burn")
    save(fig, "gnc_abort_cases")
    values["aborts"] = stats


def fig_envelope():
    from gnc import abort_envelope as ae

    configs = load_configs()
    eps = (0.002, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03)
    v_post = np.asarray(configs.gnc["abort"]["v_post_H_m_s"], dtype=float)
    fixed = [ae.evaluate(configs, v_post, e).min_distance for e in eps]
    scaled = [ae.fallback_design(configs, e)[1].min_distance for e in eps]
    fig, ax = plt.subplots(figsize=(HW + 1.2, 2.7))
    e = 1e3 * np.array(eps)
    ax.plot(e, fixed, "o-", color=BLUE, ms=3.5, label="adopted $\\mathbf{v}_{post}$ (fixed)")
    ax.plot(e, scaled, "s--", color=GREY, ms=3.5, label="fallback: $\\mathbf{v}_{post}$ scaled with $\\epsilon_v$")
    ax.axhline(7.0, color=RED, ls=":", lw=1, label="7 m keep-out")
    ax.axvline(5.0, color="k", ls="-.", lw=0.8, label="NAV-06 bound (5 mm/s)")
    ax.set_xlabel("Velocity knowledge bound $\\epsilon_v$ per axis (mm/s)")
    ax.set_ylabel("Worst-case minimum distance,\ntwo orbits (m)")
    ax.set_ylim(0, 14)
    ax.legend(fontsize=7, loc="lower left")
    save(fig, "gnc_abort_envelope")
    values["envelope"] = {"eps_mm_s": list(e), "fixed_m": fixed, "scaled_m": scaled}


NOMINAL = ["spin0", "spin2", "backlit"]


def fig_mc():
    runs = {s: summaries(f"mc_7f_{s}") for s in NOMINAL}
    hold = [r for s in NOMINAL for r in runs[s] if r["final_mode"] == "HOLD"]
    nav6 = [max(r["nav_v_p997_H_guided_m_s"]) * 1e3 if isinstance(r["nav_v_p997_H_guided_m_s"], list) else r["nav_v_p997_H_guided_m_s"] * 1e3 for r in hold]
    point = [r["pointing_error_steady_max_deg"] for r in hold]
    herr = [r["hold_error_steady_max_m"] for r in hold]
    dv = [r["dv_total_m_s"] for r in hold]
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.2))
    specs = [
        (axes[0, 0], point, "Maximum pointing error in APPROACH and HOLD ($^\\circ$)", 2.0, "2$^\\circ$ (CTL-01)", 0, 7),
        (axes[0, 1], herr, "Maximum steady hold position error (m)", 0.5, "0.5 m (GUI-02)", 0, 1.0),
        (axes[1, 0], nav6, "Velocity error, 99.7th percentile per run (mm/s)", 5.0, "5 mm/s (NAV-06)", 0, 9),
        (axes[1, 1], dv, "Total $\\Delta v$ per run (m/s)", 0.3 + 0.0, None, 0.3, 0.6),
    ]
    stats = {}
    for ax, data, label, limit, lname, lo, hi in specs:
        data = np.array([x for x in data if x is not None and np.isfinite(x)])
        ax.hist(data, bins=np.linspace(lo, hi, 41), color=BLUE, alpha=0.85, lw=0)
        if lname:
            ax.axvline(limit, color=RED, ls="--", lw=1, label=lname)
            ax.legend(loc="upper right")
            stats[label] = {"n": int(len(data)), "over_limit": int((data > limit).sum()), "max": float(data.max())}
        ax.set_xlabel(label)
        ax.set_ylabel("Runs")
    for ax, s in zip(axes.flat, "abcd"):
        panel(ax, f"({s})")
    save(fig, "gnc_mc_distributions")
    values["mc"] = stats


def fig_closest():
    sets = [("spin0", "Approach, spin 0"), ("spin2", "Approach, spin 2"), ("backlit", "Back-lit"),
            ("abort", "Scripted aborts"), ("fault_long", "Burst fault"), ("fault_stuck_on", "Stuck on"), ("fault_stuck_off", "Stuck off")]
    fig, ax = plt.subplots(figsize=(W, 2.7))
    rng = np.random.default_rng(1)
    closest = {}
    for i, (key, label) in enumerate(sets):
        d = np.array([r["min_distance_m"] for r in summaries(f"mc_7f_{key}")])
        ax.scatter(i + rng.uniform(-0.28, 0.28, len(d)), d, s=5, color=BLUE, alpha=0.55, lw=0)
        closest[key] = float(d.min())
    ax.axhline(7.0, color=RED, ls="--", lw=1, label="7 m keep-out radius")
    ax.set_xticks(range(len(sets)), [s[1] for s in sets], rotation=20, ha="right")
    ax.set_ylabel("Closest approach to the target (m)")
    ax.set_ylim(0, 60)
    ax.legend(loc="upper right")
    save(fig, "gnc_closest_approach")
    values["closest_m"] = closest


def fig_keepout_chain():
    run = RUNS / "mc_7d_r7_spin0" / "seed_11003"
    s = json.loads((run / "summary.json").read_text())
    t_abort = s["abort_entered_s"]
    d = pl.read_parquet(run / "log.parquet").filter(pl.col("t") > t_abort - 90)
    t = d["t"].to_numpy()
    v_true = d["vy"].to_numpy()
    v_est = v_true + d["v_err_H_y"].to_numpy()
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(W, 4.3), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.45]})
    a.plot(t, d["range_m"], color="k")
    a.axhline(7, color=RED, ls="--", lw=0.9, label="keep-out radius")
    a.set_ylabel("Range (m)")
    a.legend()
    b.plot(t, 100 * v_true, color="k", label="truth")
    b.plot(t, 100 * v_est, color=BLUE, label="CW EKF estimate")
    b.set_ylabel("Along-track velocity\n(cm/s, + toward target)")
    b.legend()
    acc = d["nav_cw_accepted"].to_numpy().astype(bool)
    meas = d["nav_measured"].to_numpy().astype(bool)
    c.plot(t[meas], np.zeros(meas.sum()), "|", ms=6, color=GREY)
    c.plot(t[acc], np.ones(acc.sum()), "|", ms=6, color=GREEN)
    c.set_yticks([0, 1], ["PnP solution", "CW accepted"])
    c.set_ylim(-0.6, 1.6)
    c.set_xlabel("Time (s)")
    for ax, lab in zip((a, b, c), "abc"):
        ax.axvline(t_abort, color=RED, lw=0.8)
        panel(ax, f"({lab})")
    save(fig, "gnc_keepout_chain")
    values["keepout_chain"] = {"abort_s": t_abort, "closest_m": s["min_distance_m"]}


def fig_paired():
    rend = sorted(glob.glob(str(RUNS / "heldout_7c_spin2" / "seed_*")))[0]
    syn = Path(rend.replace("heldout_7c_spin2", "heldout_7c_spin2_synthetic"))
    fig, axes = plt.subplots(3, 1, figsize=(W, 4.4), sharex=True)
    for run, label, col in ((syn, "synthetic error model", GREY), (Path(rend), "rendered frames", BLUE)):
        f = pl.read_parquet(run / "log.parquet")
        t, r = f["t"].to_numpy(), f["range_m"].to_numpy()
        for ax, column in zip(axes, ("meas_err_z", "meas_err_x", "att_err_deg")):
            v = f[column].to_numpy()
            if column.startswith("meas"):
                v = 100 * v / r
            ax.plot(t, v, lw=0.6, color=col, label=label)
    axes[0].set_ylabel("Boresight PnP error\n(% of range)")
    axes[1].set_ylabel("Lateral PnP error\n(% of range)")
    axes[2].set_ylabel("Filter attitude\nerror ($^\\circ$)")
    axes[2].set_xlabel("Time (s)")
    leg = axes[0].legend(ncol=2, loc="upper right")
    for l in leg.get_lines():
        l.set_linewidth(2)
    for ax, s in zip(axes, "abc"):
        panel(ax, f"({s})")
    save(fig, "gnc_paired_errors")


def fig_rendered():
    path = sorted(glob.glob(str(RUNS / "heldout_7f_spin2" / "seed_*")))[0]
    f = pl.read_parquet(Path(path) / "log.parquet")
    t = f["t"].to_numpy() / 60
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.0), sharex=True)
    a = axes.flat
    a[0].plot(t, f["range_m"], color=BLUE)
    a[0].set_ylabel("Range (m)")
    a[1].plot(t, f["shadow_att_err_deg"], color=GREY, lw=0.7, label="frozen filter (shadow)")
    a[1].plot(t, f["att_err_deg"], color=BLUE, lw=0.8, label="MEKF")
    a[1].set_ylabel("Attitude error ($^\\circ$)")
    a[1].legend()
    a[2].plot(t, f["pointing_err_deg"], color=BLUE)
    a[2].axhline(2, color=RED, ls="--", lw=0.8)
    a[2].set_ylabel("Pointing error ($^\\circ$)")
    sig = f["sig_rho_H_y"].to_numpy()
    e = f["rho_err_H_y"].to_numpy()
    a[3].fill_between(t, -3 * sig, 3 * sig, color=BAND, lw=0)
    a[3].plot(t, e, color=BLUE, lw=0.7)
    a[3].set_ylabel("Along-track position\nerror (m), with $\\pm3\\sigma$")
    a[3].set_ylim(-3, 3)
    for ax in axes[1]:
        ax.set_xlabel("Time (min)")
    for ax, s in zip(a, "abcd"):
        panel(ax, f"({s})")
    save(fig, "gnc_rendered_run")
    values["rendered_run"] = Path(path).name


def fig_timing():
    fig, ax = plt.subplots(figsize=(W, 1.9))
    rows = [("YOLO on the GPU", 13.61, 2.63, 0.25), ("YOLO on the CPU", 37.48, 2.63, 0.25)]
    for i, (label, a, b, c) in enumerate(rows):
        ax.barh(i, a, color=BLUE, label="YOLO" if i == 0 else None)
        ax.barh(i, b, left=a, color=GREY, label="PnP" if i == 0 else None)
        ax.barh(i, c, left=a + b, color=AMBER, label="Filter" if i == 0 else None)
        ax.text(a + b + c + 1.5, i, f"{a + b + c:.1f} ms", va="center", fontsize=8)
    ax.axvline(100, color=RED, ls="--", lw=1, label="100 ms frame period")
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_xlabel("Median time per frame (ms)")
    ax.set_xlim(0, 115)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28), fontsize=7)
    ax.invert_yaxis()
    save(fig, "timing_budget")


if __name__ == "__main__":
    for fn in (fig_trajectory, fig_nominal, fig_aborts, fig_envelope, fig_mc, fig_closest, fig_keepout_chain, fig_paired, fig_rendered, fig_timing):
        try:
            print(fn.__name__, flush=True)
            fn()
        except Exception as exc:  # report and continue, so one missing run does not block the rest
            print("FAILED", fn.__name__, repr(exc), flush=True)
    (GEN / "gnc_values.json").write_text(json.dumps(values, indent=1))
    print(json.dumps(values, indent=1))
