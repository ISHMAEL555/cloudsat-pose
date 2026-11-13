# GNC architecture

One diagram of the closed loop in `gnc/`, kept current through Phase 7. Each box is one module
with one public call; the labels on the arrows are the dataclasses of `gnc/types.py` that cross the
boundary. No module reaches into another's internals; `gnc/sim.py` is the only one that sees all of
them, schedules the rates (truth 100 Hz, control 10 Hz, guidance 1 Hz) and writes the log.

```mermaid
flowchart LR
    subgraph truth [Truth, 100 Hz]
        DYN[dynamics.step<br/>CW translation, Euler's equations]
        ACC[sensors.measure<br/>accelerometer model]
    end
    subgraph loop [GNC, 10 Hz]
        NAV[navigation.update<br/>7a: truth; 7b: MEKF + CW EKF]
        MM[mode_manager.update<br/>INIT, APPROACH, HOLD, ABORT]
        GUI[guidance.plan, 1 Hz<br/>MPC on CW, OSQP]
        PNT[pointing.command<br/>boresight on target]
        CTL[control.wrench<br/>attitude PD + guidance force]
        ABT[abort.force<br/>burn closed on measured delta-v]
        ALL[allocation.allocate<br/>BVLS, 12 thrusters]
        FD[fdir.check<br/>7a stub: slack, residual]
    end
    DYN -- TruthState --> NAV
    DYN -- TruthState --> ACC
    ACC -- ImuSample --> ABT
    NAV -- NavEstimate --> MM
    NAV -- NavEstimate --> GUI
    NAV -- NavEstimate --> PNT
    NAV -- NavEstimate --> CTL
    MM -- ModeState --> GUI
    MM -- ModeState --> ABT
    GUI -- GuidanceCommand --> CTL
    PNT -- AttitudeCommand --> CTL
    CTL -- Wrench --> ALL
    ABT -- Wrench, force part --> ALL
    ALL -- ThrusterCommand --> DYN
    ALL -- ThrusterCommand --> FD
    GUI -- GuidanceCommand --> FD
```

Configuration: `configs/gnc/vehicle.yaml` (mass, inertia, thrusters, accelerometer),
`configs/gnc/gnc.yaml` (rates, MPC, pointing, control, allocation, modes, abort),
`configs/gnc/scenario_*.yaml` (orbit, initial state, target spin, hold, corridor, keep-out, scripted
abort). A run writes `results/gnc/<name>/` with the configs as used, `provenance.json` (seed, config
hash, git commit, dirty flag), `log.parquet` (one row per control step) and `summary.json` (the
requirement measurements and the per-stage latency).

What changes per sub-phase: 7b replaces `navigation.update`; 7c feeds it from rendered frames
through the Phase 3 and 4 pipeline; 7d fills `fdir.check` and the Monte Carlo driver, and ports the
filter to C++. The interfaces stay as drawn.
