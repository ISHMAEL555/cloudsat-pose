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
    subgraph sensing [Synthetic vision, 10 Hz, 7b]
        PNP[measurement_model.generate<br/>PnP pose + R, errors, outliers]
    end
    subgraph loop [GNC, 10 Hz]
        NAV[navigation.step<br/>guard, MEKF pose + spin,<br/>CW EKF rho, v; 7a: perfect]
        MM[mode_manager.update<br/>INIT: attitude + nav convergence gates,<br/>APPROACH, HOLD, ABORT]
        GUI[guidance.plan, 1 Hz<br/>MPC on CW, OSQP]
        PNT[pointing.command<br/>boresight on target]
        CTL[control.wrench<br/>attitude PD + guidance force]
        ABT[abort.force<br/>burn closed on measured delta-v]
        ALL[allocation.allocate<br/>BVLS, 12 thrusters]
        PUL[pulses.apply<br/>20 ms minimum on-time, 7b]
        FD[fdir.check<br/>7a stub: slack, residual]
    end
    DYN -- TruthState --> PNP
    PNP -- PnpMeasurement --> NAV
    DYN -- "TruthState (chaser attitude, known)" --> NAV
    DYN -- TruthState --> ACC
    ACC -- ImuSample --> ABT
    ACC -- "specific force, in a burn" --> NAV
    PUL -- "ThrusterCommand, last step" --> NAV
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
    ALL -- ThrusterCommand --> PUL
    PUL -- ThrusterCommand --> DYN
    PUL -- ThrusterCommand --> FD
    GUI -- GuidanceCommand --> FD
```

Configuration: `configs/gnc/vehicle.yaml` (mass, inertia, thrusters, accelerometer),
`configs/gnc/gnc.yaml` (rates, MPC, pointing, control, allocation, modes, abort),
`configs/gnc/scenario_*.yaml` (orbit, initial state, target spin, hold, corridor, keep-out, scripted
abort). A run writes `results/gnc/<name>/` with the configs as used, `provenance.json` (seed, config
hash, git commit, dirty flag), `log.parquet` (one row per control step) and `summary.json` (the
requirement measurements and the per-stage latency).

What changes per sub-phase: 7b (done) adds `navigation.step` with the Gauss-Markov MEKF with
Euler-equation propagation (operational since the 7b review; the frozen Phase 6 model runs as a
shadow) for the target's pose and spin and the CW EKF for the relative motion, fed by the synthetic PnP
generator `measurement_model.generate`, and the pulse accumulator behind the allocator; the 7a
perfect navigation stays selectable per scenario (`navigation: truth | filter`). The chaser's own
attitude is taken from the truth (no star tracker or gyro model, a known limit). 7c replaces
`measurement_model.generate` with rendered frames through the Phase 3 and 4 pipeline; 7d fills
`fdir.check` and ports the filters to C++. Configuration added in 7b: `configs/gnc/errors.yaml`
(the measurement-error model, each block marked measured or assumed) and `configs/gnc/nav.yaml`
(the filters; the MEKF constants are read from `configs/final.yaml`).
