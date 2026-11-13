"""Fault detection, isolation and recovery: a stub in 7a (docs/gnc_7a_design.md, section 10).

7a reports the allocation residual and the guidance slack as events; 7d adds the NIS divergence
test, the stuck-thruster isolation and the recovery actions.
"""

from dataclasses import dataclass

from gnc.types import GuidanceCommand, NavEstimate, ThrusterCommand


@dataclass(frozen=True)
class FdirEvents:
    """What FDIR noticed on one control step."""

    slack_violation: bool
    allocation_residual: float


def check(nav: NavEstimate, guidance: GuidanceCommand | None, command: ThrusterCommand, slack_limit: float) -> FdirEvents:
    """Return the FDIR events of this step; no action is taken in 7a."""
    import numpy as np

    slack = guidance.slack_max if guidance is not None else 0.0
    return FdirEvents(bool(slack > slack_limit), float(np.linalg.norm(command.residual)))
