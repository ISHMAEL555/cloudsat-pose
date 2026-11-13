"""Filter consistency over an ensemble of runs, and rate bounds (docs/gnc_7b_design.md, section 6.2).

At each time step the NEES (or NIS) of the runs that have a value there is averaged; for a
consistent filter N times that average is chi-square with N n degrees of freedom, so the
two-sided 95% band is chi2(N n) / N at 2.5% and 97.5%. Runs differ in length and in when their
filters start, so N is counted per step. Rates (outlier rejection, false aborts) get exact
Clopper-Pearson bounds, one- or two-sided as stated at the call.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta, chi2

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Ensemble:
    """Per-step ensemble average, run count and the 95% band, and the share of steps inside it."""

    mean: FloatArray
    count: NDArray[np.int64]
    lower: FloatArray
    upper: FloatArray
    dof: int

    @property
    def inside(self) -> float:
        """Return the fraction of steps with at least one run whose average is inside the band."""
        valid = self.count > 0
        within = (self.mean >= self.lower) & (self.mean <= self.upper)
        return float(np.mean(within[valid])) if valid.any() else float("nan")

    @property
    def above(self) -> float:
        """Return the fraction of steps above the band (the filter is optimistic there)."""
        valid = self.count > 0
        return float(np.mean((self.mean > self.upper)[valid])) if valid.any() else float("nan")

    @property
    def below(self) -> float:
        """Return the fraction of steps below the band (the filter is pessimistic there)."""
        valid = self.count > 0
        return float(np.mean((self.mean < self.lower)[valid])) if valid.any() else float("nan")


def ensemble(series: FloatArray, dof: int, level: float = 0.95) -> Ensemble:
    """Return the ensemble statistics of a (runs, steps) array with NaN where a run has no value."""
    values = np.asarray(series, dtype=float)
    count = np.sum(np.isfinite(values), axis=0)
    with np.errstate(invalid="ignore"):
        mean = np.where(count > 0, np.nansum(values, axis=0) / np.maximum(count, 1), np.nan)
    tail = (1.0 - level) / 2.0
    safe = np.maximum(count, 1)
    lower = np.where(count > 0, chi2.ppf(tail, safe * dof) / safe, np.nan)
    upper = np.where(count > 0, chi2.ppf(1.0 - tail, safe * dof) / safe, np.nan)
    return Ensemble(mean, count.astype(np.int64), lower, upper, dof)


def clopper_pearson(successes: int, trials: int, level: float = 0.95, side: str = "lower") -> tuple[float, float]:
    """Return the exact bound(s) on a proportion: side "lower" or "upper" (one-sided at level), or "two"."""
    if trials <= 0:
        return float("nan"), float("nan")
    k, n = successes, trials
    if side == "two":
        alpha = (1.0 - level) / 2.0
        low = 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))
        high = 1.0 if k == n else float(beta.ppf(1.0 - alpha, k + 1, n - k))
        return low, high
    alpha = 1.0 - level
    if side == "lower":
        return (0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))), 1.0
    if side == "upper":
        return 0.0, (1.0 if k == n else float(beta.ppf(1.0 - alpha, k + 1, n - k)))
    raise ValueError("side must be lower, upper or two")


def plot(axis, times: FloatArray, result: Ensemble, label: str, colour: str = "#2f6db5") -> None:
    """Draw the ensemble average and its 95% band on a matplotlib axis, log scale."""
    axis.fill_between(times, result.lower, result.upper, color="#9a9a9a", alpha=0.3, lw=0, label=f"95% band, chi2(N {result.dof}) / N")
    axis.plot(times, result.mean, color=colour, lw=0.8, label=f"{label}: {100 * result.inside:.0f}% inside")
    axis.axhline(result.dof, color="k", lw=0.6, ls="--")
    axis.set_yscale("log")
    axis.grid(alpha=0.3, which="both")
