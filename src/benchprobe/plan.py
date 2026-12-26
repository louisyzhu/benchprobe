"""Study planner: how many items and runs an evaluation needs to separate two models (ticket T12).

A small pilot gives the variance components, and the components give the smallest difference between
two models that a larger evaluation would detect, or the number of items it needs to detect a
difference you name. Both carry a 95 % interval, because a small pilot estimates them with error::

    pilot = components(scores)                         # model, item, run, score in long form
    detectable_difference(pilot, items=500, runs=1)    # Interval(point, low, high)
    plan(pilot, difference=0.03, runs=(1, 3, 5))       # one row per design

The design is models × items, crossed, with ``runs`` repeated answers inside each cell. The variance
of the difference between two model means over ``I`` items and ``R`` runs is ``2 * V / I``, where
``V = σ²(model×item) + σ²(run) / R``. This is textbook generalisability theory, and it is the
quantity in Miller (2024, arXiv:2411.00640, Eqs. 9 and 10) with ``ω² = 2 σ²(model×item)``.

What the answers assume:

* the same items are given to both models, and new items resemble the pilot's;
* one pair of models resembles another. The components are averages over the pilot's models;
* the difference of two means is close to normal, so designs of a few items are out of reach;
* one comparison is made. Nothing is adjusted for comparing many models;
* items are independent. Questions that share a passage carry less information than the plan says;
* the scoring is fixed. Where a human or a model judges the answers, differences between judges are
  not in the plan.

When every answer costs the same and new items can be had, one run per item is the best use of a
budget. Extra runs help when the benchmark has a fixed number of items.

The interval leaves out one item at a time (the jackknife) to get limits for the two variances, then
combines them by the method of variance estimates recovery (Zou and Donner, 2008,
doi:10.1002/sim.3095). Its simulated coverage is in ``docs/reproducibility.md``.

This module reads scores and runs no model (SPEC §1a).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as t_dist

__all__ = ["Components", "Interval", "components", "detectable_difference", "plan"]

MIN_ITEMS = 30
"""Pilots with fewer items than this draw a warning: simulated coverage fell to 92 % at 20 items."""


class Interval(NamedTuple):
    """An estimate with its 95 % limits, which are ``NaN`` where the pilot cannot supply them."""

    point: float
    low: float
    high: float


@dataclass(frozen=True, eq=False)
class Components:
    """Variance components of a models × items pilot, on the squared scale of the scores.

    ``model``, ``item``, ``model_item`` and ``run`` are the estimates, negative where the arithmetic
    makes them so. A pilot with one run per item cannot separate the last two: both are ``NaN`` and
    ``cell`` holds their sum. In general ``cell`` is ``model_item + run / n_runs``.

    Build one from published components with :meth:`from_values`. It then has no interval.
    """

    model: float
    item: float
    model_item: float
    run: float
    cell: float
    n_models: int | None = None
    n_items: int | None = None
    n_runs: int = 1
    _without_item: np.ndarray | None = field(default=None, repr=False)
    """``cell`` and ``run`` re-estimated with each item left out, shape ``(n_items, 2)``."""

    @classmethod
    def from_values(
        cls, *, model_item: float, run: float, model: float = math.nan, item: float = math.nan
    ) -> Components:
        """Components known from elsewhere, such as a published table."""
        if not (model_item >= 0 and run >= 0 and 0 < model_item + run < math.inf):
            raise ValueError("model_item and run must be finite, not negative, and not both zero")
        return cls(model, item, float(model_item), float(run), float(model_item + run))


# --------------------------------------------------------------------------------------------
# Variance components
# --------------------------------------------------------------------------------------------


def components(
    scores: pd.DataFrame,
    *,
    model: str = "model",
    item: str = "item",
    run: str | None = "run",
    score: str = "score",
) -> Components:
    """Variance components of a balanced pilot in long form, one row per answer.

    ``run`` names the column that tells repeated answers apart; pass ``None`` for a pilot with one
    answer per model and item. Every model must have answered every item equally often. A pilot with
    gaps is refused and the gaps are listed, because filling them in would invent data.

    The estimates come from the two-way random-effects analysis of variance. A negative one is
    returned as it is, with a warning.
    """
    X = _balanced(scores, model, item, run, score)
    n_m, n_i, n_r = X.shape
    means = X.mean(axis=2)
    grand = means.mean()
    var_m = ((means.mean(axis=1) - grand) ** 2).sum() / (n_m - 1)
    var_i = ((means.mean(axis=0) - grand) ** 2).sum() / (n_i - 1)
    # Per-item sums are enough to leave any one item out without refitting.
    centred = means - means.mean(axis=0)
    squares, by_model = (centred**2).sum(axis=0), centred.sum(axis=1)
    cell = (squares.sum() - (by_model**2).sum() / n_i) / ((n_m - 1) * (n_i - 1))
    within = X.var(axis=2, ddof=1).mean(axis=0) if n_r > 1 else np.full(n_i, math.nan)
    noise = float(within.mean())
    if cell <= 1e-12 * max(1.0, float((X**2).mean())):
        raise ValueError(
            "the models differ by the same amount on every item, so the pilot shows no variation "
            "to plan from"
        )

    without = None
    if n_i > 2:
        rest = ((by_model[:, None] - centred) ** 2).sum(axis=0) / (n_i - 1)
        cell_without = (squares.sum() - squares - rest) / ((n_m - 1) * (n_i - 2))
        without = np.column_stack([cell_without, (within.sum() - within) / (n_i - 1)])

    out = Components(
        model=float(var_m - cell / n_i),
        item=float(var_i - cell / n_m),
        model_item=float(cell - noise / n_r),
        run=noise,
        cell=float(cell),
        n_models=n_m,
        n_items=n_i,
        n_runs=n_r,
        _without_item=without,
    )
    negative = [name for name in ("model", "item", "model_item") if getattr(out, name) < 0]
    if negative:
        warnings.warn(
            f"negative variance estimate for {', '.join(negative)}. "
            "A negative model_item counts as zero in a plan; the others do not enter one",
            stacklevel=2,
        )
    if n_i < MIN_ITEMS:
        warnings.warn(
            f"the pilot has {n_i} items. Below {MIN_ITEMS} the 95 % intervals can cover less "
            "than they claim",
            stacklevel=2,
        )
    return out


def _balanced(
    scores: pd.DataFrame, model: str, item: str, run: str | None, score: str
) -> np.ndarray:
    """The scores as a models × items × runs array, or an error naming what is missing."""
    keys = [model, item] + ([run] if run is not None else [])
    absent = [c for c in [*keys, score] if c not in scores.columns]
    if absent:
        hint = "; pass run=None for one answer per model and item" if run in absent else ""
        raise ValueError(f"scores has no column {', '.join(map(repr, absent))}{hint}")
    if scores[keys].isna().any(axis=None):
        raise ValueError(f"missing values in {', '.join(map(repr, keys))}")
    values = scores[score].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{int((~np.isfinite(values)).sum())} scores are missing or not finite")
    repeated = scores.duplicated(keys)
    if repeated.any():
        first = tuple(scores.loc[repeated, keys].iloc[0])
        raise ValueError(f"{int(repeated.sum())} repeated ({', '.join(keys)}) rows. First: {first}")

    m_codes, models = pd.factorize(scores[model], sort=True)
    i_codes, items = pd.factorize(scores[item], sort=True)
    if len(models) < 2 or len(items) < 2:
        raise ValueError(
            f"a pilot needs at least 2 models and 2 items, not {len(models)} and {len(items)}"
        )
    counts = np.zeros((len(models), len(items)), dtype=int)
    np.add.at(counts, (m_codes, i_codes), 1)
    n_r = int(counts.max())
    gaps = np.argwhere(counts < n_r)
    if len(gaps):
        shown = ", ".join(f"({models[m]}, {items[i]}): {counts[m, i]}" for m, i in gaps[:5])
        raise ValueError(
            f"unbalanced pilot: {len(gaps)} of {counts.size} (model, item) cells have fewer than "
            f"{n_r} runs. First: {shown}. Collect them, or drop the items or models concerned"
        )
    order = np.lexsort((i_codes, m_codes))
    return values[order].reshape(len(models), len(items), n_r)


# --------------------------------------------------------------------------------------------
# Projection to another design
# --------------------------------------------------------------------------------------------


def detectable_difference(
    components: Components, *, items: int, runs: int = 1, alpha: float = 0.05, power: float = 0.8
) -> Interval:
    """Smallest true difference between two models that ``items`` × ``runs`` detects.

    ``alpha`` is the two-sided error rate and ``power`` the chance of detecting a difference of this
    size. The result is in the units of the scores.
    """
    items = _whole("items", items, least=2)
    z = _z(alpha, power)
    return Interval(*(z * math.sqrt(2 * v / items) for v in _per_item(components, runs)))


def plan(
    components: Components,
    *,
    difference: float,
    runs: Iterable[int] | int = (1,),
    max_items: int | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
) -> pd.DataFrame:
    """Items needed to detect ``difference`` between two models, one row per number of runs.

    ``items`` is the estimate and ``items_low`` to ``items_high`` its 95 % interval; planning on
    ``items_high`` guards against an unlucky pilot. ``answers_per_model`` is ``items × runs``.

    ``max_items`` is the number of items that exist. A design needing more has ``reachable`` False,
    and ``note`` says why. A reachable design whose upper limit exceeds ``max_items`` says so too.
    """
    if not 0 < difference < math.inf:
        raise ValueError(f"difference must be positive and finite, not {difference!r}")
    if max_items is not None:
        max_items = _whole("max_items", max_items, least=2)
    designs = list(runs) if isinstance(runs, Iterable) else [runs]
    if not designs:
        raise ValueError("runs is empty")
    factor = 2 * (_z(alpha, power) / difference) ** 2
    rows = []
    for r in designs:
        point, low, high = (_items(factor * v) for v in _per_item(components, r))
        reachable, note = True, ""
        if max_items is not None and point > max_items:
            reachable, note = False, f"needs {point} items and {max_items} exist"
        elif max_items is not None and high is not pd.NA and high > max_items:
            note = f"the upper limit exceeds the {max_items} items that exist"
        rows.append((int(r), point, low, high, point * int(r), reachable, note))
    columns = ["runs", "items", "items_low", "items_high", "answers_per_model", "reachable", "note"]
    return pd.DataFrame(rows, columns=columns).astype({"items_low": "Int64", "items_high": "Int64"})


def _per_item(c: Components, runs: int) -> Interval:
    """``V = σ²(model×item) + σ²(run)/runs`` with its interval."""
    runs = _whole("runs", runs, least=1)
    if math.isnan(c.run):
        if runs != 1:
            raise ValueError(
                "the pilot has one run per item, so run noise cannot be separated from the "
                "model × item differences; a plan with more runs needs a pilot with at least 2"
            )
        shift, noise = 0.0, 0.0
    else:
        shift, noise = 1 / runs - 1 / c.n_runs, c.run
    raw = c.cell + shift * noise
    point = max(raw, noise / runs)
    if c._without_item is None:
        return Interval(point, math.nan, math.nan)

    cells = c._without_item[:, 0]
    noises = c._without_item[:, 1] if noise > 0 else np.zeros(len(cells))
    if cells.min() <= 0 or (noise > 0 and noises.min() <= 0):
        warnings.warn(
            "one item supplies all the variation in the pilot, so no interval is given",
            stacklevel=3,
        )
        return Interval(point, math.nan, math.nan)
    cell_low, cell_high = _jackknife_limits(c.cell, cells)
    noise_low, noise_high = _jackknife_limits(noise, noises) if noise > 0 else (0.0, 0.0)
    varies = noises.std() > 0 and cells.std() > 0
    rho = float(np.corrcoef(cells, noises)[0, 1]) if varies else 0.0

    # Zou and Donner (2008): each limit of the sum recovers the variances from the limits of the
    # parts. Subtracting run noise (more runs than the pilot had) swaps its limits and the sign.
    down, up = abs(shift) * (noise - noise_low), abs(shift) * (noise_high - noise)
    if shift < 0:
        down, up, rho = up, down, -rho
    below, above = c.cell - cell_low, cell_high - c.cell
    low = raw - math.sqrt(max(below**2 + down**2 + 2 * rho * below * down, 0.0))
    high = raw + math.sqrt(max(above**2 + up**2 + 2 * rho * above * up, 0.0))
    # σ²(model×item) is not negative, so V is at least the run noise that remains.
    return Interval(point, max(low, noise_low / runs), max(high, noise_high / runs))


def _jackknife_limits(estimate: float, without: np.ndarray) -> tuple[float, float]:
    """95 % limits for a variance from its leave-one-out values, on the log scale."""
    logs, n = np.log(without), len(without)
    se = math.sqrt((n - 1) / n * float(((logs - logs.mean()) ** 2).sum()))
    spread = math.exp(float(t_dist.ppf(0.975, n - 1)) * se)
    return estimate / spread, estimate * spread


def _z(alpha: float, power: float) -> float:
    if not (0 < alpha < 1 and 0 < power < 1 and power > alpha / 2):
        raise ValueError("alpha and power must lie between 0 and 1, with power above alpha / 2")
    return float(norm.ppf(1 - alpha / 2) + norm.ppf(power))


def _items(n: float):
    """Whole items, at least 2 and with none added by rounding error; ``pd.NA`` for ``NaN``."""
    return pd.NA if math.isnan(n) else max(math.ceil(n * (1 - 1e-12)), 2)


def _whole(name: str, value: int, *, least: int) -> int:
    if not float(value).is_integer() or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}, not {value!r}")
    return int(value)
