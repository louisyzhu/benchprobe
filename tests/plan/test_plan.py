"""Tests for benchprobe.plan (T12): published results, simulated coverage, refusals.

Published numbers keep the tolerance of the precision they were printed to. The one printed result
that differs (Miller's Eq. 10 example) is tested against both the printed and the recomputed value.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from benchprobe.plan import Components, components, detectable_difference, plan

pytestmark = pytest.mark.smoke

# Six workers × three machines × three repeats: the `Machines` data of R's nlme package, from
# Pinheiro and Bates (2000), Appendix A.14. Rows are workers; columns are machines A, B and C.
MACHINES = np.array(
    [
        [52.0, 52.8, 53.1, 62.1, 62.6, 64.0, 67.5, 67.2, 66.9],
        [51.8, 52.8, 53.1, 59.7, 60.0, 59.0, 61.5, 61.7, 62.3],
        [60.0, 60.2, 58.4, 68.6, 65.8, 69.7, 70.8, 70.6, 71.0],
        [51.1, 52.3, 50.3, 63.2, 62.8, 62.2, 64.1, 66.2, 64.0],
        [50.9, 51.8, 51.4, 64.8, 65.0, 65.4, 72.1, 72.0, 71.1],
        [46.4, 44.8, 49.2, 43.7, 44.2, 43.0, 62.0, 61.4, 60.5],
    ]
).reshape(6, 3, 3)


def long(X):
    m, i, r = np.indices(X.shape).reshape(3, -1)
    return pd.DataFrame({"model": m, "item": i, "run": r, "score": X.ravel()})


def normal_pilot(rng, m, i, r, *, model_item, run):
    return (
        rng.normal(0, 0.2, (m, 1, 1))
        + rng.normal(0, 0.3, (1, i, 1))
        + rng.normal(0, math.sqrt(model_item), (m, i, 1))
        + rng.normal(0, math.sqrt(run), (m, i, r))
    )


# ------------------------------------------------------------------- published results
def test_machines_data_recovers_the_published_components():
    """Worker 22.858, worker × machine 13.909, residual 0.925, as lme4 prints them for a model with
    machines fixed (Meier, *ANOVA and Mixed Models*, section 6.2.1). The data are balanced and no
    estimate is negative, so analysis of variance and REML agree on these three."""
    with pytest.warns(UserWarning, match="3 items"):
        c = components(long(MACHINES))
    assert c.model == pytest.approx(22.858, abs=5e-4)
    assert c.model_item == pytest.approx(13.909, abs=5e-4)
    assert c.run == pytest.approx(0.925, abs=5e-4)
    assert (c.n_models, c.n_items, c.n_runs) == (6, 3, 3)


def test_miller_sample_size_example():
    """Miller (2024), section 5, Eq. 9: ω² = 1/9, no run noise, a 3-point difference → 969."""
    c = Components.from_values(model_item=1 / 18, run=0.0)
    row = plan(c, difference=0.03).iloc[0]
    assert row["items"] == 969
    assert pd.isna(row["items_low"]) and pd.isna(row["items_high"])


@pytest.mark.parametrize(
    ("runs", "printed", "recomputed"), [(1, 0.132, 0.1327), (10, 0.075, 0.0757)]
)
def test_miller_detectable_effect_example(runs, printed, recomputed):
    """Miller (2024), section 5, Eq. 10: ω² = 1/9, run variance 1/6 per model, 198 items."""
    c = Components.from_values(model_item=1 / 18, run=1 / 6)
    d = detectable_difference(c, items=198, runs=runs)
    assert d.point == pytest.approx(recomputed, abs=5e-5)
    assert d.point == pytest.approx(printed, abs=1e-3)  # the paper prints slightly less
    assert math.isnan(d.low) and math.isnan(d.high)


# ------------------------------------------------------------------- against direct computation
def test_components_match_the_textbook_sums_of_squares():
    X = normal_pilot(np.random.default_rng(3), 4, 40, 3, model_item=0.03, run=0.09)
    c = components(long(X).sample(frac=1, random_state=1))  # row order must not matter
    m, i, r = X.shape
    cell, by_m, by_i, g = X.mean(2), X.mean((1, 2)), X.mean((0, 2)), X.mean()
    ms_m = i * r * ((by_m - g) ** 2).sum() / (m - 1)
    ms_i = m * r * ((by_i - g) ** 2).sum() / (i - 1)
    ms_mi = r * ((cell - by_m[:, None] - by_i + g) ** 2).sum() / ((m - 1) * (i - 1))
    ms_e = ((X - cell[:, :, None]) ** 2).sum() / (m * i * (r - 1))
    assert c.run == pytest.approx(ms_e)
    assert c.model_item == pytest.approx((ms_mi - ms_e) / r)
    assert c.model == pytest.approx((ms_m - ms_mi) / (i * r))
    assert c.item == pytest.approx((ms_i - ms_mi) / (m * r))
    assert c.cell == pytest.approx(c.model_item + c.run / r)


def test_leave_one_out_values_match_refitting_without_the_item():
    X = normal_pilot(np.random.default_rng(4), 3, 31, 2, model_item=0.03, run=0.09)
    c = components(long(X))
    for k in (0, 17, 30):
        refit = components(long(np.delete(X, k, axis=1)))
        assert c._without_item[k] == pytest.approx([refit.cell, refit.run])


def test_plan_and_detectable_difference_are_inverses():
    c = components(
        long(normal_pilot(np.random.default_rng(5), 3, 60, 2, model_item=0.03, run=0.09))
    )
    for _, row in plan(c, difference=0.04, runs=(1, 2, 6)).iterrows():
        r = row["runs"]
        assert detectable_difference(c, items=row["items"], runs=r).point <= 0.04
        assert detectable_difference(c, items=row["items"] - 1, runs=r).point > 0.04
        assert detectable_difference(c, items=row["items_high"], runs=r).high <= 0.04
        assert row["items_low"] < row["items"] < row["items_high"]
        assert row["answers_per_model"] == row["items"] * r


def test_achieved_power_matches_the_plan():
    """A study run at the planned size detects the planned difference about 80 % of the time."""
    model_item, run, difference = 0.03, 0.09, 0.05
    c = Components.from_values(model_item=model_item, run=run)
    n = int(plan(c, difference=difference, runs=2)["items"].iloc[0])
    rng = np.random.default_rng(6)
    sims = 4000
    d = (
        difference
        + rng.normal(0, math.sqrt(2 * model_item), (sims, n))
        + rng.normal(0, math.sqrt(2 * run / 2), (sims, n))
    )
    t = d.mean(1) / (d.std(1, ddof=1) / math.sqrt(n))
    assert (np.abs(t) > 1.959964).mean() == pytest.approx(0.80, abs=0.02)


# ------------------------------------------------------------------- the interval
def right_wrong(rng, ability, i, r, item_sd, model_item_sd):
    logit = (
        ability[:, None]
        + rng.normal(0, item_sd, (1, i))
        + rng.normal(0, model_item_sd, (len(ability), i))
    )
    p = 1 / (1 + np.exp(-logit))
    return (rng.random((*p.shape, r)) < p[..., None]).astype(float)


def right_wrong_truth(ability, item_sd, model_item_sd):
    rng = np.random.default_rng(0)
    big = ability[:, None] + rng.normal(0, item_sd, 200_000)
    p = 1 / (1 + np.exp(-(big + rng.normal(0, model_item_sd, big.shape))))
    cov, m = np.cov(p), len(ability)
    between = (cov.sum() - np.trace(cov)) / (m * (m - 1))
    return np.trace(cov) / m - between, float((p * (1 - p)).mean())


@pytest.mark.parametrize("kind", ["normal", "right_wrong"])
def test_interval_covers_the_true_detectable_difference(kind):
    """95 % intervals from two-run pilots, planned to one, two and ten runs. The right/wrong setting
    has widely varying item difficulty. The simulation error of each rate is about 0.35 points."""
    rng, sims, hits = np.random.default_rng(20261226), 4000, {1: 0, 2: 0, 10: 0}
    ability = np.linspace(-0.5, 0.9, 5)
    truth = (0.03, 0.09) if kind == "normal" else right_wrong_truth(ability, 3.0, 1.0)
    for _ in range(sims):
        if kind == "normal":
            X = normal_pilot(rng, 5, 50, 2, model_item=truth[0], run=truth[1])
        else:
            X = right_wrong(rng, ability, 50, 2, 3.0, 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = components(long(X))
        for r in hits:
            true = detectable_difference(
                Components.from_values(model_item=truth[0], run=truth[1]), items=200, runs=r
            ).point
            d = detectable_difference(c, items=200, runs=r)
            hits[r] += d.low <= true <= d.high
    for r, hit in hits.items():
        assert 0.92 <= hit / sims <= 0.99, f"{kind}, {r} runs: {hit}/{sims}"


# ------------------------------------------------------------------- one-run pilots
def test_one_run_pilot_plans_one_run_and_refuses_more():
    X = normal_pilot(np.random.default_rng(7), 3, 40, 1, model_item=0.03, run=0.09)
    frame = long(X)
    c = components(frame.drop(columns="run"), run=None)
    assert math.isnan(c.model_item) and math.isnan(c.run) and c.n_runs == 1
    assert c.cell == components(frame).cell
    d = detectable_difference(c, items=100)
    assert d.low < d.point < d.high
    with pytest.raises(ValueError, match="one run per item"):
        plan(c, difference=0.05, runs=(1, 2))


# ------------------------------------------------------------------- awkward pilots
def test_negative_estimate_is_shown_warned_about_and_counted_as_zero():
    X = np.zeros((2, 40, 2))
    X[:, :, 0] = 1.0  # every cell averages 0.5 …
    X[0, 0, 1] = 1.0  # … but one
    with pytest.warns(UserWarning, match="negative variance estimate for .*model_item"):
        c = components(long(X))
    assert c.model_item < 0
    with pytest.warns(UserWarning, match="one item supplies"):
        d = detectable_difference(c, items=100, runs=5)
    assert d.point == pytest.approx(2.801585 * math.sqrt(2 * c.run / 5 / 100), rel=1e-6)


def test_no_interval_when_one_item_supplies_the_variation():
    X = np.zeros((2, 40, 2))
    X[0, 0] = 1.0, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = components(long(X))
    with pytest.warns(UserWarning, match="one item supplies"):
        d = detectable_difference(c, items=100)
    assert d.point > 0 and math.isnan(d.low) and math.isnan(d.high)


def test_identical_repeats_leave_only_model_by_item_variance():
    X = np.random.default_rng(8).random((3, 40, 1)) + np.linspace(0, 1, 40)[:, None]
    X = np.repeat(X, 2, axis=2)
    c = components(long(X))
    assert c.run == 0
    assert detectable_difference(c, items=50, runs=1) == detectable_difference(c, items=50, runs=9)


def test_constant_gap_between_models_is_refused():
    X = np.random.default_rng(9).random((1, 40, 1)) + np.array([0.0, 0.1]).reshape(2, 1, 1)
    with pytest.raises(ValueError, match="no variation"):
        components(long(X))


def test_unbalanced_pilot_lists_the_gaps():
    frame = long(np.random.default_rng(10).random((3, 40, 2)))
    short = frame.drop(frame.index[(frame.model == 1) & (frame.item == 7)])
    with pytest.raises(ValueError, match=r"1 of 120 .* fewer than 2 runs. First: \(1, 7\): 0"):
        components(short)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns="run"), "run=None"),
        (lambda f: f.drop(columns="score"), "no column 'score'"),
        (lambda f: f.assign(score=f.score.where(f.index != 3)), "1 scores are missing"),
        (lambda f: f.assign(item=f.item.where(f.index != 3)), "missing values"),
        (lambda f: pd.concat([f, f.iloc[:2]]), "2 repeated"),
        (lambda f: f[f.model == 0], "at least 2 models"),
    ],
)
def test_bad_frames_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        components(change(long(np.random.default_rng(11).random((3, 40, 2)))))


# ------------------------------------------------------------------- plan arguments
def test_max_items_marks_what_is_out_of_reach():
    c = components(
        long(normal_pilot(np.random.default_rng(12), 3, 60, 2, model_item=0.01, run=0.09))
    )
    free = plan(c, difference=0.05, runs=(1, 10))
    limit = int(free["items"].iloc[1])
    capped = plan(c, difference=0.05, runs=(1, 10), max_items=limit)
    assert capped["reachable"].tolist() == [False, True]
    assert capped["note"].iloc[0] == f"needs {free['items'].iloc[0]} items and {limit} exist"
    assert "upper limit" in capped["note"].iloc[1]
    assert free["reachable"].all() and (free["note"] == "").all()


@pytest.mark.parametrize(
    "bad",
    [
        {"difference": 0},
        {"difference": math.nan},
        {"runs": 0},
        {"runs": 1.5},
        {"runs": ()},
        {"runs": math.inf},
        {"alpha": 0},
        {"power": 1},
        {"max_items": 1},
    ],
)
def test_bad_plan_arguments_are_refused(bad):
    c = Components.from_values(model_item=0.05, run=0.1)
    with pytest.raises(ValueError):
        plan(c, **({"difference": 0.05} | bad))


@pytest.mark.parametrize("values", [(-0.1, 0.2), (0.0, 0.0), (math.nan, 0.1), (math.inf, 0.1)])
def test_bad_published_components_are_refused(values):
    with pytest.raises(ValueError):
        Components.from_values(model_item=values[0], run=values[1])
