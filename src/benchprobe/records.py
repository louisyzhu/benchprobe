"""Readers for evaluation records that already exist, starting with Every Eval Ever (ticket T11).

`Every Eval Ever <https://github.com/evaleval/every_eval_ever>`_ is the EvalEval Coalition's shared
format for evaluation results. A run is one aggregate ``<uuid>.json`` with, optionally, one
``<uuid>_samples.jsonl`` of item-level scores beside it. The coalition's own converters produce the
format from Inspect, HELM and lm-evaluation-harness logs, so this one reader serves those too.

The functions here read local files and do bookkeeping. They download nothing, run no model, rescore
no answer and estimate nothing (SPEC §1a, rule 4)::

    results = read_results("data/helm_capabilities")   # one row per published score
    sm = to_matrix(results)                            # a ScoreMatrix for the four layers

Three choices protect the numbers downstream:

* a score becomes a proportion only when its record declares a 0–1 or 0–100 scale on which higher is
  better. Anything else keeps ``raw_score``, gets ``NaN`` in ``score`` and a reason in ``excluded``;
* a column of the matrix never mixes evaluators or harnesses unless you ask for it;
* item-level files are compared with the aggregate that published them (:func:`check_samples`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from benchprobe.scores import ScoreMatrix

__all__ = ["RecordError", "check_samples", "read_results", "read_samples", "to_matrix"]

SCHEMA_VERSIONS = ("0.2", "0.3")
"""Schema releases (major.minor) the reader has been checked against; others are refused."""

_SAMPLES_SUFFIX = "_samples.jsonl"
_UNITS = {
    None: (1.0, 100.0),
    "proportion": (1.0,),
    "percent": (100.0,),
    "percentage": (100.0,),
    "points": (1.0, 100.0),
    "score": (1.0, 100.0),
}
"""Units that can be read as a proportion, with the maximum score each is consistent with."""

_NOT_PROPORTIONS = frozenset(
    "rank elo cost latency count length correlation standard_error standard_deviation".split()
)
"""Metric kinds that are not shares of anything, whatever bounds the record declares."""

Source = str | os.PathLike | Iterable[str | os.PathLike]


class RecordError(ValueError):
    """A file is not a record this reader understands, or contradicts the record beside it."""


# -------------------------------------------------------------------- aggregate results
def read_results(source: Source) -> pd.DataFrame:
    """Every published score in ``source``, one row each.

    ``source`` is a file, a folder (searched recursively for ``*.json``) or an iterable of either.

    ``score`` is the proportion in [0, 1], or ``NaN`` with the reason in ``excluded``;
    ``raw_score`` is the number as published. ``standard_error`` is on the scale of ``score`` and
    ``NaN`` where the record states none. ``item`` joins dataset, evaluation and metric, because
    names such as "Mean score" or "overall" recur across datasets.
    """
    rows = []
    for path in _files(source, ".json"):
        record = _aggregate(path)
        for result in record["evaluation_results"]:
            rows.append(_result_row(path, record, result))
    if not rows:
        raise RecordError(f"no aggregate records (*.json) found in {source!r}")
    return pd.DataFrame(rows)


def _result_row(path: Path, record: dict, result: dict) -> dict:
    metric, details = result["metric_config"], result["score_details"]
    raw = float(details["score"])
    divisor, excluded = _scale(metric, raw)
    uncertainty = details.get("uncertainty") or {}
    se = (uncertainty.get("standard_error") or {}).get("value")
    dataset, evaluation = result["source_data"].get("dataset_name"), result["evaluation_name"]
    metric_label = metric.get("metric_id") or metric.get("metric_name")
    return {
        "model": record["model_info"]["id"],
        "item": _label(dataset, evaluation, metric_label),
        "score": raw / divisor if divisor else np.nan,
        "raw_score": raw,
        "excluded": excluded,
        "standard_error": se / divisor if divisor and se is not None else np.nan,
        "n_samples": uncertainty.get("num_samples"),
        "model_name": record["model_info"].get("name"),
        "dataset": dataset,
        "evaluation": evaluation,
        "metric": metric_label,
        "source": _source_label(record),
        "evaluation_id": record["evaluation_id"],
        "path": str(path),
    }


def _scale(metric: dict, raw: float) -> tuple[float | None, str | None]:
    """The divisor that makes ``raw`` a proportion, or ``None`` and the reason there is none."""
    if metric["lower_is_better"]:
        return None, "lower is better"
    if metric.get("metric_kind") in _NOT_PROPORTIONS:
        return None, f"metric kind {metric['metric_kind']!r} is not a proportion"
    if metric.get("metric_unit") not in _UNITS:
        return None, f"unit {metric['metric_unit']!r} is not a proportion"
    low, high = _bound(metric.get("min_score")), _bound(metric.get("max_score"))
    if metric.get("score_type") == "binary" and low is None and high is None:
        low, high = 0.0, 1.0  # the schema asks for bounds on continuous metrics only
    if low is None or high is None:
        return None, "no declared bounds"
    if low != 0.0 or high not in (1.0, 100.0) or metric.get("score_type") == "levels":
        return None, f"declared scale {low:g} to {high:g} is not 0–1 or 0–100"
    if high not in _UNITS[metric.get("metric_unit")]:
        return None, f"unit {metric['metric_unit']!r} contradicts the declared maximum {high:g}"
    if not low <= raw <= high:
        return None, f"score {raw:g} is outside the declared {low:g} to {high:g}"
    return high, None


def _bound(value: float | str | None) -> float | None:
    return None if value is None else float(value)


# -------------------------------------------------------------------- item-level scores
def read_samples(source: Source, *, on_mismatch: str = "warn") -> pd.DataFrame:
    """Every item-level score in ``source``, one row each. Prompts and outputs are not kept.

    ``source`` is as for :func:`read_results`, searched for ``*_samples.jsonl``. Each file is
    checked against the aggregate beside it; ``on_mismatch`` says what a disagreement does:
    ``"warn"`` (default), ``"error"`` or ``"ignore"``. :func:`check_samples` returns the details.

    ``score`` is as recorded. ``lower_is_better`` comes from the aggregate result the row belongs to
    and is ``None`` where the record does not settle which result that is.
    """
    if on_mismatch not in ("warn", "error", "ignore"):
        raise ValueError(f"on_mismatch must be 'warn', 'error' or 'ignore', not {on_mismatch!r}")
    rows, bad = [], []
    for path in _files(source, _SAMPLES_SUFFIX):
        samples, record, check = _load_samples(path)
        if check["problems"]:
            bad.append(f"{path}: {check['problems']}")
        results = record["evaluation_results"] if record else []
        for s in samples:
            result = _parent_result(s, results)
            rows.append(
                {
                    "model": s["model_id"],
                    "item": _label(s["evaluation_name"], str(s["sample_id"])),
                    "score": float(s["evaluation"]["score"]),
                    "is_correct": s["evaluation"].get("is_correct"),
                    "lower_is_better": result["metric_config"]["lower_is_better"]
                    if result
                    else None,
                    "sample_id": str(s["sample_id"]),
                    "sample_hash": s.get("sample_hash"),
                    "evaluation": s["evaluation_name"],
                    "evaluation_result_id": s.get("evaluation_result_id"),
                    "source": _source_label(record) if record else None,
                    "evaluation_id": s["evaluation_id"],
                    "path": str(path),
                }
            )
    if not rows:
        raise RecordError(f"no item-level records (*{_SAMPLES_SUFFIX}) found in {source!r}")
    if bad and on_mismatch != "ignore":
        message = (
            f"{len(bad)} item-level file(s) disagree with their aggregate record; "
            f"check_samples() lists them. First: {bad[0]}"
        )
        if on_mismatch == "error":
            raise RecordError(message)
        warnings.warn(message, stacklevel=2)
    return pd.DataFrame(rows)


def check_samples(source: Source) -> pd.DataFrame:
    """Compare each item-level file with the aggregate that published it, one row per file.

    ``item_mean`` is the plain mean of the item scores and ``published`` the aggregate score as a
    proportion; ``difference`` is the first minus the second. They are ``NaN`` unless the file maps
    onto exactly one aggregate result with a proportion scale. A difference is a finding about the
    record, not proof of an error: a metric need not be the mean of its items.

    ``problems`` names every failed check: row count, checksum, model and evaluation ids.
    """
    rows = [_load_samples(path)[2] for path in _files(source, _SAMPLES_SUFFIX)]
    if not rows:
        raise RecordError(f"no item-level records (*{_SAMPLES_SUFFIX}) found in {source!r}")
    return pd.DataFrame(rows)


def _load_samples(path: Path) -> tuple[list[dict], dict | None, dict]:
    payload = path.read_bytes()
    samples = []
    for number, line in enumerate(payload.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            sample = json.loads(line)
            _check_version(sample["schema_version"], path)
            float(sample["evaluation"]["score"])
            sample["model_id"], sample["evaluation_id"]
            sample["evaluation_name"], sample["sample_id"]
        except RecordError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise RecordError(f"{path}, line {number}: not an item-level record ({exc!r})") from exc
        samples.append(sample)

    parent = path.with_name(path.name.removesuffix(_SAMPLES_SUFFIX) + ".json")
    record = _aggregate(parent) if parent.is_file() else None
    problems, published = [], np.nan
    if record is None:
        problems.append("no aggregate record beside it")
    else:
        declared = record.get("detailed_evaluation_results") or {}
        rows, checksum = declared.get("total_rows"), declared.get("checksum")
        if rows is not None and rows != len(samples):
            problems.append(f"{len(samples)} rows, {rows} declared")
        if checksum and checksum != _digest(payload, declared.get("hash_algorithm")):
            problems.append("checksum differs")
        if {s["model_id"] for s in samples} - {record["model_info"]["id"]}:
            problems.append("model id differs")
        if {s["evaluation_id"] for s in samples} - {record["evaluation_id"]}:
            problems.append("evaluation id differs")
        parents = {
            id(r): r for s in samples if (r := _parent_result(s, record["evaluation_results"]))
        }
        if len(parents) == 1 and all(
            _parent_result(s, record["evaluation_results"]) for s in samples
        ):
            result = next(iter(parents.values()))
            published = _result_row(parent, record, result)["score"]
    mean = float(np.mean([s["evaluation"]["score"] for s in samples])) if samples else np.nan
    comparable = not math.isnan(published)
    return (
        samples,
        record,
        {
            "path": str(path),
            "model": samples[0]["model_id"] if samples else None,
            "n_items": len(samples),
            "item_mean": mean if comparable else np.nan,
            "published": published,
            "difference": mean - published if comparable else np.nan,
            "problems": "; ".join(problems),
        },
    )


def _digest(payload: bytes, algorithm: str | None) -> str:
    return hashlib.new(algorithm or "sha256", payload, usedforsecurity=False).hexdigest()


def _parent_result(sample: dict, results: list[dict]) -> dict | None:
    """The aggregate result a sample belongs to: by id where it has one, else the only result."""
    key = sample.get("evaluation_result_id")
    if key is not None:
        matches = [r for r in results if r.get("evaluation_result_id") == key]
        if len(matches) == 1:
            return matches[0]
    return results[0] if len(results) == 1 else None


# -------------------------------------------------------------------- the matrix
def to_matrix(
    records: pd.DataFrame,
    *,
    model: str = "model",
    aggregate: str = "error",
    mix_sources: bool = False,
) -> ScoreMatrix:
    """A :class:`~benchprobe.scores.ScoreMatrix` from either reader's frame.

    ``model`` names the column that identifies a row: ``"model"`` (the canonical id) or, for
    aggregates, ``"model_name"``, which often separates reasoning settings the id does not.
    ``aggregate`` is passed to :meth:`ScoreMatrix.from_long`; the default refuses repeated cells,
    since a repeat can be a rerun, another agent scaffold or another setting.

    Rows without a proportion score are left out, with a warning giving the reasons. An item scored
    by more than one evaluator or harness is refused unless ``mix_sources=True``: such a column
    confounds the model with the way it was tested.
    """
    if records["score"].isna().any():
        left_out = records[records["score"].isna()]
        reasons = left_out["excluded"].value_counts() if "excluded" in left_out else {}
        warnings.warn(
            f"{len(left_out)} of {len(records)} rows have no proportion score and are left out: "
            + "; ".join(f"{n} × {why}" for why, n in reasons.items()),
            stacklevel=2,
        )
        records = records[records["score"].notna()]
    if records.empty:
        raise ValueError("no rows with a proportion score")
    if "lower_is_better" in records and (records["lower_is_better"] == True).any():  # noqa: E712
        raise ValueError(
            "some items are scored so that lower is better; reverse or drop them first"
        )
    if "evaluation_result_id" in records:
        ids = records.groupby(["evaluation_id", "item"])["evaluation_result_id"].nunique()
        _refuse(ids[ids > 1].index.get_level_values("item"), "scored by several metrics in one run")
    if "sample_hash" in records:
        hashes = records.groupby("item")["sample_hash"].nunique()
        _refuse(hashes[hashes > 1].index, "attached to different questions (sample_hash differs)")
    if not mix_sources:
        sources = records.groupby("item")["source"].nunique()
        _refuse(
            sources[sources > 1].index,
            "scored by more than one evaluator or harness; filter on 'source' or pass "
            "mix_sources=True",
        )
    return ScoreMatrix.from_long(records, model=model, aggregate=aggregate)


def _refuse(items: Iterable[str], problem: str) -> None:
    items = sorted(set(items))
    if items:
        raise ValueError(f"{len(items)} item(s) are {problem}. First: {items[:3]}")


# -------------------------------------------------------------------- files
def _files(source: Source, suffix: str) -> list[Path]:
    sources = [source] if isinstance(source, str | os.PathLike) else list(source)
    found: set[Path] = set()
    for entry in map(Path, sources):
        if entry.is_dir():
            found.update(p for p in entry.rglob(f"*{suffix}") if p.is_file())
        elif entry.is_file():
            if not entry.name.endswith(suffix):
                raise RecordError(f"{entry} is not a *{suffix} file")
            found.add(entry)
        else:
            raise FileNotFoundError(entry)
    return sorted(found)


def _aggregate(path: Path) -> dict:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        _check_version(record["schema_version"], path)
        record["evaluation_id"], record["model_info"]["id"]
        for result in record["evaluation_results"]:
            result["evaluation_name"], result["source_data"]["source_type"]
            result["metric_config"]["lower_is_better"]
            float(result["score_details"]["score"])
    except RecordError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise RecordError(f"{path}: not an Every Eval Ever aggregate record ({exc!r})") from exc
    return record


def _check_version(version: str, path: Path) -> None:
    number = str(version).rpartition("_")[2]  # item files once wrote "instance_level_eval_0.2.2"
    if ".".join(number.split(".")[:2]) not in SCHEMA_VERSIONS:
        raise RecordError(
            f"{path}: schema version {version!r}; this reader knows {', '.join(SCHEMA_VERSIONS)}"
        )


def _source_label(record: dict) -> str:
    who = (record.get("source_metadata") or {}).get("source_organization_name", "unknown")
    return _label(who, (record.get("eval_library") or {}).get("name", "unknown"))


def _label(*parts: str | None) -> str:
    """Join the distinct parts: ``("GAIA", "GAIA", "accuracy")`` → ``GAIA | accuracy``."""
    kept: list[str] = []
    for part in parts:
        if part and part.casefold() not in {k.casefold() for k in kept}:
            kept.append(part)
    return " | ".join(kept)
