"""Unit tests for benchprobe.records (T11). Smoke set.

The records are synthetic and follow the Every Eval Ever 0.3.0 schema; nothing here is a published
number. The comparison with real public records is in docs/decisions.md (T11).
"""

import hashlib
import json
import warnings

import numpy as np
import pytest

from benchprobe.records import RecordError, check_samples, read_results, read_samples, to_matrix

pytestmark = pytest.mark.smoke


def metric(**changes):
    base = {
        "metric_id": "accuracy",
        "metric_unit": "proportion",
        "lower_is_better": False,
        "score_type": "continuous",
        "min_score": 0.0,
        "max_score": 1.0,
    }
    return {k: v for k, v in (base | changes).items() if v is not None}


def result(score, *, dataset="arith", evaluation="arith", se=None, **changes):
    details = {"score": score}
    if se is not None:
        details["uncertainty"] = {"standard_error": {"value": se}, "num_samples": 4}
    return {
        "evaluation_result_id": f"{evaluation}#{changes.get('metric_id', 'accuracy')}",
        "evaluation_name": evaluation,
        "source_data": {"dataset_name": dataset, "source_type": "url", "url": ["https://x.test"]},
        "metric_config": metric(**changes),
        "score_details": details,
    }


def write(folder, model, results, *, items=None, org="Lab A", version="0.3.0", **declared):
    """One aggregate record and, with ``items`` (sample id → score), its item-level file."""
    where = folder / "data" / "arith" / "dev" / model
    where.mkdir(parents=True, exist_ok=True)
    stem = f"{len(list(where.glob('*.json'))):08d}-0000-4000-8000-000000000000"
    record = {
        "schema_version": version,
        "evaluation_id": f"arith/{model}/{stem}",
        "retrieved_timestamp": "1790000000",
        "source_metadata": {
            "source_type": "evaluation_run",
            "source_organization_name": org,
            "evaluator_relationship": "third_party",
        },
        "eval_library": {"name": "inspect_ai", "version": "1"},
        "model_info": {
            "name": model.upper(),
            "id": model,
            "developer": "dev",
            "additional_details": {"deployment_type": "unknown", "model_availability": "unknown"},
        },
        "evaluation_results": results,
    }
    if items is not None:
        lines = [
            json.dumps(
                {
                    "schema_version": version,
                    "evaluation_id": record["evaluation_id"],
                    "model_id": model,
                    "evaluation_name": "arith",
                    "evaluation_result_id": "arith#accuracy",
                    "sample_id": key,
                    "sample_hash": f"hash-{key}",
                    "interaction_type": "single_turn",
                    "input": {"raw": "q", "reference": ["a"]},
                    "output": {"raw": ["a"]},
                    "answer_attribution": [
                        {
                            "turn_idx": 0,
                            "source": "output.raw",
                            "extracted_value": "a",
                            "extraction_method": "match",
                            "is_terminal": True,
                        }
                    ],
                    "evaluation": {"score": score, "is_correct": score == 1.0},
                }
            )
            for key, score in items.items()
        ]
        payload = ("\n".join(lines) + "\n").encode()
        (where / f"{stem}_samples.jsonl").write_bytes(payload)
        record["detailed_evaluation_results"] = {
            "format": "jsonl",
            "file_path": f"data/arith/dev/{model}/{stem}_samples.jsonl",
            "hash_algorithm": "sha256",
            "checksum": hashlib.sha256(payload).hexdigest(),
            "total_rows": len(lines),
        } | declared
    path = where / f"{stem}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


# -------------------------------------------------------------------- aggregates
def test_results_put_percentages_and_proportions_on_one_scale(tmp_path):
    write(tmp_path, "m1", [result(0.25, se=0.05)])
    write(tmp_path, "m2", [result(75.0, se=5.0, metric_unit="percent", max_score=100)])
    frame = read_results(tmp_path).set_index("model")
    assert frame["score"].to_dict() == {"m1": 0.25, "m2": 0.75}
    assert frame["raw_score"].to_dict() == {"m1": 0.25, "m2": 75.0}
    assert frame["standard_error"].to_numpy() == pytest.approx([0.05, 0.05])
    assert frame["excluded"].isna().all()
    assert to_matrix(read_results(tmp_path)).wide.loc["m2", "arith | accuracy"] == 0.75


@pytest.mark.parametrize(
    ("score", "changes", "reason"),
    [
        (0.2, {"lower_is_better": True}, "lower is better"),
        (3.0, {"metric_kind": "rank", "metric_unit": None, "max_score": 100}, "'rank'"),
        (12.0, {"metric_unit": "usd", "max_score": 100}, "'usd'"),
        (1214.0, {"metric_unit": "points", "max_score": 3000}, "0 to 3000"),
        (4.0, {"metric_unit": "points", "min_score": 1, "max_score": 5}, "1 to 5"),
        (4.0, {"metric_unit": "points", "max_score": "Infinity"}, "0 to inf"),
        (0.4, {"min_score": None, "max_score": None}, "no declared bounds"),
        (40.0, {"max_score": 100}, "contradicts"),
        (1.4, {}, "outside"),
    ],
)
def test_scores_that_are_not_proportions_are_kept_raw_with_a_reason(
    tmp_path, score, changes, reason
):
    write(tmp_path, "m1", [result(score, **changes)])
    row = read_results(tmp_path).iloc[0]
    assert np.isnan(row["score"]) and row["raw_score"] == score
    assert reason in row["excluded"]


def test_binary_metrics_need_no_bounds(tmp_path):
    write(tmp_path, "m1", [result(0.5, score_type="binary", min_score=None, max_score=None)])
    assert read_results(tmp_path)["score"].tolist() == [0.5]


def test_same_evaluation_name_in_two_datasets_stays_two_items(tmp_path):
    write(
        tmp_path,
        "m1",
        [
            result(0.1, dataset="a", evaluation="overall"),
            result(0.9, dataset="b", evaluation="overall"),
        ],
    )
    assert read_results(tmp_path)["item"].tolist() == [
        "a | overall | accuracy",
        "b | overall | accuracy",
    ]


def test_matrix_warns_about_what_it_leaves_out(tmp_path):
    write(tmp_path, "m1", [result(0.5), result(9.0, metric_id="cost", metric_unit="usd")])
    with pytest.warns(UserWarning, match="1 of 2 rows have no proportion score.*usd"):
        assert to_matrix(read_results(tmp_path)).shape == (1, 1)


def test_matrix_refuses_repeats_and_mixed_evaluators_unless_told(tmp_path):
    write(tmp_path, "m1", [result(0.2)])
    write(tmp_path, "m1", [result(0.4)])
    frame = read_results(tmp_path)
    with pytest.raises(ValueError, match="share a \\(model, item\\) pair"):
        to_matrix(frame)
    assert to_matrix(frame, aggregate="mean").wide.iloc[0, 0] == pytest.approx(0.3)
    write(tmp_path, "m2", [result(0.6)], org="Lab B")
    frame = read_results(tmp_path)
    with pytest.raises(ValueError, match="more than one evaluator or harness"):
        to_matrix(frame, aggregate="mean")
    assert to_matrix(frame, aggregate="mean", mix_sources=True).shape == (2, 1)
    assert to_matrix(frame[frame["source"] == "Lab B | inspect_ai"]).models == ["m2"]


# -------------------------------------------------------------------- item level
def test_samples_recover_the_published_score_and_make_a_matrix(tmp_path):
    write(tmp_path, "m1", [result(0.5)], items={"1": 1.0, "2": 0.0})
    write(
        tmp_path,
        "m2",
        [result(100.0, metric_unit="percent", max_score=100)],
        items={"1": 1.0, "2": 1.0},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        samples = read_samples(tmp_path)
    check = check_samples(tmp_path)
    assert check["difference"].tolist() == [0.0, 0.0]
    assert check["problems"].tolist() == ["", ""]
    wide = to_matrix(samples).wide
    assert wide.to_numpy().tolist() == [[1.0, 0.0], [1.0, 1.0]]
    assert wide.columns.tolist() == ["arith | 1", "arith | 2"]


def test_a_published_score_its_items_do_not_give_is_reported(tmp_path):
    write(tmp_path, "m1", [result(0.9)], items={"1": 1.0, "2": 0.0})
    assert check_samples(tmp_path)["difference"].tolist() == pytest.approx([-0.4])


def test_mismatched_files_warn_by_default_and_can_raise(tmp_path):
    write(tmp_path, "m1", [result(1.0)], items={"1": 1.0}, checksum="0" * 64, total_rows=2)
    with pytest.warns(UserWarning, match="1 item-level file"):
        assert len(read_samples(tmp_path)) == 1
    with pytest.raises(RecordError, match="1 rows, 2 declared; checksum differs"):
        read_samples(tmp_path, on_mismatch="error")
    with pytest.raises(ValueError, match="on_mismatch"):
        read_samples(tmp_path, on_mismatch="skip")


def test_samples_without_an_aggregate_are_flagged(tmp_path):
    write(tmp_path, "m1", [result(1.0)], items={"1": 1.0}).unlink()
    assert check_samples(tmp_path)["problems"].tolist() == ["no aggregate record beside it"]
    assert read_samples(tmp_path, on_mismatch="ignore")["lower_is_better"].tolist() == [None]


def test_sample_matrix_refuses_reversed_metrics_and_clashing_questions(tmp_path):
    write(tmp_path, "m1", [result(1.0, lower_is_better=True)], items={"1": 1.0})
    with pytest.raises(ValueError, match="lower is better"):
        to_matrix(read_samples(tmp_path))
    write(tmp_path, "m2", [result(1.0)], items={"1": 1.0})
    frame = read_samples(tmp_path).assign(lower_is_better=False)
    with pytest.raises(ValueError, match="different questions"):
        to_matrix(frame.assign(sample_hash=["x", "y"]))
    two = frame.assign(evaluation_id="run", evaluation_result_id=["a", "b"])
    with pytest.raises(ValueError, match="several metrics"):
        to_matrix(two)


# -------------------------------------------------------------------- refusing what is not a record
def test_unknown_versions_and_foreign_files_are_refused(tmp_path):
    path = write(tmp_path, "m1", [result(0.5)], version="0.4.0")
    with pytest.raises(RecordError, match="schema version '0.4.0'"):
        read_results(path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(RecordError, match="not an Every Eval Ever aggregate record"):
        read_results([path])
    with pytest.raises(RecordError, match="no item-level records"):
        read_samples(tmp_path)
    with pytest.raises(FileNotFoundError):
        read_results(tmp_path / "missing")


def test_item_files_with_the_older_version_prefix_are_read(tmp_path):
    write(tmp_path, "m1", [result(1.0)], items={"1": 1.0}, version="0.2.2")
    (path,) = tmp_path.rglob("*_samples.jsonl")
    path.write_text(path.read_text().replace('"0.2.2"', '"instance_level_eval_0.2.2"'))
    assert len(read_samples(path, on_mismatch="ignore")) == 1
