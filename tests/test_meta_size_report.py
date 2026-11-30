"""Verify the six paired runs against independently scored synthetic validation rows."""

import hashlib
import json
import math

import numpy as np
import pytest
import torch
import yaml

from coldstart.data.schema import MOVIE_INDEX, USER_INDEX
from coldstart.data.splits import make_holdout
from coldstart.models.base_dnn import BaseDNN
from scripts.train_meta import movie_batches
from test_meta_tasks import make_meta_source


SEEDS = [123, 456, 789]
STEPS = [22, 110, 220, 440]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_case(tmp_path):
    root, path, _ = make_meta_source(tmp_path / "data", old_count=1058)
    old = np.arange(100, 1158)
    original = json.loads(path.read_text())
    holdout = make_holdout(old, np.append(old, 1158), 42, ratio="8:2")
    path.write_text(json.dumps(holdout))
    ordered = np.random.default_rng(2026).permutation(original["pseudo_movies"]).tolist()
    validation = ordered[:21]
    base = tmp_path / "base"
    base.mkdir()
    torch.save(BaseDNN().state_dict(), base / "weights.pt")
    (base / "holdout.json").write_bytes(path.read_bytes())
    (base / "metrics.json").write_text(json.dumps({"data_split": "base_train", "holdout_sha256": digest(path)}))

    from coldstart.data.meta_tasks import make_extended_meta_split

    train, actual_validation = make_extended_meta_split(holdout, 2026)
    assert actual_validation == validation
    source = root / "meta_b.npz"
    with np.load(source) as archive:
        features, labels = archive["features"], archive["label"]
    # One user has only positives, while the other nineteen have both classes.
    labels = ((features[:, MOVIE_INDEX] % 2 == 0) | (features[:, USER_INDEX] == 320)).astype(np.uint8)
    np.savez(source, features=features, label=labels)
    rows = np.concatenate([np.flatnonzero(features[:, MOVIE_INDEX] == movie) for movie in sorted(validation)])
    movie_ids, users, labels = features[rows, MOVIE_INDEX], features[rows, USER_INDEX], labels[rows]
    signs = np.where(labels, 1.0, -1.0)
    config = {"experiment_id": "0.2.1", "seeds": SEEDS, "groups": {"attribute": [85, 191]},
              "data_root": str(root), "base_run": str(base), "holdout_path": str(path),
              "split_seed": 2026, "movies_per_block": 85, "batch_size": 4, "checkpoints": STEPS,
              "learning_rate": 0.001, "inner_lr": 0.1}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    for index, seed in enumerate(SEEDS):
        for size in (85, 191):
            directory = tmp_path / f"0.2.1-attribute-n{size}-s{seed}"
            directory.mkdir()
            (directory / "config.yaml").write_text(yaml.safe_dump(
                dict(config, seeds=[seed], groups={"attribute": [size]})))
            (directory / "movies.json").write_text(json.dumps({"train": train[:size], "validation": validation}))
            adapted = [1, 2, 2, 0] if size == 85 else [2, 2, 1, index - 1]
            cold = [0, -1, 1, 0 if size == 85 else index]
            predictions = directory / "validation.npz"
            np.savez(predictions, steps=STEPS, movie_ids=movie_ids, user_ids=users, labels=labels,
                     cold=np.outer(cold, signs), adapted=np.outer(adapted, signs), random_cold=signs * 0)
            checkpoints = [{"step": step, "validation_query_logloss": math.log1p(math.exp(-margin))}
                           for step, margin in zip(STEPS, adapted)]
            updates = [{"movies": batch} for batch in movie_batches(train[:size], seed, 4, 85, 440)]
            record = {"seed": seed, "method": "attribute", "git_commit": "1" * 40,
                      "backbone_sha256": digest(base / "weights.pt"), "holdout_sha256": digest(path),
                      "validation_sha256": digest(predictions), "selected_step": 110 if size == 85 else 22,
                      "steps": 440, "movie_tasks": 1700, "checkpoints": checkpoints, "updates": updates,
                      "checkpoint_reload_verified": True}
            (directory / "metrics.json").write_text(json.dumps(record))
    return config_path


def test_meta_size_report_pairs_seeds_and_checkpoints(tmp_path):
    from scripts.report_meta_size import run

    config = write_case(tmp_path)
    output = tmp_path / "report"
    run(config, tmp_path, output)
    raw = (output / "metrics.json").read_bytes()
    report = json.loads(raw)
    assert len(report["runs"]) == 6
    assert report["coverage"]["valid_rows"] == 399
    assert report["coverage"]["valid_users"] == 19
    assert report["coverage"]["total_users"] == 20
    assert [point["step"] for point in report["curve"]] == STEPS
    assert [r["selected_step"] for r in report["runs"]] == [110, 22] * 3
    expected = [math.log1p(math.exp(-margin)) - math.log(2) for margin in range(3)]
    fixed = report["fixed_step"]
    actual = [entry["cold_191_minus_85"] for entry in fixed["paired_deltas"]["by_seed"]]
    assert actual == pytest.approx(expected)
    assert fixed["paired_deltas"]["summary"]["cold_191_minus_85"] == pytest.approx({
        "mean": np.mean(expected), "std": np.std(expected, ddof=1)})
    assert fixed["groups"]["85"]["cold"]["auc"] == {"mean": 0.5, "std": 0.0}
    assert fixed["groups"]["191"]["cold"]["gauc"]["mean"] == pytest.approx(2.5/3)
    assert report["selected"]["groups"]["191"]["adapted"]["logloss"]["mean"] == pytest.approx(
        math.log1p(math.exp(-2)))
    run(config, tmp_path, output)
    assert (output / "metrics.json").read_bytes() == raw


@pytest.mark.parametrize("change", ["backbone", "rows", "seed", "budget", "coverage", "random", "selection"])
def test_meta_size_report_rejects_mismatched_evidence(tmp_path, change):
    from scripts.report_meta_size import run

    config = write_case(tmp_path)
    directory = tmp_path / "0.2.1-attribute-n191-s456"
    record_path = directory / "metrics.json"
    record = json.loads(record_path.read_text())
    if change == "backbone":
        record["backbone_sha256"] = "2" * 64
    elif change == "seed":
        cfg = yaml.safe_load(config.read_bytes())
        cfg["seeds"] = cfg["seeds"][:2]
        config.write_text(yaml.safe_dump(cfg))
    elif change == "budget":
        record["updates"][-1]["movies"] *= 4
    elif change == "coverage":
        first = record["updates"][0]["movies"][0]
        for update in record["updates"]:
            update["movies"] = [9999 if movie == first else movie for movie in update["movies"]]
    elif change == "selection":
        record["selected_step"] = 110
    else:
        path = directory / "validation.npz"
        with np.load(path) as arrays:
            values = dict(arrays)
        if change == "rows":
            values["user_ids"] = values["user_ids"][::-1]
        else:
            values["random_cold"][0] += 0.4
        np.savez(path, **values)
        record["validation_sha256"] = digest(path)
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        run(config, tmp_path, tmp_path / "report")
    assert not (tmp_path / "report").exists()
