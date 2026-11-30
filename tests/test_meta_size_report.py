"""Verify the six paired runs against independently scored synthetic validation rows."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from coldstart.data.schema import FEATURE_WIDTH, MOVIE_INDEX, USER_INDEX
from coldstart.data.splits import make_holdout
from coldstart.models.base_dnn import BaseDNN
from scripts.train_meta import movie_batches
from test_meta_tasks import make_meta_source


SEEDS = [123, 456, 789]
STEPS = [22, 110, 220, 440]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_case(tmp_path, reference_config=None):
    experiment = "0.2.1" if reference_config is None else "0.2.2"
    sizes = (85, 191) if reference_config is None else (191, 296)
    ratio = "8:2" if reference_config is None else "7:3"
    root, path, _ = make_meta_source(tmp_path / f"data-{experiment}", old_count=1058)
    old = np.arange(100, 1158)
    original = json.loads(path.read_text())
    holdout = make_holdout(old, np.append(old, 1158), 42, ratio=ratio)
    path.write_text(json.dumps(holdout))
    ordered = np.random.default_rng(2026).permutation(original["pseudo_movies"]).tolist()
    validation = ordered[:21]
    base = tmp_path / f"base-{experiment}"
    base.mkdir()
    torch.save(BaseDNN().state_dict(), base / "weights.pt")
    (base / "holdout.json").write_bytes(path.read_bytes())
    base_data = {"split": "base_train", "root": str(root), "holdout_path": str(path)}
    base_config = {"data": base_data, "batch_size": 128, "seed": 123, "epochs": 1, "learning_rate": 0.001}
    (base / "config.yaml").write_text(yaml.safe_dump(base_config))
    base_rows = len(holdout["base_movies"])
    base_features = np.zeros((len(old), FEATURE_WIDTH), dtype=np.int32)
    base_features[:, MOVIE_INDEX] = old
    np.savez(root / "base_candidate.npz", features=base_features, label=np.zeros(len(old), dtype=np.uint8))
    manifest = json.loads((root / "manifest.json").read_bytes())
    manifest["splits"]["base_candidate"] = {"rows": len(old)}
    (root / "manifest.json").write_text(json.dumps(manifest))
    (base / "metrics.json").write_text(json.dumps(
        {"data_split": "base_train", "holdout_sha256": digest(path), "seed": 123, "epochs": 1,
         "rows": base_rows, "samples_seen": base_rows, "steps": math.ceil(base_rows / 128),
         "checkpoint_reload_verified": True}))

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
    config = {"experiment_id": experiment, "seeds": SEEDS, "groups": {"attribute": list(sizes)},
              "data_root": str(root), "base_run": str(base), "holdout_path": str(path),
              "split_seed": 2026, "movies_per_block": 85, "batch_size": 4, "checkpoints": STEPS,
              "learning_rate": 0.001, "inner_lr": 0.1}
    if reference_config is not None:
        config["reference_config"] = str(reference_config)
    config_path = tmp_path / f"config-{experiment}.yaml"
    config_path.write_text(yaml.safe_dump(config))
    for index, seed in enumerate(SEEDS):
        for size in sizes:
            directory = tmp_path / f"{experiment}-attribute-n{size}-s{seed}"
            directory.mkdir()
            (directory / "config.yaml").write_text(yaml.safe_dump(
                dict(config, seeds=[seed], groups={"attribute": [size]})))
            (directory / "movies.json").write_text(json.dumps({"train": train[:size], "validation": validation}))
            adapted = [1, 2, 2, 0] if size == sizes[0] else [2, 2, 1, index - 1]
            cold = [0, -1, 1, 0 if size == sizes[0] else index]
            if reference_config is not None:
                cold = [margin + 1 for margin in cold]
                adapted = [margin - 1 for margin in adapted]
            predictions = directory / "validation.npz"
            np.savez(predictions, steps=STEPS, movie_ids=movie_ids, user_ids=users, labels=labels,
                     cold=np.outer(cold, signs), adapted=np.outer(adapted, signs),
                     random_cold=signs * (0 if reference_config is None else 0.25))
            checkpoints = [{"step": step, "validation_query_logloss": math.log1p(math.exp(-margin))}
                           for step, margin in zip(STEPS, adapted)]
            batches = list(movie_batches(train[:size], seed, 4, 85, 440))
            # The 296-movie fixture needs one replacement per missing ID in its penultimate batch.
            if size == 296:
                seen = {mid for batch in batches for mid in batch}
                for offset, mid in enumerate(movie for movie in train[:size] if movie not in seen):
                    batches[-2][-offset - 1] = mid
            updates = [{"movies": batch} for batch in batches]
            record = {"seed": seed, "method": "attribute", "git_commit": "1" * 40,
                      "backbone_sha256": digest(base / "weights.pt"), "holdout_sha256": digest(path),
                      "validation_sha256": digest(predictions), "selected_step": 110 if size == sizes[0] else 22,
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


def test_73_report_pairs_sizes_and_backbones(tmp_path):
    from scripts.report_meta_size import run

    old = write_case(tmp_path)
    new = write_case(tmp_path, old)
    output = tmp_path / "report"
    run(new, tmp_path, output)
    saved = (output / "metrics.json").read_bytes()
    report = json.loads(saved)
    reference = report["reference"]
    assert reference["experiment_id"] == "0.2.1"
    assert len(reference["runs"]) == 3
    assert [r["seed"] for r in reference["runs"]] == SEEDS
    assert all(r["train_movies"] == 191 for r in reference["runs"])
    assert reference["holdout_sha256"] != report["holdout_sha256"]
    assert reference["backbone_sha256"] != report["backbone_sha256"]
    # Each size is evaluated at step 440 or at its own earliest best adapted checkpoint.
    def loss(margin):
        return math.log1p(math.exp(-margin))

    for name in ("fixed_step", "selected"):
        fixed = name == "fixed_step"
        section = report[name]
        assert set(section["groups"]) == {"191", "296"}
        deltas = section["paired_deltas"]["by_seed"]
        for index, row in enumerate(deltas):
            assert row["seed"] == SEEDS[index]
            for point, margins in {
                "cold": (index, 1, index + 1) if fixed else (0, 0, 1),
                "adapted": (index - 1, -1, index - 2) if fixed else (2, 1, 1),
            }.items():
                old191, new191, new296 = map(loss, margins)
                assert row[f"{point}_296_minus_191"] == pytest.approx(new296 - new191)
                assert row[f"{point}_73_191_minus_82_191"] == pytest.approx(new191 - old191)
                assert row[f"{point}_73_296_minus_82_191"] == pytest.approx(new296 - old191)
        key = "cold_73_296_minus_82_191"
        values = [row[key] for row in deltas]
        assert section["paired_deltas"]["summary"][key] == pytest.approx(
            {"mean": np.mean(values), "std": np.std(values, ddof=1)})
    run(new, tmp_path, output)
    assert (output / "metrics.json").read_bytes() == saved


@pytest.mark.parametrize("change", ["reference_experiment", "reference_holdout", "rows", "movies",
                                    "updates", "hyperparameters", "weight_source"])
def test_73_report_rejects_incomparable_reference(tmp_path, change):
    from scripts.report_meta_size import run

    old = write_case(tmp_path)
    new = write_case(tmp_path, old)
    cfg = yaml.safe_load(new.read_bytes())
    reference = yaml.safe_load(old.read_bytes())
    directory = tmp_path / "0.2.1-attribute-n191-s456"
    if change == "reference_experiment":
        cfg["reference_config"] = str(new)
    elif change == "reference_holdout":
        reference["holdout_path"] = cfg["holdout_path"]
        reference["base_run"] = cfg["base_run"]
    elif change == "rows":
        # Row keys stay intact; changing an input feature must also break a paired comparison.
        source = Path(reference["data_root"]) / "meta_b.npz"
        with np.load(source) as archive:
            arrays = dict(archive)
        arrays["features"][:, -1] = 10
        np.savez(source, **arrays)
    elif change == "movies":
        path = directory / "movies.json"
        record = json.loads(path.read_bytes())
        record["train"] = record["train"][::-1]
        path.write_text(json.dumps(record))
    elif change == "updates":
        path = directory / "metrics.json"
        record = json.loads(path.read_bytes())
        record["updates"][:2] = record["updates"][1::-1]
        path.write_text(json.dumps(record))
    elif change == "hyperparameters":
        reference["inner_lr"] /= 2
        for path in tmp_path.glob("0.2.1-*/config.yaml"):
            snapshot = yaml.safe_load(path.read_bytes())
            snapshot["inner_lr"] = reference["inner_lr"]
            path.write_text(yaml.safe_dump(snapshot))
    elif change == "weight_source":
        (Path(cfg["base_run"]) / "weights.pt").write_bytes((Path(reference["base_run"]) / "weights.pt").read_bytes())
    new.write_text(yaml.safe_dump(cfg))
    old.write_text(yaml.safe_dump(reference))
    with pytest.raises(ValueError):
        run(new, tmp_path, tmp_path / "report")
    assert not (tmp_path / "report").exists()


@pytest.mark.parametrize("field", ["seed", "batch_size", "epochs", "learning_rate", "split",
                                   "holdout_path", "rows", "steps"])
def test_73_report_verifies_backbone_pretraining(tmp_path, field):
    from scripts.report_meta_size import run

    old = write_case(tmp_path)
    new = write_case(tmp_path, old)
    old_config = yaml.safe_load(old.read_bytes())
    config = yaml.safe_load(new.read_bytes())
    base = Path(config["base_run"])
    saved = yaml.safe_load((base / "config.yaml").read_bytes())
    record = json.loads((base / "metrics.json").read_bytes())
    if field in ("seed", "batch_size", "epochs", "learning_rate"):
        saved[field] *= 2
        record.update(seed=saved["seed"], epochs=saved["epochs"],
                      samples_seen=record["rows"] * saved["epochs"],
                      steps=math.ceil(record["rows"] / saved["batch_size"]) * saved["epochs"])
    elif field == "split":
        saved["data"]["split"] = "base_candidate"
    elif field == "holdout_path":
        saved["data"]["holdout_path"] = old_config["holdout_path"]
    else:
        record[field] += 1
    (base / "config.yaml").write_text(yaml.safe_dump(saved))
    (base / "metrics.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        run(new, tmp_path, tmp_path / "report")
