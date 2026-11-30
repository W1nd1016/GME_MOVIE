"""Compare meta-training sizes and frozen backbones on paired validation B predictions."""

import argparse
import json
import math
import statistics
import subprocess
from pathlib import Path

import numpy as np
import yaml

from coldstart.data.meta_tasks import make_extended_meta_split
from coldstart.data.movielens import MovieLensDataset
from coldstart.data.schema import MOVIE_INDEX, USER_INDEX, Purpose, Split
from coldstart.eval.metrics import compute_metrics

if __package__:
    from .report_metrics import publish
    from .train_meta import PROJECT_ROOT, SIZE_DIAGNOSTICS, diagnostic_movie_batches, load_backbone, sha256
else:
    from report_metrics import publish
    from train_meta import PROJECT_ROOT, SIZE_DIAGNOSTICS, diagnostic_movie_batches, load_backbone, sha256


STEPS = (22, 110, 220, 440)
POINTS = ("cold", "adapted")
METRICS = ("auc", "gauc", "logloss")


def source_rows(dataset, validation):
    """Match the writer's movie-ID order, retaining each movie's original B order."""
    features, labels = dataset.features.numpy(), dataset.labels.numpy()
    movies, users = features[:, MOVIE_INDEX], features[:, USER_INDEX]
    rows = []
    for movie in sorted(validation):
        group = np.flatnonzero(movies == movie)
        if len(group) != 20 or len(np.unique(users[group])) != 20:
            raise ValueError(f"expected 20 distinct B users for validation movie {movie}")
        rows.extend(group)
    return {"movie_ids": movies[rows], "user_ids": users[rows], "labels": labels[rows]}


def validation_coverage(source):
    labels = source["labels"]
    users = source["user_ids"]
    valid = np.intersect1d(users[labels == 0], users[labels == 1])
    return {"rows": len(labels), "positives": int(labels.sum()), "negatives": int((labels == 0).sum()),
            "total_users": len(np.unique(users)), "valid_users": len(valid),
            "valid_rows": int(np.isin(users, valid).sum())}


def read_run(directory, config, train_ids, validation, seed, evidence, source):
    size = len(train_ids)
    metadata = json.loads((directory / "metrics.json").read_bytes())
    if (yaml.safe_load((directory / "config.yaml").read_bytes()) !=
            dict(config, groups={"attribute": [size]}, seeds=[seed])):
        raise ValueError(f"{directory}: run configuration differs from diagnostic configuration")
    if json.loads((directory / "movies.json").read_bytes()) != {"train": train_ids, "validation": validation}:
        raise ValueError(f"{directory}: training or validation movie list mismatch")

    path = directory / "validation.npz"
    expected = dict(evidence, method="attribute", seed=seed, steps=440, movie_tasks=1700,
                    checkpoint_reload_verified=True, validation_sha256=sha256(path))
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{directory}: run evidence differs from backbone, holdout, budget or predictions")
    batches = [update["movies"] for update in metadata["updates"]]
    if (batches != list(diagnostic_movie_batches(config["experiment_id"], train_ids, seed, 4, 85, 440))
            or set(movie for batch in batches for movie in batch) != set(train_ids)):
        raise ValueError(f"{directory}: invalid movie update budget, sampling order or coverage")
    if [row["step"] for row in metadata["checkpoints"]] != list(STEPS):
        raise ValueError(f"{directory}: invalid checkpoint sequence")

    labels, users = source["labels"], source["user_ids"]
    with np.load(path, allow_pickle=False) as archive:
        if (not np.array_equal(archive["steps"], STEPS)
                or any(not np.array_equal(archive[key], value) for key, value in source.items())):
            raise ValueError(f"{directory}: validation row identities, labels or checkpoint steps differ")
        random_logits = archive["random_cold"]
        predictions = {point: archive[point] for point in POINTS}
    if (random_logits.shape != labels.shape or random_logits.dtype.kind != "f"
            or any(scores.shape != (len(STEPS), len(labels)) or scores.dtype.kind != "f"
                   for scores in predictions.values())):
        raise ValueError(f"{directory}: expected floating-point predictions at every B row")
    random_metrics = compute_metrics(labels, random_logits, users)
    curve = []
    for index, step in enumerate(STEPS):
        points = {point: compute_metrics(labels, scores[index], users) for point, scores in predictions.items()}
        checkpoint = metadata["checkpoints"][index]
        if not math.isclose(points["adapted"]["logloss"], checkpoint["validation_query_logloss"],
                            rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{directory}: adapted B logloss does not reproduce at step {step}")
        curve.append({"step": step, **points})
    best = min(curve, key=lambda entry: entry["adapted"]["logloss"])
    if metadata["selected_step"] != best["step"]:
        raise ValueError(f"{directory}: selected step differs from the earliest minimum adapted B logloss")
    record = {"run_id": directory.name, "seed": seed, "train_movies": size, "curve": curve,
              "steps": metadata["steps"], "movie_tasks": metadata["movie_tasks"], "selected_step": best["step"],
              "git_commit": metadata["git_commit"], "validation_sha256": expected["validation_sha256"]}
    return record, random_logits, random_metrics, batches


def summarize(records, keys):
    summary = {}
    for key in keys:
        values = [entry[key] for entry in records]
        if values[0] is None:  # All cells use the same labels and user groups.
            summary[key] = {"mean": None, "std": None}
        else:
            summary[key] = {"mean": statistics.mean(values), "std": statistics.stdev(values)}
    return summary


def checkpoint(record, step):
    target = step if step is not None else record["selected_step"]
    return record["curve"][STEPS.index(target)]


def compare(sizes, runs, random_by_seed, step, reference_runs):
    small, large = sizes
    groups = {
        size: [checkpoint(runs[seed, size], step) for seed in random_by_seed]
        for size in sizes
    }
    summary = {str(size): {point: summarize([row[point] for row in points], METRICS) for point in POINTS}
               for size, points in groups.items()}
    deltas = []
    for seed, first, second in zip(random_by_seed, groups[small], groups[large], strict=True):
        random_loss = random_by_seed[seed]["logloss"]
        row = {"seed": seed}
        for point in POINTS:
            row[f"{point}_{large}_minus_{small}"] = second[point]["logloss"] - first[point]["logloss"]
        row[f"cold_{small}_minus_random"] = first["cold"]["logloss"] - random_loss
        row[f"cold_{large}_minus_random"] = second["cold"]["logloss"] - random_loss
        if reference_runs:
            previous = checkpoint(reference_runs[seed], step)
            for point in POINTS:
                original_loss = previous[point]["logloss"]
                row[f"{point}_73_191_minus_82_191"] = first[point]["logloss"] - original_loss
                row[f"{point}_73_296_minus_82_191"] = second[point]["logloss"] - original_loss
        deltas.append(row)
    delta_keys = [key for key in deltas[0] if key != "seed"]
    return {"groups": summary, "paired_deltas": {"by_seed": deltas, "summary": summarize(deltas, delta_keys)}}


def load_inputs(config, experiment):
    ratio, sizes = SIZE_DIAGNOSTICS[experiment]
    if (config["experiment_id"] != experiment or sorted(config["seeds"]) != [123, 456, 789]
            or config["groups"] != {"attribute": list(sizes)} or config["checkpoints"] != list(STEPS)
            or config["batch_size"] != 4 or config["movies_per_block"] != 85 or config["split_seed"] != 2026):
        raise ValueError(f"expected both {experiment} training sizes, three seeds and the full fixed budget")
    holdout_path = Path(config["holdout_path"])
    dataset = MovieLensDataset(config["data_root"], Split.META_B, Purpose.META_QUERY, holdout_path=holdout_path)
    holdout = json.loads(dataset.holdout_bytes)
    if holdout.get("ratio") != ratio:
        raise ValueError(f"{experiment} requires its own {ratio} holdout")
    train, validation = make_extended_meta_split(holdout, config["split_seed"])
    source = source_rows(dataset, validation)
    _, evidence = load_backbone(Path(config["base_run"]), holdout_path)
    return train, validation, source, evidence


def verify_base_training(config, evidence):
    base = Path(config["base_run"])
    saved = yaml.safe_load((base / "config.yaml").read_bytes())
    data = saved["data"]
    holdout = Path(data["holdout_path"])
    if data["split"] != "base_train" or sha256(holdout) != evidence["holdout_sha256"]:
        raise ValueError(f"{base}: pretraining snapshot must select base_train on its own verified holdout")
    settings = {key: saved[key] for key in ("seed", "batch_size", "epochs", "learning_rate")}
    if (any(type(saved[key]) is not int or saved[key] <= 0 for key in ("batch_size", "epochs"))
            or "steps" in saved):
        raise ValueError(f"{base}: invalid pretraining batch size or epoch budget")
    root = Path(data["root"])
    rows = len(MovieLensDataset(root, Split.BASE_TRAIN, Purpose.BASE_TRAIN, holdout_path=holdout))
    expected = {"seed": saved["seed"], "epochs": saved["epochs"], "rows": rows,
                "samples_seen": rows * saved["epochs"],
                "steps": math.ceil(rows / saved["batch_size"]) * saved["epochs"],
                "checkpoint_reload_verified": True}
    metadata = json.loads((base / "metrics.json").read_bytes())
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{base}: pretraining evidence differs from its configuration or retained rows")
    return settings, root / "base_candidate.npz"


def load_reference(config, run_root, train, validation, source, evidence):
    path = config["reference_config"]
    old_config = yaml.safe_load(Path(path).read_bytes())
    old_train, old_valid, old_source, old_evidence = load_inputs(old_config, "0.2.1")
    if (old_train != train[:191] or old_valid != validation
            or any(not np.array_equal(source[key], old_source[key]) for key in source)):
        raise ValueError("cross-backbone comparison requires identical 191 training movies and validation B rows")
    if any(old_config[key] != config[key] for key in ("inner_lr", "learning_rate")):
        raise ValueError("cross-backbone comparison requires the same meta-training learning rates")
    if old_evidence["backbone_sha256"] == evidence["backbone_sha256"]:
        raise ValueError("the 7:3 and 8:2 backbones must come from their distinct pretraining runs")
    root, old_root = Path(config["data_root"]), Path(old_config["data_root"])
    if root.resolve() != old_root.resolve():
        for name in ("meta_a.npz", "meta_b.npz", "items.npz"):
            if sha256(root / name) != sha256(old_root / name):
                raise ValueError(f"cross-backbone comparison requires the same {name} input")

    base_settings, base_source = verify_base_training(config, evidence)
    reference_settings, reference_source = verify_base_training(old_config, old_evidence)
    if (base_settings != reference_settings
            or (base_source.resolve() != reference_source.resolve()
                and sha256(base_source) != sha256(reference_source))):
        raise ValueError("cross-backbone comparison requires the same pretraining settings and candidate data")

    records, schedules = {}, {}
    for seed in config["seeds"]:
        directory = run_root / f"0.2.1-attribute-n191-s{seed}"
        record, _, _, batches = read_run(directory, old_config, old_train, old_valid, seed, old_evidence, old_source)
        records[seed] = record
        schedules[seed] = batches
    reference = {"experiment_id": "0.2.1", "config": path, **old_evidence, "runs": list(records.values())}
    return reference, records, schedules


def run(config_path, run_root, run_dir):
    config = yaml.safe_load(Path(config_path).read_bytes())
    experiment = config["experiment_id"]
    if experiment not in SIZE_DIAGNOSTICS:
        raise ValueError(f"unknown meta-size diagnostic {experiment}")
    _, sizes = SIZE_DIAGNOSTICS[experiment]
    seeds, run_root = config["seeds"], Path(run_root)
    train, validation, source, evidence = load_inputs(config, experiment)
    reference, reference_runs, reference_batches = None, {}, {}
    if experiment == "0.2.2":
        reference, reference_runs, reference_batches = load_reference(
            config, run_root, train, validation, source, evidence)

    runs, random_by_seed = {}, {}
    for seed in seeds:
        random_reference = None
        for size in sizes:
            directory = run_root / f"{experiment}-attribute-n{size}-s{seed}"
            record, logits, metrics, batches = read_run(directory, config, train[:size], validation, seed,
                                                       evidence, source)
            if size == 191 and reference_batches and batches != reference_batches[seed]:
                raise ValueError(f"{directory}: the two 191-movie runs require identical update schedules")
            runs[seed, size] = record
            if random_reference is None:
                random_reference = logits
                random_by_seed[seed] = {"seed": seed, **metrics}
            elif not np.array_equal(logits, random_reference):
                raise ValueError(f"{directory}: random cold predictions differ between paired runs")

    curve = [{"step": step, **compare(sizes, runs, random_by_seed, step, reference_runs)} for step in STEPS]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    random_runs = list(random_by_seed.values())
    report = {"git_commit": commit, "experiment_id": experiment, "seeds": seeds, **evidence,
              "coverage": validation_coverage(source), "runs": list(runs.values()), "curve": curve,
              "random_cold": {"by_seed": random_runs, "summary": summarize(random_runs, METRICS)},
              "fixed_step": curve[-1], "selected": compare(sizes, runs, random_by_seed, None, reference_runs)}
    if reference is not None:
        report["reference"] = reference
    publish(Path(run_dir), config, report)
    print(f"{run_dir}  seeds={seeds}  validation_movies={len(validation)}  validation_rows={len(source['labels'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.run_root, args.run_dir)
