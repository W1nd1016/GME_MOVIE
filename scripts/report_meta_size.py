"""Report the paired 85/191-movie diagnostic from saved meta-validation B predictions."""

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
    from .train_meta import PROJECT_ROOT, load_backbone, movie_batches, sha256
else:
    from report_metrics import publish
    from train_meta import PROJECT_ROOT, load_backbone, movie_batches, sha256


SIZES = (85, 191)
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
    if (batches != list(movie_batches(train_ids, seed, 4, 85, 440))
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
    return record, random_logits, random_metrics


def summarize(records, keys):
    summary = {}
    for key in keys:
        values = [entry[key] for entry in records]
        if values[0] is None:  # All cells use the same labels and user groups.
            summary[key] = {"mean": None, "std": None}
        else:
            summary[key] = {"mean": statistics.mean(values), "std": statistics.stdev(values)}
    return summary


def compare(runs, random_by_seed, step):
    groups = {}
    for size in SIZES:
        points = []
        for seed in random_by_seed:
            record = runs[seed, size]
            target = step if step is not None else record["selected_step"]
            points.append(record["curve"][STEPS.index(target)])
        groups[size] = points
    summary = {str(size): {point: summarize([row[point] for row in points], METRICS) for point in POINTS}
               for size, points in groups.items()}
    deltas = []
    for seed, small, large in zip(random_by_seed, groups[85], groups[191], strict=True):
        random_loss = random_by_seed[seed]["logloss"]
        deltas.append({"seed": seed,
                       "cold_191_minus_85": large["cold"]["logloss"] - small["cold"]["logloss"],
                       "adapted_191_minus_85": large["adapted"]["logloss"] - small["adapted"]["logloss"],
                       "cold_85_minus_random": small["cold"]["logloss"] - random_loss,
                       "cold_191_minus_random": large["cold"]["logloss"] - random_loss})
    delta_keys = [key for key in deltas[0] if key != "seed"]
    return {"groups": summary, "paired_deltas": {"by_seed": deltas, "summary": summarize(deltas, delta_keys)}}


def run(config_path, run_root, run_dir):
    config = yaml.safe_load(Path(config_path).read_bytes())
    seeds = config["seeds"]
    if (config["experiment_id"] != "0.2.1" or sorted(seeds) != [123, 456, 789]
            or config["groups"] != {"attribute": list(SIZES)} or config["checkpoints"] != list(STEPS)
            or config["batch_size"] != 4 or config["movies_per_block"] != 85 or config["split_seed"] != 2026):
        raise ValueError("expected both training sizes, three distinct diagnostic seeds and the full fixed budget")
    holdout_path = Path(config["holdout_path"])
    dataset = MovieLensDataset(config["data_root"], Split.META_B, Purpose.META_QUERY, holdout_path=holdout_path)
    holdout = json.loads(dataset.holdout_bytes)
    if holdout["split_seed"] != 42:
        raise ValueError("expected the nested item holdout from seed 42")
    train, validation = make_extended_meta_split(holdout, config["split_seed"])
    source = source_rows(dataset, validation)
    _, evidence = load_backbone(Path(config["base_run"]), holdout_path)
    runs, random_by_seed = {}, {}
    for seed in seeds:
        random_reference = None
        for size in SIZES:
            directory = Path(run_root) / f"0.2.1-attribute-n{size}-s{seed}"
            record, logits, metrics = read_run(directory, config, train[:size], validation, seed, evidence, source)
            runs[seed, size] = record
            if random_reference is None:
                random_reference = logits
                random_by_seed[seed] = {"seed": seed, **metrics}
            elif not np.array_equal(logits, random_reference):
                raise ValueError(f"{directory}: random cold predictions differ between paired runs")

    curve = [{"step": step, **compare(runs, random_by_seed, step)} for step in STEPS]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    random_runs = list(random_by_seed.values())
    report = {"git_commit": commit, "experiment_id": config["experiment_id"], "seeds": seeds, **evidence,
              "coverage": validation_coverage(source), "runs": list(runs.values()), "curve": curve,
              "random_cold": {"by_seed": random_runs, "summary": summarize(random_runs, METRICS)},
              "fixed_step": curve[-1], "selected": compare(runs, random_by_seed, None)}
    publish(Path(run_dir), config, report)
    print(f"{run_dir}  seeds={seeds}  validation_movies={len(validation)}  validation_rows={len(source['labels'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.run_root, args.run_dir)
