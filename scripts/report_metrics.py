"""Report one method's four MovieLens evaluation points from saved predictions."""

import argparse
import errno
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from coldstart.data.movielens import MovieLensDataset
from coldstart.data.schema import MOVIE_INDEX, USER_INDEX, Purpose, Split
from coldstart.eval.metrics import compute_metrics

if __package__:
    from .evaluate_warmup import COUNTS
    from .train_meta import PROJECT_ROOT, sha256
else:
    from evaluate_warmup import COUNTS
    from train_meta import PROJECT_ROOT, sha256


POINT_NAMES = ("cold", "warm-1", "warm-2", "warm-3")
PROTOCOL_HASHES = ("backbone_sha256", "holdout_sha256", "arrivals_manifest_sha256")


def read_points(directory, metadata, dataset, movie_count):
    """Verify the writer's byte-level row order before assigning any labels."""
    with np.load(directory / "logits.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"counts", "logits"} or not np.array_equal(archive["counts"], COUNTS):
            raise ValueError(f"{directory}: expected the four ordered replay counts {COUNTS}")
        logits = archive["logits"]
    labels = dataset.labels.numpy()
    users = dataset.features[:, USER_INDEX].numpy()
    if logits.shape != (len(COUNTS), len(labels)):
        raise ValueError(f"{directory}: expected four complete rows of final-set predictions")
    # The 0.3 writer hashes tensor bytes; check their declared interpretation too.
    if logits.dtype.kind != "f" or not logits.dtype.isnative:
        raise ValueError(f"{directory}: expected native-endian floating-point replay logits")

    points = []
    for name, count, row, evidence in zip(POINT_NAMES, COUNTS, logits, metadata["points"], strict=True):
        digest = hashlib.sha256(row.tobytes()).hexdigest()
        if (evidence["count"] != count or evidence["rows"] != len(labels)
                or evidence["movies"] != movie_count or evidence["all_finite"] is not True
                or evidence["logits_sha256"] != digest):
            raise ValueError(f"{directory}: prediction evidence mismatch at {count} interactions")
        points.append({"name": name, "count": count, "logits_sha256": digest,
                       **compute_metrics(labels, row, users)})
    return points


def summarize(runs):
    summary = []
    for index, (name, count) in enumerate(zip(POINT_NAMES, COUNTS, strict=True)):
        point = {"name": name, "count": count}
        for metric in ("auc", "gauc", "logloss"):
            values = [record["points"][index][metric] for record in runs]
            # Undefined AUCs depend only on the shared labels and user groups.
            if values[0] is None:
                point[metric] = {"mean": None, "std": None}
            else:
                point[metric] = {"mean": statistics.mean(values), "std": statistics.stdev(values)}
        summary.append(point)
    return summary


def publish(output, config, report):
    """Install both report files together and preserve the first matching run."""
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot = yaml.safe_dump(config, sort_keys=False)
    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / "report"
        staged.mkdir()
        (staged / "config.yaml").write_text(snapshot, encoding="utf-8")
        (staged / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        if not output.exists() and not output.is_symlink():
            try:
                staged.rename(output)
                return
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR):
                    raise
    if (output.is_dir() and not output.is_symlink()
            and {p.name for p in output.iterdir()} == {"config.yaml", "metrics.json"}
            and all(p.is_file() and not p.is_symlink() for p in output.iterdir())
            and (output / "config.yaml").read_text(encoding="utf-8") == snapshot):
        try:
            previous = json.loads((output / "metrics.json").read_bytes())
        except (ValueError, UnicodeError) as error:
            raise FileExistsError(f"existing report is unreadable: {output}") from error
        # Later documentation commits can reproduce the original report.
        if (isinstance(previous, dict) and isinstance(previous.get("git_commit"), str)
                and re.fullmatch("[0-9a-f]{40}", previous["git_commit"])
                and previous == dict(report, git_commit=previous["git_commit"])):
            return
    raise FileExistsError(f"existing report conflicts with this run: {output}")


def run(config_path, run_dir, *, smoke=False):
    config = yaml.safe_load(Path(config_path).read_bytes())
    smoke = smoke or config.get("smoke", False)
    entries = config["runs"]
    if not isinstance(entries, list) or not entries or type(smoke) is not bool:
        raise ValueError("expected a nonempty runs list and a boolean smoke setting")
    seeds = [entry["seed"] for entry in entries]
    if (any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("each run must have a distinct 32-bit training seed")
    if not smoke and not 3 <= len(entries) <= 5:
        raise ValueError("a full report requires three to five training seeds")
    if not isinstance(config["method"], str) or not config["method"].strip():
        raise ValueError("expected a method name")
    selected = entries[:1] if smoke else entries

    root = Path(config["data_root"])
    dataset = MovieLensDataset(root, Split.FINAL_EVAL, Purpose.SCORE)
    movie_count = len(np.unique(dataset.features[:, MOVIE_INDEX].numpy()))
    source = json.loads((root / "manifest.json").read_bytes())["splits"]["final_eval"]["source"]
    final_digest = sha256(root / "final_eval.npz")
    runs = []
    protocol = {}
    for entry in selected:
        directory = Path(entry["run_dir"])
        metadata = json.loads((directory / "metrics.json").read_bytes())
        if (type(metadata["seed"]) is not int or metadata["seed"] != entry["seed"]
                or metadata["final_source"] != source or metadata["final_eval_sha256"] != final_digest):
            raise ValueError(f"{directory}: training seed or final scoring source mismatch")
        hashes = {key: metadata[key] for key in PROTOCOL_HASHES}
        if any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in hashes.values()):
            raise ValueError(f"{directory}: expected SHA-256 evidence for the backbone, holdout and arrivals")
        if protocol and hashes != protocol:
            raise ValueError(f"{directory}: backbone, holdout or arrival batches differ across seeds")
        protocol = hashes
        runs.append({"seed": entry["seed"], "run_id": directory.name, "git_commit": metadata["git_commit"],
                     "points": read_points(directory, metadata, dataset, movie_count)})

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    report = {"git_commit": commit, "method": config["method"], "seeds": [entry["seed"] for entry in selected],
              "final_source": source, "final_eval_sha256": final_digest, **protocol,
              "runs": runs, "summary": [] if smoke else summarize(runs)}
    publish(Path(run_dir), dict(config, runs=selected, smoke=smoke), report)
    print(f"{run_dir}  seeds={report['seeds']}  final_rows={len(dataset)}  counts={COUNTS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.config, args.run_dir, smoke=args.smoke)
