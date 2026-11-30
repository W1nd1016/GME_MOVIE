"""Replay three MovieLens arrivals from random or meta-trained movie embeddings."""

import argparse
import errno
import filecmp
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from coldstart.data.meta_tasks import load_meta_tasks, make_extended_meta_split, make_meta_split
from coldstart.data.splits import WARM_ARRIVAL_ALGORITHM
from coldstart.eval.warmup import RANDOM_INIT_STD, replay
from coldstart.models.generators.attribute import MetaGenerator
from coldstart.train.meta import score_validation_queries

if __package__:
    from .train_meta import PROJECT_ROOT, load_backbone, sha256
else:  # Direct CLI invocation from the repository root.
    from train_meta import PROJECT_ROOT, load_backbone, sha256


COUNTS = (0, 20, 30, 40)


def verify_arrivals(manifest_path, holdout_hash, movies):
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("holdout_sha256") != holdout_hash:
        raise ValueError("arrival manifest must match the backbone holdout")
    expected = {}
    for number, (source, size) in enumerate((("warm_a", 20), ("warm_b", 10), ("warm_b", 10)), 1):
        expected[f"warm_{number}"] = {"source": source, "rows_per_movie": size, "rows": movies * size}
    if manifest.get("algorithm") != WARM_ARRIVAL_ALGORITHM or manifest.get("splits") != expected:
        raise ValueError("arrival manifest must describe the verified three MovieLens rounds")


def verify_validation_checkpoint(meta_run, metrics, cold, adapted):
    """Compare the reloaded model with both saved views of validation B at the selected step."""
    archive_path = meta_run / "validation.npz"
    digest = sha256(archive_path)
    if metrics.get("validation_sha256") != digest:
        raise ValueError(f"{meta_run}: validation predictions differ from the training record")
    steps = [entry["step"] for entry in metrics["checkpoints"]]
    index = steps.index(metrics["selected_step"])
    with np.load(archive_path, allow_pickle=False) as saved:
        if (not np.array_equal(saved["steps"], steps)
                or not np.array_equal(saved["cold"][index], cold.flatten().numpy())
                or not np.array_equal(saved["adapted"][index], adapted.flatten().numpy())):
            raise ValueError(f"{meta_run}: weights do not reproduce the selected validation checkpoint")
    return digest


def load_generator(meta_run, seed, backbone, base_evidence, holdout_path, data_root):
    config = yaml.safe_load((meta_run / "config.yaml").read_bytes())
    metrics = json.loads((meta_run / "metrics.json").read_bytes())
    holdout = json.loads(holdout_path.read_bytes())
    ratio = holdout.get("ratio", "9:1")
    if ratio == "8:2":
        train, validation = make_extended_meta_split(holdout, config["split_seed"])
        if (config.get("experiment_id") != "0.2.1" or config.get("smoke", False)
                or metrics["steps"] != 440 or metrics["movie_tasks"] != 1700):
            raise ValueError(f"{meta_run}: expected the full 0.2.1 meta-training run")
    elif ratio == "9:1":
        train, validation = make_meta_split(holdout["pseudo_movies"], config["split_seed"])
    else:
        raise ValueError(f"unsupported replay holdout: {ratio}")
    if (config["seeds"] != [seed] or config["groups"] != {"attribute": [len(train)]}
            or metrics["method"] != "attribute" or metrics["seed"] != seed):
        raise ValueError(f"{meta_run} must be the requested {len(train)}-movie attribute run")
    if any(metrics.get(name) != value for name, value in base_evidence.items()):
        raise ValueError(f"{meta_run} was trained with a different backbone or holdout")
    if json.loads((meta_run / "movies.json").read_bytes()) != {"train": train, "validation": validation}:
        raise ValueError(f"{meta_run} movie lists do not match the pseudo-movie split")
    best = min(metrics["checkpoints"], key=lambda entry: (entry["validation_query_logloss"], entry["step"]))
    if metrics["selected_step"] != best["step"] or not metrics["checkpoint_reload_verified"]:
        raise ValueError(f"{meta_run} must use the checkpoint selected by meta-validation")
    inner_lr = config["inner_lr"]
    if inner_lr != 0.1:
        raise ValueError(f"{meta_run} must use the approved one-step adaptation rate of 0.1")
    generator = MetaGenerator(backbone.embedding.embedding_dim, "attribute")
    weights = meta_run / "weights.pt"
    generator.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    evidence = {"generator_sha256": sha256(weights), "meta_run": str(meta_run),
                "meta_git_commit": metrics["git_commit"], "selected_step": best["step"], "inner_lr": inner_lr}
    if ratio == "8:2":
        tasks = load_meta_tasks(data_root, holdout_path)
        ordered = [tasks[movie] for movie in sorted(validation)]
        cold, adapted = score_validation_queries(backbone, generator, ordered, inner_lr)
        evidence["validation_sha256"] = verify_validation_checkpoint(meta_run, metrics, cold, adapted)
    return generator.requires_grad_(False).eval(), evidence


def save_predictions(staged, points, movie_count, final_rows):
    summaries, predictions = [], []
    for count, point in zip(COUNTS, points, strict=True):
        if point.count != count or len(point.scoring_vectors) != movie_count:
            raise ValueError(f"incomplete movie coverage at {count} interactions")
        logits = point.logits.detach().cpu().numpy()
        if logits.shape != (final_rows,) or not np.isfinite(logits).all():
            raise ValueError(f"expected one finite logit per final interaction at {count}")
        predictions.append(logits.copy())
        summaries.append({"count": count, "movies": movie_count, "rows": final_rows,
                          "all_finite": True, "logits_sha256": hashlib.sha256(logits.tobytes()).hexdigest()})
    np.savez(staged / "logits.npz", counts=np.array(COUNTS), logits=np.stack(predictions))
    return summaries


def publish(staged, output):
    """Keep the first complete run if an identical replay already exists."""
    if not output.exists() and not output.is_symlink():
        try:
            staged.rename(output)
            return
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR):
                raise
    names = {"config.yaml", "metrics.json", "logits.npz"}
    if (not output.is_symlink() and output.is_dir() and {p.name for p in output.iterdir()} == names
            and all((output / name).is_file() and not (output / name).is_symlink() for name in names)):
        old = json.loads((output / "metrics.json").read_bytes())
        new = json.loads((staged / "metrics.json").read_bytes())
        # Identical evidence and logits can be replayed after later documentation commits.
        old.pop("git_commit", None)
        new.pop("git_commit", None)
        if old == new and all(filecmp.cmp(staged / name, output / name, shallow=False)
                              for name in ("config.yaml", "logits.npz")):
            return
    raise FileExistsError(f"existing warm-up run conflicts with this replay: {output}")


def run(config_path, run_root, *, smoke=False):
    config = yaml.safe_load(Path(config_path).read_bytes())
    method = config.get("method", "attribute")
    if method not in ("attribute", "random"):
        raise ValueError(f"unknown movie initialization method: {method}")
    if method == "random" and config.get("inner_lr") != 0.1:
        raise ValueError("the random baseline requires the shared adaptation rate of 0.1")
    smoke = smoke or config.get("smoke", False)
    seeds, batch_size = config["seeds"], config["batch_size"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("expected distinct 32-bit seeds")
    if type(batch_size) is not int or batch_size <= 0 or type(smoke) is not bool:
        raise ValueError("batch_size must be a positive integer and smoke a boolean")
    data_root, arrivals_root = Path(config["data_root"]), Path(config["arrivals_root"])
    holdout_path = Path(config["holdout_path"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    backbone, base_evidence = load_backbone(Path(config["base_run"]), holdout_path)
    holdout = json.loads(holdout_path.read_bytes())
    ratio = config.get("holdout_ratio", "9:1")
    if ratio not in ("9:1", "8:2") or holdout.get("ratio", "9:1") != ratio:
        raise ValueError("the replay ratio must match the backbone holdout")
    movies = holdout["test_movies"]
    manifest = arrivals_root / "manifest.json"
    verify_arrivals(manifest, base_evidence["holdout_sha256"], len(movies))
    final = json.loads((data_root / "manifest.json").read_bytes())["splits"]["final_eval"]
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    replay_seeds = seeds[:1] if smoke else seeds
    legacy_prefix = "0.6.1-random" if method == "random" else "0.3-attribute-n85"
    run_prefix = config.get("run_prefix", legacy_prefix)
    if not isinstance(run_prefix, str) or not run_prefix or Path(run_prefix).name != run_prefix:
        raise ValueError("run_prefix must be a nonempty directory name")
    for seed in replay_seeds:
        run_id = f"{run_prefix}-s{seed}"
        if smoke:
            run_id = f"{run_prefix}-smoke"
            if "run_prefix" not in config and method == "attribute":
                run_id = "0.3-smoke"
        if method == "random":
            generator = None
            model_evidence = {
                "method": method, "inner_lr": config["inner_lr"], "seed_role": "initialization",
                "initialization": {"distribution": "normal", "mean": 0.0, "std": RANDOM_INIT_STD},
                "meta_training_steps": 0, "warm_steps_per_movie": len(COUNTS) - 1,
            }
        else:
            meta_prefix = config.get("meta_run_prefix", "0.2-attribute-n85")
            meta_run = Path(config["meta_run_root"]) / f"{meta_prefix}-s{seed}"
            generator, model_evidence = load_generator(
                meta_run, seed, backbone, base_evidence, holdout_path, data_root
            )
        with TemporaryDirectory(dir=run_root) as temporary:
            staged = Path(temporary) / run_id
            staged.mkdir()
            points = replay(backbone, generator, movies, data_root, arrivals_root,
                            model_evidence["inner_lr"], batch_size=batch_size,
                            random_seed=seed if method == "random" else None)
            summaries = save_predictions(staged, points, len(movies), final["rows"])
            metrics = {**base_evidence, **model_evidence, "git_commit": git_commit, "seed": seed,
                       "arrivals_manifest_sha256": sha256(manifest), "final_source": final["source"],
                       "final_eval_sha256": sha256(data_root / "final_eval.npz"),
                       "points": summaries}
            snapshot = dict(config, seeds=[seed], smoke=smoke)
            (staged / "config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False))
            (staged / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
            publish(staged, run_root / run_id)
        print(f"{run_id}  movies={len(movies)}  final_rows={final['rows']}  counts={COUNTS}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.config, args.run_root, smoke=args.smoke)
