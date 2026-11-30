"""Protocol checks for four-point replay with the actual MovieLens split reader."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from coldstart.data.meta_tasks import MovieTask
from coldstart.data.schema import FEATURE_WIDTH, GENRES_SLICE, MOVIE_INDEX, TITLE_SLICE, USER_INDEX, YEAR_INDEX
from coldstart.models.base_dnn import BaseDNN
from coldstart.models.generators.attribute import MetaGenerator
from coldstart.train.meta import score_tasks


MOVIES = (50, 51)
INNER_LR = 0.1
FIELDS = ("adapted", "history_means", "scoring_vectors", "logits")


def rows(movies, users):
    movies = np.asarray(movies)
    features = np.zeros((len(movies), FEATURE_WIDTH), dtype=np.int32)
    features[:, MOVIE_INDEX] = movies
    features[:, USER_INDEX] = users
    features[:, YEAR_INDEX] = movies + 2
    features[:, TITLE_SLICE.start] = movies + 4
    features[:, GENRES_SLICE.start] = movies + 6
    return features


def write_split(root, name, features, labels):
    np.savez(root / f"{name}.npz", features=features, label=labels.astype(np.uint8))
    path = root / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"splits": {}}
    manifest["splits"][name] = {"rows": len(labels)}
    path.write_text(json.dumps(manifest))


def read_split(root, name):
    with np.load(root / f"{name}.npz") as data:
        return torch.from_numpy(data["features"]).long(), torch.from_numpy(data["label"]).double()


def flip_labels(root, name, movie=None):
    features, labels = read_split(root, name)
    mask = torch.ones_like(labels, dtype=torch.bool) if movie is None else features[:, MOVIE_INDEX] == movie
    labels[mask] = 1 - labels[mask]
    write_split(root, name, features.numpy(), labels.numpy())


@dataclass
class ReplayCase:
    base: BaseDNN
    generator: MetaGenerator
    data: Path
    arrivals: Path

    def points(self, random_seed=None, *, movies=MOVIES, batch_size=4):
        from coldstart.eval.warmup import replay

        if random_seed is None:
            return replay(self.base, self.generator, movies, self.data, self.arrivals,
                          INNER_LR, batch_size=batch_size)
        return replay(self.base, None, movies, self.data, self.arrivals,
                      INNER_LR, random_seed=random_seed, batch_size=batch_size)


@pytest.fixture
def case(tmp_path):
    data, arrivals = tmp_path / "data", tmp_path / "arrivals"
    data.mkdir()
    arrivals.mkdir()
    items = rows(MOVIES, [1, 2])
    np.savez(data / "items.npz", movie_id=items[:, MOVIE_INDEX], year=items[:, YEAR_INDEX],
             title=items[:, TITLE_SLICE], genres=items[:, GENRES_SLICE],
             neighbors=np.full((2, 10), MOVIES[0], dtype=np.int32))
    # Interleaved movies, seven distinct final rows and a scoring batch size of four.
    final = rows([51, 50, 51, 51, 50, 51, 50], [42, 43, 44, 45, 46, 47, 48])
    write_split(data, "final_eval", final, np.arange(len(final)) % 2)
    for number, (start, count) in enumerate(((1, 20), (21, 10), (31, 10)), 1):
        movies = np.tile([51, 50], count)
        users = np.repeat(np.arange(start, start + count), 2)
        features = rows(movies, users)
        labels = (users + movies) % 4 == 0
        if number == 2:
            labels[movies == 50] = False
        write_split(arrivals, f"warm_{number}", features, labels)

    # The scorer is exactly user_embedding + supplied_movie_vector. Its gradient
    # is available analytically, independent of the production adaptation helper.
    base = BaseDNN(vocab_size=64, embedding_dim=1).double()
    base.mlp = nn.Linear(8, 1, bias=False).double()
    generator = MetaGenerator(1, "attribute").double()
    with torch.no_grad():
        base.embedding.weight[:, 0] = 0.2 + torch.arange(64, dtype=torch.double) / 100
        base.mlp.weight.zero_()
        base.mlp.weight[0, :2] = 1
        generator.attribute.weight.copy_(torch.tensor([[0.2, 0.3, 0.4]], dtype=torch.double))
        generator.attribute.bias.fill_(-0.1)
        generator.calibration.weight.fill_(0.7)
    return ReplayCase(base.requires_grad_(False).eval(), generator.requires_grad_(False).eval(), data, arrivals)


def cold_vectors(case):
    features = rows(MOVIES, [1, 2])
    return case.generator.initial(torch.from_numpy(features[:, YEAR_INDEX:]).long(), case.base.embedding)


def expected_scores(case, final, scoring_vectors):
    indices = torch.searchsorted(torch.tensor(MOVIES), final[:, MOVIE_INDEX].contiguous())
    return case.base.embedding(final[:, USER_INDEX]).squeeze(1) + scoring_vectors[indices, 0]


def test_cold_uses_only_item_attributes(case):
    for path in case.arrivals.glob("warm_*.npz"):
        path.unlink()
    before = next(case.points())
    assert before.count == 0
    expected = cold_vectors(case)
    assert expected[0].item() != expected[1].item()
    torch.testing.assert_close(before.scoring_vectors, expected)
    torch.testing.assert_close(before.adapted, expected)
    assert torch.count_nonzero(before.history_means) == 0
    final, _ = read_split(case.data, "final_eval")
    torch.testing.assert_close(before.logits, expected_scores(case, final, expected))

    path = case.data / "items.npz"
    with np.load(path) as archive:
        arrays = dict(archive)
    arrays["neighbors"][:] = MOVIES[1]
    np.savez(path, **arrays)
    after = next(case.points())
    for field in FIELDS:
        assert torch.equal(getattr(after, field), getattr(before, field))


def test_random_init_is_seeded_per_replay(case):
    (case.data / "items.npz").unlink()
    for path in case.arrivals.glob("warm_*.npz"):
        path.unlink()
    rng = torch.Generator(device="cpu").manual_seed(123)
    expected = torch.randn((len(MOVIES), 1), generator=rng, dtype=torch.double) * 0.01
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        state = torch.get_rng_state()
        cold = next(case.points(123))
        assert torch.equal(torch.get_rng_state(), state)
        torch.rand(20)
        reordered = next(case.points(123, movies=MOVIES[::-1], batch_size=2))
        other_seed = next(case.points(456))
    for point in (cold, reordered):
        assert point.count == 0 and torch.count_nonzero(point.history_means) == 0
        assert torch.equal(point.adapted, expected)
        assert torch.equal(point.scoring_vectors, expected)
        final, _ = read_split(case.data, "final_eval")
        torch.testing.assert_close(point.logits, expected_scores(case, final, expected))
    assert torch.all(other_seed.adapted != expected)


def test_random_warmup_matches_per_movie_gradient(case):
    weights = {key: value.clone() for key, value in case.base.state_dict().items()}
    points = list(case.points(123))
    assert [p.count for p in points] == [0, 20, 30, 40]
    adapted = points[0].adapted.clone()
    final, _ = read_split(case.data, "final_eval")
    positive_ids = [[], []]
    for number, point in enumerate(points[1:], 1):
        features, labels = read_split(case.arrivals, f"warm_{number}")
        for i, movie in enumerate(MOVIES):
            mask = features[:, MOVIE_INDEX] == movie
            users, feedback = features[mask, USER_INDEX], labels[mask]
            predictions = (case.base.embedding(users)[:, 0] + adapted[i, 0]).sigmoid()
            adapted[i] -= INNER_LR * (predictions - feedback).mean()
            positive_ids[i].extend(users[feedback == 1].tolist())
            mean = case.base.embedding(torch.tensor(positive_ids[i])).mean(0)
            torch.testing.assert_close(point.history_means[i], mean)
        torch.testing.assert_close(point.adapted, adapted)
        assert torch.equal(point.scoring_vectors, point.adapted)
        torch.testing.assert_close(point.logits, expected_scores(case, final, adapted))
    assert points[2].adapted[0].item() < points[1].adapted[0].item()
    for key, value in case.base.state_dict().items():
        assert torch.equal(value, weights[key])
    assert all(p.grad is None for p in case.base.parameters())


def test_warm_round_carries_uncalibrated_vector(case):
    points = list(case.points())
    assert [p.count for p in points] == [0, 20, 30, 40]
    adapted = cold_vectors(case).clone()
    final, _ = read_split(case.data, "final_eval")
    positive_ids = [[], []]
    for number, point in enumerate(points[1:], 1):
        features, labels = read_split(case.arrivals, f"warm_{number}")
        for i, movie in enumerate(MOVIES):
            mask = features[:, MOVIE_INDEX] == movie
            support, feedback = features[mask], labels[mask]
            users = support[:, USER_INDEX]
            predictions = (case.base.embedding(users)[:, 0] + adapted[i, 0]).sigmoid()
            adapted[i] -= INNER_LR * (predictions - feedback).mean()
            positive_ids[i].extend(users[feedback == 1].tolist())
            mean = case.base.embedding(torch.tensor(positive_ids[i])).mean(0)
            torch.testing.assert_close(point.history_means[i], mean)
            torch.testing.assert_close(point.scoring_vectors[i], adapted[i] + 0.7 * mean)
            if number == 1:
                task = MovieTask(movie, support[0, YEAR_INDEX:], support, feedback, support, feedback)
                meta = score_tasks(case.base, case.generator, [task], INNER_LR, training=False)
                torch.testing.assert_close(point.adapted[i], meta.adapted[0])
                torch.testing.assert_close(point.scoring_vectors[i], meta.calibrated[0])
        torch.testing.assert_close(point.adapted, adapted)
        torch.testing.assert_close(point.logits, expected_scores(case, final, point.scoring_vectors))

    # Movie 50's second batch is all negative: the adaptation changes, but no
    # positive user enters the history and the previous residual is nonzero.
    assert points[2].adapted[0].item() < points[1].adapted[0].item()
    assert points[2].history_means[0].item() == points[1].history_means[0].item()
    assert points[1].scoring_vectors[0].item() != points[1].adapted[0].item()


@pytest.mark.parametrize("seed", [None, 123], ids=["attribute", "random"])
@pytest.mark.parametrize("number", [1, 2, 3])
def test_future_feedback_cannot_change_prior_scores(case, number, seed):
    before = list(case.points(seed))
    flip_labels(case.arrivals, f"warm_{number}", movie=MOVIES[0])
    after = list(case.points(seed))
    final, _ = read_split(case.data, "final_eval")
    other_movie = final[:, MOVIE_INDEX] == MOVIES[1]
    for index, (old, new) in enumerate(zip(before, after, strict=True)):
        for field in FIELDS:
            if index < number:
                assert torch.equal(getattr(old, field), getattr(new, field))
            elif field == "logits":
                assert torch.equal(old.logits[other_movie], new.logits[other_movie])
            else:
                assert torch.equal(getattr(old, field)[1], getattr(new, field)[1])
    assert not torch.equal(before[number].adapted[0], after[number].adapted[0])
    assert not torch.equal(before[number].logits[~other_movie], after[number].logits[~other_movie])


@pytest.mark.parametrize("seed", [None, 123], ids=["attribute", "random"])
def test_final_labels_cannot_change_any_scores(case, seed):
    before = list(case.points(seed))
    flip_labels(case.data, "final_eval")
    after = list(case.points(seed))
    assert len(before) == len(after) == 4
    for old, new in zip(before, after):
        for field in FIELDS:
            assert torch.equal(getattr(old, field), getattr(new, field))


@pytest.mark.parametrize("seed", [None, 123], ids=["attribute", "random"])
def test_replay_reads_arrivals_in_order(case, monkeypatch, seed):
    opened = []
    original_load = np.load

    def observed(path, *args, **kwargs):
        if Path(path).parent == case.arrivals:
            opened.append(Path(path).stem)
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", observed)
    points = iter(case.points(seed))
    for number, count in enumerate([0, 20, 30, 40]):
        point = next(points)
        assert point.count == count and point.logits.shape == (7,)
        assert torch.isfinite(point.logits).all()
        assert opened == [f"warm_{i}" for i in range(1, number + 1)]
    with pytest.raises(StopIteration):
        next(points)


def test_warmup_preserves_model_weights(case):
    models = (case.base, case.generator)
    before = [{name: value.clone() for name, value in model.state_dict().items()} for model in models]
    assert len(list(case.points())) == 4
    for model, snapshot in zip(models, before):
        for name, value in model.state_dict().items():
            assert torch.equal(value, snapshot[name])
        assert all(param.grad is None for param in model.parameters())


def test_saved_logits_keep_stage_and_row_order(case, tmp_path):
    from scripts.evaluate_warmup import save_predictions

    points = list(case.points())
    summaries = save_predictions(tmp_path, iter(points), len(MOVIES), 7)
    with np.load(tmp_path / "logits.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["counts"], [0, 20, 30, 40])
        np.testing.assert_array_equal(saved["logits"], torch.stack([p.logits for p in points]).numpy())
    assert [entry["rows"] for entry in summaries] == [7] * 4


def test_warmup_config_rejects_mismatched_arrival_holdout(tmp_path):
    from scripts.evaluate_warmup import run

    default = Path(__file__).resolve().parents[1] / "configs" / "test_warmup.yaml"
    config = yaml.safe_load(default.read_text())
    assert config["seeds"] == [123, 456, 789]
    base = tmp_path / "base"
    arrivals = tmp_path / "arrivals"
    base.mkdir()
    arrivals.mkdir()
    holdout = tmp_path / "holdout.json"
    holdout.write_text(json.dumps({"base_movies": [1], "pseudo_movies": [2], "test_movies": [3]}))
    raw = holdout.read_bytes()
    (base / "holdout.json").write_bytes(raw)
    (base / "metrics.json").write_text(json.dumps({
        "data_split": "base_train", "holdout_sha256": hashlib.sha256(raw).hexdigest(),
    }))
    torch.save(BaseDNN().state_dict(), base / "weights.pt")
    (arrivals / "manifest.json").write_text(json.dumps({
        "algorithm": "gme-warm-v1", "holdout_sha256": "0" * 64,
        "splits": {name: {"rows": n, "rows_per_movie": n, "source": source}
                   for name, n, source in (("warm_1", 20, "warm_a"), ("warm_2", 10, "warm_b"),
                                           ("warm_3", 10, "warm_b"))},
    }))
    config.update(data_root=str(tmp_path / "missing"), arrivals_root=str(arrivals),
                  holdout_path=str(holdout), base_run=str(base), meta_run_root=str(tmp_path))
    path = tmp_path / "warmup.yaml"
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / "runs"
    with pytest.raises(ValueError, match="holdout"):
        run(path, output)
    assert not (output / "0.3-attribute-n85-s123").exists()


@pytest.fixture(scope="module")
def attribute_runs_82(tmp_path_factory):
    from coldstart.data.splits import make_holdout
    from scripts.train_meta import load_backbone, run
    from test_meta_tasks import make_meta_source

    root = tmp_path_factory.mktemp("attribute82")
    data, holdout_path, _ = make_meta_source(root / "data", old_count=1058)
    original = json.loads(holdout_path.read_bytes())
    old = original["base_movies"] + original["pseudo_movies"]
    holdout_path.write_text(json.dumps(make_holdout(old, old + original["test_movies"], 42, ratio="8:2")))
    base = root / "base"
    base.mkdir()
    (base / "holdout.json").write_bytes(holdout_path.read_bytes())
    digest = hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    (base / "metrics.json").write_text(json.dumps({"data_split": "base_train", "holdout_sha256": digest}))
    defaults = Path(__file__).resolve().parents[1] / "configs/meta_train_size.yaml"
    config = yaml.safe_load(defaults.read_bytes())
    config.update(data_root=str(data), holdout_path=str(holdout_path), base_run=str(base),
                  seeds=[123, 456], groups={"attribute": [191]})
    config_path = root / "meta.yaml"
    config_path.write_text(yaml.safe_dump(config))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        torch.save(BaseDNN().state_dict(), base / "weights.pt")
        run(config_path, root)
    backbone, evidence = load_backbone(base, holdout_path)
    return root, backbone, evidence, holdout_path, data


def test_replay_loads_82_attribute_checkpoint(attribute_runs_82):
    from scripts.evaluate_warmup import load_generator

    root, backbone, base_evidence, holdout, data = attribute_runs_82
    source = root / "0.2.1-attribute-n191-s123"
    generator, evidence = load_generator(source, 123, backbone, base_evidence, holdout, data)
    metrics = json.loads((source / "metrics.json").read_bytes())
    assert evidence["selected_step"] == metrics["selected_step"]
    assert evidence["generator_sha256"] == hashlib.sha256((source / "weights.pt").read_bytes()).hexdigest()
    assert evidence["validation_sha256"] == metrics["validation_sha256"]
    assert all(not parameter.requires_grad for parameter in generator.parameters())


@pytest.mark.parametrize("mismatch", [
    "backbone_sha256", "holdout_sha256", "movies", "selected_step", "validation_sha256", "weights",
    "cold", "adapted",
])
def test_82_replay_rejects_mismatched_generator(attribute_runs_82, tmp_path, mismatch):
    from scripts.evaluate_warmup import load_generator

    root, backbone, evidence, holdout, data = attribute_runs_82
    source = tmp_path / "seed123"
    shutil.copytree(root / "0.2.1-attribute-n191-s123", source)
    if mismatch == "weights":
        # Everything except the actual serialized model still points to seed 123.
        shutil.copyfile(root / "0.2.1-attribute-n191-s456" / "weights.pt", source / "weights.pt")
    elif mismatch == "movies":
        path = source / "movies.json"
        lists = json.loads(path.read_bytes())
        lists["train"][0], lists["validation"][0] = lists["validation"][0], lists["train"][0]
        path.write_text(json.dumps(lists))
    else:
        path = source / "metrics.json"
        metrics = json.loads(path.read_bytes())
        if mismatch in ("cold", "adapted"):
            archive = source / "validation.npz"
            with np.load(archive) as saved:
                arrays = dict(saved)
            index = arrays["steps"].tolist().index(metrics["selected_step"])
            arrays[mismatch][index, 0] += 1
            np.savez(archive, **arrays)
            metrics["validation_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        else:
            metrics[mismatch] = -1 if mismatch == "selected_step" else "0" * 64
        path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError):
        load_generator(source, 123, backbone, evidence, holdout, data)


@pytest.mark.parametrize(("replay_config", "metrics_config", "prefix"), [
    ("test_warmup_82", "metrics_attribute_82", "0.4.1-attribute-n191"),
    ("warmup_random_82", "metrics_random_82", "0.4.1-random"),
])
def test_82_configs_connect_replay_to_report(replay_config, metrics_config, prefix):
    configs = Path(__file__).resolve().parents[1] / "configs"
    replay = yaml.safe_load((configs / f"{replay_config}.yaml").read_text())
    report = yaml.safe_load((configs / f"{metrics_config}.yaml").read_text())
    assert replay["base_run"] == "runs/0.2.1-base"
    assert replay["holdout_path"] == "artifacts/holdouts/0.2.1/holdout.json"
    assert replay["arrivals_root"] == "artifacts/arrivals/0.4.1"
    assert replay["holdout_ratio"] == "8:2" and replay["run_prefix"] == prefix
    assert replay["seeds"] == [123, 456, 789]
    assert report["runs"] == [{"seed": seed, "run_dir": f"runs/{prefix}-s{seed}"} for seed in replay["seeds"]]
    if replay_config == "test_warmup_82":
        assert replay["meta_run_prefix"] == "0.2.1-attribute-n191"


def test_random_replay_cli_writes_report_inputs(case, tmp_path):
    # The production CLI loads a default-sized checkpoint. No meta run is present.
    base = tmp_path / "base"
    base.mkdir()
    holdout = tmp_path / "holdout.json"
    holdout.write_text(json.dumps({"base_movies": [1], "pseudo_movies": [2], "test_movies": list(MOVIES)}))
    (base / "holdout.json").write_bytes(holdout.read_bytes())
    holdout_hash = hashlib.sha256(holdout.read_bytes()).hexdigest()
    (base / "metrics.json").write_text(json.dumps({"data_split": "base_train", "holdout_sha256": holdout_hash}))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        torch.save(BaseDNN().state_dict(), base / "weights.pt")
    arrivals = case.arrivals / "manifest.json"
    splits = {}
    for number, (source, size) in enumerate((("warm_a", 20), ("warm_b", 10), ("warm_b", 10)), 1):
        splits[f"warm_{number}"] = {"source": source, "rows": len(MOVIES) * size, "rows_per_movie": size}
    arrivals.write_text(json.dumps({"algorithm": "gme-warm-v1", "holdout_sha256": holdout_hash, "splits": splits}))

    # User 42 has opposite labels on two different movies so GAUC is defined.
    features, labels = read_split(case.data, "final_eval")
    features[1, USER_INDEX] = features[0, USER_INDEX]
    source = "synthetic_final.tfrecord"
    final = case.data / "final_eval.npz"
    np.savez(final, features=features.numpy().astype(np.int32), label=labels.numpy().astype(np.uint8))
    (case.data / "manifest.json").write_text(json.dumps({"splits": {"final_eval": {
        "source": source, "rows": len(labels)}}}))

    seeds = [123, 456, 789]
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    run_root = tmp_path / "runs"
    config = tmp_path / "replay.yaml"
    config.write_text(yaml.safe_dump({
        "method": "random", "seeds": seeds, "inner_lr": INNER_LR, "batch_size": 4,
        "data_root": str(case.data), "arrivals_root": str(case.arrivals),
        "base_run": str(base), "holdout_path": str(holdout),
    }))
    subprocess.run([sys.executable, str(scripts / "evaluate_warmup.py"),
                    "--config", str(config), "--run-root", str(run_root)], check=True)

    report_runs = []
    for seed in seeds:
        directory = run_root / f"0.6.1-random-s{seed}"
        metadata = json.loads((directory / "metrics.json").read_text())
        assert metadata["method"] == "random" and metadata["seed"] == seed
        assert metadata["seed_role"] == "initialization"
        assert metadata["initialization"] == {"distribution": "normal", "mean": 0.0, "std": 0.01}
        assert metadata["meta_training_steps"] == 0 and metadata["warm_steps_per_movie"] == 3
        assert metadata["inner_lr"] == INNER_LR
        assert metadata["holdout_sha256"] == holdout_hash and metadata["final_source"] == source
        for key, path in (("backbone_sha256", base / "weights.pt"), ("final_eval_sha256", final),
                          ("arrivals_manifest_sha256", arrivals)):
            assert metadata[key] == hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(directory / "logits.npz") as saved:
            np.testing.assert_array_equal(saved["counts"], [0, 20, 30, 40])
            assert saved["logits"].shape == (4, len(labels))
            assert np.isfinite(saved["logits"]).all()
        report_runs.append({"seed": seed, "run_dir": str(directory)})

    config = tmp_path / "report.yaml"
    config.write_text(yaml.safe_dump({"method": "random", "data_root": str(case.data), "runs": report_runs}))
    report_dir = tmp_path / "report"
    subprocess.run([sys.executable, str(scripts / "report_metrics.py"),
                    "--config", str(config), "--run-dir", str(report_dir)], check=True)
    report = json.loads((report_dir / "metrics.json").read_text())
    assert report["method"] == "random" and report["seeds"] == seeds
    assert [p["count"] for p in report["summary"]] == [0, 20, 30, 40]
    for point in report["summary"]:
        for metric in ("auc", "gauc", "logloss"):
            assert np.isfinite(point[metric]["mean"]) and np.isfinite(point[metric]["std"])
