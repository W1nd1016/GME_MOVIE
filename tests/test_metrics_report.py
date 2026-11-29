"""Exercise the report with independently written, row-aligned replay artifacts."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from coldstart.data.schema import FEATURE_WIDTH, MOVIE_INDEX, USER_INDEX


COUNTS = [0, 20, 30, 40]
NAMES = ["cold", "warm-1", "warm-2", "warm-3"]
SEEDS = [123, 456, 789]
SOURCE = "data_with_hist/test_test_w_ngb_hist.tfrecord"
COMMIT = "1" * 40


def write_case(root, *, one_class=False):
    data = root / "data"
    data.mkdir()
    labels = np.array([1, 0, 0, 1, 1, 0], dtype=np.uint8)
    if one_class:
        labels[:] = 1
    features = np.zeros((len(labels), FEATURE_WIDTH), dtype=np.int32)
    features[:, USER_INDEX] = [1, 2, 1, 3, 2, 1]
    features[:, MOVIE_INDEX] = [7, 8, 8, 7, 7, 9]
    final = data / "final_eval.npz"
    np.savez(final, features=features, label=labels)
    (data / "manifest.json").write_text(json.dumps(
        {"splits": {"final_eval": {"rows": len(labels), "source": SOURCE}}}))
    sign = np.where(labels == 1, 1, -1)
    entries = []
    for index, seed in enumerate(SEEDS):
        directory = root / f"replay-s{seed}"
        directory.mkdir()
        margins = np.array([index - 1, 0, 1, 2], dtype=np.float32)
        logits = (margins[:, None] * sign).astype(np.float32)
        np.savez(directory / "logits.npz", counts=COUNTS, logits=logits)
        points = [{"count": count, "rows": len(labels), "movies": 3, "all_finite": True,
                   "logits_sha256": hashlib.sha256(row.tobytes()).hexdigest()}
                  for count, row in zip(COUNTS, logits)]
        evidence = {"seed": seed, "git_commit": COMMIT, "final_source": SOURCE, "points": points,
                    "final_eval_sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
                    "backbone_sha256": "a" * 64, "holdout_sha256": "b" * 64,
                    "arrivals_manifest_sha256": "c" * 64}
        (directory / "metrics.json").write_text(json.dumps(evidence))
        entries.append({"seed": seed, "run_dir": str(directory)})
    config = root / "report.yaml"
    config.write_text(yaml.safe_dump({"data_root": str(data), "method": "fixture", "runs": entries}))
    return config


def test_report_preserves_final_row_and_point_order(tmp_path):
    from scripts.report_metrics import run

    config = write_case(tmp_path)
    output = tmp_path / "report"
    run(config, output)
    report = json.loads((output / "metrics.json").read_text())
    assert report["seeds"] == SEEDS
    assert report["method"] == "fixture" and len(report["git_commit"]) == 40
    assert report["final_source"] == SOURCE
    source_digest = hashlib.sha256((tmp_path / "data/final_eval.npz").read_bytes()).hexdigest()
    assert report["final_eval_sha256"] == source_digest
    assert [report[k] for k in ("backbone_sha256", "holdout_sha256", "arrivals_manifest_sha256")] == [
        c * 64 for c in "abc"]
    assert [entry["seed"] for entry in report["runs"]] == SEEDS
    for index, entry in enumerate(report["runs"]):
        run_id = f"replay-s{SEEDS[index]}"
        assert entry["run_id"] == run_id and entry["git_commit"] == COMMIT
        evidence = json.loads((tmp_path / run_id / "metrics.json").read_text())
        assert [p["count"] for p in entry["points"]] == COUNTS
        assert [p["name"] for p in entry["points"]] == NAMES
        for point, margin, source in zip(entry["points"], [index - 1, 0, 1, 2], evidence["points"]):
            auc = {-1: 0, 0: 0.5, 1: 1, 2: 1}[margin]
            assert (point["auc"], point["gauc"]) == (auc, auc)
            assert point["logloss"] == pytest.approx(math.log1p(math.exp(-margin)), abs=1e-12)
            assert (point["rows"], point["valid_users"], point["total_users"]) == (6, 2, 3)
            assert point["logits_sha256"] == source["logits_sha256"]


def test_report_aggregates_per_seed_with_sample_std(tmp_path):
    from scripts.report_metrics import run

    config = write_case(tmp_path)
    output = tmp_path / "report"
    run(config, output)
    summary = json.loads((output / "metrics.json").read_text())["summary"]
    assert [p["count"] for p in summary] == COUNTS
    assert [p["name"] for p in summary] == NAMES
    for metric in ("auc", "gauc"):
        assert summary[0][metric] == {"mean": 0.5, "std": 0.5}
        assert [p[metric]["std"] for p in summary[1:]] == [0, 0, 0]
    losses = [math.log1p(math.exp(-m)) for m in (-1, 0, 1)]
    assert summary[0]["logloss"] == pytest.approx({"mean": np.mean(losses), "std": np.std(losses, ddof=1)})


@pytest.mark.parametrize("change", ["final_rows", "logit_columns", "integer_header", "opposite_endian",
                                    "counts", "final_source", "seed", "rows", "backbone_sha256",
                                    "holdout_sha256", "arrivals_manifest_sha256", "duplicate_seed"])
def test_report_rejects_mismatched_evidence(tmp_path, change):
    from scripts.report_metrics import run

    config = write_case(tmp_path)
    directory = tmp_path / "replay-s456"
    metadata = directory / "metrics.json"
    if change == "final_rows":
        path = tmp_path / "data/final_eval.npz"
        with np.load(path) as z:
            arrays = {k: z[k][::-1] for k in z.files}
        np.savez(path, **arrays)
    elif change in ("logit_columns", "integer_header", "opposite_endian", "counts"):
        path = directory / "logits.npz"
        with np.load(path) as z:
            counts, logits = z["counts"], z["logits"]
        if change == "counts":
            counts = counts[::-1]
        elif change == "logit_columns":
            logits = logits[:, ::-1]
        else:
            dtype = np.int32 if change == "integer_header" else logits.dtype.newbyteorder("S")
            altered = logits.view(dtype)
            assert altered.tobytes() == logits.tobytes()
            logits = altered
        np.savez(path, counts=counts, logits=logits)
    elif change == "duplicate_seed":
        cfg = yaml.safe_load(config.read_text())
        cfg["runs"][1] = cfg["runs"][0]
        config.write_text(yaml.safe_dump(cfg))
    else:
        record = json.loads(metadata.read_text())
        if change == "rows":
            record["points"][2]["rows"] -= 1
        else:
            record[change] = {"seed": 123, "final_source": "different.tfrecord"}.get(change, "9" * 64)
        metadata.write_text(json.dumps(record))
    output = tmp_path / "report"
    with pytest.raises(ValueError):
        run(config, output)
    assert not output.exists()


def test_report_smoke_cli_repeats_and_preserves_conflicts(tmp_path):
    from scripts.report_metrics import run

    config = write_case(tmp_path)
    output = tmp_path / "smoke"
    script = Path(__file__).resolve().parents[1] / "scripts/report_metrics.py"
    subprocess.run([sys.executable, str(script), "--config", str(config), "--run-dir", str(output),
                    "--smoke"], check=True)
    snapshot = {p.name: p.read_bytes() for p in output.iterdir()}
    assert set(snapshot) == {"config.yaml", "metrics.json"}
    report = json.loads(snapshot["metrics.json"])
    assert report["seeds"] == [123] and report["summary"] == []
    assert len(report["runs"]) == 1 and len(report["runs"][0]["points"]) == 4
    run(config, output, smoke=True)
    with pytest.raises(FileExistsError):
        run(config, output)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == snapshot


@pytest.mark.parametrize("damaged", [b"{}", b"{"])
def test_report_preserves_damaged_prior_run(tmp_path, damaged):
    from scripts.report_metrics import run

    config = write_case(tmp_path)
    output = tmp_path / "report"
    run(config, output, smoke=True)
    saved_config = (output / "config.yaml").read_bytes()
    (output / "metrics.json").write_bytes(damaged)
    with pytest.raises(FileExistsError):
        run(config, output, smoke=True)
    assert (output / "metrics.json").read_bytes() == damaged
    assert (output / "config.yaml").read_bytes() == saved_config


def test_report_keeps_undefined_metrics_in_json(tmp_path):
    from scripts.report_metrics import run

    config = write_case(tmp_path, one_class=True)
    output = tmp_path / "report"
    run(config, output)
    report = json.loads((output / "metrics.json").read_text())
    for point in report["runs"][0]["points"]:
        assert point["auc"] is None and point["gauc"] is None
        assert point["valid_users"] == 0 and point["total_users"] == 3
        assert point["undefined"] and math.isfinite(point["logloss"])
    for point in report["summary"]:
        assert point["auc"] == point["gauc"] == {"mean": None, "std": None}
        assert math.isfinite(point["logloss"]["mean"])
