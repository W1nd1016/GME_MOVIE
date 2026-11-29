"""Hand-calculated contracts for one evaluation point."""

from math import log

import numpy as np
import pytest

from coldstart.eval.metrics import compute_metrics


def test_metrics_match_hand_calculated_example():
    t = log(3)
    result = compute_metrics(
        labels=[1, 1, 1, 0, 0, 0],
        logits=[t, -t, -t, t, t, -t],
        user_ids=[11, 22, 33, 11, 22, 11],
    )
    assert result["auc"] == pytest.approx(1 / 3, abs=1e-12, rel=0)
    assert result["gauc"] == pytest.approx(9 / 20, abs=1e-12, rel=0)
    assert result["logloss"] == pytest.approx(log(4) - t / 3, abs=1e-12, rel=0)
    assert (result["rows"], result["valid_users"], result["total_users"]) == (6, 2, 3)
    assert result["undefined"] == {}


@pytest.mark.parametrize(("labels", "users", "auc", "gauc", "valid_users"), [
    ([0, 1, 1, 0], [1, 2, 1, 2], 0.5, 0.5, 2),
    ([0, 0, 1, 1], [1, 1, 2, 2], 0.5, None, 0),
    ([1, 1, 1], [1, 2, 1], None, None, 0),
    ([0, 0], [1, 2], None, None, 0),
])
def test_metrics_handle_ties_and_undefined_groups(labels, users, auc, gauc, valid_users):
    result = compute_metrics(labels, np.zeros(len(labels)), users)
    assert (result["auc"], result["gauc"]) == (auc, gauc)
    assert result["logloss"] == pytest.approx(log(2), abs=1e-12, rel=0)
    assert (result["rows"], result["valid_users"], result["total_users"]) == (len(labels), valid_users, 2)
    assert set(result["undefined"]) == {name for name in ("auc", "gauc") if result[name] is None}
    assert all(isinstance(reason, str) and reason for reason in result["undefined"].values())


def test_logloss_is_stable_for_extreme_logits():
    with np.errstate(over="raise", invalid="raise"):
        for magnitude in (1000.0, np.finfo(np.float64).max):
            wrong = compute_metrics([0, 1], [magnitude, -magnitude], [1, 1])
            assert wrong["logloss"] == magnitude
            assert (wrong["auc"], wrong["gauc"]) == (0, 0)
        correct = compute_metrics([0, 1], [-1000.0, 1000.0], [1, 1])
        assert correct["logloss"] == 0
        ordered = compute_metrics([0, 1], [1000.0, 1001.0], [1, 1])
        assert (ordered["auc"], ordered["gauc"]) == (1, 1)


@pytest.mark.parametrize(("labels", "logits", "users"), [
    ([], [], []),
    ([0, 1], [1.0], [1, 1]),
    ([0, 1], [0.0, 1.0], [1]),
    ([[0], [1]], [0., 1.], [1, 1]),
    ([0, 1], [[0., 1.]], [1, 1]),
    ([0, 1], [0., 1.], [[1, 1]]),
    ([0, 0.5], [0., 1.], [1, 1]),
    ([0, np.nan], [0., 1.], [1, 1]),
    ([0, 1], [0., np.inf], [1, 1]),
    ([0, 1], [np.nan, 1.], [1, 1]),
    ([0, 1], [0., 1.], [np.nan, np.nan]),
])
def test_metrics_reject_invalid_rows(labels, logits, users):
    with pytest.raises(ValueError):
        compute_metrics(labels, logits, users)
