"""Ranking and probability metrics for one seed at one evaluation point."""

import numpy as np


def _auc(positive, logits):
    """Count correctly ordered positive-negative pairs, giving ties half credit."""
    positive_scores = logits[positive]
    negative_scores = np.sort(logits[~positive])
    if not positive_scores.size or not negative_scores.size:
        return None
    below = np.searchsorted(negative_scores, positive_scores, side="left")
    below_or_equal = np.searchsorted(negative_scores, positive_scores, side="right")
    return float((below + below_or_equal).mean() / (2 * negative_scores.size))


def compute_metrics(labels, logits, user_ids):
    """Compute AUC, interaction-weighted GAUC and mean logloss using integer user IDs."""
    labels, logits, user_ids = np.asarray(labels), np.asarray(logits), np.asarray(user_ids)
    if (labels.ndim != 1 or not labels.size or
            labels.shape != logits.shape or labels.shape != user_ids.shape):
        raise ValueError("labels, logits and user_ids must be aligned nonempty vectors")
    if labels.dtype.kind not in "biuf" or not np.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must be binary")
    if not np.issubdtype(user_ids.dtype, np.integer):
        raise ValueError("user_ids must contain integer IDs")
    if logits.dtype.kind not in "iuf":
        raise ValueError("logits must be real numbers")
    logits = logits.astype(np.float64, copy=False)
    if not np.isfinite(logits).all():
        raise ValueError("logits must be finite")

    positive = labels == 1
    auc = _auc(positive, logits)
    order = np.argsort(user_ids)
    sorted_users = user_ids[order]
    boundaries = np.flatnonzero(sorted_users[1:] != sorted_users[:-1]) + 1
    groups = np.split(order, boundaries)
    weighted_auc = 0.0
    valid_users = valid_rows = 0
    for rows in groups:
        user_auc = _auc(positive[rows], logits[rows])
        if user_auc is not None:
            weighted_auc += user_auc * rows.size
            valid_rows += rows.size
            valid_users += 1
    gauc = weighted_auc / valid_rows if valid_rows else None

    losses = np.logaddexp(0.0, np.where(positive, -logits, logits))
    # Scaling bounds the sum even for confidently wrong logits near float64's limit.
    scale = max(1.0, losses.max())
    logloss = float((losses / scale).mean() * scale)
    undefined = {}
    if auc is None:
        undefined["auc"] = "only one label class in the evaluation rows"
    if gauc is None:
        undefined["gauc"] = "no user with both positive and negative labels"
    return {
        "auc": auc, "gauc": gauc, "logloss": logloss, "rows": labels.size,
        "valid_users": valid_users, "total_users": len(groups), "undefined": undefined,
    }
