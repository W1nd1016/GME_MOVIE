"""One-step adaptation and query scoring on MovieLens movie tasks."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from coldstart.data.meta_tasks import MovieTask
from coldstart.data.visible_hist import positive_users
from coldstart.models.base_dnn import BaseDNN
from coldstart.models.generators.attribute import MetaGenerator


@dataclass(frozen=True)
class TaskScores:
    initial: torch.Tensor
    adapted: torch.Tensor
    calibrated: torch.Tensor
    history_means: torch.Tensor
    support_logits: torch.Tensor
    query_logits: torch.Tensor


def score_interactions(backbone, features, movie_vectors):
    """Score [movie, row, feature] interactions with one external vector per movie."""
    movies, rows = features.shape[:2]
    vectors = movie_vectors[:, None, :].expand(-1, rows, -1)
    logits = backbone(features.flatten(0, 1), movie_embedding=vectors.flatten(0, 1))
    return logits.reshape(movies, rows)


def adapt_one_step(backbone, initial, features, labels, inner_lr, *, training):
    """Use one mean BCE per movie. Only meta-training needs the gradient graph."""
    with torch.enable_grad():
        vector = initial if training else initial.detach().requires_grad_()
        logits = score_interactions(backbone, features, vector)
        losses = F.binary_cross_entropy_with_logits(logits, labels.to(logits), reduction="none")
        per_movie = losses.mean(dim=1)
        gradient, = torch.autograd.grad(per_movie.sum(), vector, create_graph=training)
    with torch.set_grad_enabled(training):
        adapted = vector - inner_lr * gradient
    return adapted, logits if training else logits.detach()


def positive_user_mean(embedding, features, labels):
    """Mean of one movie's observed positive-user vectors, or zero for empty history."""
    users = positive_users(features, labels)
    return embedding(users).sum(dim=0) / max(1, users.numel())


def _prepare_query(backbone, generator, tasks):
    if not tasks:
        raise ValueError("meta scoring needs at least one movie")
    if any(param.requires_grad for param in backbone.parameters()):
        raise ValueError("meta scoring requires a frozen backbone")
    attributes = torch.stack([task.attributes for task in tasks])
    query_features = torch.stack([task.query_features for task in tasks])
    return generator.initial(attributes, backbone.embedding), query_features


def _score_after_support(backbone, generator, tasks, initial, query_features, inner_lr, *, training):
    support_features = torch.stack([task.support_features for task in tasks])
    support_labels = torch.stack([task.support_labels for task in tasks])
    adapted, support_logits = adapt_one_step(
        backbone, initial, support_features, support_labels, inner_lr, training=training
    )
    history_means = torch.stack([
        positive_user_mean(backbone.embedding, task.support_features, task.support_labels)
        for task in tasks
    ])
    calibrated = generator.calibrate(adapted, history_means)
    query_logits = score_interactions(backbone, query_features, calibrated)
    if not training:
        initial = initial.detach()
    return TaskScores(initial, adapted, calibrated, history_means, support_logits, query_logits)


def score_tasks(backbone: BaseDNN, generator: MetaGenerator, tasks: Sequence[MovieTask],
                inner_lr: float, *, training: bool) -> TaskScores:
    """Build movie vectors using A, then predict B without accessing its labels."""
    with torch.set_grad_enabled(training):
        initial, query_features = _prepare_query(backbone, generator, tasks)
        return _score_after_support(backbone, generator, tasks, initial, query_features,
                                    inner_lr, training=training)


@torch.no_grad()
def score_validation_queries(backbone: BaseDNN, generator: MetaGenerator, tasks: Sequence[MovieTask],
                             inner_lr: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict the same B rows before A opens and after support adaptation and calibration."""
    initial, query_features = _prepare_query(backbone, generator, tasks)
    cold_logits = score_interactions(backbone, query_features, initial)
    after_support = _score_after_support(backbone, generator, tasks, initial, query_features,
                                         inner_lr, training=False)
    return cold_logits, after_support.query_logits


def query_loss(scores: TaskScores, tasks: Sequence[MovieTask]) -> torch.Tensor:
    """Mean per-movie query BCE, computed after all B logits are available."""
    labels = torch.stack([task.query_labels for task in tasks]).to(scores.query_logits)
    return F.binary_cross_entropy_with_logits(scores.query_logits, labels)
