"""Replay the three open feedback batches against one fixed set of scoring rows."""

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from coldstart.data.movielens import MovieLensDataset, load_items
from coldstart.data.schema import MOVIE_INDEX, USER_INDEX, Purpose, Split
from coldstart.train.meta import adapt_one_step, positive_user_mean


RANDOM_INIT_STD = 0.01


@dataclass(frozen=True)
class ReplayPoint:
    """Movie tensors follow sorted test IDs. Logits follow the original final rows."""

    count: int
    adapted: torch.Tensor
    history_means: torch.Tensor
    scoring_vectors: torch.Tensor
    logits: torch.Tensor


def _attributes_for_movies(data_root, movies):
    items = load_items(data_root)
    rows = {int(movie): i for i, movie in enumerate(items["movie_id"])}
    try:
        indices = [rows[movie] for movie in movies.tolist()]
    except KeyError as error:
        raise ValueError(f"missing test movie in item table: {error}") from error
    attributes = np.column_stack((items["year"][indices], items["title"][indices],
                                  items["genres"][indices]))
    return torch.as_tensor(attributes, dtype=torch.long)


def random_movie_vectors(embedding, movie_count, seed):
    """Draw one independent CPU vector per movie in the caller's sorted ID order."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("random initialization requires a 32-bit seed")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    shape = (movie_count, embedding.embedding_dim)
    return torch.randn(shape, dtype=embedding.weight.dtype, device="cpu", generator=rng) * RANDOM_INIT_STD


@torch.no_grad()
def _initial_vectors(embedding, generator, movies, data_root, random_seed):
    if generator is None:
        return random_movie_vectors(embedding, len(movies), random_seed)
    if random_seed is not None or generator.method != "attribute":
        raise ValueError("attribute initialization requires an attribute generator and no random seed")
    if any(p.requires_grad for p in generator.parameters()):
        raise ValueError("replay requires a frozen generator")
    return generator.initial(_attributes_for_movies(data_root, movies), embedding)


def _read_round(arrivals_root, split, movies, per_movie):
    dataset = MovieLensDataset(arrivals_root, split, Purpose.WARM_UPDATE)
    if len(dataset) != len(movies) * per_movie:
        raise ValueError(f"{split.value}: expected {per_movie} interactions per test movie")
    # Group by movie and keep the source order within each movie.
    order = dataset.features[:, MOVIE_INDEX].argsort(stable=True)
    features = dataset.features[order].reshape(len(movies), per_movie, -1)
    if not torch.equal(features[:, :, MOVIE_INDEX], movies[:, None].expand(-1, per_movie)):
        raise ValueError(f"{split.value}: unexpected movie coverage or per-movie row count")
    return features, dataset.labels[order].reshape(len(movies), per_movie)


@torch.no_grad()
def _score_final(backbone, features, movie_indices, vectors, batch_size):
    scores = []
    for start in range(0, len(features), batch_size):
        batch = slice(start, start + batch_size)
        scores.append(backbone(features[batch], movie_embedding=vectors[movie_indices[batch]]))
    return torch.cat(scores)


def replay(backbone, generator, test_movies, data_root, arrivals_root, inner_lr, *,
           batch_size=512, random_seed=None) -> Iterator[ReplayPoint]:
    """Use a frozen attribute generator, or pass None and a seed for random movie IDs."""
    if any(p.requires_grad for p in backbone.parameters()):
        raise ValueError("replay requires a frozen backbone")
    if type(batch_size) is not int or batch_size <= 0 or not math.isfinite(inner_lr) or inner_lr <= 0:
        raise ValueError("batch_size and inner_lr must be positive")
    ids = np.asarray(test_movies)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not ids.size
            or np.unique(ids).size != ids.size):
        raise ValueError("expected a nonempty list of distinct test movie IDs")
    movies = torch.as_tensor(np.sort(ids), dtype=torch.long)
    adapted = _initial_vectors(backbone.embedding, generator, movies, data_root, random_seed)
    final = MovieLensDataset(data_root, Split.FINAL_EVAL, Purpose.SCORE).features
    final_movies, movie_indices = final[:, MOVIE_INDEX].unique(sorted=True, return_inverse=True)
    if not torch.equal(final_movies, movies):
        raise ValueError("final scoring rows must cover the test movies in the holdout")
    logits = _score_final(backbone, final, movie_indices, adapted, batch_size)
    yield ReplayPoint(0, adapted, torch.zeros_like(adapted), adapted, logits)

    open_features, open_labels = [], []
    for split, per_movie in ((Split.WARM_1, 20), (Split.WARM_2, 10), (Split.WARM_3, 10)):
        features, labels = _read_round(arrivals_root, split, movies, per_movie)
        open_features.append(features)
        open_labels.append(labels)
        cumulative = torch.cat(open_features, dim=1)
        cumulative_labels = torch.cat(open_labels, dim=1)
        users = cumulative[:, :, USER_INDEX].sort(dim=1).values
        if (users[:, 1:] == users[:, :-1]).any():
            raise ValueError(f"{split.value}: duplicate feedback from a user for one movie")

        adapted, _ = adapt_one_step(backbone, adapted, features, labels, inner_lr, training=False)
        with torch.no_grad():
            history_means = torch.stack([
                positive_user_mean(backbone.embedding, rows, feedback)
                for rows, feedback in zip(cumulative, cumulative_labels)
            ])
            scoring_vectors = adapted if generator is None else generator.calibrate(adapted, history_means)
        logits = _score_final(backbone, final, movie_indices, scoring_vectors, batch_size)
        yield ReplayPoint(cumulative.shape[1], adapted, history_means, scoring_vectors, logits)
