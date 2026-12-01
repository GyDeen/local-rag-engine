"""Train and evaluate rankers on query-grouped candidate features."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RankingQuery:
    """One query's candidate features and binary or graded relevance labels."""

    query_id: str
    features: NDArray[np.float64]
    relevance: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or self.relevance.shape != (len(self.features),):
            raise ValueError(f"{self.query_id}: expected one label per candidate row")
        if not np.isfinite(self.features).all() or not np.isfinite(self.relevance).all():
            raise ValueError(f"{self.query_id}: features and relevance must be finite")
        if (self.relevance < 0).any():
            raise ValueError(f"{self.query_id}: relevance must be nonnegative")


class LinearClassifier(Protocol):
    """Binary classifier that exposes one coefficient per input feature."""

    coef_: NDArray[np.float64]

    def fit(
        self, features: NDArray[np.float64], labels: NDArray[np.int_]
    ) -> object: ...


@dataclass(frozen=True)
class LinearRanker:
    weights: NDArray[np.float64]

    def __call__(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return features @ self.weights


type CandidateScorer = Callable[[NDArray[np.float64]], NDArray[np.float64]]
type RankingMetric = Callable[[RankingQuery, NDArray[np.intp]], float]
type MetricResults = dict[str, list[float]]
type Split = tuple[Sequence[int] | NDArray[np.intp], Sequence[int] | NDArray[np.intp]]


def fit_pairwise_linear(
    queries: Sequence[RankingQuery],
    *,
    classifier_factory: Callable[[], LinearClassifier],
) -> LinearRanker:
    """Fit a linear model on differences between unequally relevant candidates.

    The factory supplies a fresh binary linear classifier and controls its loss
    and regularization. Queries without a preference pair do not affect the fit.
    """
    differences = []
    for query in queries:
        better, worse = np.nonzero(query.relevance[:, None] > query.relevance)
        if better.size:
            differences.append(query.features[better] - query.features[worse])
    if not differences:
        raise ValueError("Training requires at least one pair of unequal relevance.")

    positive = np.concatenate(differences)
    features = np.concatenate((positive, -positive))
    labels = np.repeat([1, 0], len(positive))
    classifier = classifier_factory()
    classifier.fit(features, labels)
    weights = np.asarray(classifier.coef_, dtype=float)
    if weights.shape != (1, features.shape[1]) or not np.isfinite(weights).all():
        raise ValueError("Expected one finite coefficient per feature.")
    return LinearRanker(weights[0])


def top_one_hit(query: RankingQuery, order: NDArray[np.intp]) -> float:
    """Return one if the first candidate is relevant."""
    return float(order.size > 0 and query.relevance[order[0]] > 0)


def reciprocal_rank(query: RankingQuery, order: NDArray[np.intp]) -> float:
    """Return the reciprocal rank of the first relevant candidate."""
    hits = np.flatnonzero(query.relevance[order] > 0)
    return 1.0 / (int(hits[0]) + 1) if hits.size else 0.0


def evaluate_ranker(
    queries: Iterable[RankingQuery],
    score: CandidateScorer,
    metrics: Mapping[str, RankingMetric],
) -> MetricResults:
    """Return per-query metrics. Break score ties by input candidate order."""
    results: MetricResults = {name: [] for name in metrics}
    for query in queries:
        if len(query.features):
            scores = np.asarray(score(query.features), dtype=float)
            if scores.shape != query.relevance.shape or not np.isfinite(scores).all():
                raise ValueError(
                    f"{query.query_id}: expected one finite score per candidate"
                )
            order = np.argsort(-scores, kind="stable")
        else:
            order = np.empty(0, dtype=np.intp)
        for name, metric in metrics.items():
            results[name].append(metric(query, order))
    return results


def cross_validate_ranker[Ranker: CandidateScorer](
    queries: Sequence[RankingQuery],
    fit: Callable[[Sequence[RankingQuery]], Ranker],
    splits: Iterable[Split],
    metrics: Mapping[str, RankingMetric],
) -> Iterator[tuple[Ranker, MetricResults]]:
    """Fit a fresh ranker for each caller-supplied split and score its test queries."""
    for train, test in splits:
        if not len(train) or not len(test) or set(train).intersection(test):
            raise ValueError("Train and test indices must be nonempty and disjoint.")
        if any(index < 0 or index >= len(queries) for index in (*train, *test)):
            raise ValueError("Split indices must refer to existing queries.")
        ranker = fit([queries[index] for index in train])
        held_out = (queries[index] for index in test)
        yield ranker, evaluate_ranker(held_out, ranker, metrics)
