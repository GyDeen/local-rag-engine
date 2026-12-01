"""Train linear rankers using query-level softmax loss."""

from collections.abc import Sequence
from math import isfinite

import numpy as np
import torch
from torch import nn

from .rank_training import LinearRanker, RankingQuery


def fit_listwise_linear(
    queries: Sequence[RankingQuery],
    *,
    l2: float,
    max_iter: int = 60,
) -> LinearRanker:
    """Fit one linear scorer with equal weight per informative query.

    Positive relevance grades define the target distribution. A query with no
    positive label contributes no loss. Candidates with nonpositive relevance
    still compete in the denominator for a query with a positive label.
    """
    if l2 < 0 or not isfinite(l2) or max_iter < 1:
        raise ValueError("Expected finite nonnegative l2 and positive max_iter.")

    informative = [query for query in queries if (query.relevance > 0).any()]
    if not informative:
        raise ValueError("Listwise training requires at least one relevant candidate.")

    feature_count = informative[0].features.shape[1]
    candidate_count = max(len(query.features) for query in informative)
    features = np.zeros((len(informative), candidate_count, feature_count))
    targets = np.zeros(features.shape[:2])
    mask = np.zeros(features.shape[:2], dtype=bool)
    for row, query in enumerate(informative):
        count = len(query.features)
        if query.features.shape[1] != feature_count:
            raise ValueError("Candidate feature counts must match across queries.")
        features[row, :count] = query.features
        positive = np.maximum(query.relevance, 0)
        targets[row, :count] = positive / positive.sum()
        mask[row, :count] = True

    x = torch.from_numpy(features)
    target = torch.from_numpy(targets)
    valid = torch.from_numpy(mask)
    model = nn.Linear(feature_count, 1, bias=False, dtype=torch.float64)
    nn.init.zeros_(model.weight)
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        max_iter=max_iter,
        tolerance_grad=1e-8,
        tolerance_change=1e-11,
        line_search_fn="strong_wolfe",
    )

    def objective() -> torch.Tensor:
        optimizer.zero_grad()
        scores = model(x).squeeze(-1)
        log_normalizer = scores.masked_fill(~valid, -torch.inf).logsumexp(dim=1)
        expected_score = (scores * target).sum(dim=1)
        loss = (log_normalizer - expected_score).mean()
        loss = loss + 0.5 * l2 * model.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    weights = model.weight.detach().numpy()[0].copy()
    return LinearRanker(weights)
