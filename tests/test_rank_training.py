from math import exp

import numpy as np
import pytest

from rag_engine.training.listwise import fit_listwise_linear
from rag_engine.training.rank_training import RankingQuery


def test_listwise_loss_masks_padding_and_skips_queries_without_relevance():
    queries = [
        RankingQuery("short", np.array([[1.0], [-1.0]]), np.array([1.0, 0.0])),
        RankingQuery(
            "long", np.array([[1.0], [-1.0], [-1.0]]), np.array([2.0, 0.0, -1.0])
        ),
        RankingQuery("missing", np.array([[100.0], [-100.0]]), np.array([0.0, 0.0])),
    ]
    penalty = 0.1
    weight = fit_listwise_linear(queries, l2=penalty).weights[0]

    # The gradient of the mean loss for the two real shortlists at the optimum.
    odds = exp(2 * weight)
    gradient = penalty * weight - 1 / (odds + 1) - 2 / (odds + 2)
    assert gradient == pytest.approx(0.0, abs=1e-6)
