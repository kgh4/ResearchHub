"""Focused tests for ranking exclusions and quality metric calculations."""

import numpy as np
import pytest
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from researchhub.evaluation import Ranker, quality_metrics
from researchhub.recommenders import (
    ALSRecommender,
    ContentRecommender,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    RandomRecommender,
)


@pytest.fixture
def recommenders() -> tuple[list[Ranker], sparse.csr_matrix]:
    """Build small fake rankers and fake interaction histories."""
    histories = sparse.csr_matrix(
        np.array(
            [
                [1, 1, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 0, 0, 1, 0],
            ],
            dtype=np.float32,
        )
    )
    item_features = normalize(
        sparse.csr_matrix(
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.8, 0.2, 0.0],
                    [0.7, 0.3, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.1, 0.0, 0.9],
                ],
                dtype=np.float32,
            )
        )
    )
    popularity = np.asarray(histories.sum(axis=0)).ravel()
    content = ContentRecommender(item_features, histories, popularity)
    with threadpool_limits(limits=1, user_api="blas"):
        als = ALSRecommender(
            histories, factors=2, regularization=0.1, iterations=2, seed=42
        )
    popular = PopularityRecommender(histories)
    models = [
        RandomRecommender(n_items=5, seed=42),
        popular,
        content,
        ItemKNNRecommender(histories, n_neighbors=2),
        als,
        HybridRecommender(content, als, popular, content_weight=0.5),
    ]
    return models, histories


def test_all_recommenders_exclude_known_items(
    recommenders: tuple[list[Ranker], sparse.csr_matrix],
) -> None:
    models, histories = recommenders

    for model in models:
        for user_id in range(histories.shape[0]):
            seen = histories.getrow(user_id).indices
            ranked = model.rank(user_id, seen, n_recommendations=3)

            assert len(ranked) == 3
            assert not set(ranked).intersection(seen)
            assert len(set(ranked)) == len(ranked)


def test_random_recommender_is_repeatable_for_a_fixed_user() -> None:
    model = RandomRecommender(n_items=8, seed=42)

    first = model.rank(3, [0, 1], n_recommendations=4)
    second = model.rank(3, [0, 1], n_recommendations=4)

    assert first == second


def test_batched_content_ranking_matches_single_user_ranking(
    recommenders: tuple[list[Ranker], sparse.csr_matrix],
) -> None:
    models, histories = recommenders
    content = models[2]
    assert isinstance(content, ContentRecommender)
    users = [0, 1, 2]

    batched = content.rank_many(histories, users, n_recommendations=3)

    for user_id in users:
        assert batched[user_id] == content.rank(
            user_id,
            histories.getrow(user_id).indices,
            n_recommendations=3,
        )


def test_batched_hybrid_ranking_excludes_known_items(
    recommenders: tuple[list[Ranker], sparse.csr_matrix],
) -> None:
    models, histories = recommenders
    hybrid = models[5]
    assert isinstance(hybrid, HybridRecommender)
    users = [0, 1, 2]

    batched = hybrid.rank_many(histories, users, n_recommendations=3)

    for user_id in users:
        assert len(batched[user_id]) == 3
        assert not set(batched[user_id]).intersection(
            histories.getrow(user_id).indices
        )


def test_quality_metrics_calculate_binary_ranking_metrics() -> None:
    metrics = quality_metrics(
        recommendations={7: [5, 2]},
        relevant_by_user={7: {2, 3}},
        k=2,
    )
    ideal_dcg = 1.0 + 1.0 / np.log2(3.0)

    assert metrics["precision_at_10"] == pytest.approx(0.5)
    assert metrics["recall_at_10"] == pytest.approx(0.5)
    assert metrics["ndcg_at_10"] == pytest.approx(
        (1.0 / np.log2(3.0)) / ideal_dcg
    )
    assert metrics["map_at_10"] == pytest.approx(0.25)
    assert metrics["mrr"] == pytest.approx(0.5)
