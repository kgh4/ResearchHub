"""Focused tests for score-blended and RRF content/item-KNN hybrids."""

import numpy as np
import pytest
from scipy import sparse
from sklearn.preprocessing import normalize

from researchhub.hybrid_fusion import (
    ContentItemKNNHybrid,
    recommendations_for_weights,
)
from researchhub.recommenders import (
    ContentRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
)


@pytest.fixture
def hybrid_components() -> tuple[
    ContentRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    sparse.csr_matrix,
]:
    """Construct fake papers and fake interaction histories."""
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
    features = normalize(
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
    return (
        ContentRecommender(features, histories, popularity),
        ItemKNNRecommender(histories, n_neighbors=2),
        PopularityRecommender(histories),
        histories,
    )


@pytest.mark.parametrize("method", ["score_blending", "rrf"])
def test_weight_grid_returns_unique_unseen_recommendations(
    hybrid_components: tuple[
        ContentRecommender,
        ItemKNNRecommender,
        PopularityRecommender,
        sparse.csr_matrix,
    ],
    method: str,
) -> None:
    content, item_knn, popular, histories = hybrid_components
    user_id = 0
    content_scores = (
        content.profiles.getrow(user_id) @ content.item_features.T
    ).toarray().ravel()
    item_knn_scores = (
        item_knn.user_items.getrow(user_id) @ item_knn.similarities
    ).toarray().ravel()
    weights = [0.0, 0.5, 1.0]

    recommendations = recommendations_for_weights(
        content_scores,
        item_knn_scores,
        histories.getrow(user_id).indices,
        popular.popularity,
        weights,
        n_recommendations=3,
    )[method]

    assert len(recommendations) == len(weights)
    for ranked in recommendations:
        assert len(ranked) == 3
        assert len(set(ranked)) == 3
        assert not set(ranked).intersection(histories.getrow(user_id).indices)


@pytest.mark.parametrize("method", ["score_blending", "rrf"])
def test_hybrid_single_and_batch_rankings_match(
    hybrid_components: tuple[
        ContentRecommender,
        ItemKNNRecommender,
        PopularityRecommender,
        sparse.csr_matrix,
    ],
    method: str,
) -> None:
    content, item_knn, popular, histories = hybrid_components
    model = ContentItemKNNHybrid(
        content, item_knn, popular, content_weight=0.4, method=method
    )
    users = [0, 1, 2]

    batched = model.rank_many(histories, users, n_recommendations=3)

    for user_id in users:
        ranked = model.rank(
            user_id,
            histories.getrow(user_id).indices,
            n_recommendations=3,
        )
        assert batched[user_id] == ranked
        assert not set(ranked).intersection(histories.getrow(user_id).indices)


def test_weight_outside_unit_interval_is_rejected() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        recommendations_for_weights(
            np.zeros(3),
            np.zeros(3),
            [],
            np.zeros(3),
            [-0.1, 1.0],
        )
