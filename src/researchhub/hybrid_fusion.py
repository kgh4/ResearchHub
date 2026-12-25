"""Content plus item-KNN hybrid ranking strategies."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy import sparse

from researchhub.recommenders import (
    ContentRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    _top_items,
)

FusionMethod = Literal["score_blending", "rrf"]


def _dense_item_scores(
    sparse_scores: sparse.spmatrix, n_items: int
) -> np.ndarray:
    """Convert one sparse row of item scores to a dense score vector."""
    row = sparse_scores.tocsr()
    scores = np.zeros(n_items, dtype=np.float32)
    scores[row.indices] = row.data
    return scores


def fuse_component_scores(
    content_scores: np.ndarray,
    collaborative_scores: np.ndarray,
    seen_items: Sequence[int],
    popularity: np.ndarray,
    content_weight: float,
    method: FusionMethod,
    rank_constant: int = 60,
    n_recommendations: int = 10,
) -> list[int]:
    """Blend normalized scores or reciprocal ranks and exclude known papers."""
    if not 0.0 <= content_weight <= 1.0:
        raise ValueError("content_weight must be between 0 and 1.")
    if content_scores.shape != collaborative_scores.shape:
        raise ValueError("Component score vectors must have matching shapes.")

    n_items = content_scores.size
    item_ids = np.arange(n_items)
    seen = np.asarray(tuple(seen_items), dtype=np.int64)
    seen = seen[(seen >= 0) & (seen < n_items)]
    eligible = np.ones(n_items, dtype=bool)
    eligible[seen] = False

    if method == "score_blending":
        blended = np.zeros(n_items, dtype=np.float32)
        if eligible.any():
            content_values = content_scores[eligible]
            collaborative_values = collaborative_scores[eligible]
            content_span = float(content_values.max() - content_values.min())
            collaborative_span = float(
                collaborative_values.max() - collaborative_values.min()
            )
            if content_span > 0:
                blended[eligible] += content_weight * (
                    (content_values - content_values.min()) / content_span
                )
            if collaborative_span > 0:
                blended[eligible] += (1.0 - content_weight) * (
                    (collaborative_values - collaborative_values.min())
                    / collaborative_span
                )
        return _top_items(
            blended, seen, popularity, n_recommendations
        )

    if method != "rrf":
        raise ValueError(f"Unsupported fusion method: {method}")

    content_order = np.lexsort(
        (item_ids, -popularity, -content_scores)
    )
    collaborative_order = np.lexsort(
        (item_ids, -popularity, -collaborative_scores)
    )
    content_ranks = np.empty(n_items, dtype=np.int32)
    collaborative_ranks = np.empty(n_items, dtype=np.int32)
    content_ranks[content_order] = np.arange(1, n_items + 1)
    collaborative_ranks[collaborative_order] = np.arange(1, n_items + 1)
    reciprocal_scores = (
        content_weight / (rank_constant + content_ranks)
        + (1.0 - content_weight)
        / (rank_constant + collaborative_ranks)
    )
    return _top_items(
        reciprocal_scores, seen, popularity, n_recommendations
    )


def recommendations_for_weights(
    content_scores: np.ndarray,
    collaborative_scores: np.ndarray,
    seen_items: Sequence[int],
    popularity: np.ndarray,
    content_weights: Sequence[float],
    n_recommendations: int = 10,
    rank_constant: int = 60,
) -> dict[str, list[list[int]]]:
    """Rank all weights together for both score blending and RRF."""
    if content_scores.shape != collaborative_scores.shape:
        raise ValueError("Component score vectors must have matching shapes.")
    if any(not 0.0 <= weight <= 1.0 for weight in content_weights):
        raise ValueError("Every content weight must be between 0 and 1.")

    n_items = content_scores.size
    item_ids = np.arange(n_items)
    seen = np.asarray(tuple(seen_items), dtype=np.int64)
    seen = seen[(seen >= 0) & (seen < n_items)]
    eligible = np.ones(n_items, dtype=bool)
    eligible[seen] = False

    content_values = content_scores[eligible].astype(np.float64)
    collaborative_values = collaborative_scores[eligible].astype(np.float64)
    content_span = float(content_values.max() - content_values.min())
    collaborative_span = float(
        collaborative_values.max() - collaborative_values.min()
    )
    normalized_content = np.zeros(n_items, dtype=np.float64)
    normalized_collaborative = np.zeros(n_items, dtype=np.float64)
    if content_span > 0:
        normalized_content[eligible] = (
            content_values - content_values.min()
        ) / content_span
    if collaborative_span > 0:
        normalized_collaborative[eligible] = (
            collaborative_values - collaborative_values.min()
        ) / collaborative_span

    weights = np.asarray(content_weights, dtype=np.float64)
    blended_scores = (
        weights[:, None] * normalized_content[None, :]
        + (1.0 - weights[:, None]) * normalized_collaborative[None, :]
    )

    content_order = np.lexsort(
        (item_ids, -popularity, -content_scores)
    )
    collaborative_order = np.lexsort(
        (item_ids, -popularity, -collaborative_scores)
    )
    content_ranks = np.empty(n_items, dtype=np.int32)
    collaborative_ranks = np.empty(n_items, dtype=np.int32)
    content_ranks[content_order] = np.arange(1, n_items + 1)
    collaborative_ranks[collaborative_order] = np.arange(1, n_items + 1)
    rrf_scores = (
        weights[:, None] / (rank_constant + content_ranks[None, :])
        + (1.0 - weights[:, None])
        / (rank_constant + collaborative_ranks[None, :])
    )

    combined_scores = np.concatenate([blended_scores, rrf_scores], axis=0)
    combined_scores[:, ~eligible] = -np.inf
    popularity_order = np.lexsort((item_ids, -popularity))
    popularity_rank = np.empty(n_items, dtype=np.int64)
    popularity_rank[popularity_order] = np.arange(n_items, 0, -1)
    tie_breaker = popularity_rank.astype(np.float64) * 1e-17
    combined_scores[:, eligible] += tie_breaker[eligible]

    count = min(n_recommendations, int(eligible.sum()))
    if count == 0:
        empty = [[] for _ in content_weights]
        return {"score_blending": empty, "rrf": empty}

    candidate_ids = np.argpartition(
        combined_scores, combined_scores.shape[1] - count, axis=1
    )[:, -count:]
    ranked_rows: list[list[int]] = []
    for row_index, candidate_row in enumerate(candidate_ids):
        row_scores = combined_scores[row_index, candidate_row]
        order = np.lexsort(
            (
                candidate_row,
                -popularity[candidate_row],
                -row_scores,
            )
        )
        ranked_rows.append(candidate_row[order].astype(int).tolist())

    weight_count = len(content_weights)
    return {
        "score_blending": ranked_rows[:weight_count],
        "rrf": ranked_rows[weight_count:],
    }


class ContentItemKNNHybrid:
    """Fuse no-tag TF-IDF and item-KNN by score blending or RRF."""

    def __init__(
        self,
        content: ContentRecommender,
        item_knn: ItemKNNRecommender,
        popularity: PopularityRecommender,
        content_weight: float,
        method: FusionMethod,
        rank_constant: int = 60,
    ) -> None:
        if not 0.0 <= content_weight <= 1.0:
            raise ValueError("content_weight must be between 0 and 1.")
        if method not in ("score_blending", "rrf"):
            raise ValueError(f"Unsupported fusion method: {method}")
        self.content = content
        self.item_knn = item_knn
        self.popularity = popularity
        self.content_weight = content_weight
        self.method = method
        self.rank_constant = rank_constant

    def rank(
        self, user_id: int, seen_items: Sequence[int], n_recommendations: int
    ) -> list[int]:
        """Return the fused ranking for one user."""
        content_scores = (
            self.content.profiles.getrow(user_id)
            @ self.content.item_features.T
        ).toarray().ravel()
        collaborative_scores = _dense_item_scores(
            self.item_knn.user_items.getrow(user_id)
            @ self.item_knn.similarities,
            self.item_knn.user_items.shape[1],
        )
        recommendations = recommendations_for_weights(
            content_scores,
            collaborative_scores,
            seen_items,
            self.popularity.popularity,
            [self.content_weight],
            n_recommendations,
            self.rank_constant,
        )
        return recommendations[self.method][0]

    def rank_many(
        self,
        histories: sparse.csr_matrix,
        user_ids: Sequence[int],
        n_recommendations: int,
        batch_size: int = 128,
    ) -> dict[int, list[int]]:
        """Score and rank a batch of users using sparse matrix products."""
        predictions: dict[int, list[int]] = {}
        for start in range(0, len(user_ids), batch_size):
            batch_users = user_ids[start : start + batch_size]
            user_indices = np.asarray(batch_users, dtype=np.int64)
            content_scores = (
                self.content.profiles[user_indices]
                @ self.content.item_features.T
            ).tocsr().toarray()
            collaborative_scores = (
                self.item_knn.user_items[user_indices]
                @ self.item_knn.similarities
            ).tocsr().toarray()
            for offset, user_id in enumerate(batch_users):
                fused_rankings = recommendations_for_weights(
                    content_scores[offset],
                    collaborative_scores[offset],
                    histories.getrow(int(user_id)).indices,
                    self.popularity.popularity,
                    [self.content_weight],
                    n_recommendations,
                    self.rank_constant,
                )
                predictions[int(user_id)] = fused_rankings[self.method][0]
        return predictions

    @property
    def state_bytes(self) -> int:
        """Return the measured component state size in bytes."""
        return int(
            self.content.state_bytes
            + self.item_knn.state_bytes
            + self.popularity.state_bytes
        )
