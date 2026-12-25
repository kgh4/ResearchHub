"""Recommender implementations used by the Phase 2 experiment."""

from collections.abc import Sequence

import numpy as np
from implicit.als import AlternatingLeastSquares
from scipy import sparse
from sklearn.preprocessing import normalize


def sparse_storage_bytes(matrix: sparse.spmatrix) -> int:
    """Return bytes held by a SciPy sparse matrix's core arrays."""
    csr = matrix.tocsr()
    return int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)


def _top_items(
    scores: np.ndarray,
    seen_items: Sequence[int],
    popularity: np.ndarray,
    n_recommendations: int,
) -> list[int]:
    """Return a deterministic top-N ranking, excluding previously seen items."""
    if n_recommendations <= 0:
        return []

    eligible = np.ones(scores.size, dtype=bool)
    seen = np.asarray(tuple(seen_items), dtype=np.int64)
    seen = seen[(seen >= 0) & (seen < scores.size)]
    eligible[seen] = False
    available = np.flatnonzero(eligible)
    count = min(n_recommendations, available.size)
    if count == 0:
        return []

    available_scores = scores[available]
    threshold = np.partition(available_scores, available.size - count)[
        available.size - count
    ]
    above = available[available_scores > threshold]
    ties = available[available_scores == threshold]
    needed_from_ties = count - above.size

    if ties.size > needed_from_ties:
        tie_popularity = popularity[ties]
        popularity_threshold = np.partition(
            tie_popularity, tie_popularity.size - needed_from_ties
        )[tie_popularity.size - needed_from_ties]
        more_popular = ties[tie_popularity > popularity_threshold]
        equal_popularity = ties[tie_popularity == popularity_threshold]
        needed_from_equal = needed_from_ties - more_popular.size
        ties = np.concatenate(
            [more_popular, np.sort(equal_popularity)[:needed_from_equal]]
        )

    selected = np.concatenate([above, ties])
    order = np.lexsort(
        (selected, -popularity[selected], -scores[selected])
    )
    return selected[order].astype(int).tolist()


class RandomRecommender:
    """Generate a deterministic random ranking for each user."""

    def __init__(self, n_items: int, seed: int = 42) -> None:
        self.n_items = n_items
        self.seed = seed

    def rank(
        self, user_id: int, seen_items: Sequence[int], n_recommendations: int
    ) -> list[int]:
        """Return a user-specific random ranking excluding seen items."""
        rng = np.random.default_rng(self.seed + int(user_id))
        seen = set(int(item) for item in seen_items)
        ranked = rng.permutation(self.n_items)
        results = [int(item) for item in ranked if int(item) not in seen]
        return results[:n_recommendations]

    @property
    def state_bytes(self) -> int:
        """Return the size of stored model state in bytes."""
        return 0


class PopularityRecommender:
    """Rank papers by interaction frequency, with deterministic tie breaking."""

    def __init__(self, user_items: sparse.csr_matrix) -> None:
        self.user_items = user_items.tocsr().astype(np.float32)
        self.popularity = np.asarray(self.user_items.sum(axis=0)).ravel()
        item_ids = np.arange(self.popularity.size)
        self.order = np.lexsort((item_ids, -self.popularity))

    def rank(
        self, user_id: int, seen_items: Sequence[int], n_recommendations: int
    ) -> list[int]:
        """Return the most popular unseen items."""
        del user_id
        seen = set(int(item) for item in seen_items)
        ranked = [int(item) for item in self.order if int(item) not in seen]
        return ranked[:n_recommendations]

    @property
    def state_bytes(self) -> int:
        """Return the size of stored model state in bytes."""
        return int(
            sparse_storage_bytes(self.user_items)
            + self.popularity.nbytes
            + self.order.nbytes
        )


class ContentRecommender:
    """Score papers by TF-IDF similarity to a user's known-paper profile."""

    def __init__(
        self,
        item_features: sparse.csr_matrix,
        user_items: sparse.csr_matrix,
        popularity: np.ndarray,
        vectorizer_bytes: int = 0,
    ) -> None:
        self.item_features = item_features.tocsr()
        self.user_items = user_items.tocsr().astype(np.float32)
        self.popularity = popularity
        self.profiles = normalize(
            (self.user_items @ self.item_features).tocsr(), norm="l2"
        )
        self.vectorizer_bytes = vectorizer_bytes

    def rank(
        self, user_id: int, seen_items: Sequence[int], n_recommendations: int
    ) -> list[int]:
        """Return papers most similar to the user's aggregate TF-IDF profile."""
        scores = (
            self.profiles.getrow(user_id) @ self.item_features.T
        ).toarray().ravel()
        return _top_items(
            scores, seen_items, self.popularity, n_recommendations
        )

    def rank_many(
        self,
        histories: sparse.csr_matrix,
        user_ids: Sequence[int],
        n_recommendations: int,
        batch_size: int = 128,
    ) -> dict[int, list[int]]:
        """Rank a batch of user profiles with sparse matrix multiplication."""
        predictions: dict[int, list[int]] = {}
        for start in range(0, len(user_ids), batch_size):
            batch_users = user_ids[start : start + batch_size]
            profile_batch = self.profiles[np.asarray(batch_users, dtype=np.int64)]
            score_batch = (profile_batch @ self.item_features.T).tocsr().toarray()
            for offset, user_id in enumerate(batch_users):
                predictions[int(user_id)] = _top_items(
                    score_batch[offset],
                    histories.getrow(int(user_id)).indices,
                    self.popularity,
                    n_recommendations,
                )
        return predictions

    @property
    def state_bytes(self) -> int:
        """Return the size of stored model state in bytes."""
        return int(
            sparse_storage_bytes(self.item_features)
            + sparse_storage_bytes(self.user_items)
            + sparse_storage_bytes(self.profiles)
            + self.vectorizer_bytes
        )


class ItemKNNRecommender:
    """Score papers from their cosine similarity to a user's known papers."""

    def __init__(
        self, user_items: sparse.csr_matrix, n_neighbors: int = 50
    ) -> None:
        self.user_items = user_items.tocsr().astype(np.float32)
        self.popularity = np.asarray(self.user_items.sum(axis=0)).ravel()
        item_users = self.user_items.T.tocsr()
        cooccurrence = (item_users @ item_users.T).tocsr()
        item_counts = np.asarray(item_users.sum(axis=1)).ravel()
        cooccurrence.setdiag(0)
        cooccurrence.eliminate_zeros()

        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for item_id in range(cooccurrence.shape[0]):
            start, end = cooccurrence.indptr[item_id : item_id + 2]
            neighbors = cooccurrence.indices[start:end]
            shared_users = cooccurrence.data[start:end]
            if neighbors.size == 0:
                continue
            similarities = shared_users / np.sqrt(
                item_counts[item_id] * item_counts[neighbors]
            )
            if neighbors.size > n_neighbors:
                selected = np.argpartition(
                    similarities, similarities.size - n_neighbors
                )[similarities.size - n_neighbors :]
                neighbors = neighbors[selected]
                similarities = similarities[selected]
            ordering = np.lexsort((neighbors, -similarities))
            rows.extend([item_id] * ordering.size)
            columns.extend(neighbors[ordering].tolist())
            values.extend(similarities[ordering].tolist())

        self.similarities = sparse.csr_matrix(
            (values, (rows, columns)),
            shape=(self.user_items.shape[1], self.user_items.shape[1]),
            dtype=np.float32,
        )

    def rank(
        self, user_id: int, seen_items: Sequence[int], n_recommendations: int
    ) -> list[int]:
        """Return papers supported by the user's item-neighborhood history."""
        sparse_scores = self.user_items.getrow(user_id) @ self.similarities
        scores = np.zeros(self.user_items.shape[1], dtype=np.float32)
        sparse_scores = sparse_scores.tocsr()
        scores[sparse_scores.indices] = sparse_scores.data
        return _top_items(
            scores, seen_items, self.popularity, n_recommendations
        )

    @property
    def state_bytes(self) -> int:
        """Return the size of stored model state in bytes."""
        return int(
            sparse_storage_bytes(self.user_items)
            + sparse_storage_bytes(self.similarities)
            + self.popularity.nbytes
        )


class ALSRecommender:
    """Implicit-feedback ALS model with a popularity fallback for short lists."""

    def __init__(
        self,
        user_items: sparse.csr_matrix,
        factors: int = 64,
        regularization: float = 0.05,
        iterations: int = 20,
        seed: int = 42,
    ) -> None:
        self.user_items = user_items.tocsr().astype(np.float32)
        self.popularity = np.asarray(self.user_items.sum(axis=0)).ravel()
        item_ids = np.arange(self.popularity.size)
        self.popularity_order = np.lexsort((item_ids, -self.popularity))
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            num_threads=1,
            random_state=seed,
        )
        self.model.fit(self.user_items, show_progress=False)

    def rank(
        self, user_id: int, seen_items: Sequence[int], n_recommendations: int
    ) -> list[int]:
        """Return ALS-ranked unseen items, filling short lists by popularity."""
        seen = set(int(item) for item in seen_items)
        item_ids, _ = self.model.recommend(
            user_id,
            self.user_items.getrow(user_id),
            N=min(n_recommendations, self.user_items.shape[1]),
            filter_already_liked_items=True,
        )
        results = [
            int(item)
            for item in item_ids
            if int(item) not in seen
        ][:n_recommendations]
        if len(results) < n_recommendations:
            excluded = seen.union(results)
            for item in self.popularity_order:
                item_id = int(item)
                if item_id not in excluded:
                    results.append(item_id)
                    excluded.add(item_id)
                    if len(results) == n_recommendations:
                        break
        return results

    @property
    def state_bytes(self) -> int:
        """Return the size of stored model state in bytes."""
        factors = self.model.user_factors.nbytes + self.model.item_factors.nbytes
        return int(
            sparse_storage_bytes(self.user_items)
            + factors
            + self.popularity.nbytes
            + self.popularity_order.nbytes
        )


class HybridRecommender:
    """Fuse content and collaborative rankings using weighted reciprocal rank."""

    def __init__(
        self,
        content: ContentRecommender,
        collaborative: ALSRecommender,
        popularity: PopularityRecommender,
        content_weight: float,
    ) -> None:
        if not 0 <= content_weight <= 1:
            raise ValueError("content_weight must be between 0 and 1.")
        self.content = content
        self.collaborative = collaborative
        self.popularity = popularity
        self.content_weight = content_weight

    def rank(
        self, user_id: int, seen_items: Sequence[int], n_recommendations: int
    ) -> list[int]:
        """Return a fused ranking, excluding known papers from both sources."""
        candidate_count = max(100, n_recommendations)
        content_rank = self.content.rank(
            user_id, seen_items, candidate_count
        )
        collaborative_rank = self.collaborative.rank(
            user_id, seen_items, candidate_count
        )
        return self._fuse_rankings(
            user_id,
            seen_items,
            content_rank,
            collaborative_rank,
            n_recommendations,
        )

    def rank_many(
        self,
        histories: sparse.csr_matrix,
        user_ids: Sequence[int],
        n_recommendations: int,
    ) -> dict[int, list[int]]:
        """Batch content scoring and fuse each user's result with ALS."""
        candidate_count = max(100, n_recommendations)
        content_rankings = self.content.rank_many(
            histories, user_ids, candidate_count
        )
        return {
            int(user_id): self._fuse_rankings(
                int(user_id),
                histories.getrow(int(user_id)).indices,
                content_rankings[int(user_id)],
                self.collaborative.rank(
                    int(user_id),
                    histories.getrow(int(user_id)).indices,
                    candidate_count,
                ),
                n_recommendations,
            )
            for user_id in user_ids
        }

    def _fuse_rankings(
        self,
        user_id: int,
        seen_items: Sequence[int],
        content_rank: Sequence[int],
        collaborative_rank: Sequence[int],
        n_recommendations: int,
    ) -> list[int]:
        """Fuse two pre-ranked candidate lists and fill any shortfall."""
        fused: dict[int, float] = {}
        for rank, item_id in enumerate(content_rank, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + (
                self.content_weight / (60 + rank)
            )
        for rank, item_id in enumerate(collaborative_rank, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + (
                (1 - self.content_weight) / (60 + rank)
            )
        seen = set(int(item) for item in seen_items)
        ordered = sorted(
            fused,
            key=lambda item: (-fused[item], -self.popularity.popularity[item], item),
        )
        results = [item for item in ordered if item not in seen][
            :n_recommendations
        ]
        if len(results) < n_recommendations:
            results.extend(
                self.popularity.rank(
                    user_id,
                    seen.union(results),
                    n_recommendations - len(results),
                )
            )
        return results

    @property
    def state_bytes(self) -> int:
        """Return the component model state size in bytes."""
        return int(
            self.content.state_bytes
            + self.collaborative.state_bytes
            + self.popularity.state_bytes
        )
