"""Validation tuning and one-time test evaluation for TF-IDF plus item-KNN."""

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from researchhub.data import ResearchData
from researchhub.evaluation import (
    K,
    SEED,
    _intra_list_diversity,
    build_interaction_matrix,
    fit_tfidf,
    interaction_targets,
    quality_metrics,
)
from researchhub.hybrid_fusion import (
    ContentItemKNNHybrid,
    FusionMethod,
    _dense_item_scores,
    recommendations_for_weights,
)
from researchhub.recommenders import (
    ContentRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
)

CONTENT_WEIGHTS = tuple(round(index / 10, 1) for index in range(11))
FUSION_METHODS: tuple[FusionMethod, ...] = ("score_blending", "rrf")
RANK_CONSTANT = 60


@dataclass(frozen=True)
class TunedItemKNNHybrid:
    """Validation results and reusable no-tag content features."""

    candidates: list[dict[str, Any]]
    selected: dict[str, Any]
    item_features: sparse.csr_matrix
    vectorizer_bytes: int


@dataclass(frozen=True)
class FinalItemKNNHybrid:
    """Selected hybrid fitted on train plus validation."""

    model: ContentItemKNNHybrid
    histories: sparse.csr_matrix
    popularity: np.ndarray
    fit_seconds: float
    validation_history_latency: dict[str, float | int | str]


def _component_score_batch(
    content: ContentRecommender,
    item_knn: ItemKNNRecommender,
    user_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute full-catalog scores for a batch of users."""
    user_indices = np.asarray(user_ids, dtype=np.int64)
    content_scores = (
        content.profiles[user_indices] @ content.item_features.T
    ).tocsr().toarray()
    collaborative_scores = (
        item_knn.user_items[user_indices] @ item_knn.similarities
    ).tocsr().toarray()
    return content_scores, collaborative_scores


def tune_content_item_knn_hybrid(
    data: ResearchData, prior_metrics: dict[str, Any]
) -> TunedItemKNNHybrid:
    """Tune score blending and RRF weights using validation only."""
    content_options = prior_metrics["selected_hyperparameters"][
        "content_text_only"
    ]
    item_knn_options = prior_metrics["selected_hyperparameters"]["item_knn"]
    ngram_range = tuple(content_options["ngram_range"])
    train_and_val_users = pd.concat(
        [data.train["user_id"], data.val["user_id"]]
    )
    n_users = int(train_and_val_users.max()) + 1
    n_items = len(data.papers)
    train_histories = build_interaction_matrix(
        data.train, n_users, n_items
    )
    popularity = PopularityRecommender(train_histories)
    item_features, vectorizer_bytes = fit_tfidf(
        data.papers, None, ngram_range
    )
    content = ContentRecommender(
        item_features,
        train_histories,
        popularity.popularity,
        vectorizer_bytes,
    )
    item_knn = ItemKNNRecommender(
        train_histories, int(item_knn_options["n_neighbors"])
    )

    relevant_by_user = interaction_targets(data.val)
    users = sorted(relevant_by_user)
    predictions: dict[str, dict[float, dict[int, list[int]]]] = {
        method: {weight: {} for weight in CONTENT_WEIGHTS}
        for method in FUSION_METHODS
    }
    batch_size = 128
    for start in range(0, len(users), batch_size):
        user_batch = users[start : start + batch_size]
        content_batch, collaborative_batch = _component_score_batch(
            content, item_knn, user_batch
        )
        for offset, user_id in enumerate(user_batch):
            fused = recommendations_for_weights(
                content_batch[offset],
                collaborative_batch[offset],
                train_histories.getrow(user_id).indices,
                popularity.popularity,
                CONTENT_WEIGHTS,
                K,
                RANK_CONSTANT,
            )
            for method in FUSION_METHODS:
                for weight_index, weight in enumerate(CONTENT_WEIGHTS):
                    predictions[method][weight][user_id] = fused[method][
                        weight_index
                    ]

    candidates: list[dict[str, Any]] = []
    for method in FUSION_METHODS:
        for weight in CONTENT_WEIGHTS:
            metrics = quality_metrics(
                predictions[method][weight], relevant_by_user, K
            )
            candidates.append(
                {
                    "fusion_method": method,
                    "content_weight": weight,
                    "validation_metrics": metrics,
                }
            )
    selected = max(
        candidates,
        key=lambda candidate: candidate["validation_metrics"]["ndcg_at_10"],
    )
    selected = {
        **selected,
        "selection_metric": "validation NDCG@10",
        "component_models": [
            "TF-IDF content (no tags)",
            "item-KNN",
        ],
        "content_ngram_range": list(ngram_range),
        "item_knn_neighbors": int(item_knn_options["n_neighbors"]),
        "score_blending_normalization": (
            "Per-user min-max scaling over unseen catalog items."
        ),
        "rrf_rank_constant": RANK_CONSTANT,
    }
    return TunedItemKNNHybrid(
        candidates=candidates,
        selected=selected,
        item_features=item_features,
        vectorizer_bytes=vectorizer_bytes,
    )


def fit_selected_hybrid(
    data: ResearchData, tuned: TunedItemKNNHybrid, prior_metrics: dict[str, Any]
) -> FinalItemKNNHybrid:
    """Refit the selected components on train plus validation and time serving."""
    train_and_val = pd.concat([data.train, data.val], ignore_index=True)
    n_users = int(train_and_val["user_id"].max()) + 1
    n_items = len(data.papers)
    fit_start = time.perf_counter()
    histories = build_interaction_matrix(
        train_and_val, n_users, n_items
    )
    popularity = PopularityRecommender(histories)
    content = ContentRecommender(
        tuned.item_features,
        histories,
        popularity.popularity,
        tuned.vectorizer_bytes,
    )
    item_knn = ItemKNNRecommender(
        histories,
        int(prior_metrics["selected_hyperparameters"]["item_knn"]["n_neighbors"]),
    )
    model = ContentItemKNNHybrid(
        content,
        item_knn,
        popularity,
        float(tuned.selected["content_weight"]),
        tuned.selected["fusion_method"],
        RANK_CONSTANT,
    )
    fit_seconds = time.perf_counter() - fit_start

    users = np.sort(train_and_val["user_id"].unique())
    sample_size = min(100, users.size)
    sample = np.sort(
        np.random.default_rng(SEED + 99).choice(
            users, size=sample_size, replace=False
        )
    )
    durations: list[float] = []
    for user_id in sample:
        seen = histories.getrow(int(user_id)).indices
        start = time.perf_counter()
        recommendations = model.rank(
            int(user_id), seen, K
        )
        durations.append(time.perf_counter() - start)
        if set(recommendations).intersection(seen):
            raise RuntimeError(
                f"Hybrid returned a known paper for user {int(user_id)}."
            )

    latency_metrics: dict[str, float | int | str] = {
        "measurement_split": "train plus validation histories",
        "sample_users": sample_size,
        "response_time_ms_mean": float(np.mean(durations) * 1000),
        "response_time_ms_p95": float(np.percentile(durations, 95) * 1000),
        "throughput_requests_per_second": (
            float(sample_size / sum(durations)) if sum(durations) > 0 else 0.0
        ),
    }
    return FinalItemKNNHybrid(
        model=model,
        histories=histories,
        popularity=popularity.popularity,
        fit_seconds=fit_seconds,
        validation_history_latency=latency_metrics,
    )


def evaluate_selected_hybrid_test_once(
    data: ResearchData, tuned: TunedItemKNNHybrid, final: FinalItemKNNHybrid
) -> dict[str, Any]:
    """Generate test recommendations once and compute the final hybrid metrics."""
    relevant_by_user = interaction_targets(data.test)
    users = sorted(relevant_by_user)
    if users and users[-1] >= final.histories.shape[0]:
        raise ValueError(
            "The test split contains a user absent from train and validation."
        )

    predictions = final.model.rank_many(
        final.histories, users, K
    )
    for user_id, ranked in predictions.items():
        seen = set(final.histories.getrow(user_id).indices.tolist())
        if seen.intersection(ranked):
            raise RuntimeError(
                f"Hybrid returned a known paper for test user {user_id}."
            )

    metrics: dict[str, Any] = quality_metrics(
        predictions, relevant_by_user, K
    )
    all_recommended = [
        item_id for ranked in predictions.values() for item_id in ranked
    ]
    n_items = final.model.content.item_features.shape[0]
    total_interactions = max(float(final.popularity.sum()), 1.0)
    item_probabilities = (final.popularity + 1.0) / (
        total_interactions + n_items
    )
    metrics.update(
        {
            "catalog_coverage": len(set(all_recommended)) / n_items,
            "intra_list_diversity": _intra_list_diversity(
                predictions, final.model.content.item_features
            ),
            "novelty_bits": (
                float(
                    np.mean(
                        [
                            -math.log2(item_probabilities[item_id])
                            for item_id in all_recommended
                        ]
                    )
                )
                if all_recommended
                else 0.0
            ),
            **final.validation_history_latency,
            "model_state_mb": final.model.state_bytes / (1024 * 1024),
            "users_evaluated": len(users),
        }
    )
    return {
        "model": (
            "TF-IDF + Item-KNN Hybrid "
            f"({tuned.selected['fusion_method']})"
        ),
        "fusion_method": tuned.selected["fusion_method"],
        "content_weight": tuned.selected["content_weight"],
        "fit_time_seconds": final.fit_seconds,
        "metrics": metrics,
        "test_predictions_generated_once": True,
        "system_metrics_split": "train plus validation histories",
    }
