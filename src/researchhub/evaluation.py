"""Validation-tuned recommender experiments and held-out test evaluation."""

import math
import logging
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from researchhub.data import ResearchData
from researchhub.recommenders import (
    ALSRecommender,
    ContentRecommender,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    RandomRecommender,
)

SEED = 42
K = 10
NGRAM_OPTIONS = ((1, 1), (1, 2))
ALS_OPTIONS = (
    (32, 0.05),
    (32, 0.1),
    (64, 0.05),
    (64, 0.1),
)
ITEM_KNN_OPTIONS = (20, 50, 100)
HYBRID_CONTENT_WEIGHTS = (0.25, 0.5, 0.75)
SCALE_FRACTIONS = (0.25, 0.5, 1.0)
LOGGER = logging.getLogger(__name__)


class Ranker(Protocol):
    """Interface shared by the recommendation algorithms."""

    @property
    def state_bytes(self) -> int: ...

    def rank(
        self, user_id: int, seen_items: Sequence[int], n_recommendations: int
    ) -> list[int]: ...


def build_interaction_matrix(
    interactions: pd.DataFrame, n_users: int, n_items: int
) -> sparse.csr_matrix:
    """Create a binary user-item CSR matrix from a prepared interaction split."""
    matrix = sparse.csr_matrix(
        (
            np.ones(len(interactions), dtype=np.float32),
            (
                interactions["user_id"].to_numpy(dtype=np.int64),
                interactions["paper_id"].to_numpy(dtype=np.int64),
            ),
        ),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    return matrix


def interaction_targets(
    interactions: pd.DataFrame,
) -> dict[int, set[int]]:
    """Group held-out paper IDs into a relevance set for each user."""
    return {
        int(user_id): set(int(item_id) for item_id in paper_ids)
        for user_id, paper_ids in interactions.groupby("user_id")["paper_id"]
    }


def paper_texts(
    papers: pd.DataFrame, tags: pd.DataFrame | None = None
) -> list[str]:
    """Return catalog text in paper-ID order, optionally appending available tags."""
    ordered = papers.sort_values("paper_id")
    if not np.array_equal(
        ordered["paper_id"].to_numpy(dtype=np.int64),
        np.arange(len(ordered), dtype=np.int64),
    ):
        raise ValueError("papers must contain contiguous paper_id values from zero.")

    texts = ordered["text_clean"].fillna("").astype(str).tolist()
    if tags is None:
        return texts

    grouped_tags = tags.groupby("paper_id")["tag"].agg(" ".join)
    return [
        f"{text} {grouped_tags.get(paper_id, '')}".strip()
        for paper_id, text in enumerate(texts)
    ]


def fit_tfidf(
    papers: pd.DataFrame,
    tags: pd.DataFrame | None,
    ngram_range: tuple[int, int],
) -> tuple[sparse.csr_matrix, int]:
    """Fit TF-IDF on catalog text and return its sparse features and vocabulary size."""
    documents = paper_texts(papers, tags)
    vectorizer = TfidfVectorizer(
        dtype=np.float32,
        max_features=100_000,
        min_df=2,
        ngram_range=ngram_range,
        sublinear_tf=True,
    )
    item_features = vectorizer.fit_transform(documents).tocsr()
    vocabulary_bytes = sys.getsizeof(vectorizer.vocabulary_) + sum(
        sys.getsizeof(term) + sys.getsizeof(index)
        for term, index in vectorizer.vocabulary_.items()
    )
    return item_features, int(vocabulary_bytes)


def quality_metrics(
    recommendations: Mapping[int, Sequence[int]],
    relevant_by_user: Mapping[int, set[int]],
    k: int = K,
) -> dict[str, float]:
    """Calculate macro Precision, Recall, NDCG, MAP, and MRR at K."""
    totals = {
        "precision_at_10": 0.0,
        "recall_at_10": 0.0,
        "ndcg_at_10": 0.0,
        "map_at_10": 0.0,
        "mrr": 0.0,
    }
    evaluated_users = 0
    for user_id, relevant in relevant_by_user.items():
        if not relevant:
            continue
        evaluated_users += 1
        ranked = list(recommendations.get(user_id, ()))[:k]
        hits = [int(item_id in relevant) for item_id in ranked]
        hit_count = sum(hits)
        totals["precision_at_10"] += hit_count / k
        totals["recall_at_10"] += hit_count / len(relevant)

        dcg = sum(
            hit / math.log2(rank + 1)
            for rank, hit in enumerate(hits, start=1)
        )
        ideal_hits = min(len(relevant), k)
        idcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_hits + 1)
        )
        totals["ndcg_at_10"] += dcg / idcg if idcg else 0.0

        precision_sum = 0.0
        cumulative_hits = 0
        reciprocal_rank = 0.0
        for rank, hit in enumerate(hits, start=1):
            cumulative_hits += hit
            if hit:
                precision_sum += cumulative_hits / rank
                if reciprocal_rank == 0.0:
                    reciprocal_rank = 1.0 / rank
        totals["map_at_10"] += precision_sum / ideal_hits
        totals["mrr"] += reciprocal_rank

    if evaluated_users == 0:
        raise ValueError("Cannot evaluate a split with no relevant users.")
    return {
        metric: total / evaluated_users for metric, total in totals.items()
    }


def _recommend_all(
    ranker: Ranker,
    histories: sparse.csr_matrix,
    user_ids: Iterable[int],
    n_recommendations: int,
    measure_latency: bool = False,
) -> tuple[dict[int, list[int]], list[float]]:
    """Generate rankings and optionally time a deterministic request sample."""
    ordered_users = sorted(int(user_id) for user_id in user_ids)
    batch_rank = getattr(ranker, "rank_many", None)
    if callable(batch_rank):
        predictions = batch_rank(
            histories, ordered_users, n_recommendations
        )
    else:
        predictions = {}
        for user_id in ordered_users:
            predictions[user_id] = ranker.rank(
                user_id,
                histories.getrow(user_id).indices,
                n_recommendations,
            )

    durations: list[float] = []
    if measure_latency and ordered_users:
        rng = np.random.default_rng(SEED + 99)
        sample_size = min(100, len(ordered_users))
        sampled_users = np.sort(
            rng.choice(ordered_users, size=sample_size, replace=False)
        )
        for user_id in sampled_users:
            start = time.perf_counter()
            ranker.rank(
                int(user_id),
                histories.getrow(int(user_id)).indices,
                n_recommendations,
            )
            durations.append(time.perf_counter() - start)

    for user_id in ordered_users:
        ranked = predictions[user_id]
        seen = set(histories.getrow(int(user_id)).indices.tolist())
        if seen.intersection(ranked):
            raise RuntimeError(
                f"Recommender returned a known paper for user {user_id}."
            )
        predictions[int(user_id)] = ranked
    return predictions, durations


def _quality_only(
    ranker: Ranker,
    histories: sparse.csr_matrix,
    relevant_by_user: Mapping[int, set[int]],
) -> dict[str, float]:
    """Evaluate ranking quality only, for validation-based model selection."""
    predictions, _ = _recommend_all(
        ranker, histories, relevant_by_user.keys(), K
    )
    return quality_metrics(predictions, relevant_by_user)


def _intra_list_diversity(
    recommendations: Mapping[int, Sequence[int]],
    item_features: sparse.csr_matrix,
) -> float:
    """Measure mean pairwise text dissimilarity within recommendation lists."""
    user_diversities: list[float] = []
    for item_ids in recommendations.values():
        if len(item_ids) < 2:
            continue
        item_vectors = item_features[list(item_ids)]
        similarities = (item_vectors @ item_vectors.T).toarray()
        upper = similarities[np.triu_indices(len(item_ids), k=1)]
        user_diversities.append(float(1.0 - np.clip(upper, 0.0, 1.0).mean()))
    return float(np.mean(user_diversities)) if user_diversities else 0.0


def _full_metrics(
    ranker: Ranker,
    histories: sparse.csr_matrix,
    relevant_by_user: Mapping[int, set[int]],
    item_features: sparse.csr_matrix,
    popularity: np.ndarray,
) -> dict[str, float | int]:
    """Measure quality and per-request system metrics on one evaluation split."""
    user_ids = sorted(relevant_by_user)
    predictions, durations = _recommend_all(
        ranker, histories, user_ids, K, measure_latency=True
    )
    result: dict[str, float | int] = quality_metrics(
        predictions, relevant_by_user
    )
    all_recommended = [
        item_id
        for ranked in predictions.values()
        for item_id in ranked
    ]
    n_items = item_features.shape[0]
    total_interactions = max(float(popularity.sum()), 1.0)
    smoothed_probability = (popularity + 1.0) / (
        total_interactions + n_items
    )
    result.update(
        {
            "catalog_coverage": len(set(all_recommended)) / n_items,
            "intra_list_diversity": _intra_list_diversity(
                predictions, item_features
            ),
            "novelty_bits": float(
                np.mean(
                    [
                        -math.log2(smoothed_probability[item_id])
                        for item_id in all_recommended
                    ]
                )
            )
            if all_recommended
            else 0.0,
            "response_time_ms_mean": float(np.mean(durations) * 1000),
            "response_time_ms_p95": float(np.percentile(durations, 95) * 1000),
            "throughput_requests_per_second": float(
                len(durations) / sum(durations)
            )
            if sum(durations) > 0
            else 0.0,
            "model_state_mb": ranker.state_bytes / (1024 * 1024),
            "users_evaluated": len(user_ids),
        }
    )
    return result


def _as_json_metrics(
    metrics: Mapping[str, float | int],
) -> dict[str, float | int]:
    """Convert NumPy scalars into regular Python values for JSON encoding."""
    return {
        str(key): value.item() if isinstance(value, np.generic) else value
        for key, value in metrics.items()
    }


def _fraction_data(
    data: ResearchData, fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Take a seeded user-and-catalog subset of train-only data for scale tests."""
    all_users = np.sort(data.train["user_id"].unique())
    all_papers = np.sort(data.papers["paper_id"].to_numpy(dtype=np.int64))
    rng = np.random.default_rng(SEED)
    selected_users = np.sort(
        rng.permutation(all_users)[: max(1, math.ceil(len(all_users) * fraction))]
    )
    selected_papers = np.sort(
        rng.permutation(all_papers)[: max(1, math.ceil(len(all_papers) * fraction))]
    )
    user_map = {int(old): new for new, old in enumerate(selected_users)}
    paper_map = {int(old): new for new, old in enumerate(selected_papers)}

    train = data.train.loc[
        data.train["user_id"].isin(user_map)
        & data.train["paper_id"].isin(paper_map)
    ].copy()
    train["user_id"] = train["user_id"].map(user_map).astype(np.int64)
    train["paper_id"] = train["paper_id"].map(paper_map).astype(np.int64)

    papers = data.papers.loc[data.papers["paper_id"].isin(paper_map)].copy()
    papers["paper_id"] = papers["paper_id"].map(paper_map).astype(np.int64)
    papers.sort_values("paper_id", inplace=True)
    tags = data.tags.loc[data.tags["paper_id"].isin(paper_map)].copy()
    tags["paper_id"] = tags["paper_id"].map(paper_map).astype(np.int64)
    return train, papers, tags, len(selected_users)


def _benchmark_ranker(
    ranker: Ranker, histories: sparse.csr_matrix
) -> dict[str, float]:
    """Measure all-user generation and sampled serial latency/throughput."""
    _, durations = _recommend_all(
        ranker,
        histories,
        range(histories.shape[0]),
        K,
        measure_latency=True,
    )
    total = sum(durations)
    return {
        "response_time_ms_mean": float(np.mean(durations) * 1000),
        "response_time_ms_p95": float(np.percentile(durations, 95) * 1000),
        "throughput_requests_per_second": (
            float(len(durations) / total) if total > 0 else 0.0
        ),
        "model_state_mb": ranker.state_bytes / (1024 * 1024),
    }


def _scalability_results(
    data: ResearchData,
    selected_parameters: Mapping[str, object],
) -> list[dict[str, object]]:
    """Benchmark fit, state size, and sequential serving on seeded data fractions."""
    results: list[dict[str, object]] = []
    for fraction in SCALE_FRACTIONS:
        LOGGER.info(
            "Measuring scalability at %.0f%% of users and papers.",
            fraction * 100,
        )
        train, papers, tags, n_users = _fraction_data(data, fraction)
        n_items = len(papers)
        histories = build_interaction_matrix(train, n_users, n_items)
        popularity_counts = np.asarray(histories.sum(axis=0)).ravel()
        user_count = n_users
        item_count = n_items

        fit_start = time.perf_counter()
        random_model = RandomRecommender(item_count, SEED)
        random_fit_seconds = time.perf_counter() - fit_start

        fit_start = time.perf_counter()
        popular_model = PopularityRecommender(histories)
        popular_fit_seconds = time.perf_counter() - fit_start

        models: list[tuple[str, Ranker, float]] = [
            ("Random", random_model, random_fit_seconds),
            ("Most Popular", popular_model, popular_fit_seconds),
        ]
        fitted_content: dict[str, ContentRecommender] = {}
        for label, uses_tags in (
            ("TF-IDF Content (no tags)", False),
            ("TF-IDF Content (with tags)", True),
        ):
            ngram_range = tuple(
                selected_parameters[
                    "content_with_tags" if uses_tags else "content_text_only"
                ]["ngram_range"]
            )
            fit_start = time.perf_counter()
            features, vocabulary_bytes = fit_tfidf(
                papers, tags if uses_tags else None, ngram_range
            )
            model = ContentRecommender(
                features, histories, popularity_counts, vocabulary_bytes
            )
            fit_seconds = time.perf_counter() - fit_start
            fitted_content[label] = model
            models.append((label, model, fit_seconds))

        knn_options = selected_parameters["item_knn"]
        fit_start = time.perf_counter()
        knn_model = ItemKNNRecommender(
            histories, int(knn_options["n_neighbors"])
        )
        knn_fit_seconds = time.perf_counter() - fit_start
        models.append(("Item-KNN", knn_model, knn_fit_seconds))

        als_options = selected_parameters["implicit_als"]
        fit_start = time.perf_counter()
        als_model = ALSRecommender(
            histories,
            factors=int(als_options["factors"]),
            regularization=float(als_options["regularization"]),
            iterations=int(als_options["iterations"]),
            seed=SEED,
        )
        als_fit_seconds = time.perf_counter() - fit_start
        models.append(("Implicit ALS", als_model, als_fit_seconds))

        hybrid = HybridRecommender(
            fitted_content["TF-IDF Content (no tags)"],
            als_model,
            popular_model,
            float(selected_parameters["hybrid"]["content_weight"]),
        )
        hybrid_fit_seconds = (
            als_fit_seconds
            + next(
                fit_seconds
                for label, _, fit_seconds in models
                if label == "TF-IDF Content (no tags)"
            )
        )
        models.append(
            (
                "Hybrid (RRF; no tags)",
                hybrid,
                hybrid_fit_seconds,
            )
        )

        train_interactions = int(histories.nnz)
        for model_name, model, fit_seconds in models:
            benchmark = _benchmark_ranker(model, histories)
            results.append(
                {
                    "data_fraction": fraction,
                    "users": user_count,
                    "papers": item_count,
                    "train_interactions": train_interactions,
                    "model": model_name,
                    "fit_time_seconds": fit_seconds,
                    **benchmark,
                }
            )
    return results


def run_experiment(data: ResearchData, data_dir: str) -> dict[str, object]:
    """Tune on validation, evaluate test once, and return measured experiment data."""
    n_items = len(data.papers)
    train_and_val_users = pd.concat(
        [data.train["user_id"], data.val["user_id"]]
    )
    n_users = int(train_and_val_users.max()) + 1
    train_matrix = build_interaction_matrix(data.train, n_users, n_items)
    val_truth = interaction_targets(data.val)
    train_popularity = np.asarray(train_matrix.sum(axis=0)).ravel()
    tuning: dict[str, list[dict[str, object]]] = {}
    selected_parameters: dict[str, object] = {}
    validation_metrics: dict[str, dict[str, float]] = {}

    random_validation = RandomRecommender(n_items, SEED)
    validation_metrics["Random"] = _quality_only(
        random_validation, train_matrix, val_truth
    )
    popularity_validation = PopularityRecommender(train_matrix)
    validation_metrics["Most Popular"] = _quality_only(
        popularity_validation, train_matrix, val_truth
    )

    LOGGER.info("Tuning TF-IDF models on validation.")
    best_content: dict[bool, tuple[ContentRecommender, tuple[int, int], dict[str, float]]] = {}
    for uses_tags in (False, True):
        candidate_name = "content_with_tags" if uses_tags else "content_text_only"
        tuning[candidate_name] = []
        current_best: tuple[
            ContentRecommender, tuple[int, int], dict[str, float]
        ] | None = None
        for ngram_range in NGRAM_OPTIONS:
            features, vocabulary_bytes = fit_tfidf(
                data.papers,
                data.tags if uses_tags else None,
                ngram_range,
            )
            model = ContentRecommender(
                features, train_matrix, train_popularity, vocabulary_bytes
            )
            metrics = _quality_only(model, train_matrix, val_truth)
            tuning[candidate_name].append(
                {
                    "ngram_range": list(ngram_range),
                    "validation_ndcg_at_10": metrics["ndcg_at_10"],
                }
            )
            if current_best is None or metrics["ndcg_at_10"] > current_best[2][
                "ndcg_at_10"
            ]:
                current_best = (model, ngram_range, metrics)
        assert current_best is not None
        best_content[uses_tags] = current_best
        label = (
            "TF-IDF Content (with tags)"
            if uses_tags
            else "TF-IDF Content (no tags)"
        )
        validation_metrics[label] = current_best[2]
        selected_parameters[candidate_name] = {
            "ngram_range": list(current_best[1]),
            "max_features": 100_000,
            "min_df": 2,
        }

    LOGGER.info("Tuning item-KNN on validation.")
    tuning["item_knn"] = []
    best_knn: tuple[ItemKNNRecommender, int, dict[str, float]] | None = None
    for n_neighbors in ITEM_KNN_OPTIONS:
        model = ItemKNNRecommender(train_matrix, n_neighbors)
        metrics = _quality_only(model, train_matrix, val_truth)
        tuning["item_knn"].append(
            {
                "n_neighbors": n_neighbors,
                "validation_ndcg_at_10": metrics["ndcg_at_10"],
            }
        )
        if best_knn is None or metrics["ndcg_at_10"] > best_knn[2][
            "ndcg_at_10"
        ]:
            best_knn = (model, n_neighbors, metrics)
    assert best_knn is not None
    validation_metrics["Item-KNN"] = best_knn[2]
    selected_parameters["item_knn"] = {
        "n_neighbors": best_knn[1],
    }

    LOGGER.info("Tuning implicit ALS on validation.")
    tuning["implicit_als"] = []
    best_als: tuple[
        ALSRecommender, int, float, dict[str, float]
    ] | None = None
    for factors, regularization in ALS_OPTIONS:
        model = ALSRecommender(
            train_matrix,
            factors=factors,
            regularization=regularization,
            iterations=20,
            seed=SEED,
        )
        metrics = _quality_only(model, train_matrix, val_truth)
        tuning["implicit_als"].append(
            {
                "factors": factors,
                "regularization": regularization,
                "iterations": 20,
                "validation_ndcg_at_10": metrics["ndcg_at_10"],
            }
        )
        if best_als is None or metrics["ndcg_at_10"] > best_als[3][
            "ndcg_at_10"
        ]:
            best_als = (model, factors, regularization, metrics)
    assert best_als is not None
    validation_metrics["Implicit ALS"] = best_als[3]
    selected_parameters["implicit_als"] = {
        "factors": best_als[1],
        "regularization": best_als[2],
        "iterations": 20,
    }

    LOGGER.info("Tuning hybrid weights on validation.")
    validation_popularity = PopularityRecommender(train_matrix)
    tuning["hybrid"] = []
    best_hybrid: tuple[HybridRecommender, float, dict[str, float]] | None = None
    for content_weight in HYBRID_CONTENT_WEIGHTS:
        model = HybridRecommender(
            best_content[False][0],
            best_als[0],
            validation_popularity,
            content_weight,
        )
        metrics = _quality_only(model, train_matrix, val_truth)
        tuning["hybrid"].append(
            {
                "content_weight": content_weight,
                "validation_ndcg_at_10": metrics["ndcg_at_10"],
            }
        )
        if best_hybrid is None or metrics["ndcg_at_10"] > best_hybrid[2][
            "ndcg_at_10"
        ]:
            best_hybrid = (model, content_weight, metrics)
    assert best_hybrid is not None
    validation_metrics["Hybrid (RRF; no tags)"] = best_hybrid[2]
    selected_parameters["hybrid"] = {
        "fusion": "weighted_reciprocal_rank",
        "content_weight": best_hybrid[1],
        "rank_constant": 60,
        "content_variant": "text_only",
    }

    train_and_val = pd.concat([data.train, data.val], ignore_index=True)
    final_histories = build_interaction_matrix(
        train_and_val, n_users, n_items
    )
    final_popularity = PopularityRecommender(final_histories)
    final_popularity_counts = final_popularity.popularity

    final_models: list[tuple[str, Ranker, float]] = []
    final_models.append(
        ("Random", RandomRecommender(n_items, SEED), 0.0)
    )
    fit_start = time.perf_counter()
    final_popularity = PopularityRecommender(final_histories)
    final_models.append(
        ("Most Popular", final_popularity, time.perf_counter() - fit_start)
    )

    final_content: dict[bool, ContentRecommender] = {}
    for uses_tags in (False, True):
        best_model = best_content[uses_tags][0]
        fit_start = time.perf_counter()
        final_model = ContentRecommender(
            best_model.item_features,
            final_histories,
            final_popularity_counts,
            best_model.vectorizer_bytes,
        )
        label = (
            "TF-IDF Content (with tags)"
            if uses_tags
            else "TF-IDF Content (no tags)"
        )
        final_content[uses_tags] = final_model
        final_models.append((label, final_model, time.perf_counter() - fit_start))

    fit_start = time.perf_counter()
    final_knn = ItemKNNRecommender(
        final_histories, int(selected_parameters["item_knn"]["n_neighbors"])
    )
    final_models.append(("Item-KNN", final_knn, time.perf_counter() - fit_start))

    als_parameters = selected_parameters["implicit_als"]
    fit_start = time.perf_counter()
    final_als = ALSRecommender(
        final_histories,
        factors=int(als_parameters["factors"]),
        regularization=float(als_parameters["regularization"]),
        iterations=int(als_parameters["iterations"]),
        seed=SEED,
    )
    final_models.append(
        ("Implicit ALS", final_als, time.perf_counter() - fit_start)
    )

    LOGGER.info("Fitting selected models on train plus validation for final test.")
    fit_start = time.perf_counter()
    final_hybrid = HybridRecommender(
        final_content[False],
        final_als,
        final_popularity,
        float(selected_parameters["hybrid"]["content_weight"]),
    )
    final_models.append(
        (
            "Hybrid (RRF; no tags)",
            final_hybrid,
            time.perf_counter() - fit_start,
        )
    )

    scale_results = _scalability_results(data, selected_parameters)

    test_truth = interaction_targets(data.test)
    if test_truth and max(test_truth) >= n_users:
        raise ValueError(
            "The test split contains a user absent from train and validation."
        )
    text_features = best_content[False][0].item_features
    test_metrics: list[dict[str, object]] = []
    LOGGER.info("Running the single final test comparison.")
    for model_name, model, fit_seconds in final_models:
        metrics = _full_metrics(
            model,
            final_histories,
            test_truth,
            text_features,
            final_popularity_counts,
        )
        test_metrics.append(
            {
                "model": model_name,
                "fit_time_seconds": fit_seconds,
                "metrics": _as_json_metrics(metrics),
            }
        )

    validation_output = [
        {
            "model": model_name,
            "metrics": _as_json_metrics(metrics),
        }
        for model_name, metrics in validation_metrics.items()
    ]

    return {
        "dataset": {
            "data_dir": data_dir,
            "papers": n_items,
            "users": int(data.train["user_id"].nunique()),
            "train_interactions": len(data.train),
            "validation_interactions": len(data.val),
            "test_interactions": len(data.test),
            "tags": len(data.tags),
            "citations": len(data.citations),
        },
        "protocol": {
            "k": K,
            "seed": SEED,
            "selection_metric": "validation NDCG@10",
            "validation_history": "train split",
            "test_history": "train plus validation splits",
            "test_usage": "one final comparison after validation tuning",
            "seen_items_filtered": True,
            "hybrid": (
                "weighted reciprocal-rank fusion of no-tag TF-IDF and "
                "implicit ALS; no-tag content avoids tag leakage"
            ),
            "content_tag_comparison": (
                "TF-IDF models are tuned and reported both without and with tags."
            ),
            "scalability_sampling": (
                "Seeded nested samples of users and catalog papers; only train "
                "interactions are used for fitting and serving benchmarks."
            ),
            "measurement_definitions": {
                "intra_list_diversity": (
                    "Mean pairwise 1 - cosine similarity of no-tag TF-IDF paper vectors."
                ),
                "novelty_bits": (
                    "Mean self-information from smoothed paper popularity in each "
                    "model's fitting interactions."
                ),
                "throughput": (
                    "Sequential single-process requests per second, computed from "
                    "100 deterministic single-user ranking calls per model/split."
                ),
                "response_time": (
                    "Mean and p95 from the same 100 deterministic single-user calls; "
                    "ranking quality is generated for every evaluation user."
                ),
                "model_state_mb": (
                    "Measured core sparse/factor arrays and TF-IDF vocabulary size; "
                    "excludes interpreter and runtime overhead."
                ),
            },
        },
        "tuning": tuning,
        "selected_hyperparameters": selected_parameters,
        "validation": validation_output,
        "test": test_metrics,
        "scalability": scale_results,
    }
