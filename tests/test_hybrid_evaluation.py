"""Tests for validation tuning and test scoring on a fake dataset."""

import pandas as pd

from researchhub.data import ResearchData
from researchhub.hybrid_evaluation import (
    CONTENT_WEIGHTS,
    fit_selected_hybrid,
    evaluate_selected_hybrid_test_once,
    tune_content_item_knn_hybrid,
)


def _fake_data() -> ResearchData:
    """Return a small synthetic dataset; it is not CiteULike data."""
    papers = pd.DataFrame(
        {
            "paper_id": range(5),
            "text_clean": [
                "graph learning methods",
                "graph neural learning",
                "neural methods for graphs",
                "language models learning",
                "language graph methods",
            ],
        }
    )
    train = pd.DataFrame(
        {
            "user_id": [0, 0, 1, 2],
            "paper_id": [0, 1, 1, 3],
        }
    )
    val = pd.DataFrame(
        {
            "user_id": [0, 1, 2],
            "paper_id": [2, 4, 0],
        }
    )
    test = pd.DataFrame(
        {
            "user_id": [0, 1, 2],
            "paper_id": [3, 2, 4],
        }
    )
    return ResearchData(
        papers=papers,
        train=train,
        val=val,
        test=test,
        tags=pd.DataFrame(columns=["paper_id", "tag"]),
        citations=pd.DataFrame(columns=["paper_id", "linked_paper_id"]),
    )


def test_tuning_uses_full_weight_grid_and_test_evaluation_has_all_metrics() -> None:
    data = _fake_data()
    prior_metrics = {
        "selected_hyperparameters": {
            "content_text_only": {"ngram_range": [1, 2]},
            "item_knn": {"n_neighbors": 2},
        }
    }

    tuned = tune_content_item_knn_hybrid(data, prior_metrics)
    final = fit_selected_hybrid(data, tuned, prior_metrics)
    result = evaluate_selected_hybrid_test_once(data, tuned, final)

    assert len(tuned.candidates) == 22
    assert [candidate["content_weight"] for candidate in tuned.candidates[:11]] == list(
        CONTENT_WEIGHTS
    )
    assert result["test_predictions_generated_once"] is True
    assert set(result["metrics"]) >= {
        "precision_at_10",
        "recall_at_10",
        "ndcg_at_10",
        "map_at_10",
        "mrr",
        "catalog_coverage",
        "intra_list_diversity",
        "novelty_bits",
        "response_time_ms_mean",
        "response_time_ms_p95",
        "throughput_requests_per_second",
        "model_state_mb",
        "users_evaluated",
    }
