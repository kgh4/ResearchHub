"""Tune TF-IDF plus item-KNN on validation and evaluate test once."""

import argparse
import copy
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from threadpoolctl import threadpool_limits

from researchhub.config import resolve_data_dir
from researchhub.data import load_data
from researchhub.evaluation import SCALE_FRACTIONS
from researchhub.hybrid_evaluation import (
    CONTENT_WEIGHTS,
    FUSION_METHODS,
    fit_selected_hybrid,
    evaluate_selected_hybrid_test_once,
    tune_content_item_knn_hybrid,
)

REQUIRED_TEST_METRICS = (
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
)
REQUIRED_SCALE_METRICS = (
    "fit_time_seconds",
    "response_time_ms_mean",
    "response_time_ms_p95",
    "throughput_requests_per_second",
    "model_state_mb",
)


def _write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    """Atomically persist measured results."""
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _archive_previous_hybrid(
    metrics: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate and preserve the original hybrid results and scalability rows."""
    test_row = next(
        (
            row
            for row in metrics["test"]
            if row["model"] == "Hybrid (RRF; no tags)"
        ),
        None,
    )
    if test_row is None:
        raise ValueError("The original test hybrid row is missing.")
    missing = sorted(set(REQUIRED_TEST_METRICS) - set(test_row["metrics"]))
    if missing:
        raise ValueError(
            "The original hybrid test row is missing metrics: "
            + ", ".join(missing)
        )

    scale_rows = [
        copy.deepcopy(row)
        for row in metrics["scalability"]
        if row["model"] == "Hybrid (RRF; no tags)"
    ]
    fractions = {float(row["data_fraction"]) for row in scale_rows}
    expected_fractions = {float(value) for value in SCALE_FRACTIONS}
    if fractions != expected_fractions:
        raise ValueError(
            "Original hybrid scalability rows do not contain all expected "
            f"fractions: {sorted(fractions)}."
        )
    for row in scale_rows:
        missing_scale = sorted(
            set(REQUIRED_SCALE_METRICS) - set(row)
        )
        if missing_scale:
            raise ValueError(
                f"Original scalability row at {row['data_fraction']} is "
                f"missing metrics: {', '.join(missing_scale)}"
            )

    old_test = copy.deepcopy(test_row)
    old_test["scalability"] = scale_rows
    old_test["metric_completeness"] = {
        "required_test_metrics_present": list(REQUIRED_TEST_METRICS),
        "missing_test_metrics": [],
        "scalability_fractions_present": sorted(fractions),
    }
    test_row["scalability"] = copy.deepcopy(scale_rows)
    test_row["metric_completeness"] = copy.deepcopy(
        old_test["metric_completeness"]
    )
    validation_row = next(
        (
            copy.deepcopy(row)
            for row in metrics["validation"]
            if row["model"] == "Hybrid (RRF; no tags)"
        ),
        None,
    )
    archive = {
        "selection": copy.deepcopy(
            metrics["selected_hyperparameters"]["hybrid"]
        ),
        "validation": validation_row,
        "test": old_test,
        "scalability": scale_rows,
        "scalability_rerun": False,
    }
    return archive, test_row


def _throughput_diagnostic(metrics: dict[str, Any]) -> dict[str, Any]:
    """Describe the saved test-versus-scalability timing discrepancy."""
    old_test = next(
        row
        for row in metrics["test"]
        if row["model"] == "Hybrid (RRF; no tags)"
    )["metrics"]
    full_scale = next(
        row
        for row in metrics["scalability"]
        if row["model"] == "Hybrid (RRF; no tags)"
        and float(row["data_fraction"]) == 1.0
    )
    test_history_interactions = (
        metrics["dataset"]["train_interactions"]
        + metrics["dataset"]["validation_interactions"]
    )
    scale_history_interactions = full_scale["train_interactions"]
    return {
        "test_row": {
            "throughput_requests_per_second": old_test[
                "throughput_requests_per_second"
            ],
            "response_time_ms_mean": old_test["response_time_ms_mean"],
            "response_time_ms_p95": old_test["response_time_ms_p95"],
            "history_interactions": test_history_interactions,
        },
        "full_scale_row": {
            "throughput_requests_per_second": full_scale[
                "throughput_requests_per_second"
            ],
            "response_time_ms_mean": full_scale["response_time_ms_mean"],
            "response_time_ms_p95": full_scale["response_time_ms_p95"],
            "history_interactions": scale_history_interactions,
        },
        "interpretation": (
            "Both rows use sequential single-user ranking latency, but the "
            "test model used train plus validation histories while the "
            "scalability model used train only. The history-size difference "
            "does not by itself establish the cause of the 4.68x throughput "
            "gap; the test row also has a much larger p95 latency. The saved "
            "measurements cannot attribute the remaining difference more "
            "precisely, so runtime/sample variance is plausible but unproven."
        ),
        "old_scalability_rerun": False,
    }


def _persist_follow_up(
    metrics_path: Path,
    metrics: dict[str, Any],
    archive: dict[str, Any],
    tuned: Any,
    final: Any,
) -> None:
    """Save tuning and a pending-test marker before test evaluation begins."""
    metrics["previous_hybrid"] = archive
    metrics["throughput_diagnostic"] = _throughput_diagnostic(metrics)
    metrics["hybrid_follow_up"] = {
        "status": "test_pending",
        "components": ["TF-IDF content (no tags)", "item-KNN"],
        "content_weights_tried": list(CONTENT_WEIGHTS),
        "fusion_methods_tried": list(FUSION_METHODS),
        "selection_metric": "validation NDCG@10",
        "validation_candidates": tuned.candidates,
        "selected": tuned.selected,
        "fit_time_seconds": final.fit_seconds,
        "system_metrics": final.validation_history_latency,
        "test_evaluation_policy": {
            "test_evaluation_count": 0,
            "evaluated_after_prior_test_results_were_seen": True,
            "confirmatory": False,
            "note": (
                "This is a post-hoc exploratory test evaluation because the "
                "earlier test results had already been reviewed."
            ),
            "test_split_used_for_tuning": False,
            "scalability_rerun": False,
        },
    }
    _write_metrics(metrics_path, metrics)


def _print_validation_candidates(tuned: Any) -> None:
    """Print the complete validation-only grid and its selected candidate."""
    print("Validation tuning (NDCG@10)")
    print("Fusion method | Content weight | NDCG@10")
    for candidate in tuned.candidates:
        print(
            f"{candidate['fusion_method']} | "
            f"{candidate['content_weight']:.1f} | "
            f"{candidate['validation_metrics']['ndcg_at_10']:.6f}"
        )
    selected = tuned.selected
    print(
        "Selected on validation: "
        f"{selected['fusion_method']} with content weight "
        f"{selected['content_weight']:.1f}"
    )


def main(argv: list[str] | None = None) -> int:
    """Tune on validation, save a guard, and evaluate the selected model once."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Recompute and print the validation grid without evaluating test.",
    )
    args = parser.parse_args(argv)
    metrics_path = (
        Path(__file__).resolve().parents[1] / "artifacts" / "metrics.json"
    )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if args.validation_only:
        data = load_data(resolve_data_dir())
        with threadpool_limits(limits=1, user_api="blas"):
            tuned = tune_content_item_knn_hybrid(data, metrics)
        _print_validation_candidates(tuned)
        print("Validation-only mode: no test evaluation was run.")
        return 0

    if "hybrid_follow_up" in metrics:
        raise RuntimeError(
            "A hybrid follow-up record already exists. Refusing to repeat "
            "the new hybrid test evaluation."
        )

    archive, _ = _archive_previous_hybrid(metrics)
    data_dir = resolve_data_dir()
    data = load_data(data_dir)
    with threadpool_limits(limits=1, user_api="blas"):
        tuned = tune_content_item_knn_hybrid(data, metrics)
        final = fit_selected_hybrid(data, tuned, metrics)
        _persist_follow_up(
            metrics_path, metrics, archive, tuned, final
        )
        metrics["hybrid_follow_up"]["status"] = "test_started"
        metrics["hybrid_follow_up"]["test_evaluation_policy"][
            "test_evaluation_count"
        ] = 1
        _write_metrics(metrics_path, metrics)
        test_result = evaluate_selected_hybrid_test_once(data, tuned, final)

    follow_up = metrics["hybrid_follow_up"]
    follow_up["status"] = "complete"
    follow_up["test_result"] = test_result
    _write_metrics(metrics_path, metrics)

    _print_validation_candidates(tuned)
    print("New hybrid test metrics (post-hoc; evaluated once)")
    print(json.dumps(test_result["metrics"], indent=2))
    print(f"Saved results to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
