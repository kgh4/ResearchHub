"""Tune recommendation models on validation and compare once on the test split."""

import json
import logging
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from threadpoolctl import threadpool_limits

from researchhub.config import resolve_data_dir
from researchhub.data import load_data
from researchhub.evaluation import run_experiment
from researchhub.validation import validate_data


def main() -> int:
    """Run the reproducible Phase 2 experiment and save its measured results."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_dir = resolve_data_dir()
    data = load_data(data_dir)
    validate_data(data)

    with threadpool_limits(limits=1, user_api="blas"):
        results = run_experiment(data, str(data_dir.resolve()))

    output_path = Path(__file__).resolve().parents[1] / "artifacts" / "metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)

    print(f"Saved measured results to {output_path}")
    print("Final test comparison (K=10)")
    print(
        "Model | P@10 | R@10 | NDCG@10 | MAP@10 | MRR | "
        "Coverage | ILD | Novelty(bits) | Mean/P95 latency(ms) | "
        "Throughput(req/s) | Model state(MB)"
    )
    for model_result in results["test"]:
        metrics = model_result["metrics"]
        print(
            f"{model_result['model']} | "
            f"{metrics['precision_at_10']:.6f} | "
            f"{metrics['recall_at_10']:.6f} | "
            f"{metrics['ndcg_at_10']:.6f} | "
            f"{metrics['map_at_10']:.6f} | "
            f"{metrics['mrr']:.6f} | "
            f"{metrics['catalog_coverage']:.6f} | "
            f"{metrics['intra_list_diversity']:.6f} | "
            f"{metrics['novelty_bits']:.6f} | "
            f"{metrics['response_time_ms_mean']:.3f}/"
            f"{metrics['response_time_ms_p95']:.3f} | "
            f"{metrics['throughput_requests_per_second']:.3f} | "
            f"{metrics['model_state_mb']:.3f}"
        )
    print("Scalability results are included in artifacts/metrics.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
