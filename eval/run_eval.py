"""Run evaluation of the contradiction checker against a hand-built test set."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel

# Make the project root importable regardless of how this script is invoked.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.clusterer import embed_claims
from agents.contradiction_checker import check_contradictions
from agents.researcher import load_corpus_from_case
from pipeline.graph import graph
from pipeline.state import AtomicClaim, ClaimCluster, PipelineState, SourceDoc
from storage.db import EvalResult, save_eval_result

TEST_SET_DIR = Path(__file__).parent / "test_set"
RESULTS_DIR = Path(__file__).parent / "results"


class GroundTruthCase(BaseModel):
    id: str
    topic: str
    sources: list[dict]
    ground_truth: dict


class EvalMetrics(BaseModel):
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    baseline_precision: float = 0.0
    baseline_recall: float = 0.0
    baseline_f1: float = 0.0


def load_cases() -> list[GroundTruthCase]:
    cases = []
    for p in sorted(TEST_SET_DIR.glob("case_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            cases.append(GroundTruthCase(**json.load(f)))
    return cases


def build_ground_truth_clusters(case: GroundTruthCase) -> list[ClaimCluster]:
    """Convert the hand-labeled cluster groups into ClaimCluster objects."""
    clusters: list[ClaimCluster] = []
    for i, group in enumerate(case.ground_truth["clusters"]):
        claims = [
            AtomicClaim(
                id=f"c{j}",
                text=t,
                source_id="s0",
                topic=case.topic,
            )
            for j, t in enumerate(group)
        ]
        clusters.append(ClaimCluster(id=f"cluster_{i}", claims=claims))
    return clusters


def _compute_metrics(pred: list[bool], gt: set[int], baseline: list[bool] | None = None) -> dict[str, float]:
    """Compute precision/recall/f1 for a binary cluster-level prediction."""
    true_positives = sum(1 for i, p in enumerate(pred) if p and i in gt)
    false_positives = sum(1 for i, p in enumerate(pred) if p and i not in gt)
    false_negatives = sum(1 for i, p in enumerate(pred) if not p and i in gt)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    if baseline is None:
        baseline = [False] * len(pred)
    baseline_tp = sum(1 for i, b in enumerate(baseline) if b and i in gt)
    baseline_fp = sum(1 for i, b in enumerate(baseline) if b and i not in gt)
    baseline_fn = sum(1 for i, b in enumerate(baseline) if not b and i in gt)
    baseline_precision = baseline_tp / (baseline_tp + baseline_fp) if (baseline_tp + baseline_fp) else 0.0
    baseline_recall = baseline_tp / (baseline_tp + baseline_fn) if (baseline_tp + baseline_fn) else 0.0
    baseline_f1 = 2 * baseline_precision * baseline_recall / (baseline_precision + baseline_recall) if (baseline_precision + baseline_recall) else 0.0

    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "baseline_tp": baseline_tp,
        "baseline_fp": baseline_fp,
        "baseline_fn": baseline_fn,
        "baseline_precision": baseline_precision,
        "baseline_recall": baseline_recall,
        "baseline_f1": baseline_f1,
    }


def score_case_checker_only(case: GroundTruthCase) -> dict[str, Any]:
    """Evaluate the contradiction checker in isolation using hand-built clusters."""
    clusters = build_ground_truth_clusters(case)
    flat = [c for cl in clusters for c in cl.claims]
    embed_claims(flat)
    clusters = check_contradictions(clusters, case.topic)
    pred = [c.contradiction for c in clusters]
    gt = set(case.ground_truth["contradicting_clusters"])
    metrics = _compute_metrics(pred, gt)
    return {
        "id": case.id,
        "topic": case.topic,
        "num_clusters": len(clusters),
        "pred_contradictions": sum(pred),
        "true_contradictions": len(gt),
        **metrics,
    }


def score_case_full_pipeline(case: GroundTruthCase) -> dict[str, Any]:
    """Evaluate the full LangGraph pipeline on the case's source documents."""
    sources = load_corpus_from_case(case.model_dump())
    state = PipelineState(topic=case.topic, sources=sources)
    final = graph.invoke(
        state,
        {"configurable": {"thread_id": f"eval_{case.id}"}},
    )
    clusters = final.get("clusters", [])
    pred = bool(any(c.contradiction for c in clusters))
    gt = bool(case.ground_truth["contradicting_clusters"])
    tp = 1 if pred and gt else 0
    fp = 1 if pred and not gt else 0
    fn = 1 if not pred and gt else 0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # Baseline: never reports a contradiction (single-source only).
    baseline_tp = 0
    baseline_fn = 1 if gt else 0
    baseline_recall = baseline_tp / (baseline_tp + baseline_fn) if (baseline_tp + baseline_fn) else 0.0
    baseline_tp = 0
    baseline_fp = 0
    baseline_fn = 1 if gt else 0
    return {
        "id": case.id,
        "topic": case.topic,
        "num_clusters": len(clusters),
        "pred_contradictions": 1 if pred else 0,
        "true_contradictions": 1 if gt else 0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "baseline_tp": baseline_tp,
        "baseline_fp": baseline_fp,
        "baseline_fn": baseline_fn,
        "baseline_precision": 0.0,
        "baseline_recall": baseline_recall,
        "baseline_f1": 0.0,
    }


def _aggregate(results: list[dict]) -> dict[str, float]:
    """Compute micro-averaged precision/recall/f1 across all cases."""
    tp = sum(r.get("tp", 0) for r in results)
    fp = sum(r.get("fp", 0) for r in results)
    fn = sum(r.get("fn", 0) for r in results)
    baseline_tp = sum(r.get("baseline_tp", 0) for r in results)
    baseline_fp = sum(r.get("baseline_fp", 0) for r in results)
    baseline_fn = sum(r.get("baseline_fn", 0) for r in results)

    def _prf(t: int, p: int, n: int) -> tuple[float, float, float]:
        precision = t / (t + p) if (t + p) else 0.0
        recall = t / (t + n) if (t + n) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return precision, recall, f1

    precision, recall, f1 = _prf(tp, fp, fn)
    baseline_precision, baseline_recall, baseline_f1 = _prf(baseline_tp, baseline_fp, baseline_fn)

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "baseline_precision": round(baseline_precision, 3),
        "baseline_recall": round(baseline_recall, 3),
        "baseline_f1": round(baseline_f1, 3),
        "n": len(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Contradiction detection eval")
    parser.add_argument(
        "--full-pipeline",
        action="store_true",
        help="Run the full LangGraph pipeline instead of the contradiction checker in isolation.",
    )
    parser.add_argument(
        "--llm-baseline",
        action="store_true",
        help="Run an LLM-based single-source baseline (slower; disabled by default).",
    )
    args = parser.parse_args()

    if args.llm_baseline:
        from eval.baseline import naive_single_source_baseline
    else:
        naive_single_source_baseline = None

    cases = load_cases()
    if not cases:
        print("No cases found in", TEST_SET_DIR)
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    results = []
    for case in cases:
        print(f"Evaluating {case.id}: {case.topic}")
        start = time.time()

        if args.full_pipeline:
            result = score_case_full_pipeline(case)
            run_mode = "full_pipeline"
        else:
            result = score_case_checker_only(case)
            run_mode = "checker_only"

        # Optional LLM single-source baseline replaces the static zero baseline.
        if args.llm_baseline and naive_single_source_baseline is not None:
            baseline_contradiction = naive_single_source_baseline(case)
            # Recompute metrics using the baseline prediction vector.
            clusters = build_ground_truth_clusters(case)
            baseline_pred = [baseline_contradiction] * len(clusters)
            gt = set(case.ground_truth["contradicting_clusters"])
            metrics = _compute_metrics(
                [c.contradiction for c in check_contradictions(clusters, case.topic)],
                gt,
                baseline=baseline_pred,
            )
            result.update({k: metrics[k] for k in metrics if k.startswith("baseline_")})

        result["elapsed_s"] = round(time.time() - start, 2)
        results.append(result)

        # Persist per-case result.
        try:
            save_eval_result(
                EvalResult(
                    case_id=case.id,
                    run_mode=run_mode,
                    precision=result["precision"],
                    recall=result["recall"],
                    f1=result["f1"],
                    baseline_precision=result["baseline_precision"],
                    baseline_recall=result["baseline_recall"],
                    baseline_f1=result["baseline_f1"],
                    details=json.dumps({"pred_contradictions": result["pred_contradictions"], "true_contradictions": result["true_contradictions"]}),
                )
            )
        except Exception as exc:
            print(f"Warning: could not save eval result to DB: {exc}")

    # Aggregate
    summary = _aggregate(results)
    summary["run_mode"] = run_mode

    out = {"summary": summary, "per_case": results}
    out_path = RESULTS_DIR / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\nSummary:")
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
