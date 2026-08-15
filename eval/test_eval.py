"""pytest entry point for the contradiction detection eval."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_eval import load_cases, score_case_checker_only


def test_cases_load() -> None:
    cases = load_cases()
    assert cases, "no eval cases found in eval/test_set"


def test_contradiction_scores_have_metrics() -> None:
    cases = load_cases()
    for case in cases[:3]:
        result = score_case_checker_only(case)
        for k in ("precision", "recall", "f1"):
            assert k in result
            assert 0.0 <= result[k] <= 1.0
