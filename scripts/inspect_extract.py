"""Manual inspection helper: extract and print claims for each source in a test case."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.researcher import extract_claims, load_corpus_from_case


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/inspect_extract.py <path/to/case_NN.json>")
        sys.exit(1)

    case_path = Path(sys.argv[1])
    with open(case_path, "r", encoding="utf-8") as f:
        case = json.load(f)

    sources = load_corpus_from_case(case)
    print(f"Topic: {case['topic']}\n")
    for src in sources:
        print(f"--- Source: {src.id} ({src.title}) ---")
        print(src.text)
        print("\nExtracted claims:")
        for c in extract_claims(src, case["topic"]):
            print(f"  - {c.text}")
        print()


if __name__ == "__main__":
    main()
