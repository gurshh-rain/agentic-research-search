"""Naive single-source verification baseline.

This baseline asks the local model whether each source is internally consistent.
It never compares claims across sources, so it is a realistic lower bound for
any cross-source contradiction detection task.
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from agents.llm import call_ollama_json
from eval.run_eval import GroundTruthCase


class InternalCheck(BaseModel):
    contradiction: bool = False
    reasoning: str = ""


_INTERNAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a single-source fact checker. Read the source text and decide whether the source "
            "contradicts itself. Ignore information from outside the source. Return JSON {contradiction: bool, reasoning: string}.",
        ),
        (
            "human",
            "Topic: {topic}\n"
            "Source title: {title}\n"
            "Source text:\n{text}\n\n"
            "Does this single source contain an internal contradiction? Return JSON.",
        ),
    ]
)


def naive_single_source_baseline(case: GroundTruthCase) -> bool:
    """Return True only if the model thinks at least one source is internally contradictory."""
    for src in case.sources:
        title = src.get("title", "")
        text = src.get("text", "")
        if not text:
            continue
        result = call_ollama_json(
            _INTERNAL_PROMPT,
            {"topic": case.topic, "title": title, "text": text},
            InternalCheck,
            max_retries=2,
            num_ctx=2048,
        )
        if result.contradiction:
            return True
    return False
