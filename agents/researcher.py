"""Fixed-corpus and Tavily-backed source/claim extraction."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agents.llm import call_ollama_json
from pipeline.state import SourceDoc, AtomicClaim

load_dotenv()


class ExtractedClaims(BaseModel):
    claims: List[str] = Field(default_factory=list)
    notes: str = ""


class ConsolidatedClaims(BaseModel):
    claims: List[str] = Field(default_factory=list)
    notes: str = ""


_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract atomic, verifiable factual claims from a source document. "
            "Return JSON with a single key 'claims' containing a list of strings.",
        ),
        (
            "human",
            "Topic: {topic}\n"
            "Source title: {title}\n"
            "Source text:\n{text}\n\n"
            "Extract a list of atomic, verifiable factual claims from this source.\n"
            "Rules:\n"
            "- Each claim must be ONE complete, standalone factual assertion (not a compound sentence).\n"
            "- Do NOT split a single fact into a noun-phrase fragment and a clause.\n"
            "- Do NOT create a separate claim for a prepositional phrase that only adds context (time, place, manner).\n"
            "- Only split a source sentence if it contains two or more clearly independent facts.\n"
            "- No opinions, no hedging, no vague qualifiers like 'some' or 'many' unless the source uses them.\n"
            "- Only include facts stated or strongly entailed by the source text; do not invent details.\n"
            "- Preserve specific numbers, dates, names, and values from the text.\n"
            "- Every claim must be a full sentence with a subject and a predicate.\n\n"
            "Example 1 (two independent sentences -> two claims):\n"
            "Source: 'NASA landed Perseverance in Jezero crater. The landing occurred on February 18, 2021.'\n"
            '{{"claims": ["NASA landed Perseverance in Jezero crater.", "The landing occurred on February 18, 2021."]}}\n\n'
            "Example 2 (one fact with a contextual date -> one claim, NOT two):\n"
            "Source: 'Saudi Aramco was valued at $1.7 trillion in its IPO.'\n"
            '{{"claims": ["Saudi Aramco was valued at $1.7 trillion in its IPO."]}}\n\n'
            "Example 3 (one fact with a contextual year -> one claim, NOT two):\n"
            "Source: 'Apple sold fewer than half a million Vision Pro headsets in 2024.'\n"
            '{{"claims": ["Apple sold fewer than half a million Vision Pro headsets in 2024."]}}\n\n'
            "Example 4 (appositive / restatement -> one claim, NOT two):\n"
            "Source: 'Google laid off 6 percent of its workforce, around 12,000 workers.'\n"
            '{{"claims": ["Google laid off 6 percent of its workforce, around 12,000 workers."]}}\n\n'
            "Example 5 (compound sentence with compatible details -> one claim, NOT two):\n"
            "Source: 'Three astronauts flew on Apollo 11, and two walked on the Moon.'\n"
            '{{"claims": ["Three astronauts flew on Apollo 11, and two walked on the Moon."]}}'
        ),
    ]
)


_CONSOLIDATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You merge redundant or fragmented claims extracted from a single source. "
            "Return JSON with a single key 'claims' containing the final list.",
        ),
        (
            "human",
            "Source text:\n{text}\n\n"
            "Candidate claims extracted from this source:\n{candidate_lines}\n\n"
            "Rules:\n"
            "- If two candidate claims are rephrasings, appositives, or parts of the same source sentence that form one coherent statement, merge them into the most complete single claim.\n"
            "- If two candidate claims are clearly independent facts (different events, different subjects), keep them separate.\n"
            "- Preserve all numbers and names.\n\n"
            "Example 1:\n"
            "Source text: 'Google laid off 6 percent of its workforce, around 12,000 workers.'\n"
            "Candidates: - Google laid off 6 percent of its workforce.\n"
            "            - Around 12,000 workers were laid off.\n"
            'Output: {{"claims": ["Google laid off 6 percent of its workforce, around 12,000 workers."]}}\n\n'
            "Example 2:\n"
            "Source text: 'Three astronauts flew on Apollo 11, and two walked on the Moon.'\n"
            "Candidates: - Three astronauts flew on Apollo 11.\n"
            "            - Two astronauts walked on the Moon.\n"
            'Output: {{"claims": ["Three astronauts flew on Apollo 11, and two walked on the Moon."]}}\n\n'
            'Return JSON only.'
        ),
    ]
)


def _consolidate_claims(text: str, candidates: List[str]) -> List[str]:
    """Ask the model to merge rephrases, appositives, or sentence fragments."""
    if len(candidates) <= 1:
        return candidates
    candidate_lines = "\n".join(f"- {c}" for c in candidates)
    result = call_ollama_json(
        _CONSOLIDATE_PROMPT,
        {"text": text, "candidate_lines": candidate_lines},
        ConsolidatedClaims,
        max_retries=2,
        num_ctx=4096,
    )
    consolidated = [c.strip() for c in result.claims if c.strip()]
    return consolidated or candidates


def extract_claims(source: SourceDoc, topic: str, max_retries: int = 3) -> List[AtomicClaim]:
    """Run a local LLM to extract atomic claims from a single source."""
    result = call_ollama_json(
        _EXTRACTION_PROMPT,
        {
            "topic": topic,
            "title": source.title or source.id,
            "text": source.text,
        },
        ExtractedClaims,
        max_retries=max_retries,
        num_ctx=4096,
    )
    claims: List[AtomicClaim] = []
    for i, c in enumerate(result.claims):
        c = c.strip()
        if not c:
            continue
        # Simple post-filter: drop obvious fragment-like strings that are missing a predicate.
        if _is_fragment(c):
            continue
        claims.append(
            AtomicClaim(
                id=f"{source.id}_c{i}",
                text=c,
                source_id=source.id,
                topic=topic,
            )
        )
    # Merge rephrasings / appositives extracted from the same source.
    if len(claims) > 1:
        consolidated_texts = _consolidate_claims(source.text, [c.text for c in claims])
        claims = [
            AtomicClaim(
                id=f"{source.id}_c{i}",
                text=c,
                source_id=source.id,
                topic=topic,
            )
            for i, c in enumerate(consolidated_texts)
        ]
    return claims


def _is_fragment(text: str) -> bool:
    """Heuristic to discard noun-phrase fragments that lack a finite verb."""
    # If the text is mostly a noun phrase (e.g., "Vision Pro headsets in 2024"), drop it.
    lowered = text.lower()
    finite_verbs = [
        "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had", "do", "does", "did",
        "sold", "cut", "landed", "raised", "valued", "announced",
        "reached", "hit", "showed", "laid", "became", "cost",
        "flew", "walked", "failed", "recovered", "lost",
    ]
    if not any(verb in lowered for verb in finite_verbs):
        return True
    return False


def load_fixed_corpus(corpus_dir: str | Path, topic: str = "") -> List[SourceDoc]:
    """Load a fixed local corpus from a directory of .txt files."""
    sources: List[SourceDoc] = []
    corpus_path = Path(corpus_dir)
    if not corpus_path.exists():
        return sources
    for i, path in enumerate(sorted(corpus_path.glob("*.txt"))):
        text = path.read_text(encoding="utf-8")
        sources.append(
            SourceDoc(
                id=f"s{i}",
                text=text,
                title=path.stem,
            )
        )
    return sources


def load_corpus_from_case(case: dict) -> List[SourceDoc]:
    """Load a list of SourceDoc objects from an eval case dict."""
    return [
        SourceDoc(
            id=s["id"],
            text=s["text"],
            title=s.get("title", ""),
            url=s.get("url", ""),
            date=s.get("date", ""),
            source_type=s.get("source_type", ""),
            authority=s.get("authority", ""),
            metadata=s.get("metadata", {}),
        )
        for s in case.get("sources", [])
    ]


def search_sources(topic: str, max_results: int = 4) -> List[SourceDoc]:
    """Fetch live sources for a topic using the Tavily API.

    Falls back to an empty list if TAVILY_API_KEY is not set or the call fails.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        print("TAVILY_API_KEY not set; cannot search live sources.")
        return []
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        response = client.search(topic, search_depth="basic", max_results=max_results)
        results = response.get("results", []) if isinstance(response, dict) else []
        sources: List[SourceDoc] = []
        for i, r in enumerate(results):
            sources.append(
                SourceDoc(
                    id=f"s{i}",
                    text=r.get("content", r.get("raw_content", "")),
                    title=r.get("title", f"source_{i}"),
                    url=r.get("url", ""),
                    source_type="tavily",
                )
            )
        return sources
    except Exception as exc:
        print(f"Tavily search failed: {exc}")
        return []
