"""Best-effort adjudication of contradicted clusters."""
from __future__ import annotations

from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agents.llm import call_ollama_json
from pipeline.state import ClaimCluster, SourceDoc


class AdjudicationResult(BaseModel):
    ruling: str = "unclear"
    confidence: str = "low"  # low / medium / high
    unresolved: bool = True
    reasoning: str = ""


_ADJUDICATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a skeptical research adjudicator. Given a set of contradictory claims and the "
            "sources they came from, determine the most likely correct statement.\n\n"
            "Rules:\n"
            "- Prefer claims from more recent sources, more authoritative sources, or sources that directly contradict a more general statement.\n"
            "- If you cannot confidently resolve the contradiction, set unresolved=true and explain why.\n"
            "- Do NOT smooth over the disagreement. Honest uncertainty is better than a fake confident ruling.\n\n"
            "Return JSON with keys: ruling (string), confidence ('low'/'medium'/'high'), unresolved (bool), reasoning (string).",
        ),
        (
            "human",
            "Topic: {topic}\n"
            "Contradictory claims:\n"
            "{claims}\n\n"
            "What is the most likely true statement? Return JSON.",
        ),
    ]
)


def _source_info(cluster: ClaimCluster, sources: Optional[List[SourceDoc]] = None) -> str:
    """Build a short source description for each claim in the cluster."""
    source_map = {s.id: s for s in (sources or [])}
    lines = []
    for c in cluster.claims:
        src = source_map.get(c.source_id)
        if src:
            meta = f"title={src.title}"
            if src.date:
                meta += f", date={src.date}"
            if src.authority:
                meta += f", authority={src.authority}"
            if src.source_type:
                meta += f", type={src.source_type}"
            lines.append(f"- ({c.source_id}; {meta}) {c.text}")
        else:
            lines.append(f"- ({c.source_id}) {c.text}")
    return "\n".join(lines)


def adjudicate(cluster: ClaimCluster, topic: str, sources: Optional[List[SourceDoc]] = None) -> ClaimCluster:
    """Adjudicate a single contradicted cluster, mutating it in place."""
    claim_lines = _source_info(cluster, sources)
    result = call_ollama_json(
        _ADJUDICATE_PROMPT,
        {"topic": topic, "claims": claim_lines},
        AdjudicationResult,
        max_retries=3,
        num_ctx=4096,
    )

    # Normalize confidence value.
    conf = (result.confidence or "").lower().strip()
    if conf not in {"low", "medium", "high"}:
        conf = "low"

    cluster.adjudication = result.ruling or "unclear"
    cluster.unresolved = bool(result.unresolved)
    cluster.notes += f"\nAdjudication ({conf} confidence): {result.reasoning}"
    return cluster


def adjudicate_all(
    clusters: List[ClaimCluster],
    topic: str,
    sources: Optional[List[SourceDoc]] = None,
) -> List[ClaimCluster]:
    """Adjudicate every contradicted cluster in the list."""
    return [adjudicate(c, topic, sources) for c in clusters if c.contradiction]
