"""Detect cross-source contradictions within claim clusters."""
from __future__ import annotations

from typing import List

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agents.llm import call_ollama_json
from pipeline.state import ClaimCluster


class ContradictionVerdict(BaseModel):
    verdict: str = Field(
        default="AGREE",
        description="One of: AGREE, CONTRADICT, IMPRECISE",
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning: str = ""


_CONTRA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You compare a set of short factual claims about a topic and classify the cluster as one of:\n"
            "- AGREE: the claims express the same underlying fact. Paraphrases, same precision, compatible values, "
            "or claims where one adds non-conflicting detail.\n"
            "- CONTRADICT: if one claim is true, another must be false. This includes different specific values for the "
            "same fact, opposite actions, or direct logical negation.\n"
            "- IMPRECISE: one claim is vaguer/less specific but still compatible. Examples: 'billions' vs '$3.2 billion'; "
            "'fewer than 500,000' vs '400,000'; two close measured values that could both be true due to rounding.\n\n"
            "Different exact values for the same fact (e.g., 13 million vs 14 million, $1.7T vs $1.88T, cut vs raised) "
            "are CONTRADICT, not IMPRECISE.\n\n"
            "Return ONLY JSON with keys: verdict, confidence (0-1), reasoning.\n\n"
            "Examples:\n"
            "Q:\n"
            "- Global EV sales reached 14 million vehicles in 2023.\n"
            "- Worldwide EV sales hit 13 million in 2023.\n"
            'A: {{"verdict": "CONTRADICT", "confidence": 0.95, "reasoning": "Different exact sales figures for the same metric and year."}}\n\n'
            "Q:\n"
            "- Tesla cut the Model 3 price by 10 percent this quarter.\n"
            "- The Tesla Model 3 is now 10 percent cheaper for buyers.\n"
            'A: {{"verdict": "AGREE", "confidence": 0.95, "reasoning": "Same percentage price reduction expressed two ways."}}\n\n'
            "Q:\n"
            "- The Fed cut rates by 25 basis points in July 2024.\n"
            "- The Federal Reserve raised rates by 25 basis points in July 2024.\n"
            'A: {{"verdict": "CONTRADICT", "confidence": 0.95, "reasoning": "Opposite actions for the same event."}}\n\n'
            "Q:\n"
            "- SpaceX has landed every Falcon 9 booster since 2021.\n"
            "- SpaceX has failed to recover several Falcon 9 boosters since 2021.\n"
            'A: {{"verdict": "CONTRADICT", "confidence": 0.95, "reasoning": "Direct logical negation."}}\n\n'
            "Q:\n"
            "- Apple sold fewer than half a million Vision Pro headsets in 2024.\n"
            "- Apple sold 400,000 Vision Pro units in 2024.\n"
            'A: {{"verdict": "IMPRECISE", "confidence": 0.85, "reasoning": "400,000 is fewer than 500,000, so the second is a more specific compatible figure."}}\n\n'
            "Q:\n"
            "- Apollo 11 landed two astronauts on the lunar surface.\n"
            "- Three astronauts flew on Apollo 11, and two walked on the Moon.\n"
            'A: {{"verdict": "AGREE", "confidence": 0.9, "reasoning": "Both agree two astronauts walked on the Moon; the second adds total crew size, which is not in conflict."}}\n\n'
            "Q:\n"
            "- The Tokyo Olympics cost more than $15 billion.\n"
            "- The Tokyo Games cost $3.2 billion more than planned.\n"
            'A: {{"verdict": "IMPRECISE", "confidence": 0.75, "reasoning": "The second claim refers to amount over budget, not total cost. The first is a vague total. They are not directly comparable and not contradictory."}}\n\n'
            "Q:\n"
            "- Saudi Aramco was valued at $1.7 trillion in its IPO.\n"
            "- Saudi Aramco's IPO valued the company at $1.88 trillion.\n"
            'A: {{"verdict": "CONTRADICT", "confidence": 0.9, "reasoning": "Two different exact valuations for the same IPO."}}\n\n'
            "Q:\n"
            "- The vaccine was 95 percent effective in the phase 3 trial.\n"
            "- The vaccine showed 94 percent efficacy in the phase 3 trial.\n"
            'A: {{"verdict": "AGREE", "confidence": 0.8, "reasoning": "Close efficacy figures for the same trial; both could be true with rounding or different reporting."}}',
        ),
        (
            "human",
            "Topic: {topic}\n"
            "Claims:\n"
            "{claims}\n\n"
            "Return ONLY JSON with keys: verdict, confidence (0-1), reasoning.",
        ),
    ]
)


def check_cluster(cluster: ClaimCluster, topic: str) -> ClaimCluster:
    """Classify a single claim cluster as AGREE / CONTRADICT / IMPRECISE."""
    if len(cluster.claims) < 2:
        cluster.verdict = "AGREE"
        cluster.contradiction = False
        cluster.confidence = 1.0
        cluster.notes = "Singleton cluster: no cross-source comparison needed."
        return cluster

    claim_lines = "\n".join(f"- {c.text}" for c in cluster.claims)
    verdict = call_ollama_json(
        _CONTRA_PROMPT,
        {"topic": topic, "claims": claim_lines},
        ContradictionVerdict,
        max_retries=3,
        num_ctx=4096,
    )

    # Normalize the verdict to one of the three allowed values.
    raw = (verdict.verdict or "").upper().strip()
    if raw not in {"AGREE", "CONTRADICT", "IMPRECISE"}:
        # If the model returns garbage, treat it as AGREE to avoid false positives.
        raw = "AGREE"
        verdict.reasoning = f"Unrecognized verdict '{verdict.verdict}'; defaulting to AGREE. {verdict.reasoning}"

    cluster.verdict = raw
    cluster.contradiction = raw == "CONTRADICT"
    cluster.confidence = float(verdict.confidence or 0.0)
    cluster.notes = verdict.reasoning or ""
    return cluster


def check_contradictions(clusters: List[ClaimCluster], topic: str) -> List[ClaimCluster]:
    """Classify all claim clusters and return the mutated list."""
    for cluster in clusters:
        check_cluster(cluster, topic)
    return clusters
