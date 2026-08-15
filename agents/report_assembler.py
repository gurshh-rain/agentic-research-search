"""Assemble the final markdown report from pipeline state."""
from __future__ import annotations

from typing import List

from pipeline.state import PipelineState


def _source_label(source_id: str, state: PipelineState) -> str:
    for s in state.sources:
        if s.id == source_id:
            return f"{s.title} ({source_id})" if s.title else source_id
    return source_id


def assemble_report(state: PipelineState) -> str:
    """Build a markdown report that explicitly surfaces every unresolved contradiction."""
    lines: List[str] = [
        f"# Research Report: {state.topic}",
        "",
        f"Sources analyzed: {len(state.sources)}",
        f"Atomic claims extracted: {len(state.claims)}",
        f"Claim clusters: {len(state.clusters)}",
        "",
    ]

    # Points of agreement
    lines.append("## Points of Agreement")
    agreement = [c for c in state.clusters if c.verdict == "AGREE"]
    if agreement:
        for c in agreement:
            srcs = ", ".join(_source_label(cl.source_id, state) for cl in c.claims)
            lines.append(f"- {c.canonical_text} (sources: {srcs})")
    else:
        lines.append("_No clear points of agreement were identified._")
    lines.append("")

    # Imprecise differences
    lines.append("## Differences in Precision (not contradictions)")
    imprecise = [c for c in state.clusters if c.verdict == "IMPRECISE"]
    if imprecise:
        for c in imprecise:
            lines.append(f"- {c.canonical_text}")
            for cl in c.claims:
                lines.append(f"  - {_source_label(cl.source_id, state)}: {cl.text}")
            if c.notes:
                lines.append(f"  - reasoning: {c.notes.strip()}")
    else:
        lines.append("_No precision differences were identified._")
    lines.append("")

    # Contradictions
    lines.append("## Cross-Source Contradictions")
    contradictions = [c for c in state.clusters if c.verdict == "CONTRADICT"]
    if contradictions:
        for c in contradictions:
            lines.append(f"### {c.canonical_text}")
            if c.notes:
                lines.append(c.notes.strip())
            lines.append("Conflicting source claims:")
            for cl in c.claims:
                lines.append(f"- {_source_label(cl.source_id, state)}: {cl.text}")
            if c.adjudication and not c.unresolved:
                lines.append(f"**Adjudication:** {c.adjudication}")
            else:
                lines.append("**Unresolved: sources disagree on this point.**")
            lines.append("")
    else:
        lines.append("No cross-source contradictions were detected.")
    lines.append("")

    # Unresolved summary
    lines.append("## Unresolved Items")
    unresolved = [c for c in state.clusters if c.contradiction and c.unresolved]
    if unresolved:
        lines.append("The following contradictions could not be reliably resolved:")
        for c in unresolved:
            srcs = ", ".join(_source_label(cl.source_id, state) for cl in c.claims)
            lines.append(f"- {c.canonical_text} (sources: {srcs})")
    else:
        lines.append("All checked clusters were either agreed upon or successfully adjudicated.")
    lines.append("")

    lines.append("## Limitations")
    lines.append(
        "This report is best-effort. Claim extraction may miss claims, over-split sentences, or "
        "hallucinate details. Clustering is approximate. The local model (llama3.2:latest) may "
        "confuse AGREE vs IMPRECISE and its JSON compliance can require retries. Adjudication is "
        "not independently verified. Unresolved contradictions are explicitly flagged rather than "
        "smoothed over."
    )
    return "\n".join(lines)
