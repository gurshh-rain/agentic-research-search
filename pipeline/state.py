from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SourceDoc(BaseModel):
    id: str
    text: str
    title: str = ""
    url: str = ""
    date: str = ""
    source_type: str = ""
    authority: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AtomicClaim(BaseModel):
    id: str
    text: str
    source_id: str
    topic: str = ""
    embedding: Optional[List[float]] = None


class ClaimCluster(BaseModel):
    id: str
    claims: List[AtomicClaim] = Field(default_factory=list)
    canonical_text: str = ""
    verdict: str = ""  # AGREE | CONTRADICT | IMPRECISE | ""
    confidence: float = 0.0
    contradiction: bool = False
    adjudication: str = ""
    unresolved: bool = False
    notes: str = ""


class PipelineState(BaseModel):
    topic: str
    sources: List[SourceDoc] = Field(default_factory=list)
    claims: List[AtomicClaim] = Field(default_factory=list)
    clusters: List[ClaimCluster] = Field(default_factory=list)
    contradictions: List[ClaimCluster] = Field(default_factory=list)
    unresolved: List[ClaimCluster] = Field(default_factory=list)
    report: str = ""
    error: Optional[str] = None
