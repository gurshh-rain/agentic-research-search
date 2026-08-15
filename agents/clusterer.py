"""Cluster atomic claims by semantic similarity."""
from __future__ import annotations

import os
from typing import Any, List

import faiss
import numpy as np
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from agents.llm import OLLAMA_BASE_URL, call_ollama_json
from pipeline.state import AtomicClaim, ClaimCluster

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
CLUSTER_THRESHOLD = float(os.getenv("CLUSTER_THRESHOLD", "0.72"))
REFINE_CLUSTERS = os.getenv("REFINE_CLUSTERS", "0") == "1"

_embedder: Any | None = None


def _load_embedder() -> Any:
    """Load and cache the embedding model, with a fallback to all-MiniLM-L6-v2."""
    global _embedder
    if _embedder is not None:
        return _embedder

    model_name = EMBED_MODEL
    if "nomic" in model_name.lower() or "ollama" in model_name.lower():
        try:
            from langchain_ollama import OllamaEmbeddings

            _embedder = OllamaEmbeddings(model=model_name, base_url=OLLAMA_BASE_URL)
            return _embedder
        except Exception:
            print(f"Could not load {model_name}; falling back to all-MiniLM-L6-v2")

    _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def embed_claims(claims: List[AtomicClaim]) -> List[AtomicClaim]:
    """Compute embeddings for all claims and attach them in place."""
    if not claims:
        return claims

    model = _load_embedder()
    texts = [c.text for c in claims]

    if hasattr(model, "encode"):
        embs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    else:
        embs = model.embed_documents(texts)
        embs = np.array(embs, dtype=np.float32)

    embs = np.atleast_2d(embs)
    for c, e in zip(claims, embs):
        c.embedding = e.tolist() if not isinstance(e, list) else e
    return claims


def _build_index(embs: np.ndarray) -> faiss.Index:
    """Build a FAISS inner-product index on L2-normalized vectors (cosine)."""
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10)
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    return index


def cluster_claims(claims: List[AtomicClaim], threshold: float | None = None) -> List[ClaimCluster]:
    """Cluster claims using FAISS with inner-product (cosine on normalized vectors).

    Optionally, an LLM review step can split/merge the FAISS candidates. It is
    disabled by default (REFINE_CLUSTERS=0) because it is expensive and the small
    local model is noisier than the embedding threshold for simple claim sets.
    """
    if not claims:
        return []

    threshold = threshold if threshold is not None else CLUSTER_THRESHOLD
    embs = np.array([c.embedding for c in claims], dtype=np.float32)
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10)

    index = _build_index(embs)
    lims, _, nbrs = index.range_search(embs, threshold)

    seen = set()
    clusters: List[ClaimCluster] = []
    for i in range(len(claims)):
        if i in seen:
            continue
        members = [
            nbrs[j] for j in range(lims[i], lims[i + 1]) if nbrs[j] not in seen
        ]
        for m in members:
            seen.add(m)
        clusters.append(
            ClaimCluster(
                id=f"cluster_{len(clusters)}",
                claims=[claims[m] for m in members],
                canonical_text=claims[i].text,
            )
        )

    if REFINE_CLUSTERS:
        clusters = _llm_refine_clusters(clusters)

    return clusters


# ---------------------------------------------------------------------------
# Optional LLM cluster refinement
# ---------------------------------------------------------------------------


class ClusterReview(BaseModel):
    same_fact: bool = True
    groups: List[List[int]] = Field(default_factory=list)
    reasoning: str = ""


_REFINE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You review a candidate group of claims and decide whether they are all about the same underlying fact. "
            "Return JSON with keys 'same_fact' (bool), 'groups' (list of list of claim indices), and 'reasoning' (string).",
        ),
        (
            "human",
            "Claims:\n{claim_lines}\n\n"
            "If they all describe the same underlying fact, return same_fact=true and groups=[[0,1,2,...]]. "
            "If some claims are about different facts, split them into subgroups and return same_fact=false. "
            "Use 0-based indices in the same order as the claims listed above.",
        ),
    ]
)


def _llm_refine_clusters(clusters: List[ClaimCluster]) -> List[ClaimCluster]:
    """Ask the local model to confirm or split FAISS candidate clusters."""
    refined: List[ClaimCluster] = []
    for cluster in clusters:
        if len(cluster.claims) < 2:
            refined.append(cluster)
            continue
        claim_lines = "\n".join(f"{i}: {c.text}" for i, c in enumerate(cluster.claims))
        review = call_ollama_json(
            _REFINE_PROMPT,
            {"claim_lines": claim_lines},
            ClusterReview,
            max_retries=2,
            num_ctx=4096,
        )
        if review.same_fact or not review.groups:
            refined.append(cluster)
        else:
            for g in review.groups:
                members = [cluster.claims[i] for i in g if 0 <= i < len(cluster.claims)]
                if members:
                    refined.append(
                        ClaimCluster(
                            id=f"cluster_{len(refined)}",
                            claims=members,
                            canonical_text=members[0].text,
                        )
                    )
    return refined
