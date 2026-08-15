"""LangGraph state graph for the contradiction-aware research pipeline."""
from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from agents.adjudicator import adjudicate_all
from agents.clusterer import cluster_claims, embed_claims
from agents.contradiction_checker import check_contradictions
from agents.report_assembler import assemble_report
from agents.researcher import extract_claims
from pipeline.state import PipelineState
from storage.db import get_saver

load_dotenv()

USE_TAVILY = os.getenv("USE_TAVILY", "0") == "1"


def research_node(state: PipelineState) -> dict:
    sources = list(state.sources)
    if USE_TAVILY and not sources:
        from agents.researcher import search_sources

        sources = search_sources(state.topic)
    claims = []
    for source in sources:
        claims.extend(extract_claims(source, state.topic))
    return {"sources": sources, "claims": claims}


def cluster_node(state: PipelineState) -> dict:
    claims = embed_claims(state.claims)
    clusters = cluster_claims(claims)
    return {"clusters": clusters}


def contradiction_node(state: PipelineState) -> dict:
    clusters = check_contradictions(state.clusters, state.topic)
    contradictions = [c for c in clusters if c.contradiction]
    return {"clusters": clusters, "contradictions": contradictions}


def adjudicate_node(state: PipelineState) -> dict:
    adjudicated = adjudicate_all(state.contradictions, state.topic, state.sources)
    unresolved = [c for c in adjudicated if c.unresolved]
    # Mutations to the ClaimCluster objects are reflected in state.clusters because
    # the contradiction_node stored the same object references there too.
    return {"clusters": state.clusters, "contradictions": adjudicated, "unresolved": unresolved}


def report_node(state: PipelineState) -> dict:
    return {"report": assemble_report(state)}


def route_contradictions(state: PipelineState) -> Literal["adjudicate", "report"]:
    return "adjudicate" if state.contradictions else "report"


builder = StateGraph(PipelineState)
builder.add_node("research", research_node)
builder.add_node("cluster", cluster_node)
builder.add_node("contradiction", contradiction_node)
builder.add_node("adjudicate", adjudicate_node)
builder.add_node("report", report_node)

builder.add_edge(START, "research")
builder.add_edge("research", "cluster")
builder.add_edge("cluster", "contradiction")
builder.add_conditional_edges(
    "contradiction",
    route_contradictions,
    {"adjudicate": "adjudicate", "report": "report"},
)
builder.add_edge("adjudicate", "report")
builder.add_edge("report", END)

graph = builder.compile(checkpointer=get_saver())
