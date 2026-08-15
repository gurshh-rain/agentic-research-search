"""Streamlit demo for the contradiction-aware research pipeline."""
from __future__ import annotations

import json
import uuid

import streamlit as st
from dotenv import load_dotenv

from pipeline.graph import graph
from pipeline.state import PipelineState, SourceDoc

load_dotenv()

st.set_page_config(page_title="Research Verify", layout="wide")
st.title("Research Verify: Cross-Source Contradiction Detection")

st.markdown(
    "Upload 2-4 plain-text source documents about a topic. The pipeline extracts claims, "
    "clusters them, and flags cross-source contradictions."
)

topic = st.text_input("Topic", value="Global EV sales in 2023")

uploaded = st.file_uploader("Source .txt files", type=["txt"], accept_multiple_files=True)

run = st.button("Run pipeline")

if run and uploaded and topic:
    sources: list[SourceDoc] = []
    for i, f in enumerate(uploaded):
        text = f.read().decode("utf-8")
        sources.append(SourceDoc(id=f"s{i}", text=text, title=f.name))

    state = PipelineState(topic=topic, sources=sources)
    thread_id = str(uuid.uuid4())

    with st.spinner("Extracting claims, clustering, checking contradictions..."):
        final = graph.invoke(state, {"configurable": {"thread_id": thread_id}})

    st.subheader("Final Report")
    st.markdown(final.get("report", ""))

    st.subheader("Detected Contradictions")
    contradictions = [c for c in final.get("clusters", []) if c.contradiction]
    if contradictions:
        for c in contradictions:
            with st.expander(f"{c.canonical_text} (confidence: {c.confidence:.2f})"):
                cols = st.columns(len(c.claims))
                for i, cl in enumerate(c.claims):
                    with cols[i]:
                        st.markdown(f"**{cl.source_id}**")
                        st.markdown(f"_{cl.text}_")
                if c.adjudication and not c.unresolved:
                    st.success(f"Adjudication: {c.adjudication}")
                else:
                    st.warning("Unresolved: sources disagree on this point.")
                if c.notes:
                    st.caption(c.notes.strip())
    else:
        st.info("No cross-source contradictions detected.")

    with st.expander("Raw state"):
        st.json(json.loads(json.dumps(final, default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o))))

elif run and not uploaded:
    st.warning("Upload at least one source file.")
