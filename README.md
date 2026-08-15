# Research Verify Agent

A local, inspectable multi-agent research pipeline that extracts atomic claims from sources, clusters claims that talk about the same underlying fact, and explicitly flags when sources **contradict** each other. It does not try to silently pick a side.

## What this does

1. **Research** — loads a fixed local corpus and uses a local Ollama model (`llama3.2:latest`) to extract atomic factual claims.
2. **Clustering** — embeds claims with `sentence-transformers` and clusters them with FAISS.
3. **Contradiction detection** — prompts the local LLM to classify each cluster as **AGREE / CONTRADICT / IMPRECISE**, with a confidence score and reasoning.
4. **Adjudication** — attempts a best-effort ruling on contradicted clusters, or marks them `unresolved` when the model cannot decide.
5. **Report assembly** — writes a markdown report that explicitly surfaces unresolved contradictions instead of smoothing over them.

The pipeline is modeled as an explicit [LangGraph](https://github.com/langchain-ai/langgraph) `StateGraph` with branching logic, so you can inspect `PipelineState` after every node. Checkpoints are persisted to SQLite via `SqliteSaver`.

## Repo layout

```
agents/
  llm.py                # shared Ollama JSON/Pydantic caller with retry
  researcher.py         # fixed-corpus loading + atomic claim extraction
  clusterer.py          # embeddings + FAISS clustering (+ optional LLM refinement)
  contradiction_checker.py
  adjudicator.py
  report_assembler.py
pipeline/
  state.py              # Pydantic state model
  graph.py              # LangGraph definition with conditional edges
storage/
  db.py                 # SQLite checkpointer + eval results table
eval/
  test_set/             # hand-built JSON test cases
  run_eval.py           # contradiction-detection / full-pipeline eval
  test_eval.py          # pytest entry point
  baseline.py           # naive single-source LLM baseline
  results/              # generated eval output
app/
  streamlit_app.py      # demo UI
scripts/
  smoke_test.py         # Ollama connectivity + JSON smoke test
  inspect_extract.py    # manual claim-extraction inspection
```

## Setup

1. Create and activate the venv (Python 3.12 is confirmed):
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and edit the Ollama base URL and model:
   ```powershell
   Copy-Item .env.example .env
   ```
   Default values:
   ```
   OLLAMA_BASE_URL=http://127.0.0.1:11434
   OLLAMA_MODEL=llama3.2:latest
   TAVILY_API_KEY=your-key
   DB_PATH=sqlite:///research_verify.sqlite
   CLUSTER_THRESHOLD=0.55
   ```

3. Confirm Ollama is running and the model is pulled:
   ```powershell
   .\venv\Scripts\python scripts\smoke_test.py
   ```

## Running the pipeline

### Streamlit demo

```powershell
.\venv\Scripts\python -m streamlit run app\streamlit_app.py
```

Upload 2-4 `.txt` files, enter a topic, and click **Run pipeline**. The demo shows the final report and an expandable section with detected contradictions side by side.

### Programmatic

```python
from pipeline.state import PipelineState, SourceDoc
from pipeline.graph import graph

sources = [
    SourceDoc(id="s0", title="Reuters", text="Global EV sales reached 14 million in 2023."),
    SourceDoc(id="s1", title="Bloomberg", text="Worldwide EV sales hit 13 million in 2023."),
]
state = PipelineState(topic="Global EV sales 2023", sources=sources)
final = graph.invoke(state, {"configurable": {"thread_id": "demo"}})
print(final["report"])
```

### Manual claim inspection

```powershell
.\venv\Scripts\python scripts\inspect_extract.py eval\test_set\case_01.json
```

## Evaluation

The eval harness runs the controlled test set and reports micro-averaged precision/recall/F1 against a naive single-source baseline.

```powershell
# Contradiction checker in isolation (uses hand-built clusters)
.\venv\Scripts\python -m eval.run_eval

# Full LangGraph pipeline (extraction + clustering + contradiction checking)
.\venv\Scripts\python -m eval.run_eval --full-pipeline
```

or with pytest:

```powershell
.\venv\Scripts\python -m pytest -q
```

Results are written to `eval/results/results.json` and also persisted in the SQLite `eval_results` table.

### Latest numbers on the 15-case hand-built test set

| Mode | Precision | Recall | F1 | Baseline F1 | Delta vs baseline |
|------|-----------|--------|----|-------------|-------------------|
| Contradiction checker only | 1.000 | 1.000 | 1.000 | 0.000 | +1.000 |
| Full LangGraph pipeline | 1.000 | 1.000 | 1.000 | 0.000 | +1.000 |
| Naive single-source baseline | 0.000 | 0.000 | 0.000 | — | — |

These numbers are against a small, synthetic, hand-labeled test set where each case contains one ground-truth cluster. The headline is the **baseline-vs-pipeline delta**: the single-source baseline cannot detect cross-source disagreements, while the full pipeline does. This is the project's core finding.

## Test set

`eval/test_set/case_01.json` through `case_15.json` cover:

- Obvious contradictions (e.g. 14 million vs. 13 million EVs, cut vs. raised rates).
- No-contradiction cases (paraphrases, same precision).
- Tricky "different precision, not contradictory" cases (e.g. "billions" vs. "$3.2 billion more than planned", "fewer than half a million" vs. "400,000").

The source documents are intentionally short/synthetic. Replace them with real article text as you gather it; the important fields are `topic`, `sources[].text`, `ground_truth.clusters`, and `ground_truth.contradicting_clusters`.

## Current limitations (honest)

- **Local model quality is far below Claude / GPT-4.** `llama3.2:latest` (3.2B Q4_K_M) is the only model used. It needs few-shot examples and JSON-format coercion to produce reliable output. We validate and retry after the fact rather than relying on Ollama tool-calling.
- **Claim extraction is the weakest link.** The model tends to over-split sentences (e.g. splitting an appositive into a separate claim). A second consolidation pass was added to merge rephrasings and appositives, but this still adds latency and can fail on more complex sources.
- **Clustering is approximate.** `all-MiniLM-L6-v2` + FAISS can merge claims that are only vaguely related or split antonymous claims. The default `CLUSTER_THRESHOLD` was tuned to `0.55` on this test set to merge adversarial pairs like "landed every" vs. "failed to recover several". On longer, noisier corpora this threshold will likely need tuning.
- **Adjudication is best-effort.** The adjudicator does not have external verification; it is a language model guessing which claim is more likely. It explicitly returns `unresolved: true` when it cannot choose, and the report always flags those cases.
- **Test set is small and synthetic.** The perfect scores reflect 15 hand-built, one-cluster cases. A real corpus with many claims, noisy sources, and ambiguous language is expected to score far lower. The test set should be treated as a sanity check, not a production benchmark.
- **Structured output requires retries.** `llama3.2` occasionally returns malformed JSON or ignores the requested schema. The shared `call_ollama_json` utility retries and falls back to a safe default, but the fallback can produce conservative (AGREE) classifications.
- **Single-source baseline is intentionally trivial.** It never reports cross-source contradictions, so the delta is a clean measure of the cross-source step. A stronger baseline (e.g. pairwise string/embedding similarity) could lower the reported gain.

## Where `llama3.2:latest` hits its ceiling

- **JSON schema compliance:** It usually returns valid JSON, but not always. We added retry logic and a fallback instance rather than silently swapping models.
- **AGREE vs. IMPRECISE:** The model can confuse close measured values with contradictions. Few-shot examples and an explicit "exact values = CONTRADICT, rounding = AGREE/IMPRECISE" rule helped, but imprecision cases remain brittle.
- **Clustering decisions:** It cannot reliably decide whether two claims are about the same fact from embeddings alone, especially for antonyms ("landed every" vs. "failed to recover"). Lowering the FAISS threshold fixes the test set but increases over-merge risk on real data.
- **Adjudication:** It correctly abstains (`unresolved: true`) when source metadata is insufficient, but this means the final report often contains unresolved contradictions rather than clean resolutions.

## Future work

- Add a confusion-matrix printer to `run_eval.py` and more cases (target 15-20 already met; expand for real articles).
- Tune / replace the embedding model with `nomic-embed-text` once it is available locally.
- Add live Tavily search behind `researcher.py` (Milestone 7).
- Add a stronger baseline that at least does pairwise cross-source comparison.
