# GraphRAG

This repository is intended to provide a baseline for hands-on practice with GraphRAG, knowledge-graph-aware retrieval, local LLM orchestration with Ollama, and Milvus-backed vector search.

The implementation is built from scratch around the local `data.txt` corpus and follows the major workflow described in the reference article, but it does not reuse the forked repository mentioned there.

## Purpose

Traditional RAG retrieves text chunks purely from vector similarity. GraphRAG extends that idea by turning the source corpus into a structured knowledge representation:

- the document is split into text units
- each text unit is summarized
- entities are extracted from each text unit
- relationships are extracted between entities
- claims are extracted as lightweight factual statements
- the entity graph is partitioned into communities
- each community is summarized into a higher-level report
- query-time retrieval can operate locally on fine-grained evidence or globally on community-level summaries

This repository is designed so that someone can read the code and understand the end-to-end indexing and retrieval lifecycle without depending on hidden services or opaque third-party GraphRAG frameworks.

## What The Project Contains

The codebase supports the following capabilities:

- indexing a raw text file into GraphRAG artifacts
- extracting graph elements with Ollama-backed LLM prompts
- falling back to deterministic rule-based extraction in `hybrid` mode when Ollama is slow or unavailable
- building an entity relationship graph
- clustering the graph into communities
- generating community summaries
- storing dense vectors in a local Milvus Lite database
- running local search over text units and entities
- running global search over community summaries
- synthesizing answers from retrieved context

## Repository Structure

```text
GraphRAG/
├── main.py
├── pyproject.toml
├── requirements.txt
├── README.md
├── data.txt
├── src/
│   ├── pkg_resources.py
│   └── graphrag/
│       ├── __init__.py
│       ├── chunking.py
│       ├── cli.py
│       ├── communities.py
│       ├── config.py
│       ├── embeddings.py
│       ├── extraction.py
│       ├── ingestion.py
│       ├── io_utils.py
│       ├── llm.py
│       ├── milvus_store.py
│       ├── pipeline.py
│       ├── schemas.py
│       └── search.py
└── tests/
    ├── test_chunking.py
    └── test_pipeline.py
```

## Core Workflow

The system has two major phases:

1. indexing
2. querying

### 1. Indexing Phase

The indexing pipeline transforms `data.txt` into both structured JSON artifacts and a Milvus vector database.

#### Step 1: Load And Clean The Source Text

File: `src/graphrag/ingestion.py`

The `DocumentLoader` reads `data.txt` as a single source document and applies lightweight cleanup for Project Gutenberg style front matter and end matter. This prevents license text and archive metadata from dominating the graph and retrieval results.

The output of this step is a `SourceDocument` object with:

- `document_id`
- `title`
- `path`
- `text`

#### Step 2: Split The Document Into Text Units

File: `src/graphrag/chunking.py`

The `TextUnitBuilder` breaks the cleaned document into overlapping word windows. Each text unit becomes the smallest retrievable evidence unit during local search.

Each text unit stores:

- `text_unit_id`
- `document_id`
- `order`
- `text`
- `summary`
- `start_word`
- `end_word`

Why this matters:

- smaller units improve retrieval precision
- overlap reduces hard context boundaries
- text units become the anchor for entity, relationship, and claim provenance

#### Step 3: Build Embeddings

File: `src/graphrag/embeddings.py`

The repository uses a hashed TF-IDF style embedder implemented locally in Python. This allows the project to generate vectors deterministically without needing a second external embedding model.

How the embedding works:

- tokenize text into normalized terms
- hash each token into a fixed vector bucket
- weight token contributions with inverse document frequency
- generate a dense float vector for text units, entity descriptions, and community summaries

These vectors are used for:

- text unit retrieval
- entity retrieval
- community summary retrieval

#### Step 4: Extract Summaries, Entities, Relationships, And Claims

File: `src/graphrag/extraction.py`

The `HybridGraphExtractor` is responsible for turning each text unit into graph-ready structure.

For each text unit, the extractor produces:

- a short summary
- a list of entities
- a list of relationships
- a list of claims

Each entity has:

- `entity_id`
- `name`
- `entity_type`
- `description`
- `text_unit_ids`

Each relationship has:

- `relationship_id`
- `source_entity_id`
- `target_entity_id`
- `relation`
- `description`
- `weight`
- `text_unit_ids`

Each claim has:

- `claim_id`
- `subject`
- `object`
- `claim_type`
- `status`
- `evidence`
- `text_unit_id`

There are two extraction behaviors:

- `ollama`: strict LLM extraction, fails if the model does not respond
- `hybrid`: tries Ollama first and falls back to deterministic extraction if the request times out or fails
- `rule`: fully deterministic extraction, used mainly for testing and fallback scenarios

#### Step 5: Construct The Graph

The entity graph is built implicitly from extracted entities and relationships.

Graph nodes:

- entities

Graph edges:

- extracted relationships when available
- co-occurrence relationships when the fallback path is used

Every graph edge is traceable back to the text units that supported it. This is important because GraphRAG is only useful when graph structure remains connected to evidence, not just to abstract graph topology.

#### Step 6: Detect Communities

File: `src/graphrag/communities.py`

The `CommunityBuilder` converts the entity-relationship graph into communities using greedy modularity clustering from `networkx`.

A community is a group of entities that are strongly related in the graph. In practice, these become topic-level or theme-level clusters.

Each community stores:

- `community_id`
- `level`
- `entity_ids`
- `relationship_ids`

Why communities matter:

- local search needs detailed evidence
- global search needs thematic aggregation
- communities give the system a higher-level representation of the corpus

#### Step 7: Create Community Summaries

File: `src/graphrag/communities.py`

After communities are detected, the system generates a summary report for each community. These summaries represent higher-order views of the graph.

Each community summary stores:

- `community_id`
- `title`
- `summary`
- `key_points`
- `text_unit_ids`

These summaries are essential for global search because they allow the system to answer broader questions without retrieving only individual text fragments.

#### Step 8: Store Artifacts As JSON

Files: `src/graphrag/pipeline.py`, `src/graphrag/io_utils.py`

The pipeline writes the following files under `artifacts/`:

- `documents.json`
- `text_units.json`
- `entities.json`
- `relationships.json`
- `claims.json`
- `communities.json`
- `community_summaries.json`
- `index_manifest.json`

These files provide full visibility into the pipeline state and make the repository easier to inspect, debug, and extend.

#### Step 9: Create The Milvus Vector Database

File: `src/graphrag/milvus_store.py`

The project creates a local Milvus Lite database at:

```text
artifacts/m/g.db
```

Three Milvus collections are created:

- `text_units`
- `entities`
- `community_summaries`

Each collection stores:

- a string primary key
- metadata fields relevant to that record type
- a vector field generated by the local embedder

How Milvus is used:

- text unit vectors support evidence retrieval for local search
- entity vectors support graph-aware grounding for local search
- community summary vectors support thematic retrieval for global search

This means the graph and the vector database complement each other:

- the vector database finds semantically relevant candidates
- the graph explains how pieces of knowledge connect

## Query-Time Workflow

The query path is implemented in:

- `src/graphrag/search.py`
- `src/graphrag/pipeline.py`
- `src/graphrag/cli.py`

There are two retrieval modes.

### Local Search

Command:

```bash
python3 main.py local-search --artifact-dir ./artifacts --question "What does the text say about Leonardo's training?"
```

Local search is designed for focused questions where the user wants direct supporting evidence.

The process is:

1. embed the user question
2. search Milvus `text_units` for relevant chunks
3. search Milvus `entities` for relevant graph nodes
4. gather relationships connected to the retrieved entities
5. gather claims connected to those entities
6. synthesize a grounded answer from the retrieved context

The output includes:

- the final answer
- supporting text units
- supporting entities
- supporting relationships
- supporting claims

This mode is useful for:

- factual questions
- traceable evidence retrieval
- exploring how a specific person, place, event, or concept appears in the corpus

### Global Search

Command:

```bash
python3 main.py global-search --artifact-dir ./artifacts --question "What are the main themes in the source?"
```

Global search is designed for high-level questions where the user wants broad synthesis rather than narrow evidence.

The process is:

1. embed the user question
2. search Milvus `community_summaries` for the most relevant topic clusters
3. collect the most relevant community reports
4. synthesize a higher-level answer from those community summaries

The output includes:

- the final answer
- supporting communities

This mode is useful for:

- thematic summaries
- broad analytical questions
- corpus-level narrative understanding

## How Ollama Is Used

File: `src/graphrag/llm.py`

The repository integrates with a locally running Ollama server through HTTP requests to:

```text
http://127.0.0.1:11434
```

The default configured model is:

```text
qwen3:8b
```

Ollama is used for:

- text unit summarization
- entity extraction
- relationship extraction
- claim extraction
- community summary generation
- answer synthesis during local search
- answer synthesis during global search

The client is intentionally simple:

- it sends JSON prompts to Ollama
- it supports both text and JSON generation
- it uses a configurable timeout
- it allows the pipeline to degrade gracefully in `hybrid` mode

Important note:

- Ollama does not expose a model called `qwen3.5`
- this repository therefore uses `qwen3:8b` as the nearest valid local Qwen target in Ollama

## Why Hybrid Mode Exists

On real local machines, LLM response speed can vary a lot depending on:

- model size
- GPU memory
- current model load state
- prompt size
- concurrent requests

For that reason, the default indexing mode is `hybrid`.

What `hybrid` does:

- attempts to use Ollama for graph extraction and summarization
- falls back to deterministic logic if a request fails or times out
- preserves the ability to complete indexing instead of stalling indefinitely

This is useful when building baseline systems for experimentation. You can later switch to strict `ollama` mode once your hardware and prompts are tuned.

## Commands

### Install Dependencies

Using the virtual environment already created in the repo:

```bash
source /Users/dev/Documents/GraphRAG/.venv/bin/activate
pip install -r requirements.txt
```

Or in a fresh environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Pull The Ollama Model

```bash
ollama pull qwen3:8b
```

### Build The Index

```bash
python3 main.py index \
  --input-file ./data.txt \
  --artifact-dir ./artifacts \
  --chunk-size 700 \
  --chunk-overlap 80 \
  --llm-model qwen3:8b \
  --ollama-timeout 8 \
  --extractor-mode hybrid
```

### Run Local Search

```bash
python3 main.py local-search \
  --artifact-dir ./artifacts \
  --question "What does the text say about Leonardo's early training and artistic development?" \
  --llm-model qwen3:8b \
  --ollama-timeout 8 \
  --top-k 4
```

### Run Global Search

```bash
python3 main.py global-search \
  --artifact-dir ./artifacts \
  --question "What major themes and contributions define Leonardo in this book?" \
  --llm-model qwen3:8b \
  --ollama-timeout 8 \
  --community-limit 4
```

## Data Flow Summary

The complete project workflow can be summarized as:

1. read and clean the source text
2. split the text into overlapping text units
3. summarize each text unit
4. extract entities, relationships, and claims
5. build the entity graph
6. detect graph communities
7. summarize each community
8. write JSON artifacts
9. write vectors into Milvus
10. answer local questions from text units and graph evidence
11. answer global questions from community-level summaries

## Testing

The project includes unit tests for:

- chunking behavior
- end-to-end indexing and search flow using rule-based mode

Run tests with:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

## Current Design Tradeoffs

This repository is intentionally a baseline implementation. That means some design choices favor clarity and inspectability over maximum retrieval quality.

Examples:

- embeddings are local hashed TF-IDF style vectors rather than neural embedding APIs
- graph extraction can fall back to deterministic rules
- community detection uses `networkx` greedy modularity instead of a heavier production graph-clustering stack
- artifacts are written as readable JSON instead of more compressed binary formats

Those choices make the project easier to learn from and extend.

## Extension Ideas

This baseline can be improved in several directions:

- replace the local embedder with a dedicated embedding model
- enrich the relationship schema with stronger typed relations
- add metadata-aware reranking
- introduce hierarchical community levels
- improve source cleaning for book/table-of-contents style corpora
- add evaluation datasets and retrieval metrics
- add a web UI or notebook for graph inspection

## Conclusion

This repository demonstrates how a GraphRAG system can be built in a professional, modular way from scratch:

- raw text becomes structured knowledge
- structured knowledge becomes communities
- communities and text units are vectorized in Milvus
- Ollama provides local LLM intelligence for extraction and answer synthesis
- local and global search provide two complementary ways to query the corpus

The result is a practical baseline for experimentation, debugging, extension, and hands-on understanding of how GraphRAG systems work end to end.
