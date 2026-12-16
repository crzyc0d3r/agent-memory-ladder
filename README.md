# Comparing four types of agent memory

Run the same queries against four designs for agent memory. A Python
list, Markdown file, vector store and knowledge graph each offer different
ways to store information and retrieve it on a later turn.

The punchline is the multi-hop question:

> "Was Alice's project affected by Tuesday's outage?"

Answering it needs three facts: *Alice leads Project Atlas*, *Atlas
runs on a PostgreSQL cluster* (the **bridge**), and *the PostgreSQL
cluster went down on Tuesday*. The bridge mentions neither Alice nor
Tuesday, so keyword search and flat vector similarity both miss it —
it is connective tissue, invisible to isolated-point retrieval. Only
the graph layer, which enters through similarity and exits through
edge traversal, pulls it in. Intelligence requires structure, not just
storage.

## The ladder

| Rung | Layer | Fixes | Breaks |
| --- | --- | --- | --- |
| 0 | `Stateless` | — | everything |
| 1 | `BufferMemory` (list) | multi-turn | context ceiling drops oldest facts; RAM only |
| 2 | `FileMemory` (markdown) | persistence, inspectability | keyword recall can't handle synonyms |
| 3 | `VectorMemory` (embeddings + cosine) | synonyms/paraphrase | facts are isolated points; bridge facts never surface |
| 4 | `GraphMemory` (entity graph + vector entry) | multi-hop relational questions | (needs entity extraction upstream) |

## Code map

| File | What it does |
| --- | --- |
| `layers.py` | All five memory layers behind one `remember` / `recall` interface; rungs 3-4 persist to JSONL |
| `embedder.py` | Tiny concept embedder (synonym lexicon → bag-of-concepts vectors) standing in for a neural encoder, so the demo runs offline |
| `scenario.py` | The shared story: key facts, the bridge, filler facts, and the five capability tests |
| `main.py` | Runs the capability matrix and prints PASS/fail per layer per capability |

## Retrieval in the graph layer

![Comparing four types of agent memory workflow from query to agent context](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Expected matrix: each rung passes everything the previous rung passes
plus one more column, and only `graph + vectors` passes the multi-hop
test.

## Notes

The layered framing follows the standard cognitive-science taxonomy of
agent memory (sensory / working / long-term; episodic / semantic /
procedural). For a production-grade system built on the same
vector + graph + relational combination — with LLM-based entity
extraction, deduplication into merged nodes, and usage-based edge
re-weighting — see [Cognee](https://github.com/topoteretes/cognee).
This repo deliberately keeps every mechanism small enough to read in
one sitting.
