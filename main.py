"""Run the capability matrix: five memory layers x five capabilities.

Run:
    python main.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from layers import BufferMemory, FileMemory, GraphMemory, Stateless, VectorMemory
from scenario import TESTS, large_corpus, small_corpus

LAYER_NAMES = ["stateless", "buffer (list)", "markdown file",
               "vector store", "graph + vectors"]


def make_layers(root: Path) -> dict:
    return {
        "stateless": Stateless(),
        "buffer (list)": BufferMemory(budget_items=10),
        "markdown file": FileMemory(root / "memory.md"),
        "vector store": VectorMemory(root / "vectors.jsonl"),
        "graph + vectors": GraphMemory(root / "graph.jsonl"),
    }


def run_test(query: str, required: list[str], corpus_kind: str, k: int) -> dict:
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        layers = make_layers(root)
        corpus = small_corpus() if corpus_kind == "small" else large_corpus()
        for layer in layers.values():
            for fact in corpus:
                layer.remember(fact)
        if corpus_kind == "restart":
            # Simulate a process restart: brand-new objects, same disk.
            layers = make_layers(root)
        for name, layer in layers.items():
            recalled = layer.recall(query, k=k)
            results[name] = all(req in recalled for req in required)
    return results


def main() -> None:
    matrix = {}
    for name, query, required, corpus_kind, k in TESTS:
        matrix[name] = run_test(query, required, corpus_kind, k)

    col = max(len(t[0]) for t in TESTS) + 2
    header = f"{'capability':<{col}}" + "".join(f"{n:>17}" for n in LAYER_NAMES)
    print("\nAgent memory capability matrix "
          "(does the layer surface the facts the agent needs?)\n")
    print(header)
    print("-" * len(header))
    for test_name, row in matrix.items():
        cells = "".join(f"{'PASS' if row[n] else '.':>17}" for n in LAYER_NAMES)
        print(f"{test_name:<{col}}{cells}")

    print("\nReading the matrix:")
    print("- the buffer dies at the context ceiling and at restart,")
    print("- flat files persist but keyword recall misses synonyms,")
    print("- vectors handle synonyms but the multi-hop BRIDGE fact")
    print("  ('Atlas runs on a PostgreSQL cluster') shares no vocabulary")
    print("  with the question, so flat similarity never surfaces it,")
    print("- the graph enters via similarity and walks edges, so the")
    print("  bridge rides along. Structure, not just storage.")


if __name__ == "__main__":
    main()
