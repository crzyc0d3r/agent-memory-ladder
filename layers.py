"""The rungs of the agent-memory ladder.

Every layer implements the same two-method interface:

    remember(fact)            -> store one fact
    recall(query, k) -> list  -> the fact texts the agent gets to see

Each rung fixes the previous rung's failure and exposes a new one:

  Rung 0  Stateless      no memory at all; every call starts fresh.
  Rung 1  BufferMemory   in-context list; multi-turn works, but the
                         window truncates chronologically and nothing
                         survives a process restart.
  Rung 2  FileMemory     markdown on disk; survives restart, but recall
                         is keyword overlap - synonyms are invisible.
  Rung 3  VectorMemory   embeddings + cosine (persisted); synonyms
                         work, but each fact is an isolated point - the
                         bridge fact in a multi-hop question shares no
                         vocabulary with the query and never surfaces.
  Rung 4  GraphMemory    entity graph with vector entry points; enter
                         via similarity, then walk edges to pull in the
                         connective tissue.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from embedder import ConceptEmbedder


@dataclass
class Fact:
    text: str
    # Optional triple annotation, used only by the graph layer.
    subject: str | None = None
    relation: str | None = None
    obj: str | None = None


# --- Rung 0: no memory --------------------------------------------------------

class Stateless:
    def remember(self, fact: Fact) -> None:
        pass

    def recall(self, query: str, k: int = 3) -> list[str]:
        return []


# --- Rung 1: the Python list ---------------------------------------------------

class BufferMemory:
    """Conversation-buffer memory with a hard context budget.

    Mirrors "re-send the whole history": once the budget is exceeded,
    the OLDEST items silently drop - strict chronology, no salience.
    RAM only: a restart wipes it.
    """

    def __init__(self, budget_items: int = 10) -> None:
        self.budget = budget_items
        self._items: list[str] = []

    def remember(self, fact: Fact) -> None:
        self._items.append(fact.text)
        if len(self._items) > self.budget:          # context ceiling
            self._items = self._items[-self.budget:]

    def recall(self, query: str, k: int = 3) -> list[str]:
        # Everything still inside the window is "in context".
        return list(self._items)


# --- Rung 2: markdown on disk ----------------------------------------------

class FileMemory:
    """Facts appended to a markdown file; recall is keyword overlap."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("# Agent memory\n", encoding="utf-8")

    def remember(self, fact: Fact) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(f"- {fact.text}\n")

    def recall(self, query: str, k: int = 3) -> list[str]:
        q_words = set(_words(query))
        scored = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("- "):
                continue
            text = line[2:]
            overlap = len(q_words & set(_words(text)))
            if overlap:
                scored.append((overlap, text))
        scored.sort(key=lambda s: -s[0])
        return [text for _, text in scored[:k]]


# --- Rung 3: vector search ---------------------------------------------------

class VectorMemory:
    """Embed facts, persist them, retrieve by cosine similarity."""

    MIN_SCORE = 0.05

    def __init__(self, path: str | Path,
                 embedder: ConceptEmbedder | None = None) -> None:
        self.embedder = embedder or ConceptEmbedder()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._facts: list[Fact] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                self._facts.append(Fact(**json.loads(line)))

    def remember(self, fact: Fact) -> None:
        self._facts.append(fact)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(vars(fact)) + "\n")

    def recall(self, query: str, k: int = 3) -> list[str]:
        q = self.embedder.embed(query)
        scored = [(self.embedder.cosine(q, self.embedder.embed(f.text)), f.text)
                  for f in self._facts]
        scored.sort(key=lambda s: -s[0])
        return [text for score, text in scored[:k] if score > self.MIN_SCORE]


# --- Rung 4: vector entry + graph traversal ------------------------------------

class GraphMemory:
    """Facts as triples in an entity graph, with vector entry points.

    Retrieval enters through similarity (find the entities the query is
    about, plus directly similar facts) and exits through the graph
    (walk edges to collect connected facts). Bridge facts that share no
    vocabulary with the query ride along because they are structurally
    attached. Every node has an embedding: that dual representation is
    what makes multi-hop work without giving up semantic search.
    """

    def __init__(self, path: str | Path,
                 embedder: ConceptEmbedder | None = None,
                 hops: int = 2) -> None:
        self.embedder = embedder or ConceptEmbedder()
        self.hops = hops
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._facts: list[Fact] = []
        self._edges: dict[str, set[str]] = {}
        self._entity_facts: dict[str, set[int]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                self._index(Fact(**json.loads(line)))

    def remember(self, fact: Fact) -> None:
        self._index(fact)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(vars(fact)) + "\n")

    def _index(self, fact: Fact) -> None:
        idx = len(self._facts)
        self._facts.append(fact)
        if fact.subject and fact.obj:
            a, b = _canon(fact.subject), _canon(fact.obj)
            # Same entity across many facts merges into one node.
            self._edges.setdefault(a, set()).add(b)
            self._edges.setdefault(b, set()).add(a)
            self._entity_facts.setdefault(a, set()).add(idx)
            self._entity_facts.setdefault(b, set()).add(idx)

    def recall(self, query: str, k: int = 6) -> list[str]:
        q = self.embedder.embed(query)

        # 1) Vector entry: which entities does the query talk about?
        entity_scores = []
        for entity in self._edges:
            sim = self.embedder.cosine(q, self.embedder.embed(entity))
            if sim > 0.1:
                entity_scores.append((sim, entity))
        entity_scores.sort(key=lambda s: (-s[0], s[1]))
        frontier = {e for _, e in entity_scores[:3]}

        # 2) Graph exit: expand the frontier along edges.
        visited = set(frontier)
        for _ in range(self.hops):
            nxt: set[str] = set()
            for entity in frontier:
                nxt |= self._edges.get(entity, set()) - visited
            visited |= nxt
            frontier = nxt

        # 3) Collect every fact attached to the visited subgraph, plus
        #    the directly most-similar facts (dual index).
        idxs: set[int] = set()
        for entity in visited:
            idxs |= self._entity_facts.get(entity, set())
        direct = [(self.embedder.cosine(q, self.embedder.embed(f.text)), i)
                  for i, f in enumerate(self._facts)]
        direct.sort(key=lambda s: -s[0])
        idxs |= {i for score, i in direct[:2] if score > 0.05}
        return [self._facts[i].text for i in sorted(idxs)[:k]]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _canon(entity: str) -> str:
    return " ".join(_words(entity))
