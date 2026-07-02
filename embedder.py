"""A tiny concept embedder standing in for a real embedding model.

Real vector memories embed text with a neural encoder so that synonyms
land near each other. To keep this repo offline and dependency-light,
we approximate that with a hand-built synonym lexicon: every word maps
to a concept id, and a sentence embeds as a normalized bag-of-concepts
vector. Synonyms ("outage", "down", "crashed") share a concept, so
cosine similarity behaves the way a learned embedding would on this
demo's vocabulary — which is exactly the property flat keyword search
lacks.
"""

from __future__ import annotations

import re

import numpy as np

# concept -> surface forms. Anything not listed becomes its own concept.
CONCEPTS: dict[str, list[str]] = {
    "outage": ["outage", "down", "downtime", "crashed", "offline", "failed",
               "failure", "broke"],
    "database": ["database", "postgresql", "postgres", "db"],
    "project": ["project", "initiative", "workstream"],
    "person_alice": ["alice"],
    "person_bob": ["bob"],
    "atlas": ["atlas"],
    "tuesday": ["tuesday"],
    "lead": ["leads", "lead", "manages", "runs", "heads"],
    "use": ["uses", "use", "depends", "runs-on", "built"],
    "affect": ["affected", "affect", "impacted", "impact"],
    "prefer": ["prefers", "prefer", "likes"],
    "summary": ["summary", "summaries", "brief", "briefs"],
    "marketing": ["marketing", "campaign", "campaigns"],
    "budget": ["budget", "spend", "cost"],
}

_WORD_TO_CONCEPT = {w: c for c, words in CONCEPTS.items() for w in words}
_STOP = {"the", "a", "an", "on", "of", "is", "was", "were", "by", "to", "in",
         "and", "or", "for", "with", "did", "do", "does", "s", "what", "which",
         "who", "how", "went", "it", "that", "this", "my", "her", "his"}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class ConceptEmbedder:
    """Maps text to a dense vector over the concept vocabulary."""

    def __init__(self) -> None:
        self._index: dict[str, int] = {}

    def _concept_id(self, token: str) -> str:
        return _WORD_TO_CONCEPT.get(token, token)

    def embed(self, text: str) -> np.ndarray:
        concepts = [self._concept_id(t) for t in _tokens(text)]
        for c in concepts:
            self._index.setdefault(c, len(self._index))
        vec = np.zeros(max(len(self._index), 1))
        for c in concepts:
            vec[self._index[c]] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        size = max(len(a), len(b))
        a = np.pad(a, (0, size - len(a)))
        b = np.pad(b, (0, size - len(b)))
        return float(np.dot(a, b))
