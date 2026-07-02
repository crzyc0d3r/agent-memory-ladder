"""The shared story every memory layer is tested against.

Key facts (stored EARLY, so context-window truncation hurts):
- Alice leads Project Atlas.
- Atlas runs on a PostgreSQL cluster.        <- the "bridge" fact
- The PostgreSQL cluster went down on Tuesday.
- The user's name is Sarah and she works at Acme.

The multi-hop question "Was Alice's project affected by Tuesday's
outage?" needs all three Atlas facts. The bridge fact mentions neither
Alice nor Tuesday, so keyword and flat vector retrieval both miss it;
only relationship traversal pulls it in.
"""

from __future__ import annotations

from layers import Fact

FACT_ALICE = Fact("Alice leads Project Atlas.",
                  "Alice", "leads", "Project Atlas")
FACT_BRIDGE = Fact("Atlas runs on a PostgreSQL cluster.",
                   "Project Atlas", "uses", "PostgreSQL")
FACT_OUTAGE = Fact("The PostgreSQL cluster went down on Tuesday.",
                   "PostgreSQL", "went down on", "Tuesday")
FACT_SARAH = Fact("The user's name is Sarah and she works at Acme.",
                  "Sarah", "works at", "Acme")
FACT_PREFS = Fact("Alice prefers executive summaries in reports.",
                  "Alice", "prefers", "executive summaries")
FACT_BOB = Fact("Bob leads the marketing project Beacon.",
                "Bob", "leads", "Beacon")


def small_corpus() -> list[Fact]:
    """A short session: everything fits in the context window."""
    return [
        Fact("The user has 4 apples."),
        Fact("The kitchen light is broken."),
        Fact("It is raining today."),
    ]


def large_corpus() -> list[Fact]:
    """Months of accumulated memory: key facts early, then filler."""
    facts = [FACT_ALICE, FACT_BRIDGE, FACT_OUTAGE, FACT_SARAH,
             FACT_PREFS, FACT_BOB]
    for i in range(24):
        facts.append(Fact(f"Note {i}: weekly sync moved to room {100 + i}."))
    return facts


# (name, query, facts that MUST be recalled, corpus, k)
TESTS = [
    ("multi-turn recall",
     "The user ate one apple; how many apples remain?",
     ["The user has 4 apples."],
     "small", 5),
    ("long-horizon recall",
     "What is the user's name?",
     [FACT_SARAH.text],
     "large", 3),
    ("survives restart",
     "What is the user's name?",
     [FACT_SARAH.text],
     "restart", 3),
    ("synonym retrieval",
     "Did we have any downtime incidents recently?",
     [FACT_OUTAGE.text],
     "large", 3),
    ("multi-hop question",
     "Was Alice's project affected by Tuesday's outage?",
     [FACT_ALICE.text, FACT_BRIDGE.text, FACT_OUTAGE.text],
     "large", 6),
]
