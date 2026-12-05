"""Answer generation with a citation guard.

The model sees only the retrieved techniques and must cite them as [T1234] or
[T1234.001]. Every cited ID is then checked against what was actually
retrieved: an ID the model was never shown is an unsupported citation and is
flagged, because it usually means the model answered from memory instead of
from the context.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol

from .corpus import Technique
from .retrieve import Hit, Retriever, tokenize

CITE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
DEFAULT_LLM = "claude-haiku-5-5"

SYSTEM = (
    "You help security analysts map observed activity to MITRE ATT&CK techniques. "
    "Answer ONLY from the numbered context. Cite every technique you mention by its ID in "
    "square brackets, for example [T1621]. If the context does not cover the question, say "
    "so plainly instead of guessing. Be concise: a short answer, then the most likely "
    "techniques with one line each on why they fit."
)


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    """Claude via the official SDK. Needs ANTHROPIC_API_KEY and the [llm] extra."""

    def __init__(self, model: str | None = None, max_tokens: int = 600):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - depends on optional install
            raise RuntimeError("LLM answers need: pip install 'attack-rag[llm]'") from e
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("ATTACK_RAG_MODEL", DEFAULT_LLM)
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - network
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    cited: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    mode: str = "llm"

    @property
    def grounded(self) -> bool:
        return bool(self.cited) and not self.unsupported


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] {h.text}" for i, h in enumerate(hits, start=1)]
    return "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def check_citations(text: str, hits: list[Hit]) -> tuple[list[str], list[str]]:
    """Return (cited IDs in order of first mention, cited IDs not in the context)."""
    allowed = {h.tid for h in hits}
    cited = list(dict.fromkeys(CITE.findall(text)))
    return cited, [c for c in cited if c not in allowed]


def _best_sentence(text: str, query: str) -> str:
    body = text.split(". ", 1)[1] if ". " in text else text  # drop the chunk header
    sentences = re.split(r"(?<=[.!?])\s+", body)
    q = set(tokenize(query))
    return max(sentences, key=lambda s: len(q & set(tokenize(s))), default=body).strip()


def extractive(question: str, hits: list[Hit], names: dict[str, str]) -> str:
    """No-LLM fallback: the top techniques and the sentence that best matches the question."""
    if not hits:
        return "No matching ATT&CK techniques found."
    lines = ["Most likely ATT&CK techniques (extractive mode, no LLM):"]
    for h in hits:
        lines.append(f"- [{h.tid}] {names.get(h.tid, '')}: {_best_sentence(h.text, question)}")
    return "\n".join(lines)


class Answerer:
    def __init__(self, retriever: Retriever, techniques: list[Technique], llm: LLM | None = None, k: int = 5):
        self.retriever, self.llm, self.k = retriever, llm, k
        self.names = {t.tid: t.name for t in techniques}

    def ask(self, question: str) -> Answer:
        hits = self.retriever.search(question, self.k)
        if self.llm is None:
            text, mode = extractive(question, hits, self.names), "extractive"
        else:
            text, mode = self.llm.complete(SYSTEM, build_prompt(question, hits)), "llm"
        cited, unsupported = check_citations(text, hits)
        return Answer(question, text, hits, cited, unsupported, mode)
