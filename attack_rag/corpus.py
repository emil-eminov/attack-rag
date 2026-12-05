"""Load MITRE ATT&CK Enterprise techniques from a STIX 2.1 bundle and chunk them."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ATTACK_VERSION = "20.1"
ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
    f"enterprise-attack/enterprise-attack-{ATTACK_VERSION}.json"
)

_CITATION = re.compile(r"\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_CODE = re.compile(r"<code>|</code>")
_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    """Strip ATT&CK markup: citations, markdown links (keep the label), <code> tags."""
    text = _CITATION.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _CODE.sub("", text)
    return _SPACE.sub(" ", text).strip()


@dataclass(frozen=True)
class Technique:
    tid: str  # e.g. T1055.011
    name: str
    tactics: tuple[str, ...]
    description: str
    stix_id: str

    @property
    def parent(self) -> str:
        return self.tid.split(".")[0]

    @property
    def url(self) -> str:
        return "https://attack.mitre.org/techniques/" + self.tid.replace(".", "/") + "/"


@dataclass(frozen=True)
class Chunk:
    tid: str
    text: str  # what gets indexed; carries the technique header for context


@dataclass(frozen=True)
class Procedure:
    """A real-world 'uses' example. Held out from the index and used as eval queries."""

    tid: str
    text: str


def _active(o: dict) -> bool:
    return not o.get("revoked") and not o.get("x_mitre_deprecated")


def _attack_id(o: dict) -> str | None:
    for ref in o.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id")
    return None


def download(dest: str | Path, url: str = ATTACK_URL) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest


def load(bundle_path: str | Path) -> tuple[list[Technique], list[Procedure]]:
    """Return active techniques and the procedure examples that point at them."""
    objects = json.loads(Path(bundle_path).read_text(encoding="utf-8"))["objects"]
    techniques: dict[str, Technique] = {}
    for o in objects:
        if o.get("type") != "attack-pattern" or not _active(o):
            continue
        tid = _attack_id(o)
        if not tid:
            continue
        tactics = tuple(p["phase_name"] for p in o.get("kill_chain_phases", []))
        techniques[o["id"]] = Technique(
            tid=tid,
            name=o["name"],
            tactics=tactics,
            description=clean(o.get("description", "")),
            stix_id=o["id"],
        )

    procedures = []
    for o in objects:
        if (
            o.get("type") == "relationship"
            and o.get("relationship_type") == "uses"
            and _active(o)
            and o.get("target_ref") in techniques
            and o.get("description")
        ):
            text = clean(o["description"])
            if len(text.split()) >= 5:
                procedures.append(Procedure(techniques[o["target_ref"]].tid, text))

    return sorted(techniques.values(), key=lambda t: t.tid), procedures


def chunk(techniques: list[Technique], words: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split each technique into overlapping word windows.

    Every chunk starts with the technique ID, name and tactics, so a chunk
    retrieved on its own still says which technique it belongs to.
    """
    if overlap >= words:
        raise ValueError("overlap must be smaller than chunk size")
    chunks = []
    for t in techniques:
        header = f"{t.tid} {t.name} (tactics: {', '.join(t.tactics) or 'none'})."
        tokens = t.description.split()
        step = words - overlap
        for start in range(0, max(len(tokens), 1), step):
            piece = " ".join(tokens[start : start + words])
            chunks.append(Chunk(t.tid, f"{header} {piece}".strip()))
            if start + words >= len(tokens):
                break
    return chunks
