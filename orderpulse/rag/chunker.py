"""Day 11: split policy Markdown files into one chunk per clause."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADER = re.compile(r"^##\s+([A-Z]+-[A-Z]*-?\d+(?:\.\d+)?)\s+(.+?)\s*$")
CAP = re.compile(r"^max_credit_inr:\s*(\d+)\s*$")


@dataclass(frozen=True)
class PolicyChunk:
    """One policy clause plus the metadata used for filtering."""

    clause_id: str
    section: str
    title: str
    text: str
    max_credit_inr: int | None


def _emit(chunks: list[PolicyChunk], head: tuple[str, str] | None,
          body: list[str], cap: int | None, section: str) -> None:
    if head is not None:
        chunks.append(PolicyChunk(head[0], section, head[1], " ".join(body).strip(), cap))


def parse_policy_file(path: Path) -> list[PolicyChunk]:
    """Parse '## ID  Title' blocks; section comes from the file name (01_refunds -> refunds)."""
    section = re.sub(r"^\d+_", "", path.stem)
    chunks: list[PolicyChunk] = []
    head: tuple[str, str] | None = None
    body: list[str] = []
    cap: int | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = HEADER.match(line)
        if m:
            _emit(chunks, head, body, cap, section)
            head, body, cap = (m.group(1), m.group(2)), [], None
        elif (c := CAP.match(line.strip())):
            cap = int(c.group(1))
        elif head is not None and line.strip() and not line.startswith("#"):
            body.append(line.strip())
    _emit(chunks, head, body, cap, section)
    return chunks


def load_all_chunks(policy_dir: str | Path = "data/policies") -> list[PolicyChunk]:
    """All clauses from all files; raises if a clause id appears twice."""
    chunks = [c for p in sorted(Path(policy_dir).glob("*.md")) for c in parse_policy_file(p)]
    ids = [c.clause_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate clause ids in policy files")
    return chunks