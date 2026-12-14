"""Voice-use consent record stored with every voice profile.

RVAU only builds profiles from the user's own voice or a voice they are
authorised to use. The import flow (CLI and UI) requires an explicit
acknowledgement, and this record travels with the profile so the UI can
show it and an exported profile carries its provenance.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from rvau import __version__

Relationship = Literal["self", "authorized"]

CONSENT_STATEMENTS: dict[Relationship, str] = {
    "self": "This is my own voice.",
    "authorized": ("I have the explicit permission of the person whose voice this is to "
                   "create and use a voice model of it, and I will not use it to deceive, "
                   "impersonate, or harm anyone."),
}


@dataclass
class SourceRecord:
    filename: str
    fingerprint: str
    size_bytes: int
    duration_s: float


@dataclass
class ConsentRecord:
    relationship: Relationship
    statement: str
    acknowledged_at: str
    voice_owner: str | None = None   # name of the person, for "authorized"
    app_version: str = __version__
    sources: list[SourceRecord] = field(default_factory=list)

    @classmethod
    def acknowledge(cls, relationship: Relationship, voice_owner: str | None = None) -> ConsentRecord:
        if relationship not in CONSENT_STATEMENTS:
            raise ValueError(f"relationship must be one of {list(CONSENT_STATEMENTS)}")
        if relationship == "authorized" and not (voice_owner and voice_owner.strip()):
            raise ValueError("Name the person who authorised use of their voice.")
        return cls(relationship=relationship, statement=CONSENT_STATEMENTS[relationship],
                   acknowledged_at=datetime.now(UTC).isoformat(timespec="seconds"),
                   voice_owner=voice_owner.strip() if voice_owner else None)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> ConsentRecord:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["sources"] = [SourceRecord(**s) for s in raw.get("sources", [])]
        return cls(**raw)
