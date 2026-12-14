"""Voice library on disk: data/voices/<id>/profile.json."""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from rvau.config import AppPaths
from rvau.profiles.schema import VoiceProfile

PROFILE_FILE = "profile.json"


class ProfileNotFound(KeyError):
    pass


class ProfileStore:
    """Thread-safe CRUD. Writes are atomic (tmp file + rename)."""

    def __init__(self, paths: AppPaths | None = None) -> None:
        self.paths = paths or AppPaths.default()
        self.paths.voices.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def dir_for(self, profile_id: str) -> Path:
        d = (self.paths.voices / profile_id).resolve()
        if d.parent != self.paths.voices.resolve():
            raise ValueError(f"profile id escapes the library: {profile_id!r}")
        return d

    def exists(self, profile_id: str) -> bool:
        return (self.dir_for(profile_id) / PROFILE_FILE).is_file()

    def load(self, profile_id: str) -> VoiceProfile:
        path = self.dir_for(profile_id) / PROFILE_FILE
        if not path.is_file():
            raise ProfileNotFound(profile_id)
        return VoiceProfile.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, profile: VoiceProfile) -> None:
        with self._lock:
            profile.touch()
            d = self.dir_for(profile.id)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / (PROFILE_FILE + ".tmp")
            tmp.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
            tmp.replace(d / PROFILE_FILE)

    @contextmanager
    def edit(self, profile_id: str) -> Iterator[VoiceProfile]:
        """Load-modify-save under the store lock."""
        with self._lock:
            prof = self.load(profile_id)
            yield prof
            self.save(prof)

    def list(self) -> list[VoiceProfile]:
        out: list[VoiceProfile] = []
        for d in sorted(self.paths.voices.iterdir()):
            f = d / PROFILE_FILE
            if not f.is_file():
                continue
            try:
                out.append(VoiceProfile.model_validate_json(f.read_text(encoding="utf-8")))
            except (ValidationError, json.JSONDecodeError, OSError):
                continue  # a half-written or foreign folder must not break the library
        return out

    def delete(self, profile_id: str) -> None:
        with self._lock:
            d = self.dir_for(profile_id)
            if d.is_dir():
                shutil.rmtree(d)
