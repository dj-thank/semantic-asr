"""Resolve a model reference to an exactly pinned, path-free identity."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..revisions import resolve_hugging_face_revision, verify_artifact_sha256
from .base import looks_like_absolute_path

__all__ = ["PinnedModel", "package_version", "pin_model", "runtime_versions"]


@dataclass(frozen=True, slots=True)
class PinnedModel:
    """``name`` goes into provenance; ``load_from`` is what the runtime opens."""

    name: str
    load_from: str
    revision: str | None
    artifact_sha256: str | None

    @property
    def local(self) -> bool:
        return self.artifact_sha256 is not None


def pin_model(
    model: str | Path,
    *,
    revision: str | None = None,
    artifact_sha256: str | None = None,
    known_revisions: Mapping[str, str] | None = None,
    identifier: str = "model artifact",
) -> PinnedModel:
    """Pin a Hub model by commit or a local artifact by verified SHA-256.

    A local file or directory must come with ``artifact_sha256`` (verified here,
    before any runtime loads it) and cannot claim a Hub revision. A Hub id needs
    an exact commit, either explicit or from ``known_revisions``. Provenance keeps
    only the artifact's base name, never its absolute path.
    """

    source = Path(model).expanduser()
    if source.exists():
        if revision is not None:
            raise ValueError("a local model artifact cannot claim a Hub revision")
        if artifact_sha256 is None:
            raise ValueError(f"a local {identifier} requires its SHA-256 (artifact_sha256)")
        digest = verify_artifact_sha256(source, artifact_sha256, identifier=identifier)
        return PinnedModel(
            name=source.resolve().name,
            load_from=str(source.resolve()),
            revision=None,
            artifact_sha256=digest,
        )
    if artifact_sha256 is not None:
        raise ValueError(f"artifact_sha256 needs an existing local {identifier}")
    name = str(model)
    if looks_like_absolute_path(name):
        raise FileNotFoundError(name)
    pinned = resolve_hugging_face_revision(name, revision, known_revisions or {})
    return PinnedModel(name=name, load_from=name, revision=pinned, artifact_sha256=None)


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def runtime_versions(*names: str) -> str:
    """``"pkg==1.2;other==3.4"`` (``unknown`` for packages without metadata)."""

    return ";".join(f"{name}=={package_version(name) or 'unknown'}" for name in names)
