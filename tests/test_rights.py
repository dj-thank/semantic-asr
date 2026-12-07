"""Fail-closed data rights registry (moved from the archived lineage contract tests)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from semantic_asr import cli
from semantic_asr.rights import RightsRecord, RightsRegistry

ROOT = Path(__file__).resolve().parents[1]


def rights_record(asset_id: str = "fixture-rights", **changes: Any) -> RightsRecord:
    payload: dict[str, Any] = {
        "asset_id": asset_id,
        "source_name": "Fixture",
        "source_url": "https://example.invalid/source",
        "version": "revision-1",
        "license_name": "Fixture licence",
        "license_url": "https://example.invalid/license",
        "train": "allow",
        "derive_features": "allow",
        "redistribute_raw": "deny",
        "export_speaker_id": "deny",
        "attribution": "Fixture",
        "reviewed_at": "2026-09-11",
        "evaluate": "allow",
        "publish_text": "allow",
        "publish_features": "allow",
        "publish_weights": "review",
        "redistribute_audio": "deny",
        "acquired_at": "2026-09-10",
        "license_text_sha256": "f" * 64,
        "consent_record": "consent-fixture-v1",
    }
    payload.update(changes)
    return RightsRecord(**payload)


def test_rights_registry_is_operation_specific_and_digest_stable() -> None:
    primary = rights_record()
    secondary = rights_record("secondary", publish_weights="allow")
    first = RightsRegistry([primary, secondary])
    second = RightsRegistry([secondary, primary])
    assert first.digest == second.digest
    assert len(first.digest) == 64
    assert first.require("fixture-rights", "evaluate") == primary
    with pytest.raises(PermissionError, match="review"):
        first.require("fixture-rights", "publish_weights")
    with pytest.raises(PermissionError, match="deny"):
        first.require("fixture-rights", "redistribute_audio")


def test_declared_rights_registry_digest_is_verified(tmp_path: Path) -> None:
    registry = RightsRegistry([rights_record()])
    source = tmp_path / "rights-v2.json"
    payload = registry.as_dict()
    payload["registryDigest"] = "0" * 64
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="digest does not match"):
        RightsRegistry.load(source)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda payload: payload["assets"][0].__setitem__("assetId", 7), "assetId"),
        (lambda payload: payload["assets"][0].pop("evaluate"), "evaluate is required"),
        (
            lambda payload: payload["assets"][0].__setitem__("unexpected", True),
            "unknown rights asset field",
        ),
        (lambda payload: payload.__setitem__("schemaVersion", "3.0.0"), "unsupported"),
    ),
)
def test_v2_rights_loader_rejects_coercion_missing_fields_and_unknowns(
    tmp_path: Path,
    mutation: Any,
    message: str,
) -> None:
    payload = RightsRegistry([rights_record()]).as_dict()
    mutation(payload)
    source = tmp_path / "rights-v2.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        RightsRegistry.load(source)


def test_rights_registry_rejects_empty_asset_set() -> None:
    with pytest.raises(ValueError, match="at least one asset"):
        RightsRegistry([])


def test_legacy_rights_registry_migrates_missing_operations_to_review(tmp_path: Path) -> None:
    source = tmp_path / "rights-v1.json"
    source.write_text(
        json.dumps(
            {
                "schemaVersion": "1.0.0",
                "assets": [
                    {
                        "assetId": "legacy",
                        "sourceName": "Legacy",
                        "sourceUrl": "https://example.invalid/source",
                        "version": "1",
                        "licenseName": "Legacy",
                        "licenseUrl": "https://example.invalid/license",
                        "train": "allow",
                        "deriveFeatures": "allow",
                        "redistributeRaw": "deny",
                        "exportSpeakerId": "deny",
                        "attribution": "Legacy",
                        "reviewedAt": "2026-08-29",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    registry = RightsRegistry.load(source)
    record = registry.records["legacy"]
    assert record.permission("evaluate") == "review"
    assert record.permission("redistribute_audio") == "deny"
    assert record.acquired_at == "2026-08-29"
    with pytest.raises(PermissionError, match="review"):
        registry.require("legacy", "publish_text")


def test_example_registry_validates_and_denies_unreviewed_use(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    example = ROOT / "data" / "rights_registry.example.json"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_rights_registry.py"), str(example)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    registry = RightsRegistry.load(example)
    with pytest.raises(PermissionError, match="review"):
        registry.require("jmdict-current", "train")


def test_cli_rights_allows_only_explicit_permission(tmp_path: Path, capsys) -> None:
    source = tmp_path / "rights.json"
    source.write_text(json.dumps(RightsRegistry([rights_record()]).as_dict()), encoding="utf-8")
    assert cli.main(["rights", str(source), "fixture-rights", "evaluate"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "allowed"
    assert cli.main(["rights", str(source), "fixture-rights", "publish_weights"]) == 2
    assert "review" in capsys.readouterr().err
    assert cli.main(["rights", str(source), "missing", "evaluate"]) == 2
