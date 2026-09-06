"""Model/config identity required before deployment accepts a policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_mapping(mapping: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        mapping, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ModelMetadata:
    model_sha256: str
    config_sha256: str
    observation_contract_version: str
    observation_profile: str
    action_contract_version: str
    action_profile: str
    deterministic_inference: bool
    exported_at_utc: str

    @classmethod
    def create(
        cls,
        *,
        model_path: str | Path,
        config: Mapping[str, Any],
        observation_contract_version: str,
        observation_profile: str,
        action_contract_version: str,
        action_profile: str,
    ) -> "ModelMetadata":
        return cls(
            model_sha256=sha256_file(model_path),
            config_sha256=sha256_mapping(config),
            observation_contract_version=observation_contract_version,
            observation_profile=observation_profile,
            action_contract_version=action_contract_version,
            action_profile=action_profile,
            deterministic_inference=True,
            exported_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
