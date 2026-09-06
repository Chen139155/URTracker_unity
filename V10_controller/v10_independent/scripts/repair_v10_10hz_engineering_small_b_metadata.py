"""One-time metadata repair; network and optimizer tensors remain unchanged."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)


CHECKPOINT = (
    ROOT
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_B_20260814"
    / "engineering_small_B_10hz.checkpoint.pt"
)
EXPECTED_OLD_SHA256 = "d8fb4224732ef640cebdce57c7490d70d046f7db467100f4649f66199b25b552"
SOURCE_REPLAY_SHA256 = "88c05938ac9d6a374a286baf3a9cefbcb9c997938c0d07eb1e0b9b9ef4577f80"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    if _sha256(CHECKPOINT) != EXPECTED_OLD_SHA256:
        raise RuntimeError("checkpoint no longer matches the pre-repair artifact")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    tensor_snapshot = {
        module: {key: value.clone() for key, value in payload["learner"][module].items()}
        for module in ("actor", "tracking_critics", "therapeutic_critics")
    }
    payload.update(
        {
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "source_replay_sha256": SOURCE_REPLAY_SHA256,
        }
    )
    temporary = CHECKPOINT.with_suffix(".metadata-repair.tmp")
    torch.save(payload, temporary)
    repaired = torch.load(temporary, map_location="cpu", weights_only=False)
    unchanged = all(
        torch.equal(value, repaired["learner"][module][key])
        for module, state in tensor_snapshot.items()
        for key, value in state.items()
    )
    if not unchanged:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("metadata repair changed an inference tensor")
    temporary.replace(CHECKPOINT)
    print(_sha256(CHECKPOINT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
