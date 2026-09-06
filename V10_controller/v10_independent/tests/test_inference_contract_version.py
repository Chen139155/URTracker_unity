import json

import pytest

from v10_bridge.versions import OBSERVATION_CONTRACT_VERSION
from v10_policy.inference import load_validated_sac
from v10_policy.model_metadata import sha256_file, sha256_mapping


@pytest.mark.parametrize("legacy_version", ["0.2-candidate", "0.3-candidate"])
def test_model_loader_rejects_legacy_action_contract_before_loading_model(
    tmp_path,
    legacy_version,
) -> None:
    model_path = tmp_path / "model.zip"
    model_path.write_bytes(b"not-a-real-model")
    config_path = tmp_path / "config.json"
    config_mapping = {"observation_profile": "multimodal_v1"}
    config_path.write_text(json.dumps(config_mapping), encoding="utf-8")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_sha256": sha256_file(model_path),
                "config_sha256": sha256_mapping(config_mapping),
                "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": "multimodal_v1",
                "action_contract_version": legacy_version,
                "action_profile": "kd_v1",
                "deterministic_inference": True,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="action contract version"):
        load_validated_sac(
            model_path=model_path,
            metadata_path=metadata_path,
            expected_observation_profile="multimodal_v1",
            expected_action_profile="kd_v1",
            config_path=config_path,
        )
