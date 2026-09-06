from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ENTRY = (
    ROOT.parent
    / "URTracker_unity"
    / "Unity_py_comunicate"
    / "main_test_0814_engineering_small_ab.py"
)


def test_engineering_entry_caps_cpu_threads_and_installs_current_hashes() -> None:
    code = f"""
import importlib.util
import json
spec = importlib.util.spec_from_file_location('engineering_entry', r'{ENTRY}')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._configure_inference_runtime()
module._install_engineering_bridge()
print(json.dumps({{
    'torch_threads': module.torch.get_num_threads(),
    'interop_threads': module.torch.get_num_interop_threads(),
    'omp_threads': module.os.environ['OMP_NUM_THREADS'],
    'mkl_threads': module.os.environ['MKL_NUM_THREADS'],
    'inference_device': module.INFERENCE_DEVICE,
    'cuda_available': module.torch.cuda.is_available(),
    'cuda_initialized': module.torch.cuda.is_initialized(),
    'expected_a': module.legacy_bridge.EXPECTED_A_CHECKPOINT_SHA256,
    'expected_b': module.legacy_bridge.EXPECTED_B_CHECKPOINT_SHA256,
    'engineering_a': module.ENGINEERING_SMALL_A_CHECKPOINT_SHA256,
    'engineering_b': module.ENGINEERING_SMALL_B_CHECKPOINT_SHA256,
}}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT.parent,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result["torch_threads"] == 2
    assert result["interop_threads"] == 1
    assert result["omp_threads"] == "2"
    assert result["mkl_threads"] == "2"
    assert result["inference_device"] == "cuda"
    assert result["cuda_available"] is True
    assert result["cuda_initialized"] is True
    assert result["expected_a"] == result["engineering_a"]
    assert result["expected_b"] == result["engineering_b"]
