"""The size-only grid must match the HF processor, and the check must fail when the rule is broken.

The grid rule under test is profile/hooks/size_only.py, the same function the render-server stub uses.
Model revisions are pinned so the reference processor cannot change under the same commit.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "profile" / "grid_check.py"
MODELS = {
    "Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "Qwen/Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203",
}
N = 60
FIXED = 11
# Aspect ratio above 200: HF raises, and the size-only rule must raise the same error.
EXPECTED_ERRORS = [[5, 2022], [8000, 39], [39, 8000]]


def check(model: str, tmp_path: Path, *extra: str) -> tuple[int, dict]:
    out = tmp_path / "grid.json"
    proc = subprocess.run([sys.executable, str(SCRIPT), "--model", model, "--revision", MODELS[model],
                           "--n", str(N), "--out", str(out), *extra],
                          capture_output=True, text=True, timeout=600)
    assert out.exists(), proc.stderr[-3000:]
    return proc.returncode, json.loads(out.read_text())


@pytest.mark.parametrize("model", MODELS)
def test_size_only_grid_matches_hf(model, tmp_path):
    code, result = check(model, tmp_path)
    assert code == 0
    assert result["sizes"] == N + FIXED
    assert result["mismatches"] == []
    assert result["error_sizes"] == EXPECTED_ERRORS


@pytest.mark.parametrize("model", MODELS)
def test_broken_rule_is_caught(model, tmp_path):
    code, result = check(model, tmp_path, "--mutate")
    assert code == 1
    assert len(result["mismatches"]) > N // 2
