"""The size-only grid must match the HF processor, and the check must fail when the rule is broken."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "profile" / "grid_check.py"
MODELS = ["Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen3-VL-2B-Instruct"]


def check(model: str, tmp_path: Path, *extra: str) -> tuple[int, dict]:
    out = tmp_path / "grid.json"
    proc = subprocess.run([sys.executable, str(SCRIPT), "--model", model, "--n", "60", "--out", str(out), *extra],
                          capture_output=True, text=True, timeout=600)
    assert out.exists(), proc.stderr[-2000:]
    return proc.returncode, json.loads(out.read_text())


@pytest.mark.parametrize("model", MODELS)
def test_size_only_grid_matches_hf(model, tmp_path):
    code, result = check(model, tmp_path)
    assert code == 0
    assert result["mismatches"] == []
    # The aspect-ratio edge cases must reach the error path on both sides.
    assert result["same_error"] > 0


@pytest.mark.parametrize("model", MODELS)
def test_broken_rule_is_caught(model, tmp_path):
    code, result = check(model, tmp_path, "--mutate")
    assert code == 1
    assert result["mismatches"]
