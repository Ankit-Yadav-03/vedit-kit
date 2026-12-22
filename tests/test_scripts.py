"""Pytest wrappers that execute the standalone test scripts unmodified.

Each script is still the source of truth and its output/exit code is what is asserted here.
The scripts share projects/.active, so they must run serially (pytest's default).
"""
import subprocess
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parent.parent

SCRIPTS = [
    "transition_timing.py",
    "capability_registry.py",
    "reference_ground_truth.py",
    "failure_cases.py",
    "transition_gallery.py",
    "smoke_test.py",
    "omni_probe.py",
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_script(script):
    proc = subprocess.run(
        [sys.executable, str(KIT / "tests" / script)],
        capture_output=True, text=True, cwd=KIT,
    )
    out = proc.stdout + proc.stderr
    if script == "omni_probe.py" and proc.returncode == 0 and out.lstrip().startswith("skipped:"):
        pytest.skip(out.strip().splitlines()[0])
    assert proc.returncode == 0, f"{script} exited {proc.returncode}\n{out[-4000:]}"
