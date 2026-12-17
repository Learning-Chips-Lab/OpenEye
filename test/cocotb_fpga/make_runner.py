# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Run `make run_isolated` for a test case, with one simulation per layer in parallel.

Every case works in its own copy of the RTL, the Python package and the testbench. The generated
headers of the cases do not collide, so they can run in parallel too, e.g. `pytest -n 24`, and
the files in hdl/ and test/cocotb_fpga/ are not touched.
"""

import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "KERNEL_SIZE_X": 3,
    "KERNEL_SIZE_Y": 3,
    "DMA_BITWIDTH": 64,
    "SPARSITY_EN": 0,
    "STRIDE": 1,
    "BUFFER_WIDTH_IACT": 17,
    "BUFFER_WIDTH_PSUM": 19,
    "BUFFER_WIDTH_WGHT": 19,
    "QUANT_AMOUNT": 64,
    "OPENEYE_BIAS_STEP": 1000,
    "LOGGER_LEVEL": 20,
    "WAVES": 0,
}


def _create_workspace(path):
    """Copy what `make` needs, with the same relative paths as in the repository."""
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info", "sim_build*")
    for name in ("hdl", "src"):
        shutil.copytree(REPO / name, path / name, ignore=ignore)
    tests = path / "test" / "cocotb_fpga"
    tests.mkdir(parents=True)
    source = REPO / "test" / "cocotb_fpga"
    for file in (source / "Makefile", source / "regmap.yaml", *source.glob("*.py")):
        shutil.copy(file, tests)
    return tests


def run_make(tmp_path, target="run_isolated", **settings):
    """Run `make <target>` and return (exit code, log). `run` simulates the whole net in one go."""
    workspace = tmp_path / "workspace"
    cwd = _create_workspace(workspace)
    args = [f"{name}={value}" for name, value in (DEFAULTS | settings).items()]
    python_path = os.pathsep.join(filter(None, [str(workspace / "src"), os.environ.get("PYTHONPATH")]))
    env = os.environ | {"PWD": str(cwd), "PYTHONPATH": python_path}  # PWD for tools that read it; the Makefile itself uses $(CURDIR)
    result = subprocess.run(["make", target, *args], cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode == 0:
        shutil.rmtree(workspace)  # kept after a failure: runs/<layer>/sim.log
    return result.returncode, result.stdout + result.stderr


def check_isolated(tmp_path, **settings):
    """Run `make run_isolated`; every layer must pass, including the checks of all PEs."""
    returncode, log = run_make(tmp_path, **settings)
    failed = "\n".join(line for line in log.splitlines() if line.startswith("[FAIL]"))
    assert returncode == 0, f"{failed}\nFiles: {tmp_path / 'workspace'}\n{log[-5000:]}"
    # The PE checks must have run; they only warn about layers they do not cover.
    passed = [line for line in log.splitlines() if line.startswith("[PASS]")]
    assert passed and log.count("PE psum check: layer") >= len(passed)
    assert "is not covered, skipping" not in log and "no valid pass schedule" not in log
