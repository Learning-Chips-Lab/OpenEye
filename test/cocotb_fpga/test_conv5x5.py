# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Conv layers with 5x5 weight kernels.

Every kernel column needs its own PE row. With 3 PE rows per cluster a 5x5 kernel spans two
cluster rows, so at least CLUSTER_ROWS=2 is needed. A third row has no partner and stays unused.
The tests use `make run`, which checks the operands and partial sums of all PEs and the final
results. They run one after the other, because `make run` regenerates the headers.
"""

import os
import subprocess
from pathlib import Path

import pytest

SINGLE, STACK, POOL = "Convolution_Single", "Convolution_Stack", "Conv_Pool_Conv"

# layer, input x, input y, filters, input channels, further settings
CASES = [
    pytest.param(SINGLE, 4, 4, 4, 4, {}, id="narrower_than_kernel"),
    pytest.param(SINGLE, 4, 4, 8, 4, {}, id="two_kernels_per_pass"),
    pytest.param(SINGLE, 8, 8, 4, 1, {}, id="one_channel"),
    pytest.param(SINGLE, 13, 7, 12, 6, {}, id="odd_size"),
    pytest.param(SINGLE, 12, 8, 8, 4, {"DMA_BITWIDTH": 32}, id="dma32"),
    pytest.param(SINGLE, 16, 8, 8, 4, {"QUANTIZE_OUTPUT": 1, "OPENEYE_VARY_QUANT": 1}, id="quantized_output"),
    pytest.param(SINGLE, 8, 8, 16, 4, {"BUFFER_WIDTH_PSUM": 5}, id="tiles"),
    pytest.param(STACK, 8, 8, 8, 4, {}, id="two_layers"),
    pytest.param(POOL, 8, 8, 8, 4, {}, id="pooling"),
]


def _run(tmp_path, **settings):
    """Run `make run` and return (exit code, log)."""
    defaults = {
        "KERNEL_SIZE_X": 5,
        "KERNEL_SIZE_Y": 5,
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
        "SIM_BUILD_DIR": tmp_path / "sim_build",
        "COCOTB_RESULTS_FILE": tmp_path / "results.xml",
    }
    args = [f"{name}={value}" for name, value in (defaults | settings).items()]
    cwd = Path(__file__).resolve().parent
    env = os.environ | {"PWD": str(cwd)}  # the Makefile builds its paths from $PWD
    result = subprocess.run(["make", "run", *args], cwd=cwd, env=env, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


def _make_run(tmp_path, **settings):
    returncode, log = _run(tmp_path, **settings)
    assert returncode == 0, log[-5000:]
    # The PE checks must have run; they only warn about layers they do not cover.
    assert "PE psum check: layer" in log
    assert "is not covered, skipping" not in log and "no valid pass schedule" not in log


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("layer,size_x,size_y,filters,channels,settings", CASES)
def test_conv5x5(tmp_path, columns, layer, size_x, size_y, filters, channels, settings):
    _make_run(
        tmp_path,
        LAYER=layer,
        CLUSTER_COLUMNS=columns,
        CLUSTER_ROWS=2,
        INPUT_SIZE_X=size_x,
        INPUT_SIZE_Y=size_y,
        NUM_FILTERS=filters,
        INPUT_CHANNELS=channels,
        **settings,
    )


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("layer,size_x,size_y,settings", [
    (SINGLE, 8, 8, {}),
    (SINGLE, 13, 7, {}),
    (SINGLE, 12, 8, {"QUANTIZE_OUTPUT": 1, "OPENEYE_VARY_QUANT": 1}),
    (STACK, 16, 16, {}),
    (POOL, 24, 16, {}),
])
def test_conv5x5_stride2(tmp_path, columns, layer, size_x, size_y, settings):
    """The psum buffer is read in whole packages; the columns beyond the output width must be dropped."""
    _make_run(
        tmp_path,
        LAYER=layer,
        CLUSTER_COLUMNS=columns,
        CLUSTER_ROWS=2,
        STRIDE=2,
        INPUT_SIZE_X=size_x,
        INPUT_SIZE_Y=size_y,
        NUM_FILTERS=8,
        INPUT_CHANNELS=4,
        **settings,
    )


@pytest.mark.parametrize("stride,size_x", [(1, 12), (2, 24)])
def test_conv5x5_odd_number_of_packages(tmp_path, stride, size_x):
    """12 output columns need three packages on 2x4; the read-out covers four (16 columns)."""
    _make_run(
        tmp_path,
        LAYER=POOL,
        CLUSTER_COLUMNS=2,
        CLUSTER_ROWS=4,
        STRIDE=stride,
        INPUT_SIZE_X=size_x,
        INPUT_SIZE_Y=8 * stride,
        NUM_FILTERS=8,
        INPUT_CHANNELS=4,
    )


def test_conv5x5_four_cluster_rows(tmp_path):
    """Two groups of two cluster rows: the read-out must skip the second row of each group."""
    _make_run(
        tmp_path,
        LAYER=STACK,
        CLUSTER_COLUMNS=2,
        CLUSTER_ROWS=4,
        INPUT_SIZE_X=16,
        INPUT_SIZE_Y=6,
        NUM_FILTERS=16,
        INPUT_CHANNELS=4,
        OPENEYE_VARY_QUANT=1,
    )


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("layer,size_x,filters", [(SINGLE, 4, 8), (SINGLE, 16, 8), (STACK, 8, 8)])
def test_conv5x5_three_cluster_rows(tmp_path, columns, layer, size_x, filters):
    """The third row does not fit a kernel; the PE operand check fails if one of its PEs is started."""
    _make_run(
        tmp_path,
        LAYER=layer,
        CLUSTER_COLUMNS=columns,
        CLUSTER_ROWS=3,
        INPUT_SIZE_X=size_x,
        INPUT_SIZE_Y=8,
        NUM_FILTERS=filters,
        INPUT_CHANNELS=4,
    )


@pytest.mark.parametrize("columns", [1, 2])
def test_conv5x5_one_cluster_row_is_rejected(tmp_path, columns):
    returncode, log = _run(
        tmp_path,
        LAYER=SINGLE,
        CLUSTER_COLUMNS=columns,
        CLUSTER_ROWS=1,
        INPUT_SIZE_X=8,
        INPUT_SIZE_Y=8,
        NUM_FILTERS=8,
        INPUT_CHANNELS=4,
    )
    assert returncode != 0
    assert "a 5x5 kernel needs 5 PE rows, i.e. CLUSTER_ROWS >= 2" in log
