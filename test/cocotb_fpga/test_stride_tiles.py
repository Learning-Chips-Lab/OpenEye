# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Tiles along the output rows with strides: 3x3 and 5x5 with stride 2, 11x11 with stride 4.

A tile with r output rows needs (r - 1) * stride + kernel input rows, consecutive tiles share
kernel - stride of them (`_split_rows` in layer_parameters.py). Small iact or psum buffers force the
split. Every case checks that the layer really is split. Run them in parallel with `pytest -n 24`
(see make_runner.py).
"""

import pytest

from make_runner import run_make

SINGLE, STACK, POOL = "Convolution_Single", "Convolution_Stack", "Conv_Pool"
K3 = {"KERNEL_SIZE_X": 3, "KERNEL_SIZE_Y": 3, "STRIDE": 2, "CLUSTER_ROWS": 2, "INPUT_CHANNELS": 4}
K5 = {"KERNEL_SIZE_X": 5, "KERNEL_SIZE_Y": 5, "STRIDE": 2, "CLUSTER_ROWS": 2, "INPUT_CHANNELS": 4}
K11 = {"KERNEL_SIZE_X": 11, "KERNEL_SIZE_Y": 11, "STRIDE": 4, "CLUSTER_ROWS": 4, "INPUT_CHANNELS": 3}

# kernel, layer, input x, input y, filters, further settings
CASES = [
    pytest.param(K3, SINGLE, 16, 16, 8, {"BUFFER_WIDTH_IACT": 5}, id="3x3_even"),
    pytest.param(K3, SINGLE, 15, 15, 8, {"BUFFER_WIDTH_IACT": 5}, id="3x3_odd"),
    pytest.param(K3, SINGLE, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6, "CLUSTER_COLUMNS": 1}, id="3x3_one_column"),
    pytest.param(K3, SINGLE, 24, 24, 8, {"BUFFER_WIDTH_IACT": 6, "CLUSTER_ROWS": 4}, id="3x3_four_rows"),
    pytest.param(K3, SINGLE, 17, 17, 8, {"BUFFER_WIDTH_IACT": 5, "PADDING": "valid"}, id="3x3_valid"),
    pytest.param(K3, SINGLE, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6, "QUANTIZE_OUTPUT": 1, "OPENEYE_VARY_QUANT": 1},
                 id="3x3_quantized"),
    pytest.param(K3, SINGLE, 32, 32, 32, {"BUFFER_WIDTH_IACT": 6, "BUFFER_WIDTH_WGHT": 8}, id="3x3_weight_parts"),
    pytest.param(K3, SINGLE, 32, 32, 8, {"BUFFER_WIDTH_PSUM": 6}, id="3x3_psum_buffer"),
    pytest.param(K3, STACK, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6}, id="3x3_next_layer"),
    pytest.param(K3, POOL, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6}, id="3x3_pooling"),
    pytest.param(K5, SINGLE, 17, 17, 8, {"BUFFER_WIDTH_IACT": 5}, id="5x5_odd"),
    pytest.param(K5, SINGLE, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6}, id="5x5_even"),
    pytest.param(K5, SINGLE, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6, "CLUSTER_COLUMNS": 1}, id="5x5_one_column"),
    pytest.param(K5, SINGLE, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6, "CLUSTER_ROWS": 4}, id="5x5_four_rows"),
    pytest.param(K5, SINGLE, 31, 31, 8, {"BUFFER_WIDTH_IACT": 6, "PADDING": "valid"}, id="5x5_valid"),
    pytest.param(K5, SINGLE, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6, "QUANTIZE_OUTPUT": 1, "OPENEYE_VARY_QUANT": 1},
                 id="5x5_quantized"),
    pytest.param(K5, SINGLE, 32, 32, 32, {"BUFFER_WIDTH_IACT": 6, "BUFFER_WIDTH_WGHT": 9}, id="5x5_weight_parts"),
    pytest.param(K5, SINGLE, 32, 32, 8, {"BUFFER_WIDTH_PSUM": 6}, id="5x5_psum_buffer"),
    pytest.param(K5, STACK, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6}, id="5x5_next_layer"),
    pytest.param(K5, POOL, 32, 32, 8, {"BUFFER_WIDTH_IACT": 6}, id="5x5_pooling"),
    pytest.param(K11, SINGLE, 32, 40, 8, {"BUFFER_WIDTH_IACT": 9}, id="11x11_two_columns"),
    pytest.param(K11, SINGLE, 16, 40, 8, {"BUFFER_WIDTH_IACT": 8, "CLUSTER_COLUMNS": 1}, id="11x11_one_column"),
    pytest.param(K11, SINGLE, 27, 43, 16, {"BUFFER_WIDTH_IACT": 9, "PADDING": "valid"}, id="11x11_valid"),
    pytest.param(K11, SINGLE, 40, 40, 16, {"BUFFER_WIDTH_IACT": 9, "QUANTIZE_OUTPUT": 1, "OPENEYE_VARY_QUANT": 1},
                 id="11x11_quantized"),
    pytest.param(K11, SINGLE, 32, 40, 48, {"BUFFER_WIDTH_IACT": 9, "BUFFER_WIDTH_WGHT": 10}, id="11x11_weight_parts"),
    pytest.param(K11, SINGLE, 40, 40, 16, {"BUFFER_WIDTH_PSUM": 6}, id="11x11_psum_buffer"),
    pytest.param(K11, POOL, 40, 48, 16, {"BUFFER_WIDTH_IACT": 9}, id="11x11_pooling"),
]


@pytest.mark.parametrize("kernel,layer,size_x,size_y,filters,settings", CASES)
def test_stride_tiles(tmp_path, kernel, layer, size_x, size_y, filters, settings):
    settings = {
        "LAYER": layer,
        "STRIDE_ENABLED": 1,
        "CLUSTER_COLUMNS": 2,
        "INPUT_SIZE_X": size_x,
        "INPUT_SIZE_Y": size_y,
        "NUM_FILTERS": filters,
        "OPENEYE_BIAS_STEP": 1000,
        **kernel,
        **settings,
    }
    returncode, log = run_make(tmp_path, **settings)
    failed = "\n".join(line for line in log.splitlines() if line.startswith("[FAIL]"))
    assert returncode == 0, f"{failed}\nFiles: {tmp_path / 'workspace'}\n{log[-5000:]}"
    assert "tiles, (first output row, rows)" in log, "the layer was not split along the output rows"
    passed = [line for line in log.splitlines() if line.startswith("[PASS]")]
    assert passed and log.count("PE psum check: layer") >= len(passed)
    assert "is not covered, skipping" not in log and "no valid pass schedule" not in log
