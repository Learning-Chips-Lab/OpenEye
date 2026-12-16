# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Conv layers with 11x11 kernels and stride 4, as in the first layer of AlexNet.

The 11 kernel columns need 11 PE rows, i.e. four cluster rows with 3 PE rows each. Output widths
above 4 use both cluster columns; their iacts are PEs_X * stride = 16 input columns apart.
"""

import pytest

from make_runner import check_isolated

SINGLE, POOL_ONLY = "Convolution_Single", "Conv_Pool"

# layer, input x, input y, filters, further settings
CASES = [
    pytest.param(SINGLE, 16, 16, 8, {}, id="one_cluster_column"),
    pytest.param(SINGLE, 32, 16, 8, {}, id="two_cluster_columns"),
    pytest.param(SINGLE, 27, 27, 16, {"PADDING": "valid"}, id="valid_padding"),
    pytest.param(SINGLE, 40, 24, 16, {"QUANTIZE_OUTPUT": 1, "OPENEYE_VARY_QUANT": 1}, id="quantized_output"),
    pytest.param(SINGLE, 24, 20, 96, {}, id="96_filters"),
    pytest.param(POOL_ONLY, 40, 32, 16, {}, id="pooling"),
]


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("layer,size_x,size_y,filters,settings", CASES)
def test_conv11x11_stride4(tmp_path, columns, layer, size_x, size_y, filters, settings):
    check_isolated(
        tmp_path,
        LAYER=layer,
        KERNEL_SIZE_X=11,
        KERNEL_SIZE_Y=11,
        STRIDE=4,
        CLUSTER_COLUMNS=columns,
        CLUSTER_ROWS=4,
        INPUT_SIZE_X=size_x,
        INPUT_SIZE_Y=size_y,
        NUM_FILTERS=filters,
        INPUT_CHANNELS=3,
        **settings,
    )


@pytest.mark.parametrize("settings", [
    pytest.param({"STRIDE": 2}, id="unused_row"),
    pytest.param({"STRIDE": 2, "INPUT_SIZE_X": 10}, id="unused_row_and_column"),
    pytest.param({"BUFFER_WIDTH_IACT": 5, "BUFFER_WIDTH_PSUM": 5}, id="tiles"),
])
def test_conv3x3_valid_padding(tmp_path, settings):
    """Without padding the last rows and columns of the input may not be covered by any kernel."""
    sizes = {"INPUT_SIZE_X": 12, "INPUT_SIZE_Y": 16}
    check_isolated(
        tmp_path,
        LAYER=SINGLE,
        CLUSTER_COLUMNS=2,
        CLUSTER_ROWS=2,
        NUM_FILTERS=16,
        INPUT_CHANNELS=4,
        PADDING="valid",
        **(sizes | settings),
    )
