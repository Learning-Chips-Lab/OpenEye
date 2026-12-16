# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""AlexNet with 2x2 max pooling, scaled down with ALEXNET_INPUT_SIZE and ALEXNET_ALPHA.

Every layer runs in its own simulation, all in parallel. Checked are the operands and partial sums
of all PEs and the results of every layer.
"""

import pytest

from make_runner import check_isolated
from open_eye.data_create import create_net


@pytest.mark.parametrize("alpha,filters,units", [(1, [96, 256, 384, 384, 256], 4096), (0.25, [24, 64, 96, 96, 64], 1024)])
def test_alexnet_shapes(monkeypatch, alpha, filters, units):
    """2x2 pooling gives the sizes of the original net; alpha scales everything but the classes."""
    monkeypatch.setenv("ALEXNET_ALPHA", str(alpha))
    monkeypatch.setenv("ALEXNET_INPUT_SIZE", "227")
    shapes = {layer.name: tuple(layer.output.shape[1:]) for layer in create_net("AlexNet", 0, 0, 0, 0, 0, 1, 0, 0).layers}
    for name, size, count in zip([f"conv2d_{i}" for i in range(1, 6)], [55, 27, 13, 13, 13], filters):
        assert shapes[name] == (size, size, count)
    assert shapes["max_pooling2d_5"] == (6, 6, filters[-1])
    assert shapes["dense_6"] == shapes["dense_7"] == (units,)
    assert shapes["dense_8"] == (1000,)


@pytest.mark.parametrize("columns,size", [(1, 39), (2, 39), (2, 67)])
def test_alexnet(tmp_path, columns, size):
    check_isolated(
        tmp_path,
        LAYER="AlexNet",
        CLUSTER_COLUMNS=columns,
        CLUSTER_ROWS=4,
        ALEXNET_INPUT_SIZE=size,
        ALEXNET_ALPHA=0.0625,
    )
