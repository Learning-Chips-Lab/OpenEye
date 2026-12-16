# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Use of the iact buffer with BRANCHES > 1.

The results of parallel branches (concatenation) lie in separate parts of the buffer, all other
activations may use the whole buffer. With BUFFER_WIDTH_IACT=5 it holds 1024 activations.
The tests without simulation check which layers share the buffer.
"""
import pytest
import tensorflow as tf

import open_eye.execution_plan as exec_plan
from make_runner import check_isolated, run_make

L = tf.keras.layers


def conv(name):
    return L.Conv2D(4, (3, 3), padding="same", name=f"{name}_conv2d")


def shared(inputs, outputs, host_output=()):
    model = tf.keras.Model(inputs, outputs)
    rel_layers = exec_plan.build_layer_topology(model)
    rel_layers["Host_Output"] = set(host_output)
    order = [layer.name for layer in exec_plan.truncate_model(model)]
    return exec_plan.find_shared_iacts(order, rel_layers)


def test_chain_uses_the_whole_buffer():
    inputs = tf.keras.Input((8, 8, 4))
    assert shared(inputs, conv("c")(conv("b")(conv("a")(inputs)))) == (set(), set())


def test_only_the_branches_share_the_buffer():
    inputs = tf.keras.Input((8, 8, 4))
    first = conv("first")(conv("start")(inputs))
    joined = L.Concatenate(name="concat_paths")([conv("a")(first), conv("b")(first)])
    shared_inputs, shared_outputs = shared(inputs, conv("end")(conv("last")(joined)))
    # The second branch still reads the results of first_conv2d when those of the first branch are stored.
    assert shared_inputs == {"a_conv2d", "b_conv2d", "last_conv2d"}
    assert shared_outputs == {"first_conv2d", "a_conv2d", "b_conv2d"}


NETS = {
    # 768 activations between the layers: more than a part, less than the buffer
    "chain": dict(LAYER="Convolution_Stack", INPUT_SIZE_X=8, INPUT_SIZE_Y=8, NUM_FILTERS=12),
    # 768 activations from the host
    "host_input": dict(LAYER="Convolution_Single", INPUT_SIZE_X=8, INPUT_SIZE_Y=8, INPUT_CHANNELS=12, NUM_FILTERS=8),
    # 448 activations per branch, the next layer reads both parts
    "concat": dict(LAYER="Concat_Block", INPUT_SIZE_X=8, INPUT_SIZE_Y=7, NUM_FILTERS=8),
}


SETTINGS = dict(CLUSTER_COLUMNS=1, CLUSTER_ROWS=1, BRANCHES=2, BUFFER_WIDTH_IACT=5, OPENEYE_VARY_QUANT=1)


@pytest.mark.parametrize("net", NETS)
def test_more_than_one_part(tmp_path, net):
    check_isolated(tmp_path, **SETTINGS, **NETS[net])


@pytest.mark.parametrize("net", NETS)
def test_more_than_one_part_whole_net(tmp_path, net):
    """Every layer reads what the previous one has written into the buffer."""
    returncode, log = run_make(tmp_path, target="run", ISOLATED_LAYER_TRIALS=0, **SETTINGS, **NETS[net])
    assert returncode == 0, f"Files: {tmp_path / 'workspace'}\n{log[-5000:]}"
    # Neither split nor sent to the host, i.e. the whole buffer was used.
    assert "split into" not in log and "go through the host" not in log


def test_branches_need_parts(tmp_path):
    returncode, log = run_make(tmp_path, CLUSTER_COLUMNS=1, CLUSTER_ROWS=1, BRANCHES=1, **NETS["concat"])
    assert returncode != 0 and "need BRANCHES=2" in log
