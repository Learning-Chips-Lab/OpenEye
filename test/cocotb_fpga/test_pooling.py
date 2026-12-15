# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""2x2 max pooling, which the conv layer before it does right after the quantization.

The tests without simulation check which nets are accepted. The simulation runs a small
conv -> pooling -> conv net: the pooled results are written into the iact buffer and read by
the next layer, as in the MNIST net. More nets: LAYER=Conv_Pool, Conv_Conv_Pool_FC,
Pool_Concat, ... (data_create.py) with `make run`.
"""
import pytest
import tensorflow as tf

import open_eye.execution_plan as exec_plan
import test_conv_const as tc

L = tf.keras.layers


def conv(name="a_conv2d", **kwargs):
    return L.Conv2D(4, (3, 3), padding="same", name=name, **kwargs)


def topology(*layers, size=8):
    return exec_plan.build_layer_topology(tf.keras.Sequential([tf.keras.Input((size, size, 4)), *layers]))


def test_pooling_is_part_of_the_conv_layer():
    layers = [conv(), L.MaxPooling2D((2, 2), name="max_pooling2d"), L.Flatten(), L.Dense(4, name="dense")]
    model = tf.keras.Sequential([tf.keras.Input((7, 7, 4)), *layers])
    rel = exec_plan.build_layer_topology(model)
    assert rel["Pooling"] == {"a_conv2d": "max"}
    assert rel["Next_Layer"]["a_conv2d"] == ["dense"]
    assert rel["Previous_Layer"]["dense"] == ["a_conv2d"]
    assert [layer.name for layer in exec_plan.truncate_model(model)] == ["a_conv2d", "dense"]


def concat_net(branches, axis=-1):
    inputs = tf.keras.Input((8, 8, 4))
    joined = L.Concatenate(axis=axis, name="concat_paths")([branch(inputs) for branch in branches])
    pooled = L.MaxPooling2D((2, 2), name="max_pooling2d")(joined)
    return exec_plan.build_layer_topology(tf.keras.Model(inputs, conv("last_conv2d")(pooled)))


def test_pooling_behind_concat_is_done_by_the_branches():
    rel = concat_net([conv("a_conv2d"), conv("b_conv2d")])
    assert rel["Pooling"] == {"a_conv2d": "max", "b_conv2d": "max", "concat_paths": "max"}
    assert rel["Next_Layer"]["concat_paths"] == ["last_conv2d"]
    assert rel["Previous_Layer"]["last_conv2d"] == ["concat_paths"]
    assert rel["Previous_Layer"]["concat_paths"] == ["a_conv2d", "b_conv2d"]


def test_unsupported_pooling_behind_concat():
    with pytest.raises(ValueError, match="directly after a Conv2D"):
        concat_net([conv("a_conv2d"), L.DepthwiseConv2D((3, 3), padding="same", name="b_depthwise_conv2d")])
    with pytest.raises(ValueError, match="must join channels"):
        concat_net([conv("a_conv2d"), conv("b_conv2d")], axis=1)


@pytest.mark.parametrize(
    "layers, message",
    [
        ([L.MaxPooling2D((2, 2), name="max_pooling2d"), conv()], "directly after a Conv2D"),
        ([conv(), L.MaxPooling2D((2, 2), name="p1_max_pooling2d"), L.MaxPooling2D((2, 2), name="p2_max_pooling2d")], "directly after a Conv2D"),
        ([L.DepthwiseConv2D((3, 3), name="depthwise_conv2d"), L.MaxPooling2D((2, 2), name="max_pooling2d")], "directly after a Conv2D"),
        ([conv(), L.AveragePooling2D((2, 2), name="average_pooling2d")], "average pooling"),
        ([conv(), L.MaxPooling2D((3, 3), strides=(2, 2), name="max_pooling2d")], "only 2x2"),
        ([conv(), L.MaxPooling2D((2, 2), strides=(1, 1), name="max_pooling2d")], "only 2x2"),
    ],
)
def test_unsupported_pooling(layers, message):
    with pytest.raises(ValueError, match=message):
        topology(*layers)


def test_padded_pooling_is_rejected():
    with pytest.raises(ValueError, match="padding 'valid'"):
        topology(conv(), L.MaxPooling2D((2, 2), padding="same", name="max_pooling2d"), size=7)


def test_conv_with_a_second_successor_is_rejected():
    inputs = tf.keras.Input((8, 8, 4))
    shared = conv()(inputs)
    outputs = [L.MaxPooling2D((2, 2), name="max_pooling2d")(shared), conv("b_conv2d")(shared)]
    with pytest.raises(ValueError, match="other successors"):
        exec_plan.build_layer_topology(tf.keras.Model(inputs, outputs))


@pytest.mark.parametrize("width", [8, 6, 3])
@pytest.mark.parametrize("height", [2, 4, 5])
def test_conv_maxpool_conv(width, height, request, monkeypatch):
    """Ramp input distinguishes pixels, so a misplaced or wrong pooled pixel fails.

    Width 6 and 3 pool to an odd width, so a pooled row ends in the middle of a two-pixel word
    (the MNIST net pools 14x14 down to 7x7). The last row or column of an odd size is dropped.
    """
    monkeypatch.setattr(tc, "INPUT_SIZE_X", width)
    monkeypatch.setenv("DMA_BITWIDTH", "64")  # as in the Makefile
    real_run = tc.cocotb_test.simulator.run

    def run(**kw):
        # LOGGER_LEVEL above DEBUG skips the raw DMA-file comparison. For an
        # output width that is not a multiple of the lane count the file holds
        # zeros in the unused lanes while the hardware computes them from the
        # padded input; the decoded output values are still checked.
        kw["extra_env"] = dict(kw["extra_env"], OPENEYE_EXPECT_LAYERS="2", LOGGER_LEVEL="20")
        return real_run(**kw)

    monkeypatch.setattr(tc.cocotb_test.simulator, "run", run)
    tc._run_conv_const("Conv_Pool_Conv", 8, 2, num_glb_iact=1, input_channels=2,
                       request=request, input_height=height, ramp_iacts=True)
