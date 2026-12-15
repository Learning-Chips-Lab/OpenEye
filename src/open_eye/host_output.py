# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

"""Host side of a tiled layer: put the results of the tiles together for the next layer.

Every tile sends one DMA packet (last_data_o at its end) with the quantized results of some
filters and output rows, in the layout of the iact buffer: filter pair, y, x, filter within
the pair. An odd filter count leaves every second byte of the last pair unused.
"""

import math

import numpy as np

from open_eye import test_utils_main as tum


def tile_region(layer_params, part):
    """(first filter, filters), (first row, rows) that a transmission sends. Dense layers have one row."""
    filters = part.output_filters or (0, int(layer_params.filters))
    if layer_params.fully_connected:
        return filters, (0, 1)
    first_row, rows = part.tile or (0, int(layer_params.psum_size_y))
    return filters, (first_row // 2, rows // 2) if layer_params.max_pooling else (first_row, rows)


def unpack_packet(words, params, layer_params, part):
    """Convert the DMA words (integers) of one packet into an INT8 array [filter][x][y]."""
    (_, filters), (_, rows) = tile_region(layer_params, part)
    width = params.DMA_BITWIDTH // 8
    values = np.frombuffer(b"".join(int(w).to_bytes(width, "little") for w in words), dtype=np.int8)
    if layer_params.fully_connected:
        return values[:filters].reshape(filters, 1, 1)
    size_x = layer_params.result_size()[0]
    pairs = math.ceil(filters / 2)
    values = values[: 2 * pairs * rows * size_x].reshape(pairs, rows, size_x, 2)
    return values.transpose(0, 3, 2, 1).reshape(2 * pairs, size_x, rows)[:filters]


def assemble_layer(packets, params, layer_params):
    """Join the packets of all transmissions, in the order of sending, into [filter][x][y] (dense: [filter])."""
    size_x, size_y = (1, 1) if layer_params.fully_connected else layer_params.result_size()
    result = np.zeros((int(layer_params.filters), int(size_x), int(size_y)), dtype=np.int64)
    for index, words in enumerate(packets):
        part = layer_params.for_transmission(index)
        (first_filter, filters), (first_row, rows) = tile_region(layer_params, part)
        result[first_filter : first_filter + filters, :, first_row : first_row + rows] = unpack_packet(
            words, params, layer_params, part
        )
    return result.reshape(-1) if layer_params.fully_connected else result


def next_layer_streams(params, layer_params, next_params, results, next_dram_content):
    """DMA streams of the next layer with its activations taken from the assembled results."""
    fmap, weights, bias = next_dram_content
    activations = tum.fill_dram_with_ref(results, np.zeros_like(fmap[0]), layer_params, next_params)
    return tum.write_stream(params, next_params, [[activations], weights, bias], 0, 0)
