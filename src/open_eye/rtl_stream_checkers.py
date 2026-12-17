# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

"""Output stream collectors and checkers comparing DUT streams against NumPy DRAM buffers."""

import logging
import math
import os
import random

import cocotb
import numpy as np
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge, Timer

from open_eye.rtl_buffer_utils import _iact_buffer_words, _signed, dump_iact_path, dump_psum_buffers
from open_eye.rtl_debug_monitors import (
    dump_compute_mask,
    dump_pe_iact_config,
    dump_pe_occupancy,
    dump_pe_psum_spads,
    dump_pe_psum_values,
    psum_stream_counts,
    report_cluster_iact,
    report_converter_store,
    report_iact_handoff,
    report_pe_iact,
)
from open_eye.rtl_stimulus import send_enable_conv, set_input

logger = logging.getLogger("cocotb")


def unrotated_psum_words(words, oep, layer_params, words_per_address):
    """The 32-bit results in the order without psum rotation.

    With psum rotation (n = psum_rotation_rows) row k of a package holds the output steps (output row,
    x block) k, k + n, ... at the addresses of step k. The read-out sends all cluster rows of an
    address; this moves the words of row k of step s to the first row of the package at the address
    that step s would have without rotation. The words of the other rows are not used.
    """
    n = int(getattr(layer_params, "psum_rotation_rows", 1))
    if n == 1:
        return words
    words_per_row = words_per_address // oep.Clusters_Y
    addresses_per_step = math.ceil(layer_params.filter_slots / layer_params.different_kernels_per_calculation)
    steps = len(words) // words_per_address // addresses_per_step * n
    result = []
    for step in range(steps):
        group, turn = divmod(step, n)
        for address in range(addresses_per_step):
            base = (group * addresses_per_step + address) * words_per_address
            for cluster_row in range(oep.Clusters_Y):
                source = base + (cluster_row + (turn if cluster_row % n == 0 else 0)) * words_per_row
                result.extend(words[source : source + words_per_row])
    return result


async def _compare_stream_spatial(
    ptp,
    dut,
    layer_number,
    layer_repetition,
    layer_parameters,
    oep,
    les,
    dram,
    login_level,
    output_order,
    rel_layers,
    x_wrap_limit: int,
):
    """Shared output stream collector for Conv2D and Depthwise Conv2D layers."""
    debug_enabled = logging.DEBUG >= login_level
    txt_file = None
    storage_file = None
    if debug_enabled:
        layer_dir = f"demo/layer_{layer_parameters.layer_name}"
        os.makedirs(layer_dir, exist_ok=True)
        txt_file = open(f"{layer_dir}/output.txt", "w")
        storage_file = open(f"{layer_dir}/storage_input.txt", "w")

    logger.debug("PRE")
    logger.debug(
        "f: %s x: %s y: %s f_corner_start: %s y_corner_start: %s x_corner_start: %s\n",
        les.f_start,
        les.x_start,
        les.y_start,
        les.f_corner_start,
        les.y_corner_start,
        les.x_corner_start,
    )

    f = 0
    x = 0
    y = 0
    les.current_position = 0
    next_layers = rel_layers["Next_Layer"][layer_parameters.layer_name]
    dram_string = next_layers[0] if next_layers else "Output"
    target_fmap = dram.fmap[dram_string][0]
    if layer_parameters.output_filters:
        # A tile sends only its filters and rows.
        target_fmap = target_fmap[layer_parameters.output_filters[0] :, :, layer_parameters.tile[0] :]
    f_bound, x_bound, y_bound = target_fmap.shape
    psum_bits = int(oep.DATA_PSUM_BITWIDTH)
    psum_mask = (1 << psum_bits) - 1

    if debug_enabled:
        storage_file.write(
            f" f_corner_start: {les.f_corner_start} y_corner_start: {les.y_corner_start} x_corner_start: {les.x_corner_start}\n"
        )

    if oep.SERIAL == 0:
        if (layer_repetition % layer_parameters.iact_transmissions_pe) == (layer_parameters.iact_transmissions_pe - 1):
            cocotb.start_soon(send_enable_conv(ptp, dut, layer_parameters, layer_repetition, oep))
            while dut.psum_enable_o.value == 0:
                await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
            dut._log.info("Output Stream started")
            assert dut.psum_enable_o.value != 0, "psum is not 1!"
            cluster_order = [
                a + b
                for a in range(layer_parameters.used_Y_cluster)
                for b in range(0, oep.Clusters_Y, layer_parameters.used_Y_cluster)
            ]
            rep_coords = output_order[layer_repetition]
            rep_len = len(rep_coords)
            while dut.psum_enable_o.value != 0:
                for y_cluster in reversed(cluster_order):
                    for x_cluster in reversed(range(oep.Clusters_X)):
                        for router in reversed(range(oep.NUM_GLB_PSUM)):
                            if (
                                layer_parameters.computing_mx[oep.Clusters_X - x_cluster - 1][
                                    oep.Clusters_Y - y_cluster - 1
                                ][0][oep.NUM_GLB_PSUM - router - 1]
                                == 1
                            ):
                                lower_limit = (
                                    x_cluster * oep.Clusters_Y * oep.NUM_GLB_PSUM * oep.PSUM_Trans_Bitwidth
                                    + y_cluster * oep.NUM_GLB_PSUM * oep.PSUM_Trans_Bitwidth
                                    + router * oep.PSUM_Trans_Bitwidth
                                )
                                upper_limit = lower_limit + psum_bits
                                if debug_enabled:
                                    outputvalue = dut.psum_data_o.value[lower_limit:upper_limit]
                                    txt_file.write(bin(outputvalue)[2:].zfill(oep.PSUM_Trans_Bitwidth) + "\n")
                                for i in range(oep.PARALLEL_MACS):
                                    if les.current_position < rep_len:
                                        f, x, y = rep_coords[les.current_position][:3]
                                    les.current_position += 1
                                    if debug_enabled:
                                        storage_file.write(f"f: {f} x: {x} y: {y}\n")
                                    if 0 <= f < f_bound and 0 <= x < x_bound and 0 <= y < y_bound:
                                        try:
                                            raw_val = int(
                                                dut.psum_data_o.value[
                                                    lower_limit + psum_bits * (1 - i) : upper_limit - psum_bits * i
                                                ]
                                            )
                                            target_fmap[f, x, y] = _signed(raw_val & psum_mask, psum_bits)
                                        except Exception:
                                            pass
                await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        cocotb.start_soon(set_input(ptp, dut.psum_enable_i, 0))
        dut._log.info("Output Stream finished")
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        cocotb.start_soon(set_input(ptp, dut.status_reg_enable_i, 1))
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
    else:
        words = oep.DMA_BITWIDTH // 32
        dut._log.info("Output Stream started")
        # Sizes of the result: with a stride or without padding they are smaller than the input.
        rows = layer_parameters.psum_size_y
        used_clusters_per_calc = math.ceil(layer_parameters.psum_size_x / 4) * 4
        values_per_transmission = math.ceil(
            layer_parameters.different_kernels_per_calculation * used_clusters_per_calc / words
        )
        words_per_cluster_row = oep.Clusters_X * oep.PEs_X // words
        transmissions_per_cycle = oep.Clusters_Y * words_per_cluster_row
        # All clusters are sent in order. A kernel wider than PEs_Y spans several cluster rows
        # (one package), its results are in the first of them. With several kernels per pass each
        # kernel owns reserved_clusters of the packages; packages beyond the output width repeat
        # x positions and are skipped.
        rows_per_package = int(layer_parameters.used_Y_cluster)
        used_rows = rows_per_package * int(layer_parameters.Y_Cluster_Packages)
        kernels = int(layer_parameters.different_kernels_per_calculation)
        split_kernels = kernels > 1 and "depthwise" not in layer_parameters.layer_name
        words_per_kernel = layer_parameters.reserved_clusters * oep.PEs_X // words if split_kernels else 0
        current_cycle = 0
        read_data = 1
        chance = 100
        x_repetitions = layer_parameters.iact_x_line_repetitions
        x_block_width = x_wrap_limit // max(x_repetitions, 1)
        x_block_base = 0
        received = []
        while dut.enable_dma_o.value == 1:
            if read_data:
                try:
                    dma_word = int(dut.data_dma_o.value)
                except Exception:
                    if debug_enabled:
                        txt_file.close()
                        storage_file.close()
                    logger.error("Error reading DMA output word (X/Z detected)")
                    raise Exception("X detected.")

                received.append(dma_word)

            if random.randint(1, 100) <= chance:
                read_data = 1
                cocotb.start_soon(set_input(ptp, dut.ready_dma_i, 1))
            else:
                read_data = 0
                cocotb.start_soon(set_input(ptp, dut.ready_dma_i, 0))
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

        cocotb.start_soon(set_input(ptp, dut.ready_dma_i, 0))

        for dma_word in unrotated_psum_words(received, oep, layer_parameters, transmissions_per_cycle):
            if debug_enabled:
                txt_file.write(format(dma_word, f"0{oep.DMA_BITWIDTH}b") + "\n")

            cluster_row, word = divmod(current_cycle, words_per_cluster_row)
            word += cluster_row // rows_per_package * words_per_cluster_row
            if cluster_row % rows_per_package or cluster_row >= used_rows:
                used_word = False
            elif split_kernels:
                used_word = (
                    word < kernels * words_per_kernel and (word % words_per_kernel) * words < x_wrap_limit
                )
            else:
                used_word = word < values_per_transmission

            if used_word:
                for i in range(words):
                    if debug_enabled:
                        storage_file.write(f"f: {f} x: {x} y: {y}\n")
                    if 0 <= f < f_bound and 0 <= x < x_bound and 0 <= y < y_bound:
                        raw_val = (dma_word >> (psum_bits * i)) & psum_mask
                        target_fmap[f, x, y] = _signed(raw_val, psum_bits)
                    x += 1
                if x_repetitions > 1:
                    if x - x_block_base >= x_block_width:
                        f += 1
                        x = x_block_base
                        if f == layer_parameters.filter_slots:
                            f = 0
                            x_block_base += x_block_width
                            x = x_block_base
                            if x_block_base >= x_wrap_limit:
                                x_block_base = 0
                                x = 0
                                y += 1
                                if y >= rows:
                                    y = 0
                else:
                    if x >= x_wrap_limit:
                        x = 0
                        f += 1
                        if f == layer_parameters.filter_slots:
                            f = 0
                            y += 1
                            if y >= rows:
                                y = 0
            else:
                if debug_enabled:
                    for _ in range(words):
                        storage_file.write("Empty storage line.\n")
            current_cycle += 1
            if current_cycle == transmissions_per_cycle:
                current_cycle = 0

    if math.floor(
        layer_repetition % (layer_parameters.iact_transmissions_pe * layer_parameters.needed_wght_transmissions)
    ) == (layer_parameters.iact_transmissions_pe * layer_parameters.needed_wght_transmissions - 1):
        les.y_corner_start = y
        les.x_corner_start = x
    if debug_enabled:
        txt_file.close()
        storage_file.write(f"f: {f} x: {x} y: {y}\n")
        storage_file.write(
            f" f_corner_start: {les.f_corner_start} y_corner_start: {les.y_corner_start} x_corner_start: {les.x_corner_start}\n"
        )
        storage_file.write(
            f"iact_transmissions_pe: {layer_parameters.iact_transmissions_pe} needed_wght_transmissions: {layer_parameters.needed_wght_transmissions}\n"
        )
        storage_file.close()
        logger.debug("POST")
        logger.debug(
            "f: %s x: %s y: %s f_corner_start: %s y_corner_start: %s x_corner_start: %s\n",
            f,
            x,
            y,
            les.f_corner_start,
            les.y_corner_start,
            les.x_corner_start,
        )


async def compare_stream_Conv(
    ptp, dut, layer_number, layer_repetition, layer_parameters, oep, les, dram, login_level, output_order, rel_layers
):
    """Compare convolutional layer output stream with expected results."""
    await _compare_stream_spatial(
        ptp,
        dut,
        layer_number,
        layer_repetition,
        layer_parameters,
        oep,
        les,
        dram,
        login_level,
        output_order,
        rel_layers,
        x_wrap_limit=math.ceil(layer_parameters.iact_x_add_up / layer_parameters.strideX),
    )


async def compare_stream_Dw(
    ptp, dut, layer_number, layer_repetition, layer_parameters, oep, les, dram, login_level, output_order, rel_layers
):
    """Compare depthwise convolution layer output stream with expected results."""
    await _compare_stream_spatial(
        ptp,
        dut,
        layer_number,
        layer_repetition,
        layer_parameters,
        oep,
        les,
        dram,
        login_level,
        output_order,
        rel_layers,
        x_wrap_limit=layer_parameters.psum_size_x,
    )


def quantized_output_words(oep, layer_params, quantized_results):
    """Expected DMA words of a quantized layer output as bit strings: layout of the iact buffer.

    Bytes without a filter (second half of the last pair for an odd filter count, end of the
    last word) are undefined and marked with '-'.
    """
    if isinstance(quantized_results, dict):
        quantized_results = [quantized_results[f] for f in range(len(quantized_results))]
    results = np.asarray(quantized_results)
    values = np.asarray(_iact_buffer_words(oep, layer_params, results))
    used = np.asarray(_iact_buffer_words(oep, layer_params, np.ones_like(results)))
    per_word = oep.DMA_BITWIDTH // 8
    cells = [format(int(v) & 0xFF, "08b") if u else "-" * 8 for v, u in zip(values, used)]
    cells += ["-" * 8] * (-len(cells) % per_word)
    return ["".join(reversed(cells[i : i + per_word])) for i in range(0, len(cells), per_word)]


async def compare_quantized_output(dut, oep, layer_params, quantized_results):
    """Receive the quantized layer output until last_data_o and compare every word.

    OPENEYE_READY_PERCENT (default 100) is the probability that the host takes a word in a
    cycle. A word that is not taken must stay unchanged. layer_params may be a tile, which sends
    only its filters and rows. Returns (all words match, received words).
    """
    results = np.asarray(
        [quantized_results[f] for f in range(len(quantized_results))]
        if isinstance(quantized_results, dict) else quantized_results
    )
    if layer_params.output_filters:
        first, count = layer_params.output_filters
        results = results[first : first + count]
        if layer_params.tile:
            first, count = (rows // (2 if layer_params.max_pooling else 1) for rows in layer_params.tile)
            results = results[:, :, first : first + count]
    quantized_results = results
    expected = quantized_output_words(oep, layer_params, quantized_results)
    ready_percent = int(os.environ.get("OPENEYE_READY_PERCENT") or 100)
    received = []
    pending = None
    cycles = 0
    finished = False
    while not finished:
        await FallingEdge(dut.clk_i)
        ready = random.randrange(100) < ready_percent
        dut.ready_dma_i.value = int(ready)
        await ReadOnly()
        if received:
            cycles += 1
        if dut.enable_dma_o.value != 1:
            assert pending is None, f"quantized output: word {len(received)} withdrawn before it was taken"
            continue
        word = (str(dut.data_dma_o.value), int(dut.last_data_o.value))
        assert pending in (None, word), f"quantized output: word {len(received)} changed before it was taken"
        pending = None if ready else word
        if ready:
            received.append(word[0])
            finished = bool(word[1])
            assert len(received) <= len(expected), f"quantized output: more than {len(expected)} words"

    # The accelerator must be ready for the next layer and must not send anything else.
    for _ in range(64):
        await FallingEdge(dut.clk_i)
        dut.ready_dma_i.value = 1
        await ReadOnly()
        assert dut.enable_dma_o.value != 1, "quantized output: word after last_data_o"
    assert dut.fsm_current_state.value == 1, "quantized output: main FSM did not return to GET_PARAMETERS"
    await FallingEdge(dut.clk_i)

    wrong = [
        i for i, (word, ref) in enumerate(zip(received, expected))
        if any(r not in ("-", w) for w, r in zip(word, ref))
    ]
    for i in wrong[:16]:
        logger.error("quantized output word %d: expected %s, got %s", i, expected[i], received[i])
    values = results.ravel()
    logger.info(
        "Quantized output: %d of %d words received in %d cycles, %d wrong, %d of %d values saturated",
        len(received), len(expected), cycles + 1, len(wrong),
        int(np.isin(values, (-128, 127)).sum()), values.size,
    )
    words = [int("".join(bit if bit in "01" else "0" for bit in word), 2) for word in received]
    return not wrong and len(received) == len(expected), words


async def check_fc_activation_writes(dut, params, layer, activations):
    """Check the FPGA's converter RAM writes against the FC input vector."""
    channels = layer.used_iact_per_PE
    banks = params.NUM_GLB_IACT
    pe_rows = params.PEs_Y
    rows = params.Clusters_Y
    writes_per_run = pe_rows * channels // 2
    expected_count = writes_per_run * len(layer.wght_transmissions())
    converters = []
    for column in range(params.Clusters_X):
        for row in range(rows):
            converter = dut.IACT_CONVERTER_X[column].IACT_CONVERTER_Y[row].iact_stream_constructor
            converters.append((column, row, converter))
    counts = {(column, row): 0 for column, row, _ in converters}
    while any(count < expected_count for count in counts.values()):
        await RisingEdge(dut.clk_i)
        for column, row, converter in converters:
            key = (column, row)
            for bank in range(banks):
                buffer = converter.BUFFER[bank]
                if hasattr(buffer, "SUBWORD"):
                    memories = [buffer.SUBWORD[slot].iact_buffer_SP for slot in range(2)]
                    if not int(memories[0].wr_en_i.value):
                        continue
                    assert int(memories[1].wr_en_i.value), "FC partial pair write"
                    assert int(memories[0].addr_i.value) == int(memories[1].addr_i.value)
                else:
                    memory = buffer.iact_buffer_SP
                    if not int(memory.wr_en_i.value):
                        continue
                counts[key] += 1
    logger.info("FC activation RAM writes checked: %s", counts)


async def compare_stream_Dense(
    ptp, dut, layer_number, layer_repetition, layer_parameters, oep, les, dram, login_level, rel_layers
):
    """Await the Dense/FC DMA output stream and store results into DRAM."""
    debug_enabled = logging.DEBUG >= login_level
    txt_file = None
    storage_file = None
    if debug_enabled:
        layer_dir = f"demo/layer_{layer_parameters.layer_name}"
        os.makedirs(layer_dir, exist_ok=True)
        txt_file = open(f"{layer_dir}/output.txt", "w")
        storage_file = open(f"{layer_dir}/storage_input.txt", "w")

    columns = oep.Clusters_X
    per_column = math.ceil(layer_parameters.used_psum_per_PE)
    words_per_cycle = columns * per_column
    tile = (layer_repetition // layer_parameters.iact_transmissions_pe) % layer_parameters.psum_transmissions_pe
    offset = layer_parameters.output_filters[0] if layer_parameters.output_filters else tile * words_per_cycle
    les.x = offset
    expected_words = words_per_cycle * layer_parameters.output_cycles
    assert layer_parameters.psum_output_words == expected_words, (
        "Dense DMA output count disagrees with column/address layout"
    )
    beat = 0
    f = offset
    dut._log.info("Output Stream started")
    next_layers = rel_layers["Next_Layer"][layer_parameters.layer_name]
    dram_string = next_layers[0] if next_layers else "Output"
    target_vec = np.asarray(dram.fmap[dram_string][0]).reshape(-1)
    psum_bits = int(oep.DATA_PSUM_BITWIDTH)
    psum_mask = (1 << psum_bits) - 1

    while dut.enable_dma_o.value == 1:
        assert beat < expected_words, "Dense DMA emitted too many words"
        word = int(dut.data_dma_o.value)
        cycle_offset = (beat // words_per_cycle) * words_per_cycle
        col_offset = (beat % columns) * per_column
        elem_offset = (beat // columns) % per_column
        f = offset + cycle_offset + col_offset + elem_offset
        value = _signed(word & psum_mask, psum_bits)
        if f < target_vec.size:
            target_vec[f] = value
        else:
            pass
        if debug_enabled:
            txt_file.write(format(word, f"0{oep.DMA_BITWIDTH}b") + "\n")
            storage_file.write(f"beat: {beat}, f: {f}\n")
        if os.environ.get("DUMP_PSUM_BUFFERS"):
            logger.info("Dense DMA beat=%d f=%d value=%d", beat, f, value)
        beat += 1
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
    assert beat == expected_words, f"Dense DMA emitted {beat} words, expected {expected_words}"

    if os.environ.get("DUMP_PSUM_BUFFERS"):
        report_iact_handoff(oep)
        report_cluster_iact()
        report_pe_iact()
        report_converter_store()
        dump_compute_mask(dut, oep)
        dump_iact_path(dut, oep)
        dump_pe_occupancy(dut, oep)
        dump_pe_psum_spads(dut, oep)
        dump_pe_psum_values(dut, oep)
        dump_pe_iact_config(dut, oep)
        dump_psum_buffers(dut, oep)
        if psum_stream_counts:
            logger.info("psum_enable_o asserted cycles per bit: %s", dict(sorted(psum_stream_counts.items())))

    cocotb.start_soon(set_input(ptp, dut.ready_dma_i, 0))

    if debug_enabled:
        txt_file.close()
        storage_file.write(f"f: {f}\n")
        storage_file.close()
        logger.debug("POST")
        logger.debug("f: %s\n", f)
