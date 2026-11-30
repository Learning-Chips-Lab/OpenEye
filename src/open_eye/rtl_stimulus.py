# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

"""DUT stimulus drivers, resets, stream transmitters, and handshake waiters."""

import logging
import math
import random

import cocotb
import numpy as np
from cocotb.triggers import Timer

import open_eye.stream_dicts as strdic

logger = logging.getLogger("cocotb")


async def set_input(port_timings, signal, new_value, multiple_dim=False, array_index=None, array_max_index=None):
    """Set an input signal value with proper timing."""
    await Timer(port_timings.clk_delay_in, unit=port_timings.clk_delay_unit_in)
    if multiple_dim and array_index is not None:
        if cocotb.SIM_NAME == "Icarus Verilog":
            rev_max = list(reversed(array_max_index or []))
            rev_idx = list(reversed(array_index))
            index_of_signal = 0
            stride = 1
            for current_index in range(len(rev_idx)):
                index_of_signal += rev_idx[current_index] * stride
                stride *= rev_max[current_index]
            signal = signal[index_of_signal]
        else:
            for idx in array_index:
                signal = signal[idx]
    if isinstance(new_value, (np.integer, np.bool_)):
        new_value = int(new_value)
    signal.value = new_value


async def reset_all_signals(ptp, dut, serial):
    """Reset all signals of the DUT to a known initial state."""
    cocotb.start_soon(set_input(ptp, dut.rst_ni, 0))

    if serial == 0:
        cocotb.start_soon(set_input(ptp, dut.compute_i, 0))
        cocotb.start_soon(set_input(ptp, dut.wght_data_i, 0))
        cocotb.start_soon(set_input(ptp, dut.wght_enable_i, 0))
        cocotb.start_soon(set_input(ptp, dut.iact_data_i, 0))
        cocotb.start_soon(set_input(ptp, dut.iact_enable_i, 0))
        cocotb.start_soon(set_input(ptp, dut.psum_data_i, 0))
        cocotb.start_soon(set_input(ptp, dut.psum_enable_i, 0))
        cocotb.start_soon(set_input(ptp, dut.psum_ready_i, 0))
        cocotb.start_soon(set_input(ptp, dut.status_reg_enable_i, 0))
        cocotb.start_soon(set_input(ptp, dut.data_mode_i, 0))
        cocotb.start_soon(set_input(ptp, dut.fraction_bit_i, 0))
        cocotb.start_soon(set_input(ptp, dut.needed_cycles_i, 0))
        cocotb.start_soon(set_input(ptp, dut.needed_x_cls_i, 0))
        cocotb.start_soon(set_input(ptp, dut.needed_y_cls_i, 0))
        cocotb.start_soon(set_input(ptp, dut.needed_iact_cycles_i, 0))
        cocotb.start_soon(set_input(ptp, dut.filters_i, 0))
        cocotb.start_soon(set_input(ptp, dut.wght_addr_len_i, 0))
        cocotb.start_soon(set_input(ptp, dut.bano_cluster_mode_i, 0))
        cocotb.start_soon(set_input(ptp, dut.af_cluster_mode_i, 0))
        cocotb.start_soon(set_input(ptp, dut.pooling_cluster_mode_i, 0))
        cocotb.start_soon(set_input(ptp, dut.input_activations_i, 0))
        cocotb.start_soon(set_input(ptp, dut.iact_write_addr_t_i, 0))
        cocotb.start_soon(set_input(ptp, dut.iact_write_data_t_i, 0))
        cocotb.start_soon(set_input(ptp, dut.kernel_per_pe_cluster_i, 0))
        cocotb.start_soon(set_input(ptp, dut.compute_mask_i, 0))
        cocotb.start_soon(set_input(ptp, dut.router_mode_iact_i, 0))
        cocotb.start_soon(set_input(ptp, dut.router_mode_wght_i, 0))
        cocotb.start_soon(set_input(ptp, dut.router_mode_psum_i, 0))
        for opt_sig in ("delay_psum_glb_i", "gemm_mode_i", "raw_wght_i"):
            if hasattr(dut, opt_sig):
                cocotb.start_soon(set_input(ptp, getattr(dut, opt_sig), 0))
    else:
        cocotb.start_soon(set_input(ptp, dut.data_dma_i, 0))
        cocotb.start_soon(set_input(ptp, dut.enable_dma_i, 0))
    cocotb.start_soon(set_input(ptp, dut.ready_dma_i, 0))

    await Timer(ptp.clk_cycle, ptp.clk_cycle_unit)
    cocotb.start_soon(set_input(ptp, dut.rst_ni, 1))

    for _ in range(3):
        await Timer(ptp.clk_cycle, ptp.clk_cycle_unit)


async def send_stream(ptp, dut, stream, oep, lp, layer_repetition):
    """Send the configuration and data stream to the DUT."""
    if oep.SERIAL == 0:
        status_sec = stream[strdic.stream_parallel_dict["status"]]
        sdict = strdic.status_dict

        cocotb.start_soon(set_input(ptp, dut.status_reg_enable_i, 1))
        cocotb.start_soon(set_input(ptp, dut.data_mode_i, status_sec[sdict["data_mode"]]))

        if hasattr(dut, "gemm_mode_i"):
            gemm_mode_value = status_sec[sdict["gemm_mode"]]
            if gemm_mode_value == []:
                gemm_mode_value = 0
            cocotb.start_soon(set_input(ptp, dut.gemm_mode_i, gemm_mode_value))

        if hasattr(dut, "raw_wght_i"):
            raw_wght_value = 1 if (getattr(lp, "fully_connected", 0) or getattr(lp, "gemm_mode", 0)) else 0
            cocotb.start_soon(set_input(ptp, dut.raw_wght_i, raw_wght_value))
        cocotb.start_soon(set_input(ptp, dut.fraction_bit_i, status_sec[sdict["realfactor"]]))

        cocotb.start_soon(set_input(ptp, dut.needed_cycles_i, status_sec[sdict["needed_refreshes"]]))
        cocotb.start_soon(set_input(ptp, dut.needed_x_cls_i, status_sec[sdict["used_X_cluster"]]))
        cocotb.start_soon(set_input(ptp, dut.needed_y_cls_i, status_sec[sdict["used_Y_cluster"]]))
        cocotb.start_soon(set_input(ptp, dut.needed_iact_cycles_i, status_sec[sdict["needed_Iact_writes"]]))

        cocotb.start_soon(set_input(ptp, dut.filters_i, status_sec[sdict["used_psum_per_PE"]]))
        cocotb.start_soon(set_input(ptp, dut.wght_addr_len_i, status_sec[sdict["used_wght_addr_per_PE"]]))

        cocotb.start_soon(set_input(ptp, dut.bano_cluster_mode_i, 0))
        cocotb.start_soon(set_input(ptp, dut.af_cluster_mode_i, status_sec[sdict["autofunction"]]))
        cocotb.start_soon(set_input(ptp, dut.pooling_cluster_mode_i, status_sec[sdict["poolingmode"]]))
        cocotb.start_soon(set_input(ptp, dut.delay_psum_glb_i, status_sec[sdict["psum_delay"]]))

        cocotb.start_soon(set_input(ptp, dut.input_activations_i, status_sec[sdict["used_iact_per_PE"]]))
        cocotb.start_soon(set_input(ptp, dut.iact_write_addr_t_i, status_sec[sdict["iact_addr_len"]]))
        cocotb.start_soon(set_input(ptp, dut.iact_write_data_t_i, status_sec[sdict["iact_data_len"]]))
        cocotb.start_soon(set_input(ptp, dut.kernel_per_pe_cluster_i, status_sec[sdict["kernel_per_pe_cluster"]]))

        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        cocotb.start_soon(set_input(ptp, dut.compute_mask_i, status_sec[sdict["usePEs"]]))
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

        def _pack_router_modes(router_cfg, num_glb, router_bits):
            packed = 0
            for cl_x in range(oep.Clusters_X):
                for cl_y in range(oep.Clusters_Y):
                    for router in range(num_glb):
                        shift = router_bits * (router + num_glb * (cl_y + oep.Clusters_Y * cl_x))
                        packed |= int(router_cfg[cl_x][cl_y][router]) << shift
            return packed

        cocotb.start_soon(
            set_input(
                ptp,
                dut.router_mode_iact_i,
                _pack_router_modes(status_sec[sdict["router_iact"]], oep.NUM_GLB_IACT, oep.Iact_Router_Bits),
            )
        )
        cocotb.start_soon(
            set_input(
                ptp,
                dut.router_mode_wght_i,
                _pack_router_modes(status_sec[sdict["router_wght"]], oep.NUM_GLB_WGHT, oep.Wght_Router_Bits),
            )
        )
        cocotb.start_soon(
            set_input(
                ptp,
                dut.router_mode_psum_i,
                _pack_router_modes(status_sec[sdict["router_psum"]], oep.NUM_GLB_PSUM, oep.Psum_Router_Bits),
            )
        )

        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        cocotb.start_soon(set_input(ptp, dut.status_reg_enable_i, 0))
    else:
        pdict = strdic.stream_parallel_dict
        logger.info("DMA stream sections (words each): %s", [len(section) for section in stream])
        for name in ("trans_cycles_iact", "trans_cycles_wght", "trans_cycles_psum"):
            try:
                logger.info("DUT expects %s = %d", name, int(getattr(dut, name).value))
            except Exception:
                pass

        cocotb.start_soon(set_input(ptp, dut.enable_dma_i, 1))

        for word in stream[pdict["status"]]:
            cocotb.start_soon(set_input(ptp, dut.data_dma_i, int(word)))
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

        for name in ("trans_cycles_iact", "trans_cycles_wght", "trans_cycles_psum"):
            try:
                logger.info("DUT expects %s = %d", name, int(getattr(dut, name).value))
            except Exception as exc:
                logger.info("DUT %s unreadable (%s)", name, type(exc).__name__)
        try:
            logger.info("DUT compute_mask_reg = %s", hex(int(dut.compute_mask_reg.value)))
        except Exception as exc:
            logger.info("DUT compute_mask_reg unreadable (%s)", type(exc).__name__)
        for name in ("send_data_out", "store_in_psum", "fully_connected_layer"):
            try:
                logger.info("DUT %s = %d", name, int(getattr(dut, name).value))
            except Exception as exc:
                logger.info("DUT %s unreadable (%s)", name, type(exc).__name__)
        logger.info(
            "Host will send: iact %d, wght %d, psum %d, quantize %d words",
            len(stream[pdict["iact"]]),
            len(stream[pdict["wght"]]),
            len(stream[pdict["psum"]]),
            len(stream[pdict["quantize"]]),
        )

        for word in stream[pdict["iact"]]:
            cocotb.start_soon(set_input(ptp, dut.data_dma_i, int(word)))
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

        for word in stream[pdict["wght"]]:
            cocotb.start_soon(set_input(ptp, dut.data_dma_i, int(word)))
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

        psum_sec = stream[pdict["psum"]]
        index = 0
        while index < len(psum_sec):
            cocotb.start_soon(set_input(ptp, dut.data_dma_i, int(psum_sec[index])))
            if random.random() < 1.0:
                index += 1
                cocotb.start_soon(set_input(ptp, dut.enable_dma_i, 1))
            else:
                cocotb.start_soon(set_input(ptp, dut.enable_dma_i, 0))
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

        for word in stream[pdict["quantize"]]:
            cocotb.start_soon(set_input(ptp, dut.data_dma_i, int(word)))
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        cocotb.start_soon(set_input(ptp, dut.enable_dma_i, 0))
        cocotb.start_soon(set_input(ptp, dut.ready_dma_i, 1))


async def write_iact(ptp, dut, stream, oep, lp):
    """Write input activations over the parallel interface."""
    if lp.skipIact != 1:
        while dut.iact_ready_o.value == 0:
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        for position in range(len(stream[0][0][0])):
            iact_enable_signal = 0
            iact_transmission = 0
            for x_cluster in range(oep.Clusters_X):
                for y_cluster in range(oep.Clusters_Y):
                    for router in range(oep.NUM_GLB_IACT):
                        try:
                            lane = router + y_cluster * oep.NUM_GLB_IACT + x_cluster * oep.NUM_GLB_IACT * oep.Clusters_Y
                            iact_transmission += int(stream[x_cluster][y_cluster][router][position]) << (
                                lane * oep.IACT_Trans_Bitwidth
                            )
                            iact_enable_signal += 1 << lane
                        except Exception:
                            pass
            cocotb.start_soon(set_input(ptp, dut.iact_data_i, iact_transmission))
            cocotb.start_soon(set_input(ptp, dut.iact_enable_i, iact_enable_signal))
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        cocotb.start_soon(set_input(ptp, dut.iact_data_i, 0))
        cocotb.start_soon(set_input(ptp, dut.iact_enable_i, 0))


async def write_wght(ptp, dut, stream, oep, lp):
    """Write weights over the parallel interface."""
    if lp.skipWght != 1:
        all_ready = (1 << (oep.Clusters_X * oep.Clusters_Y * oep.NUM_GLB_WGHT)) - 1
        while dut.wght_ready_o.value != all_ready:
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

        cocotb.start_soon(set_input(ptp, dut.wght_enable_i, all_ready))
        for position in range(len(stream[0][0][0])):
            wght_enable_signal = 0
            wght_transmission = 0
            for x_cluster in range(oep.Clusters_X):
                for y_cluster in range(oep.Clusters_Y):
                    for router in range(oep.NUM_GLB_WGHT):
                        try:
                            lane = router + y_cluster * oep.NUM_GLB_WGHT + x_cluster * oep.NUM_GLB_WGHT * oep.Clusters_Y
                            wght_transmission += int(stream[x_cluster][y_cluster][router][position]) << (
                                lane * oep.WGHT_Trans_Bitwidth
                            )
                            wght_enable_signal += 1 << lane
                        except Exception:
                            pass
            cocotb.start_soon(set_input(ptp, dut.wght_data_i, wght_transmission))
            cocotb.start_soon(set_input(ptp, dut.wght_enable_i, wght_enable_signal))
            await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        cocotb.start_soon(set_input(ptp, dut.wght_data_i, 0))
        cocotb.start_soon(set_input(ptp, dut.wght_enable_i, 0))


async def write_bias(ptp, dut, stream, oep, lp):
    """Write bias values over the parallel psum interface."""
    cocotb.start_soon(
        set_input(ptp, dut.psum_enable_i, (1 << (oep.Clusters_X * oep.Clusters_Y * oep.NUM_GLB_PSUM)) - 1)
    )
    for position in range(len(stream[0][0][0])):
        psum_transmission = 0
        for x_cluster in range(oep.Clusters_X):
            for y_cluster in range(oep.Clusters_Y):
                for router in range(oep.NUM_GLB_PSUM):
                    lane = router + y_cluster * oep.NUM_GLB_PSUM + x_cluster * oep.NUM_GLB_PSUM * oep.Clusters_Y
                    psum_transmission += int(stream[x_cluster][y_cluster][router][position]) << (
                        lane * oep.PSUM_Trans_Bitwidth
                    )
        cocotb.start_soon(set_input(ptp, dut.psum_data_i, psum_transmission))
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
    cocotb.start_soon(set_input(ptp, dut.psum_data_i, 0))
    cocotb.start_soon(set_input(ptp, dut.psum_enable_i, 0))


async def await_enable_signal(ptp, dut):
    """Wait for DMA enable signal from the DUT."""
    cocotb.start_soon(set_input(ptp, dut.ready_dma_i, 1))
    while dut.enable_dma_o.value != 1:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)


def _signal_is(handle, expected):
    """True when a signal reads exactly `expected`; False while it holds X/Z."""
    try:
        return int(handle.value) == expected
    except ValueError:
        return False


def _fsm_state_note(dut):
    """' (main FSM in state N)' when readable, else an empty string."""
    try:
        return " (main FSM in state {})".format(int(dut.fsm_current_state.value))
    except Exception:
        return ""


async def await_ready_signal(ptp, dut, settle_cycles=5000, max_wait_cycles=120000000, report_every=200000):
    """Wait until the DUT finishes the current layer and asserts ready_dma_o again."""
    for _ in range(settle_cycles):
        if not _signal_is(dut.ready_dma_o, 1):
            break
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
    else:
        logger.warning(
            "ready_dma_o stayed high for %d cycles%s; the completion "
            "wait below cannot be trusted for this layer.",
            settle_cycles,
            _fsm_state_note(dut),
        )

    for cycle in range(max_wait_cycles):
        if _signal_is(dut.ready_dma_o, 1):
            return
        if cycle and cycle % report_every == 0:
            logger.info("Still waiting for the layer to finish after %d cycles%s", cycle, _fsm_state_note(dut))
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

    raise TimeoutError(
        "ready_dma_o never came back high within {} cycles{} - the accelerator "
        "did not finish the layer.".format(max_wait_cycles, _fsm_state_note(dut))
    )


async def send_enable_conv(ptp, dut, layer_params, layer_repetition, oep):
    """Send enable signals for convolution layer operation."""
    cocotb.start_soon(
        set_input(ptp, dut.psum_enable_i, (1 << (oep.Clusters_X * oep.Clusters_Y * oep.NUM_GLB_PSUM)) - 1)
    )

    match layer_params.single_cluster_computation:
        case 1:
            cycles = math.ceil(
                (layer_params.filters * layer_params.output_shape[1] * layer_params.output_shape[2])
                / 2
                / (oep.Clusters_X * oep.Clusters_Y * oep.NUM_GLB_PSUM)
            )
        case 2:
            cycles = math.ceil(
                (layer_params.filters * layer_params.output_shape[1] * layer_params.output_shape[2])
                / (2 * oep.Clusters_X * oep.Clusters_Y * oep.NUM_GLB_PSUM)
            )
        case _:
            cycles = math.ceil(layer_params.filters / layer_params.needed_wght_transmissions / 2) * math.ceil(
                layer_params.needed_refreshes_mx[layer_repetition][0] / layer_params.used_Y_cluster
            )

    for _ in range(int(cycles)):
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)

    cocotb.start_soon(set_input(ptp, dut.psum_enable_i, 0))


async def send_enable_dw(ptp, dut, layer_params, layer_repetition, oep):
    """Send enable signals for depthwise convolution layer operation."""
    cocotb.start_soon(
        set_input(ptp, dut.psum_enable_i, (1 << (oep.Clusters_X * oep.Clusters_Y * oep.NUM_GLB_PSUM)) - 1)
    )
    cycles = math.ceil(layer_params.needed_refreshes_mx[layer_repetition][0] / layer_params.used_Y_cluster / 2)
    for _ in range(int(cycles)):
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
    cocotb.start_soon(set_input(ptp, dut.psum_enable_i, 0))


async def send_enable_dense(ptp, dut, layer_params, layer_repetition, oep):
    """Send enable signals for dense (fully-connected) layer operation."""
    cocotb.start_soon(
        set_input(ptp, dut.psum_enable_i, (1 << (oep.Clusters_X * oep.Clusters_Y * oep.NUM_GLB_PSUM)) - 1)
    )
    for _ in range(math.ceil(layer_params.used_psum_per_PE / 2)):
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
    cocotb.start_soon(set_input(ptp, dut.psum_enable_i, 0))