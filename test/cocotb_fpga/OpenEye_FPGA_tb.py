# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

import logging
import os

import cocotb
import tensorflow as tf
from cocotb.clock import Clock
from cocotb.triggers import SimTimeoutError, with_timeout

import open_eye.execution_plan as exec_plan
import open_eye.generic_test_utils as gtu
import open_eye.host_output as host_output
import open_eye.layer_execution_state as les
import open_eye.rtl_test_utils as rtl_test_utils
import open_eye.stream_dicts as strdic
import open_eye.test_utils_main as tum
import open_eye.time_stamper as time_stamper
import fpga_tb_helpers as helpers

os.environ.setdefault("CLOCK_LEN", "10")
os.environ.setdefault("CLOCK_UNIT", "ns")
os.environ.setdefault("CLOCK_DELAY_INPUT", "100")
os.environ.setdefault("CLOCK_DELAY_UNIT_INPUT", "ps")
os.environ.setdefault("CLOCK_DELAY_OUTPUT", "100")
os.environ.setdefault("CLOCK_DELAY_UNIT_OUTPUT", "ps")

def stream_storage_check_enabled():
    """Iact/wght/psum stream-storage checks after send_stream; OPENEYE_CHECK_STREAM_STORAGE=0 disables them."""
    return os.environ.get("OPENEYE_CHECK_STREAM_STORAGE", "1") != "0"


def pe_psum_check_enabled():
    """Check every PE's partial sums when results_ready rises; OPENEYE_CHECK_PE_PSUMS=0 disables it."""
    return os.environ.get("OPENEYE_CHECK_PE_PSUMS", "1") != "0"


def pe_operand_check_enabled():
    """Check every PE's iacts and weights at compute start (SPARSITY_EN=0); OPENEYE_CHECK_PE_OPERANDS=0 disables it."""
    return os.environ.get("OPENEYE_CHECK_PE_OPERANDS", "1") != "0"


time_printer = time_stamper.time_stamper()
_raw_log_level = os.getenv("LOGGER_LEVEL")
log_level = int(_raw_log_level) if _raw_log_level else logging.INFO
logger = logging.getLogger("cocotb")


async def _execute_single_artifact(
    dut,
    art: exec_plan.LayerArtifact,
    openeye_parameter,
    dram,
    rel_layers,
    layer_es,
    ptp,
    isolated_trial: bool,
    demo_dir: str = "demo",
    host_results: dict | None = None,
):
    """Execute and verify a single LayerArtifact on the DUT."""
    lpar = art.lpar
    layer_name = art.layer_name
    layer_number = art.layer_number
    l_type = str(lpar.layer_name)
    is_pooling = "pooling" in l_type

    if isolated_trial and lpar.use_layer_on_hw:
        logger.info(
            "=== Isolated Trial: resetting DUT before layer %d (%s) ===",
            layer_number,
            layer_name,
        )
        await cocotb.start_soon(
            rtl_test_utils.reset_all_signals(ptp, dut, openeye_parameter.SERIAL)
        )
        pdict = strdic.stream_parallel_dict
        dma_iact_words = (
            len(art.streams[0][pdict["iact"]])
            if (openeye_parameter.SERIAL != 0 and art.streams)
            else 0
        )
        if dma_iact_words == 0 and art.preloaded_iact_words:
            rtl_test_utils.preload_iact_storage(
                dut,
                art.preloaded_iact_words,
                openeye_parameter,
                branch_idx=art.iact_input_branch,
            )

    streams = art.streams
    packets = []  # DMA words of every transmission if the results go to the host
    previous = rel_layers["Previous_Layer"].get(layer_name, [])
    if host_results and previous and previous[0] in host_results:
        # The host builds the stream from the results it received, not from the reference.
        previous_lpar, results = host_results[previous[0]]
        content = [dram.fmap[layer_name], dram.weights[layer_name], dram.bias[layer_name]]
        streams = host_output.next_layer_streams(openeye_parameter, previous_lpar, lpar, results, content)
        assert list(streams.values()) == [art.streams[i] for i in range(len(streams))], (
            f"stream built from the received results differs from the reference (layer {layer_name})"
        )
        logger.info("Activations of %s taken from the received results of %s.", layer_name, previous[0])

    sent = {}  # last iact, wght and psum section sent for this layer
    finished_tiles = []  # PE references of the tiles whose results are already in the psum buffer
    for layer_repetition in range(lpar.needed_total_transmissions):
        # A tiled layer has its own parameters for every transmission.
        part = lpar.for_transmission(layer_repetition)
        is_tiled = part is not lpar
        is_last = layer_repetition == lpar.needed_total_transmissions - 1
        if lpar.use_layer_on_hw:
            logger.info(
                "Send stream No. %d with the name: %s", layer_number + 1, layer_name
            )
            if is_tiled:
                logger.info(
                    "Tile %d of %d: filter sets %d to %d, skip iact/wght/psum: %d/%d/%d",
                    layer_repetition + 1,
                    lpar.needed_total_transmissions,
                    part.filter_sets[0],
                    sum(part.filter_sets) - 1,
                    part.skipIact,
                    part.skipWght,
                    part.skipPsum,
                )
                if part.tile:
                    logger.info(
                        "Output rows %d to %d, input rows %d to %d",
                        part.tile[0],
                        sum(part.tile) - 1,
                        part.tile_first_iact_row,
                        part.tile_first_iact_row + part.iact_size_y - 1,
                    )
            fc_write_check = None
            if (
                os.environ.get("OPENEYE_CHECK_FC_WRITES")
                and not os.environ.get("OPENEYE_SKIP_FC_WRITE_CHECK")
                and "dense" in l_type
            ):
                fc_write_check = cocotb.start_soon(
                    rtl_test_utils.check_fc_activation_writes(
                        dut, openeye_parameter, part, dram.fmap[layer_name]
                    )
                )

            # A mismatch raises inside the check task, which fails the test right away.
            check_operands = pe_operand_check_enabled() and openeye_parameter.SPARSITY_EN == 0 and not is_pooling
            check_psums = pe_psum_check_enabled() and not is_pooling
            pe_reference = None
            if check_operands or check_psums:
                pe_reference = rtl_test_utils.build_pe_psum_reference(
                    openeye_parameter, part, layer_name, dram, art.ref_results
                )
            pe_operand_check = None
            if check_operands:
                pe_operand_check = cocotb.start_soon(
                    rtl_test_utils.check_pe_operands(
                        dut, openeye_parameter, part, pe_reference, layer_name, 0 if is_tiled else layer_repetition
                    )
                )
            pe_psum_check = None
            if check_psums and pe_reference is not None:
                pe_psum_check = cocotb.start_soon(
                    rtl_test_utils.check_pe_psums(dut, openeye_parameter, pe_reference, layer_name)
                )

            await cocotb.start_soon(
                rtl_test_utils.send_stream(
                    ptp,
                    dut,
                    streams[layer_repetition],
                    openeye_parameter,
                    part,
                    layer_repetition,
                )
            )
            logger.info("Stream is sent.")

            if stream_storage_check_enabled() and openeye_parameter.SERIAL != 0:
                pdict = strdic.stream_parallel_dict
                stream = streams[layer_repetition]
                # What a tile does not send (skip flags) must still be there from an earlier one.
                for name in ("iact", "wght", "psum"):
                    if name not in sent or len(stream[pdict[name]]):
                        sent[name] = stream[pdict[name]]
                assert rtl_test_utils.compare_iact_stream_storage(
                    dut, sent["iact"], openeye_parameter
                ), f"iact stream not stored correctly in BUFFER_A (layer {layer_name})"
                if not is_pooling:  # pooling has neither weights nor psums
                    result_groups = ()
                    if is_tiled and layer_repetition > 0 and part.output_filters is None:
                        # The finished tiles have replaced their biases by results.
                        if len(finished_tiles) == layer_repetition:
                            results_ok, result_groups = rtl_test_utils.compare_tile_results(
                                dut, openeye_parameter, finished_tiles, art.ref_results
                            )
                            assert results_ok, f"results of finished tiles are wrong in psum buffers (layer {layer_name})"
                        else:
                            result_groups = None
                    assert rtl_test_utils.compare_wght_stream_storage(
                        dut, sent["wght"], openeye_parameter
                    ), f"wght stream not stored correctly in wght_buffer (layer {layer_name})"
                    if result_groups is None:
                        logger.warning("Psum check after tile %d: no PE reference, skipping.", layer_repetition + 1)
                    else:
                        assert rtl_test_utils.compare_psum_stream_storage(
                            dut,
                            sent["psum"],
                            openeye_parameter,
                            fully_connected=bool(getattr(lpar, "fully_connected", 0)),
                            result_groups=result_groups,
                        ), f"psum stream not stored correctly in psum buffers (layer {layer_name})"

            if part.quantize_output:
                output_ok, words = await rtl_test_utils.compare_quantized_output(
                    dut, openeye_parameter, part, art.quantized_results
                )
                assert output_ok, f"quantized output is wrong (layer {layer_name}, transmission {layer_repetition + 1})"
                packets.append(words)
                if fc_write_check is not None:
                    await fc_write_check
            elif art.is_output_layer:
                await cocotb.start_soon(rtl_test_utils.await_enable_signal(ptp, dut))
                if fc_write_check is not None:
                    assert fc_write_check.done(), "FC activation RAM writes incomplete"
                    await fc_write_check

                if "depthwise" in l_type:
                    await cocotb.start_soon(
                        rtl_test_utils.compare_stream_Dw(
                            ptp,
                            dut,
                            layer_number,
                            layer_repetition,
                            part,
                            openeye_parameter,
                            layer_es,
                            dram,
                            log_level,
                            art.output_order,
                            rel_layers,
                        )
                    )
                elif "conv" in l_type:
                    await cocotb.start_soon(
                        rtl_test_utils.compare_stream_Conv(
                            ptp,
                            dut,
                            layer_number,
                            layer_repetition,
                            part,
                            openeye_parameter,
                            layer_es,
                            dram,
                            log_level,
                            art.output_order,
                            rel_layers,
                        )
                    )
                elif "dense" in l_type:
                    await cocotb.start_soon(
                        rtl_test_utils.compare_stream_Dense(
                            ptp,
                            dut,
                            layer_number,
                            layer_repetition,
                            part,
                            openeye_parameter,
                            layer_es,
                            dram,
                            log_level,
                            rel_layers,
                        )
                    )
                elif "pooling" in l_type:
                    await cocotb.start_soon(
                        rtl_test_utils.compare_stream_Pooling(
                            ptp,
                            dut,
                            layer_number,
                            layer_repetition,
                            part,
                            openeye_parameter,
                            layer_es,
                            dram,
                            log_level,
                            rel_layers,
                        )
                    )

                if os.environ.get("DUMP_PSUM_BUFFERS") and "dense" in l_type:
                    out_buf = dram.fmap["Output"][0]
                    for f in range(len(art.ref_results)):
                        logger.info(
                            "dense f=%2d ref=%s dut=%s",
                            f,
                            art.ref_results[f],
                            out_buf[f],
                        )

                if is_last or not is_tiled:
                    dram_ok = tum.compare_dram_with_ref(
                        lpar, art.ref_results, dram.fmap["Output"][0]
                    )
                    file_ok = True
                    if logging.DEBUG >= log_level and not is_tiled:  # the reference file is untiled
                        file_ok = gtu.check_results(
                            openeye_parameter,
                            os.path.join(demo_dir, f"layer_{l_type}", "dma_stream_ref.txt"),
                            f"demo/layer_{l_type}/output.txt",
                        )
                    assert dram_ok and file_ok, (
                        f"result check failed: values {'ok' if dram_ok else 'differ'}, "
                        f"reference file {'ok' if file_ok else 'differs'}"
                    )
            else:
                await cocotb.start_soon(rtl_test_utils.await_ready_signal(ptp, dut))
                time_printer.timestamp("Ready signal detected. Start new stream", logger)

            if pe_operand_check is not None:
                core = dut.OpenEye_Parallel
                assert pe_operand_check.done(), (
                    f"finished_cycles did not reach needed_cycles: {core.finished_cycles.value.to_unsigned()} "
                    f"of {core.needed_cycles_i_reg.value.to_unsigned()} (layer {layer_name})"
                )
            if pe_psum_check is not None:
                assert pe_psum_check.done(), f"PE psum check saw too few passes (layer {layer_name})"
            if is_tiled and part.output_filters is None and pe_reference is not None:
                finished_tiles.append(pe_reference)

        if (
            ("input" not in layer_name)
            and not art.is_output_layer
            and not lpar.output_to_host
            and (is_last or not is_tiled)
            and "flatten" not in layer_name
            and "concat" not in layer_name
        ):
            for output_layer, target_slot in art.target_slots:
                logger.info(
                    "Iact check context: layer %d (%s) -> %s [slot %d], repetition %d of %d",
                    layer_number,
                    layer_name,
                    output_layer,
                    target_slot,
                    layer_repetition,
                    lpar.needed_total_transmissions,
                )
                assert rtl_test_utils.compare_iact_storage(
                    ptp,
                    dut,
                    art.quantized_results,
                    openeye_parameter,
                    lpar,
                    slot_idx=target_slot,
                )

    if lpar.output_to_host and host_results is not None:
        host_results[layer_name] = (lpar, host_output.assemble_layer(packets, openeye_parameter, lpar))


async def run_rtl_simulation(dut, plan: exec_plan.ModelExecutionPlan, layer_es, ptp):
    """Stream precomputed DMA packets into the DUT (sequentially or as isolated layer trials)."""
    openeye_parameter = plan.openeye_parameter
    dram = plan.dram
    rel_layers = plan.rel_layers

    isolated_trials = bool(gtu.load_env_to_variable("ISOLATED_LAYER_TRIALS", 0))
    target_idx_raw = os.environ.get("TARGET_LAYER_IDX", "").strip()
    target_idx = int(target_idx_raw) if target_idx_raw != "" else None

    clk = Clock(dut.clk_i, ptp.clk_cycle, unit=ptp.clk_cycle_unit)
    cocotb.start_soon(clk.start())
    dut._log.info("Clock is %s %s", ptp.clk_cycle, ptp.clk_cycle_unit)

    if not isolated_trials:
        await cocotb.start_soon(
            rtl_test_utils.reset_all_signals(ptp, dut, openeye_parameter.SERIAL)
        )

    cocotb.start_soon(helpers.monitor_fsm(dut, dut.fsm_current_state))
    helpers.start_debug_monitors(ptp, dut, openeye_parameter)

    host_results = {}  # results that came back through the host, needed by the next layer
    for art in plan.artifacts:
        if target_idx is not None and art.layer_number != target_idx:
            continue

        current_les = les.LayerExecutionState() if isolated_trials else layer_es
        await _execute_single_artifact(
            dut=dut,
            art=art,
            openeye_parameter=openeye_parameter,
            dram=dram,
            rel_layers=rel_layers,
            layer_es=current_les,
            ptp=ptp,
            isolated_trial=isolated_trials,
            demo_dir=plan.demo_dir,
            host_results=host_results,
        )

    assert dut.rst_ni.value == 1, "rst_ni is not 1!"


async def execute_model(
    dut, only_files, sparse_iacts, sparse_wghts, layer_es, serial, ptp, model, rel_layers
):
    """Precompute all model references/streams first, then run RTL simulation if requested."""
    plan = exec_plan.precompute_model_artifacts(
        model=model,
        rel_layers=rel_layers,
        sparse_iacts=sparse_iacts,
        sparse_wghts=sparse_wghts,
        serial=serial,
        output_dir="demo/",
        write_files=True,
    )

    if only_files == 0:
        await run_rtl_simulation(dut, plan, layer_es, ptp)


# @cocotb.test()
async def model_test(dut):
    """Test the DUT with a given trained DNN model."""
    only_files, *_, sparse_iacts, sparse_wghts = exec_plan.envvars_to_vars()
    layer_es = les.LayerExecutionState()
    serial = 1
    ptp = helpers.create_port_timing_params()

    tf_model_path = os.environ["MODEL_PATH"]
    model = tf.keras.models.load_model(tf_model_path)
    rel_layers = exec_plan.build_layer_topology(model)
    trunc_model = exec_plan.truncate_model(model)

    await execute_model(
        dut, only_files, sparse_iacts, sparse_wghts, layer_es, serial, ptp, trunc_model, rel_layers
    )


@cocotb.test()
async def start_test_fpga(dut):
    """Main cocotb test entry point for FPGA verification."""
    global logger
    logger = await helpers.setup_file_logging(default_level=log_level)
    timeout_time = 15000000000
    timeout_unit = "ns"

    try:
        await with_timeout(single_layer_test(dut), timeout_time, timeout_unit)
    except SimTimeoutError:
        dut._log.error("Test did not finish in time!")
        raise


async def single_layer_test(dut):
    """Simulate a single layer or benchmark model using the OpenEye FPGA wrapper."""
    layer_es = les.LayerExecutionState()
    ptp = helpers.create_port_timing_params()

    plan_path = os.environ.get("PLAN_PATH", "").strip()
    if plan_path and os.path.exists(plan_path):
        logger.info("Loading precomputed execution plan from %s", plan_path)
        plan = exec_plan.load_execution_plan(plan_path)
        await run_rtl_simulation(dut, plan, layer_es, ptp)
        return

    (
        only_files,
        layer_mode,
        filters,
        kernelsize_x,
        kernelsize_y,
        inputsize_x,
        inputsize_y,
        outputsize,
        strides,
        channels,
        sparse_iacts,
        sparse_wghts,
    ) = exec_plan.envvars_to_vars()

    serial = 1
    trunc_model, rel_layers = exec_plan.load_benchmark_model(
        layer_mode,
        filters,
        kernelsize_x,
        kernelsize_y,
        inputsize_x,
        inputsize_y,
        strides,
        channels,
        outputsize,
    )

    await execute_model(
        dut, only_files, sparse_iacts, sparse_wghts, layer_es, serial, ptp, trunc_model, rel_layers
    )