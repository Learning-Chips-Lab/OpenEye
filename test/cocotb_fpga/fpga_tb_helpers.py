# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

import logging
import os

import cocotb
from cocotb.triggers import Timer, ValueChange
from cocotb.utils import get_sim_time

import open_eye.rtl_test_utils as rtl_test_utils
import open_eye.timing_parameters as tp


FSM_STATES = {
    0: "IDLE",
    1: "GET_PARAMETERS",
    2: "GET_ROUTER_CONFIG",
    3: "GET_IACT",
    4: "GET_WGHT",
    5: "GET_BIAS",
    6: "GET_QUANTIZE",
    7: "START_CONVERTER",
    8: "CONVERT_IACT",
    9: "WAIT_CYCLE",
    10: "WAIT_FOR_RESULTS",
    11: "RECEIVE_PSUMS_TO_IACT",
    12: "MAXPOOLING_READ",
    13: "MAXPOOLING_SEND",
    14: "MAXPOOLING_WAIT",
}


class CustomSimTimeFormatter(logging.Formatter):
    """Custom logging formatter that prepends simulation time in nanoseconds."""

    def format(self, record):
        try:
            sim_time = get_sim_time("ns")
            sim_time_str = f"{sim_time:10.2f}ns"
        except Exception:
            sim_time_str = "  -.--ns"

        msg = super().format(record)
        return f"{sim_time_str} {msg}"


async def setup_file_logging(default_level: int = logging.INFO) -> logging.Logger:
    """Configure optional file logging with simulation timestamps."""
    logger = logging.getLogger("cocotb")
    log_path = os.getenv("COCOTB_LOG_FILE_PATH")
    if not log_path:
        return logger

    log_path = os.path.abspath(log_path)
    for h in logger.handlers[:]:
        if isinstance(h, logging.FileHandler):
            logger.removeHandler(h)

    fh = logging.FileHandler(log_path, mode="w")
    raw_level = os.getenv("LOGGER_LEVEL")
    level = int(raw_level) if raw_level else default_level
    fh.setLevel(level)
    fh.setFormatter(CustomSimTimeFormatter("%(levelname)-8s %(name)-20s %(message)s"))

    logger.addHandler(fh)
    logger.info("File logging started at sim time %s ns", cocotb.utils.get_sim_time("ns"))
    return logger


def create_port_timing_params() -> tp.PortTimingParameters:
    """Initialize PortTimingParameters from clock environment variables."""
    ptp = tp.PortTimingParameters()
    ptp.initiate_params(
        int(os.environ["CLOCK_LEN"]),
        os.environ["CLOCK_UNIT"],
        int(os.environ["CLOCK_DELAY_INPUT"]),
        os.environ["CLOCK_DELAY_UNIT_INPUT"],
        int(os.environ["CLOCK_DELAY_OUTPUT"]),
        os.environ["CLOCK_DELAY_UNIT_OUTPUT"],
    )
    return ptp


def decode_state(signal_val) -> str:
    if not signal_val.is_resolvable:
        return f"UNRESOLVED ({signal_val.binstr})"
    val_int = int(signal_val)
    return FSM_STATES.get(val_int, f"UNKNOWN ({val_int})")


async def monitor_fsm(dut, signal, name="FSM"):
    dut._log.info("[%s] Start-State: %s", name, decode_state(signal.value))
    while True:
        await ValueChange(signal)
        dut._log.info("[%s] -> %s", name, decode_state(signal.value))


def start_debug_monitors(ptp, dut, openeye_parameter):
    """Spawn optional RTL signal/buffer monitors controlled by environment variables."""
    env = os.environ

    if env.get("OPENEYE_PROBE_FSM"):
        cocotb.start_soon(rtl_test_utils.probe_fsm_states(ptp, dut, oep=openeye_parameter))
        cocotb.start_soon(rtl_test_utils.monitor_iact_handoff(ptp, dut))
    elif env.get("DUMP_PSUM_BUFFERS"):
        cocotb.start_soon(rtl_test_utils.monitor_iact_handoff(ptp, dut))

    if env.get("TRACE_CONVERTER_GATE"):
        cocotb.start_soon(rtl_test_utils.trace_converter_gate(ptp, dut, openeye_parameter, col=0, row=0))
        cocotb.start_soon(rtl_test_utils.trace_converter_gate(ptp, dut, openeye_parameter, col=0, row=1))

    if env.get("DUMP_IACT_BUFFER"):
        async def _dump_buf():
            for _ in range(400):
                await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
            rtl_test_utils.dump_iact_buffer_values(dut, openeye_parameter)

        cocotb.start_soon(_dump_buf())

    if env.get("DUMP_CLUSTER_IACT"):
        cocotb.start_soon(rtl_test_utils.monitor_cluster_iact(ptp, dut, openeye_parameter))
        cocotb.start_soon(rtl_test_utils.monitor_pe_iact(ptp, dut, openeye_parameter))
        cocotb.start_soon(rtl_test_utils.monitor_converter_store(ptp, dut, openeye_parameter))

    if env.get("TRACE_PSUM_CAPTURE"):
        cocotb.start_soon(rtl_test_utils.trace_psum_capture(ptp, dut, openeye_parameter))
        cocotb.start_soon(rtl_test_utils.trace_bias_load(ptp, dut, openeye_parameter))

    if env.get("TRACE_POOLING"):
        cocotb.start_soon(rtl_test_utils.trace_pooling(ptp, dut, max_lines=4000))

    if env.get("TRACE_ALL_PE"):
        cocotb.start_soon(rtl_test_utils.trace_all_pe_states(ptp, dut, openeye_parameter, max_lines=4000))

    simple_monitors = (
        ("TRACE_CONV_WRITEBACK", rtl_test_utils.trace_conv_writeback),
        ("TRACE_RAM_WRITES", rtl_test_utils.trace_ram_writes),
        ("TRACE_WB_EVENTS", rtl_test_utils.trace_wb_events),
    )
    for flag, fn in simple_monitors:
        if env.get(flag):
            cocotb.start_soon(fn(ptp, dut))

    oep_monitors = (
        ("TRACE_CONVERT_WINDOW", rtl_test_utils.trace_convert_window),
        ("DUMP_CONVERT_LIMITS", rtl_test_utils.dump_convert_iact_limits),
        ("TRACE_IACT_LANES", rtl_test_utils.trace_iact_lanes),
        ("TRACE_PSUM_SLICES", rtl_test_utils.trace_psum_capture_slices),
        ("TRACE_PE_CALC", rtl_test_utils.trace_pe_calc_loop),
        ("PROBE_PSUM_STREAM", rtl_test_utils.probe_psum_stream),
        ("TRACE_CONVERTER", rtl_test_utils.trace_converter),
        ("TRACE_PE_SPADS", rtl_test_utils.trace_pe_spads),
        ("TRACE_PE_WADDR", rtl_test_utils.trace_pe_wght_addrs),
        ("TRACE_PE_WGHT", rtl_test_utils.trace_pe_wght_writes),
        ("TRACE_PE_PASSES", rtl_test_utils.trace_pe_pass_counts),
        ("TRACE_PE_IACT", rtl_test_utils.trace_pe_iact),
        ("TRACE_PE_PSUM", rtl_test_utils.trace_pe_psum),
    )
    for flag, fn in oep_monitors:
        if env.get(flag):
            cocotb.start_soon(fn(ptp, dut, openeye_parameter))