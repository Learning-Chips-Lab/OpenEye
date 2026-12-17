# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of router_iact.v (combinational) for all 64 modes.

Ports (sources and destinations): 0 GLB/PE, 1 top, 2 side, 3 bottom.
mode[5:4] is the source, mode[3:0] the destinations (multicast).
Routes: GLB to all; top to PE and bottom; side to PE and top; bottom to PE and top.
The source sees the AND of the ready signals of its destinations. Details of the RTL that the
reference copies (not used by the system modes):
- top -> side: no enable, but the source still waits for ready of the side port.
- side -> bottom: enable is set, data only with LEFT_CLUSTER, the source never sees ready.
- bottom -> side: no enable, the source never sees ready.
- top -> top, side -> side, bottom -> bottom: ignored.
The ready of the sources that are not selected is not checked. The missing routes are intended:
no route goes back to its port and top/bottom never reach the side, so iacts cannot loop.
BREAK_REF=1 makes the reference wrong on purpose (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.triggers import Timer

HDL = Path(__file__).resolve().parents[2] / "hdl"
PORTS = 4
SUPPORTED = {0: {0, 1, 2, 3}, 1: {0, 3}, 2: {0, 1, 3}, 3: {0, 1}}
NEVER_READY = {(2, 3), (3, 2)}  # selected destination forces the source ready to 0
SYSTEM_MODES = (9, 25, 17, 11, 49, 51)  # used by router_configurator, also with iact rotation


def reference(mode, data, enable, ready, left):
    source, mask = mode >> 4, mode & 0xF
    out_data, out_enable = [0] * PORTS, [0] * PORTS
    source_ready = 1
    for d in range(PORTS):
        if not (mask >> d) & 1:
            continue
        if d in SUPPORTED[source]:
            out_enable[d] = enable[source]
            if enable[source] and ((source, d) != (2, 3) or left):
                out_data[d] = data[source]
            source_ready &= 0 if (source, d) in NEVER_READY else ready[d]
        elif (source, d) == (1, 2):
            source_ready &= ready[2]
        elif (source, d) in NEVER_READY:
            source_ready = 0
    return out_data, out_enable, source_ready


def drive(dut, mode, data, enable, ready):
    dut.router_mode_i.value = mode
    for port in range(PORTS):
        getattr(dut, f"data_src_port_{port}").value = data[port]
        getattr(dut, f"enable_src_port_{port}").value = enable[port]
        getattr(dut, f"ready_dst_port_{port}").value = ready[port]


def read(dut, source):
    out_data = [int(getattr(dut, f"data_dst_port_{p}").value) for p in range(PORTS)]
    out_enable = [int(getattr(dut, f"enable_dst_port_{p}").value) for p in range(PORTS)]
    return out_data, out_enable, int(getattr(dut, f"ready_src_port_{source}").value)


@cocotb.test()
async def all_modes(dut):
    """All 64 modes with all ready combinations, enable on and off, random data on all sources."""
    width, left = int(os.environ["WIDTH"]), os.environ["LEFT"] == "1"
    broken = os.environ.get("BREAK_REF") == "1"
    for mode in range(64):
        for ready_bits in range(1 << PORTS):
            ready = [(ready_bits >> p) & 1 for p in range(PORTS)]
            for source_enable in (0, 1):
                data = [random.getrandbits(width) for _ in range(PORTS)]
                enable = [random.getrandbits(1) for _ in range(PORTS)]
                enable[mode >> 4] = source_enable
                drive(dut, mode, data, enable, ready)
                await Timer(1, unit="ns")
                expected = reference(mode ^ (broken << 1), data, enable, ready, left)
                assert read(dut, mode >> 4) == expected, f"mode {mode}, ready {ready}, enable {enable}"


@cocotb.test()
async def system_modes(dut):
    """The modes of the system: the data reaches every selected destination unchanged."""
    width = int(os.environ["WIDTH"])
    for mode in SYSTEM_MODES:
        source, mask = mode >> 4, mode & 0xF
        for _ in range(20):
            value = random.getrandbits(width)
            data = [random.getrandbits(width) for _ in range(PORTS)]
            data[source] = value
            enable = [0] * PORTS
            enable[source] = 1
            drive(dut, mode, data, enable, [1] * PORTS)
            await Timer(1, unit="ns")
            out_data, out_enable, source_ready = read(dut, source)
            for d in range(PORTS):
                selected = (mask >> d) & 1
                assert out_enable[d] == selected, f"mode {mode}, destination {d}"
                assert out_data[d] == (value if selected else 0), f"mode {mode}, destination {d}"
            assert source_ready == 1


@cocotb.test()
async def unsupported_routes_never_transfer(dut):
    """Negative case: on a route the RTL does not have, enable and ready are never both high."""
    width = int(os.environ["WIDTH"])
    for source in range(PORTS):
        for d in range(PORTS):
            if d in SUPPORTED[source] and (source, d) not in NEVER_READY:
                continue
            mode = (source << 4) | (1 << d)
            drive(dut, mode, [(1 << width) - 1] * PORTS, [1] * PORTS, [1] * PORTS)
            await Timer(1, unit="ns")
            _, out_enable, source_ready = read(dut, source)
            assert not (out_enable[d] and source_ready), f"source {source} -> destination {d} completes a transfer"


@cocotb.test()
async def missing_ready_blocks(dut):
    """Negative case: each selected destination that is not ready blocks a multicast on its own."""
    for mode in SYSTEM_MODES:
        source, mask = mode >> 4, mode & 0xF
        for blocked in (d for d in range(PORTS) if (mask >> d) & 1):
            ready = [1] * PORTS
            ready[blocked] = 0
            drive(dut, mode, [0] * PORTS, [1] * PORTS, ready)
            await Timer(1, unit="ns")
            assert read(dut, source)[2] == 0, f"mode {mode}: destination {blocked} not ready"


def run_router(tmp_path, width, left, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "router_iact.v")],
        toplevel="router_iact",
        module="test_router_iact",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"DATA_WIDTH": width, "LEFT_CLUSTER": int(left)},
        extra_env={
            "WIDTH": str(width), "LEFT": str(int(left)), "BREAK_REF": str(int(broken)),
            **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {}),
        },
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("left", [0, 1])
@pytest.mark.parametrize("width", [8, 24])
def test_router_iact(tmp_path, width, left):
    run_router(tmp_path, width, left)


def test_router_iact_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_router(tmp_path, 8, 0, broken=True, testcase="all_modes")
