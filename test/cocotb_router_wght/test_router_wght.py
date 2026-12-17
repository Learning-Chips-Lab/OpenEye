# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of router_wght.v (combinational) for both modes.

Mode 0: source 0 goes to destinations 0 and 1. Mode 1: source 1 goes to destination 0.
A routed source sees the AND of the ready signals of its destinations, a source without a
route sees 1. Destinations without a route get enable 0 and data 0.
BREAK_REF=1 makes the reference wrong on purpose (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.triggers import Timer

HDL = Path(__file__).resolve().parents[2] / "hdl"
PORTS = 2
ROUTES = {0: {0: [0, 1]}, 1: {1: [0]}}


def reference(mode, data, enable, ready):
    out_data, out_enable, out_ready = [0] * PORTS, [0] * PORTS, [1] * PORTS
    for source, destinations in ROUTES[mode].items():
        out_ready[source] = int(all(ready[d] for d in destinations))
        for d in destinations:
            out_enable[d], out_data[d] = enable[source], data[source] if enable[source] else 0
    return out_data, out_enable, out_ready


def drive(dut, mode, data, enable, ready):
    dut.router_mode_i.value = mode
    for port in range(PORTS):
        getattr(dut, f"data_src_port_{port}").value = data[port]
        getattr(dut, f"enable_src_port_{port}").value = enable[port]
        getattr(dut, f"ready_dst_port_{port}").value = ready[port]


def read(dut):
    return tuple(
        [int(getattr(dut, f"{name}_port_{port}").value) for port in range(PORTS)]
        for name in ("data_dst", "enable_dst", "ready_src")
    )


@cocotb.test()
async def all_modes(dut):
    """Both modes with all enable/ready combinations and random data."""
    width = int(os.environ["WIDTH"])
    broken = os.environ.get("BREAK_REF") == "1"
    for mode in ROUTES:
        for bits in range(1 << (2 * PORTS)):
            enable = [(bits >> p) & 1 for p in range(PORTS)]
            ready = [(bits >> (PORTS + p)) & 1 for p in range(PORTS)]
            for _ in range(8):
                data = [random.getrandbits(width) for _ in range(PORTS)]
                drive(dut, mode, data, enable, ready)
                await Timer(1, unit="ns")
                assert read(dut) == reference(mode ^ broken, data, enable, ready), f"mode {mode}, {enable}, {ready}"


@cocotb.test()
async def no_leak_between_ports(dut):
    """Negative cases: the source without a route never reaches a destination; a missing ready blocks."""
    width = int(os.environ["WIDTH"])
    # Mode 1: source 0 has no route.
    drive(dut, 1, [(1 << width) - 1, 0], [1, 0], [1, 1])
    await Timer(1, unit="ns")
    out_data, out_enable, _ = read(dut)
    assert out_enable == [0, 0] and out_data == [0, 0], "mode 1: source 0 leaks"
    # Mode 0: source 1 has no route; destination 1 never gets anything from it.
    drive(dut, 0, [0, (1 << width) - 1], [0, 1], [1, 1])
    await Timer(1, unit="ns")
    out_data, out_enable, _ = read(dut)
    assert out_enable == [0, 0] and out_data == [0, 0], "mode 0: source 1 leaks"
    for blocked in (0, 1):  # mode 0 multicast: each destination alone blocks source 0
        ready = [1, 1]
        ready[blocked] = 0
        drive(dut, 0, [1, 1], [1, 1], ready)
        await Timer(1, unit="ns")
        assert read(dut)[2][0] == 0, f"destination {blocked} not ready must block source 0"


def run_router(tmp_path, width, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "router_wght.v")],
        toplevel="router_wght",
        module="test_router_wght",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"DATA_WIDTH": width},
        extra_env={
            "WIDTH": str(width), "BREAK_REF": str(int(broken)),
            **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {}),
        },
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("width", [1, 8, 24])
def test_router_wght(tmp_path, width):
    run_router(tmp_path, width)


def test_router_wght_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_router(tmp_path, 8, broken=True, testcase="all_modes")
