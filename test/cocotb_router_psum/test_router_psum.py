# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of router_psum.v (combinational) for all 8 modes.

Ports: 0 GLB, 1 neighbour cluster, 2 PE cluster. A routed source sees the AND of the ready
signals of its destinations, a source without a route sees 0. Destinations without a route
get enable 0 and data 0. BREAK_REF=1 makes the reference wrong on purpose (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.triggers import Timer

HDL = Path(__file__).resolve().parents[2] / "hdl"
PORTS = 3
ROUTES = {  # mode: {source: [destinations]}
    0: {0: [1], 1: [0]},
    1: {1: [2]},
    2: {2: [2]},
    3: {2: [1]},
    4: {0: [1], 1: [0]},
    5: {0: [2], 1: [0]},
    6: {0: [2], 2: [0]},
    7: {0: [1], 2: [0]},
}


def reference(mode, data, enable, ready):
    """Expected (data_dst, enable_dst, ready_src) of one mode."""
    out_data, out_enable, out_ready = [0] * PORTS, [0] * PORTS, [0] * PORTS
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
    """Every mode with all enable/ready combinations and random data."""
    width = int(os.environ["WIDTH"])
    broken = os.environ.get("BREAK_REF") == "1"
    for mode in ROUTES:
        for bits in range(1 << (2 * PORTS)):
            enable = [(bits >> p) & 1 for p in range(PORTS)]
            ready = [(bits >> (PORTS + p)) & 1 for p in range(PORTS)]
            data = [random.getrandbits(width) for _ in range(PORTS)]
            drive(dut, mode, data, enable, ready)
            await Timer(1, unit="ns")
            expected = reference(mode ^ broken, data, enable, ready)
            assert read(dut) == expected, f"mode {mode}, enable {enable}, ready {ready}"


@cocotb.test()
async def no_leak_between_ports(dut):
    """Negative cases: a source without a route never reaches any destination and never sees ready."""
    width = int(os.environ["WIDTH"])
    for mode, routes in ROUTES.items():
        for source in range(PORTS):
            if source in routes:
                continue
            data, enable = [0] * PORTS, [0] * PORTS
            data[source], enable[source] = (1 << width) - 1, 1
            drive(dut, mode, data, enable, [1] * PORTS)
            await Timer(1, unit="ns")
            out_data, out_enable, out_ready = read(dut)
            assert out_enable == [0] * PORTS and out_data == [0] * PORTS, f"mode {mode}: source {source} leaks"
            assert out_ready[source] == 0, f"mode {mode}: source {source} without route sees ready"


@cocotb.test()
async def missing_ready_blocks(dut):
    """Negative case: one destination not ready blocks the source."""
    for mode, routes in ROUTES.items():
        for source, destinations in routes.items():
            for blocked in destinations:
                ready = [1] * PORTS
                ready[blocked] = 0
                drive(dut, mode, [0] * PORTS, [1] * PORTS, ready)
                await Timer(1, unit="ns")
                assert read(dut)[2][source] == 0, f"mode {mode}, source {source}, destination {blocked} not ready"


def run_router(tmp_path, width, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "router_psum.v")],
        toplevel="router_psum",
        module="test_router_psum",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"DATA_WIDTH": width},
        extra_env={
            "WIDTH": str(width), "BREAK_REF": str(int(broken)),
            **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {}),
        },
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("width", [1, 20, 32])
def test_router_psum(tmp_path, width):
    run_router(tmp_path, width)


def test_router_psum_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_router(tmp_path, 20, broken=True, testcase="all_modes")
