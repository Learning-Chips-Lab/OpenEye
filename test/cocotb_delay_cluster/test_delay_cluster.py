# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of delay_cluster.v: data and enable are delayed by NUM_STAGES cycles, ready by one.

delay_psum_glb_i is not used by the RTL (fixed delay). BREAK_REF=1 makes the reference wrong
on purpose; the test must fail then (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

HDL = Path(__file__).resolve().parents[2] / "hdl"


def config():
    return int(os.environ["WIDTH"]), int(os.environ["STAGES"])


async def start(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    for name in ("rst_ni", "data_i", "enable_i", "ready_i", "delay_psum_glb_i"):
        getattr(dut, name).value = 0
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 1


@cocotb.test()
async def random_stream(dut):
    """Random data, enable and ready in every cycle; delay_psum_glb_i random, it must not matter."""
    width, stages = config()
    shift = 1 if os.environ.get("BREAK_REF") == "1" else 0
    await start(dut)
    sent = [(0, 0)] * stages  # (data, enable) of the cycles before, the reset values
    for _ in range(300):
        data, enable, ready = random.getrandbits(width), random.getrandbits(1), random.getrandbits(1)
        dut.data_i.value, dut.enable_i.value, dut.ready_i.value = data, enable, ready
        dut.delay_psum_glb_i.value = random.getrandbits(len(dut.delay_psum_glb_i))
        sent.append((data, enable))
        await FallingEdge(dut.clk_i)
        expected_data, expected_enable = sent[-stages - shift]
        assert int(dut.data_o.value) == expected_data
        assert int(dut.enable_o.value) == expected_enable
        assert int(dut.ready_o.value) == ready, "ready is delayed by one cycle"


@cocotb.test()
async def not_earlier(dut):
    """Negative case: one enable pulse must not show up before NUM_STAGES cycles, and only once."""
    width, stages = config()
    await start(dut)
    dut.data_i.value, dut.enable_i.value = (1 << width) - 1, 1
    await FallingEdge(dut.clk_i)
    dut.data_i.value, dut.enable_i.value = 0, 0
    for cycle in range(1, stages + 3):
        if cycle > 1:
            await FallingEdge(dut.clk_i)
        on = cycle == stages
        assert int(dut.enable_o.value) == int(on), f"cycle {cycle}"
        assert int(dut.data_o.value) == (((1 << width) - 1) if on else 0), f"cycle {cycle}"


@cocotb.test()
async def reset_clears(dut):
    """Negative case: the asynchronous reset drops all values in flight."""
    width, stages = config()
    await start(dut)
    dut.data_i.value, dut.enable_i.value, dut.ready_i.value = 5, 1, 1
    for _ in range(stages):
        await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 0
    await Timer(1, unit="ns")
    assert int(dut.enable_o.value) == 0 and int(dut.data_o.value) == 0 and int(dut.ready_o.value) == 0
    dut.rst_ni.value, dut.enable_i.value = 1, 0
    for _ in range(stages + 1):
        await FallingEdge(dut.clk_i)
        assert int(dut.enable_o.value) == 0, "nothing from before the reset may come out"


def run_delay(tmp_path, width, stages, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "delay_cluster.v")],
        toplevel="delay_cluster",
        module="test_delay_cluster",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"DATA_BITWIDTH": width, "NUM_STAGES": stages},
        extra_env={
            "WIDTH": str(width), "STAGES": str(stages), "BREAK_REF": str(int(broken)),
            **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {}),
        },
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("width,stages", [(20, 22), (20, 1), (8, 2), (32, 5)])
def test_delay_cluster(tmp_path, width, stages):
    run_delay(tmp_path, width, stages)


def test_delay_cluster_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_delay(tmp_path, 8, 3, broken=True, testcase="random_stream")
