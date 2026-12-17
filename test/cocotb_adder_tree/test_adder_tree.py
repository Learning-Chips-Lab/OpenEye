# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of adder_tree.v: sum of all inputs after ceil(log2(N)) cycles (at least 1), valid_o with it.

BREAK_REF=1 makes the reference wrong on purpose; the test must fail then (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

HDL = Path(__file__).resolve().parents[2] / "hdl"


def stages(inputs):
    return 1 if inputs <= 1 else (inputs - 1).bit_length()


def config():
    return int(os.environ["INPUTS"]), int(os.environ["WIDTH"])


async def start(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_ni.value, dut.en_i.value, dut.data_i.value = 0, 0, 0
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 1


@cocotb.test()
async def random_pipeline(dut):
    """A new random vector in every cycle, enable random: the pipeline must keep every sum."""
    inputs, width = config()
    latency, broken = stages(inputs), os.environ.get("BREAK_REF") == "1"
    await start(dut)
    # (valid, sum) leaving the pipeline in the next cycles; an input leaves `latency` edges later.
    expected = [(0, 0)] * (latency - 1)
    for _ in range(400):
        values = [random.getrandbits(width) for _ in range(inputs)]
        enable = random.random() < 0.7
        dut.data_i.value = sum(v << (i * width) for i, v in enumerate(values))
        dut.en_i.value = int(enable)
        expected.append((int(enable), (sum(values) + broken) % (1 << width) if enable else 0))
        await FallingEdge(dut.clk_i)
        valid, total = expected.pop(0)
        assert int(dut.valid_o.value) == valid, (valid, total)
        if valid:
            assert int(dut.data_o.value) == total, (valid, total)


@cocotb.test()
async def disabled_gives_nothing(dut):
    """Negative case: inputs without en_i never give valid_o, and the output stays 0."""
    inputs, width = config()
    await start(dut)
    for _ in range(3 * stages(inputs) + 3):
        dut.data_i.value = random.getrandbits(inputs * width) | 1
        dut.en_i.value = 0
        await FallingEdge(dut.clk_i)
        assert int(dut.valid_o.value) == 0
        assert int(dut.data_o.value) == 0, "a disabled tree must not pass a sum"


@cocotb.test()
async def single_pulse_latency(dut):
    """One enable pulse: valid_o rises exactly after the latency, not earlier and only once."""
    inputs, width = config()
    latency = stages(inputs)
    await start(dut)
    values = [1 + i for i in range(inputs)]
    dut.data_i.value = sum(v << (i * width) for i, v in enumerate(values))
    dut.en_i.value = 1
    await FallingEdge(dut.clk_i)
    dut.en_i.value = 0
    dut.data_i.value = 0
    for cycle in range(1, latency + 4):
        if cycle > 1:
            await FallingEdge(dut.clk_i)
        assert int(dut.valid_o.value) == int(cycle == latency), f"cycle {cycle}"
        if cycle == latency:
            assert int(dut.data_o.value) == sum(values) % (1 << width)


def run_tree(tmp_path, inputs, width, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "adder_tree.v"), str(HDL / "adder.v")],
        toplevel="adder_tree",
        module="test_adder_tree",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"NUM_INPUTS": inputs, "DATA_WIDTH": width},
        extra_env={"INPUTS": str(inputs), "WIDTH": str(width), "BREAK_REF": str(int(broken)), **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {})},
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("inputs", [1, 2, 3, 4, 5, 7, 8, 9, 16])
@pytest.mark.parametrize("width", [8, 16])
def test_adder_tree(tmp_path, inputs, width):
    run_tree(tmp_path, inputs, width)


def test_adder_tree_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_tree(tmp_path, 5, 8, broken=True, testcase="random_pipeline")
