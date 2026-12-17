# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of adder.v: registered sum, 0 while disabled, RESET_VALUE in reset.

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


def wrap(value, width):
    """Signed value of the lowest width bits."""
    value %= 1 << width
    return value - (1 << width) if value >> (width - 1) else value


async def start(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_ni.value, dut.adder_en_i.value, dut.summand_1_i.value, dut.summand_2_i.value = 0, 0, 0, 0
    await FallingEdge(dut.clk_i)


@cocotb.test()
async def random_sums(dut):
    """Random summands, also overflowing ones, with random enable."""
    width, reset_value = int(os.environ["WIDTH"]), int(os.environ["RESET_VALUE"])
    broken = os.environ.get("BREAK_REF") == "1"
    await start(dut)
    assert dut.sum_o.value.to_signed() == wrap(reset_value, width), "reset value"
    dut.rst_ni.value = 1
    for _ in range(500):
        a, b = (random.randrange(-(1 << (width - 1)), 1 << (width - 1)) for _ in range(2))
        enable = random.random() < 0.7
        dut.summand_1_i.value, dut.summand_2_i.value, dut.adder_en_i.value = a, b, int(enable)
        await FallingEdge(dut.clk_i)
        expected = wrap(a + b + broken, width) if enable else 0
        assert dut.sum_o.value.to_signed() == expected, (a, b, enable)


@cocotb.test()
async def disabled_and_reset(dut):
    """Negative cases: no sum while disabled, an asynchronous reset clears the output at once."""
    width, reset_value = int(os.environ["WIDTH"]), int(os.environ["RESET_VALUE"])
    await start(dut)
    dut.rst_ni.value = 1
    dut.summand_1_i.value, dut.summand_2_i.value, dut.adder_en_i.value = 5, 7, 1
    await FallingEdge(dut.clk_i)
    assert dut.sum_o.value.to_signed() == wrap(12, width)
    dut.adder_en_i.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk_i)
        assert dut.sum_o.value.to_signed() == 0, "a disabled adder must output 0"
    dut.adder_en_i.value = 1
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 0  # between two clock edges: asynchronous
    await cocotb.triggers.Timer(1, unit="ns")
    assert dut.sum_o.value.to_signed() == wrap(reset_value, width), "asynchronous reset"
    await FallingEdge(dut.clk_i)
    assert dut.sum_o.value.to_signed() == wrap(reset_value, width), "the sum must stay off in reset"


def run_adder(tmp_path, width, reset_value, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "adder.v")],
        toplevel="adder",
        module="test_adder",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"DATA_WIDTH_SUM": width, "RESET_VALUE": reset_value},
        extra_env={"WIDTH": str(width), "RESET_VALUE": str(reset_value), "BREAK_REF": str(int(broken)), **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {})},
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("width,reset_value", [(4, 0), (8, 3), (20, 0), (32, -5)])
def test_adder(tmp_path, width, reset_value):
    run_adder(tmp_path, width, reset_value)


def test_adder_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_adder(tmp_path, 8, 0, broken=True, testcase="random_sums")
