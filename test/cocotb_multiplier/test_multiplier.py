# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of multiplier.v: registered signed product, 0 while disabled, 0 in reset.

BREAK_REF=1 makes the reference wrong on purpose; the test must fail then (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

HDL = Path(__file__).resolve().parents[2] / "hdl"


def wrap(value, width):
    value %= 1 << width
    return value - (1 << width) if value >> (width - 1) else value


def config():
    return [int(os.environ[name]) for name in ("FAC1", "FAC2", "PROD")]


def signed_values(width):
    low, high = -(1 << (width - 1)), (1 << (width - 1)) - 1
    return [low, high, -1, 0, 1] + [random.randint(low, high) for _ in range(300)]


async def start(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_ni.value, dut.multiplier_en_i.value, dut.factor_1.value, dut.factor_2.value = 0, 0, 0, 0
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 1


@cocotb.test()
async def random_products(dut):
    """Corner values (most negative, most positive) and random factors."""
    fac1, fac2, prod = config()
    broken = os.environ.get("BREAK_REF") == "1"
    await start(dut)
    for a in signed_values(fac1)[:40]:
        for b in random.sample(signed_values(fac2), 10):
            dut.factor_1.value, dut.factor_2.value, dut.multiplier_en_i.value = a, b, 1
            await FallingEdge(dut.clk_i)
            assert dut.product.value.to_signed() == wrap(a * b + broken, prod), (a, b)


@cocotb.test()
async def disabled_and_reset(dut):
    """Negative cases: a disabled multiplier gives 0, the asynchronous reset clears the product."""
    fac1, fac2, prod = config()
    await start(dut)
    dut.factor_1.value, dut.factor_2.value, dut.multiplier_en_i.value = -3, 5, 0
    for _ in range(3):
        await FallingEdge(dut.clk_i)
        assert dut.product.value.to_signed() == 0, "disabled"
    dut.multiplier_en_i.value = 1
    await FallingEdge(dut.clk_i)
    assert dut.product.value.to_signed() == wrap(-15, prod)
    dut.rst_ni.value = 0
    await Timer(1, unit="ns")
    assert dut.product.value.to_signed() == 0, "asynchronous reset"


def run_multiplier(tmp_path, fac1, fac2, prod, datatype=0, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "multiplier.v")],
        toplevel="multiplier",
        module="test_multiplier",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"DATATYPE": datatype, "DATA_WIDTH_FAC1": fac1, "DATA_WIDTH_FAC2": fac2, "DATA_WIDTH_PROD": prod},
        extra_env={"FAC1": str(fac1), "FAC2": str(fac2), "PROD": str(prod), "BREAK_REF": str(int(broken)), **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {})},
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("fac1,fac2,prod", [(8, 8, 16), (8, 8, 20), (4, 8, 12), (8, 8, 10)])
@pytest.mark.parametrize("datatype", [0, 1])
def test_multiplier(tmp_path, fac1, fac2, prod, datatype):
    run_multiplier(tmp_path, fac1, fac2, prod, datatype)


def test_multiplier_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_multiplier(tmp_path, 8, 8, 20, broken=True, testcase="random_products")
