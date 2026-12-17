# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of dsp_unit.v.

Two registers with a synchronous reset: m = a * b (0 while multi_en_i is low), then
p = c + m (adder_sel_i = 0) or c + d (adder_sel_i = 1), 0 while adder_en_i is low.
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
    return [int(os.environ[name]) for name in ("FAC1", "FAC2", "ADDI")]


def rand_signed(width):
    return random.randint(-(1 << (width - 1)), (1 << (width - 1)) - 1)


async def start(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    for name in ("rst_ni", "multi_en_i", "adder_en_i", "adder_sel_i", "a_in", "b_in", "c_in", "d_in"):
        getattr(dut, name).value = 0
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 1


@cocotb.test()
async def random_operations(dut):
    """Random operands, enables and selects in every cycle against a model of both registers."""
    fac1, fac2, addi = config()
    broken = os.environ.get("BREAK_REF") == "1"
    await start(dut)
    m_reg = 0
    for _ in range(600):
        a, b, c, d = rand_signed(fac1), rand_signed(fac2), rand_signed(addi), rand_signed(addi)
        multi_en, adder_en, sel = (random.random() < 0.7 for _ in range(3))
        for name, value in zip(("a_in", "b_in", "c_in", "d_in"), (a, b, c, d)):
            getattr(dut, name).value = value
        dut.multi_en_i.value, dut.adder_en_i.value, dut.adder_sel_i.value = int(multi_en), int(adder_en), int(sel)
        p_expected = wrap((c + d if sel else c + m_reg) + broken, addi) if adder_en else 0
        m_reg = wrap(a * b, fac1 + fac2) if multi_en else 0
        await FallingEdge(dut.clk_i)
        assert dut.p_out.value.to_signed() == p_expected, (a, b, c, d, multi_en, adder_en, sel)


@cocotb.test()
async def disabled_and_sync_reset(dut):
    """Negative cases: disabled adder gives 0, disabled multiplier adds 0, the reset is synchronous."""
    fac1, fac2, addi = config()
    await start(dut)
    dut.a_in.value, dut.b_in.value, dut.c_in.value, dut.d_in.value = 3, -2, 10, 100
    dut.multi_en_i.value, dut.adder_en_i.value = 0, 1
    await FallingEdge(dut.clk_i)
    await FallingEdge(dut.clk_i)
    assert dut.p_out.value.to_signed() == 10, "a disabled multiplier must contribute 0"
    dut.multi_en_i.value = 1
    await FallingEdge(dut.clk_i)
    await FallingEdge(dut.clk_i)
    assert dut.p_out.value.to_signed() == 4
    dut.adder_en_i.value = 0
    await FallingEdge(dut.clk_i)
    assert dut.p_out.value.to_signed() == 0, "a disabled adder must output 0"
    dut.adder_en_i.value = 1
    await FallingEdge(dut.clk_i)
    assert dut.p_out.value.to_signed() == 4
    dut.rst_ni.value = 0
    await Timer(1, unit="ns")
    assert dut.p_out.value.to_signed() == 4, "the reset is synchronous, it must wait for the clock"
    await FallingEdge(dut.clk_i)
    assert dut.p_out.value.to_signed() == 0, "reset"
    await FallingEdge(dut.clk_i)
    assert dut.p_out.value.to_signed() == 0, "no output while in reset"


def run_dsp(tmp_path, fac1, fac2, addi, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "dsp_unit.v")],
        toplevel="dsp_unit",
        module="test_dsp_unit",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"DATA_WIDTH_FAC1": fac1, "DATA_WIDTH_FAC2": fac2, "DATA_WIDTH_ADDI": addi},
        extra_env={"FAC1": str(fac1), "FAC2": str(fac2), "ADDI": str(addi), "BREAK_REF": str(int(broken)), **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {})},
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("fac1,fac2,addi", [(8, 8, 20), (8, 8, 16), (4, 6, 12), (8, 8, 32)])
def test_dsp_unit(tmp_path, fac1, fac2, addi):
    run_dsp(tmp_path, fac1, fac2, addi)


def test_dsp_unit_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_dsp(tmp_path, 8, 8, 20, broken=True, testcase="random_operations")
