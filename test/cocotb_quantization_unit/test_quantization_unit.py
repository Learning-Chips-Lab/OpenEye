# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of quantization_unit.v.

Three pipeline stages: (mant * (psum + offset)) >>> shift, saturated to OUT_WIDTH bits.
en_i = 0 holds all stages. BREAK_REF=1 makes the reference wrong on purpose; the test must
fail then (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

HDL = Path(__file__).resolve().parents[2] / "hdl"
LATENCY = 3
NAMES = ("PSUM", "MANT", "OFFSET", "SHIFT", "OUT")


def config():
    return {name: int(os.environ[name]) for name in NAMES}


def rand_signed(width):
    return random.randint(-(1 << (width - 1)), (1 << (width - 1)) - 1)


def reference(c, mant, psum, offset, shift):
    value = (mant * (psum + offset)) >> shift  # Python >> on ints is arithmetic
    low, high = -(1 << (c["OUT"] - 1)), (1 << (c["OUT"] - 1)) - 1
    return min(max(value, low), high)


async def start(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    for name in ("rst_n", "en_i", "quant_mant", "psum_data", "quant_offset", "current_shift"):
        getattr(dut, name).value = 0
    await FallingEdge(dut.clk_i)
    dut.rst_n.value = 1


def random_inputs(c):
    psum = random.choice([rand_signed(c["PSUM"]), random.randint(-5000, 5000), -(1 << (c["PSUM"] - 1))])
    offset = random.choice([rand_signed(c["OFFSET"]), 0, random.randint(-100, 100)])
    mant = random.choice([rand_signed(c["MANT"]), 1, -(1 << (c["MANT"] - 1))])
    shift = random.randrange(1 << c["SHIFT"])
    return mant, psum, offset, shift


def apply(dut, mant, psum, offset, shift):
    dut.quant_mant.value, dut.psum_data.value = mant, psum
    dut.quant_offset.value, dut.current_shift.value = offset, shift


@cocotb.test()
async def random_values_with_stalls(dut):
    """A new value whenever en_i is high; the pipeline must keep every value while en_i is low."""
    c = config()
    broken = os.environ.get("BREAK_REF") == "1"
    await start(dut)
    pending, results = [], []
    for _ in range(1500):
        enable = random.random() < 0.7
        inputs = random_inputs(c)
        apply(dut, *inputs)  # inputs while en_i is low are random and must be ignored
        dut.en_i.value = int(enable)
        if enable:
            pending.append(reference(c, *inputs) + broken)
        await FallingEdge(dut.clk_i)
        if enable:
            results.append(dut.quantized_value.value.to_signed())
    # results[k] is the output after the k-th enabled edge; the value of input k comes LATENCY edges later.
    for k, expected in enumerate(pending[: len(results) - LATENCY + 1]):
        assert results[k + LATENCY - 1] == expected, f"value {k}"


@cocotb.test()
async def saturation(dut):
    """Negative case: values beyond OUT_WIDTH must not wrap, they stop at the limits."""
    c = config()
    await start(dut)
    dut.en_i.value = 1
    high, low = (1 << (c["OUT"] - 1)) - 1, -(1 << (c["OUT"] - 1))
    cases = [(1, high + 1, 0, 0, high), (1, low - 1, 0, 0, low), (-1, low, 0, 0, high), (1, 3 * high, 0, 0, high)]
    cases += [(1, high, 1, 0, high), (2, high, 0, 1, high), (1, -1, 0, 1, -1)]
    for mant, psum, offset, shift, expected in cases:
        apply(dut, mant, psum, offset, shift)
        for _ in range(LATENCY):
            await FallingEdge(dut.clk_i)
        assert dut.quantized_value.value.to_signed() == expected, (mant, psum, offset, shift)


@cocotb.test()
async def disabled_holds(dut):
    """Negative case: with en_i low the output keeps its value, new inputs do not pass."""
    c = config()
    await start(dut)
    dut.en_i.value = 1
    apply(dut, 1, 7, 0, 0)
    for _ in range(LATENCY):
        await FallingEdge(dut.clk_i)
    assert dut.quantized_value.value.to_signed() == 7
    dut.en_i.value = 0
    for _ in range(5):
        apply(dut, *random_inputs(c))
        await FallingEdge(dut.clk_i)
        assert dut.quantized_value.value.to_signed() == 7, "en_i = 0 must hold the output"
    dut.rst_n.value = 0
    await FallingEdge(dut.clk_i)
    assert dut.quantized_value.value.to_signed() == 0, "reset"


def run_quant(tmp_path, widths, broken=False, testcase=None):
    from cocotb_test.simulator import run

    psum, mant, offset, shift, out = widths
    run(
        verilog_sources=[str(HDL / "quantization_unit.v")],
        toplevel="quantization_unit",
        module="test_quantization_unit",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"PSUM_WIDTH": psum, "MANT_WIDTH": mant, "OFFSET_WIDTH": offset, "SHIFT_WIDTH": shift, "OUT_WIDTH": out},
        extra_env={
            **{name: str(value) for name, value in zip(NAMES, widths)}, "BREAK_REF": str(int(broken)),
            **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {}),
        },
        sim_build=str(tmp_path / "sim_build"),
    )


# (PSUM, MANT, OFFSET, SHIFT, OUT); 32/25/16/6/8 is close to the system configuration.
@pytest.mark.parametrize("widths", [(32, 8, 16, 5, 8), (32, 25, 16, 6, 8), (20, 8, 8, 5, 8), (16, 8, 20, 4, 4), (24, 12, 16, 5, 12)])
def test_quantization_unit(tmp_path, widths):
    run_quant(tmp_path, widths)


def test_quantization_unit_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_quant(tmp_path, (32, 8, 16, 5, 8), broken=True, testcase="random_values_with_stalls")
