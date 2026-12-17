# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit tests of the combinational selectors mux2.v, demux2.v and mux_iact.v.

BREAK_REF=1 makes the reference wrong on purpose; the test must fail then (checker sanity).
"""
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.triggers import Timer

HDL = Path(__file__).resolve().parents[2] / "hdl"


def broken():
    return os.environ.get("BREAK_REF") == "1"


@cocotb.test()
async def mux2_select(dut):
    """y = a if sel else b; the other input must never reach the output."""
    width = int(os.environ["WIDTH"])
    for _ in range(200):
        a, b, sel = random.getrandbits(width), random.getrandbits(width), random.getrandbits(1)
        dut.a_in.value, dut.b_in.value, dut.sel_i.value = a, b, sel
        await Timer(1, unit="ns")
        expected = (a if sel else b) ^ broken()
        assert int(dut.y_o.value) == expected, (a, b, sel)
        if a != b:
            assert int(dut.y_o.value) != (b if sel else a), "the unselected input must not pass"


@cocotb.test()
async def demux2_select(dut):
    """sel = 1 drives a_out, sel = 0 drives b_out; the other output is 0."""
    width = int(os.environ["WIDTH"])
    for _ in range(200):
        value, sel = random.getrandbits(width), random.getrandbits(1)
        dut.i.value, dut.sel_i.value = value, sel
        await Timer(1, unit="ns")
        assert int(dut.a_out.value) == (value if sel else 0) ^ broken(), (value, sel)
        assert int(dut.b_out.value) == (0 if sel else value), "the unselected output must be 0"


@cocotb.test()
async def mux_iact_select(dut):
    """a and b: input sel for sel < I_COUNT, else 0. c_i goes to all c_o."""
    width, count = int(os.environ["WIDTH"]), int(os.environ["COUNT"])
    sel_values = range(1 << count.bit_length())  # includes the values >= I_COUNT
    for _ in range(300):
        a = [random.getrandbits(width) for _ in range(count)]
        b = [random.getrandbits(1) for _ in range(count)]
        sel, c = random.choice(sel_values), random.getrandbits(1)
        dut.a_i.value = sum(v << (k * width) for k, v in enumerate(a))
        dut.b_i.value = sum(v << k for k, v in enumerate(b))
        dut.sel_i.value, dut.c_i.value = sel, c
        await Timer(1, unit="ns")
        valid = sel < count
        assert int(dut.a_o.value) == (a[sel] if valid else 0) ^ broken(), (a, sel)
        assert int(dut.b_o.value) == (b[sel] if valid else 0), (b, sel)
        assert int(dut.c_o.value) == (((1 << count) - 1) if c else 0), "c_i is sent to all inputs"


@cocotb.test()
async def mux_iact_out_of_range(dut):
    """Negative case: a select beyond I_COUNT gives 0, even if all inputs are ones."""
    width, count = int(os.environ["WIDTH"]), int(os.environ["COUNT"])
    dut.a_i.value, dut.b_i.value, dut.c_i.value = (1 << (width * count)) - 1, (1 << count) - 1, 0
    for sel in range(count, 1 << count.bit_length()):
        dut.sel_i.value = sel
        await Timer(1, unit="ns")
        assert int(dut.a_o.value) == 0 and int(dut.b_o.value) == 0, f"sel {sel}"


def run_module(tmp_path, toplevel, parameters, env, testcase, is_broken=False):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / f"{toplevel}.v")],
        toplevel=toplevel,
        module="test_mux",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters=parameters,
        extra_env={**env, "BREAK_REF": str(int(is_broken)), **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {})},
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("width", [1, 8, 20])
def test_mux2(tmp_path, width):
    run_module(tmp_path, "mux2", {"DATA_WIDTH": width}, {"WIDTH": str(width)}, "mux2_select")


@pytest.mark.parametrize("width", [1, 8, 20])
def test_demux2(tmp_path, width):
    run_module(tmp_path, "demux2", {"DATA_WIDTH": width}, {"WIDTH": str(width)}, "demux2_select")


@pytest.mark.parametrize("width,count", [(24, 3), (8, 1), (8, 2), (16, 4), (8, 5)])
def test_mux_iact(tmp_path, width, count):
    run_module(
        tmp_path, "mux_iact", {"WIDTH": width, "I_COUNT": count}, {"WIDTH": str(width), "COUNT": str(count)},
        "mux_iact_select|mux_iact_out_of_range",
    )


@pytest.mark.parametrize("toplevel,testcase", [("mux2", "mux2_select"), ("demux2", "demux2_select"), ("mux_iact", "mux_iact_select")])
def test_wrong_reference_fails(tmp_path, toplevel, testcase):
    parameters = {"WIDTH": 8, "I_COUNT": 3} if toplevel == "mux_iact" else {"DATA_WIDTH": 8}
    with pytest.raises(SystemExit):
        run_module(tmp_path, toplevel, parameters, {"WIDTH": "8", "COUNT": "3"}, testcase, is_broken=True)
