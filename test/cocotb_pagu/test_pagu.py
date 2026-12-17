# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit tests of the PAGU: pagu.v against a reference and the removal of unused loops in Python."""
import itertools
import os
import random
from pathlib import Path
from types import SimpleNamespace

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

HDL = Path(__file__).resolve().parents[2] / "hdl"
LIMIT_WIDTH, ADDR_WIDTH = 6, 9


def addresses(limits, incs):
    """Addresses of a loop nest, innermost loop first."""
    result = []
    for index in itertools.product(*(range(limit + 1) for limit in reversed(limits))):
        index = index[::-1]
        # A loop starts where the loop around it is, so every loop adds its increment per run.
        result.append(sum(i * inc for i, inc in zip(index, incs)))
    return result


def join(values, width):
    return sum((value % (1 << width)) << (i * width) for i, value in enumerate(values))


@cocotb.test()
async def random_loops(dut):
    """Random limits and increments with gaps between the steps, run more than once."""
    levels = int(os.environ["LEVELS"])
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_ni.value, dut.clear_i.value, dut.step_i.value, dut.limit_i.value, dut.inc_i.value = 0, 0, 0, 0, 0
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    for _ in range(40):
        limits = [random.choice((0, 0, 1, 2, 3)) for _ in range(levels)]
        incs = [random.randrange(-8, 50) for _ in range(levels)]
        dut.limit_i.value, dut.inc_i.value = join(limits, LIMIT_WIDTH), join(incs, ADDR_WIDTH)
        expected = [address % (1 << ADDR_WIDTH) for address in addresses(limits, incs)]
        # After the last step the nest starts again. Leave it somewhere in the third run.
        steps = (expected * 3)[: 2 * len(expected) + random.randrange(len(expected))]
        for address, following in zip(steps, steps[1:] + [None]):
            while random.random() < 0.2:
                dut.step_i.value = 0
                await FallingEdge(dut.clk_i)
            dut.step_i.value = 1
            await Timer(1, unit="ns")  # next_o is combinational
            assert int(dut.addr_o.value) == address, (limits, incs)
            assert following is None or int(dut.next_o.value) == following, (limits, incs)
            await FallingEdge(dut.clk_i)
        dut.clear_i.value = 1  # clear_i has priority over step_i
        await FallingEdge(dut.clk_i)
        dut.clear_i.value = 0


@cocotb.test()
async def hold_clear_and_reset(dut):
    """Negative cases: no step, no change; clear_i goes back to the start also together with
    step_i; the asynchronous reset goes back to the start without a clock edge."""
    levels = int(os.environ["LEVELS"])
    broken = os.environ.get("BREAK_REF") == "1"
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_ni.value, dut.clear_i.value, dut.step_i.value = 0, 0, 0
    limits, incs = [2] * levels, [3 + level for level in range(levels)]
    dut.limit_i.value, dut.inc_i.value = join(limits, LIMIT_WIDTH), join(incs, ADDR_WIDTH)
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    expected = addresses(limits, incs)
    for _ in range(4):
        dut.step_i.value = 1
        await FallingEdge(dut.clk_i)
    dut.step_i.value = 0
    await Timer(1, unit="ns")
    held = int(dut.addr_o.value)
    assert held == expected[4 % len(expected)] + broken
    for _ in range(5):
        await FallingEdge(dut.clk_i)
        assert int(dut.addr_o.value) == held, "the address must not move without step_i"
    dut.clear_i.value, dut.step_i.value = 1, 1
    await FallingEdge(dut.clk_i)
    dut.clear_i.value, dut.step_i.value = 0, 0
    await Timer(1, unit="ns")
    assert int(dut.addr_o.value) == 0, "clear_i has priority over step_i"
    for _ in range(3):
        dut.step_i.value = 1
        await FallingEdge(dut.clk_i)
    dut.step_i.value = 0
    dut.rst_ni.value = 0
    await Timer(1, unit="ns")
    assert int(dut.addr_o.value) == 0, "asynchronous reset"


def run_pagu(tmp_path, levels, broken=False, testcase=None):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "pagu.v")],
        toplevel="pagu",
        module="test_pagu",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"LEVELS": levels, "LIMIT_WIDTH": LIMIT_WIDTH, "ADDR_WIDTH": ADDR_WIDTH},
        extra_env={
            "LEVELS": str(levels), "BREAK_REF": str(int(broken)),
            **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {}),
        },
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("levels", range(1, 8))
def test_pagu(tmp_path, levels):
    run_pagu(tmp_path, levels)


def test_pagu_wrong_reference_fails(tmp_path):
    """Checker sanity: a wrong reference must fail."""
    with pytest.raises(SystemExit):
        run_pagu(tmp_path, 3, broken=True, testcase="hold_clear_and_reset")


def layer_with_loops(read, write, psum):
    from open_eye.layer_parameters import LayerParameters

    layer = LayerParameters.__new__(LayerParameters)
    layer.layer_name = "test_layer"
    layer._set_loops(("iact_read_limit", "iact_read_inc"), *read)
    layer._set_loops(("iact_write_limit", "iact_write_inc"), *write)
    layer._set_loops(("psum_pagu_limit", "psum_pagu_addr_inc", "psum_pagu_cluster_inc"), *psum)
    return layer


def levels(read=5, write=3, psum=5):
    return SimpleNamespace(
        PAGU_LEVELS_IACT_READ=read, PAGU_LEVELS_IACT_WRITE=write, PAGU_LEVELS_PSUM=psum, BUFFER_WIDTH_PSUM=10)


def test_unused_loops_are_removed():
    layer = layer_with_loops(
        read=[(0, 7), (0, 1), (3, 2), (0, 3), (4, 5)],
        write=[(0, 9), (2, 1), (0, 4)],
        psum=[(1, 0, 2), (0, 8, 8), (3, 5, 0), (0, 1, 1), (2, -1, 1)],
    )
    registers = layer.pagu_registers(levels(read=3, write=1, psum=3))
    assert registers == {
        "iact_read_limit": [0, 3, 4],  # the first loop always stays in level 0
        "iact_read_inc": [7, 2, 5],
        "iact_write_limit": [2],
        "iact_write_inc": [1],
        "psum_pagu_limit": [1, 3, 2],
        "psum_pagu_inc": [2 << 10, 5, 1 << 10 | 1023],  # {cluster, address}
    }


def test_removed_loops_do_not_change_the_addresses():
    for _ in range(200):
        loops = [(random.choice((0, 0, 1, 2, 3)), random.randrange(30), random.randrange(4)) for _ in range(7)]
        layer = layer_with_loops([(1, 1)], [(1, 1)], loops)
        limit, addr_inc, cluster_inc = zip(*loops)
        registers = layer.pagu_registers(levels(psum=7))
        merged = [cluster << 10 | addr for addr, cluster in zip(addresses(limit, addr_inc), addresses(limit, cluster_inc))]
        assert addresses(registers["psum_pagu_limit"], registers["psum_pagu_inc"]) == merged


@pytest.mark.parametrize("name", ["IACT_READ", "IACT_WRITE", "PSUM"])
def test_too_few_levels(name):
    layer = layer_with_loops([(0, 1), (1, 1), (1, 1)], [(1, 1), (0, 1), (1, 1), (1, 1)], [(1, 1, 1)] * 3)
    key = name.split("_")[-1].lower()
    layer.pagu_registers(levels(**{key: 3}))
    with pytest.raises(ValueError, match=f"test_layer.*{name} PAGU needs 3 nested loops.*PAGU_LEVELS_{name}"):
        layer.pagu_registers(levels(**{key: 2}))


def test_minimum_levels(monkeypatch):
    from open_eye import open_eye_parameters

    monkeypatch.setenv("PAGU_LEVELS_IACT_READ", "1")
    with pytest.raises(ValueError, match="at least 2"):
        open_eye_parameters.get_oep(serial=False)
