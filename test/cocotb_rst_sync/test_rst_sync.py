# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of RST_SYNC.v: asynchronous assert, release after NumStages rising edges.

Known fault: rst_no is taken from stage 1, so NumStages > 2 gives the release time of 2
(test marked xfail strict, it turns into an error once the RTL is fixed).
With OPENEYE_RST_SYNC_TRANSPARENT the output follows the input directly.
"""
import os
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

HDL = Path(__file__).resolve().parents[2] / "hdl"


@cocotb.test()
async def release_after_stages(dut):
    """Assert at once between two edges, release only after NumStages rising edges, several times."""
    stages = int(os.environ["STAGES"])
    transparent = os.environ.get("TRANSPARENT") == "1"
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_ni.value = 0
    await FallingEdge(dut.clk_i)
    for _ in range(3):
        assert int(dut.rst_no.value) == 0, "in reset"
        await Timer(2, unit="ns")
        dut.rst_ni.value = 1  # released between two edges
        await Timer(1, unit="ns")
        if transparent:
            assert int(dut.rst_no.value) == 1
        else:
            for edge in range(1, stages + 1):
                assert int(dut.rst_no.value) == 0, f"released already before rising edge {edge}"
                await RisingEdge(dut.clk_i)
                await Timer(1, unit="ns")
            assert int(dut.rst_no.value) == 1, f"not released after {stages} edges"
        for _ in range(3):
            await FallingEdge(dut.clk_i)
            assert int(dut.rst_no.value) == 1, "must stay released"
        await Timer(2, unit="ns")
        dut.rst_ni.value = 0  # asynchronous assert, no clock edge needed
        await Timer(1, unit="ns")
        assert int(dut.rst_no.value) == 0, "the reset must be asserted without a clock edge"
        await FallingEdge(dut.clk_i)


@cocotb.test()
async def short_glitch_restarts(dut):
    """Negative case: a reset pulse during the release restarts the count."""
    stages = int(os.environ["STAGES"])
    if os.environ.get("TRANSPARENT") == "1":
        return
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_ni.value = 0
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    await RisingEdge(dut.clk_i)
    await Timer(2, unit="ns")
    dut.rst_ni.value = 0
    await Timer(1, unit="ns")
    dut.rst_ni.value = 1
    for edge in range(1, stages + 1):
        assert int(dut.rst_no.value) == 0, f"released before edge {edge} after the glitch"
        await RisingEdge(dut.clk_i)
        await Timer(1, unit="ns")
    assert int(dut.rst_no.value) == 1


def run_sync(tmp_path, stages, transparent=False):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "RST_SYNC.v")],
        toplevel="RST_SYNC",
        module="test_rst_sync",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={"NumStages": stages},
        defines=["OPENEYE_RST_SYNC_TRANSPARENT"] if transparent else [],
        extra_env={"STAGES": str(stages), "TRANSPARENT": str(int(transparent))},
        sim_build=str(tmp_path / "sim_build"),
    )


def test_rst_sync(tmp_path):
    run_sync(tmp_path, 2)


def test_rst_sync_transparent(tmp_path):
    run_sync(tmp_path, 2, transparent=True)


@pytest.mark.xfail(raises=SystemExit, strict=True, reason="rst_no = sync_stages[1]: NumStages > 2 has no effect")
@pytest.mark.parametrize("stages", [3, 4])
def test_rst_sync_more_stages(tmp_path, stages):
    run_sync(tmp_path, stages)
