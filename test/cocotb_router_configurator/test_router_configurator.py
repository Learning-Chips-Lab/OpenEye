# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of router_configurator.v.

- Loading: in state GET_ROUTER_CONFIG the DMA words carry first the iact modes, then the wght
  modes, then the psum modes, packed like the mappers do it (`_pack_router_values`): whole modes
  per word, iact and psum entries in the order (row, column, GLB), wght in (column, row, GLB).
  The iact and wght outputs are indexed (column, row, GLB), the psum outputs (row, column, GLB)
  like the stream (OpenEye_Parallel and psum_pipeline read them so).
- Iact and psum rotation: every loaded mode that is not 0 is replaced by the mode of the rotation.
- psum_choose: after compute_reg_i the last row of every package is chosen (dense: the last
  cluster row), one cluster row after the other.
BREAK_REF=1 makes the reference wrong on purpose; the test must fail then (checker sanity).
"""
import math
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

HDL = Path(__file__).resolve().parents[2] / "hdl"
GET_ROUTER_CONFIG, OTHER_STATE = 2, 3
BITS = {"iact": 6, "wght": 1, "psum": 3}


class Config:
    def __init__(self):
        env = os.environ
        self.cols, self.rows = int(env["COLS"]), int(env["ROWS"])
        self.glb = {"iact": int(env["GLB_IACT"]), "wght": int(env["GLB_WGHT"]), "psum": int(env["GLB_PSUM"])}
        self.dma = int(env["DMA"])
        self.broken = env.get("BREAK_REF") == "1"
        self.psum_rotation = env.get("PSUM_ROTATION", "1") == "1"  # hardware parameter
        self.clusters = self.cols * self.rows

    def words(self, kind):
        """Number of DMA words of a data path, as OpenEye_FPGA.v computes it."""
        skip = {"iact": self.clusters == 1, "wght": self.cols == 1, "psum": self.rows == 1}[kind]
        return 0 if skip else math.ceil(self.clusters * self.glb[kind] / (self.dma // BITS[kind]))

    def index(self, kind, cc, cr, g):
        """Position of a mode in the output vector."""
        if kind == "psum":
            return (cr * self.cols + cc) * self.glb[kind] + g
        return (cc * self.rows + cr) * self.glb[kind] + g

    def dma_order(self, kind):
        """(column, row, GLB) of the entries in the order of the DMA stream."""
        if kind in ("iact", "psum"):
            return [(cc, cr, g) for cr in range(self.rows) for cc in range(self.cols) for g in range(self.glb[kind])]
        return [(cc, cr, g) for cc in range(self.cols) for cr in range(self.rows) for g in range(self.glb[kind])]


def pack(values, dma, bits):
    """Same packing as `_pack_router_values` in the mappers."""
    per_word = dma // bits
    return [sum(v << (bits * k) for k, v in enumerate(values[i : i + per_word])) for i in range(0, len(values), per_word)]


def join(modes, bits):
    return sum(m << (bits * k) for k, m in enumerate(modes))


async def start(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    for name in ("rst_n", "compute_reg_i", "fully_connected_layer_i", "enable_dma_i_reg_i", "fsm_cycle_i",
                 "data_dma_i_reg_i", "reset_cycle_i", "iact_rotation_i", "iact_turn_i", "psum_rotation_i",
                 "psum_turn_i"):
        getattr(dut, name).value = 0
    dut.fsm_current_state_i.value = OTHER_STATE
    dut.needed_y_cls_reg_i.value = 1
    await FallingEdge(dut.clk_i)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk_i)


def random_modes(c):
    """Random modes of all three paths, indexed like the outputs; mode 0 included for the iacts."""
    modes = {}
    for kind in BITS:
        count = c.clusters * c.glb[kind]
        modes[kind] = [random.getrandbits(BITS[kind]) for _ in range(count)]
    return modes


async def load(dut, c, modes, gap_percent=30):
    """Send the router configuration like the main FSM: fsm_cycle_i counts the words, gaps without enable."""
    words = []
    for kind in BITS:
        flat = [modes[kind][c.index(kind, *entry)] for entry in c.dma_order(kind)]
        words += pack(flat, c.dma, BITS[kind])[: c.words(kind)]
    dut.fsm_current_state_i.value = GET_ROUTER_CONFIG
    for cycle, word in enumerate(words):
        while random.randrange(100) < gap_percent:
            dut.enable_dma_i_reg_i.value, dut.fsm_cycle_i.value = 0, cycle
            dut.data_dma_i_reg_i.value = random.getrandbits(c.dma)  # must be ignored
            await FallingEdge(dut.clk_i)
        dut.enable_dma_i_reg_i.value, dut.fsm_cycle_i.value, dut.data_dma_i_reg_i.value = 1, cycle, word
        await FallingEdge(dut.clk_i)
    dut.enable_dma_i_reg_i.value = 0
    dut.fsm_current_state_i.value = OTHER_STATE
    await FallingEdge(dut.clk_i)


def expected_outputs(c, modes):
    """Outputs after loading; a path without DMA words keeps its reset value 0."""
    result = {}
    for kind in BITS:
        sent = c.words(kind) > 0
        result[kind] = join(modes[kind], BITS[kind]) if sent else 0
    if c.broken:
        result["wght"] ^= 1
    return result


def read_modes(dut):
    return {kind: int(getattr(dut, f"router_mode_{kind}_o").value) for kind in BITS}


@cocotb.test()
async def load_modes(dut):
    """Random modes, several layers one after the other, random gaps in the DMA stream."""
    c = Config()
    await start(dut)
    for layer in range(6):
        modes = random_modes(c)
        await load(dut, c, modes, gap_percent=0 if layer == 0 else 40)
        assert read_modes(dut) == expected_outputs(c, modes), f"layer {layer}"


@cocotb.test()
async def ignore_words_outside_config(dut):
    """Negative cases: words outside GET_ROUTER_CONFIG and words without enable change nothing;
    reset_cycle_i clears the iact modes only."""
    c = Config()
    await start(dut)
    modes = random_modes(c)
    await load(dut, c, modes)
    before = read_modes(dut)
    for state in (0, 1, 3, 4, 8):
        dut.fsm_current_state_i.value = state
        for cycle in range(sum(c.words(kind) for kind in BITS) + 1):
            dut.enable_dma_i_reg_i.value, dut.fsm_cycle_i.value = 1, cycle
            dut.data_dma_i_reg_i.value = random.getrandbits(c.dma)
            await FallingEdge(dut.clk_i)
    dut.enable_dma_i_reg_i.value = 0
    dut.fsm_current_state_i.value = GET_ROUTER_CONFIG
    for cycle in range(sum(c.words(kind) for kind in BITS) + 1):
        dut.fsm_cycle_i.value, dut.data_dma_i_reg_i.value = cycle, random.getrandbits(c.dma)
        await FallingEdge(dut.clk_i)
    dut.fsm_current_state_i.value = OTHER_STATE
    await FallingEdge(dut.clk_i)
    assert read_modes(dut) == before, "modes changed without a router configuration word"
    dut.reset_cycle_i.value = 1
    await FallingEdge(dut.clk_i)
    dut.reset_cycle_i.value = 0
    await FallingEdge(dut.clk_i)
    after = read_modes(dut)
    assert after["iact"] == 0, "reset_cycle_i must clear the iact modes"
    assert after["wght"] == before["wght"] and after["psum"] == before["psum"], "reset_cycle_i keeps wght/psum modes"


def rotated_mode(row, package, turn):
    in_package = row & (package - 1)
    source = 0 if in_package == turn else 3 if in_package < turn else 1
    to_north = in_package != 0 and source != 1
    to_south = in_package != package - 1 and source != 3
    return source << 4 | to_south << 3 | to_north << 1 | 1


@cocotb.test()
async def iact_rotation(dut):
    """Every row of a package takes its turn; modes that are 0 stay 0; without rotation the loaded modes."""
    c = Config()
    if c.words("iact") == 0 or c.rows == 1:
        return
    await start(dut)
    for package in (p for p in (1, 2, 4, 8) if p <= c.rows):
        modes = random_modes(c)
        for k in range(0, len(modes["iact"]), 3):
            modes["iact"][k] = 0
        await load(dut, c, modes)
        dut.needed_y_cls_reg_i.value = package
        for turn in range(package):
            dut.iact_rotation_i.value, dut.iact_turn_i.value = 1, turn
            await FallingEdge(dut.clk_i)
            got = int(dut.router_mode_iact_o.value)
            expected = []
            for cc in range(c.cols):
                for cr in range(c.rows):
                    for g in range(c.glb["iact"]):
                        loaded = modes["iact"][c.index("iact", cc, cr, g)]
                        expected.append(rotated_mode(cr, package, turn + c.broken) if loaded else 0)
            assert got == join(expected, 6), f"package {package}, turn {turn}"
        dut.iact_rotation_i.value = 0
        await FallingEdge(dut.clk_i)
        assert int(dut.router_mode_iact_o.value) == join(modes["iact"], 6), "without rotation the loaded modes"


def rotated_psum_mode(row, package, turn):
    """Psum mode of a row: the row of the turn stores, the first row sends the results south."""
    in_package = row & (package - 1)
    if in_package == 0:
        return 5 if turn == 0 else 1
    if in_package == turn:
        return 7 if in_package == package - 1 else 6
    return 3 if in_package == package - 1 else 2


@cocotb.test()
async def psum_rotation(dut):
    """Every row of a package takes its turn in storing; modes that are 0 stay 0; turn 0 gives 5, 2, ..., 3.
    Negative case: with PSUM_ROTATION=0 the loaded modes stay, whatever psum_rotation_i and psum_turn_i say."""
    c = Config()
    if c.words("psum") == 0:
        return
    await start(dut)
    for package in (p for p in (2, 4, 8) if p <= c.rows):
        assert [rotated_psum_mode(r, package, 0) for r in range(package)] == [5] + [2] * (package - 2) + [3]
        modes = random_modes(c)
        for k in range(0, len(modes["psum"]), 5):
            modes["psum"][k] = 0
        await load(dut, c, modes)
        dut.needed_y_cls_reg_i.value = package
        for turn in range(package):
            dut.psum_rotation_i.value, dut.psum_turn_i.value = 1, turn
            await FallingEdge(dut.clk_i)
            expected = list(modes["psum"])
            for cc in range(c.cols):
                for cr in range(c.rows):
                    for g in range(c.glb["psum"]):
                        k = c.index("psum", cc, cr, g)
                        # Without the hardware (PSUM_ROTATION=0) the loaded modes stay
                        if expected[k] and c.psum_rotation:
                            expected[k] = rotated_psum_mode(cr, package, turn + c.broken)
            assert int(dut.router_mode_psum_o.value) == join(expected, 3), f"package {package}, turn {turn}"
        dut.psum_rotation_i.value = 0
        await FallingEdge(dut.clk_i)
        assert int(dut.router_mode_psum_o.value) == join(modes["psum"], 3), "without rotation the loaded modes"


def choose_rows(c, package, dense):
    """Bits of psum_choose: index cr * CLUSTER_COLUMNS * NUM_GLB_PSUM + cc * NUM_GLB_PSUM + g."""
    if c.clusters == 1:
        return (1 << c.glb["psum"]) - 1
    row_bits = c.cols * c.glb["psum"]
    rows = [c.rows - 1] if dense else [r for r in range(c.rows) if (r + 1) % package == 0]
    return sum(((1 << row_bits) - 1) << (r * row_bits) for r in rows)


@cocotb.test()
async def psum_choose(dut):
    """After compute_reg_i: the last row of every package, for dense layers the last cluster row."""
    c = Config()
    await start(dut)
    packages = [p for p in range(1, c.rows + 1)]
    for package, dense in [(p, False) for p in packages] + [(1, True), (packages[-1], False), (1, True)]:
        dut.needed_y_cls_reg_i.value, dut.fully_connected_layer_i.value = package, int(dense)
        dut.compute_reg_i.value = 1
        await FallingEdge(dut.clk_i)
        dut.compute_reg_i.value = 0
        for _ in range(c.rows + 2):
            await FallingEdge(dut.clk_i)
        assert int(dut.psum_choose_i_reg_o.value) == choose_rows(c, package, dense), f"package {package}, dense {dense}"
    if c.clusters > 1:
        dut.reset_cycle_i.value = 1  # negative case: cleared by reset_cycle_i
        await FallingEdge(dut.clk_i)
        dut.reset_cycle_i.value = 0
        assert int(dut.psum_choose_i_reg_o.value) == 0


def run_configurator(tmp_path, cols, rows, glb, dma, broken=False, testcase=None, psum_rotation=1, expect_rotation=None):
    from cocotb_test.simulator import run

    clusters = cols * rows
    words = {
        "iact": 0 if clusters == 1 else math.ceil(clusters * glb[0] / (dma // 6)),
        "wght": 0 if cols == 1 else math.ceil(clusters * glb[1] / dma),
    }
    run(
        verilog_sources=[str(HDL / "router_configurator.v")],
        toplevel="router_configurator",
        module="test_router_configurator",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters={
            "CLUSTER_COLUMNS": cols, "CLUSTER_ROWS": rows, "NUM_GLB_IACT": glb[0], "NUM_GLB_WGHT": glb[1],
            "NUM_GLB_PSUM": glb[2], "DMA_BITWIDTH": dma,
            "FSM_CEIL_IACT_RTR_CCLS": words["iact"], "FSM_CEIL_WGHT_RTR_CCLS": words["wght"],
            "PSUM_ROTATION": psum_rotation,
        },
        extra_env={
            "COLS": str(cols), "ROWS": str(rows), "GLB_IACT": str(glb[0]), "GLB_WGHT": str(glb[1]),
            "GLB_PSUM": str(glb[2]), "DMA": str(dma), "BREAK_REF": str(int(broken)),
            "PSUM_ROTATION": str(psum_rotation if expect_rotation is None else expect_rotation),
            **({"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"} if testcase else {}),
        },
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize(
    "cols,rows,glb,dma",
    [
        (2, 2, (3, 3, 4), 64), (2, 2, (3, 3, 4), 32), (2, 4, (3, 3, 4), 64), (2, 3, (3, 3, 4), 64),
        (1, 2, (3, 3, 4), 64), (2, 1, (3, 3, 4), 64), (1, 1, (3, 3, 4), 64), (2, 4, (2, 5, 3), 32),
        (2, 8, (3, 3, 4), 64),
    ],
)
def test_router_configurator(tmp_path, cols, rows, glb, dma):
    run_configurator(tmp_path, cols, rows, glb, dma)


@pytest.mark.parametrize("rows", [2, 4])
def test_router_configurator_without_psum_rotation(tmp_path, rows):
    """PSUM_ROTATION=0 leaves the rotation out: the psum modes stay as loaded."""
    run_configurator(tmp_path, 2, rows, (3, 3, 4), 64, psum_rotation=0)


def test_router_configurator_without_psum_rotation_wrong_reference_fails(tmp_path):
    """The rotation reference must fail on hardware without the rotation."""
    with pytest.raises(SystemExit):
        run_configurator(tmp_path, 2, 2, (3, 3, 4), 64, testcase="psum_rotation", psum_rotation=0, expect_rotation=1)


@pytest.mark.parametrize("testcase", ["load_modes", "iact_rotation", "psum_rotation"])
def test_router_configurator_wrong_reference_fails(tmp_path, testcase):
    with pytest.raises(SystemExit):
        run_configurator(tmp_path, 2, 2, (3, 3, 4), 64, broken=True, testcase=testcase)
