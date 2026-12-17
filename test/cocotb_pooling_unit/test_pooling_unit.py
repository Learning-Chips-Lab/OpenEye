# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of pooling_unit: random sizes, gaps and stalls against a NumPy reference."""
import os
import random
from pathlib import Path

import cocotb
import pytest
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

HDL = Path(__file__).resolve().parents[2] / "hdl"


def to_words(values):
    """Bytes [pair][y][x][filter] to 32-bit words of two pixels; a half last word is filled with zeros."""
    data = np.asarray(values, dtype=np.int8).tobytes()
    data += b"\0" * (-len(data) % 4)
    return [int.from_bytes(data[i : i + 4], "little") for i in range(0, len(data), 4)]


async def pool(dut, size_x, size_y, pairs, valid_percent, enable_percent):
    """Send one layer and return (received words, expected words)."""
    values = np.random.randint(-128, 128, (pairs, size_y, size_x, 2))
    out_x, out_y = size_x // 2, size_y // 2
    windows = values[:, : 2 * out_y, : 2 * out_x].reshape(pairs, out_y, 2, out_x, 2, 2)
    expected = to_words(windows.max(axis=(2, 4)))

    dut.size_x_i.value, dut.size_y_i.value = size_x, size_y
    dut.clear_i.value, dut.flush_i.value, dut.en_i.value, dut.valid_i.value = 1, 0, 1, 0
    await FallingEdge(dut.clk_i)
    dut.clear_i.value = 0
    words, received = to_words(values), []
    while words or dut.busy_o.value == 1:
        enable, valid = random.randrange(100) < enable_percent, bool(words) and random.randrange(100) < valid_percent
        if enable and dut.valid_o.value == 1:
            received.append(int(dut.data_o.value))
        dut.en_i.value, dut.valid_i.value, dut.flush_i.value = int(enable), int(valid), int(not words)
        dut.data_i.value = words[0] if valid else random.getrandbits(32)
        if valid and enable:
            words.pop(0)
        await FallingEdge(dut.clk_i)
    return received, expected


@cocotb.test()
async def random_layers(dut):
    """The results must be right for every size, also if a word arrives in every cycle."""
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_n.value = 0
    for name in ("clear_i", "en_i", "size_x_i", "size_y_i", "valid_i", "data_i", "flush_i"):
        getattr(dut, name).value = 0
    await FallingEdge(dut.clk_i)
    dut.rst_n.value = 1
    sizes = [(x, y) for x in range(2, 10) for y in range(2, 6)]
    sizes += [(random.randint(2, 40), random.randint(2, 12)) for _ in range(60)] + [(512, 4), (511, 3)]
    for valid_percent, enable_percent in ((100, 100), (50, 100), (100, 50), (70, 70)):
        for size_x, size_y in sizes:
            pairs = random.randint(1, 4)
            received, expected = await pool(dut, size_x, size_y, pairs, valid_percent, enable_percent)
            assert received == expected, f"{size_x}x{size_y}, {pairs} filter pairs, valid {valid_percent} %, enable {enable_percent} %"


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_n.value = 0
    for name in ("clear_i", "en_i", "size_x_i", "size_y_i", "valid_i", "data_i", "flush_i"):
        getattr(dut, name).value = 0
    await FallingEdge(dut.clk_i)
    dut.rst_n.value = 1


@cocotb.test()
async def ignored_inputs(dut):
    """Negative cases: data without valid_i or without en_i is not taken, and a layer stopped
    in the middle by clear_i leaves nothing in the next layer."""
    await reset(dut)
    dut.size_x_i.value, dut.size_y_i.value = 4, 4
    dut.clear_i.value, dut.en_i.value = 1, 1
    await FallingEdge(dut.clk_i)
    dut.clear_i.value = 0
    for valid, enable in ((0, 1), (1, 0), (0, 0)):
        for _ in range(40):
            dut.valid_i.value, dut.en_i.value, dut.data_i.value = valid, enable, random.getrandbits(32)
            await FallingEdge(dut.clk_i)
            assert not (dut.en_i.value == 1 and dut.valid_o.value == 1), f"output without input (valid {valid}, en {enable})"
    # Half a layer of large values, then clear_i and a whole layer of small values.
    big = to_words(np.full((1, 4, 4, 2), 127))
    for word in big[:5]:
        dut.valid_i.value, dut.en_i.value, dut.data_i.value = 1, 1, word
        await FallingEdge(dut.clk_i)
    dut.valid_i.value = 0
    received, expected = await pool_fixed(dut, np.full((1, 4, 4, 2), -3))
    assert received == expected, "values from before clear_i must not reach the next layer"


async def pool_fixed(dut, values):
    """Send one layer of given values with clear_i first, all inputs valid and enabled."""
    pairs, size_y, size_x, _ = values.shape
    windows = values.reshape(pairs, size_y // 2, 2, size_x // 2, 2, 2)
    expected = to_words(windows.max(axis=(2, 4)))
    dut.size_x_i.value, dut.size_y_i.value = size_x, size_y
    dut.clear_i.value, dut.en_i.value, dut.valid_i.value, dut.flush_i.value = 1, 1, 0, 0
    await FallingEdge(dut.clk_i)
    dut.clear_i.value = 0
    words, received = to_words(values), []
    while words or dut.busy_o.value == 1:
        if dut.valid_o.value == 1:
            received.append(int(dut.data_o.value))
        dut.valid_i.value, dut.flush_i.value = int(bool(words)), int(not words)
        dut.data_i.value = words.pop(0) if words else 0
        await FallingEdge(dut.clk_i)
    return received, expected


@cocotb.test()
async def wrong_reference(dut):
    """Checker sanity (run only with BREAK_REF=1): a changed reference must fail."""
    await reset(dut)
    received, expected = await pool_fixed(dut, np.random.randint(-128, 127, (2, 4, 6, 2)))
    expected[0] ^= 1
    assert received == expected


def run_pooling(tmp_path, testcase):
    from cocotb_test.simulator import run

    run(
        verilog_sources=[str(HDL / "pooling_unit.v")],
        toplevel="pooling_unit",
        module="test_pooling_unit",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        compile_args=["-g2012"],
        extra_env={"COCOTB_TEST_FILTER": rf"(^|\.)({testcase})$"},
        sim_build=str(tmp_path / "sim_build"),
    )


def test_pooling_unit(tmp_path):
    run_pooling(tmp_path, "random_layers|ignored_inputs")


def test_pooling_unit_wrong_reference_fails(tmp_path):
    with pytest.raises(SystemExit):
        run_pooling(tmp_path, "wrong_reference")
