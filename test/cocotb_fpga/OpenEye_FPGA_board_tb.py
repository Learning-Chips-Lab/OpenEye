# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Board-like test of OpenEye_FPGA: send the DMA streams of a whole net as an AXI DMA does.

OpenEye_FPGA_tb.py sends one word per cycle and waits for ready_dma_o between the layers. An AXI DMA
on the board instead transfers a word only on valid && ready, may leave gaps in valid and sends the
next stream right after the previous one. This test does the same with the streams of an earlier
`make run` and compares the output of the last layer, like fpga/sw/openeye_test.c, for several
inferences in a row without reset.

Run it with the configuration that wrote the streams, after a run with ISOLATED_LAYER_TRIALS=0:

    make run LAYER=MNIST ISOLATED_LAYER_TRIALS=0 ...            # writes demo/layer_<name>/
    make run LAYER=MNIST MODULE=OpenEye_FPGA_board_tb COCOTB_TEST_MODULES=OpenEye_FPGA_board_tb \\
        TESTCASE=board_like OPENEYE_BOARD_LAYERS=conv2d,conv2d_1,conv2d_2,dense ...

Environment:
    OPENEYE_BOARD_LAYERS     layer names in net order, comma separated (required)
    OPENEYE_BOARD_DEMO       directory with layer_<name>/dma_stream_input.txt (default: demo next to this file)
    OPENEYE_BOARD_RUNS       inferences in a row (default 2)
    OPENEYE_BOARD_GAP_P      probability of a gap in valid before a word (default 0)
    OPENEYE_BOARD_GAP_SEED   seed of the gaps (default 1)
    OPENEYE_BOARD_LAYER_GAP  idle cycles between the streams (default 0: back to back)
    OPENEYE_BOARD_TIMEOUT_US time limit of one inference (default 20000)
    OPENEYE_BOARD_SNAP_STATE debugging: main FSM state (e.g. 7, START_CONVERTER); at each entry the
                             signals of the top level are recorded, and the test reports those that
                             differ between the first two inferences
"""

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge, SimTimeoutError, Timer, with_timeout

CLK_NS = 10


def load_streams(demo, layers):
    """Input streams of all layers and the expected output of the last one."""
    streams = []
    for layer in layers:
        with open(os.path.join(demo, f"layer_{layer}", "dma_stream_input.txt")) as f:
            streams.append([int(x) for x in f.read().split()])
    with open(os.path.join(demo, f"layer_{layers[-1]}", "dma_stream_ref.txt")) as f:
        ref = [int(x, 2) for x in f.read().split()]
    return streams, ref


async def axis_send(dut, words, gap_p, rng):
    """AXI-Stream master: a word is transferred at a rising edge with valid and ready high."""
    i = 0
    valid = 0
    while i < len(words):
        await FallingEdge(dut.clk_i)
        if not valid and rng.random() < gap_p:
            dut.enable_dma_i.value = 0
            await RisingEdge(dut.clk_i)
            continue
        dut.data_dma_i.value = words[i]
        dut.enable_dma_i.value = 1
        valid = 1  # valid stays high until the word is taken
        await ReadOnly()
        ready = int(dut.ready_dma_o.value)
        await RisingEdge(dut.clk_i)
        if ready:
            i += 1
            valid = 0
    await FallingEdge(dut.clk_i)
    dut.enable_dma_i.value = 0


async def axis_receive(dut, out):
    """AXI-Stream slave, always ready: collect the output words up to tlast."""
    while True:
        await RisingEdge(dut.clk_i)
        await ReadOnly()
        if int(dut.enable_dma_o.value) and int(dut.ready_dma_i.value):
            out.append(int(dut.data_dma_o.value))
            if int(dut.last_data_o.value):
                return


def snapshot(dut):
    """Values of the signals of the top level and its direct children."""
    values = {}

    def walk(handle, prefix, depth):
        for child in handle:
            name = prefix + child._name
            try:
                value = child.value
                if hasattr(value, "is_resolvable"):
                    values[name] = str(value)
                    continue
            except Exception:
                pass
            if depth > 0:
                try:
                    walk(child, name + ".", depth - 1)
                except Exception:
                    pass

    walk(dut, "", 1)
    return values


async def snapshot_monitor(dut, state, snapshots):
    """Record a snapshot at each entry of the main FSM into `state`."""
    last = None
    while True:
        await RisingEdge(dut.clk_i)
        current = int(dut.fsm_current_state.value)
        if current == state and last != state:
            snapshots.append(snapshot(dut))
        last = current


@cocotb.test()
async def board_like(dut):
    layers = os.environ["OPENEYE_BOARD_LAYERS"].split(",")
    demo = os.environ.get("OPENEYE_BOARD_DEMO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))
    runs = int(os.environ.get("OPENEYE_BOARD_RUNS", "2"))
    gap_p = float(os.environ.get("OPENEYE_BOARD_GAP_P", "0"))
    rng = random.Random(int(os.environ.get("OPENEYE_BOARD_GAP_SEED", "1")))
    layer_gap = int(os.environ.get("OPENEYE_BOARD_LAYER_GAP", "0"))
    timeout_us = int(os.environ.get("OPENEYE_BOARD_TIMEOUT_US", "20000"))
    snap_state = os.environ.get("OPENEYE_BOARD_SNAP_STATE")
    streams, ref = load_streams(demo, layers)

    cocotb.start_soon(Clock(dut.clk_i, CLK_NS, unit="ns").start())
    dut.rst_ni.value = 0
    dut.enable_dma_i.value = 0
    dut.data_dma_i.value = 0
    dut.ready_dma_i.value = 1
    await Timer(10 * CLK_NS, unit="ns")
    dut.rst_ni.value = 1
    await Timer(10 * CLK_NS, unit="ns")

    failed = 0
    snapshots = []
    for run in range(runs):
        out = []
        receiver = cocotb.start_soon(axis_receive(dut, out))
        snapshots.append([])
        monitor = cocotb.start_soon(snapshot_monitor(dut, int(snap_state), snapshots[-1])) if snap_state else None
        start = cocotb.utils.get_sim_time("ns")
        for n, words in enumerate(streams):
            await axis_send(dut, words, gap_p, rng)
            dut._log.info("run %d: stream %d (%s, %d words) sent after %d ns",
                          run, n, layers[n], len(words), cocotb.utils.get_sim_time("ns") - start)
            if n < len(streams) - 1:
                for _ in range(layer_gap):
                    await RisingEdge(dut.clk_i)
        try:
            await with_timeout(receiver, timeout_us, "us")
        except SimTimeoutError:
            assert False, (f"run {run} hangs: state {int(dut.fsm_current_state.value)}, "
                           f"psum state {int(dut.psum_pipeline_inst.fsm_psum_current_state.value)}, "
                           f"fsm_cycle {int(dut.fsm_cycle.value)}")
        if monitor is not None:
            monitor.cancel()
        errors = sum(1 for a, b in zip(out, ref) if a != b) + abs(len(out) - len(ref))
        dut._log.info("run %d: %d words out, %d errors, %d ns",
                      run, len(out), errors, cocotb.utils.get_sim_time("ns") - start)
        shown = 0
        for k, (a, b) in enumerate(zip(out, ref)):
            if a != b and shown < 4:
                dut._log.info("  word %d: %016x, expected %016x", k, a, b)
                shown += 1
        failed += errors != 0
        for _ in range(100):
            await RisingEdge(dut.clk_i)

    if snap_state and runs > 1:
        for n, (first, second) in enumerate(zip(snapshots[0], snapshots[1])):
            diff = [k for k in sorted(first) if first[k] != second.get(k)]
            dut._log.info("entry %d into state %s: %d of %d signals differ between run 0 and 1",
                          n, snap_state, len(diff), len(first))
            for k in diff[:60]:
                dut._log.info("   %s: %s -> %s", k, first[k][-64:], second.get(k, "?")[-64:])
    assert failed == 0, f"{failed} of {runs} inferences wrong"
