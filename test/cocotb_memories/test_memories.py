# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit tests of the memories: RAM_SP, RAM_DP, RAM_DP_RW (generic implementations) and the
scratchpads SPad_SP, SPad_DP, SPad_DP_RW that wrap them.

Every test runs random reads and writes against a Python model of the memory, cycle by cycle.
- RAM_SP: one port, a write wins over a read in the same cycle (the read is dropped). Optional
  write mask per lane (WriteMaskWidth > 1). The output keeps the last read value.
- RAM_DP: one read and one write port. The output is X after a cycle without a read, and X for a
  read of the address that is written in the same cycle (collision).
- RAM_DP_RW: two read and two write ports. The outputs keep the last read value; a read of an
  address that one of the write ports writes in the same cycle gives X.
- Pipelined = 1 adds one register stage behind the memory.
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
X = "x"  # unknown value in the model

PORTS = {  # names of the ports in the RAM_* and SPad_* modules
    "RAM_SP": dict(rd="rd_en_i", wr="wr_en_i", addr="addr_i", din="data_i", dout="data_o", mask="wr_mask_i"),
    "SPad_SP": dict(rd="re_i", wr="we_i", addr="addr_i", din="data_i", dout="data_o", mask=None),
    "RAM_DP": dict(rd="rd_en_i", wr="wr_en_i", ra="addr_r_i", wa="addr_w_i", din="data_i", dout="data_o"),
    "SPad_DP": dict(rd="re_i", wr="we_i", ra="addr_r_i", wa="addr_w_i", din="data_i", dout="data_o"),
    "RAM_DP_RW": dict(rd=("re_a_i", "re_b_i"), wr=("we_a_i", "we_b_i"), ra=("addr_r_a_i", "addr_r_b_i"),
                      wa=("addr_w_a_i", "addr_w_b_i"), din=("data_a_i", "data_b_i"), dout=("data_a_o", "data_b_o")),
}
PORTS["SPad_DP_RW"] = PORTS["RAM_DP_RW"]
SOURCES = {
    "RAM_SP": ["RAM_SP.v", "RAM_SP_generic.v"],
    "RAM_DP": ["RAM_DP.v", "RAM_DP_generic.v"],
    "RAM_DP_RW": ["RAM_DP_RW.v", "RAM_DP_RW_generic.v"],
}
for name in ("SP", "DP", "DP_RW"):
    SOURCES[f"SPad_{name}"] = [f"SPad_{name}.v"] + SOURCES[f"RAM_{name}"]


def config():
    env = os.environ
    return (env["TOPLEVEL_NAME"], int(env["ADDR"]), int(env["DATA"]), int(env["PIPELINED"]), int(env["MASKS"]),
            env.get("BREAK_REF") == "1")


def check(dut, port, expected, context):
    value = getattr(dut, port).value
    if expected == X:
        assert not value.is_resolvable, f"{port}: expected X, got {value} ({context})"
    elif expected is not None:  # None: never written, not checked
        assert value.is_resolvable and int(value) == expected, f"{port}: got {value}, expected {expected} ({context})"


async def start(dut, ports):
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    for key in ("rd", "wr", "addr", "ra", "wa", "din", "mask"):
        names = ports.get(key)
        for name in (names if isinstance(names, tuple) else (names,)):
            if name:
                getattr(dut, name).value = 0
    await FallingEdge(dut.clk_i)


class Output:
    """Memory output register and the optional pipeline stage behind it."""

    def __init__(self, pipelined, initial):
        self.pipelined, self.memout, self.q = pipelined, initial, initial

    def clock(self, memout):
        self.q = self.memout if self.pipelined else memout
        self.memout = memout

    def value(self):
        return self.q


@cocotb.test()
async def single_port(dut):
    """RAM_SP / SPad_SP: random reads, writes (also both at once) and write masks."""
    top, addr_width, width, pipelined, masks, broken = config()
    ports = PORTS[top]
    await start(dut, ports)
    mem, out = {}, Output(pipelined, None)
    lane = width // masks
    addresses = random.sample(range(1 << addr_width), min(6, 1 << addr_width))
    for cycle in range(800):
        rd, wr = random.random() < 0.5, random.random() < 0.4
        addr, data, mask = random.choice(addresses), random.getrandbits(width), random.getrandbits(masks)
        dut_rd, dut_wr = getattr(dut, ports["rd"]), getattr(dut, ports["wr"])
        dut_rd.value, dut_wr.value = int(rd), int(wr)
        getattr(dut, ports["addr"]).value, getattr(dut, ports["din"]).value = addr, data
        if ports["mask"]:
            getattr(dut, ports["mask"]).value = mask
        memout = out.memout
        if rd and not wr:
            memout = mem.get(addr)
            if memout is not None and broken:
                memout ^= 1
        if wr:
            if masks == 1:
                mem[addr] = data
            else:
                old = mem.get(addr)
                lanes_known = old is not None
                new = 0
                for k in range(masks):
                    field = ((data if (mask >> k) & 1 else (old or 0)) >> (k * lane)) & ((1 << lane) - 1)
                    new |= field << (k * lane)
                    if not (mask >> k) & 1 and not lanes_known:
                        new = None
                        break
                mem[addr] = new
        out.clock(memout)
        await FallingEdge(dut.clk_i)
        check(dut, ports["dout"], out.value(), f"cycle {cycle}, rd {rd}, wr {wr}, addr {addr}")


@cocotb.test()
async def single_port_write_wins(dut):
    """Negative case RAM_SP: a read together with a write does not read, the output keeps its value."""
    top, addr_width, width, pipelined, masks, _ = config()
    ports = PORTS[top]
    await start(dut, ports)
    full_mask = (1 << masks) - 1
    for value, addr in ((5, 0), (9, 1)):
        getattr(dut, ports["wr"]).value, getattr(dut, ports["addr"]).value = 1, addr
        getattr(dut, ports["din"]).value = value
        if ports["mask"]:
            getattr(dut, ports["mask"]).value = full_mask
        await FallingEdge(dut.clk_i)
    getattr(dut, ports["wr"]).value, getattr(dut, ports["rd"]).value, getattr(dut, ports["addr"]).value = 0, 1, 0
    for _ in range(1 + pipelined):
        await FallingEdge(dut.clk_i)
    check(dut, ports["dout"], 5, "read of address 0")
    getattr(dut, ports["wr"]).value, getattr(dut, ports["addr"]).value, getattr(dut, ports["din"]).value = 1, 1, 77
    for _ in range(2 + pipelined):
        await FallingEdge(dut.clk_i)
        check(dut, ports["dout"], 5, "read with write must not change the output")
    getattr(dut, ports["wr"]).value = 0
    for _ in range(1 + pipelined):
        await FallingEdge(dut.clk_i)
    check(dut, ports["dout"], 77, "the write happened")
    if ports["mask"] and masks > 1:  # a zero mask writes nothing
        getattr(dut, ports["wr"]).value, getattr(dut, ports["rd"]).value = 1, 0
        getattr(dut, ports["mask"]).value, getattr(dut, ports["din"]).value = 0, (1 << width) - 1
        await FallingEdge(dut.clk_i)
        getattr(dut, ports["wr"]).value, getattr(dut, ports["rd"]).value = 0, 1
        for _ in range(1 + pipelined):
            await FallingEdge(dut.clk_i)
        check(dut, ports["dout"], 77, "a write with mask 0 must not change the memory")


@cocotb.test()
async def dual_port(dut):
    """RAM_DP / SPad_DP: random reads and writes on both ports, collisions give X."""
    top, addr_width, width, pipelined, _, broken = config()
    ports = PORTS[top]
    await start(dut, ports)
    mem, out = {}, Output(pipelined, X)
    addresses = random.sample(range(1 << addr_width), min(4, 1 << addr_width))
    collisions = 0
    for cycle in range(800):
        rd, wr = random.random() < 0.6, random.random() < 0.5
        ra, wa, data = random.choice(addresses), random.choice(addresses), random.getrandbits(width)
        getattr(dut, ports["rd"]).value, getattr(dut, ports["wr"]).value = int(rd), int(wr)
        getattr(dut, ports["ra"]).value, getattr(dut, ports["wa"]).value = ra, wa
        getattr(dut, ports["din"]).value = data
        if not rd:
            memout = X
        elif wr and ra == wa:
            memout, collisions = X, collisions + 1
        else:
            memout = mem.get(ra)
            if memout is not None and broken:
                memout ^= 1
        if wr:
            mem[wa] = data
        out.clock(memout)
        await FallingEdge(dut.clk_i)
        check(dut, ports["dout"], out.value(), f"cycle {cycle}, rd {rd} {ra}, wr {wr} {wa}")
    assert collisions > 0, "the random sequence must contain collisions"


@cocotb.test()
async def two_read_two_write(dut):
    """RAM_DP_RW / SPad_DP_RW: random use of all four ports; a read of an address written in the
    same cycle gives X. Both write ports never write the same address in one cycle."""
    top, addr_width, width, pipelined, _, broken = config()
    ports = PORTS[top]
    await start(dut, ports)
    mem = {}
    outs = [Output(pipelined, None), Output(pipelined, None)]
    addresses = random.sample(range(1 << addr_width), min(5, 1 << addr_width))
    collisions = 0
    for cycle in range(1000):
        rd = [random.random() < 0.6 for _ in range(2)]
        wr = [random.random() < 0.4 for _ in range(2)]
        ra = [random.choice(addresses) for _ in range(2)]
        wa = random.sample(addresses, 2)
        data = [random.getrandbits(width) for _ in range(2)]
        for k in range(2):
            getattr(dut, ports["rd"][k]).value, getattr(dut, ports["wr"][k]).value = int(rd[k]), int(wr[k])
            getattr(dut, ports["ra"][k]).value, getattr(dut, ports["wa"][k]).value = ra[k], wa[k]
            getattr(dut, ports["din"][k]).value = data[k]
        written = {wa[k] for k in range(2) if wr[k]}
        for k in range(2):
            memout = outs[k].memout
            if rd[k]:
                if ra[k] in written:
                    memout, collisions = X, collisions + 1
                else:
                    memout = mem.get(ra[k])
                    if memout is not None and broken:
                        memout ^= 1
            outs[k].clock(memout)
        for k in range(2):
            if wr[k]:
                mem[wa[k]] = data[k]
        await FallingEdge(dut.clk_i)
        for k in range(2):
            check(dut, ports["dout"][k], outs[k].value(), f"cycle {cycle}, port {'ab'[k]}")
    assert collisions > 0, "the random sequence must contain collisions"


TESTS = {"SP": "single_port|single_port_write_wins", "DP": "dual_port", "DP_RW": "two_read_two_write"}


def run_memory(tmp_path, top, addr_width, width, pipelined, masks=1, broken=False, testcase=None):
    from cocotb_test.simulator import run

    kind = top.split("_", 1)[1]
    if top.startswith("SPad"):
        parameters = {"ADDR_WIDTH": addr_width, "DATA_WIDTH": width}
    else:
        parameters = {"AddrWidth": addr_width, "DataWidth": width, "Pipelined": pipelined}
        if kind == "SP":
            parameters["WriteMaskWidth"] = masks
    run(
        verilog_sources=[str(HDL / name) for name in SOURCES[top]],
        toplevel=top,
        module="test_memories",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters=parameters,
        extra_env={
            "TOPLEVEL_NAME": top, "ADDR": str(addr_width), "DATA": str(width), "PIPELINED": str(pipelined),
            "MASKS": str(masks), "BREAK_REF": str(int(broken)),
            "COCOTB_TEST_FILTER": rf"(^|\.)({testcase or TESTS[kind]})$",
        },
        sim_build=str(tmp_path / "sim_build"),
    )


@pytest.mark.parametrize("pipelined", [0, 1])
@pytest.mark.parametrize("masks", [1, 2, 4])
@pytest.mark.parametrize("addr_width,width", [(1, 8), (4, 24)])
def test_ram_sp(tmp_path, addr_width, width, masks, pipelined):
    run_memory(tmp_path, "RAM_SP", addr_width, width, pipelined, masks)


@pytest.mark.parametrize("pipelined", [0, 1])
@pytest.mark.parametrize("top", ["RAM_DP", "RAM_DP_RW"])
@pytest.mark.parametrize("addr_width,width", [(2, 8), (5, 32)])
def test_ram_dual_port(tmp_path, top, addr_width, width, pipelined):
    run_memory(tmp_path, top, addr_width, width, pipelined)


@pytest.mark.parametrize("top", ["SPad_SP", "SPad_DP", "SPad_DP_RW"])
@pytest.mark.parametrize("addr_width,width", [(3, 8), (6, 20)])
def test_spad(tmp_path, top, addr_width, width):
    run_memory(tmp_path, top, addr_width, width, 0)


@pytest.mark.parametrize("top,testcase", [("RAM_SP", "single_port"), ("RAM_DP", "dual_port"), ("RAM_DP_RW", "two_read_two_write")])
def test_wrong_reference_fails(tmp_path, top, testcase):
    with pytest.raises(SystemExit):
        run_memory(tmp_path, top, 3, 8, 0, broken=True, testcase=testcase)
