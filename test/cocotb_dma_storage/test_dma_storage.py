# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Unit test of the generated dma_storage.v: packed parameters must arrive at the output ports."""
import importlib.util
import os
import random
from pathlib import Path

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

REGMAP_DIR = str(Path(__file__).resolve().parents[1] / "cocotb_fpga")

FEATURES_ON = {
    "BRANCHES": "2", "STRIDE_ENABLED": "1", "DEPTHWISE_ENABLED": "1", "MAX_POOLING": "1", "AVERAGE_POOLING": "0",
    "CLUSTER_ROWS": "2", "CLUSTER_COLUMNS": "2", "BUFFER_WIDTH_IACT": "17", "BUFFER_WIDTH_PSUM": "19",
    "BUFFER_WIDTH_WGHT": "19", "CHANNEL_CYCLE_WIDTH": "12", "LIMIT_SIZE_IACT": "18", "LIMIT_SIZE_PSUM": "16",
}
FEATURES_OFF = FEATURES_ON | {
    "BRANCHES": "1", "STRIDE_ENABLED": "0", "DEPTHWISE_ENABLED": "0", "MAX_POOLING": "0",
}
OPTIONAL = {"stride_x", "dw_mode", "max_pooling", "choose_iact_buffer_output",
            "choose_iact_buffer_input", "concat_limit"}


def set_configuration(monkeypatch, config, dma_bitwidth):
    for name, value in (config | {"DMA_BITWIDTH": str(dma_bitwidth)}).items():
        monkeypatch.setenv(name, value)


def random_values(registers):
    return {
        reg["name"]: random.getrandbits(reg["width"]) if reg["count"] is None
        else [random.getrandbits(reg["value_width"]) for _ in range(reg["count"])]
        for reg in registers if reg["enabled"]
    }


def port_value(reg, values):
    """Value at the port of a register; the first of several values is in the lowest bits."""
    value = values.get(reg["name"], 0)
    if isinstance(value, list):
        return sum(v << (i * reg["value_width"]) for i, v in enumerate(value))
    return value


@cocotb.test()
async def random_parameters(dut):
    """Two or more layers one after the other, with gaps in the stream."""
    from open_eye import generator

    registers, _, dma_bitwidth = generator.layout_registers(REGMAP_DIR)
    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    dut.rst_ni.value, dut.write_en.value, dut.dma_data_i.value = 0, 0, 0
    await FallingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    full = {
        reg["name"]: (1 << reg["width"]) - 1 if reg["count"] is None else [(1 << reg["value_width"]) - 1] * reg["count"]
        for reg in registers if reg["enabled"]
    }
    for values in [full, {}] + [random_values(registers) for _ in range(50)]:
        for word in generator.pack_registers(values, REGMAP_DIR):
            while random.random() < 0.3:
                dut.write_en.value, dut.dma_data_i.value = 0, random.getrandbits(dma_bitwidth)
                await FallingEdge(dut.clk_i)
            dut.write_en.value, dut.dma_data_i.value = 1, word
            await FallingEdge(dut.clk_i)
        dut.write_en.value = 0
        await FallingEdge(dut.clk_i)
        for reg in registers:
            port = getattr(dut, reg["name"]).value
            assert len(port) == reg["width"], f"{reg['name']}: port has {len(port)} bits, not {reg['width']}"
            assert int(port) == port_value(reg, values), f"{reg['name']}: wrong value"


@pytest.mark.parametrize("dma_bitwidth", [32, 64, 128])
@pytest.mark.parametrize("config", [FEATURES_ON, FEATURES_OFF], ids=["features_on", "features_off"])
def test_dma_storage(tmp_path, monkeypatch, config, dma_bitwidth):
    from cocotb_test.simulator import run
    from open_eye import generator

    set_configuration(monkeypatch, config, dma_bitwidth)
    monkeypatch.chdir(tmp_path)  # shared_config.json is written into the current directory
    generator.create_regmap_params_vh_file(REGMAP_DIR, str(tmp_path), str(tmp_path), str(tmp_path))
    run(
        verilog_sources=[str(tmp_path / "dma_storage.v")],
        includes=[str(tmp_path)],
        toplevel="dma_storage",
        module="test_dma_storage",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        compile_args=["-g2012"],
        sim_build=str(tmp_path / "sim_build"),
    )


OTHER_CONFIG = FEATURES_OFF | {
    "CLUSTER_ROWS": "4", "CLUSTER_COLUMNS": "1", "BUFFER_WIDTH_IACT": "12", "BUFFER_WIDTH_PSUM": "9",
    "PAGU_LEVELS_PSUM": "3", "SIZE_X_WIDTH": "10", "PSUM_ROTATION": "0", "TILING_ENABLED": "0",
}


@pytest.mark.parametrize("generated, simulated", [(FEATURES_ON, OTHER_CONFIG), (OTHER_CONFIG, FEATURES_ON)],
                         ids=["on_as_other", "other_as_on"])
def test_parameters_set_the_layout(tmp_path, monkeypatch, generated, simulated, pass_parameters=True):
    """dma_storage.v generated for one configuration works for another one through its parameters,
    as in the Vivado IP: the Verilog expressions give the same layout as the Python ones."""
    from cocotb_test.simulator import run
    from open_eye import generator

    set_configuration(monkeypatch, generated, 64)
    monkeypatch.chdir(tmp_path)
    generator.create_regmap_params_vh_file(REGMAP_DIR, str(tmp_path), str(tmp_path), str(tmp_path))
    monkeypatch.delenv("TILING_ENABLED", raising=False)
    monkeypatch.delenv("PAGU_LEVELS_PSUM", raising=False)
    monkeypatch.delenv("PSUM_ROTATION", raising=False)
    set_configuration(monkeypatch, simulated, 32)
    parameters = generator.dma_storage_parameters(REGMAP_DIR)
    run(
        verilog_sources=[str(tmp_path / "dma_storage.v")],
        includes=[str(tmp_path)],
        toplevel="dma_storage",
        module="test_dma_storage",
        python_search=[os.path.dirname(os.path.abspath(__file__))],
        parameters=parameters if pass_parameters else None,
        compile_args=["-g2012"],
        sim_build=str(tmp_path / "sim_build"),
    )


def test_without_parameters_fails(tmp_path, monkeypatch):
    """Negative case: the defaults of the generated file do not fit the other configuration."""
    with pytest.raises(SystemExit):
        test_parameters_set_the_layout(tmp_path, monkeypatch, FEATURES_ON, OTHER_CONFIG, pass_parameters=False)


def test_expression_translation():
    """The supported forms of regmap.yaml expressions; anything else raises an error."""
    from open_eye import generator

    names = set()
    assert generator.verilog_expr("ceil(log2(int(CLUSTER_ROWS)*int(CLUSTER_COLUMNS)+1))", names) == \
        "$clog2(((CLUSTER_ROWS * CLUSTER_COLUMNS) + 1))"
    assert generator.verilog_expr("int(PSUM_ROTATION) and int(CLUSTER_ROWS) > 1", names) == \
        "((PSUM_ROTATION != 0) && ((CLUSTER_ROWS > 1) != 0))"
    assert generator.verilog_expr("max(int(Psums_per_PE), 1)", names) == "((PSUM_PER_PE) > (1) ? (PSUM_PER_PE) : (1))"
    assert names == {"CLUSTER_ROWS", "CLUSTER_COLUMNS", "PSUM_ROTATION", "PSUM_PER_PE"}
    for bad in ("floor(CLUSTER_ROWS)", "CLUSTER_ROWS / 2", "log2(BRANCHES)"):
        with pytest.raises(ValueError, match="cannot be translated"):
            generator.verilog_expr(bad)


@pytest.mark.parametrize("dma_bitwidth", [32, 64, 128])
@pytest.mark.parametrize("config", [FEATURES_ON, FEATURES_OFF], ids=["features_on", "features_off"])
def test_stream_is_gapless(tmp_path, monkeypatch, config, dma_bitwidth):
    """No unused bits between the registers; the generated regmap_pack.py packs in the same way."""
    from open_eye import generator

    set_configuration(monkeypatch, config, dma_bitwidth)
    monkeypatch.chdir(tmp_path)
    registers, transmissions, _ = generator.layout_registers(REGMAP_DIR)
    sent = [reg for reg in registers if reg["enabled"]]
    assert transmissions == -(-sum(reg["width"] for reg in sent) // dma_bitwidth)
    assert all(a["pos"] + a["width"] == b["pos"] for a, b in zip(sent, sent[1:]))
    disabled = {reg["name"] for reg in registers if not reg["enabled"]}
    assert disabled == {"pooling_mode"} | (OPTIONAL if config is FEATURES_OFF else set())

    generator.create_regmap_params_vh_file(REGMAP_DIR, str(tmp_path), str(tmp_path), str(tmp_path))
    spec = importlib.util.spec_from_file_location("generated_pack", tmp_path / "regmap_pack.py")
    generated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generated)
    values = random_values(registers)
    words = generator.pack_registers(values, REGMAP_DIR)
    assert len(words) == transmissions and generated.pack_registers(values) == words
    assert generated.unpack_registers(words) == values
    assert generator.unpack_registers(words, REGMAP_DIR) == values | {name: 0 for name in disabled}


def test_disabled_registers(monkeypatch):
    """Values that need a missing feature raise an error; stride 1 is what the hardware uses anyway."""
    from open_eye import generator

    set_configuration(monkeypatch, FEATURES_OFF, 64)
    generator.pack_registers({"stride_x": 1, "dw_mode": 0, "concat_limit": 0}, REGMAP_DIR)
    for name, value in (("stride_x", 2), ("dw_mode", 1), ("max_pooling", 1), ("concat_limit", 7)):
        with pytest.raises(ValueError, match=name):
            generator.pack_registers({name: value}, REGMAP_DIR)


def test_value_too_large(monkeypatch):
    """A value that does not fit into its register raises an error instead of being cut."""
    from open_eye import generator

    set_configuration(monkeypatch, FEATURES_ON | {"SIZE_X_WIDTH": "9"}, 64)
    words = generator.pack_registers({"iact_size_x": 511, "iact_read_inc": [-1]}, REGMAP_DIR)
    values = generator.unpack_registers(words, REGMAP_DIR)
    assert values["iact_size_x"] == 511
    assert values["iact_read_inc"][0] > 0  # negative increments wrap around in the RTL
    for too_large in ({"iact_size_x": 512}, {"psum_pagu_limit": [1, 1 << 16]}):
        with pytest.raises(ValueError, match="has only"):
            generator.pack_registers(too_large, REGMAP_DIR)


def test_registers_with_several_values(monkeypatch):
    """The number of values follows the configuration; missing values are 0, too many raise an error."""
    from open_eye import generator

    set_configuration(monkeypatch, FEATURES_ON | {"PAGU_LEVELS_PSUM": "3"}, 64)
    registers = {reg["name"]: reg for reg in generator.layout_registers(REGMAP_DIR)[0]}
    assert registers["psum_pagu_limit"]["width"] == 3 * 16
    assert registers["psum_pagu_inc"]["width"] == 3 * (2 + 19)  # {cluster, address}
    words = generator.pack_registers({"psum_pagu_limit": [5, 6]}, REGMAP_DIR)
    assert generator.unpack_registers(words, REGMAP_DIR)["psum_pagu_limit"] == [5, 6, 0]
    with pytest.raises(ValueError, match="psum_pagu_limit has 4 values"):
        generator.pack_registers({"psum_pagu_limit": [1, 2, 3, 4]}, REGMAP_DIR)
