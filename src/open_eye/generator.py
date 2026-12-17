#!/usr/bin/env python3
"""DMA Register Map Generator for OpenEye Neural Network Accelerator.

This module generates the DMA register map infrastructure from a YAML specification.
It produces three critical files that enable efficient parameter transfer to hardware:

1. **regmap_params.vh** - Verilog parameter definitions for bit positions
2. **regmap_pack.py** - Python pack/unpack functions for software
3. **dma_storage.v** - Pipelined Verilog module that receives and unpacks DMA transmissions

Optimized for ultra-low LUT footprint using a hardware shift-pipeline architecture.
"""
import yaml
from pathlib import Path
import sys
import os
import math
import json

import open_eye.open_eye_parameters as oep

# Context for evaluating expressions in YAML (e.g., "ceil(log2(CLUSTER_ROWS))")
context = {
    "dma_bitwidth": 64,           # DMA bus width in bits
    "iact_buffer_size": 4096,     # Input activation buffer size
    "num_pes": 14,                # Number of processing elements

    # Math functions for width calculations
    "ceil": math.ceil,
    "log2": math.log2,
    "int": int,
    "max": max
}


def eval_width(width, ctx):
    """Evaluate register width, supporting both literal integers and expressions."""
    if isinstance(width, int):
        return max(width, 1)
    elif isinstance(width, str):
        return max(int(eval(width, {"__builtins__": {}}, ctx)), 1)
    else:
        raise TypeError("Invalid width type")


def eval_enable(enable, ctx):
    """Evaluate the optional enable field of a register; without it the register is always sent."""
    if isinstance(enable, str):
        enable = eval(enable, {"__builtins__": {}}, ctx)
    return bool(enable)


def layout_registers(regmap_yaml_path):
    """Evaluate the register widths of regmap.yaml and place them in the stream.

    The registers form one gapless bit stream: each one starts right behind
    the previous one and may span several DMA words. Word n of the stream
    holds the bits n * dma_bitwidth and up.

    A register whose enable expression is 0 takes no bits in the stream.
    dma_storage.v keeps its output port in full width and drives it with 0.

    A register with a count field holds that many values of the given width.

    Returns (registers, transmissions, dma_bitwidth), where registers is a
    list of {name, width, count, value_width, enabled, off_value, pos} entries
    (width is the width of the whole register, count is None for a register
    with a single value, pos is the first bit in the stream) and transmissions the number of DMA words. off_value is
    the value the hardware uses instead if the register is disabled. This is the single definition
    of the status-word layout: the regmap files written below and the
    TRANSMISSIONS count in parameters_FPGA.vh (vh_file_creator) must both come
    from it, because widths scale with the array configuration and so does the
    number of words.
    """
    YAML_FILE = os.path.join(regmap_yaml_path, "regmap.yaml")

    # Load YAML
    with open(YAML_FILE, "r") as f:
        config = yaml.safe_load(f)

    try:
        DMA_BITWIDTH = int(os.getenv("DMA_BITWIDTH"))
    except:
        DMA_BITWIDTH = 64 
    dma_bitwidth = DMA_BITWIDTH
    registers = config["registers"]
    # Width expressions in regmap.yaml refer to OpenEye configuration
    # parameters. Seed them from the parameter object (which already applies the
    # env overrides and the defaults) so a register does not break every caller
    # that happens not to export that one variable, then let the raw environment
    # win as before.
    openeye_parameter = oep.get_oep(serial=False)
    oep_ctx = {
        name: value
        for name, value in vars(openeye_parameter).items()
        if isinstance(value, int) and not isinstance(value, bool)
    }
    # Two cluster dimensions carry a different name in the Verilog parameter
    # file than on the parameter object (see vh_file_creator.create_vh_file).
    oep_ctx["CLUSTER_ROWS"] = openeye_parameter.Clusters_Y
    oep_ctx["CLUSTER_COLUMNS"] = openeye_parameter.Clusters_X
    # Empty variables count as not set, as in open_eye_parameters.
    env_ctx = {name: value for name, value in os.environ.items() if value != ""}
    comb_ctx = context | oep_ctx | env_ctx

    layout = []
    bitpos = 0
    for reg in registers:
        value_width = eval_width(reg["width"], comb_ctx)
        count = eval_width(reg["count"], comb_ctx) if "count" in reg else None
        width = value_width * (count or 1)
        enabled = eval_enable(reg.get("enable", 1), comb_ctx)
        layout.append({
            "name": reg["name"],
            "width": width,
            "width_expr": str(reg["width"]),
            "count": count,
            "value_width": value_width,
            "enabled": enabled,
            "off_value": int(reg.get("off_value", 0)),
            "pos": bitpos,
        })
        if enabled:
            bitpos += width

    transmissions = (bitpos + dma_bitwidth - 1) // dma_bitwidth

    return layout, transmissions, dma_bitwidth


def regmap_transmissions(regmap_yaml_path):
    """Number of DMA status words regmap.yaml packs into for this configuration."""
    _, transmissions, _ = layout_registers(regmap_yaml_path)
    return transmissions


def _default_regmap_dir():
    """Authoritative regmap.yaml location (test/cocotb_fpga); REGMAP_DIR overrides."""
    return os.environ.get("REGMAP_DIR", os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "test", "cocotb_fpga"))


def _field(reg, value, width):
    """Bits of a value; raises a ValueError if it does not fit. Negative values wrap around, as in the RTL."""
    value = int(value)
    if not -(1 << (width - 1)) <= value < (1 << width):
        raise ValueError(
            "pack_registers: the layer needs %s = %d, but the register has only %d bits in this hardware "
            "configuration. Increase the parameters of its width in regmap.yaml: %s."
            % (reg["name"], value, width, reg["width_expr"])
        )
    return value & ((1 << width) - 1)


def _join_values(reg, values):
    """Bits of a register with several values; too many values raise a ValueError."""
    if len(values) > reg["count"]:
        raise ValueError(
            "pack_registers: %s has %d values, but this hardware configuration has room for %d "
            "(see count in regmap.yaml)." % (reg["name"], len(values), reg["count"])
        )
    return sum(_field(reg, value, reg["value_width"]) << (i * reg["value_width"]) for i, value in enumerate(values))


def _split_values(reg, bits):
    """Inverse of _join_values."""
    mask = (1 << reg["value_width"]) - 1
    return [(bits >> (i * reg["value_width"])) & mask for i in range(reg["count"])]


def pack_registers(values, regmap_yaml_path=None):
    """Pack the register values into the DMA words of the parameter stream.

    A disabled register is not sent. A value that the hardware cannot use
    without it raises a ValueError (0 always means "feature not used").
    A register with several values (count in regmap.yaml) takes a list, missing
    values at its end are 0.
    """
    registers, transmissions, dma_bitwidth = layout_registers(regmap_yaml_path or _default_regmap_dir())
    unknown = sorted(set(values) - {reg["name"] for reg in registers})
    if unknown:
        raise KeyError(
            "pack_registers: %d key(s) match no register in regmap.yaml: %s. "
            "Check the spelling against the register list." % (len(unknown), ", ".join(unknown))
        )
    stream = 0
    for reg in registers:
        if reg["count"] is None:
            value = int(values.get(reg["name"], 0))
        else:
            value = _join_values(reg, values.get(reg["name"], []))
        if not reg["enabled"]:
            if value not in (0, reg["off_value"]):
                raise ValueError(
                    "pack_registers: the layer needs %s = %d, but this hardware configuration has the "
                    "register disabled (see enable in regmap.yaml)." % (reg["name"], value)
                )
            continue
        if reg["count"] is None:
            value = _field(reg, value, reg["width"])
        stream |= value << reg["pos"]
    word_mask = (1 << dma_bitwidth) - 1
    return [(stream >> (i * dma_bitwidth)) & word_mask for i in range(transmissions)]


def unpack_registers(words, regmap_yaml_path=None):
    """Inverse of pack_registers; disabled registers are 0, like the ports of dma_storage.v."""
    registers, transmissions, dma_bitwidth = layout_registers(regmap_yaml_path or _default_regmap_dir())
    stream = sum(int(words[i]) << (i * dma_bitwidth) for i in range(transmissions))
    values = {}
    for reg in registers:
        bits = (stream >> reg["pos"]) & ((1 << reg["width"]) - 1) if reg["enabled"] else 0
        values[reg["name"]] = bits if reg["count"] is None else _split_values(reg, bits)
    return values


def create_regmap_params_vh_file(regmap_yaml_path, output_vh_path=None, output_v_path=None, output_py_path=None):
    """Generate DMA register map files from YAML specification."""

    if output_vh_path is None:
        output_vh_path = os.path.join(os.path.dirname(regmap_yaml_path), "include")
    Path(output_vh_path).mkdir(parents=True, exist_ok=True)
    if output_v_path is None:
        output_v_path = os.path.join(os.path.dirname(regmap_yaml_path))
    Path(output_v_path).mkdir(parents=True, exist_ok=True)
    if output_py_path is None:
        output_py_path = Path(__file__).resolve().parent
    Path(output_py_path).mkdir(parents=True, exist_ok=True)

    YAML_FILE = os.path.join(regmap_yaml_path, "regmap.yaml")
    VERILOG_PARAMS_OUT = os.path.join(output_vh_path, "regmap_params.vh")
    PYTHON_OUT = os.path.join(output_py_path, "regmap_pack.py")
    DMA_STORAGE_OUT = os.path.join(output_v_path, "dma_storage.v")

    registers, num_transmissions, dma_bitwidth = layout_registers(regmap_yaml_path)

    config_data = {
        "TRANSMISSIONS": num_transmissions
    }

    with open("shared_config.json", "w") as f:
        json.dump(config_data, f)
    # 1) Write Verilog parameter file (regmap_params.vh)
    with open(VERILOG_PARAMS_OUT, "w+") as vf:
        vf.write("`ifndef REGMAP_PARAMS_VH\n`define REGMAP_PARAMS_VH\n\n")
        vf.write("// Auto-generated from {}\n\n".format(YAML_FILE))
        vf.write(f"parameter DMA_BITWIDTH = {dma_bitwidth};\n")
        vf.write(f"parameter TRANSMISSIONS = {num_transmissions};\n\n")

        vf.write("// First bit of every register in the gapless parameter stream\n")
        for reg in (r for r in registers if r["enabled"]):
            vf.write(f"parameter PARAMETER_POS_{reg['name']} = {reg['pos']};\n")
        vf.write("\n")
        vf.write("`endif // REGMAP_PARAMS_VH\n")

    print(f"[OK] Verilog parameters written to {VERILOG_PARAMS_OUT}.")

    # 2) Write Python pack/unpack module (regmap_pack.py)
    with open(PYTHON_OUT, "w+") as pf:
        pf.write("# Auto-generated from {}\n".format(YAML_FILE))
        pf.write(f"DMA_BITWIDTH = {dma_bitwidth}\n")
        pf.write(f"TRANSMISSIONS = {num_transmissions}\n\n")
        pf.write("REGISTERS = [\n")
        for reg in (r for r in registers if r["enabled"]):
            pf.write(f"    {{'name': '{reg['name']}', 'width': {reg['width']}, 'pos': {reg['pos']}, "
                     f"'count': {reg['count']}, 'value_width': {reg['value_width']}}},\n")
        pf.write("]\n\n")

        pf.write("def pack_registers(values):\n")
        pf.write("    stream = 0\n")
        pf.write("    for reg in REGISTERS:\n")
        pf.write("        entry = values.get(reg['name'], 0 if reg['count'] is None else [])\n")
        pf.write("        entry = [entry] if reg['count'] is None else entry[:reg['count']]\n")
        pf.write("        mask = (1 << reg['value_width']) - 1\n")
        pf.write("        for i, value in enumerate(entry):\n")
        pf.write("            stream |= (value & mask) << (reg['pos'] + i * reg['value_width'])\n")
        pf.write("    word_mask = (1 << DMA_BITWIDTH) - 1\n")
        pf.write("    return [(stream >> (i * DMA_BITWIDTH)) & word_mask for i in range(TRANSMISSIONS)]\n\n")

        pf.write("def unpack_registers(words):\n")
        pf.write("    stream = sum(words[i] << (i * DMA_BITWIDTH) for i in range(TRANSMISSIONS))\n")
        pf.write("    values = {}\n")
        pf.write("    for reg in REGISTERS:\n")
        pf.write("        mask = (1 << reg['value_width']) - 1\n")
        pf.write("        entry = [(stream >> (reg['pos'] + i * reg['value_width'])) & mask for i in range(reg['count'] or 1)]\n")
        pf.write("        values[reg['name']] = entry[0] if reg['count'] is None else entry\n")
        pf.write("    return values\n")

    print(f"[OK] Python pack/unpack written to {PYTHON_OUT}.")

    # 3) Write ULTRA-LOW-LUT dma_storage.v module (Pipelined Shift Structure)
    with open(DMA_STORAGE_OUT, "w+") as dv:

        dv.write("// Auto-generated from {}\n//\n".format(YAML_FILE))
        dv.write("// DMA Storage Module - Pipelined Shift Register Architecture\n//\n")
        dv.write("// Optimized for minimum LUT footprint. Eliminates the address decoder completely.\n")
        dv.write("// Data is shifted sequentially into a configuration pipe register chain.\n\n")
        dv.write("\n`timescale 1ns / 1ps\n")
        dv.write("`include \"regmap_params.vh\"\n\n")

        # Module header
        dv.write("module dma_storage (\n")
        dv.write("    input  wire                  clk_i,\n")
        dv.write("    input  wire                  rst_ni,           // Active-low reset\n")
        dv.write("    input  wire                  write_en,         // Write enable from DMA\n")
        dv.write(f"    input  wire [DMA_BITWIDTH-1:0] dma_data_i,  // Packed parameter stream\n")

        # Output ports changed to WIRE!
        for reg in registers:
            dv.write(f"    output wire [{reg['width']-1}:0] {reg['name']},\n")
        dv.seek(dv.tell()-2)  # Last comma removal
        dv.write("\n);\n\n")

        # Internal Pipeline Register Chain
        dv.write("  // Flat pipeline chain register to capture all transmissions\n")
        dv.write("  reg [(DMA_BITWIDTH * TRANSMISSIONS)-1:0] pipe_chain_reg;\n\n")

        # Pipelined Shift Block
        dv.write("  // Sequential Shift Register Logic\n")
        dv.write("  always @(posedge clk_i, negedge rst_ni) begin\n")
        dv.write("      if (!rst_ni) begin\n")
        dv.write("          pipe_chain_reg <= {(DMA_BITWIDTH * TRANSMISSIONS){1'b0}};\n")
        dv.write("      end else if (write_en) begin\n")
        dv.write("          // Shift old data right, shift new data into the highest stage\n")
        dv.write("          pipe_chain_reg <= {dma_data_i, pipe_chain_reg[(DMA_BITWIDTH * TRANSMISSIONS)-1:DMA_BITWIDTH]};\n")
        dv.write("      end\n")
        dv.write("  end\n\n")

        # Continuous Assignments for Zero-LUT Bit Slicing
        dv.write("  // Continuous Assignments: Fixed wire routing from the pipeline chain\n")
        dv.write("  // After TRANSMISSIONS words, word 0 is in the lowest stage. The chain then holds\n")
        dv.write("  // the gapless parameter stream, so a register may span several words.\n")
        for reg in registers:
            if not reg["enabled"]:
                dv.write(f"  assign {reg['name']} = {reg['width']}'d0;  // disabled in this configuration\n")
                continue
            pname = f"PARAMETER_POS_{reg['name']}"
            dv.write(f"  assign {reg['name']} = pipe_chain_reg[{pname} + {reg['width']-1} : {pname}];\n")

        dv.write("\nendmodule\n")

    print(f"[OK] Pipelined dma_storage module written to {DMA_STORAGE_OUT}.")


if __name__ == "__main__":
    try:
        path = sys.argv[1]
    except:
        path = os.getcwd()

    try:
        output_pathvh = sys.argv[2]
    except:
        output_pathvh = path

    try:
        output_pathv = sys.argv[3]
    except:
        output_pathv = path

    try:
        output_pathpy = sys.argv[4]
    except:
        output_pathpy = None
    create_regmap_params_vh_file(path, output_pathvh, output_pathv, output_pathpy)