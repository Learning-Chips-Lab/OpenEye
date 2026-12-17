#!/usr/bin/env python3
"""DMA Register Map Generator for OpenEye Neural Network Accelerator.

This module generates the DMA register map infrastructure from a YAML specification.
It produces three critical files that enable efficient parameter transfer to hardware:

1. **regmap_params.vh** - Verilog localparams of the layout (widths, positions, TRANSMISSIONS) as
   functions of the module parameters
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


# Names in regmap.yaml that differ from the Verilog parameter of OpenEye_FPGA
VERILOG_NAMES = {"Psums_per_PE": "PSUM_PER_PE", "Iacts_Addr_per_PE": "IACT_ADDR_PER_PE"}


def verilog_expr(expr, names=None):
    """Translate a width, count or enable expression of regmap.yaml into a Verilog constant expression.

    Supported: integers, parameter names, int(), ceil(log2(x)) ($clog2, the same for integers >= 1),
    max(a, b), + - * // **, comparisons, and/or/not. The names used are added to the set names.
    """
    import ast

    def tr(node):
        if isinstance(node, ast.Expression):
            return tr(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return str(int(node.value))
        if isinstance(node, ast.Name):
            name = VERILOG_NAMES.get(node.id, node.id)
            if names is not None:
                names.add(name)
            return name
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn, args = node.func.id, node.args
            if fn == "int" and len(args) == 1:
                return tr(args[0])
            if (fn == "ceil" and len(args) == 1 and isinstance(args[0], ast.Call)
                    and getattr(args[0].func, "id", None) == "log2" and len(args[0].args) == 1):
                return f"$clog2({tr(args[0].args[0])})"
            if fn == "max" and len(args) == 2:
                a, b = tr(args[0]), tr(args[1])
                return f"(({a}) > ({b}) ? ({a}) : ({b}))"
        if isinstance(node, ast.BinOp):
            ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "/", ast.Pow: "**"}
            if type(node.op) in ops:
                return f"({tr(node.left)} {ops[type(node.op)]} {tr(node.right)})"
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            ops = {ast.Gt: ">", ast.GtE: ">=", ast.Lt: "<", ast.LtE: "<=", ast.Eq: "==", ast.NotEq: "!="}
            if type(node.ops[0]) in ops:
                return f"({tr(node.left)} {ops[type(node.ops[0])]} {tr(node.comparators[0])})"
        if isinstance(node, ast.BoolOp):
            op = " && " if isinstance(node.op, ast.And) else " || "
            return "(" + op.join(f"({tr(v)} != 0)" for v in node.values) + ")"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"(({tr(node.operand)}) == 0)"
        raise ValueError(f"regmap.yaml: expression {expr!r} cannot be translated to Verilog ({ast.dump(node)})")

    return tr(ast.parse(str(expr), mode="eval"))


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
            "count_expr": str(reg["count"]) if "count" in reg else None,
            "enable_expr": str(reg.get("enable", 1)),
            "count": count,
            "value_width": value_width,
            "enabled": enabled,
            "off_value": int(reg.get("off_value", 0)),
            "pos": bitpos,
        })
        if enabled:
            bitpos += width

    transmissions = (bitpos + dma_bitwidth - 1) // dma_bitwidth
    layout_registers.context = comb_ctx

    return layout, transmissions, dma_bitwidth


def dma_storage_parameters(regmap_yaml_path=None):
    """Parameters of the generated dma_storage.v with their values in the current configuration."""
    registers, _, dma_bitwidth = layout_registers(regmap_yaml_path or _default_regmap_dir())
    names = set()
    for reg in registers:
        for expr in (reg["width_expr"], reg["count_expr"], reg["enable_expr"]):
            if expr is not None:
                verilog_expr(expr, names)
    values = {name: _parameter_value(name, layout_registers.context) for name in sorted(names - {"DMA_BITWIDTH"})}
    return {"DMA_BITWIDTH": dma_bitwidth} | values


def _parameter_value(name, ctx):
    """Value of a Verilog parameter of dma_storage in this configuration (default of the generated module)."""
    for key in [name] + [k for k, v in VERILOG_NAMES.items() if v == name]:
        if key in ctx:
            return int(ctx[key])
    raise KeyError(f"regmap.yaml uses {name}, which is no parameter of the configuration")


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
    # 1) Write the layout as Verilog localparams (regmap_params.vh). They are expressions of the
    # parameters of the including module, so the layout follows the parameters set at elaboration
    # (e.g. in the Vivado IP GUI). Included in the body of dma_storage and OpenEye_FPGA, so there is
    # no include guard.
    names = {"DMA_BITWIDTH"}
    with open(VERILOG_PARAMS_OUT, "w+") as vf:
        vf.write("// Auto-generated from {}\n".format(YAML_FILE))
        vf.write("// Layout of the gapless parameter stream as functions of the module parameters.\n")
        vf.write("// Included in the body of dma_storage and OpenEye_FPGA (no include guard).\n\n")
        prev = None
        for reg in registers:
            n = reg["name"]
            w = verilog_expr(reg["width_expr"], names)
            c = verilog_expr(reg["count_expr"], names) if reg["count_expr"] is not None else "1"
            e = verilog_expr(reg["enable_expr"], names)
            vf.write(f"localparam integer REGMAP_V_{n} = {w};\n")
            vf.write(f"localparam integer REGMAP_N_{n} = {c};\n")
            vf.write(f"localparam integer REGMAP_W_{n} = (REGMAP_V_{n} < 1 ? 1 : REGMAP_V_{n})"
                     f" * (REGMAP_N_{n} < 1 ? 1 : REGMAP_N_{n});  // width of the port\n")
            vf.write(f"localparam integer REGMAP_EN_{n} = (({e}) != 0) ? 1 : 0;\n")
            pos = "0" if prev is None else f"PARAMETER_POS_{prev} + (REGMAP_EN_{prev} != 0 ? REGMAP_W_{prev} : 0)"
            vf.write(f"localparam integer PARAMETER_POS_{n} = {pos};  // first bit in the stream\n\n")
            prev = n
        vf.write(f"localparam integer REGMAP_BITS = PARAMETER_POS_{prev} + (REGMAP_EN_{prev} != 0 ? REGMAP_W_{prev} : 0);\n")
        vf.write("localparam integer TRANSMISSIONS = (REGMAP_BITS + DMA_BITWIDTH - 1) / DMA_BITWIDTH;"
                 "  // DMA words of the stream\n")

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

    # 3) Write dma_storage.v. The parameters get the values of this configuration as defaults;
    # OpenEye_FPGA passes its own, so the ports and the layout follow them.
    ctx = layout_registers.context
    params = sorted(names - {"DMA_BITWIDTH"})
    with open(DMA_STORAGE_OUT, "w+") as dv:
        dv.write("// Auto-generated from {}\n//\n".format(YAML_FILE))
        dv.write("// DMA Storage Module - Pipelined Shift Register Architecture\n//\n")
        dv.write("// The parameter words are shifted into one register chain; every register is a fixed\n")
        dv.write("// slice of it (no address decoder). Widths and positions are functions of the parameters\n")
        dv.write("// (regmap_params.vh); the defaults are the configuration the file was generated for.\n\n")
        dv.write("`timescale 1ns / 1ps\n\n")

        dv.write("module dma_storage #(\n")
        dv.write(f"    parameter integer DMA_BITWIDTH = {dma_bitwidth}")
        for p in params:
            dv.write(f",\n    parameter integer {p} = {_parameter_value(p, ctx)}")
        dv.write("\n) (\n    clk_i,\n    rst_ni,\n    write_en,\n    dma_data_i")
        for reg in registers:
            dv.write(f",\n    {reg['name']}")
        dv.write("\n);\n\n")
        dv.write("`include \"regmap_params.vh\"\n\n")
        dv.write("  input  wire                    clk_i;\n")
        dv.write("  input  wire                    rst_ni;      // Active-low reset\n")
        dv.write("  input  wire                    write_en;    // Write enable from DMA\n")
        dv.write("  input  wire [DMA_BITWIDTH-1:0] dma_data_i;  // Packed parameter stream\n")
        for reg in registers:
            dv.write(f"  output wire [REGMAP_W_{reg['name']}-1:0] {reg['name']};\n")
        dv.write("\n")

        dv.write("  // Flat pipeline chain register to capture all transmissions\n")
        dv.write("  reg [(DMA_BITWIDTH * TRANSMISSIONS)-1:0] pipe_chain_reg;\n\n")
        dv.write("  // Sequential Shift Register Logic\n")
        dv.write("  always @(posedge clk_i, negedge rst_ni) begin\n")
        dv.write("      if (!rst_ni) begin\n")
        dv.write("          pipe_chain_reg <= {(DMA_BITWIDTH * TRANSMISSIONS){1'b0}};\n")
        dv.write("      end else if (write_en) begin\n")
        dv.write("          // Shift old data right, shift new data into the highest stage\n")
        dv.write("          pipe_chain_reg <= {dma_data_i, pipe_chain_reg[(DMA_BITWIDTH * TRANSMISSIONS)-1:DMA_BITWIDTH]};\n")
        dv.write("      end\n")
        dv.write("  end\n\n")

        dv.write("  // After TRANSMISSIONS words, word 0 is in the lowest stage. The chain then holds\n")
        dv.write("  // the gapless parameter stream, so a register may span several words.\n")
        dv.write("  // A disabled register is not sent; its port is constant 0.\n")
        dv.write("  generate\n")
        for reg in registers:
            n = reg["name"]
            dv.write(f"    if (REGMAP_EN_{n} != 0) begin : g_{n}\n")
            dv.write(f"      assign {n} = pipe_chain_reg[PARAMETER_POS_{n} +: REGMAP_W_{n}];\n")
            dv.write(f"    end else begin : g_{n}_off\n")
            dv.write(f"      assign {n} = {{REGMAP_W_{n}{{1'b0}}}};\n")
            dv.write("    end\n")
        dv.write("  endgenerate\n\nendmodule\n")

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