# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.
"""Write the DMA streams of a simulation as C headers for openeye_test.c.

The FPGA testbench (test/cocotb_fpga, `make run`) writes per layer
  demo/layer_<name>/dma_stream_input.txt     input stream, one decimal 64-bit word per line
  demo/layer_<name>/dma_stream_input_<n>.txt further transmissions (tiles) of the layer
  demo/layer_<name>/dma_stream_ref.txt       expected output, one binary word per line

This script writes dma_stream.h (all input streams in order: n_layers,
dma_input_stream_lengths, dma_input_stream) and dma_stream_out.h
(dma_output_length, dma_output_reference of the last layer).
Each transmission is one DMA transfer; only the last one is read back.

    python fpga/sw/generate_dma_header.py [-d DEMO_DIR] [-o OUT_DIR] [LAYER ...]

LAYER are the layer names in the order of the net (e.g. conv2d conv2d_1);
without them the demo directory must hold exactly one layer.
"""

import argparse
import re
from pathlib import Path

WORD_BYTES = 8


def layer_streams(layer_dir):
    """Input stream files of a layer: the first transmission, then the tiles in order."""
    files = []
    for f in layer_dir.glob("dma_stream_input*.txt"):
        m = re.fullmatch(r"dma_stream_input(?:_([0-9]+))?\.txt", f.name)
        if m:
            files.append((int(m.group(1) or 0), f))
    if not files:
        raise FileNotFoundError(f"no dma_stream_input*.txt in {layer_dir}")
    return [f for _, f in sorted(files)]


def find_layers(demo_dir, names):
    if names:
        dirs = [demo_dir / f"layer_{n}" for n in names]
        missing = [str(d) for d in dirs if not d.is_dir()]
        if missing:
            raise FileNotFoundError("missing layer directories: " + ", ".join(missing))
        return dirs
    dirs = sorted(d for d in demo_dir.glob("layer_*") if (d / "dma_stream_input.txt").exists())
    if len(dirs) != 1:
        raise SystemExit(f"{demo_dir} holds {len(dirs)} layers "
                         f"({', '.join(d.name for d in dirs)}): give their names in net order")
    return dirs


def bytes_of(words):
    """Little-endian bytes of 64-bit words, as the DMA sends them."""
    return [(w >> (8 * i)) & 0xff for w in words for i in range(WORD_BYTES)]


def c_array(values):
    lines = [", ".join(f"0x{v:02x}" for v in values[i:i + WORD_BYTES])
             for i in range(0, len(values), WORD_BYTES)]
    return ",\n".join(lines)


def write_input_stream_header(layer_dirs, out_dir):
    transfers = []
    for d in layer_dirs:
        for f in layer_streams(d):
            words = [int(line) for line in f.read_text().split()]
            transfers.append(bytes_of(words))
    data = [b for t in transfers for b in t]
    header = (f"int n_layers = {len(transfers)};\n"
              f"int dma_input_stream_lengths[{len(transfers)}] = "
              f"{{{', '.join(str(len(t)) for t in transfers)}}};\n"
              f"u8 dma_input_stream[{len(data)}] = {{\n{c_array(data)}\n}};\n")
    (out_dir / "dma_stream.h").write_text(header)
    return transfers


def write_output_stream_header(layer_dirs, out_dir):
    last = layer_dirs[-1]
    if len(layer_streams(last)) > 1:
        raise SystemExit(f"{last.name} is sent in several tiles; openeye_test.c reads back only one transfer")
    words = [int(line, 2) for line in (last / "dma_stream_ref.txt").read_text().split()]
    data = bytes_of(words)
    header = (f"int dma_output_length = {len(data)};\n"
              f"u8 dma_output_reference[{len(data)}] = {{\n{c_array(data)}\n}};\n")
    (out_dir / "dma_stream_out.h").write_text(header)
    return data


def main():
    default_demo = Path(__file__).resolve().parents[2] / "test" / "cocotb_fpga" / "demo"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("layers", nargs="*", help="layer names in net order")
    parser.add_argument("-d", "--demo-dir", type=Path, default=default_demo)
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    layer_dirs = find_layers(args.demo_dir, args.layers)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    transfers = write_input_stream_header(layer_dirs, args.out_dir)
    output = write_output_stream_header(layer_dirs, args.out_dir)
    print(f"{', '.join(d.name for d in layer_dirs)}: {len(transfers)} transfers, "
          f"{sum(map(len, transfers))} bytes in, {len(output)} bytes out -> {args.out_dir}")


if __name__ == "__main__":
    main()
