# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

import fcntl
import logging
import os
import shutil
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cocotb_test.simulator
import pytest

logger = logging.getLogger("cocotb")

import open_eye.generator as generator
import open_eye.test_utils_main as ptu
import open_eye.vh_file_creator as vh_file_creator
from open_eye import hdl_dir, open_eye_dir, test_dir

warnings.filterwarnings("ignore", message=".*Using kwargs is deprecated.*", category=DeprecationWarning)

##########################################################################################
# Clock & Simulator Configuration
clk_cycle = 10
clk_cycle_unit = "ns"

clk_delay_in = 100
clk_delay_unit_in = "ps"

clk_delay_out = 100
clk_delay_unit_out = "ps"

sim = os.environ.get("SIM", "verilator")                 # "verilator" or "icarus"
waves_output = os.environ.get("WAVES", "0") == "1"       # WAVES=1 für FST-Traces aktivieren
verilator_opt = os.environ.get("VERILATOR_OPT", "-O1")   # -O1 kompiliert ~3-4x schneller als -O3
isolated_layer_trials = True
##########################################################################################


def _build_base_env(
    layer, NUM_FILTERS, STRIDE, KERNEL_SIZE_X, KERNEL_SIZE_Y,
    INPUT_SIZE_X, INPUT_SIZE_Y, INPUT_CHANNELS, BRANCHES,
    USE_SPARSE_IACTS, USE_SPARSE_WGHTS, USE_RANDOM_VALUES,
    CLUSTER_ROWS, CLUSTER_COLUMNS, DMA_BITWIDTH, SPARSITY_EN,
    NUM_GLB_IACT, NUM_GLB_PSUM, NUM_GLB_WGHT, PARALLEL_MACS, LOGGER_LEVEL
):
    env = os.environ.copy()
    env.update({
        "CLOCK_LEN": str(clk_cycle),
        "CLOCK_UNIT": clk_cycle_unit,
        "CLOCK_DELAY_INPUT": str(clk_delay_in),
        "CLOCK_DELAY_UNIT_INPUT": clk_delay_unit_in,
        "CLOCK_DELAY_OUTPUT": str(clk_delay_out),
        "CLOCK_DELAY_UNIT_OUTPUT": clk_delay_unit_out,
        "LAYER": str(layer),
        "NUM_FILTERS": str(NUM_FILTERS),
        "STRIDE": str(STRIDE),
        "KERNEL_SIZE_X": str(KERNEL_SIZE_X),
        "KERNEL_SIZE_Y": str(KERNEL_SIZE_Y),
        "INPUT_SIZE_X": str(INPUT_SIZE_X),
        "INPUT_SIZE_Y": str(INPUT_SIZE_Y),
        "INPUT_CHANNELS": str(INPUT_CHANNELS),
        "USE_SPARSE_IACTS": str(USE_SPARSE_IACTS),
        "USE_SPARSE_WGHTS": str(USE_SPARSE_WGHTS),
        "USE_SPARSE_WEIGHTS": str(USE_SPARSE_WGHTS),
        "USE_RANDOM_VALUES": str(USE_RANDOM_VALUES),
        "CLUSTER_ROWS": str(CLUSTER_ROWS),
        "CLUSTER_COLUMNS": str(CLUSTER_COLUMNS),
        "PARALLEL_MACS": str(PARALLEL_MACS),
        "NUM_GLB_IACT": str(NUM_GLB_IACT),
        "NUM_GLB_WGHT": str(NUM_GLB_WGHT),
        "NUM_GLB_PSUM": str(NUM_GLB_PSUM),
        "LOGGER_LEVEL": str(LOGGER_LEVEL),
        "DMA_BITWIDTH": str(DMA_BITWIDTH),
        "SPARSITY_EN": str(SPARSITY_EN),
        "BRANCHES": str(BRANCHES),
        "DATA_IACT_BITWIDTH": "8",
        "DATA_PSUM_BITWIDTH": "32",
        "DATA_WGHT_BITWIDTH": "8",
        "DATA_IACT_OVERHEAD": "4",
        "DATA_WGHT_IGNORE_ZEROS": "4",
        "TRANS_BITWIDTH_IACT": "16",
        "TRANS_BITWIDTH_WGHT": "8",
        "TRANS_BITWIDTH_PSUM": "32",
        "IACT_RAM_CELLS": "4",
        "IACT_PER_PE": "16",
        "PE_IACT_ADDR_ADDR": "9",
        "WGHT_PER_PE": "96",
        "PE_WGHT_ADDR_ADDR": "16",
        "PSUM_PER_PE": "32",
        "BUFFER_WIDTH_IACT": "23",
        "BUFFER_WIDTH_PSUM": "24",
        "BUFFER_WIDTH_WGHT": "24",
        "QUANT_AMOUNT": "1024",
        "TRANS_WORDS": "4",
        "CYCLE_WIDTH": "32",
        "LIMIT_SIZE_IACT": "18",
        "LIMIT_SIZE_WGHT": "12",
        "LIMIT_SIZE_PSUM": "16",
        "CHANNEL_CYCLE_WIDTH": "12",
        "STRIDE_ENABLED": "1",
        "DEPTHWISE_ENABLED": "0",
    })
    return env


def _get_sim_flags(sim_build_dir: Path):
    """Spiegelt die Simulator-Flags aus dem Makefile exakt wider."""
    defines = {
        "USE_INTERNAL_PARAMS_PE": "1",
        "USE_INTERNAL_PARAMS_PE_cluster": "1",
    }
    plusargs = []

    # sim_build_dir MUSS vor hdl/include stehen, damit generierte .vh-Dateien Vorrang haben
    inc_args = [
        f"-I{sim_build_dir}",
        f"-I{Path(hdl_dir) / 'include'}",
    ]

    if sim == "icarus":
        compile_args = ["-g2012", *inc_args]
        sim_args = ["-v"]
        cocotb_waves = False
        if waves_output:
            plusargs.append("-fst")
        else:
            defines["NO_TRACE"] = "TRUE"
    else:  # verilator
        compile_args = [
            "-Wall",
            "-Wno-fatal",
            verilator_opt,
            "--x-assign", "fast",
            "--x-initial", "fast",
            "-CFLAGS", f"{verilator_opt} -march=native",
            *inc_args,
        ]
        sim_args = []
        cocotb_waves = waves_output
        if waves_output:
            compile_args.extend(["--trace-fst", "--trace-structs"])
            sim_args.append("--trace-fst")
        else:
            defines["NO_TRACE"] = "TRUE"

    return compile_args, sim_args, plusargs, defines, cocotb_waves


_PREPARED_SETUPS = {}


def _prepare_architecture_once(base_dir: Path, base_env: dict, compile_jobs: int):
    key = str(base_dir)
    if key in _PREPARED_SETUPS:
        return _PREPARED_SETUPS[key]

    base_dir.mkdir(parents=True, exist_ok=True)
    sim_build_dir = base_dir / "sim_build"
    demo_dir = base_dir / "demo"
    sim_build_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    regmap_dir = Path(test_dir) / "cocotb_fpga"
    python_search = [str(test_dir), str(regmap_dir)]
    lock_file = base_dir / ".build.lock"

    # File-Lock verhindert Race-Conditions, falls mehrere Worker dieselbe Config berühren
    with open(lock_file, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)

        subprocess.run(
            [sys.executable, str(Path(open_eye_dir) / "generator.py"), str(regmap_dir), str(sim_build_dir)],
            check=True,
            env=base_env,
        )
        os.environ.update(base_env)
        vh_file_creator.create_vh_file_from_envvars(str(sim_build_dir), str(hdl_dir) + "/", toplevel="OpenEye_FPGA")
        generator.create_regmap_params_vh_file(str(regmap_dir), str(sim_build_dir), str(sim_build_dir))

        plan_env = base_env.copy()
        plan_env["ONLY_FILES"] = "1"
        plan_env["ISOLATED_LAYER_TRIALS"] = "1"
        subprocess.run(
            [sys.executable, "-m", "open_eye.execution_plan", "--out", "demo"],
            check=True,
            cwd=str(base_dir),
            env=plan_env,
        )

        verilog_sources = [
            src for src in ptu.get_verilog_sources(str(hdl_dir))
            if os.path.basename(src) != "dma_storage.v"
        ]
        verilog_sources.append(str(sim_build_dir / "dma_storage.v"))

        compile_args, sim_args, plusargs, defines, cocotb_waves = _get_sim_flags(sim_build_dir)

        # Paralleles C++-Kompilieren für Vtop.mk auf den zugewiesenen Kernen des Workers
        compile_env = base_env.copy()
        if compile_jobs > 1 and "MAKEFLAGS" not in compile_env:
            compile_env["MAKEFLAGS"] = f"-j{compile_jobs}"

        # Einmaliger Compile in sim_build_dir (compile_only=True)
        cocotb_test.simulator.run(
            python_search=python_search,
            verilog_sources=verilog_sources,
            toplevel="OpenEye_FPGA",
            module="OpenEye_FPGA_tb",
            sim_build=str(sim_build_dir),
            sim_dir=str(sim_build_dir),
            testcase="start_test_fpga",
            defines=defines,
            parameters={"MAX_POOLING": 1, "AVERAGE_POOLING": 0},
            compile_only=True,
            force_compile=True,
            waves=cocotb_waves,
            simulator=sim,
            compile_args=compile_args,
            sim_args=sim_args,
            plusargs=plusargs,
            extra_env=compile_env,
        )

        fcntl.flock(lf, fcntl.LOCK_UN)

    entries_file = demo_dir / "hw_layer_entries.txt"
    layer_entries = []
    if isolated_layer_trials and entries_file.exists():
        for token in entries_file.read_text().split():
            if ":" in token:
                idx, dir_name = token.split(":", 1)
                layer_entries.append((idx, dir_name))
    else:
        layer_entries.append(("", "full_run"))

    info = {
        "sim_build_dir": sim_build_dir,
        "plan_path": demo_dir / "plan.pkl",
        "verilog_sources": verilog_sources,
        "layer_entries": layer_entries,
        "python_search": python_search,
    }
    _PREPARED_SETUPS[key] = info
    return info


@pytest.mark.parametrize("LOGGER_LEVEL", [0])
@pytest.mark.parametrize("NUM_FILTERS", [16])
@pytest.mark.parametrize("STRIDE", [1])
@pytest.mark.parametrize("KERNEL_SIZE_X", [3])
@pytest.mark.parametrize("KERNEL_SIZE_Y", [3])
@pytest.mark.parametrize("INPUT_SIZE_X", [28])
@pytest.mark.parametrize("INPUT_SIZE_Y", [4])
@pytest.mark.parametrize("INPUT_CHANNELS", [2])
@pytest.mark.parametrize("USE_SPARSE_IACTS", [0])
@pytest.mark.parametrize("USE_SPARSE_WGHTS", [0])
@pytest.mark.parametrize("USE_RANDOM_VALUES", [1])
@pytest.mark.parametrize("BRANCHES", [2])
@pytest.mark.parametrize("CLUSTER_ROWS", [8])
@pytest.mark.parametrize("CLUSTER_COLUMNS", [1, 2])
@pytest.mark.parametrize("NUM_GLB_IACT", [1])
@pytest.mark.parametrize("NUM_GLB_PSUM", [4])
@pytest.mark.parametrize("NUM_GLB_WGHT", [3])
@pytest.mark.parametrize("DMA_BITWIDTH", [32])
@pytest.mark.parametrize("SPARSITY_EN", [0, 1])
@pytest.mark.parametrize("PARALLEL_MACS", [1, 2])
@pytest.mark.filterwarnings("ignore::DeprecationWarning:cocotb_test")
@pytest.mark.filterwarnings("ignore:Using kwargs is deprecated:DeprecationWarning")
def test_single_conv_layer(
    request,
    NUM_FILTERS, STRIDE, KERNEL_SIZE_X, KERNEL_SIZE_Y, INPUT_SIZE_X, INPUT_SIZE_Y, INPUT_CHANNELS, BRANCHES,
    USE_SPARSE_IACTS, USE_SPARSE_WGHTS, USE_RANDOM_VALUES,
    CLUSTER_ROWS, CLUSTER_COLUMNS, DMA_BITWIDTH, SPARSITY_EN, NUM_GLB_IACT, NUM_GLB_PSUM, NUM_GLB_WGHT, PARALLEL_MACS, LOGGER_LEVEL
):
    layer = os.environ.get("LAYER", "SqueezeNet")
    arch_name = f"test_fpga__data_{layer}_xr{CLUSTER_ROWS}xc{CLUSTER_COLUMNS}_macs{PARALLEL_MACS}_spen{SPARSITY_EN}"

    custom_target_base = request.config.getoption("--target-dir", default=None) or os.environ.get("OUT_DIR")
    if custom_target_base:
        base_dir = Path(custom_target_base).resolve() / arch_name
    else:
        base_dir = Path(test_dir) / ".temp" / arch_name

    total_cores = int(os.environ.get("MAX_TOTAL_CORES", os.cpu_count() or 80))
    xdist_workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", 1))
    cores_per_test = max(1, total_cores // xdist_workers)

    base_env = _build_base_env(
        layer, NUM_FILTERS, STRIDE, KERNEL_SIZE_X, KERNEL_SIZE_Y,
        INPUT_SIZE_X, INPUT_SIZE_Y, INPUT_CHANNELS, BRANCHES,
        USE_SPARSE_IACTS, USE_SPARSE_WGHTS, USE_RANDOM_VALUES,
        CLUSTER_ROWS, CLUSTER_COLUMNS, DMA_BITWIDTH, SPARSITY_EN,
        NUM_GLB_IACT, NUM_GLB_PSUM, NUM_GLB_WGHT, PARALLEL_MACS, LOGGER_LEVEL
    )

    setup = _prepare_architecture_once(base_dir, base_env, compile_jobs=cores_per_test)
    compile_args, sim_args, plusargs, defines, cocotb_waves = _get_sim_flags(setup["sim_build_dir"])

    shutil.rmtree(base_dir / "runs", ignore_errors=True)
    failed_layers = []

    def _run_single_layer(idx: str, dir_name: str):
        run_dir = base_dir / "runs" / dir_name
        run_dir.mkdir(parents=True, exist_ok=True)
        # Falls $dumpfile relativ auf "sim_build/OpenEye_FPGA.fst" zeigt:
        (run_dir / "sim_build").mkdir(exist_ok=True)

        layer_env = base_env.copy()
        layer_env.update({
            "PLAN_PATH": str(setup["plan_path"]),
            "ISOLATED_LAYER_TRIALS": "1" if isolated_layer_trials else "0",
            "TARGET_LAYER_IDX": str(idx),
            "COCOTB_LOG_FILE_PATH": str(run_dir / "cocotb_sim.log"),
            "COCOTB_RESULTS_FILE": str(run_dir / "results.xml"),
            "COCOTB_TRACE": "1" if (sim == "verilator" and waves_output) else "0",
        })

        # sim_build zeigt auf das bereits kompilierte Verzeichnis (kein Recompile!),
        # sim_dir zeigt auf run_dir (isoliertes Arbeitsverzeichnis für Logs/Traces/results.xml).
        cocotb_test.simulator.run(
            python_search=setup["python_search"],
            verilog_sources=setup["verilog_sources"],
            toplevel="OpenEye_FPGA",
            module="OpenEye_FPGA_tb",
            sim_build=str(setup["sim_build_dir"]),
            sim_dir=str(run_dir),
            testcase="start_test_fpga",
            defines=defines,
            parameters={"MAX_POOLING": 1, "AVERAGE_POOLING": 0},
            compile_only=False,
            force_compile=False,
            waves=cocotb_waves,
            simulator=sim,
            compile_args=compile_args,
            sim_args=sim_args,
            plusargs=plusargs,
            extra_env=layer_env,
        )

    max_workers = min(len(setup["layer_entries"]), cores_per_test)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_run_single_layer, idx, dir_name): (idx, dir_name)
            for idx, dir_name in setup["layer_entries"]
        }
        for future in as_completed(futures):
            idx, dir_name = futures[future]
            try:
                future.result()
            except Exception as exc:
                failed_layers.append((idx, dir_name, str(exc)))

    assert not failed_layers, f"Fehlgeschlagene Layer in {arch_name}: {failed_layers}"


if __name__ == '__main__':
    pytest.main([__file__, "-v", "-s", "-p", "no:warnings"])