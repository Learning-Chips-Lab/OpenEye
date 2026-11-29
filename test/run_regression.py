#!/usr/bin/env python3
"""Big regression runner for OpenEye.

Runs every pytest/cocotb suite in tiers, one pytest process per entry (no
pytest-xdist: it breaks the generated parameters_*.vh lookup), logs each run and
prints a summary. Failures do not stop the run.

Usage (from anywhere):
    python test/run_regression.py                 # tiers 0-3 (everything)
    python test/run_regression.py --tier 0 1      # selected tiers only
    python test/run_regression.py -k gemm         # entries whose name matches
    python test/run_regression.py --list
    python test/run_regression.py --jobs 4        # independent entries in parallel

Tiers:
    0  pure Python reference tests (seconds)
    1  RTL unit tests: PE, PE cluster, data pipeline, iact constructor (minutes)
    2  cocotb_fpga end-to-end, default (CNN + FC) build (long)
    3  cocotb_fpga with TRANSFORMER_EN=1 (GEMM / attention) and cocotb_parallel (long)

Logs and summary: test/.regression/<timestamp>/ (summary.txt, one .log per entry).
Exit code is non-zero if any entry failed.
"""
import argparse
import concurrent.futures as cf
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

TEST = Path(__file__).resolve().parent
ROOT = TEST.parent
PY = ROOT / "openeye_env" / "bin" / "python"

# libraries the oss-cad-suite vvp wrapper cannot find on its own
PRELOAD = ":".join(
    f"/usr/lib64/{n}"
    for n in ("libcrypto.so.3", "libssl.so.3", "librt.so.1", "libdl.so.2", "libutil.so.1")
)

# (name, tier, directory relative to test/, pytest args, extra env, timeout seconds)
T = 3600
ENTRIES = [
    ("py_reference", 0, ".",
     ["test_conv_reference.py", "test_dense_output.py", "test_dense_reference.py",
      "test_layer_adapter.py", "test_pe_cluster_regression.py", "test_ram_write_mask.py"], {}, T),
    ("pe", 1, "cocotb_PE", ["."], {}, T),
    ("pe_simple", 1, "cocotb_PE_simple", ["."], {}, T),
    ("data_pipeline", 1, "cocotb_data_pipeline", ["."], {}, T),
    ("pe_cluster", 1, "cocotb_PE_cluster", ["."], {}, 4 * T),
    ("iact_constructor", 1, "cocotb_iact_stream_constructor", ["."], {}, 2 * T),
    ("fpga_single_layers", 2, "cocotb_fpga", ["test_single_layers.py"], {}, 4 * T),
    ("fpga_conv", 2, "cocotb_fpga", ["test_conv3x3_sparse.py", "test_conv_const.py"], {}, 4 * T),
    ("fpga_pooling", 2, "cocotb_fpga", ["test_pooling.py"], {}, 2 * T),
    ("fpga_nets", 2, "cocotb_fpga", ["test_nets.py"], {}, 8 * T),
    ("fpga_gemm_default", 2, "cocotb_fpga", ["test_gemm_layer.py"], {}, 4 * T),
    ("fpga_gemm_transformer", 3, "cocotb_fpga", ["test_gemm_layer.py"],
     {"GEMM_TRANSFORMER_EN": "1"}, 4 * T),
    ("fpga_attention", 3, "cocotb_fpga", ["test_attention.py"], {}, 4 * T),
    ("parallel", 3, "cocotb_parallel", ["."], {}, 8 * T),
]


def run_entry(entry, outdir, extra_pytest):
    name, _tier, rel, args, env_extra, timeout = entry
    cwd = TEST / rel
    env = dict(os.environ, LD_PRELOAD=PRELOAD, **env_extra)
    cmd = [str(PY), "-m", "pytest", *args, "-p", "no:cacheprovider", "-o", "log_cli=false", "-q",
           *extra_pytest]
    log = outdir / f"{name}.log"
    t0 = time.time()
    with open(log, "w") as fh:
        fh.write("$ " + " ".join(cmd) + f"\n(cwd {cwd})\n\n")
        fh.flush()
        try:
            rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                timeout=timeout).returncode
            status = "PASS" if rc == 0 else ("EMPTY" if rc == 5 else "FAIL")
        except subprocess.TimeoutExpired:
            status = "TIMEOUT"
    return name, status, time.time() - t0, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tier", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("-k", dest="match", default=None, help="substring of entry name")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel entries (sims use separate temp dirs per test id; try with care)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fail-fast", action="store_true", help="stop scheduling after first failure")
    ap.add_argument("pytest_args", nargs="*", help="extra args after --, passed to pytest")
    a = ap.parse_args()

    sel = [e for e in ENTRIES if e[1] in a.tier and (a.match is None or a.match in e[0])]
    if a.list:
        for e in sel:
            print(f"tier {e[1]}  {e[0]:24s} {e[2]}/{' '.join(e[3])}  {e[4] or ''}")
        return 0
    if not PY.exists():
        sys.exit(f"missing {PY}")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = TEST / ".regression" / stamp
    outdir.mkdir(parents=True)
    print(f"logs: {outdir}", flush=True)

    results = []
    with cf.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = [ex.submit(run_entry, e, outdir, a.pytest_args) for e in sel]
        for f in cf.as_completed(futs):
            name, status, dt, log = f.result()
            results.append((name, status, dt, log))
            print(f"{status:8s} {name:24s} {dt/60:7.1f} min  {log}", flush=True)
            if a.fail_fast and status != "PASS":
                for g in futs:
                    g.cancel()

    order = {e[0]: i for i, e in enumerate(ENTRIES)}
    results.sort(key=lambda r: order[r[0]])
    lines = [f"{s:8s} {n:24s} {d/60:7.1f} min" for n, s, d, _ in results]
    bad = [r for r in results if r[1] != "PASS"]
    lines.append(f"\n{len(results) - len(bad)}/{len(results)} entries passed")
    text = "\n".join(lines)
    (outdir / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
