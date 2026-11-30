# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

"""Opt-in RTL cycle tracers, stall detectors, and PE/cluster diagnostic dump helpers."""

import logging
import os

import cocotb
from cocotb.triggers import FallingEdge, Timer

from open_eye.rtl_buffer_utils import (
    _ram_word,
    _signed,
    dump_iact_path,
    fsm_probe_samples,
    fsm_state_trace,
    fsm_states_seen,
)

logger = logging.getLogger("cocotb")

iact_handoff_counts = {"enable": {}, "handshake": {}, "choose": {}, "cycles": 0}
cluster_iact_counts = {}
pe_iact_counts = {}
converter_store_counts = {}
conv_array_seen = {}
psum_stream_counts = {}


async def trace_pe_iact(ptp, dut, oep, max_lines=2000):
    """Per-cycle iact trace at one PE (opt-in: TRACE_PE_IACT=cx,cy,col,row[,t0,t1])."""
    try:
        parts = [float(v) for v in os.environ.get("TRACE_PE_IACT", "0,0,0,0").split(",")]
        cx, cy, col, row = (int(v) for v in parts[:4])
        t0, t1 = (parts[4], parts[5]) if len(parts) >= 6 else (0.0, 1e12)
        pe = (
            dut.OpenEye_Parallel.gen_x[cx].gen_y[cy].OpenEye_Cluster.pe_cluster.gen_X[col].gen_Y[row].pe
        )
        sp = pe.iact_data_SPad
    except Exception as exc:
        logger.error("trace_pe_iact: PE not reachable (%s)", type(exc).__name__)
        return

    def txt(sig):
        try:
            return str(sig.value)
        except Exception:
            return "?"

    lines = 0
    last_state = None
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        now = cocotb.utils.get_sim_time("ns")
        if now < t0:
            continue
        if now > t1:
            return
        cur_state = txt(pe.current_state_computing)
        cur_key = (cur_state, txt(pe.psum_enable_i), txt(pe.compute_i), txt(pe.psum_ready_o))
        if cur_key != last_state:
            logger.info(
                "pestate t=%s st=%s compute_i=%s psum_en_i=%s psum_rdy_i=%s psum_rdy_o=%s data_set=%s words_iact=%s words_wght=%s",
                cocotb.utils.get_sim_time("ns"),
                cur_state,
                txt(pe.compute_i),
                txt(pe.psum_enable_i),
                txt(pe.psum_ready_i),
                txt(pe.psum_ready_o),
                txt(pe.data_set),
                txt(pe.second_spad_words_iact),
                txt(pe.second_spad_words_wght),
            )
            last_state = cur_key
        en = txt(pe.iact_enable_i)
        if "1" not in en:
            continue
        logger.info(
            "peiact t=%s st=%s sel=%s en=%s rdy=%s data=%s | spad we=%s addr=%s d=%s",
            cocotb.utils.get_sim_time("ns"),
            txt(pe.current_state_computing),
            txt(pe.iact_select_i),
            en,
            txt(pe.iact_ready_o),
            txt(pe.iact_data_i),
            txt(sp.we_i),
            txt(sp.addr_i),
            txt(sp.data_i),
        )
        lines += 1


async def trace_all_pe_states(ptp, dut, oep, max_lines=600):
    """Per-change trace of every PE's FSM state and psum_ready_o (opt-in: TRACE_ALL_PE=t0,t1)."""
    try:
        t0, t1 = [float(v) for v in os.environ.get("TRACE_ALL_PE", "0,1e9").split(",")]
    except ValueError:
        t0, t1 = 0.0, 1e9
    pes = {}
    clusters = {}
    for cx in range(oep.Clusters_X):
        for cy in range(oep.Clusters_Y):
            try:
                base = dut.OpenEye_Parallel.gen_x[cx].gen_y[cy].OpenEye_Cluster.pe_cluster
                pes[(cx, cy)] = [
                    base.gen_X[c].gen_Y[r].pe for c in range(oep.PEs_X) for r in range(oep.PEs_Y)
                ]
                clusters[(cx, cy)] = dut.OpenEye_Parallel.gen_x[cx].gen_y[cy].OpenEye_Cluster
            except Exception as exc:
                logger.error("trace_all_pe_states: cluster (%d,%d) not reachable (%s)", cx, cy, type(exc).__name__)
                return

    def one(pe):
        try:
            st = int(pe.current_state_computing.value)
        except ValueError:
            return "x"
        try:
            rdy = str(pe.psum_ready_o.value)
        except Exception:
            rdy = "?"
        return "%x%s" % (st, rdy)

    last = {}
    lines = 0
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        now = cocotb.utils.get_sim_time("ns")
        if now < t0:
            continue
        if now > t1:
            return
        for key, lst in pes.items():
            cl = clusters[key]

            def bits(name):
                try:
                    return str(getattr(cl, name).value)
                except Exception:
                    return "?"

            cur = (
                " ".join(one(pe) for pe in lst)
                + " | pe_en_out=%s ext_en=%s rdy_in=%s dly_rdy=%s pe_rdy_out=%s top_rdy=%s"
                % (
                    bits("pe_router_psum_enable_out"),
                    bits("ext_mem_psum_enable_o"),
                    bits("pe_router_psum_ready_in"),
                    bits("delay_cluster_ready_out"),
                    bits("pe_router_psum_ready_out"),
                    bits("ready_src_top_psum"),
                )
            )
            if last.get(key) != cur:
                last[key] = cur
                logger.info("allpe t=%s c(%d,%d) %s", now, key[0], key[1], cur)
                lines += 1


async def trace_converter(ptp, dut, oep, max_lines=260):
    """Per-cycle trace of one iact converter (opt-in: TRACE_CONVERTER=cx,cy)."""
    try:
        cx, cy = [int(v) for v in os.environ.get("TRACE_CONVERTER", "0,0").split(",")]
        cv = dut.IACT_CONVERTER_X[cx].IACT_CONVERTER_Y[cy].iact_stream_constructor
        cell0 = dut.BUFFER_A[0].iact_layer_buffer
    except Exception as exc:
        logger.error("trace_converter: converter not reachable (%s)", type(exc).__name__)
        return

    def txt(sig):
        try:
            return str(sig.value)
        except Exception:
            return "?"

    def hexv(sig):
        t = txt(sig)
        if t and set(t) <= {"0", "1"}:
            return hex(int(t, 2))
        return "X" if ("x" in t.lower() or "z" in t.lower()) else t

    lines = 0
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        try:
            st = int(dut.fsm_current_state.value)
        except ValueError:
            continue
        if st < 8:
            continue
        active = (
            "1" in txt(cv.enable_store)
            or "1" in txt(cv.ram_wr_en_q)
            or "1" in txt(cv.ram_rd_en)
            or "1" in txt(cv.iact_enable_o)
            or "1" in txt(cell0.rd_en_i)
        )
        if not active:
            continue
        logger.info(
            "convtrace t=%s st=%d enc=%s | A0 rd=%s addr=%s q=%s | win=%s store=%s | "
            "wr=%s waddr=%s | rd=%s raddr=%s rdata=%s | en_o=%s data_o=%s",
            cocotb.utils.get_sim_time("ns"),
            st,
            hexv(cv.fsm_enc_current_state),
            txt(cell0.rd_en_i),
            hexv(cell0.addr_i),
            hexv(cell0.data_o),
            hexv(cv.storage_i),
            txt(cv.enable_store),
            txt(cv.ram_wr_en_q),
            hexv(cv.ram_wr_addr_q),
            txt(cv.ram_rd_en),
            hexv(cv.ram_rd_addr),
            hexv(cv.ram_data_o),
            txt(cv.iact_enable_o),
            hexv(cv.iact_data_o),
        )
        lines += 1


def dump_pe_occupancy(dut, oep, depth=32):
    """Log how many of the first `depth` words each PE has written."""
    for cx in range(oep.Clusters_X):
        for cy in range(oep.Clusters_Y):
            cells = []
            for col in range(oep.PEs_X):
                for row in range(oep.PEs_Y):
                    try:
                        pe = (
                            dut.OpenEye_Parallel.gen_x[cx]
                            .gen_y[cy]
                            .OpenEye_Cluster.pe_cluster.gen_X[col]
                            .gen_Y[row]
                            .pe
                        )
                    except Exception:
                        cells.append("c%dr%d:?" % (col, row))
                        continue
                    counts = []
                    for mem in (
                        lambda: pe.iact_data_SPad,
                        lambda: pe.weight_data_SPad,
                        lambda: pe.gen_serial_psum_spad.gen_psum_spad[0].psum_SPad,
                    ):
                        try:
                            m = mem().ram.impl.mem
                            n = 0
                            for a in range(depth):
                                try:
                                    int(m[a].value)
                                    n += 1
                                except ValueError:
                                    pass
                                except IndexError:
                                    break
                            counts.append(str(n))
                        except Exception:
                            counts.append("?")
                    cells.append("c%dr%d:%s" % (col, row, "/".join(counts)))
            logger.error("occupancy cluster(%d,%d) iact/wght/psum0: %s", cx, cy, " ".join(cells))


async def monitor_cluster_iact(ptp, dut, oep):
    """Count iact handshakes at each hop inside every OpenEye_Cluster."""
    stages = (
        ("ext", "ext_mem_iact_enable_i", "ext_mem_iact_ready_o"),
        ("glb", "glb_cluster_iact_enable", "glb_cluster_iact_ready"),
        ("pe", "pe_iact_enable", "pe_iact_ready"),
    )
    clusters = []
    for cx in range(oep.Clusters_X):
        for cy in range(oep.Clusters_Y):
            try:
                clusters.append(((cx, cy), dut.OpenEye_Parallel.gen_x[cx].gen_y[cy].OpenEye_Cluster))
            except Exception:
                pass
            for name, _, _ in stages:
                cluster_iact_counts[(cx, cy, name)] = 0

    while True:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        for key, cl in clusters:
            for name, en_sig, rdy_sig in stages:
                try:
                    en = int(getattr(cl, en_sig).value)
                    rdy = int(getattr(cl, rdy_sig).value)
                except Exception:
                    continue
                if en & rdy:
                    cluster_iact_counts[(key[0], key[1], name)] += bin(en & rdy).count("1")
                    if name == "pe":
                        try:
                            data = int(getattr(cl, "pe_iact_data").value)
                        except Exception:
                            continue
                        key_nz = (key[0], key[1], "pe_nonzero")
                        cluster_iact_counts.setdefault(key_nz, 0)
                        if data:
                            cluster_iact_counts[key_nz] += 1


async def monitor_converter_store(ptp, dut, oep):
    """Count the store-enable pulses each iact converter receives."""
    for cx in range(oep.Clusters_X):
        for cy in range(oep.Clusters_Y):
            converter_store_counts[(cx, cy)] = 0
    while True:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        try:
            val = int(dut.conv_array_reg.value)
            conv_array_seen[val] = conv_array_seen.get(val, 0) + 1
        except Exception:
            pass
        try:
            enc = int(dut.iact_converter_enc_enable.value)
            arr = int(dut.conv_array_reg.value)
            cyc = int(dut.iact_converter_cycles.value)
            mx = int(dut.iact_converter_max_cycles.value)
        except Exception:
            continue
        converter_store_counts["enc_enable_cycles"] = converter_store_counts.get("enc_enable_cycles", 0) + (
            1 if enc else 0
        )
        converter_store_counts["cycles_max"] = max(converter_store_counts.get("cycles_max", 0), cyc)
        converter_store_counts["max_cycles"] = mx
        if not enc or mx == 0 or cyc > mx - 1:
            continue
        for cx in range(oep.Clusters_X):
            for cy in range(oep.Clusters_Y):
                if (arr >> (cx + cy * oep.Clusters_X)) & 1:
                    converter_store_counts[(cx, cy)] += 1


def report_converter_store():
    """Log the per-converter store-enable counts and the conv_array_reg values."""
    if not converter_store_counts:
        return
    logger.error("iact converter store-enable pulses per cluster (reconstructed):")
    for key in sorted(k for k in converter_store_counts if isinstance(k, tuple)):
        logger.error("  cluster(col=%d,row=%d): en_store=%d", key[0], key[1], converter_store_counts[key])
    logger.error(
        "  enc_enable high for %d cycles; iact_converter_cycles reached %d, limit max_cycles=%d",
        converter_store_counts.get("enc_enable_cycles", 0),
        converter_store_counts.get("cycles_max", 0),
        converter_store_counts.get("max_cycles", 0),
    )
    if conv_array_seen:
        top = sorted(conv_array_seen.items(), key=lambda kv: -kv[1])[:8]
        logger.error(
            "  conv_array_reg values (value: cycles): %s",
            ", ".join("0x%x: %d" % (v, n) for v, n in top),
        )


async def monitor_pe_iact(ptp, dut, oep, pe_col=0):
    """Per PE: count enable, and enable & ready, on the lane it selects."""
    pes = []
    for cx in range(oep.Clusters_X):
        for cy in range(oep.Clusters_Y):
            for row in range(oep.PEs_Y):
                try:
                    pe = (
                        dut.OpenEye_Parallel.gen_x[cx]
                        .gen_y[cy]
                        .OpenEye_Cluster.pe_cluster.gen_X[pe_col]
                        .gen_Y[row]
                        .pe
                    )
                except Exception:
                    continue
                pes.append(((cx, cy, row), pe))
                pe_iact_counts[(cx, cy, row)] = {"sel": None, "en": 0, "hs": 0}

    while True:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        for key, pe in pes:
            try:
                sel = int(pe.iact_select_i.value)
                en = int(pe.iact_enable_i.value)
                rdy = int(pe.iact_ready_o.value)
            except Exception:
                continue
            rec = pe_iact_counts[key]
            rec["sel"] = sel
            if sel >= oep.NUM_GLB_IACT:
                continue
            if (en >> sel) & 1:
                rec["en"] += 1
                if (rdy >> sel) & 1:
                    rec["hs"] += 1


def report_pe_iact():
    """Log the per-PE iact lane counts gathered by monitor_pe_iact."""
    if not pe_iact_counts:
        return
    logger.error("per-PE iact on selected lane (sel=lane, en=valid cycles, hs=accepted):")
    for key in sorted(pe_iact_counts):
        r = pe_iact_counts[key]
        logger.error(
            "  cluster(%d,%d) row %d: sel=%s en=%d hs=%d",
            key[0],
            key[1],
            key[2],
            r["sel"],
            r["en"],
            r["hs"],
        )


def dump_compute_mask(dut, oep):
    """Log the PE compute mask as the array actually sees it, per cluster."""
    try:
        logger.error("compute_mask_i = %s", str(dut.OpenEye_Parallel.compute_mask_i.value))
    except Exception:
        logger.error("compute_mask_i unreadable")
    for cx in range(oep.Clusters_X):
        for cy in range(oep.Clusters_Y):
            try:
                cl = dut.OpenEye_Parallel.gen_x[cx].gen_y[cy]
                logger.error("  cluster(%d,%d) compute_cluster_i_w=%s", cx, cy, str(cl.compute_cluster_i_w.value))
            except Exception as exc:
                logger.error(
                    "  cluster(%d,%d) compute_cluster_i_w unreadable (%s)", cx, cy, type(exc).__name__
                )


def report_cluster_iact():
    """Log the per-cluster, per-hop iact handshake counts."""
    if not cluster_iact_counts:
        return
    logger.error("per-cluster iact handshakes (enable & ready, summed over lanes):")
    seen = sorted({(cx, cy) for cx, cy, _ in cluster_iact_counts})
    for cx, cy in seen:
        logger.error(
            "  cluster(%d,%d) ext=%s glb=%s pe=%s pe_nonzero_cycles=%s",
            cx,
            cy,
            cluster_iact_counts.get((cx, cy, "ext"), 0),
            cluster_iact_counts.get((cx, cy, "glb"), 0),
            cluster_iact_counts.get((cx, cy, "pe"), 0),
            cluster_iact_counts.get((cx, cy, "pe_nonzero"), 0),
        )


async def monitor_iact_handoff(ptp, dut):
    """Count iact valid and handshake cycles per bit at the OpenEye_Parallel input."""

    def read(name):
        try:
            return int(getattr(dut, name).value)
        except Exception:
            return None

    while True:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        iact_handoff_counts["cycles"] += 1
        en = read("iact_enable_i_oep_w")
        if not en:
            continue
        rdy = read("iact_ready_o_oep_w") or 0
        bit = 0
        while en >> bit:
            if (en >> bit) & 1:
                iact_handoff_counts["enable"][bit] = iact_handoff_counts["enable"].get(bit, 0) + 1
                if (rdy >> bit) & 1:
                    iact_handoff_counts["handshake"][bit] = iact_handoff_counts["handshake"].get(bit, 0) + 1
            bit += 1
        ch = read("iact_choose_i_oep_w")
        if ch is not None:
            key = (hex(ch), hex(en))
            if key in iact_handoff_counts["choose"] or len(iact_handoff_counts["choose"]) < 32:
                iact_handoff_counts["choose"][key] = iact_handoff_counts["choose"].get(key, 0) + 1


def report_iact_handoff(oep=None):
    c = iact_handoff_counts
    logger.error(
        "iact handoff over %d cycles: enable cycles per bit %s, handshakes per bit %s",
        c["cycles"],
        dict(sorted(c["enable"].items())),
        dict(sorted(c["handshake"].items())),
    )
    for (ch, en), n in sorted(c["choose"].items(), key=lambda kv: -kv[1]):
        line = "  %d valid cycles with enable=%s choose=%s" % (n, en, ch)
        if oep is not None:
            w = max(1, (oep.NUM_GLB_IACT).bit_length())
            pes = oep.PEs_X * oep.PEs_Y
            v = int(ch, 16)
            parts = []
            for cl in range(oep.Clusters_X * oep.Clusters_Y):
                sel = []
                for pe in range(pes):
                    f = (v >> ((cl * pes + pe) * w)) & ((1 << w) - 1)
                    if f != oep.NUM_GLB_IACT:
                        sel.append("c%dr%d<-g%d" % (pe % oep.PEs_X, pe // oep.PEs_X, f))
                parts.append("cl%d[%s]" % (cl, ",".join(sel) if sel else "none"))
            line += " -> " + " ".join(parts)
        logger.error(line)


async def probe_fsm_states(ptp, dut, stall_report_after=20000, oep=None):
    """Record every main-FSM state the DUT enters and report stalls."""
    previous = None
    stuck_for = 0
    reported = False
    try:
        fail_after = int(os.environ.get("OPENEYE_FAIL_ON_STALL", "0"))
    except ValueError:
        fail_after = 0
    if fail_after:
        stall_report_after = min(stall_report_after, fail_after)
    progress_key = None
    idle_for = 0
    while True:
        fsm_probe_samples[0] += 1
        try:
            state = int(dut.fsm_current_state.value)
        except ValueError:
            state = None
        if state is not None:
            fsm_states_seen.add(state)
            if state != previous:
                if len(fsm_state_trace) < 200:
                    fsm_state_trace.append((str(cocotb.utils.get_sim_time("ns")), state))
                fields = []
                for name in (
                    "fsm_psum_current_state",
                    "send_data_out",
                    "store_in_psum",
                    "trans_cycles_iact",
                    "trans_cycles_psum",
                ):
                    try:
                        fields.append("%s=%d" % (name, int(getattr(dut, name).value)))
                    except Exception:
                        fields.append("%s=?" % name)
                logger.info(
                    "FSM state -> %d at %s ns (%s)",
                    state,
                    cocotb.utils.get_sim_time("ns"),
                    ", ".join(fields),
                )
                stuck_for = 0
                reported = False
            else:
                stuck_for += 1
                if stuck_for == stall_report_after and not reported:
                    reported = True
                    counters = []
                    for name in (
                        "fsm_cycle",
                        "fsm_psum_cycle",
                        "fsm_psum_current_state",
                        "trans_cycles_iact",
                        "trans_cycles_wght",
                        "trans_cycles_psum",
                        "current_cycle",
                        "needed_cycles",
                        "single_iteration",
                    ):
                        try:
                            counters.append("%s=%d" % (name, int(getattr(dut, name).value)))
                        except Exception:
                            pass
                    logger.error(
                        "FSM stuck in state %d for %d cycles: %s", state, stuck_for, ", ".join(counters)
                    )
                    try:
                        pp = dut.psum_pipeline_inst
                        for name in ("psum_ready_i_reg", "psum_enable_i_reg", "results_ready", "finished_cycles_psum"):
                            try:
                                logger.error("  %s = %s", name, str(getattr(pp, name).value))
                            except Exception:
                                logger.error("  %s unreadable", name)
                        try:
                            logger.error("  psum_choose_i_reg = %s", str(dut.psum_choose_i_reg.value))
                        except Exception:
                            logger.error("  psum_choose_i_reg unreadable")
                        for cx in range(oep.Clusters_X):
                            for cy in range(oep.Clusters_Y):
                                try:
                                    cl = dut.OpenEye_Parallel.gen_x[cx].gen_y[cy].OpenEye_Cluster
                                    logger.error(
                                        "  cluster(%d,%d) pe_router_psum_ready_out=%s enable_in=%s",
                                        cx,
                                        cy,
                                        str(cl.pe_router_psum_ready_out.value),
                                        str(cl.pe_router_psum_enable_in.value),
                                    )
                                    states = [
                                        str(cl.pe_cluster.gen_X[x].gen_Y[y].pe.current_state_computing.value)
                                        for y in range(oep.PEs_Y)
                                        for x in range(oep.PEs_X)
                                    ]
                                    logger.error("  cluster(%d,%d) PE states by row: %s", cx, cy, states)
                                    pe = cl.pe_cluster.gen_X[0].gen_Y[0].pe
                                    logger.error(
                                        "  cluster(%d,%d) first PE psum_enable_i=%s psum_select=%s",
                                        cx,
                                        cy,
                                        str(pe.psum_enable_i.value),
                                        str(pe.psum_select.value),
                                    )
                                except Exception as exc:
                                    logger.error(
                                        "  cluster(%d,%d) psum ready unreadable (%s)",
                                        cx,
                                        cy,
                                        type(exc).__name__,
                                    )
                        for name in ("psum_enable_o", "psum_ready_o_reg", "router_mode_psum"):
                            logger.error("  %s = %s", name, str(getattr(pp, name).value))
                        for name in ("iact_ready_o_oep_w", "iact_enable_i_oep_w"):
                            logger.error("  %s = %s", name, str(getattr(dut, name).value))
                        for name in ("router_mode_iact", "router_mode_wght", "router_mode_psum"):
                            try:
                                logger.error("  DUT %s = %s", name, str(getattr(dut, name).value))
                            except Exception:
                                pass
                    except Exception as exc:
                        logger.error("  psum handshake vectors unreadable (%s)", type(exc).__name__)
                    report_iact_handoff(oep)
                    if oep is not None:
                        dump_iact_path(dut, oep)
                        dump_pe_occupancy(dut, oep)
            previous = state
        if fail_after:
            key = [state]
            for name in ("fsm_psum_current_state", "fsm_psum_cycle"):
                try:
                    key.append(int(getattr(dut, name).value))
                except Exception:
                    key.append(None)
            key = tuple(key)
            if key == progress_key:
                idle_for += 1
                if idle_for == fail_after:
                    if not reported:
                        logger.error("FSM stuck (main state, psum state, psum cycle) = %s", key)
                    raise AssertionError(
                        "No FSM progress for %d cycles (main state, psum state, psum cycle) = %s; "
                        "see the stall diagnostics above" % (fail_after, key)
                    )
            else:
                progress_key = key
                idle_for = 0
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)


async def probe_psum_stream(ptp, dut, oep):
    """Count how many psum values each router actually emits."""
    while True:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        try:
            value = int(dut.psum_enable_o.value)
        except ValueError:
            continue
        for bit in range(oep.Clusters * oep.NUM_GLB_PSUM):
            if (value >> bit) & 1:
                psum_stream_counts[bit] = psum_stream_counts.get(bit, 0) + 1


async def trace_conv_writeback(ptp, dut, max_lines=160):
    """Trace psum selection, quantization and activation writes after settling."""
    pp = dut.psum_pipeline_inst

    def value(signal):
        try:
            return int(signal.value)
        except ValueError:
            return "X"

    def words(signal, width):
        bits = str(signal.value)
        return [
            int(bits[max(0, end - width) : end], 2)
            if all(b in "01" for b in bits[max(0, end - width) : end])
            else "X"
            for end in range(len(bits), 0, -width)
        ]

    lines = 0
    while lines < max_lines:
        await FallingEdge(dut.clk_i)
        state = value(pp.fsm_psum_current_state)
        if state not in (3, 4, 6) and not (state == 0 and value(dut.fsm_current_state) == 11):
            continue
        logger.info(
            "convwrite st=%s cyc=%s select=%s addr=%s rd=%s pre=%s "
            "router=%s pen=%s pwen=%s pren=%s pdata=%s "
            "filter=%s mant=%s shift=%s offset=%s quant=%s wen=%s wdata=%s",
            state,
            value(pp.fsm_psum_cycle),
            value(pp.psum_cluster_select),
            words(pp.psum_buffer_addr, int(dut.BUFFER_WIDTH_PSUM.value)),
            words(pp.psum_buffer_data_r, len(pp.pre_quantized_value[0])),
            [value(pp.pre_quantized_value[i]) for i in range(len(pp.pre_quantized_value))],
            value(pp.router_mode_psum),
            value(pp.psum_enable_o),
            value(pp.psum_buffer_en_w),
            value(pp.psum_buffer_en_r),
            words(pp.psum_buffer_data_w, len(pp.pre_quantized_value[0])),
            value(pp.current_filter),
            value(pp.gen_quant_unit[0].u_quant_unit.quant_mant),
            value(pp.current_shift),
            value(pp.gen_quant_unit[0].u_quant_unit.quant_offset),
            words(pp.quantized_value_flat, 8),
            [value(dut.iact_buffer_en_w[i]) for i in range(len(dut.iact_buffer_en_w))],
            words(dut.iact_buffer_data_w, 64),
        )
        lines += 1


async def trace_wb_events(ptp, dut, max_lines=300):
    """Trace the interlayer write-back counters (opt-in: TRACE_WB_EVENTS)."""
    pp = dut.psum_pipeline_inst

    def value(signal):
        try:
            return int(signal.value)
        except ValueError:
            return "X"

    lines = 0
    last = None
    while lines < max_lines:
        await FallingEdge(dut.clk_i)
        if value(dut.fsm_current_state) != 11:
            continue
        en = [value(dut.iact_buffer_en_w[i]) for i in range(len(dut.iact_buffer_en_w))]
        key = (
            value(pp.fsm_psum_current_state),
            value(dut.iact_to_psum_x_pos_counter),
            value(dut.iact_to_psum_storage_counter),
            value(dut.iact_to_psum_trans_counter),
            tuple(en),
        )
        if key == last:
            continue
        last = key
        try:
            addr0 = hex(int(dut.iact_buffer_addr_reg[0].value))
        except Exception:
            addr0 = "?"
        logger.info(
            "wbtrace addr0=%s t=%s psum_st=%s psum_cyc=%s fsm_cyc=%s xpos=%s trans=%s stor=%s shifting=%s en_w=%s",
            addr0,
            cocotb.utils.get_sim_time("ns"),
            value(pp.fsm_psum_current_state),
            value(pp.fsm_psum_cycle),
            value(dut.fsm_cycle),
            value(dut.iact_to_psum_x_pos_counter),
            value(dut.iact_to_psum_trans_counter),
            value(dut.iact_to_psum_storage_counter),
            value(dut.iact_to_psum_start_shifting),
            en,
        )
        lines += 1


async def trace_ram_writes(ptp, dut, max_lines=200):
    """Log every clock in which any iact RAM write enable is set (opt-in: TRACE_RAM_WRITES)."""

    def value(sig):
        try:
            return int(sig.value)
        except Exception:
            return "?"

    lines = 0
    while lines < max_lines:
        await FallingEdge(dut.clk_i)
        en = [value(dut.iact_buffer_en_w[i]) for i in range(len(dut.iact_buffer_en_w))]
        if 1 not in en:
            continue
        try:
            wdata = hex(int(str(dut.iact_buffer_data_w.value)[-64:], 2))
        except Exception:
            wdata = "?"
        logger.info(
            "ramwrite t=%s fsm=%s last=%s addr0=%s choose=%s en=%s wdata_cell0=%s",
            cocotb.utils.get_sim_time("ns"),
            value(dut.fsm_current_state),
            value(dut.fsm_last_state),
            value(dut.iact_buffer_addr_reg[0]),
            value(dut.choose_iact_buffer),
            en,
            wdata,
        )
        lines += 1


async def trace_pe_spads(ptp, dut, oep):
    """Print operand SPAD contents of cluster (0,0) column 0 whenever they change."""
    parts = [float(v) for v in os.environ.get("TRACE_PE_SPADS", "0,1e9").split(",")]
    t0, t1 = parts[0], parts[1]
    col = int(parts[2]) if len(parts) > 2 else 0
    pes = []
    try:
        for row in range(oep.PEs_Y):
            pes.append(
                dut.OpenEye_Parallel.gen_x[0].gen_y[0].OpenEye_Cluster.pe_cluster.gen_X[col].gen_Y[row].pe
            )
    except Exception as exc:
        logger.error("trace_pe_spads: PE not reachable (%s)", type(exc).__name__)
        return

    def payloads(mem, width, count):
        out = []
        for addr in range(count):
            try:
                w = int(mem[addr].value)
            except ValueError:
                out.append(None)
                continue
            except IndexError:
                break
            v = w & 0xFF
            out.append(v - 256 if v & 0x80 else v)
        return out

    last = {}
    while True:
        await Timer(100, unit="ns")
        now = cocotb.utils.get_sim_time("ns")
        if now < t0:
            continue
        if now > t1:
            return
        for row, pe in enumerate(pes):
            try:
                iv = payloads(pe.iact_data_SPad.ram.impl.mem, 8, 24)
                wv = payloads(pe.weight_data_SPad.ram.impl.mem, 8, 28)
            except Exception:
                continue
            try:
                wa = []
                wmem = pe.gen_wght_addr_spad.weight_addr_SPad.ram.impl.mem
                for a in range(20):
                    try:
                        wa.append(int(wmem[a].value))
                    except ValueError:
                        wa.append(None)
            except Exception:
                wa = None
            try:
                ia = []
                for a in range(8):
                    try:
                        ia.append(int(pe.gen_iact_addr_spad.iact_addr_SPad.ram.impl.mem[a].value))
                    except ValueError:
                        ia.append(None)
            except Exception:
                ia = None
            key = (tuple(iv), tuple(wv), tuple(wa or ()), tuple(ia or ()))
            if last.get(row) != key:
                last[row] = key
                logger.info("spads t=%s row=%d iact=%s wght=%s waddr_spad=%s iaddr_spad=%s", now, row, iv, wv, wa, ia)


async def trace_pe_wght_addrs(ptp, dut, oep):
    """Per compute pass, log weight-data SPAD addresses one PE reads."""
    parts = [float(v) for v in os.environ.get("TRACE_PE_WADDR", "0,0,0,1").split(",")]
    cx, cy, col, row = (int(v) for v in parts[:4])
    t0, t1 = (parts[4], parts[5]) if len(parts) >= 6 else (0.0, 1e12)
    try:
        pe = (
            dut.OpenEye_Parallel.gen_x[cx].gen_y[cy].OpenEye_Cluster.pe_cluster.gen_X[col].gen_Y[row].pe
        )
    except Exception as exc:
        logger.error("trace_pe_wght_addrs: PE not reachable (%s)", type(exc).__name__)
        return

    def iact_payloads():
        out = []
        try:
            mem = pe.iact_data_SPad.ram.impl.mem
            for a in range(8):
                try:
                    out.append(int(mem[a].value) & 0xFF)
                except ValueError:
                    out.append(None)
        except Exception:
            pass
        return out

    in_calc = False
    addrs = []
    passno = 0
    start = 0
    snap = None
    while True:
        await FallingEdge(dut.clk_i)
        now = cocotb.utils.get_sim_time("ns")
        if now < t0:
            continue
        if now > t1:
            return
        try:
            st = int(pe.current_state_computing.value)
        except ValueError:
            continue
        if st == 6:
            if not in_calc:
                in_calc = True
                addrs = []
                start = now
                snap = iact_payloads()
            try:
                if int(pe.wght_data_SPad_en_r.value):
                    addrs.append(int(pe.wght_data_SPad_addr.value))
            except (ValueError, AttributeError):
                pass
        elif in_calc:
            in_calc = False
            logger.info(
                "waddr pass=%d t=%s iact=%s waddrs(min,max,n)=%s uniq=%s",
                passno,
                start,
                snap,
                (min(addrs), max(addrs), len(addrs)) if addrs else None,
                sorted(set(addrs))[:40],
            )
            passno += 1


async def trace_pe_wght_writes(ptp, dut, oep):
    """Log weight/iact SPAD writes and compute pulses of one PE."""
    parts = [float(v) for v in os.environ.get("TRACE_PE_WGHT", "0,0,0,1").split(",")]
    cx, cy, col, row = (int(v) for v in parts[:4])
    t0, t1 = (parts[4], parts[5]) if len(parts) >= 6 else (0.0, 1e12)
    try:
        pe = (
            dut.OpenEye_Parallel.gen_x[cx].gen_y[cy].OpenEye_Cluster.pe_cluster.gen_X[col].gen_Y[row].pe
        )
        ws = pe.weight_data_SPad
        isp = pe.iact_data_SPad
    except Exception as exc:
        logger.error("trace_pe_wght_writes: PE not reachable (%s)", type(exc).__name__)
        return

    def val(sig):
        try:
            return int(sig.value)
        except ValueError:
            return None

    try:
        wa = getattr(pe, "gen_wght_addr_spad").weight_addr_SPad
    except Exception as exc:
        wa = None
        logger.info("pw: weight addr SPad not reachable (%s)", type(exc).__name__)
    lines = 0
    while lines < 4000:
        await FallingEdge(dut.clk_i)
        now = cocotb.utils.get_sim_time("ns")
        if now < t0:
            continue
        if now > t1:
            return
        if wa is not None and val(wa.we_i) == 1:
            logger.info("pw t=%s WA addr=%s data=%s", now, val(wa.addr_i), val(wa.data_i))
            lines += 1
        if val(pe.wght_addr_SPad_en_r) == 1 and val(pe.current_state_computing) in (1, 2, 3, 4, 5):
            logger.info(
                "pw t=%s RA st=%s addr=%s data_r=%s",
                now,
                val(pe.current_state_computing),
                val(pe.wght_addr_SPad_addr),
                val(pe.wght_addr_SPad_data_r),
            )
            lines += 1
        if val(pe.compute_i) == 1:
            logger.info("pw t=%s compute_i state=%s", now, val(pe.current_state_computing))
            lines += 1
        if val(ws.we_i) == 1:
            d = val(ws.data_i)
            logger.info("pw t=%s W addr=%s pay0=%s", now, val(ws.addr_i), None if d is None else (d & 0xFF))
            lines += 1
        if val(isp.we_i) == 1:
            d = val(isp.data_i)
            logger.info(
                "pw t=%s I addr=%s pay=%s oh=%s",
                now,
                val(isp.addr_i),
                None if d is None else (d & 0xFF),
                None if d is None else (d >> 8),
            )
            lines += 1


async def trace_pe_pass_counts(ptp, dut, oep, max_lines=200000):
    """Count how many times each PE completes a compute pass (opt-in: TRACE_PE_PASSES=t0,t1)."""
    try:
        t0, t1 = [float(v) for v in os.environ.get("TRACE_PE_PASSES", "0,1e9").split(",")]
    except ValueError:
        t0, t1 = 0.0, 1e9
    pes = {}
    for cx in range(oep.Clusters_X):
        for cy in range(oep.Clusters_Y):
            try:
                base = dut.OpenEye_Parallel.gen_x[cx].gen_y[cy].OpenEye_Cluster.pe_cluster
                for c in range(oep.PEs_X):
                    for r in range(oep.PEs_Y):
                        pes[(cx, cy, c, r)] = base.gen_X[c].gen_Y[r].pe
            except Exception as exc:
                logger.error("trace_pe_pass_counts: cluster (%d,%d) not reachable (%s)", cx, cy, type(exc).__name__)
                return

    def state(pe):
        try:
            return int(pe.current_state_computing.value)
        except ValueError:
            return None

    counts = {k: 0 for k in pes}
    last = {k: None for k in pes}
    lines = 0
    while lines < max_lines:
        await FallingEdge(dut.clk_i)
        now = cocotb.utils.get_sim_time("ns")
        if now < t0:
            continue
        if now > t1:
            break
        for key, pe in pes.items():
            st = state(pe)
            if st == 8 and last[key] != 8:
                counts[key] += 1
            last[key] = st
        lines += 1
    for key in sorted(counts):
        cx, cy, c, r = key
        logger.info("passcount c(%d,%d) col=%d row=%d passes=%d", cx, cy, c, r, counts[key])


async def trace_pooling(ptp, dut, max_lines=400):
    """Trace the max-pooling FSM (opt-in: TRACE_POOLING=1 or TRACE_POOLING=t0,t1)."""
    try:
        t0, t1 = [float(v) for v in os.environ.get("TRACE_POOLING", "0,1e12").split(",")]
    except ValueError:
        t0, t1 = 0.0, 1e12

    def value(sig):
        try:
            return int(sig.value)
        except Exception:
            return "?"

    def hexv(sig):
        try:
            t = str(sig.value)
            return hex(int(t, 2)) if set(t) <= {"0", "1"} else t
        except Exception:
            return "?"

    def bytes_w(sig):
        try:
            t = str(sig.value)
            if not set(t) <= {"0", "1"}:
                return "X..."
            v = int(t, 2)
            return " ".join("%02x" % ((v >> (8 * i)) & 0xFF) for i in range(len(t) // 8))
        except Exception:
            return "?"

    def arr(name, n):
        out = []
        for i in range(n):
            try:
                out.append(value(getattr(dut, name)[i]))
            except Exception:
                out.append("?")
        return out

    lines = 0
    in_pool = False
    while lines < max_lines:
        await FallingEdge(dut.clk_i)
        now = cocotb.utils.get_sim_time("ns")
        if now < t0:
            continue
        if now > t1:
            return
        st = value(dut.fsm_current_state)
        if st not in (12, 13, 14):
            in_pool = False
            continue
        if not in_pool:
            in_pool = True
            logger.info("poolstart t=%s", cocotb.utils.get_sim_time("ns"))
            for addr in range(4):
                logger.info(
                    "poolram addr=%d %s",
                    addr,
                    " | ".join(
                        ("--------" if w is None else " ".join("%02x" % ((w >> (8 * i)) & 0xFF) for i in range(8)))
                        for w in (_ram_word(dut.BUFFER_A[c].iact_layer_buffer.impl.mem[addr]) for c in range(4))
                    ),
                )
        rb = dut.ring_buffer_pipelined_inst
        logger.info(
            "pooltrace t=%s st=%s cyc=%s cnv=%s fin=%s sel=%s sel2=%s addr0=%s rd=%s "
            "s1=%s s2=%s old=%s new=%s en_w=%s wr=%s rdp=%s rdy=%s spts=%s lim=%s wbus=[%s]",
            cocotb.utils.get_sim_time("ns"),
            st,
            value(dut.fsm_cycle),
            value(dut.iact_converter_cycles),
            value(dut.finished_cycles_iact),
            value(dut.select_ram_counter),
            value(dut.select_ram_counter2),
            hexv(dut.iact_buffer_addr_reg[0]),
            hexv(dut.iact_buffer_data_r),
            arr("pooling_stage_1", 8),
            arr("pooling_stage_2", 4),
            arr("pooling_buffer_old", 4),
            arr("pooling_buffer_new", 4),
            [value(dut.iact_buffer_en_w[i]) for i in range(len(dut.iact_buffer_en_w))],
            value(rb.wr_ptr),
            value(rb.rd_ptr),
            value(dut.pooling_buffer_enable),
            value(dut.set_pointer_start),
            value(rb.limit_i),
            bytes_w(dut.iact_buffer_data_w),
        )
        lines += 1


async def trace_psum_capture(ptp, dut, oep, max_lines=400):
    """Per-cycle trace of the psum feed and capture (opt-in: TRACE_PSUM_CAPTURE)."""
    pp = dut.psum_pipeline_inst
    try:
        aw = int(dut.BUFFER_WIDTH_PSUM.value)
    except Exception:
        aw = 14

    def field(sig, lo, width, signed=None):
        txt = str(sig.value)
        bits = txt[len(txt) - lo - width : len(txt) - lo]
        if any(c not in "01" for c in bits):
            return "X"
        v = int(bits, 2)
        return _signed(v & ((1 << signed) - 1), signed) if signed else v

    lines = 0
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        try:
            state = int(pp.fsm_psum_current_state.value)
        except ValueError:
            continue
        if state not in (2, 3):
            continue
        logger.info(
            "psumtrace t=%s st=%d rr=%s rdy_o=%s rdy_i=%s cyc=%s addr=%s rd=%s data_i=%s en_i=%s en_o=%s wen=%s",
            cocotb.utils.get_sim_time("ns"),
            state,
            str(pp.results_ready.value),
            str(pp.psum_ready_o_reg.value),
            str(pp.psum_ready_i_reg.value),
            field(pp.fsm_psum_cycle, 0, 8),
            field(pp.psum_buffer_addr, 0, aw),
            field(pp.psum_buffer_data_r, 0, 32, 20),
            field(pp.psum_data_i_reg, 0, 32, 20),
            field(pp.psum_enable_i_reg, 0, 1),
            field(pp.psum_enable_o, 0, 1),
            field(pp.psum_buffer_en_w, 0, 1),
        )
        lines += 1


async def trace_pe_psum(ptp, dut, oep, max_lines=500):
    """Per-cycle psum SPAD port trace of one PE (opt-in: TRACE_PE_PSUM)."""
    pe = (
        dut.OpenEye_Parallel.gen_x[0]
        .gen_y[0]
        .OpenEye_Cluster.pe_cluster.gen_X[0]
        .gen_Y[oep.PEs_Y - 1]
        .pe
    )
    spads = [pe.gen_serial_psum_spad.gen_psum_spad[l].psum_SPad for l in range(oep.PARALLEL_MACS)]

    def val(sig, signed_bits=None):
        try:
            v = int(sig.value)
        except ValueError:
            return "X"
        return _signed(v & ((1 << signed_bits) - 1), signed_bits) if signed_bits else v

    lines = 0
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        we = [val(sp.we_i) for sp in spads]
        pen = val(pe.psum_enable_i)
        if pen != 1 and not any(w == 1 for w in we):
            continue
        lanes = [
            "L%d we=%s aw=%s d=%s ar=%s" % (l, we[l], val(sp.addr_w_i), val(sp.data_i, 20), val(sp.addr_r_i))
            for l, sp in enumerate(spads)
        ]
        logger.info(
            "petrace t=%s st=%s pen=%s pin=%s | %s",
            cocotb.utils.get_sim_time("ns"),
            val(pe.current_state_computing),
            pen,
            val(pe.psum_data_i, 20),
            " | ".join(lanes),
        )
        lines += 1


async def trace_bias_load(ptp, dut, oep, max_lines=120):
    """Trace psum-buffer writes while the main FSM is in GET_BIAS (state 5)."""
    pp = dut.psum_pipeline_inst
    ng = oep.NUM_GLB_PSUM
    cr = oep.Clusters_Y
    try:
        aw = int(dut.BUFFER_WIDTH_PSUM.value)
    except Exception:
        aw = 14
    pairs = (ng + 1) // 2

    def field(sig, lo, width, signed=None):
        txt = str(sig.value)
        bits = txt[len(txt) - lo - width : len(txt) - lo]
        if any(c not in "01" for c in bits):
            return "X"
        v = int(bits, 2)
        return _signed(v & ((1 << signed) - 1), signed) if signed else v

    lines = 0
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        try:
            st = int(dut.fsm_current_state.value)
        except ValueError:
            continue
        if st != 5:
            continue
        logger.info(
            "biastrace t=%s dma_in=%s en_w=%s addr[x0,x1]=%s,%s data_w[x0,x1]=%s,%s",
            cocotb.utils.get_sim_time("ns"),
            field(pp.data_dma_i_reg, 0, 32, 20),
            field(pp.psum_buffer_en_w, 0, oep.Clusters_X * cr * pairs),
            field(pp.psum_buffer_addr, 0, aw),
            field(pp.psum_buffer_addr, cr * pairs * aw, aw),
            field(pp.psum_buffer_data_w, 0, 32, 20),
            field(pp.psum_buffer_data_w, 32 * cr * ng, 32, 20),
        )
        lines += 1


async def trace_converter_gate(ptp, dut, oep, col=0, row=0, max_lines=80):
    """Trace the per-cluster acceptance gate inside one iact converter."""
    try:
        inst = dut.IACT_CONVERTER_X[col].IACT_CONVERTER_Y[row].iact_stream_constructor
    except Exception as exc:
        logger.error("converter gate: instance unreachable (%s)", type(exc).__name__)
        return
    tag = "c%dr%d" % (col, row)
    names = (
        "fsm_current_state",
        "enable_write_to_storage",
        "x_pos_in_w_cycle",
        "x_range_lower_bound",
        "x_start",
        "iact_values_per_cluster_transmit",
        "x_pos_inc",
        "fsm_row_offset",
        "ram_wr_en",
        "fsm_cycle",
        "needed_iact_buffer_words_i",
        "fully_connected_i",
    )
    lines, prev = 0, None
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        vals = []
        for n in names:
            try:
                vals.append(int(getattr(inst, n).value))
            except Exception:
                vals.append(-1)
        if vals == prev:
            continue
        prev = vals
        logger.error("convgate[%s] %s", tag, " ".join("%s=%d" % (n, v) for n, v in zip(names, vals)))
        lines += 1


async def trace_convert_window(ptp, dut, oep, max_lines=40):
    """Trace the CONVERT_IACT sliding window: current_x/current_y and the gate."""
    names = (
        "fsm_cycle",
        "current_x",
        "current_y",
        "iact_size_x",
        "iact_size_y",
        "x_bound",
        "relative_pos",
        "current_pos_in_iact_glb",
        "iact_channel_sending_cycle1",
        "iact_channel_sending_cycle2",
        "iact_channels_counter",
    )
    lines = 0
    prev = None
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        try:
            if int(dut.fsm_current_state.value) != 8:
                continue
        except ValueError:
            continue
        vals = []
        for n in names:
            try:
                v = int(getattr(dut, n).value)
                if n in ("current_x", "current_y") and v > (1 << 11):
                    v -= 1 << 12
                vals.append(v)
            except Exception:
                vals.append(-1)
        if vals == prev:
            continue
        prev = vals
        logger.error("convwin %s", " ".join("%s=%d" % (n, v) for n, v in zip(names, vals)))
        lines += 1


async def dump_convert_iact_limits(ptp, dut, oep):
    """Log the counters that bound CONVERT_IACT once the state exits."""
    names = (
        "iact_glb_writing_cycles",
        "iact_channel_max_cycles",
        "iact_size_c",
        "iact_converter_max_cycles",
        "channel_div_trans",
        "iact_x_add_up",
        "iact_size_x",
        "iact_size_y",
        "iact_x_per_cluster",
        "iact_values_per_cluster_transmit",
        "needed_iact_buffer_words",
        "iact_words_per_compute",
        "fully_connected_layer",
    )
    seen = False
    last_cycle = 0
    while True:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        try:
            state = int(dut.fsm_current_state.value)
        except ValueError:
            continue
        if state == 8:
            seen = True
            try:
                last_cycle = int(dut.fsm_cycle.value)
            except Exception:
                pass
            continue
        if seen and state != 8:
            vals = []
            for n in names:
                try:
                    vals.append("%s=%d" % (n, int(getattr(dut, n).value)))
                except Exception:
                    vals.append("%s=?" % n)
            logger.error("CONVERT_IACT ended at fsm_cycle=%d; %s", last_cycle, " ".join(vals))
            return


async def trace_iact_lanes(ptp, dut, oep, cluster=0, max_words=40, give_up_after=1200):
    """Record the activation word each iact GLB lane delivers, per cluster."""
    lanes = {}
    cycles = 0
    try:
        width = int(dut.TRANS_BITWIDTH_IACT.value)
    except Exception:
        width = oep.IACT_WOH_Bitwidth
    pay_bits = oep.IACT_Bitwidth
    while True:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        cycles += 1
        if cycles >= give_up_after:
            break
        try:
            en = int(dut.iact_enable_i_oep_w.value)
            rdy = int(dut.iact_ready_o_oep_w.value)
            data = int(dut.iact_data_i_oep_w.value)
        except Exception:
            continue
        hs = en & rdy
        if not hs:
            continue
        for g in range(oep.NUM_GLB_IACT):
            bit = cluster * oep.NUM_GLB_IACT + g
            if not ((hs >> bit) & 1):
                continue
            word = (data >> (bit * width)) & ((1 << width) - 1)
            val = _signed(word & ((1 << pay_bits) - 1), pay_bits)
            if val == 0:
                continue
            seq = lanes.setdefault(g, [])
            if len(seq) < max_words:
                seq.append(val)
        if all(len(v) >= max_words for v in lanes.values()) and len(lanes) == oep.NUM_GLB_IACT:
            break
    if not lanes:
        logger.error("iact lane trace: no accepted transfers seen in %d cycles", cycles)
    for g in sorted(lanes):
        logger.error("iact lane g=%d into cluster %d (%d words): %s", g, cluster, len(lanes[g]), lanes[g])


async def trace_psum_capture_slices(ptp, dut, oep, max_lines=40):
    """Log psum_data_o_w split per cluster on every capture cycle."""
    tp = oep.DATA_PSUM_BITWIDTH
    try:
        width = int(dut.TRANS_BITWIDTH_PSUM.value)
    except Exception:
        width = tp
    lines = 0
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        try:
            enable = int(dut.psum_enable_o.value)
            if not enable:
                continue
            en = int(dut.psum_buffer_en_w.value)
            data = int(dut.psum_data_o_w.value)
            state = int(dut.fsm_psum_current_state.value)
        except Exception:
            continue
        parts = []
        for cr in range(oep.Clusters_Y):
            for cc in range(oep.Clusters_X):
                base = cc * oep.NUM_GLB_PSUM + cr * oep.Clusters_X * oep.NUM_GLB_PSUM
                val = _signed((data >> (base * width)) & ((1 << tp) - 1), tp)
                parts.append("c(%d,%d)=%d" % (cc, cr, val))
        logger.error("capture psum_state=%d en_w=0x%x psum_enable_o=0x%x %s", state, en, enable, " ".join(parts))
        lines += 1


async def trace_pe_calc_loop(ptp, dut, oep, cl_x=0, cl_y=0, pe_row=0, pe_col=0, max_lines=120):
    """Trace one PE's sparse CALCULATING loop."""
    try:
        fsm = (
            dut.OpenEye_Parallel.gen_x[cl_x]
            .gen_y[cl_y]
            .OpenEye_Cluster.pe_cluster.gen_X[pe_col]
            .gen_Y[pe_row]
            .pe.gen_sparse_fsm
        )
    except Exception as exc:
        logger.error("trace_pe_calc_loop: PE unreachable (%s)", type(exc).__name__)
        return
    names = (
        "current_state_computing",
        "iact_addr_current",
        "iact_addr_count",
        "wght_data_vec",
        "wght_data_end",
        "wght_data_start",
        "wght_data_SPad_addr",
        "values_valid",
        "computing",
    )
    lines = 0
    prev = None
    while lines < max_lines:
        await Timer(ptp.clk_cycle, unit=ptp.clk_cycle_unit)
        vals = []
        for n in names:
            try:
                vals.append(int(getattr(fsm, n).value))
            except Exception:
                vals.append(-1)
        if vals == prev:
            continue
        prev = vals
        if vals[0] == 0 and vals[8] == 0:
            continue
        logger.error("calc %s", " ".join("%s=%d" % (n, v) for n, v in zip(names, vals)))
        lines += 1


def dump_pe_iact_config(dut, oep, pe_col=0):
    """Print each PE's iact loop bounds and how many activations it holds."""
    logger.error("PE iact config and SPAD payload counts:")
    for cl_y in range(oep.Clusters_Y):
        for cl_x in range(oep.Clusters_X):
            for pe_row in range(oep.PEs_Y):
                try:
                    pe = (
                        dut.OpenEye_Parallel.gen_x[cl_x]
                        .gen_y[cl_y]
                        .OpenEye_Cluster.pe_cluster.gen_X[pe_col]
                        .gen_Y[pe_row]
                        .pe
                    )
                except Exception as exc:
                    logger.error(
                        "  cluster(%d,%d) row %d unreachable (%s)", cl_x, cl_y, pe_row, type(exc).__name__
                    )
                    continue
                fields = []
                for name in ("iact_addr_max_reg", "channel_reg_C0", "filters_reg_M0"):
                    try:
                        fields.append("%s=%d" % (name, int(getattr(pe, name).value)))
                    except Exception:
                        fields.append("%s=?" % name)
                nz = 0
                try:
                    mem = pe.iact_data_SPad.ram.impl.mem
                    pay_bits = int(dut.DATA_IACT_BITWIDTH.value)
                    for addr in range(len(mem)):
                        try:
                            word = int(mem[addr].value)
                        except ValueError:
                            continue
                        except IndexError:
                            break
                        if word & ((1 << pay_bits) - 1):
                            nz += 1
                except Exception as exc:
                    fields.append("spad=?(%s)" % type(exc).__name__)
                addrs = []
                try:
                    amem = pe.gen_iact_addr_spad.iact_addr_SPad.ram.impl.mem
                    for addr in range(8):
                        try:
                            addrs.append(int(amem[addr].value))
                        except ValueError:
                            addrs.append(None)
                        except IndexError:
                            break
                except Exception as exc:
                    addrs = ["?(%s)" % type(exc).__name__]
                vals = []
                try:
                    mem = pe.iact_data_SPad.ram.impl.mem
                    pay_bits = int(dut.DATA_IACT_BITWIDTH.value)
                    for addr in range(len(mem)):
                        try:
                            word = int(mem[addr].value)
                        except ValueError:
                            vals.append(None)
                            continue
                        except IndexError:
                            break
                        vals.append(_signed(word & ((1 << pay_bits) - 1), pay_bits))
                except Exception:
                    pass
                logger.error(
                    "  cluster(%d,%d) row %d: %s nonzero_payloads=%d iact_addr_spad=%s payloads=%s",
                    cl_x,
                    cl_y,
                    pe_row,
                    " ".join(fields),
                    nz,
                    addrs,
                    vals,
                )


def dump_pe_psum_values(dut, oep, pe_col=0, max_addr=8):
    """Print each PE's psum SPAD values."""
    logger.error("PE psum SPAD values (const operands: value == products accumulated):")
    for cl_y in range(oep.Clusters_Y):
        for cl_x in range(oep.Clusters_X):
            for pe_row in range(oep.PEs_Y):
                try:
                    pe = (
                        dut.OpenEye_Parallel.gen_x[cl_x]
                        .gen_y[cl_y]
                        .OpenEye_Cluster.pe_cluster.gen_X[pe_col]
                        .gen_Y[pe_row]
                        .pe
                    )
                    mem = pe.gen_serial_psum_spad.gen_psum_spad[0].psum_SPad.ram.impl.mem
                except Exception as exc:
                    logger.error(
                        "  cluster(%d,%d) row %d unreachable (%s)", cl_x, cl_y, pe_row, type(exc).__name__
                    )
                    continue
                vals = []
                for addr in range(max_addr):
                    try:
                        vals.append(_signed(int(mem[addr].value), oep.DATA_PSUM_BITWIDTH))
                    except ValueError:
                        vals.append(None)
                    except IndexError:
                        break
                logger.error("  cluster(%d,%d) row %d: %s", cl_x, cl_y, pe_row, vals)


def dump_pe_psum_spads(dut, oep, pe_col=0, max_addr=20):
    """Print the operand and psum SPADs of PEs inside the FPGA design."""
    for cl_x in range(oep.Clusters_X):
        for cl_y in range(oep.Clusters_Y):
            for pe_row in range(oep.PEs_Y):
                try:
                    pe = (
                        dut.OpenEye_Parallel.gen_x[cl_x]
                        .gen_y[cl_y]
                        .OpenEye_Cluster.pe_cluster.gen_X[pe_col]
                        .gen_Y[pe_row]
                        .pe
                    )
                except Exception as exc:
                    logger.info("PE [%d][%d][row %d] not reachable (%s)", cl_x, cl_y, pe_row, type(exc).__name__)
                    return
                occ = []
                for label, path in (("iact", "iact_data_SPad"), ("wght", "weight_data_SPad")):
                    try:
                        m = getattr(pe, path).ram.impl.mem
                        written = 0
                        for addr in range(64):
                            try:
                                int(m[addr].value)
                                written += 1
                            except ValueError:
                                pass
                            except IndexError:
                                break
                        occ.append("%s=%d" % (label, written))
                    except Exception as exc:
                        occ.append("%s=?(%s)" % (label, type(exc).__name__))
                logger.info(
                    "PE[x=%d][y=%d][col=%d][row=%d] written operand words (of first 64): %s",
                    cl_x,
                    cl_y,
                    pe_col,
                    pe_row,
                    " ".join(occ),
                )
                if os.environ.get("DUMP_WGHT_WORDS") and cl_y == 0 and pe_row == oep.PEs_Y - 1:
                    for path in ("weight_data_SPad", "gen_wght_addr_spad.weight_addr_SPad"):
                        try:
                            m = pe
                            for part in path.split("."):
                                m = getattr(m, part)
                            m = m.ram.impl.mem
                        except Exception as exc:
                            logger.info("PE[x=%d] %s not reachable (%s)", cl_x, path, type(exc).__name__)
                            continue
                        dec = []
                        for addr in range(28):
                            try:
                                w = int(m[addr].value)
                            except ValueError:
                                dec.append("X")
                                continue
                            except IndexError:
                                break
                            if path == "weight_data_SPad":
                                lanes = []
                                for lane in range(oep.PARALLEL_MACS):
                                    f = (w >> (12 * lane)) & 0xFFF
                                    pay = f & 0xFF
                                    pay = pay - 256 if pay & 0x80 else pay
                                    lanes.append("%d:%d" % (f >> 8, pay))
                                dec.append("/".join(lanes))
                            else:
                                dec.append(str(w))
                        logger.info("PE[x=%d][row=%d] %s = %s", cl_x, pe_row, path, " ".join(dec))
                for lane in range(oep.PARALLEL_MACS):
                    try:
                        mem = pe.gen_serial_psum_spad.gen_psum_spad[lane].psum_SPad.ram.impl.mem
                    except Exception as exc:
                        logger.info("PE [%d] lane %d SPAD not reachable (%s)", cl_x, lane, type(exc).__name__)
                        continue
                    words = []
                    for addr in range(max_addr):
                        try:
                            v = int(mem[addr].value)
                            words.append(v - (1 << 20) if v >> 19 else v)
                        except ValueError:
                            words.append("X")
                        except IndexError:
                            break
                    if any(w != "X" for w in words):
                        logger.info(
                            "PE[x=%d][y=%d][col=%d][row=%d] psum_SPad lane %d = %s",
                            cl_x,
                            cl_y,
                            pe_col,
                            pe_row,
                            lane,
                            words,
                        )