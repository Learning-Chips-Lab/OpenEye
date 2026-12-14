# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

"""IACT/PSUM buffer RAM layout packing, preloading, verification, and occupancy dumps."""

import logging
import math
import os

import numpy as np

logger = logging.getLogger("cocotb")

# Shared diagnostic state populated by probe_fsm_states in rtl_debug_monitors
fsm_states_seen = set()
fsm_probe_samples = [0]
fsm_state_trace = []


def _ram_word(mem_entry):
    """Read a whole RAM word as an int, or None if it holds X/Z."""
    try:
        return int(mem_entry.value)
    except ValueError:
        return None


def _signed(value, bits):
    """Reinterpret an unsigned field of the given width as two's complement."""
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def _written_words(mem, depth):
    """Count words among the first `depth` addresses that are not X."""
    n = 0
    for a in range(depth):
        try:
            int(mem[a].value)
            n += 1
        except ValueError:
            pass
        except IndexError:
            break
    return n


def _to_ram_format(datapoints, params, layer_params):
    """Pack flat activation bytes into IACT buffer RAM words."""
    if datapoints is None:
        return None

    iact_bw = int(params.IACT_Bitwidth)
    word_bw = int(params.IACT_RAM_CELLS_WORD_BITWIDTH)
    iacts_per_word = max(1, word_bw // iact_bw)
    arr = np.asarray(datapoints, dtype=np.int64).ravel()
    if arr.size == 0:
        return []

    elem_mask = (1 << iact_bw) - 1
    byte_vals = (arr & elem_mask).astype(np.uint64)
    rem = byte_vals.size % iacts_per_word
    if rem:
        byte_vals = np.pad(byte_vals, (0, iacts_per_word - rem), constant_values=0)

    grouped = byte_vals.reshape(-1, iacts_per_word)
    shifts = np.arange(iacts_per_word, dtype=np.uint64) * np.uint64(iact_bw)
    packed = np.bitwise_or.reduce(grouped << shifts, axis=1)
    return [int(w) for w in packed.tolist()]


def _iact_buffer_words(oep, layer_params, iact_ref):
    """Interleave filter pairs in (Y, X, pair_slot) order for IACT buffer comparison."""
    out_shape = getattr(layer_params, "output_shape", None)
    if out_shape is not None and len(out_shape) >= 4 and int(out_shape[3]) > 0:
        num_blocks = int(out_shape[3])
    elif isinstance(iact_ref, dict):
        num_blocks = len(iact_ref)
    else:
        num_blocks = int(getattr(layer_params, "filters", 0) or np.asarray(iact_ref).shape[0])

    if isinstance(iact_ref, dict):
        arr = np.asarray([iact_ref[i] for i in range(num_blocks)], dtype=np.int64)
    else:
        arr = np.asarray(iact_ref, dtype=np.int64)[:num_blocks]

    if arr.ndim < 3 or arr.size == 0:
        return arr.ravel()

    if arr.shape[0] % 2 != 0:
        arr = np.pad(arr, ((0, 1), (0, 0), (0, 0)), constant_values=0)

    paired = arr.reshape(arr.shape[0] // 2, 2, arr.shape[1], arr.shape[2])
    return paired.transpose(0, 3, 2, 1).ravel()


def iact_cells_per_group(oep):
    """Number of RAM cells one full buffer write cycle spans."""
    return math.ceil((oep.IACT_RAM_CELLS * oep.IACT_RAM_CELLS_WORD_BITWIDTH) / oep.DMA_BITWIDTH)


def _write_ram_words_to_branch(dut, ram_words, oep, branch_idx=0):
    """Write a flat sequence of packed RAM words into the specified BUFFER_A half."""
    if not ram_words:
        return

    base_addr = int(branch_idx) * (1 << (int(oep.BUFFER_WIDTH_IACT) - 1))
    logger.info(
        "Preloading %d words into BUFFER_A (branch=%d, base_addr=%d)",
        len(ram_words),
        branch_idx,
        base_addr,
    )
    for index, word in enumerate(ram_words):
        cell = index % oep.IACT_RAM_CELLS
        addr = base_addr + (index // oep.IACT_RAM_CELLS)
        dut.BUFFER_A[cell].iact_layer_buffer.impl.mem[addr].value = int(word)


def preload_iact_storage(dut, ram_words, oep, branch_idx=0):
    """Preload packed 64-bit IACT words (single branch or multi-branch entries) into BUFFER_A."""
    if not ram_words:
        return

    if isinstance(ram_words, dict):
        for b_idx, words in ram_words.items():
            _write_ram_words_to_branch(dut, words, oep, branch_idx=b_idx)
        return

    if isinstance(ram_words[0], tuple):
        for b_idx, words in ram_words:
            _write_ram_words_to_branch(dut, words, oep, branch_idx=b_idx)
        return

    _write_ram_words_to_branch(dut, ram_words, oep, branch_idx=branch_idx)


def compare_iact_storage(ptp, dut, iact_ref, oep, layer_params, slot_idx=0):
    """Compare the iact double-buffer contents with reference activations."""
    logger.info("Iact storages are checked.")
    if isinstance(iact_ref, dict):
        first_item = next(iter(iact_ref.values()), [])
        shape = (len(iact_ref),) + np.asarray(first_item).shape
    else:
        try:
            shape = np.asarray(iact_ref).shape
        except Exception:
            shape = "?"
    logger.info(
        "Iact reference: shape %s, used_channels %s, IACT_RAM_CELLS %s",
        shape,
        getattr(layer_params, "filters", "?"),
        oep.IACT_RAM_CELLS,
    )

    expected = _to_ram_format(_iact_buffer_words(oep, layer_params, iact_ref), oep, layer_params)

    if expected is None:
        logger.warning(
            "No iact buffer layout known for layer '%s'; skipping the check.",
            getattr(layer_params, "layer_name", "?"),
        )
        return True

    cells_per_group = iact_cells_per_group(oep)
    try:
        depth = len(dut.BUFFER_A[0].iact_layer_buffer.impl.mem)
    except TypeError:
        depth = 1 << oep.BUFFER_WIDTH_IACT
    logger.info(
        "Iact buffer check: %d expected words, %d cells per group, depth %d (layer '%s')",
        len(expected),
        cells_per_group,
        depth,
        getattr(layer_params, "layer_name", "?"),
    )
    if len(expected) > cells_per_group * depth:
        logger.error(
            "Expected iact image (%d words) exceeds the buffer (%d cells x %d addresses); "
            "check the layout parameters for layer '%s'.",
            len(expected),
            cells_per_group,
            depth,
            getattr(layer_params, "layer_name", "?"),
        )
        return False

    branch_idx = int(layer_params.choose_iact_storage_output) * (1 << (int(oep.BUFFER_WIDTH_IACT) - 1))
    error_found = False
    errors_logged = 0
    for index, ref_word in enumerate(expected):
        cell = index % oep.IACT_RAM_CELLS
        addr = branch_idx + (index // oep.IACT_RAM_CELLS)
        dut_word = _ram_word(dut.BUFFER_A[cell].iact_layer_buffer.impl.mem[addr])
        if dut_word != ref_word:
            error_found = True
            errors_logged += 1
            if errors_logged <= 16:
                logger.error("Error found in Iact storage; word: %d cell: %d addr: %d", index, cell, addr)
                logger.error(
                    "Ref-Value: 0x%x DUT-Value: %s",
                    ref_word,
                    "X (never written)" if dut_word is None else hex(dut_word),
                )
    if errors_logged > 16:
        logger.error("... and %d further Iact storage mismatches.", errors_logged - 16)

    if os.environ.get("DUMP_IACT_IMAGE"):
        rows = (len(expected) + oep.IACT_RAM_CELLS - 1) // oep.IACT_RAM_CELLS + 2
        for addr in range(rows):
            for cell in range(oep.IACT_RAM_CELLS):
                index = addr * oep.IACT_RAM_CELLS + cell
                ref_word = expected[index] if index < len(expected) else None
                dut_word = _ram_word(dut.BUFFER_A[cell].iact_layer_buffer.impl.mem[branch_idx + addr])

                def fmt(w):
                    return (
                        "--------"
                        if w is None
                        else " ".join("%02x" % ((w >> (8 * i)) & 0xFF) for i in range(8))
                    )

                logger.info(
                    "iactimg addr=%d cell=%d ref=[%s] dut=[%s]%s",
                    addr,
                    cell,
                    fmt(ref_word),
                    fmt(dut_word),
                    "" if ref_word == dut_word else " <<",
                )
    if error_found:
        _log_iact_value_comparison(dut, oep, expected, cells_per_group, half_offset=branch_idx)
        _log_iact_buffer_occupancy(dut, oep)

    return not error_found


def _log_iact_value_comparison(dut, oep, expected, cells_per_group, half_offset=0):
    """Say whether the buffer holds the right values in the wrong order."""

    def to_bytes(word):
        return [(word >> (8 * i)) & 0xFF for i in range(8)]

    actual_words, missing = [], 0
    for index in range(len(expected)):
        word = _ram_word(
            dut.BUFFER_A[index % oep.IACT_RAM_CELLS].iact_layer_buffer.impl.mem[
                half_offset + (index // oep.IACT_RAM_CELLS)
            ]
        )
        if word is None:
            missing += 1
        else:
            actual_words.append(word)

    exact = sum(1 for e, a in zip(expected, actual_words) if e == a)
    comparable = expected[: len(actual_words)]
    expected_bytes = sorted(b for w in comparable for b in to_bytes(w))
    actual_bytes = sorted(b for w in actual_words for b in to_bytes(w))
    same_multiset = expected_bytes == actual_bytes
    logger.error(
        "Iact value comparison: %d/%d words match exactly, %d of %d expected "
        "words unwritten; over the %d written words the byte multisets %s",
        exact,
        len(expected),
        missing,
        len(expected),
        len(actual_words),
        "MATCH - right values, wrong placement" if same_multiset else "DIFFER - the values themselves are wrong",
    )


def _log_iact_buffer_occupancy(dut, oep, max_addr=64):
    """Report where the iact buffer actually holds data, to localise a mismatch."""
    for name in (
        "send_data_out",
        "fsm_current_state",
        "choose_iact_buffer",
        "iact_channels_per_pe_next_layer",
        "fsm_cycle",
        "skipIact_reg",
        "max_pooling",
        "FSM_CEIL_IACT_RTR_CCLS",
        "FSM_CEIL_WGHT_RTR_CCLS",
        "FSM_CEIL_PSUM_RTR_CCLS",
        "CLUSTERS",
        "NUM_GLB_IACT",
        "NUM_GLB_WGHT",
        "NUM_GLB_PSUM",
        "fsm_psum_cycle",
        "trans_cycles_psum",
        "fsm_psum_current_state",
        "filters",
        "needed_cycles",
        "finished_cycles_psum",
    ):
        try:
            logger.error("Iact buffer context: %s = %s", name, int(getattr(dut, name).value))
        except Exception as exc:
            logger.error("Iact buffer context: %s unavailable (%s)", name, type(exc).__name__)

    if fsm_states_seen:
        logger.error(
            "Iact buffer context: main FSM states visited = %s over %d samples "
            "(RECEIVE_PSUMS_TO_IACT is 11)",
            sorted(fsm_states_seen),
            fsm_probe_samples[0],
        )
        logger.error("Iact buffer context: FSM transitions (ns, state) = %s", fsm_state_trace)

    written = []
    for cell in range(oep.IACT_RAM_CELLS):
        for addr in range(max_addr):
            try:
                word = int(dut.BUFFER_A[cell].iact_layer_buffer.impl.mem[addr].value)
            except (ValueError, IndexError):
                continue
            written.append((cell, addr, word))
    if not written:
        logger.error(
            "Iact buffer occupancy: no written word in any of %d cells over the first %d addresses.",
            oep.IACT_RAM_CELLS,
            max_addr,
        )
        return
    cells = sorted({c for c, _, _ in written})
    logger.error(
        "Iact buffer occupancy: %d written words, cells %s, first entries %s",
        len(written),
        cells[:8],
        [(c, a, hex(w)) for c, a, w in written[:4]],
    )


def dump_iact_buffer_values(dut, oep, cells=4, addrs=6):
    """Print the activations actually stored in BUFFER_A."""
    logger.error("BUFFER_A contents (payload bytes per cell):")
    for cell in range(cells):
        vals = []
        try:
            mem = dut.BUFFER_A[cell].iact_layer_buffer.impl.mem
        except Exception as exc:
            logger.error("  cell %d unreachable (%s)", cell, type(exc).__name__)
            continue
        for addr in range(addrs):
            try:
                word = int(mem[addr].value)
            except ValueError:
                vals.append("X")
                continue
            except IndexError:
                break
            vals.append("/".join(str((word >> (b * 8)) & 0xFF) for b in range(8)))
        logger.error("  cell %d: %s", cell, " | ".join(vals))


def dump_iact_path(dut, oep, depth=64):
    """Log written-word counts along the iact path: BUFFER_A, then iact GLBs."""
    cells = []
    for cell in range(oep.IACT_RAM_CELLS):
        try:
            cells.append(_written_words(dut.BUFFER_A[cell].iact_layer_buffer.impl.mem, depth))
        except Exception:
            cells.append("?")
    logger.error("iact path BUFFER_A written words per cell (first %d addrs): %s", depth, cells)
    if oep.SERIAL:
        return
    for cx in range(oep.Clusters_X):
        for cy in range(oep.Clusters_Y):
            glbs = []
            for g in range(oep.NUM_GLB_IACT):
                try:
                    glb = (
                        dut.OpenEye_Parallel.gen_x[cx]
                        .gen_y[cy]
                        .OpenEye_Cluster.glb_cluster.gen_iact[g]
                        .iact_glb.impl.mem
                    )
                    glbs.append(_written_words(glb, depth))
                except Exception as exc:
                    glbs.append("?(%s)" % type(exc).__name__)
            logger.error("iact path cluster(%d,%d) iact GLB written words: %s", cx, cy, glbs)


def dump_psum_buffers(dut, oep, max_addr=None):
    """Print the FPGA psum buffer RAM contents (even and odd GLB lanes)."""
    if max_addr is None:
        max_addr = int(os.environ.get("DUMP_PSUM_ADDRS", "8"))
    for cc in range(oep.Clusters_X):
        for cr in range(oep.Clusters_Y):
            for g in range((oep.NUM_GLB_PSUM + 1) // 2):
                try:
                    mem = dut.PSUM_RAM_X[cc].PSUM_RAM_Y[cr].PSUM_RAM_GLB[g].psum_buffer.impl.mem
                except Exception as exc:
                    logger.info("psum buffer [%d][%d][%d] not reachable (%s)", cc, cr, g, type(exc).__name__)
                    return
                bw = oep.DATA_PSUM_BITWIDTH
                lo_half, hi_half = [], []
                for addr in range(max_addr):
                    try:
                        word = int(mem[addr].value)
                    except ValueError:
                        lo_half.append("X")
                        hi_half.append("X")
                        continue
                    except IndexError:
                        break
                    lo_half.append(_signed(word & ((1 << bw) - 1), bw))
                    hi_half.append(_signed((word >> bw) & ((1 << bw) - 1), bw))
                logger.info("psum_buffer[x=%d][y=%d][glb=%d] even=%s", cc, cr, g, lo_half)
                logger.info("psum_buffer[x=%d][y=%d][glb=%d] odd =%s", cc, cr, g, hi_half)