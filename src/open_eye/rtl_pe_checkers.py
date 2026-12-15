# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

"""Check the partial sums held by every PE once psum_pipeline reports results_ready.

A layer is computed in several passes. In each pass a PE accumulates only a part
of an output value (one kernel column, some channels, some filters), without the
bias. The reference here is computed from the model's activations and weights,
never from the PE's own scratchpads, so it also catches misrouted operands.
"""

import logging
import math

import numpy as np
from cocotb.triggers import RisingEdge

from open_eye.rtl_buffer_utils import _ram_word, _signed

logger = logging.getLogger("cocotb")

CALCULATE_PSUM = 2  # fsm_psum_current_state in psum_pipeline.v
MAX_LOGGED = 16


class PePsumReference:
    """Expected partial sums of every active PE for every pass of a layer."""

    def __init__(self, oep, lpar, fmap, weights):
        self.oep = oep
        self.lpar = lpar
        self.weights = np.asarray(weights, dtype=np.int64)
        self.fmap = np.asarray(fmap, dtype=np.int64)
        self.active = np.asarray(lpar.computing_mx)  # [cl_x][cl_y][pe_y][pe_x]
        self.num_psums = int(lpar.used_psum_per_PE)


class ConvPePsumReference(PePsumReference):
    """Row-stationary conv: PE column = output x, PE row = kernel column.

    Pass order, innermost first: channel group, x block, output y, filter set.
    Clusters are filled along x. different_kernels_per_calculation filter blocks
    run in parallel: block b computes the filters b, b + n, b + 2n, ... with
    n = different_kernels_per_calculation, which may be any value that fits.
    """

    def __init__(self, oep, lpar, fmap, weights):
        super().__init__(oep, lpar, fmap, weights)
        self.channels, self.filters = self.weights.shape[:2]
        self.kernel_x, self.kernel_y = int(lpar.kernel_size[0]), int(lpar.kernel_size[1])
        self.stride_x, self.stride_y = int(lpar.strideX), int(lpar.strideY)
        self.out_x, self.out_y = int(lpar.output_shape[1]), int(lpar.output_shape[2])

        self.kernel_blocks = int(lpar.different_kernels_per_calculation)
        self.kernels_per_cluster = int(lpar.kernel_per_pe_cluster)
        self.channel_groups = int(lpar.iact_transmissions_pe)
        self.rows_of_clusters = int(lpar.used_Y_cluster)
        self.x_slots = math.ceil(lpar.iact_x_add_up / self.stride_x)
        self.clusters_per_block = oep.Clusters_X * math.ceil(
            self.rows_of_clusters * self.x_slots / (oep.Clusters_X * oep.PEs_X)
        )
        self.clusters_per_block = min(self.clusters_per_block, oep.Clusters)
        if self.kernel_blocks > 1:
            # Several kernels per pass: each filter block occupies reserved_clusters
            # (counted in packages of used_Y_cluster cluster rows).
            self.clusters_per_block = int(lpar.reserved_clusters) * self.rows_of_clusters
            needed = self.clusters_per_block * self.kernel_blocks
            assert needed <= oep.Clusters, (
                f"different_kernels_per_calculation={self.kernel_blocks} needs {needed} clusters "
                f"({self.clusters_per_block} per kernel block), but only {oep.Clusters} exist: "
                f"some filters would never be computed"
            )
        self.x_per_pass = self.clusters_per_block // self.rows_of_clusters * oep.PEs_X
        self.x_blocks = math.ceil(self.x_slots / self.x_per_pass)
        self.filters_per_set = self.num_psums * self.kernel_blocks
        self.filter_sets = math.ceil(self.filters / self.filters_per_set)
        self.num_passes = self.channel_groups * self.x_blocks * self.out_y * self.filter_sets

        # Zero padding: positions outside the feature map contribute nothing.
        self.pad = max(self.kernel_x, self.kernel_y)
        extra = self.pad + oep.PEs_X * oep.Clusters * self.stride_x
        self.padded = np.pad(self.fmap, ((0, 0), (self.pad, extra), (self.pad, extra)))

    def locate(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Return (filter indices, channel indices, kernel column, out x, out y)."""
        oep = self.oep
        rest, channel_group = divmod(pass_idx, self.channel_groups)
        rest, x_block = divmod(rest, self.x_blocks)
        filter_set, out_y = divmod(rest, self.out_y)

        if self.kernel_blocks > 1:
            package = oep.Clusters_X * (cl_y // self.rows_of_clusters) + cl_x
            kernel_block, position = divmod(package, self.clusters_per_block // self.rows_of_clusters)
        else:
            kernel_block, position = divmod(oep.Clusters_X * cl_y + cl_x, self.clusters_per_block)
            position = cl_x + oep.Clusters_X * (position // oep.Clusters_X // self.rows_of_clusters)
        # Surplus clusters wrap around and repeat the first x positions.
        out_x = (x_block * self.x_per_pass + position * oep.PEs_X) % self.x_slots + pe_x

        filters = filter_set * self.filters_per_set + kernel_block + self.kernel_blocks * np.arange(self.num_psums)
        kernel_col = (cl_y % self.rows_of_clusters) * oep.PEs_Y + pe_y % self.kernel_x
        channel_start = channel_group * math.ceil(self.channels / self.channel_groups) + math.ceil(
            (pe_y % self.kernels_per_cluster) * self.channels / self.channel_groups / self.kernels_per_cluster
        )
        channels = np.arange(channel_start, min(channel_start + int(self.lpar.used_channels), self.channels))
        return filters, channels, kernel_col, out_x, out_y

    def expected(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Partial sums of one PE in one pass, indexed like the PE's psum addresses."""
        filters, channels, kernel_col, out_x, out_y = self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)
        result = np.zeros(self.num_psums, dtype=np.int64)
        if kernel_col >= self.kernel_x:
            return result
        x = self.pad + out_x * self.stride_x + kernel_col - self.kernel_x // 2
        y = self.pad + out_y * self.stride_y - (self.kernel_y - 1) // 2
        iacts = self.padded[channels, x, y : y + self.kernel_y]  # [channel][kernel row]
        valid = filters < self.filters
        taps = self.weights[..., kernel_col][channels][:, filters[valid]]  # [channel][filter][kernel row]
        result[valid] = np.einsum("cfk,ck->f", taps, iacts)
        return result

    def describe(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Describe what the PE computes, for error messages."""
        _, channels, kernel_col, out_x, out_y = self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)
        span = f"{channels[0]}-{channels[-1]}" if len(channels) else "none"
        return f"output x={out_x} y={out_y}, kernel column {kernel_col}, channels {span}"

    def filter_indices(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Filter index of each psum address."""
        return self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)[0]

    def totals(self):
        """Sum the partial sums of all PEs and passes per output value [filter][x][y]."""
        total = np.zeros((self.filters, self.out_x, self.out_y), dtype=np.int64)
        seen = set()
        for pass_idx, cl_x, cl_y, pe_x, pe_y in self._all_pes():
            filters, channels, kernel_col, out_x, out_y = self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)
            key = (filters[0], tuple(channels), kernel_col, out_x, out_y)
            if out_x >= self.out_x or key in seen:
                continue
            seen.add(key)
            valid = filters < self.filters
            total[filters[valid], out_x, out_y] += self.expected(pass_idx, cl_x, cl_y, pe_x, pe_y)[valid]
        return total

    def _all_pes(self):
        for pass_idx in range(self.num_passes):
            for cl_x, cl_y, pe_y, pe_x in np.argwhere(self.active == 1).tolist():
                yield pass_idx, cl_x, cl_y, pe_x, pe_y


class DensePePsumReference(PePsumReference):
    """Dense: cluster column = filter block, cluster row and PE row = input channels.

    Pass order, innermost first: input slice, filter set.
    """

    def __init__(self, oep, lpar, fmap, weights):
        super().__init__(oep, lpar, fmap, weights)
        self.filters, self.channels = self.weights.shape[:2]
        self.slices = int(lpar.diff_iact_layer)
        self.num_passes = self.slices * int(lpar.needed_psum_transmissions)

    def locate(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Return (filter indices, channel indices) of one PE in one pass."""
        oep = self.oep
        filter_set, input_slice = divmod(pass_idx, self.slices)
        filters = (filter_set * oep.Clusters_X + cl_x) * self.num_psums + np.arange(self.num_psums)
        # Activations are dealt to the PE rows in pairs.
        per_pe = int(self.lpar.used_iact_per_PE)
        word = np.arange(per_pe)
        base = (input_slice * oep.Clusters_Y + cl_y) * oep.PEs_Y * per_pe + pe_y * 2
        channels = base + word % 2 + (word // 2) * 2 * oep.PEs_Y
        return filters, channels[channels < self.channels]

    def expected(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Partial sums of one PE in one pass, indexed like the PE's psum addresses."""
        filters, channels = self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)
        result = np.zeros(self.num_psums, dtype=np.int64)
        valid = filters < self.filters
        result[valid] = self.weights[filters[valid]][:, channels] @ self.fmap[channels]
        return result

    def describe(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Describe what the PE computes, for error messages."""
        return f"input channels {self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)[1].tolist()}"

    def filter_indices(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Filter index of each psum address."""
        return self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)[0]

    def totals(self):
        """Sum the partial sums of all PEs and passes per filter."""
        total = np.zeros(self.filters, dtype=np.int64)
        for pass_idx in range(self.num_passes):
            for cl_x, cl_y, pe_y, pe_x in np.argwhere(self.active == 1).tolist():
                filters = self.filter_indices(pass_idx, cl_x, cl_y, pe_x, pe_y)
                valid = filters < self.filters
                total[filters[valid]] += self.expected(pass_idx, cl_x, cl_y, pe_x, pe_y)[valid]
        return total


def build_pe_psum_reference(oep, lpar, layer_name, dram, ref_results):
    """Build the PE reference for a layer, or return None if the layer is not covered.

    The reference is only used if its partial sums plus bias add up to the
    layer's known result; otherwise the pass schedule assumed here does not
    describe this layer and a comparison would be meaningless.
    """
    kind = str(lpar.layer_name)
    if getattr(lpar, "gemm_mode", 0) or int(lpar.needed_total_transmissions) != 1:
        reference_class = None
    elif "dense" in kind:
        reference_class = DensePePsumReference
    elif "conv" in kind and "depthwise" not in kind:
        reference_class = ConvPePsumReference
    else:
        reference_class = None
    if reference_class is None:
        logger.warning("PE psum check: layer '%s' is not covered, skipping.", layer_name)
        return None

    reference = reference_class(oep, lpar, dram.fmap[layer_name][0], dram.weights[layer_name])
    filters = reference.filters
    bias = np.asarray(dram.bias[layer_name], dtype=np.int64)[:filters]
    known = np.asarray([ref_results[f] for f in range(filters)], dtype=np.int64)
    if not np.array_equal(reference.totals() + bias.reshape((-1,) + (1,) * (known.ndim - 1)), known):
        logger.warning(
            "PE psum check: no valid pass schedule known for layer '%s' with this geometry, skipping.", layer_name
        )
        return None
    return reference


def _get_pe(dut, cl_x, cl_y, pe_x, pe_y):
    cluster = dut.OpenEye_Parallel.gen_x[cl_x].gen_y[cl_y].OpenEye_Cluster.pe_cluster
    return cluster.gen_X[pe_x].gen_Y[pe_y].pe


def _read_pe_psums(pe, oep, count):
    """Read `count` partial sums from a PE's psum SPads; None marks X/Z.

    Each MAC lane has its own SPad, and the PE adds all lanes of an address
    on read-out (adder_tree), so the same sum is formed here. Addresses a lane
    has not marked as used hold stale data and count as 0, as in the PE.
    """
    bits = int(oep.DATA_PSUM_BITWIDTH)
    psums = [0] * count
    for lane in range(int(oep.PARALLEL_MACS)):
        used_bits = pe.used_psum_memory[lane].value
        mem = pe.gen_serial_psum_spad.gen_psum_spad[lane].psum_SPad.ram.impl.mem
        for addr in range(count):
            used = str(used_bits[addr])
            if used == "0" or psums[addr] is None:
                continue
            word = _ram_word(mem[addr]) if used == "1" else None
            psums[addr] = None if word is None else psums[addr] + word
    return [None if v is None else _signed(v & ((1 << bits) - 1), bits) for v in psums]


def compare_pe_psums(dut, oep, reference, pass_idx):
    """Compare the partial sums of all active PEs with the reference for one pass."""
    bits = int(oep.DATA_PSUM_BITWIDTH)
    wrong_pes = 0
    logged = 0
    pes = np.argwhere(reference.active == 1).tolist()
    for cl_x, cl_y, pe_y, pe_x in pes:
        where = (pass_idx, cl_x, cl_y, pe_x, pe_y)
        pe = _get_pe(dut, cl_x, cl_y, pe_x, pe_y)
        expected = [_signed(int(v) & ((1 << bits) - 1), bits) for v in reference.expected(*where)]
        actual = _read_pe_psums(pe, oep, len(expected))
        ready = str(pe.psum_ready_o.value) == "1"
        if ready and actual == expected:
            continue
        wrong_pes += 1
        if logged >= MAX_LOGGED:
            continue
        logged += 1
        logger.error(
            "PE psum mismatch; pass %d cluster(x=%d,y=%d) PE(x=%d,y=%d): %s%s",
            *where,
            reference.describe(*where),
            "" if ready else "; psum_ready_o is not set",
        )
        filters = reference.filter_indices(*where)
        for addr, (ref, dut_value) in enumerate(zip(expected, actual)):
            if ref != dut_value:
                logger.error(
                    "    psum %d (filter %d): Ref-Value: %d DUT-Value: %s",
                    addr,
                    filters[addr],
                    ref,
                    "X" if dut_value is None else dut_value,
                )
    if wrong_pes > logged:
        logger.error("... and %d further PEs with wrong partial sums.", wrong_pes - logged)
    return wrong_pes, len(pes)


async def check_pe_psums(dut, oep, reference, layer_name):
    """Check all PEs at each rising edge of results_ready in CALCULATE_PSUM.

    results_ready is reused in PSUM_GET_RESULTS for the read-out handshake, so
    it only means "all PEs are done" in CALCULATE_PSUM. The PEs start streaming
    their psums a few cycles later, so the SPads are still untouched here.
    """
    pipeline = dut.psum_pipeline_inst
    was_ready = False
    pass_idx = 0
    while pass_idx < reference.num_passes:
        await RisingEdge(dut.clk_i)
        is_ready = (
            str(pipeline.results_ready.value) == "1"
            and pipeline.fsm_psum_current_state.value.is_resolvable
            and int(pipeline.fsm_psum_current_state.value) == CALCULATE_PSUM
        )
        if is_ready and not was_ready:
            wrong, total = compare_pe_psums(dut, oep, reference, pass_idx)
            assert wrong == 0, (
                f"{wrong} of {total} PEs hold wrong partial sums in pass {pass_idx} "
                f"of {reference.num_passes} (layer {layer_name})"
            )
            logger.debug("PE psum check: pass %d, %d PEs ok.", pass_idx, total)
            pass_idx += 1
        was_ready = is_ready
    logger.info(
        "PE psum check: layer '%s', %d passes with %d checked PEs each ok (kernel blocks per pass: %d).",
        layer_name,
        reference.num_passes,
        int((reference.active == 1).sum()),
        int(reference.lpar.different_kernels_per_calculation),
    )
