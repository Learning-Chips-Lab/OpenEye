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
MAIN_IDLE = 0  # fsm_current_state in OpenEye_Parallel.v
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
        self.used_cluster_rows = oep.Clusters_Y
        # A tile may compute only some filter sets: (first set, number of sets)
        self.part = getattr(lpar, "filter_sets", None)

    def computed_filters(self):
        """Mask of the filters this transmission computes."""
        sets = np.arange(self.filters) // self.filters_per_set
        return (sets >= self.first_filter_set) & (sets < self.first_filter_set + self.filter_sets)


class ConvPePsumReference(PePsumReference):
    """Row-stationary conv: PE column = output x, PE row = kernel column.

    Pass order, innermost first: channel group, filter set, x block, output y.
    Clusters are filled along x. different_kernels_per_calculation filter blocks
    run in parallel: block b computes the filters b, b + n, b + 2n, ... with
    n = different_kernels_per_calculation, which may be any value that fits.
    """

    def __init__(self, oep, lpar, fmap, weights):
        super().__init__(oep, lpar, fmap, weights)
        self.channels, self.filters = self.weights.shape[:2]
        self.kernel_x, self.kernel_y = int(lpar.kernel_size[0]), int(lpar.kernel_size[1])
        self.stride_x, self.stride_y = int(lpar.strideX), int(lpar.strideY)
        self.offset_x, self.offset_y = int(lpar.kernel_offset_x), int(lpar.kernel_offset_y)
        self.out_x, self.out_y = int(lpar.output_shape[1]), int(lpar.output_shape[2])
        self.first_out_y = lpar.tile[0] if lpar.tile else 0  # a tile computes only some output rows

        self.kernel_blocks = int(lpar.different_kernels_per_calculation)
        self.kernels_per_cluster = int(lpar.kernel_per_pe_cluster)
        self.channel_groups = int(lpar.iact_transmissions_pe)
        self.rows_of_clusters = int(lpar.used_Y_cluster)
        # Cluster rows that do not fill a whole package must stay unused.
        self.used_cluster_rows = self.rows_of_clusters * int(lpar.Y_Cluster_Packages)
        self.x_slots = math.ceil(lpar.iact_x_add_up / self.stride_x)
        self.clusters_per_block = (
            oep.Clusters_X * self.rows_of_clusters * math.ceil(self.x_slots / (oep.Clusters_X * oep.PEs_X))
        )
        self.clusters_per_block = min(self.clusters_per_block, oep.Clusters_X * self.used_cluster_rows)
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
        self.all_filter_sets = math.ceil(self.filters / self.filters_per_set)
        self.first_filter_set, self.filter_sets = self.part or (0, self.all_filter_sets)
        self.num_passes = self.channel_groups * self.x_blocks * self.out_y * self.filter_sets

        # Zero padding: positions outside the feature map contribute nothing.
        self.pad = max(self.kernel_x, self.kernel_y)
        extra = self.pad + oep.PEs_X * oep.Clusters * self.stride_x
        self.padded = np.pad(self.fmap, ((0, 0), (self.pad, extra), (self.pad, extra)))

    def locate(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Return (filter indices, channel indices, kernel column, out x, out y)."""
        oep = self.oep
        rest, channel_group = divmod(pass_idx, self.channel_groups)
        rest, filter_set = divmod(rest, self.filter_sets)
        out_y, x_block = divmod(rest, self.x_blocks)
        out_y += self.first_out_y
        filter_set += self.first_filter_set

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
        # Full groups of used_channels per pass; only the last group may be incomplete.
        used_channels = int(self.lpar.used_channels)
        channel_start = used_channels * (channel_group * self.kernels_per_cluster + pe_y % self.kernels_per_cluster)
        channels = np.arange(channel_start, min(channel_start + used_channels, self.channels))
        return filters, channels, kernel_col, out_x, out_y

    def operands(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Activations [n] and weights [n][psum address] in the order the PE reads them.

        Activations are stored kernel row by kernel row, channels innermost.
        Unused positions (no such channel, filter or kernel column) are 0.
        """
        filters, channels, kernel_col, out_x, out_y = self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)
        stored_channels = int(self.lpar.used_channels)
        iacts = np.zeros((self.kernel_y, stored_channels), dtype=np.int64)
        weights = np.zeros((self.kernel_y, stored_channels, self.num_psums), dtype=np.int64)
        if kernel_col < self.kernel_x:
            x = self.pad + out_x * self.stride_x + kernel_col - self.offset_x
            y = self.pad + out_y * self.stride_y - self.offset_y
            valid = filters < self.filters
            iacts[:, : len(channels)] = self.padded[channels, x, y : y + self.kernel_y].T
            taps = self.weights[..., kernel_col][channels][:, filters[valid]]  # [channel][filter][kernel row]
            weights[:, : len(channels), valid] = taps.transpose(2, 0, 1)
        return iacts.reshape(-1), weights.reshape(-1, self.num_psums)

    def expected(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Partial sums of one PE in one pass, indexed like the PE's psum addresses."""
        filters, channels, kernel_col, out_x, out_y = self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)
        result = np.zeros(self.num_psums, dtype=np.int64)
        if kernel_col >= self.kernel_x:
            return result
        x = self.pad + out_x * self.stride_x + kernel_col - self.offset_x
        y = self.pad + out_y * self.stride_y - self.offset_y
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
            total[filters[valid], out_x, out_y - self.first_out_y] += self.expected(pass_idx, cl_x, cl_y, pe_x, pe_y)[valid]
        return total

    def stored_results(self):
        """Yield (cl_x, cl_y, psum port, address, (filter, x, y)) of every result in the psum buffer.

        The address is the one of the untiled layer: output row, x block, filter set,
        psum of the PE (innermost). Channel groups add up at the same addresses.
        """
        # The psums of a cluster package leave through its first cluster row.
        ports = [
            (cl_x, cl_y, pe_x)
            for cl_x, cl_y, pe_y, pe_x in np.argwhere(self.active == 1).tolist()
            if pe_y == 0 and cl_y % self.rows_of_clusters == 0
        ]
        # With psum rotation (n rows) row k of a package stores the output steps k, k + n, ...
        rotation = int(getattr(self.lpar, "psum_rotation_rows", 1))
        for group in range(self.num_passes // self.channel_groups):
            rest, filter_set = divmod(group, self.filter_sets)
            step, turn = divmod(rest + self.first_out_y * self.x_blocks, rotation)
            page = step * self.all_filter_sets + filter_set + self.first_filter_set
            for cl_x, cl_y, pe_x in ports:
                filters, _, _, out_x, out_y = self.locate(group * self.channel_groups, cl_x, cl_y, pe_x, 0)
                for psum, filt in enumerate(filters):
                    used = filt < self.filters and out_x < self.out_x
                    yield cl_x, cl_y + turn, pe_x, page * self.num_psums + psum, (filt, out_x, out_y) if used else None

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
        self.filters_per_set = self.num_psums * oep.Clusters_X
        self.first_filter_set, self.filter_sets = self.part or (0, int(lpar.needed_psum_transmissions))
        self.num_passes = self.slices * self.filter_sets

    def locate(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Return (filter indices, channel indices) of one PE in one pass."""
        oep = self.oep
        filter_set, input_slice = divmod(pass_idx, self.slices)
        filter_set += self.first_filter_set
        filters = (filter_set * oep.Clusters_X + cl_x) * self.num_psums + np.arange(self.num_psums)
        # Activations are dealt to the PE rows in pairs.
        per_pe = int(self.lpar.used_iact_per_PE)
        word = np.arange(per_pe)
        base = (input_slice * oep.Clusters_Y + cl_y) * oep.PEs_Y * per_pe + pe_y * 2
        channels = base + word % 2 + (word // 2) * 2 * oep.PEs_Y
        return filters, channels[channels < self.channels]

    def operands(self, pass_idx, cl_x, cl_y, pe_x, pe_y):
        """Activations [n] and weights [n][psum address] in the order the PE reads them."""
        filters, channels = self.locate(pass_idx, cl_x, cl_y, pe_x, pe_y)
        stored = int(self.lpar.used_iact_per_PE)
        iacts = np.zeros(stored, dtype=np.int64)
        weights = np.zeros((stored, self.num_psums), dtype=np.int64)
        valid = filters < self.filters
        iacts[: len(channels)] = self.fmap[channels]
        weights[: len(channels), valid] = self.weights[filters[valid]][:, channels].T
        return iacts, weights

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

    def stored_results(self):
        """Yield (cl_x, cl_y, psum port, address, (filter,)) of every result in the psum buffer."""
        for filter_set in range(self.filter_sets):
            for cl_x in range(self.oep.Clusters_X):
                filters = self.locate(filter_set * self.slices, cl_x, 0, 0, 0)[0]
                for psum, filt in enumerate(filters):
                    addr = (self.first_filter_set + filter_set) * self.num_psums + psum
                    yield cl_x, 0, 0, addr, (filt,) if filt < self.filters else None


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
    if lpar.tile:
        known = known[:, :, reference.first_out_y : reference.first_out_y + reference.out_y]
    totals = reference.totals() + bias.reshape((-1,) + (1,) * (known.ndim - 1))
    computed = reference.computed_filters()
    if not np.array_equal(totals[computed], known[computed]):
        logger.warning(
            "PE psum check: no valid pass schedule known for layer '%s' with this geometry, skipping.", layer_name
        )
        return None
    return reference


def compare_tile_results(dut, oep, references, ref_results):
    """Check that the psum buffer still holds the final results of the finished tiles.

    Returns (ok, set of addresses that belong to the finished tiles).
    """
    bits = int(oep.DATA_PSUM_BITWIDTH)
    per_word = int(oep.NUM_GLB_PSUM) // ((int(oep.NUM_GLB_PSUM) + 1) // 2)
    addresses = set()
    checked = errors = 0
    for reference in references:
        for cl_x, cl_y, port, addr, index in reference.stored_results():
            addresses.add(addr)
            if index is None:
                continue
            word = _ram_word(
                dut.PSUM_RAM_X[cl_x].PSUM_RAM_Y[cl_y].PSUM_RAM_GLB[port // per_word].psum_buffer.impl.mem[addr]
            )
            value = None if word is None else _signed((word >> (port % per_word * bits)) & ((1 << bits) - 1), bits)
            expected = ref_results
            for i in index:
                expected = expected[i]
            checked += 1
            if value != int(expected):
                errors += 1
                if errors <= MAX_LOGGED:
                    logger.error(
                        "Tile result mismatch; cluster(x=%d,y=%d) psum port %d addr %d (filter, x, y = %s): "
                        "Ref-Value: %d DUT-Value: %s",
                        cl_x, cl_y, port, addr, tuple(int(i) for i in index), int(expected),
                        "X" if value is None else value,
                    )
    logger.info(
        "Psum tile check: %d results of %d finished tiles at %d psum addresses, %d wrong.",
        checked, len(references), len(addresses), errors,
    )
    return errors == 0, addresses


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


def _read_pe_operands(pe, oep, num_iacts, num_psums):
    """Read activations [n] and weights [n][psum address] from a PE's SPads (SPARSITY_EN = 0).

    The dense PE reads both SPads from address 0 upwards. A weight word holds one
    weight per MAC lane; each activation starts at a new word. None marks X/Z.
    """
    macs = int(oep.PARALLEL_MACS)
    iact_bits, wght_bits = int(oep.IACT_Bitwidth), int(oep.WGHT_Bitwidth)
    iact_mem = pe.iact_data_SPad.ram.impl.mem
    wght_mem = pe.weight_data_SPad.ram.impl.mem
    words_per_iact = math.ceil(num_psums / macs)

    iacts = []
    weights = []
    for i in range(num_iacts):
        word = _ram_word(iact_mem[i])
        iacts.append(None if word is None else _signed(word & ((1 << iact_bits) - 1), iact_bits))
        row = []
        for j in range(words_per_iact):
            word = _ram_word(wght_mem[i * words_per_iact + j])
            for lane in range(macs):
                value = None if word is None else (word >> (lane * wght_bits)) & ((1 << wght_bits) - 1)
                row.append(None if value is None else _signed(value, wght_bits))
        weights.append(row[:num_psums])
    return iacts, weights


def compare_pe_operands(dut, oep, reference, pass_idx):
    """Compare activations and weights in the SPads of all active PEs with the reference."""
    iact_bits, wght_bits = int(oep.IACT_Bitwidth), int(oep.WGHT_Bitwidth)
    compute = str(dut.OpenEye_Parallel.compute_cluster_i_reg.value)[::-1]
    pes_per_cluster = oep.PEs_X * oep.PEs_Y
    for cl_x in range(oep.Clusters_X):
        for cl_y in range(reference.used_cluster_rows, oep.Clusters_Y):
            first = (cl_x * oep.Clusters_Y + cl_y) * pes_per_cluster
            assert set(compute[first : first + pes_per_cluster]) == {"0"}, (
                f"cluster(x={cl_x},y={cl_y}) must be unused, but its PEs were started in pass {pass_idx}"
            )
    pes = np.argwhere(reference.active == 1).tolist()
    wrong_pes = 0
    for cl_x, cl_y, pe_y, pe_x in pes:
        where = (pass_idx, cl_x, cl_y, pe_x, pe_y)
        ref_iacts, ref_weights = reference.operands(*where)
        ref_iacts = [_signed(int(v) & ((1 << iact_bits) - 1), iact_bits) for v in ref_iacts]
        ref_weights = [[_signed(int(v) & ((1 << wght_bits) - 1), wght_bits) for v in row] for row in ref_weights]
        iacts, weights = _read_pe_operands(
            _get_pe(dut, cl_x, cl_y, pe_x, pe_y), oep, len(ref_iacts), reference.num_psums
        )
        bit = (cl_x * oep.Clusters_Y + cl_y) * pes_per_cluster + pe_y * oep.PEs_X + pe_x
        started = compute[bit] == "1"
        if started and iacts == ref_iacts and weights == ref_weights:
            continue
        wrong_pes += 1
        if wrong_pes > MAX_LOGGED:
            continue
        logger.error(
            "PE operand mismatch; pass %d cluster(x=%d,y=%d) PE(x=%d,y=%d): %s%s",
            *where,
            reference.describe(*where),
            "" if started else "; compute_cluster_i_reg is not set",
        )
        if iacts != ref_iacts:
            logger.error("    iacts Ref-Value: %s", ref_iacts)
            logger.error("    iacts DUT-Value: %s", ["X" if v is None else v for v in iacts])
        filters = reference.filter_indices(*where)
        bad = [(i, a) for i, row in enumerate(ref_weights) for a, v in enumerate(row) if v != weights[i][a]]
        for i, addr in bad[:4]:
            value = weights[i][addr]
            logger.error(
                "    weight of iact %d, filter %d: Ref-Value: %d DUT-Value: %s",
                i,
                filters[addr],
                ref_weights[i][addr],
                "X" if value is None else value,
            )
        if len(bad) > 4:
            logger.error("    ... and %d further wrong weights.", len(bad) - 4)
    if wrong_pes > MAX_LOGGED:
        logger.error("... and %d further PEs with wrong operands.", wrong_pes - MAX_LOGGED)
    return wrong_pes, len(pes)


async def check_pe_operands(dut, oep, lpar, reference, layer_name, layer_repetition=0):
    """Check every compute start (compute_cluster_i_reg) of a layer; only for SPARSITY_EN = 0.

    At each start, finished_cycles must have advanced by one, and all active PEs
    must hold the activations and weights of this pass. The task only finishes
    once finished_cycles reaches needed_cycles_i_reg. With reference None only
    the cycles are checked.
    """
    core = dut.OpenEye_Parallel
    if reference is not None:
        needed = reference.num_passes
    elif "dense" in str(lpar.layer_name):
        needed = int(lpar.needed_refreshes_mx[layer_repetition][0])
    else:
        needed = int(lpar.needed_cycles)
    pass_idx = 0
    was_started = False
    while pass_idx < needed:
        await RisingEdge(dut.clk_i)
        started = "1" in str(core.compute_cluster_i_reg.value)
        if started and not was_started:
            finished_dut, needed_dut = int(core.finished_cycles.value), int(core.needed_cycles_i_reg.value)
            assert needed_dut == needed, (
                f"needed_cycles_i_reg is {needed_dut}, expected {needed} (layer {layer_name})"
            )
            assert finished_dut == pass_idx + 1, (
                f"finished_cycles is {finished_dut} at compute start {pass_idx + 1} of {needed} (layer {layer_name})"
            )
            if reference is not None:
                wrong, total = compare_pe_operands(dut, oep, reference, pass_idx)
                assert wrong == 0, (
                    f"{wrong} of {total} PEs hold wrong iacts or weights at compute start of pass {pass_idx} "
                    f"of {needed} (layer {layer_name})"
                )
            pass_idx += 1
        elif pass_idx > 0 and int(core.fsm_current_state.value) == MAIN_IDLE:
            raise AssertionError(
                f"OpenEye_Parallel went idle at finished_cycles = {int(core.finished_cycles.value)} "
                f"of {needed} needed cycles (layer {layer_name})"
            )
        was_started = started
    logger.info(
        "PE operand check: layer '%s', finished_cycles reached needed_cycles (%d)%s.",
        layer_name,
        needed,
        "" if reference is None else f", iacts and weights of {int((reference.active == 1).sum())} PEs ok in each",
    )
