# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

"""Layer parameter computation and configuration for OpenEye accelerator.

This module provides the LayerParameters class which computes and stores all necessary
configuration parameters for executing neural network layers on the OpenEye hardware
accelerator. It handles Conv2D, Depthwise Convolution, Dense (Fully Connected), GEMM,
and Pooling layers by calculating PE allocation, memory transmissions, computation cycles,
and data routing requirements.

Key Features:
- Automatic PE (Processing Element) allocation based on layer dimensions
- Computation of memory transmission requirements for activations, weights, and partial sums
- Calculation of execution cycles and refresh patterns for iterative processing
- Generation of computing matrices that define which PEs are active
- Support for various optimization modes (serial, single-cluster, multi-cluster)
- FPGA-specific parameter computation for hardware implementation

Typical Usage:
    >>> layer_params = LayerParameters(layer_parameters, keras_layer, hw_params,
    ...                                rel_layers, layer_num)
    >>> print(f"PEs required: {layer_params.used_PEs_X} x {layer_params.used_PEs_Y}")
    >>> print(f"Total cycles: {layer_params.Used_refreshes}")
"""

import copy
import math
import os
import logging

import numpy as np

logger = logging.getLogger("cocotb")

POOL_LINE_ADDR = 8  # as in OpenEye_FPGA.v: address width of the line buffer for max pooling


class LayerParameters:
    """Configuration parameters for a single neural network layer on OpenEye accelerator.

    This class computes and stores all hardware configuration parameters required to execute
    a neural network layer on the OpenEye accelerator. It determines PE allocation, memory
    bandwidth requirements, execution cycles, and data routing for Conv2D, Depthwise Conv,
    Dense and GEMM layers. Max pooling is an option of a conv layer (max_pooling).

    Args:
        layer_parameters (list): Previously computed layer parameters (for inter-layer dependencies)
        layer: A Keras/TensorFlow layer object with weights, shape, and configuration
        params: OpenEye hardware parameters (PE counts, memory sizes, cluster config, etc.)
        rel_layers (dict): Graph connectivity dictionary ("Previous_Layer", "Next_Layer")
        layer_number (int): Index of the layer in the model
        tile (tuple): (first output row, number of output rows) if this object describes
            one tile of a conv layer; None for the whole layer

    Raises:
        ValueError: If layer type is unsupported or kernel size exceeds hardware constraints
    """

    def __init__(self, layer_parameters, layer, params, rel_layers, layer_number, tile=None):
        # === Layer Identification ===
        self.use_layer_on_hw = True
        self.rel_layers = rel_layers
        self.prev_layers = []
        self.next_layers = []
        self.layer_number_in_model = layer_number
        self.layer_name = layer.name
        self.pooling_mode = 0

        # === Tiling (conv layers whose activations do not fit into the iact buffer) ===
        self.tile = tile  # (first output row, output rows) of this tile, None for a whole layer
        self.tile_first_iact_row = 0  # first input row of the tile; negative rows are zero padding
        self.tiles = []  # LayerParameters of every tile, one per transmission; empty if not tiled
        self.filter_sets = None  # (first filter set, sets) of this transmission, None for a whole layer
        self.psum_addr_start = 0  # first psum buffer address of this transmission
        self.psum_addr_skip = 0  # psum addresses of other transmissions after each run through the filter sets
        self.output_to_host = layer.name in rel_layers.get("Host_Output", ())  # although there is a next layer
        self.needs_host_output = False  # the results do not fit on the chip, see execution_plan.build_layer_parameters
        self.needs_host_input = False  # the activations do not fit into the iact buffer
        self.output_filters = None  # (first filter, filters) sent by this tile, None: all or no output per tile
        self.quantize_output = 0  # 1: the layer output is sent to the host quantized (8 bit) instead of as psums
        self.quant_filter_cycles = 0  # psum read cycles per filter pair during quantization, 0: one factor for all
        self.psum_buffer_rows = 0  # output rows held by the psum buffer (whole layer, also for a tile)

        # === PE Allocation Parameters ===
        self.used_PEs_X = 1
        self.used_PEs_Y = 0
        self.used_X_cluster = 1
        self.used_Y_cluster = 1
        self.Used_refreshes = 0
        self.current_input_X = 0
        self.current_input_Y = 0
        self.padding = "same"
        self.needed_refreshes_mx = []
        self.calc_X = 0
        self.calc_Y = 0
        self.total_computations = 0
        self.Y_Cluster_Packages = 1
        self.available_X_Cluster_Packages = params.Clusters_X

        # === Memory Usage per PE ===
        self.used_iact_per_PE = 1
        self.used_wght_per_PE = 1
        self.used_psum_per_PE = 1
        self.diff_iact_layer = []
        self.diff_iact_layer_next_layer = 0
        self.used_PEs_per_col = 0

        # === Data Transmission Parameters ===
        self.needed_Iact_writes = 0
        self.cont_iact_channels_glb = 2

        # === Miscellaneous Calculation Parameters ===
        self.current_highest_number = 0
        self.realfactor = 0
        self.used_iact_addr_per_PE = 2
        self.used_wght_addr_per_PE = 5
        self.iact_addr_len = 1
        self.iact_data_len = 3
        self.choose_iact_storage_input = 0
        self.choose_iact_storage_output = 0

        # === Convolution Parameters ===
        self.strideX = 1
        self.strideY = 1
        self.add_up = 0
        self.psum_add_up = 0
        self.complete_iacts_in_design = 0
        self.max_pooling = int(rel_layers.get("Pooling", {}).get(layer.name) == "max")  # 2x2, after quantization
        self.output_cycles = 0

        # === Layer Shape Information ===
        self.filters = 1
        self.filter_slots = 1  # filters rounded up to full filter sets, as the psum buffer stores them (conv)
        self.channels = 1
        self.padded_channels = 0
        self.input_shape = []
        self.kernel_shape = []
        self.output_shape = []
        self.kernel_size = []
        self.padding_x = 0  # zero columns/rows in front of the feature map
        self.padding_y = 0
        self.kernel_offset_x = 0
        self.kernel_offset_y = 0
        self.psum_x_add_up = 0  # columns read from the psum buffer per output row, see _read_clusters
        self.iact_last_x = 0  # last column/row of the iact sweep, padding included
        self.iact_last_y = 0
        self.kernel_per_pe_cluster = 1
        self.used_channels = 1
        self.channel_repetition = 4
        self.single_cluster_computation = 0
        self.iact_size_x = 1
        self.iact_size_y = 1
        self.psum_size_x = 1
        self.psum_size_y = 1

        # === Transmission Count Defaults ===
        self.iact_transmissions_pe = 1
        self.wght_transmissions_pe = 1
        self.psum_transmissions_pe = 1
        self.all_transmissions_of_pe = 1
        self.iact_transmissions_glb = 1
        self.wght_transmissions_glb = 1
        self.psum_transmissions_glb = 1
        self.psum_storage_cycles = 1
        self.needed_iact_transmissions = 1
        self.needed_wght_transmissions = 1
        self.needed_psum_transmissions = 1
        self.needed_total_transmissions = 1
        self.psum_delay = 0
        self.fully_connected = 0
        self.gemm_mode = 0
        self.store_in_psum = 0
        self.needed_wght_cycles = 1
        self.fsm_psum_limit = 1
        self.iact_x_pos_inc = 1
        self.iact_buffer_words_per_write = 12
        self.iact_words_per_compute = 0
        self.needed_cycles = 1
        self.trans_cycles_iact = 1
        self.trans_cycles_wght = 1
        self.trans_cycles_psum = 1
        self.iact_cycles_one_word_all_ram = 1
        self.iact_repetitions_per_write = 0
        self.psum_output_words = 1
        self.wght_cycles_one_word_all_ram = 0
        self.iact_glb_writing_cycles = 0
        self.concat_limit = 0

        # === Control Flags ===
        self.send_values_out = 1
        self.skipIact = 0
        self.skipWght = 0
        self.skipPsum = 0

        # === Computing Matrix and Mode ===
        self.computing_mx = 0
        self.data_mode = 0
        self.iact_x_per_cluster = 0
        self.iact_x_add_up = 0
        self.y_lines_per_calculation = 1
        self.iact_x_line_repetitions = 1
        self.iact_rotation = 0          # 1: the rows of a package take turns in sending the iacts
        self.iact_rotation_rows = 1     # rows that take turns per part of a row (used_Y_cluster, else 1)
        self.psum_rotation = 0          # 1: the rows of a package take turns in storing the results
        self.psum_rotation_rows = 1     # rows that take turns per output row (used_Y_cluster, else 1)
        self.iact_group_rows = 1        # rows that take turns per channel group (used_Y_cluster, else 1)
        self.different_kernels_per_calculation = 1
        self.channel_div_trans = 0

        # === FPGA-Specific Parameters ===
        self.quantize = [[0, 0] for _ in range(params.QUANT_AMOUNT)]
        self.offset = [0] * params.QUANT_AMOUNT
        self.quant_factors_exceeded = False  # more different factors than QUANT_AMOUNT

        # === Programmable Address Generation Unit ===
        # One entry per nested loop, innermost loop first. Loops with limit 0 run once; pagu_registers
        # removes them, so the lists may have more entries than the hardware has levels.
        self.iact_read_limit = [0]
        self.iact_read_inc = [0]
        self.iact_write_limit = [0]
        self.iact_write_inc = [0]
        self.psum_pagu_limit = [0]
        self.psum_pagu_addr_inc = [0]
        self.psum_pagu_cluster_inc = [0]

        self.needed_cluster_rows = 0
        self.needed_clusters     = 0

        # === Layer Type Detection and Dispatch ===
        name = layer.name
        if "depthwise_conv2d" in name:
            logger.debug("Depthwise Convolution Layer")
            self.write_convdw_layer(layer_parameters, layer, params)

        elif "conv2d" in name:
            logger.debug("2D Convolution Layer")
            self.write_conv2d_layer(layer_parameters, layer, params)

        elif "dense" in name:
            logger.debug("Dense Layer")
            self.write_dense_layer(layer_parameters, layer, params)

        elif "gemm" in name or "matmul" in name:
            logger.debug("GEMM Layer (output-stationary)")
            self.write_gemm_layer(layer_parameters, layer, params)

        elif "add" in name:
            logger.debug("Adding Layer")
            self.output_shape = layer.output.shape
            self.use_layer_on_hw = False

        elif "concat" in name:
            logger.debug("Concat Layer")
            self.output_shape = layer.output.shape
            self.use_layer_on_hw = False

        elif "input" in name:
            logger.debug("Input Layer")
            self.use_layer_on_hw = False

        else:
            logger.debug("Layer type for %s not supported.", name)
            raise ValueError(f"Layer type for '{name}' not supported.")

    def __repr__(self):
        return (
            f"LayerParameters(name={self.layer_name!r}, hw={self.use_layer_on_hw}, "
            f"in={tuple(self.input_shape)}, out={tuple(self.output_shape)}, "
            f"PEs={self.used_PEs_X}x{self.used_PEs_Y}, refreshes={self.Used_refreshes})"
        )

    def _get_prev_output_slot(self, prev_name):
        """Return the output storage slot index used by a preceding layer."""
        prev_next = self.rel_layers["Next_Layer"][prev_name]
        if len(prev_next) > 1:
            return prev_next.index(self.layer_name)
        prev_prev_list = self.rel_layers["Previous_Layer"].get(prev_name, [])
        if prev_prev_list and "input_layer" not in prev_prev_list[0]:
            prev_prev = prev_prev_list[0]
            siblings = self.rel_layers["Next_Layer"][prev_prev]
            if len(siblings) > 1:
                return siblings.index(prev_name)
        return 0

    def check_for_multiple_lines_per_computation(self, params):
        """Determine how many Y lines and kernels can be processed simultaneously."""
        self.used_PEs_Y = self.kernel_size[0] * self.kernel_per_pe_cluster
        self.calculate_used_Y_cluster(params)
        usable_pes = params.PEs_X * self.available_X_Cluster_Packages

        if math.ceil(self.output_shape[1] / params.PEs_X) >= math.ceil(usable_pes / params.PEs_X):
            self.iact_x_line_repetitions = math.ceil(self.output_shape[1] / usable_pes)
            self.different_kernels_per_calculation = 1
        else:
            self.iact_x_line_repetitions = 1
            aligned_psum_x = math.ceil(self.psum_size_x / params.NUM_GLB_PSUM) * params.NUM_GLB_PSUM
            kernels = usable_pes // aligned_psum_x
            if kernels == 3:
                kernels = 2
            elif kernels >= 4:
                kernels = 4 * (kernels // 4)
            self.different_kernels_per_calculation = min(kernels, math.ceil(self.filters / 4))
            if self.different_kernels_per_calculation == 3 and (
                self.rel_layers["Next_Layer"][self.layer_name] or self._wants_quantized_output(params)
            ):
                # The quantizers read filter pairs, the PAGU cannot pair up 3 kernels.
                self.different_kernels_per_calculation = 2
            # Currently disabled - process one Y line at a time
        self._set_iact_rotation(params)

    def _set_iact_rotation(self, params):
        """Let the cluster rows of a package take turns in sending the iacts.

        Without rotation the first row of a package sends all iacts and the iact_stream_constructors of
        the other rows hold a copy that is never read. With rotation row k of a package stores only the
        parts k, k + n, k + 2n, ... of every row (n = used_Y_cluster) and sends them, the routers pass them
        on to the other rows. The parts of a row are rounded up to a multiple of n; the extra columns are
        computed and dropped like the other columns beyond psum_size_x. n must be a power of two.
        With one part per row the rows take turns per channel group instead (_set_iact_group_rotation).
        IACT_ROTATION=0 (environment) switches it off.
        """
        self.iact_rotation = int(self._rotation_possible(params) and self.iact_x_line_repetitions > 1)
        self.iact_rotation_rows = self.used_Y_cluster if self.iact_rotation else 1
        if self.iact_rotation:
            n = self.used_Y_cluster
            self.iact_x_line_repetitions = math.ceil(self.iact_x_line_repetitions / n) * n

    def _set_psum_rotation(self, params, allowed=True):
        """Let the cluster rows of a package take turns in storing the results.

        Without rotation only the psum buffer of the first row of a package holds biases and results.
        With rotation row k of a package (n = used_Y_cluster rows) stores the output steps k, k + n, ...
        (an output step is one output row, or one x block of it), so a psum buffer holds only every n-th
        step. All rows use the same addresses: step s is at address (s // n) * psum addresses per step.
        The number of steps must be a multiple of n. Not with tiles along the output rows.
        Needs the hardware for it (PSUM_ROTATION, see open_eye_parameters.py).
        """
        n = self.used_Y_cluster
        steps = int(self.psum_buffer_rows) * int(self.iact_x_line_repetitions)
        self.psum_rotation = int(
            allowed
            and params.PSUM_ROTATION
            and params.SERIAL
            and params.Clusters_Y > 1
            and n > 1
            and (n & (n - 1)) == 0
            and "depthwise" not in self.layer_name
            and not self.fully_connected
            and not self.gemm_mode
            and self.tile is None
            and steps % n == 0
        )
        self.psum_rotation_rows = n if self.psum_rotation else 1

    def _without_psum_rotation(self, params):
        """Switch the psum rotation off after the read-out values were computed (tiles along the rows,
        or one psum PAGU level too few for the loop over the rows of a package)."""
        self._set_psum_rotation(params, allowed=False)
        self.output_cycles *= self.used_Y_cluster
        self.psum_output_words = int(
            (self.output_cycles * self.filter_slots * params.Clusters * params.NUM_GLB_PSUM) / math.ceil(params.DMA_BITWIDTH / 32)
        )
        self.get_pagu_values(params)
        if "depthwise" not in self.layer_name or self._wants_quantized_output(params):
            self._set_quantized_readout(params)

    def psum_steps(self, rows):
        """Output steps (output row, x block) that one psum buffer holds for `rows` output rows."""
        return int(rows) * int(self.iact_x_line_repetitions) // self.psum_rotation_rows

    def _rotation_possible(self, params):
        n = self.used_Y_cluster
        return (
            int(os.getenv("IACT_ROTATION") or 1) != 0
            and params.Clusters_Y > 1
            and n > 1
            and (n & (n - 1)) == 0
            and "depthwise" not in self.layer_name
        )

    def _set_iact_group_rotation(self, params):
        """Let the cluster rows of a package take turns per channel group if a row has only one part.

        Row k of a package stores only the channel groups k, k + n, k + 2n, ... (n = used_Y_cluster) and
        sends them. The hardware takes this mode if iact_rotation is set and iact_x_line_repetitions is 1.
        The number of channel groups must be a multiple of n.
        """
        n = self.used_Y_cluster
        if (
            not self.iact_rotation
            and self.iact_x_line_repetitions == 1
            and self._rotation_possible(params)
            and self.diff_iact_layer % n == 0
        ):
            self.iact_rotation = 1
            self.iact_group_rows = n

    def stored_channel_groups(self):
        """Channel groups stored in one iact_stream_constructor."""
        return self.diff_iact_layer // self.iact_group_rows

    def calculate_used_Y_cluster(self, params):
        """Calculate the cluster rows per kernel (a package) and the number of packages.

        Cluster rows that do not fill a whole package stay unused, e.g. the last of
        three rows with a 5x5 kernel and 3 PE rows per cluster.
        """
        self.used_Y_cluster = math.ceil(self.used_PEs_Y / params.PEs_Y)
        self.Y_Cluster_Packages = params.Clusters_Y // self.used_Y_cluster
        if self.Y_Cluster_Packages == 0:
            raise ValueError(
                f"Layer '{self.layer_name}': a {self.kernel_size[0]}x{self.kernel_size[1]} kernel needs "
                f"{self.used_PEs_Y} PE rows, i.e. CLUSTER_ROWS >= {self.used_Y_cluster} with {params.PEs_Y} PE rows "
                f"per cluster, but CLUSTER_ROWS={params.Clusters_Y}."
            )
        self.available_X_Cluster_Packages = self.Y_Cluster_Packages * params.Clusters_X

    def calculate_total_computations(self):
        """Calculate the total number of spatial output positions for the convolution."""
        if self.padding == "same":
            self.calc_X = self.input_shape[1]
            self.calc_Y = self.input_shape[2]
        else:
            self.calc_X = self.input_shape[1] - self.kernel_size[0] + 1
            self.calc_Y = self.input_shape[2] - self.kernel_size[1] + 1
        self.total_computations = self.calc_X * self.calc_Y

    def calculate_iact_transmissions(self, params):
        """Calculate the number of activation write operations needed per computation."""
        total_iact_width = (
            (params.PEs_X - 1) * self.strideX * self.kernel_per_pe_cluster
            + (self.kernel_size[1] * self.kernel_per_pe_cluster)
        )
        self.needed_Iact_writes = math.ceil(total_iact_width / params.NUM_GLB_IACT)

    def calculate_computing_matrix(self, params):
        """Generate a 4D binary matrix [clx][cly][pey][pex] indicating which PEs are active."""
        kernel_h = self.kernel_size[0]
        kernel_w = self.kernel_size[1]
        pes_x = params.PEs_X
        pes_y = params.PEs_Y
        clusters_x = params.Clusters_X
        clusters_y = params.Clusters_Y

        if not (kernel_h <= params.Iacts_per_PE and kernel_w <= pes_y * clusters_y):
            logger.error("Can't fit model, kernel size must be adjusted.")
            raise ValueError("Can't fit model, kernel size must be adjusted.")

        # === MASKING PHASE 1: Handle non-aligned output width ===
        # A kernel wider than PEs_Y spans used_Y_cluster cluster rows (one package). These rows
        # compute the same output columns, so the output width is spread over packages, not rows.
        packages_y = self.Y_Cluster_Packages
        self.needed_cluster_rows = math.ceil(self.psum_size_x / (clusters_x * pes_x))
        self.needed_clusters     = math.ceil(self.psum_size_x / pes_x)
        if self.different_kernels_per_calculation > 1 and "depthwise" not in self.layer_name:
            # Clusters per kernel computed in parallel: the hardware feeds whole cluster
            # rows per kernel; narrow outputs let several kernels share one row.
            # Weight, bias and psum read-out mapping rely on the same split.
            self.reserved_clusters = min(
                clusters_x * self.needed_cluster_rows,
                self.available_X_Cluster_Packages // self.different_kernels_per_calculation,
            )
        else:
            self.reserved_clusters = self.needed_clusters + (self.needed_clusters % clusters_x)
        if packages_y >= self.needed_cluster_rows:
            total_x_slots = self.needed_clusters * pes_x
            self.psum_add_up = (total_x_slots - (self.output_shape[1] % total_x_slots)) % total_x_slots
            self.add_up = self.psum_add_up * self.strideX
            # Always a multiple of the stride, also if iact_size_x is none.
            self.iact_x_add_up = (self.psum_size_x + self.psum_add_up) * self.strideX
        else:
            needed_cycles = math.ceil(self.needed_cluster_rows / packages_y)
            if self.iact_rotation_rows > 1:
                needed_cycles = self.iact_x_line_repetitions  # rounded up to a multiple of the rows of a package
            total_x_slots = pes_x * self.needed_clusters * needed_cycles
            self.psum_add_up = (total_x_slots - (self.psum_size_x % total_x_slots)) % total_x_slots
            self.needed_clusters = clusters_x * packages_y
            self.add_up = self.psum_add_up * self.strideX
            self.iact_x_add_up = pes_x * self.needed_clusters * needed_cycles * self.strideX


        # === MASKING PHASE 2 & 3: Single-pass active PE construction ===
        x_values_per_cycle = pes_x * self.reserved_clusters * self.different_kernels_per_calculation
        kernel_h_total = kernel_h * self.kernel_per_pe_cluster
        used_y_cl = self.used_Y_cluster
        row_stride_x = pes_x * clusters_x

        self.computing_mx = [
            [
                [
                    [
                        1
                        if (
                            (x_cluster * pes_x + (y_cluster // used_y_cl) * row_stride_x + x_pe)
                            < x_values_per_cycle
                            and (1 + y_pe + (y_cluster % used_y_cl) * pes_y) <= kernel_h_total
                            and y_cluster // used_y_cl < packages_y
                        )
                        else 0
                        for x_pe in range(pes_x)
                    ]
                    for y_pe in range(pes_y)
                ]
                for y_cluster in range(clusters_y)
            ]
            for x_cluster in range(clusters_x)
        ]

    def output_logger(self):
        """Log computed parameters when DEBUG logging is enabled."""
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug("Refreshes: %s", self.Used_refreshes)
        logger.debug("Used complete new descriptions: %s", self.Used_refreshes)
        logger.debug("self.used_channels : %s", self.used_channels)
        logger.debug("layer_params.needed_Iact_writes : %s", self.needed_Iact_writes)
        logger.debug("Used_refreshes : %s", self.Used_refreshes)
        logger.debug("layer_params.needed_psum_transmissions : %s", self.needed_psum_transmissions)
        logger.debug("Needed transmissions IACT PE : %s", self.iact_transmissions_pe)
        logger.debug("Needed transmissions WGHT PE : %s", self.wght_transmissions_pe)
        logger.debug("Needed transmissions PSUM PE : %s", self.psum_transmissions_pe)
        logger.debug("Needed transmissions IACT    : %s", self.needed_iact_transmissions)
        logger.debug("Needed transmissions WGHT    : %s", self.needed_wght_transmissions)
        logger.debug("Needed transmissions PSUM    : %s", self.needed_psum_transmissions)
        logger.debug("Needed transmissions TOTAL   : %s", self.needed_total_transmissions)

    def read_data_from_layer(self, layer):
        """Extract shape and configuration parameters from a Keras Conv2D/DW layer."""
        self.fully_connected = 0

        self.input_shape = layer.input.shape
        self.kernel_shape = layer.kernel.shape
        self.output_shape = layer.output.shape
        self.kernel_size = layer.kernel_size

        self.iact_size_x = self.input_shape[1]
        self.iact_size_y = self.input_shape[2]
        self.psum_size_x = self.output_shape[1]
        self.psum_size_y = self.output_shape[2]
        self.channels = self.input_shape[3]
        self.filters = getattr(layer, "filters", self.channels)

        self.padding = getattr(layer, "padding", "same")
        if self.padding == "same":
            self.padding_x = self._padding_before(self.iact_size_x, self.kernel_size[0], layer.strides[0])
            self.padding_y = self._padding_before(self.iact_size_y, self.kernel_size[1], layer.strides[1])
        # padding_y is 0 for later tiles, kernel_offset_y always belongs to the whole layer.
        self.kernel_offset_x, self.kernel_offset_y = self.padding_x, self.padding_y
        self.strideX = layer.strides[0]
        self.strideY = layer.strides[1]

        if hasattr(layer, "store_in_psum"):
            self.store_in_psum = layer.store_in_psum
        if hasattr(layer, "skip_psum"):
            self.skipPsum = layer.skip_psum

        self.prev_layers = self.rel_layers["Previous_Layer"][self.layer_name]
        self.next_layers = self.rel_layers["Next_Layer"][self.layer_name]

        if not self.prev_layers or "input_layer" in self.prev_layers[0]:
            # Without padding the last columns may not be covered by any kernel. The host does not send them.
            used_x = (self.psum_size_x - 1) * self.strideX + self.kernel_size[0] - self.padding_x
            self.iact_size_x = min(self.iact_size_x, used_x)
            self.input_shape = (self.input_shape[0], self.iact_size_x, *self.input_shape[2:])

        # 1. Determine input storage slot
        if not self.prev_layers or "input_layer" in self.prev_layers[0]:
            self.choose_iact_storage_input = 0
        elif len(self.prev_layers) > 1:
            self.choose_iact_storage_input = [
                self.rel_layers["Next_Layer"][prev].index(self.layer_name)
                if len(self.rel_layers["Next_Layer"][prev]) > 1
                else self._get_prev_output_slot(prev)
                for prev in self.prev_layers
            ]
        else:
            prev = self.prev_layers[0]
            prev_next = self.rel_layers["Next_Layer"][prev]
            if len(prev_next) > 1:
                self.choose_iact_storage_input = len(prev_next) - 1
            else:
                prev_prev = self.rel_layers["Previous_Layer"][prev][0]
                if len(self.rel_layers["Next_Layer"][prev_prev]) > 1:
                    self.choose_iact_storage_input = self.rel_layers["Next_Layer"][prev_prev].index(prev)
                else:
                    self.choose_iact_storage_input = 0

        # 2. Determine output storage slot
        if len(self.next_layers) > 1:
            self.choose_iact_storage_output = len(self.next_layers) - 1
        elif self.prev_layers and "input_layer" not in self.prev_layers[0]:
            prev = self.prev_layers[0]
            siblings = self.rel_layers["Next_Layer"][prev]
            self.choose_iact_storage_output = siblings.index(self.layer_name) if len(siblings) > 1 else 0
        else:
            self.choose_iact_storage_output = 0

        # Activations that are stored alone start in part 0 and may use the whole buffer.
        shared_inputs, shared_outputs = self.rel_layers.get("Shared_Iacts", ((), ()))
        if self.layer_name not in shared_inputs and not isinstance(self.choose_iact_storage_input, list):
            self.choose_iact_storage_input = 0
        if self.layer_name not in shared_outputs:
            self.choose_iact_storage_output = 0

        # 3. Quantization parameters
        num_q = min(self.filters, len(self.quantize))
        if hasattr(layer, "quantization_factor"):
            q_factors = layer.quantization_factor
            for f in range(num_q):
                self.quantize[f][0] = q_factors[f][0]
                self.quantize[f][1] = q_factors[f][1]
            self.quant_factors_exceeded = any(
                tuple(q_factors[f][:2]) != tuple(q_factors[f % num_q][:2]) for f in range(self.filters)
            )
        else:
            is_depthwise = "depthwise" in self.layer_name
            if is_depthwise:
                num_macs = self.kernel_size[0] * self.kernel_size[1]
            else:
                num_macs = self.kernel_size[0] * self.kernel_size[1] * self.channels

            default_shift = self._compute_dynamic_shift(num_macs)
            for f in range(num_q):
                self.quantize[f] = self._default_quantization(f, default_shift)

    def _default_quantization(self, f, shift):
        """[factor, shift] of filter f for layers without own factors.

        OPENEYE_VARY_QUANT gives every filter another factor (0.5 to 8) to test the assignment
        of the factors to the filters and the saturation.
        """
        if not os.environ.get("OPENEYE_VARY_QUANT") or ("depthwise" in self.layer_name and self.rel_layers["Next_Layer"][self.layer_name]):
            return [1, shift]
        factor = 0.5 + 7.5 * ((f * 5 + f // 256) % 16) / 15  # must not repeat after 256 filters
        return [int(factor * (1 << 16)) + f, shift + 16]

    @staticmethod
    def _padding_before(size, kernel, stride):
        """Zeros in front of the feature map for padding "same": like Keras, the smaller half."""
        return max((math.ceil(size / stride) - 1) * stride + kernel - size, 0) // 2

    def _wants_quantized_output(self, params):
        """Whether this layer sends its results to the host and does that quantized."""
        has_next = bool(self.rel_layers["Next_Layer"][self.layer_name])
        if not params.SERIAL or not (self.output_to_host if has_next else params.QUANTIZE_OUTPUT or self.max_pooling):
            return False
        return True

    def _set_quantized_readout(self, params):
        """Read-out of the psum buffer through the quantizers (next layer or quantized output).

        The PAGU reads one filter pair after the other, so the factor changes after
        quant_filter_cycles cycles. The results have the layout of the iact buffer.
        """
        to_next_layer = bool(self.rel_layers["Next_Layer"][self.layer_name]) and not self.output_to_host
        self.quantize_output = int(self._wants_quantized_output(params))
        if not (to_next_layer or self.quantize_output):
            return

        if self.fully_connected:
            self.quant_filter_cycles = 2
            self.fsm_psum_limit = self.filters + 12
            values = self.filters
        else:
            pairs = math.ceil(self.filters / 2)
            size_x, size_y = self.result_size()
            self.quant_filter_cycles = 2 * self._read_clusters(params) * self.iact_x_line_repetitions * self.psum_size_y
            self.fsm_psum_limit = pairs * self.quant_filter_cycles + 11
            values = 2 * pairs * size_x * size_y

        # Filters beyond QUANT_AMOUNT reuse the factors from the start.
        amount = len(self.quantize)
        if self.filters > amount and self.quant_factors_exceeded:
            raise ValueError(
                f"Layer '{self.layer_name}' has different quantization factors for {self.filters} filters, "
                f"QUANT_AMOUNT={amount} is too small."
            )
        if self.quantize_output:
            self.send_values_out = 0
            self.psum_output_words = math.ceil(values * params.IACT_Bitwidth / params.DMA_BITWIDTH)

    def result_size(self):
        """(x, y) size of the quantized results, i.e. after pooling, of the layer or tile."""
        size = (int(self.psum_size_x), int(self.psum_size_y)) if self.use_layer_on_hw else tuple(self.output_shape[1:3])
        return tuple(s // 2 for s in size) if self.max_pooling else size

    def _check_pooling(self, params):
        """Raise an error if the hardware cannot pool the results of this layer."""
        if not self.max_pooling:
            return
        if not params.SERIAL or not params.MAX_POOLING:
            raise ValueError(f"Layer '{self.layer_name}' is followed by max pooling, but the hardware has none (MAX_POOLING=0).")
        if self.psum_size_x > 2 << POOL_LINE_ADDR:
            raise ValueError(f"Layer '{self.layer_name}': max pooling supports at most {2 << POOL_LINE_ADDR} pixels per row.")
        if not self.rel_layers["Next_Layer"][self.layer_name] and not params.QUANTIZE_OUTPUT and self.tile is None:
            logger.info("Layer '%s' ends with pooling, its output is quantized (8 bit).", self.layer_name)

    def choose_iact_location(self):
        """Configure activation storage and data flow flags based on layer position."""
        self.send_values_out = 1 if len(self.rel_layers["Next_Layer"][self.layer_name]) == 0 else 0
        self.skipIact = int(not self._input_from_host())

    def _input_from_host(self):
        """Whether the activations come from the host: first layer or the previous layer sends its results there."""
        prev_layers = self.rel_layers["Previous_Layer"][self.layer_name]
        host_output = self.rel_layers.get("Host_Output", ())
        return prev_layers == ["input_layer"] or (bool(prev_layers) and all(p in host_output for p in prev_layers))

    def _compute_dynamic_shift(self, num_accumulations: int, base_shift: int = 7, safety_exp: float = 0.25) -> int:
        """Compute a safe right-shift factor based on the number of MAC accumulations.

        Args:
            num_accumulations: Number of products summed for a single output activation.
            base_shift: Baseline right-shift for a single multiplication (default: 7 -> /128).
            safety_exp: Scaling exponent in [0.5, 1.0]. 0.5 scales with sqrt(N) (variance-preserving),
                        1.0 scales linearly with N (strict worst-case overflow protection).
        """
        n = max(1, int(num_accumulations))
        dynamic_shift = base_shift + math.ceil(safety_exp * math.log2(n))
        return max(0, dynamic_shift)

    def calculate_used_channels(self, params):
        """Calculate how many input channels are processed per iteration."""
        if 2 * self.kernel_size[0] <= params.PEs_Y:
            temp = math.ceil(self.channels / self.kernel_per_pe_cluster)
            capacity = params.Iacts_per_PE if self.kernel_size[0] >= 2 else params.Iacts_Addr_per_PE
            divisor = math.ceil(temp / capacity)
            self.used_channels = math.ceil(temp / divisor)
        else:
            raw_channels = 16 // self.kernel_size[1]
            assert raw_channels > 0, "Kernel width exceeds channel capacity"
            self.used_channels = 1 << (raw_channels.bit_length() - 1)

        self.used_channels = min(self.channels, self.used_channels, 8)
        if self.used_channels > 1 and "depthwise" not in self.layer_name:
            # The iact buffer stores channels in pairs, so an odd count is padded by one.
            self.used_channels += self.used_channels % 2
        self.channel_div_trans = math.ceil(self.used_channels / params.MAX_CHANNELS_IACT_GLB)
        self.cont_iact_channels_glb = min(self.used_channels, params.MAX_CHANNELS_IACT_GLB)

    def calculate_needed_refreshes_mx(self, params):
        """Generate a matrix of refresh cycle counts [delta, start, end] per transmission iteration."""
        if params.SERIAL == 1:
            self.needed_total_transmissions = 1
            self.needed_refreshes_mx = [[self.Used_refreshes, 0, self.Used_refreshes]]
        else:
            total = (
                self.needed_psum_transmissions
                * self.needed_wght_transmissions
                * self.needed_iact_transmissions
            )
            self.needed_total_transmissions = total
            used_y_cl = self.used_Y_cluster
            used_ref = self.Used_refreshes
            step_div = self.iact_transmissions_pe * self.needed_wght_transmissions

            mx = []
            for rep in range(total):
                block = rep // step_div
                end_ref = math.floor(((block + 1) / total) * used_ref)
                end_ref -= end_ref % used_y_cl

                start_ref = math.floor((block / total) * used_ref)
                start_ref -= start_ref % used_y_cl

                mx.append([end_ref - start_ref, start_ref, end_ref])
            self.needed_refreshes_mx = mx

        self.needed_cycles = self.Used_refreshes

    def calculate_used_refreshes(self, params):
        """Calculate total number of refresh cycles needed to execute this layer."""
        pes_per_line = (self.available_X_Cluster_Packages // self.different_kernels_per_calculation) * params.PEs_X
        parts_per_row = math.ceil(self.output_shape[1] / pes_per_line)
        if self.iact_rotation_rows > 1:
            parts_per_row = self.iact_x_line_repetitions  # rounded up to a multiple of the rows of a package
        spatial_refreshes = math.ceil(self.output_shape[2] * parts_per_row)
        filter_passes = math.ceil(math.ceil(self.filters / self.different_kernels_per_calculation) / self.used_psum_per_PE)
        self.Used_refreshes = math.ceil(self.iact_transmissions_pe * spatial_refreshes * filter_passes)

    def calculate_single_cluster_computation(self, params):
        """Determine if layer can use single-cluster optimization mode in parallel mode."""
        if params.SERIAL == 0:
            if self.output_shape[1] <= 8:
                self.single_cluster_computation = 2
            if self.output_shape[1] <= 4:
                self.single_cluster_computation = 1

    def calculate_pe_transmissions(self, params):
        """Calculate transmission iterations needed at the PE level for IACT/WGHT/PSUM."""
        self.iact_transmissions_pe = math.ceil(self.diff_iact_layer / self.kernel_per_pe_cluster)

        if ((self.filters * self.used_iact_per_PE) // self.different_kernels_per_calculation) <= params.Wghts_per_PE:
            if self.filters // self.different_kernels_per_calculation <= 32:
                self.used_psum_per_PE = math.ceil(self.filters / self.different_kernels_per_calculation)
                self.wght_transmissions_pe = math.ceil(
                    self.channels / (self.used_channels * self.kernel_per_pe_cluster)
                )
            else:
                self.used_psum_per_PE = 32
                self.wght_transmissions_pe = math.ceil(self.channels / self.channel_div_trans)
            self.used_wght_per_PE = self.used_psum_per_PE * self.used_iact_per_PE
        else:
            capacity = 160 if self.kernel_size[0] == 5 else 128 if self.kernel_size[0] == 1 else params.Wghts_per_PE
            wght_factor = math.ceil((self.filters * self.used_iact_per_PE) / capacity)
            self.used_wght_per_PE = math.ceil(self.filters / wght_factor) * self.used_iact_per_PE
            self.used_psum_per_PE = math.ceil(self.filters / wght_factor)
            self.wght_transmissions_pe = (
                math.ceil(self.channels / (self.used_channels * self.kernel_per_pe_cluster))
                * math.ceil(
                    self.filters
                    * self.used_iact_per_PE
                    / self.used_wght_per_PE
                    / self.different_kernels_per_calculation
                )
            )

        if math.ceil(self.used_iact_per_PE / self.used_wght_per_PE) <= params.Psums_per_PE:
            self.psum_transmissions_pe = 1
        else:
            self.psum_transmissions_pe = math.ceil(self.filters / params.Psums_per_PE)
            logger.debug("Error Code 5, Overused PSUM per PE, not implemented flow yet")

        self.all_transmissions_of_pe = (
            self.iact_transmissions_pe * self.wght_transmissions_pe * self.psum_transmissions_pe
        )

    def calculate_glb_transmissions(self, params):
        """Calculate transmission iterations needed at the Global Buffer (GLB) level."""
        self.psum_transmissions_glb = math.ceil(
            (
                (
                    math.ceil(self.output_shape[1] / params.NUM_GLB_PSUM)
                    * self.output_shape[2]
                    * math.ceil(self.output_shape[3] / self.wght_transmissions_pe)
                )
                / params.Clusters_X
                / 2
                / params.Clusters_Y
            )
            / self.psum_transmissions_pe
            / self.wght_transmissions_pe
            / params.Psum_Mem_Addr_Words
        )
        self.wght_transmissions_glb = 1

        self.needed_psum_transmissions = self.psum_transmissions_pe * self.psum_transmissions_glb
        self.needed_wght_transmissions = self.wght_transmissions_pe * self.wght_transmissions_glb

        if params.SERIAL == 1:
            self.iact_transmissions_glb = 1
        else:
            words_per_pass = (
                math.ceil(self.channel_div_trans * self.kernel_size[0])
                + math.ceil((self.used_channels + 1) / 6)
            ) * self.needed_Iact_writes
            self.iact_transmissions_glb = math.ceil(
                math.ceil(
                    self.Used_refreshes
                    / self.wght_transmissions_pe
                    / self.needed_psum_transmissions
                    / self.iact_transmissions_pe
                )
                / math.floor(params.Iact_Mem_Addr_Words / words_per_pass)
            )

        self.needed_iact_transmissions = self.iact_transmissions_pe * self.iact_transmissions_glb

    def get_pagu_values(self, params):
        """Configure Programmable Address Generation Unit (PAGU) limits and increments."""
        is_depthwise = "depthwise" in self.layer_name

        # === IACT Read PAGU ===
        repeat_inc = self.channel_div_trans * params.NUM_GLB_PSUM * self.strideX
        if self.Y_Cluster_Packages != 1 or params.Clusters_X != 1 or self.iact_rotation_rows > 1:
            repeat_inc = self.channel_div_trans * self.needed_Iact_writes * params.NUM_GLB_IACT
            cluster_span = (params.Clusters_X * self.Y_Cluster_Packages * self.iact_rotation_rows) - 1
            if cluster_span * (params.NUM_GLB_PSUM * self.strideX) < self.kernel_shape[0] - 1:
                repeat_inc += cluster_span * ((params.NUM_GLB_PSUM + 1) * self.strideX) - self.kernel_shape[0]
        # With rotation over channel groups a row stores and reads only its own groups.
        groups = self.stored_channel_groups()
        channel_words = math.ceil(self.iact_buffer_words_per_write / groups)
        self._set_loops(
            ("iact_read_limit", "iact_read_inc"),
            ((self.channel_div_trans * self.needed_Iact_writes) - 1, self.iact_repetitions_per_write),  # one computation
            (groups - 1, channel_words),                                                              # channel groups
            (0 if is_depthwise else self.needed_wght_cycles - 1, 0),                                  # filter sets
            (self.iact_x_line_repetitions // self.iact_rotation_rows - 1, repeat_inc),                # parts of a row
            (self.psum_size_y - 1, self.iact_repetitions_per_write * self.strideY),                   # output rows
        )

        # === IACT Write PAGU ===
        self._set_loops(
            ("iact_write_limit", "iact_write_inc"),
            (
                math.ceil(self.iact_buffer_words_per_write / self.channel_div_trans / groups) - 1,
                self.channel_div_trans,
            ),
            (self.channel_div_trans - 1, 1),
            (groups - 1, channel_words),
        )

        self._set_psum_pagu(params)

    def _set_loops(self, names, *loops):
        """Set the lists of a PAGU from its loops (limit, increment, ...), innermost loop first."""
        for name, values in zip(names, zip(*loops)):
            setattr(self, name, list(values))

    def _compact_loops(self, name, levels, limit, *increments, keep=0):
        """Remove the loops with limit 0 and move the others to the lowest levels of a PAGU.

        A loop that runs once does not change the sequence of addresses. The first `keep` loops
        always stay. Raises a ValueError if the hardware has too few levels for the rest.
        """
        used = [level for level, value in enumerate(limit) if value != 0 or level < keep]
        if len(used) > levels:
            raise ValueError(
                f"Layer '{self.layer_name}': the {name} PAGU needs {len(used)} nested loops (limits "
                f"{[int(limit[level]) for level in used]}), but the hardware has only {levels} levels. "
                f"Increase PAGU_LEVELS_{name}."
            )
        return [[int(values[level]) for level in used] for values in (limit, *increments)]

    def pagu_registers(self, params):
        """Values of the PAGU registers in regmap.yaml: only loops that run more than once."""
        # Level 0 is the loop within a computation, the hardware treats it in its own way.
        read_limit, read_inc = self._compact_loops(
            "IACT_READ", params.PAGU_LEVELS_IACT_READ, self.iact_read_limit, self.iact_read_inc, keep=1)
        write_limit, write_inc = self._compact_loops(
            "IACT_WRITE", params.PAGU_LEVELS_IACT_WRITE, self.iact_write_limit, self.iact_write_inc)
        psum_limit, addr_inc, cluster_inc = self._compact_loops(
            "PSUM", params.PAGU_LEVELS_PSUM, self.psum_pagu_limit, self.psum_pagu_addr_inc, self.psum_pagu_cluster_inc)
        addr_bits = params.BUFFER_WIDTH_PSUM
        return {
            "iact_read_limit": read_limit,
            "iact_read_inc": read_inc,
            "iact_write_limit": write_limit,
            "iact_write_inc": write_inc,
            "psum_pagu_limit": psum_limit,
            # The psum PAGU counts the address and, in the bits above it, the cluster.
            "psum_pagu_inc": [
                cluster << addr_bits | addr % (1 << addr_bits) for addr, cluster in zip(addr_inc, cluster_inc)
            ],
        }

    def _read_clusters(self, params):
        """Cluster packages read from the psum buffer per output row and pass."""
        if self.used_Y_cluster > 1 and self.needed_clusters > params.Clusters_X:
            return math.ceil(self.needed_clusters / params.Clusters_X) * params.Clusters_X
        return self.needed_clusters

    def _cluster_index(self, package, params):
        """Index of the first cluster of a package; a package spans used_Y_cluster cluster rows."""
        row, column = divmod(package, params.Clusters_X)
        return row * self.used_Y_cluster * params.Clusters_X + column

    def _set_psum_pagu(self, params):
        """Read order of the psum buffer for conv layers (see _set_quantized_readout)."""
        channel_group = 4 if "depthwise" in self.layer_name and not self._wants_quantized_output(params) else 2
        max_channels = min(self.different_kernels_per_calculation, channel_group)
        kernels = self.different_kernels_per_calculation
        # Clusters that are read one after the other. With kernels that span several cluster rows only
        # the first row of a package holds results, so the PAGU needs a second loop to skip the others.
        # It always reads whole rows of packages, the hardware drops the columns beyond the output width.
        row_clusters = self.needed_clusters
        if self.used_Y_cluster > 1 and self.needed_clusters > params.Clusters_X:
            row_clusters = params.Clusters_X
        # Every loop adds its increment to the address and to the index of the cluster.
        self._set_loops(
            ("psum_pagu_limit", "psum_pagu_addr_inc", "psum_pagu_cluster_inc"),
            # kernels of a channel group that are in different clusters
            (max_channels - 1, 0, 0 if kernels == 1 else self._cluster_index(self.reserved_clusters, params)),
            # filters of a channel group that are in the same cluster
            (math.ceil(channel_group / max_channels) - 1, 1, 0),
            # clusters (packages) of a row of packages
            (row_clusters - 1, 0, 1),
            # rows of packages
            (math.ceil(self.needed_clusters / row_clusters) - 1, 0, self._cluster_index(row_clusters, params)),
            # rows of a package that take turns in storing the output rows (psum rotation)
            (self.psum_rotation_rows - 1, 0, params.Clusters_X),
            # output rows (with psum rotation: groups of psum_rotation_rows output rows)
            (
                self.psum_steps(self.psum_size_y) - 1,
                math.ceil(self.filter_slots / kernels),
                0,
            ),
            # groups of kernels that are computed at the same time
            (kernels // max_channels - 1, 0, self._cluster_index(max_channels * self.reserved_clusters, params)),
            # channel groups of a kernel
            (math.ceil(self.filters / channel_group) - 1, math.ceil(channel_group / max_channels), 0),
        )

    def calculate_transmission_cycles(self, params):
        """Calculate DMA transmission cycle counts for IACT, WGHT, and PSUM streams."""
        self.iact_cycles_one_word_all_ram = math.ceil(
            (params.IACT_RAM_CELLS * params.IACT_RAM_CELLS_WORD_BITWIDTH) / params.DMA_BITWIDTH
        )
        raw_iact_cycles = math.ceil(
            params.IACT_Bitwidth * self.iact_size_x * self.iact_size_y * max(self.channels, self.padded_channels) / params.DMA_BITWIDTH
        )
        missing_cycles = (
            self.iact_cycles_one_word_all_ram - (raw_iact_cycles % self.iact_cycles_one_word_all_ram)
        ) % self.iact_cycles_one_word_all_ram
        self.trans_cycles_iact = raw_iact_cycles + missing_cycles

        self.wght_cycles_one_word_all_ram = math.ceil(
            (params.Clusters * params.NUM_GLB_WGHT * params.WGHT_RAM_CELLS_WORD_BITWIDTH) / params.DMA_BITWIDTH
        )
        self.trans_cycles_wght = (
            self.needed_wght_transmissions
            * math.ceil(self.used_wght_per_PE / params.PARALLEL_MACS)
            * math.ceil(params.NUM_GLB_WGHT * params.Clusters * params.WGHT_Trans_Bitwidth / params.DMA_BITWIDTH)
        )

        psum_words_per_line = math.ceil(
            params.NUM_GLB_PSUM * (params.Clusters * params.DATA_PSUM_BITWIDTH / params.DMA_BITWIDTH)
        )
        self.trans_cycles_psum = self.filters * self.psum_size_y * self.iact_x_line_repetitions * psum_words_per_line

    def _write_conv_common(self, layer_parameters, layer, params, is_depthwise):
        """Shared parameter computation pipeline for Conv2D and Depthwise Conv2D layers."""
        # === Phase 1: Read layer configuration ===
        self.read_data_from_layer(layer)
        self.choose_iact_location()
        self._check_pooling(params)
        self.psum_buffer_rows = self.psum_size_y  # output rows in the psum buffer: all rows, also for a tile
        if self.tile is not None:
            self._set_tile_shape()

        # === Phase 2: Calculate computation requirements ===
        self.calculate_total_computations()
        self.check_for_multiple_lines_per_computation(params)
        self.calculate_single_cluster_computation(params)
        self.iact_x_per_cluster = self.strideX * params.NUM_GLB_PSUM

        # === Phase 3: Calculate PE allocation ===
        if math.floor(params.PEs_Y / self.kernel_size[0]) > 1:
            self.kernel_per_pe_cluster = 1  # Hardcoded to 1 kernel per cluster

        # === Phase 4: Calculate activation handling ===
        self.calculate_iact_transmissions(params)
        self.calculate_used_channels(params)
        self.used_iact_addr_per_PE = self.used_channels

        self.diff_iact_layer = math.ceil(self.input_shape[3] / self.used_channels)
        self._set_iact_group_rotation(params)
        if not is_depthwise:
            # Channels the hardware processes: always full groups of used_channels.
            self.padded_channels = self.diff_iact_layer * self.used_channels
        next_layers = self.rel_layers["Next_Layer"][self.layer_name]
        if next_layers:
            if is_depthwise:
                self.diff_iact_layer_next_layer = layer_parameters[next_layers[0]].used_channels
            else:
                self.diff_iact_layer_next_layer = 2

        self.used_iact_per_PE = self.kernel_size[1] * self.used_channels

        # === Phase 5: Calculate transmission requirements ===
        self.calculate_pe_transmissions(params)

        # === Phase 6: Calculate clustering and cycles ===
        self.calculate_used_Y_cluster(params)
        self.calculate_used_refreshes(params)
        self.calculate_computing_matrix(params)

        # The converter runs over all columns and rows that the kernel touches.
        x_size = self.iact_x_add_up - self.strideX + self.kernel_size[0]
        if self.tile is None:
            # It also has to read rows behind the last kernel, or they end up in the next channel group.
            y_size = max((self.psum_size_y - 1) * self.strideY + self.kernel_size[1], self.iact_size_y + self.padding_y)
        else:
            y_size = self.iact_size_y + 2 * self.padding_y
        self.psum_x_add_up = self._read_clusters(params) * params.PEs_X * self.iact_x_line_repetitions
        self.iact_last_x = x_size - self.padding_x - 1
        self.iact_last_y = y_size - self.padding_y - 1
        if self.iact_last_x < self.iact_size_x - 1:
            raise ValueError(
                f"Layer '{self.layer_name}': the last columns of the {self.iact_size_x} input columns are not used by any "
                f"kernel ({self.kernel_size[0]}x{self.kernel_size[1]}, stride {self.strideX}). This is only supported "
                "for the first layer."
            )
        self.iact_glb_writing_cycles = self.diff_iact_layer * y_size * x_size * self.channel_div_trans + 1
        if not is_depthwise and self.prev_layers and "concat" in self.prev_layers[0]:
            # The converter changes to the second branch after a full RAM word.
            branch_bytes = self.iact_size_x * self.iact_size_y * math.ceil(self.channels / 2)
            if branch_bytes % 8 or branch_bytes <= 8:
                raise ValueError(
                    f"Layer '{self.layer_name}': each concatenated input has {branch_bytes} activations "
                    f"({self.iact_size_x}x{self.iact_size_y}, {math.ceil(self.channels / 2)} channels); "
                    "the hardware needs a multiple of 8 and more than 8."
                )
            self.concat_limit = math.ceil((self.iact_size_x * self.iact_size_y * math.ceil(self.channels/2))/8) - 1

        # === Phase 7: Calculate timing parameters ===
        self.psum_delay = int(max((math.ceil(self.used_psum_per_PE) - 2) - (self.used_Y_cluster * params.PEs_Y * 2), 0))
        self.used_X_cluster = params.Clusters_X * self.Y_Cluster_Packages
        self.iact_addr_len = 1
        self.iact_data_len = math.ceil(
            self.used_iact_per_PE / (math.ceil(params.DMA_BITWIDTH / params.Clusters_X) / params.IACT_WOH_Bitwidth)
        )

        # === Phase 8: Calculate GLB transmissions ===
        self.calculate_glb_transmissions(params)

        self.used_wght_addr_per_PE = (
            math.ceil(self.kernel_size[0] * self.channels / self.kernel_per_pe_cluster / self.iact_transmissions_pe) + 2
        )
        if self.used_wght_addr_per_PE == (params.Wghts_Addr_per_PE + 1):
            self.used_wght_addr_per_PE -= 1

        self.psum_storage_cycles = self.diff_iact_layer

        wght_denom = self.used_channels if is_depthwise else self.used_psum_per_PE
        self.needed_wght_cycles = math.ceil(self.filters / (wght_denom * self.different_kernels_per_calculation))
        # The hardware always steps by full filter sets, also if the last one is only partly used.
        self.filter_slots = (
            self.filters
            if is_depthwise
            else self.needed_wght_cycles * self.used_psum_per_PE * self.different_kernels_per_calculation
        )

        psum_cycles = 2 if (params.Clusters_X * params.NUM_GLB_PSUM) == 4 else 1
        if next_layers:
            self.fsm_psum_limit = math.ceil(self.filters / 2) * self.psum_x_add_up * self.psum_size_y // 2 + 11
        else:
            self.fsm_psum_limit = (
                (
                    self.iact_x_add_up
                    * psum_cycles
                    * self.different_kernels_per_calculation
                    * self.needed_wght_cycles
                    * self.used_psum_per_PE
                    * self.iact_size_y
                )
                // 8
            ) + 12

        full_temp = self.needed_Iact_writes * self.channel_div_trans
        # Input columns that two neighboring parts stored in one iact_stream_constructor share. With
        # rotation a constructor stores every n-th part only.
        stored_parts = self.iact_x_line_repetitions // self.iact_rotation_rows
        dilation_pes = (self.kernel_shape[0] - self.strideX) - (
            (self.available_X_Cluster_Packages * self.iact_rotation_rows - 1) * params.NUM_GLB_PSUM * self.strideX
        )
        dilation_pes = max(0, dilation_pes) if is_depthwise else math.ceil(max(0, dilation_pes) / params.NUM_GLB_IACT)
        less_temp = full_temp - (dilation_pes * self.channel_div_trans)
        self.iact_repetitions_per_write = (stored_parts - 1) * less_temp + full_temp
        self.iact_buffer_words_per_write = (
            self.iact_repetitions_per_write * y_size * self.stored_channel_groups()
        )
        if self.tile is not None:
            # A tile may have no padding rows; the sweep in CONVERT_IACT covers exactly these rows.
            self.iact_buffer_words_per_write = (
                self.iact_repetitions_per_write
                * (self.iact_size_y + 2 * self.padding_y - self.strideY + 1)
                * self.stored_channel_groups()
            )
        if is_depthwise:
            self.iact_buffer_words_per_write *= params.NUM_GLB_IACT

        self.iact_x_pos_inc = self.strideX * (params.NUM_GLB_PSUM * (self.Y_Cluster_Packages * params.Clusters_X))
        self.iact_words_per_compute = ((self.needed_Iact_writes * self.kernel_size[1]) * self.used_channels) + 1

        self._set_psum_rotation(params)
        self.output_cycles = (
            math.ceil(self.calc_Y / self.strideY) * self.iact_x_line_repetitions
            / self.different_kernels_per_calculation / self.psum_rotation_rows
        )
        self.psum_output_words = int(
            (self.output_cycles * self.filter_slots * params.Clusters * params.NUM_GLB_PSUM) / math.ceil(params.DMA_BITWIDTH / 32)
        )
        if is_depthwise:
            self.used_wght_per_PE = self.used_iact_per_PE

        # === Phase 9: Finalize calculations ===
        self.calculate_transmission_cycles(params)
        self.calculate_needed_refreshes_mx(params)
        self.get_pagu_values(params)
        if self.psum_rotation and sum(1 for limit in self.psum_pagu_limit if limit) > params.PAGU_LEVELS_PSUM:
            # The rows of a package need one more loop of the psum PAGU than there are levels.
            self._without_psum_rotation(params)
        if not is_depthwise or self._wants_quantized_output(params):
            self._set_quantized_readout(params)
        if self.tile is None:
            self._split_into_tiles(
                params,
                None
                if is_depthwise
                else lambda shape: LayerParameters(
                    layer_parameters, layer, params, self.rel_layers, self.layer_number_in_model, tile=shape
                ),
            )
        self.output_logger()

    # === Tiling ===

    def for_transmission(self, layer_repetition):
        """Parameters of one transmission: the tile if the layer is tiled, else the layer itself."""
        return self.tiles[layer_repetition] if self.tiles else self

    def tile_fmap(self, fmap):
        """Cut the input rows of this tile and the used columns out of a [channel][x][y] feature map, zero padded."""
        fmap = np.asarray(fmap)
        if not self.fully_connected and fmap.ndim == 3:
            fmap = fmap[:, : self.iact_size_x]
        if self.tile is None:
            return fmap
        first, rows = self.tile_first_iact_row, self.iact_size_y
        start, stop = max(first, 0), min(first + rows, fmap.shape[2])
        return np.pad(fmap[:, :, start:stop], ((0, 0), (0, 0), (start - first, first + rows - stop)))

    def _set_tile_shape(self):
        """Reduce the layer shape read from the model to the rows of this tile.

        The hardware pads the top and the bottom of its input with the same number
        of rows. Only the first tile uses that. The others get their overlapping
        rows from the stream, including the zero rows below the image.
        """
        first_row, rows = self.tile
        padding = self.padding_y
        overlap = self.kernel_size[1] - 1
        if first_row == 0:
            self.iact_size_y = min(self.iact_size_y, rows + overlap - padding)
        else:
            self.tile_first_iact_row = first_row - padding
            self.iact_size_y = rows + overlap
            self.padding_y = 0
        self.psum_size_y = rows
        self.input_shape = (*self.input_shape[:2], self.iact_size_y, self.input_shape[3])
        self.output_shape = (*self.output_shape[:2], rows, self.output_shape[3])

    def _iact_rows_in_buffers(self, params):
        """Number of input rows a transmission can hold: (first tile or whole layer, other tiles).

        Two memories limit it, and both scale with BUFFER_WIDTH_IACT: the iact buffer
        and the RAM of each iact_stream_constructor. The latter also stores the zero
        padding rows that the hardware adds in the first tile.
        """
        parts = None
        if self.layer_name in self.rel_layers.get("Shared_Iacts", ((), ()))[0]:
            # Concatenated inputs lie in one part each.
            parts = max(len(self.rel_layers["Previous_Layer"].get(self.prev_layers[0], ())), 1) if "concat" in self.prev_layers[0] else 1
        rows = params.iact_buffer_values(parts) // (self.iact_size_x * self.padded_channels)
        # ADDRWIDTH of iact_stream_constructor; iact_buffer_words_per_write has the same width
        words = (1 << (params.BUFFER_WIDTH_IACT + 5 - math.ceil(math.log2(params.Clusters)))) - 1
        constructor_rows = words // (self.iact_repetitions_per_write * self.stored_channel_groups())
        return min(rows, constructor_rows - 2 * self.padding_y), min(rows, constructor_rows)

    def _split_rows(self, params, max_rows=None, needs=None, to_host=False):
        """Split the layer along y if its activations do not fit into the buffers.

        max_rows additionally limits the output rows of a tile, needs is the reason for that.
        If tiles with pooling go to the host, they have an even number of rows, so that no
        window lies in two tiles; the last row of an odd size is not computed.

        Returns the (first output row, rows) of every tile, or None if no split is needed.
        """
        first_capacity, capacity = self._iact_rows_in_buffers(params)
        if self.iact_size_y <= first_capacity and max_rows is None:
            return None
        needs = needs or f"Layer '{self.layer_name}' has {self.iact_size_y} input rows, but only {first_capacity} fit into the iact memories"
        if self.skipIact:
            # The previous layer writes the whole input into the buffer. Tiles need them from the host.
            self.needs_host_input = True
            return None
        if self.strideY != 1 or self.kernel_size[1] % 2 == 0:
            raise ValueError(f"{needs}; tiling supports only stride 1 and odd kernels.")
        overlap = self.kernel_size[1] - 1  # input rows a tile shares with the next one
        first_overlap = overlap - self.padding_y
        if first_capacity <= first_overlap or capacity <= overlap:
            raise ValueError(f"{needs}; a tile needs at least {overlap + 1} rows. Increase BUFFER_WIDTH_IACT.")

        shapes = []
        row = 0
        step = 2 if to_host and self.max_pooling else 1
        total_rows = self.psum_size_y // step * step
        while row < total_rows:
            rows = min(capacity - overlap if row else first_capacity - first_overlap, total_rows - row)
            rows = min(rows, max_rows or rows) // step * step
            if rows == 0:
                raise ValueError(f"{needs}; with pooling a tile needs at least two output rows.")
            shapes.append((row, rows))
            row += rows
        logger.info("%s: split into %d tiles, (first output row, rows) = %s", needs, len(shapes), shapes)
        return shapes

    def _split_filter_sets(self, params, total_sets):
        """Split the layer along its filter sets if its weights do not fit into the weight buffer.

        A filter set holds the filters that all PEs compute together, with the weights
        of all input channels. Returns the (first set, sets) of every part, or None.
        """
        capacity = 1 << params.BUFFER_WIDTH_WGHT
        words_per_load = math.ceil(self.used_wght_per_PE / params.PARALLEL_MACS)
        words = self.needed_wght_transmissions * words_per_load
        if words <= capacity:
            return None
        needs = f"Layer '{self.layer_name}' has {words} weight words, but only {capacity} fit into the weight buffer"
        loads_per_set, rest = divmod(self.needed_wght_transmissions, total_sets)
        if rest or "depthwise" in self.layer_name or self.gemm_mode:
            raise ValueError(f"{needs}; tiling does not support this layer. Increase BUFFER_WIDTH_WGHT.")
        sets = capacity // (loads_per_set * words_per_load)
        # used_wght_per_PE (words of one load) is only BUFFER_WIDTH_WGHT bits wide
        if sets == 0 or words_per_load >= capacity:
            raise ValueError(
                f"{needs}; already one filter set with all input channels needs {loads_per_set * words_per_load} words. "
                "Increase BUFFER_WIDTH_WGHT."
            )
        parts = [(first, min(sets, total_sets - first)) for first in range(0, total_sets, sets)]
        logger.info("%s: split into %d parts, (first filter set, sets) = %s", needs, len(parts), parts)
        return parts

    def _exceeds_chip(self, params, psum_words):
        """Whether the results of a layer do not fit into the psum buffer or, for the next layer, the iact buffer."""
        if psum_words > 1 << params.BUFFER_WIDTH_PSUM:
            return True
        size = 1 if self.fully_connected else math.prod(self.result_size())
        # The packer may write one more RAM row of zeros behind the results.
        row = params.IACT_RAM_CELLS * params.IACT_RAM_CELLS_WORD_BITWIDTH // params.IACT_Bitwidth
        parts = 1 if self.layer_name in self.rel_layers.get("Shared_Iacts", ((), ()))[1] else None
        return bool(self.next_layers) and 2 * math.ceil(self.filters / 2) * size + row > params.iact_buffer_values(parts)

    def _split_into_tiles(self, params, make_row_tile=None):
        """Split the layer into several transmissions if the iact, weight or psum buffer is too small.

        Every transmission computes some output rows (tile) of some filter sets. It only
        sends the activations and weights that are not in the buffers yet (skipIact,
        skipWght). There are two ways for the results:

        - To the host (last layer, or a layer in rel_layers["Host_Output"]): every tile is
          independent. It brings its own biases and sends its results with last_data_o at the
          end. The host puts them together (host_output.py).
        - To the next layer: the results of all tiles stay in the psum buffer (store_in_psum),
          in the same order as without tiling, and are written to the iact buffer once, after
          the last tile. If they do not fit, needs_host_output is set.
        """
        if not params.SERIAL or "depthwise" in self.layer_name or self.gemm_mode:
            if params.SERIAL:
                self._split_filter_sets(params, 1)  # raises if the weights do not fit
            return
        total_sets = self.needed_psum_transmissions if self.fully_connected else self.needed_wght_cycles
        rows = 1 if self.fully_connected else self.psum_size_y
        # Psum buffer addresses of one output row of one filter set
        row_words = self.used_psum_per_PE * (1 if self.fully_connected else self.iact_x_line_repetitions)
        to_host = self.output_to_host or not self.next_layers
        # With psum rotation every psum buffer holds only every psum_rotation_rows-th output row.
        rotation = self.psum_rotation_rows
        if not to_host and self._exceeds_chip(params, rows * total_sets * row_words // rotation):
            self.needs_host_output = True
            return

        row_shapes = self._split_rows(params, to_host=to_host) if make_row_tile else None
        parts = self._split_filter_sets(params, total_sets)
        if to_host:
            # The psum buffer holds one tile. Fewer filter sets per tile cost nothing, fewer rows
            # mean that weights or activations are sent repeatedly. Tiles along the rows have no
            # psum rotation.
            capacity = (1 << params.BUFFER_WIDTH_PSUM) // row_words
            if row_shapes is None and rows > capacity * rotation:
                rotation = 1  # the rows are split anyway
            capacity *= rotation if row_shapes is None else 1
            tile_rows = max(r for _, r in row_shapes) if row_shapes else rows
            sets = parts[0][1] if parts else total_sets
            if tile_rows * sets > capacity:
                needs = (
                    f"Layer '{self.layer_name}' needs {tile_rows * sets * row_words} psum addresses, "
                    f"but there are only {1 << params.BUFFER_WIDTH_PSUM}"
                )
                if capacity == 0:
                    raise ValueError(f"{needs}; already one output row needs {row_words}. Increase BUFFER_WIDTH_PSUM.")
                if tile_rows > capacity:
                    row_shapes = self._split_rows(params, max_rows=capacity, needs=needs, to_host=to_host)
                    tile_rows = max(r for _, r in row_shapes) if row_shapes else capacity
                sets = min(sets, capacity // tile_rows)
                parts = [(first, min(sets, total_sets - first)) for first in range(0, total_sets, sets)]
                logger.info("%s: %d parts, (first filter set, sets) = %s", needs, len(parts), parts)
        if row_shapes is None and (parts is None or len(parts) == 1):
            return
        if row_shapes is not None and self.psum_rotation:
            self._without_psum_rotation(params)

        if row_shapes is None:
            row_tiles = [copy.copy(self)]
            row_tiles[0].tile = None if self.fully_connected else (0, self.output_shape[2])
        else:
            row_tiles = [make_row_tile(shape) for shape in row_shapes]
        parts = parts or [(0, total_sets)]
        order = [(row, part) for row in range(len(row_tiles)) for part in range(len(parts))]
        if len(row_tiles) > 1 and len(parts) > 1:
            # The tighter memory is loaded only once per tile, the other one repeatedly.
            iact_need = self.iact_size_y / self._iact_rows_in_buffers(params)[0]
            wght_need = total_sets / parts[0][1]
            if wght_need > iact_need:
                order = [(row, part) for part in range(len(parts)) for row in range(len(row_tiles))]

        self.tiles = []
        for index, (row, part) in enumerate(order):
            tile = copy.copy(row_tiles[row])
            first_set, sets = parts[part]
            tile.filter_sets = parts[part]
            tile.needed_cycles = tile.needed_cycles * sets // total_sets
            tile.needed_refreshes_mx = [[r * sets // total_sets for r in tile.needed_refreshes_mx[0]]]
            if not self.fully_connected:
                tile.needed_wght_cycles = sets
                tile.iact_read_limit = [*self.iact_read_limit[:2], sets - 1, *self.iact_read_limit[3:]]
            tile.skipIact = int(self.skipIact or (index > 0 and order[index - 1][0] == row))
            tile.skipWght = int(index > 0 and order[index - 1][1] == part)
            if to_host:
                tile._set_tile_readout(params, total_sets)
            else:
                # The psum buffer holds the whole layer, so bias loading and read-out do not change.
                for name in (
                    "psum_buffer_rows",
                    "trans_cycles_psum",
                    "fsm_psum_limit",
                    "output_cycles",
                    "psum_output_words",
                    "quant_filter_cycles",
                    "psum_pagu_limit",
                    "psum_pagu_addr_inc",
                    "psum_pagu_cluster_inc",
                ):
                    setattr(tile, name, getattr(self, name))
                # Psum addresses: output row > x block > filter set > psum of a PE
                tile.psum_addr_start = first_set * self.used_psum_per_PE
                if not self.fully_connected:
                    tile.psum_addr_start += tile.tile[0] * total_sets * row_words
                    tile.psum_addr_skip = (total_sets - sets) * self.used_psum_per_PE
                tile.skipPsum = int(index > 0)
                tile.store_in_psum = int(index < len(order) - 1)
            if index < len(order) - 1:
                tile.send_values_out = tile.send_values_out if to_host else 0
                # The buffer half switches to the output half after a pass; the next tile needs the input half.
                tile.choose_iact_storage_output = tile.choose_iact_storage_input
            self.tiles.append(tile)
        self.needed_total_transmissions = len(self.tiles)

    def _set_tile_readout(self, params, total_sets):
        """Bias loading and read-out of a tile that sends its own results to the host.

        The tile uses the psum buffer like a layer that has only the filters and rows of the tile.
        """
        first_set, sets = self.filter_sets
        if self.fully_connected:
            set_size = self.used_psum_per_PE * params.Clusters_X
        else:
            set_size = self.used_psum_per_PE * self.different_kernels_per_calculation
        first_filter = first_set * set_size
        self.output_filters = (first_filter, min(sets * set_size, self.filters - first_filter))
        self.filter_slots = sets * set_size

        # Every tile starts with its first filter at factor 0.
        amount = len(self.quantize)
        used = min(self.output_filters[1], amount)
        self.quantize = [self.quantize[(first_filter + f) % amount] for f in range(used)] + [[0, 0]] * (amount - used)
        self.offset = [self.offset[(first_filter + f) % amount] for f in range(amount)]

        layer_filters = self.filters
        self.filters = self.output_filters[1]
        if self.fully_connected:
            self.output_cycles = sets
            self.psum_output_words = sets * set_size
        else:
            rows = self.tile[1]
            self.psum_buffer_rows = rows
            self.output_cycles = self.psum_steps(rows) / self.different_kernels_per_calculation
            self.psum_output_words = int(
                (self.output_cycles * self.filter_slots * params.Clusters * params.NUM_GLB_PSUM)
                / math.ceil(params.DMA_BITWIDTH / 32)
            )
            self._set_psum_pagu(params)
        self._set_quantized_readout(params)
        self.filters = layer_filters

    def wght_transmissions(self):
        """Indices of the weight loads in this transmission: filter set outside, input channels inside."""
        if self.filter_sets is None:
            return range(int(self.needed_wght_transmissions))
        first, sets = self.filter_sets
        return range(int(first * self.diff_iact_layer), int((first + sets) * self.diff_iact_layer))

    def write_conv2d_layer(self, layer_parameters, layer, params):
        """Compute all configuration parameters for a standard Conv2D layer."""
        self._write_conv_common(layer_parameters, layer, params, is_depthwise=False)

    def write_convdw_layer(self, layer_parameters, layer, params):
        """Compute all configuration parameters for a Depthwise Conv2D layer."""
        self._write_conv_common(layer_parameters, layer, params, is_depthwise=True)

    def write_dense_layer(self, layer_parameters, layer, params):
        """Compute all configuration parameters for a Dense (Fully Connected) layer."""
        in_shape = layer.input.shape
        out_shape = layer.output.shape
        self.iact_size_x = in_shape[3] if len(in_shape) > 3 else in_shape[1]
        self.filters = out_shape[3] if len(out_shape) > 3 else out_shape[1]

        num_q = min(self.filters, len(self.quantize))
        if hasattr(layer, "quantization_factor"):
            q_factors = layer.quantization_factor
            for f in range(num_q):
                self.quantize[f][0] = q_factors[f][0]
                self.quantize[f][1] = q_factors[f][1]
            self.quant_factors_exceeded = any(
                tuple(q_factors[f][:2]) != tuple(q_factors[f % num_q][:2]) for f in range(self.filters)
            )
        else:
            default_shift = self._compute_dynamic_shift(self.iact_size_x)
            for f in range(num_q):
                self.quantize[f] = self._default_quantization(f, default_shift)

        self.fully_connected = 1
        if getattr(params, "DATAFLOW", "row_stationary") == "output_stationary":
            self.gemm_mode = 1
        self.kernel_size = [0]
        self.used_iact_addr_per_PE = 15
        self.channels = 1

        next_layers = self.rel_layers["Next_Layer"][self.layer_name]
        self.prev_layers = self.rel_layers["Previous_Layer"][self.layer_name]
        self.next_layers = next_layers
        self.send_values_out = 1 if len(next_layers) == 0 else 0
        self.skipIact = int(not self._input_from_host())

        self.input_shape = in_shape
        self.kernel_shape = layer.kernel.shape
        self.output_shape = out_shape

        self.used_channels = params.NUM_GLB_IACT * math.ceil(
            self.iact_size_x / (params.Clusters_Y * params.NUM_GLB_IACT)
        )
        self.needed_Iact_writes = math.ceil(params.PEs_Y / params.NUM_GLB_IACT)
        self.iact_x_add_up = self.iact_size_x
        self.calculate_transmission_cycles(params)

        temp = math.ceil(self.iact_size_x / (params.Clusters_Y * params.PEs_Y))
        temp = min(temp, 12)
        temp = math.ceil(self.iact_size_x / (params.Clusters_Y * params.PEs_Y * temp))
        self.used_iact_per_PE = math.ceil(self.iact_size_x / (temp * params.Clusters_Y * params.PEs_Y))
        self.used_iact_per_PE = max(2, self.used_iact_per_PE + (self.used_iact_per_PE % 2))

        self.needed_psum_transmissions = math.ceil(self.filters / (16 * params.Clusters_X))
        self.diff_iact_layer = math.ceil(
            self.iact_size_x / (params.NUM_GLB_WGHT * self.used_iact_per_PE * params.Clusters_Y)
        )
        self.needed_wght_transmissions = self.diff_iact_layer * self.needed_psum_transmissions
        self.output_cycles = self.needed_psum_transmissions
        self.used_wght_per_PE = (
            self.used_iact_per_PE
            * math.ceil(self.filters / params.Clusters_X / params.PARALLEL_MACS / self.needed_psum_transmissions)
            * params.PARALLEL_MACS
        )
        self.used_psum_per_PE = math.ceil(self.used_wght_per_PE / self.used_iact_per_PE)
        self.fsm_psum_limit = self.filters + (12 if next_layers else 3)
        self.x_pos_inc = params.Clusters_Y * self.used_iact_per_PE * params.NUM_GLB_WGHT

        self._set_loops(
            ("iact_read_limit", "iact_read_inc"),
            (self.needed_Iact_writes * math.ceil(self.used_iact_per_PE / 2), 1),
            (self.diff_iact_layer - 1, math.ceil(self.needed_Iact_writes * self.used_iact_per_PE / 2)),
            (self.diff_iact_layer - 1, 0),
        )
        self._set_loops(("iact_write_limit", "iact_write_inc"), (255, 1), (255, 256))
        self._set_loops(
            ("psum_pagu_limit", "psum_pagu_addr_inc", "psum_pagu_cluster_inc"),
            (self.used_psum_per_PE - 1, 1, 0),
            (params.Clusters_X - 1, 0, 1),
            (1024 - 1, self.used_psum_per_PE, 0),
        )

        self.iact_words_per_compute = math.ceil(params.NUM_GLB_WGHT / params.NUM_GLB_IACT) * self.used_iact_per_PE + 1
        self.used_Y_cluster = params.Clusters_Y
        self.used_X_cluster = 1
        self.kernel_per_pe_cluster = 1

        # Dense layers activate PE[0] along X in each PE row
        self.computing_mx = [
            [
                [[1 if x_pe == 0 else 0 for x_pe in range(params.PEs_X)] for _ in range(params.PEs_Y)]
                for _ in range(params.Clusters_Y)
            ]
            for _ in range(params.Clusters_X)
        ]

        self.psum_transmissions_pe = 1
        self.iact_transmissions_pe = math.ceil(1 / (self.used_iact_per_PE * params.PEs_Y))
        self.iact_transmissions_glb = 1
        self.wght_transmissions_pe = 1
        self.wght_transmissions_glb = 1
        self.needed_iact_transmissions = self.iact_transmissions_pe * self.iact_transmissions_glb
        self.Used_refreshes = self.iact_transmissions_pe * self.wght_transmissions_pe * self.psum_transmissions_pe
        self.needed_cycles = self.Used_refreshes

        self.iact_data_len = math.ceil(
            self.used_iact_per_PE / (math.ceil(params.DMA_BITWIDTH / 2) / params.IACT_WOH_Bitwidth)
        )
        self.psum_delay = (
            5
            if params.Clusters_Y == 1
            else int(max(((self.used_wght_per_PE / 2 / self.used_iact_per_PE) - 2) - (self.used_Y_cluster * params.PEs_Y * 2), 0))
        )
        self.used_wght_addr_per_PE = min(self.used_iact_per_PE + 2, 16)

        self.needed_total_transmissions = 1
        total_dense_refreshes = self.diff_iact_layer * self.needed_psum_transmissions
        self.needed_refreshes_mx = [[total_dense_refreshes, 0, total_dense_refreshes]]
        self.psum_storage_cycles = self.diff_iact_layer

        self.iact_buffer_words_per_write = (
            self.diff_iact_layer * math.ceil(self.used_iact_per_PE / self.cont_iact_channels_glb) * params.NUM_GLB_WGHT
        )
        self.iact_glb_writing_cycles = self.iact_size_x

        self.trans_cycles_wght = (
            self.needed_wght_transmissions
            * params.Clusters_Y
            * params.NUM_GLB_WGHT
            * math.ceil(self.used_wght_per_PE / params.PARALLEL_MACS)
            * 3
        )
        self.trans_cycles_psum = self.used_psum_per_PE * params.Clusters_X
        self.psum_output_words = self.output_cycles * self.used_psum_per_PE * params.Clusters_X
        self.iact_x_pos_inc = math.ceil(params.NUM_GLB_WGHT * self.used_iact_per_PE / 2) * params.Clusters_Y
        self._set_quantized_readout(params)
        self._split_into_tiles(params)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Needed transmissions WGHT    : %s", self.needed_wght_transmissions)
            logger.debug("Needed transmissions PSUM    : %s", self.needed_psum_transmissions)
            logger.debug("Needed transmissions TOTAL   : %s", self.needed_total_transmissions)
            logger.debug("Needed transmissions IACT PE : %s", self.iact_transmissions_pe)
            logger.debug("Needed transmissions WGHT PE : %s", self.wght_transmissions_pe)
            logger.debug("Needed transmissions PSUM PE : %s", self.psum_transmissions_pe)
            logger.debug("Needed transmissions IACT    : %s", self.needed_iact_transmissions)

    def write_gemm_layer(self, layer_parameters, layer, params):
        """Compute configuration parameters for an output-stationary GEMM layer."""
        self.write_dense_layer(layer_parameters, layer, params)
        self.gemm_mode = 1

    def print_layer_parameters(self, debug_file=None):
        """Print summary of computed layer parameters for debugging/analysis."""
        logger.info("params.PEs X: %s", self.used_PEs_X)
        logger.info("params.PEs Y: %s", self.used_PEs_Y)
        logger.info("Iact PE: %s", self.used_iact_per_PE)
        logger.info("Wght PE: %s", self.used_wght_per_PE)
        logger.info("Psum PE: %s", self.used_psum_per_PE)
        logger.info("Needed Cycles: %s", self.Used_refreshes)
        logger.info("Factor: %s", self.current_highest_number)
        logger.info("Real Factor: %s", self.realfactor)
        logger.info("End of Layer")