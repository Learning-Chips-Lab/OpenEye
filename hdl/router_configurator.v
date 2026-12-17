// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: router_configurator
///
/// Overview:
/// Holds the routing vectors (iact / wght / psum) sent to OpenEye_Parallel.
/// They are loaded once per layer; only the psum_choose pattern is derived here.
///
/// Local registers:
///   psum_choose_i_reg                - per-cluster source-select for psum routing;
///                                      forwarded to OpenEye_Parallel's psum_choose_i.
///
/// Key behaviour:
///   GET_ROUTER_CONFIG: loads the router modes of the layer from the DMA stream.
///     They do not change while the layer is computed. A kernel with more columns
///     than PE rows spans several cluster rows: the iacts enter at the first of
///     them and are passed down, the psums are accumulated upwards and leave at
///     the first row.
///   compute_reg: shifts the psum_choose pattern in; the last cluster row of every
///     group of needed_y_cls_reg rows takes its psums from the router.
///   reset_cycle: clears iact routing and the psum_choose pattern.
///
/// Parameters:
///   CLUSTER_COLUMNS        - Number of cluster columns
///   CLUSTER_ROWS           - Number of cluster rows
///   NUM_GLB_IACT           - Number of activation global buffers
///   NUM_GLB_WGHT           - Number of weight global buffers
///   NUM_GLB_PSUM           - Number of partial-sum global buffers
///   CLUSTERS               - Total number of clusters
///   DMA_BITWIDTH           - DMA data width
///   ROUTER_MODES_IACT      - Router mode count for activation traffic
///   ROUTER_MODES_WGHT      - Router mode count for weight traffic
///   ROUTER_MODES_PSUM      - Router mode count for partial-sum traffic
///   FSM_CEIL_IACT_RTR_CCLS - Ceil of iact router config cycles
///   FSM_CEIL_WGHT_RTR_CCLS - Ceil of wght router config cycles
///
/// Ports:
///   clk_i                          - System clock input
///   rst_n                          - Active-low reset input
///   compute_reg_i                  - One-cycle pulse triggering a computation batch
///   fully_connected_layer_i        - When 1: layer is a fully-connected (FC) layer
///   needed_y_cls_reg_i             - Number of active cluster rows for this layer
///   fsm_current_state_i            - Current state of the main FSM
///   enable_dma_i_reg_i             - Registered DMA input valid flag
///   fsm_cycle_i                    - General-purpose per-state cycle counter
///   data_dma_i_reg_i               - Registered DMA input data word
///   reset_cycle_i                  - Pulse that resets all iteration counters to 0
///   router_mode_iact_o             - Iact router configuration output
///   router_mode_wght_o             - Weight router configuration output
///   router_mode_psum_o             - Psum router configuration output
///   psum_choose_i_reg_o            - Psum routing source-select output
///
module router_configurator #(
    parameter CLUSTER_COLUMNS = 2,
    parameter CLUSTER_ROWS    = 2,
    parameter NUM_GLB_IACT    = 3,
    parameter NUM_GLB_WGHT    = 3,
    parameter NUM_GLB_PSUM    = 4,
    parameter CLUSTERS        = CLUSTER_COLUMNS * CLUSTER_ROWS,
    parameter DMA_BITWIDTH    = 64,

    parameter ROUTER_MODES_IACT = 6,
    parameter ROUTER_MODES_WGHT = 1,
    parameter ROUTER_MODES_PSUM = 3,

    parameter FSM_STATE_WIDTH = 4,
    parameter CYCLE_WIDTH     = 32,

    parameter integer FSM_CEIL_IACT_RTR_CCLS = 1,
    parameter integer FSM_CEIL_WGHT_RTR_CCLS = 1,
    parameter PSUM_ROTATION = 1  // 1: build the psum rotation (only used with more than one cluster row)
) (
    // Clock and Reset
    input clk_i,
    input rst_n,

    // Control inputs from main FSM / Process 2
    input compute_reg_i,
    input fully_connected_layer_i,
    input [$clog2(CLUSTER_ROWS+1)-1:0] needed_y_cls_reg_i,
    input [FSM_STATE_WIDTH-1:0] fsm_current_state_i,
    input enable_dma_i_reg_i,
    input [CYCLE_WIDTH-1:0] fsm_cycle_i,
    input [DMA_BITWIDTH-1:0] data_dma_i_reg_i,
    input reset_cycle_i,
    // Iact rotation: iact_turn_i is the row of every package that sends the iacts
    input iact_rotation_i,
    input [$clog2(CLUSTER_ROWS+1)-1:0] iact_turn_i,
    input psum_rotation_i,
    input [$clog2(CLUSTER_ROWS+1)-1:0] psum_turn_i,

    // Router configuration outputs
    output     [ROUTER_MODES_IACT*CLUSTERS*NUM_GLB_IACT-1:0] router_mode_iact_o,
    output reg [ROUTER_MODES_WGHT*CLUSTERS*NUM_GLB_WGHT-1:0] router_mode_wght_o,
    output     [ROUTER_MODES_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] router_mode_psum_o,

    // Local register outputs
    output reg [CLUSTERS*NUM_GLB_PSUM-1:0] psum_choose_i_reg_o
);

  localparam [FSM_STATE_WIDTH-1:0] GET_ROUTER_CONFIG = 2;  // State of the main FSM in OpenEye_FPGA.v

  // Loop variables
  integer cc, cr, g;

  // Replication counts for the psum_choose patterns below. A concatenation
  // repeat of zero is illegal, and CLUSTER_ROWS/2 or /4 goes to zero on small
  // arrays, so clamp to 1. Those branches cannot be selected on such an array
  // anyway - needed_y_cls_reg_i can never exceed CLUSTER_ROWS - but every
  // branch still has to elaborate.
  localparam PSUM_CHOOSE_ROW_BITS = CLUSTER_COLUMNS * NUM_GLB_PSUM;

  // Bit position of the current DMA word in the modes of each data path, counted on with every word
  // (instead of multiplying fsm_cycle_i). A DMA word carries only whole modes.
  localparam IACT_WORD_BITS = (DMA_BITWIDTH / ROUTER_MODES_IACT) * ROUTER_MODES_IACT;
  localparam WGHT_WORD_BITS = (DMA_BITWIDTH / ROUTER_MODES_WGHT) * ROUTER_MODES_WGHT;
  localparam PSUM_WORD_BITS = (DMA_BITWIDTH / ROUTER_MODES_PSUM) * ROUTER_MODES_PSUM;
  localparam IACT_MODE_BITS = ROUTER_MODES_IACT * CLUSTERS * NUM_GLB_IACT;
  localparam WGHT_MODE_BITS = ROUTER_MODES_WGHT * CLUSTERS * NUM_GLB_WGHT;
  localparam PSUM_MODE_BITS = ROUTER_MODES_PSUM * CLUSTERS * NUM_GLB_PSUM;
  localparam MAX_MODE_BITS  = IACT_MODE_BITS > WGHT_MODE_BITS ? (IACT_MODE_BITS > PSUM_MODE_BITS ? IACT_MODE_BITS : PSUM_MODE_BITS)
                                                              : (WGHT_MODE_BITS > PSUM_MODE_BITS ? WGHT_MODE_BITS : PSUM_MODE_BITS);
  localparam MODE_POS_WIDTH = $clog2(MAX_MODE_BITS + DMA_BITWIDTH + 1);
  localparam [MODE_POS_WIDTH-1:0] IACT_WORD_STEP = IACT_WORD_BITS;
  localparam [MODE_POS_WIDTH-1:0] WGHT_WORD_STEP = WGHT_WORD_BITS;
  localparam [MODE_POS_WIDTH-1:0] PSUM_WORD_STEP = PSUM_WORD_BITS;
  reg  [MODE_POS_WIDTH-1:0] iact_mode_pos;
  reg  [MODE_POS_WIDTH-1:0] wght_mode_pos;
  reg  [MODE_POS_WIDTH-1:0] psum_mode_pos;
  localparam EXT_WIDTH = 32;  // Operands that are combined with integer loop indices
  wire [EXT_WIDTH-1:0]      iact_mode_pos_ext = {{(EXT_WIDTH-MODE_POS_WIDTH){1'b0}}, iact_mode_pos};
  wire [EXT_WIDTH-1:0]      wght_mode_pos_ext = {{(EXT_WIDTH-MODE_POS_WIDTH){1'b0}}, wght_mode_pos};
  wire [EXT_WIDTH-1:0]      psum_mode_pos_ext = {{(EXT_WIDTH-MODE_POS_WIDTH){1'b0}}, psum_mode_pos};
  wire                      load_word = (fsm_current_state_i == GET_ROUTER_CONFIG) & enable_dma_i_reg_i;
  wire                      iact_word;  // The DMA word carries iact modes
  wire                      wght_word;  // The DMA word carries wght modes
  generate
    if (FSM_CEIL_IACT_RTR_CCLS == 0) begin : g_no_iact_words  // One cluster: no router modes
      assign iact_word = 1'b0;
      assign wght_word = 1'b0;
      wire unused_cycle = &{1'b0, fsm_cycle_i};
    end else begin : g_iact_words
      assign iact_word = fsm_cycle_i < FSM_CEIL_IACT_RTR_CCLS;
      assign wght_word = !iact_word & (fsm_cycle_i < FSM_CEIL_IACT_RTR_CCLS + FSM_CEIL_WGHT_RTR_CCLS);
    end
  endgenerate
  always @(posedge clk_i, negedge rst_n) begin
    if (!rst_n) begin
      iact_mode_pos <= 0;
      wght_mode_pos <= 0;
      psum_mode_pos <= 0;
    end else if (fsm_current_state_i != GET_ROUTER_CONFIG) begin
      iact_mode_pos <= 0;
      wght_mode_pos <= 0;
      psum_mode_pos <= 0;
    end else if (load_word) begin
      if (iact_word) begin
        iact_mode_pos <= iact_mode_pos + IACT_WORD_STEP;
      end else if (wght_word) begin
        wght_mode_pos <= wght_mode_pos + WGHT_WORD_STEP;
      end else begin
        psum_mode_pos <= psum_mode_pos + PSUM_WORD_STEP;
      end
    end
  end

  localparam TURN_WIDTH = $clog2(CLUSTER_ROWS+1);
  // Iact router modes: [ROUTER_MODES_IACT-1:4] source (0 center, 1 north, 2 side, 3 south), [3:0]
  // destinations (bit 0 center, 1 north, 2 side, 3 south).
  localparam DEST_WIDTH   = 4;
  localparam SOURCE_WIDTH = ROUTER_MODES_IACT - DEST_WIDTH;
  localparam [SOURCE_WIDTH-1:0] SRC_CENTER = 0, SRC_NORTH = 1, SRC_SOUTH = 3;
  reg [ROUTER_MODES_IACT*CLUSTERS*NUM_GLB_IACT-1:0] router_mode_iact_loaded;  // Modes of the layer (DMA)

  // With rotation the sending row of a package takes its iacts from its iact_stream_constructor and
  // sends them to its PEs and to both neighbors in the package. The rows above it take them from the
  // south and pass them north, the rows below take them from the north and pass them south. With
  // the first row as sender these are the modes of the layer (9, 25, 17). Unused rows keep mode 0.
  genvar gcc, gcr, gg;
  generate
    for (gcc = 0; gcc < CLUSTER_COLUMNS; gcc = gcc + 1) begin : g_iact_mode_x
      for (gcr = 0; gcr < CLUSTER_ROWS; gcr = gcr + 1) begin : g_iact_mode_y
        localparam [TURN_WIDTH-1:0] ROW = gcr;
        wire [TURN_WIDTH-1:0] row_in_package = ROW & (needed_y_cls_reg_i - 1'b1);
        wire                  first_row = row_in_package == {TURN_WIDTH{1'b0}};
        wire                  last_row  = row_in_package == needed_y_cls_reg_i - 1'b1;
        wire [SOURCE_WIDTH-1:0] source  = row_in_package == iact_turn_i ? SRC_CENTER
                                        : row_in_package <  iact_turn_i ? SRC_SOUTH : SRC_NORTH;
        // Destinations: south (bit 3), north (bit 1), center (bit 0)
        wire                  to_north  = !first_row & (source != SRC_NORTH);
        wire                  to_south  = !last_row  & (source != SRC_SOUTH);
        wire [ROUTER_MODES_IACT-1:0] rotated = {source, to_south, 1'b0, to_north, 1'b1};
        for (gg = 0; gg < NUM_GLB_IACT; gg = gg + 1) begin : g_glb
          localparam POS = gcc * CLUSTER_ROWS * NUM_GLB_IACT * ROUTER_MODES_IACT + gcr * NUM_GLB_IACT * ROUTER_MODES_IACT
                         + gg * ROUTER_MODES_IACT;
          wire [ROUTER_MODES_IACT-1:0] loaded = router_mode_iact_loaded[POS+:ROUTER_MODES_IACT];
          assign router_mode_iact_o[POS+:ROUTER_MODES_IACT] = (iact_rotation_i & (loaded != 0)) ? rotated : loaded;
        end
      end
    end
  endgenerate

  // Psum router modes: 1 PEs -> south, 2 north -> south, 3 north -> PEs, 5 GLB -> south and PEs -> GLB,
  // 6 GLB -> south and north -> GLB, 7 GLB -> PEs and north -> GLB. The psums always run from the last
  // row of a package up to the first one and leave there. With rotation the row of the turn takes the
  // biases from its GLB and stores the results: the first row sends them south, the rows in between pass
  // them on. With turn 0 these are the modes of the layer (5, 2, ..., 3). Unused rows keep mode 0.
  localparam [ROUTER_MODES_PSUM-1:0] PSUM_PE_TO_SOUTH = 1, PSUM_PASS = 2, PSUM_TO_PE = 3, PSUM_FIRST = 5,
                                     PSUM_STORE = 6, PSUM_STORE_LAST = 7;
  reg [ROUTER_MODES_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] router_mode_psum_loaded;  // Modes of the layer (DMA)
  generate
    if (PSUM_ROTATION != 0 && CLUSTER_ROWS > 1) begin : g_psum_rotation
      for (gcc = 0; gcc < CLUSTER_COLUMNS; gcc = gcc + 1) begin : g_psum_mode_x
        for (gcr = 0; gcr < CLUSTER_ROWS; gcr = gcr + 1) begin : g_psum_mode_y
          localparam [TURN_WIDTH-1:0] ROW = gcr;
          wire [TURN_WIDTH-1:0] row_in_package = ROW & (needed_y_cls_reg_i - 1'b1);
          wire                  first_row = row_in_package == {TURN_WIDTH{1'b0}};
          wire                  last_row  = row_in_package == needed_y_cls_reg_i - 1'b1;
          wire                  storing   = row_in_package == psum_turn_i;
          wire [ROUTER_MODES_PSUM-1:0] rotated = first_row ? (storing ? PSUM_FIRST : PSUM_PE_TO_SOUTH)
                                               : storing   ? (last_row ? PSUM_STORE_LAST : PSUM_STORE)
                                               : last_row  ? PSUM_TO_PE : PSUM_PASS;
          for (gg = 0; gg < NUM_GLB_PSUM; gg = gg + 1) begin : g_glb
            // Row-major like the DMA stream and the users (OpenEye_Parallel, psum_pipeline)
            localparam POS = (gcr * CLUSTER_COLUMNS + gcc) * NUM_GLB_PSUM * ROUTER_MODES_PSUM + gg * ROUTER_MODES_PSUM;
            wire [ROUTER_MODES_PSUM-1:0] loaded = router_mode_psum_loaded[POS+:ROUTER_MODES_PSUM];
            assign router_mode_psum_o[POS+:ROUTER_MODES_PSUM] = (psum_rotation_i & (loaded != 0)) ? rotated : loaded;
          end
        end
      end
    end else begin : g_no_psum_rotation
      assign router_mode_psum_o = router_mode_psum_loaded;
      wire unused_psum_rotation = &{1'b0, psum_rotation_i, psum_turn_i};
    end
  endgenerate

  reg [$clog2(CLUSTER_ROWS+1)-1:0]psum_choose_cycle_counter;
  reg [$clog2(CLUSTER_ROWS+1)-1:0]psum_choose_counter;
  always @(posedge clk_i, negedge rst_n) begin
    if (!rst_n) begin
      router_mode_iact_loaded             <= 0;
      router_mode_wght_o                  <= 0;
      router_mode_psum_loaded             <= 0;
      psum_choose_i_reg_o                 <= 0;
      psum_choose_cycle_counter            <= 0;
      psum_choose_counter                  <= 1;
    end else begin
      if (compute_reg_i) begin
        if (fully_connected_layer_i) begin
          // Row-major: OpenEye_Parallel indexes this vector as
          // cr*CLUSTER_COLUMNS*NUM_GLB_PSUM + cc*NUM_GLB_PSUM + g (983fc95),
          // so select the LAST cluster row across every column. That row ends
          // the accumulation chain (router mode 3) and is where the psum data
          // actually enters the PEs; the rows above only forward it downward,
          // and their ext_mem ready follows the bottom neighbour's ready.
          // The previous CLUSTER_COLUMNS-replicated form picked the same last
          // row but laid the bits out column-major, so with a row-major index
          // it deselected half the array and pinned its accept-ready to 0.
          psum_choose_i_reg_o <= {{PSUM_CHOOSE_ROW_BITS{1'b1}}, {((CLUSTER_ROWS - 1) * PSUM_CHOOSE_ROW_BITS){1'b0}}};
        end else begin
          if (CLUSTERS!= 1) begin
            psum_choose_cycle_counter <= 1;
            psum_choose_counter       <= 1;
          end
        end
        
      end
      if (CLUSTERS!= 1) begin
        if ((psum_choose_cycle_counter != 0) & (psum_choose_cycle_counter != CLUSTER_ROWS + 1)) begin
          psum_choose_cycle_counter <= psum_choose_cycle_counter + 1;
          psum_choose_i_reg_o      <= psum_choose_i_reg_o >> PSUM_CHOOSE_ROW_BITS;
          if (psum_choose_counter == needed_y_cls_reg_i) begin
            psum_choose_counter                                                                    <= 1;
            psum_choose_i_reg_o[CLUSTERS*NUM_GLB_PSUM-PSUM_CHOOSE_ROW_BITS+:PSUM_CHOOSE_ROW_BITS] <= {PSUM_CHOOSE_ROW_BITS{1'b1}};
          end else begin
            psum_choose_counter                                                                   <= psum_choose_counter + 1;
            psum_choose_i_reg_o[CLUSTERS*NUM_GLB_PSUM-PSUM_CHOOSE_ROW_BITS+:PSUM_CHOOSE_ROW_BITS] <= {PSUM_CHOOSE_ROW_BITS{1'b0}};
          end
        end
        if (fsm_current_state_i == GET_ROUTER_CONFIG) begin
          if (enable_dma_i_reg_i) begin
            // The mode of an entry starts at bit (entry * ROUTER_MODES) of its data path.
            if (iact_word) begin
              for (cc = 0; cc < CLUSTER_COLUMNS; cc = cc + 1) begin
                for (cr = 0; cr < CLUSTER_ROWS; cr = cr + 1) begin
                  for (g = 0; g < NUM_GLB_IACT; g = g + 1) begin
                    if((((cc*NUM_GLB_IACT + cr*CLUSTER_COLUMNS*NUM_GLB_IACT + g)*ROUTER_MODES_IACT) >= iact_mode_pos_ext)
                      &(((cc*NUM_GLB_IACT + cr*CLUSTER_COLUMNS*NUM_GLB_IACT + g)*ROUTER_MODES_IACT) < iact_mode_pos_ext + IACT_WORD_BITS))begin
                      router_mode_iact_loaded[cc * CLUSTER_ROWS * NUM_GLB_IACT * ROUTER_MODES_IACT +
                                          cr * NUM_GLB_IACT * ROUTER_MODES_IACT +
                                          g * ROUTER_MODES_IACT +:ROUTER_MODES_IACT] <=
                      data_dma_i_reg_i[(cc*NUM_GLB_IACT+cr*CLUSTER_COLUMNS*NUM_GLB_IACT+g)*ROUTER_MODES_IACT-iact_mode_pos_ext
                      +:ROUTER_MODES_IACT];
                    end
                  end
                end
              end
            end else begin
              if (wght_word) begin
                for (cc = 0; cc < CLUSTER_COLUMNS; cc = cc + 1) begin
                  for (cr = 0; cr < CLUSTER_ROWS; cr = cr + 1) begin
                    for (g = 0; g < NUM_GLB_WGHT; g = g + 1) begin
                      if((((cc*CLUSTER_ROWS*NUM_GLB_WGHT+cr*NUM_GLB_WGHT+g)*ROUTER_MODES_WGHT) >= wght_mode_pos_ext)
                        &(((cc*CLUSTER_ROWS*NUM_GLB_WGHT+cr*NUM_GLB_WGHT+g)*ROUTER_MODES_WGHT) < wght_mode_pos_ext + WGHT_WORD_BITS))begin
                        router_mode_wght_o[cc * CLUSTER_ROWS * NUM_GLB_WGHT * ROUTER_MODES_WGHT +
                                            cr * NUM_GLB_WGHT * ROUTER_MODES_WGHT +
                                            g * ROUTER_MODES_WGHT+: ROUTER_MODES_WGHT] <=
                        data_dma_i_reg_i[(cc*CLUSTER_ROWS*NUM_GLB_WGHT+cr*NUM_GLB_WGHT+g)*ROUTER_MODES_WGHT-wght_mode_pos_ext+:ROUTER_MODES_WGHT];
                      end
                    end
                  end
                end
              end else begin
                for (cc = 0; cc < CLUSTER_COLUMNS; cc = cc + 1) begin
                  for (cr = 0; cr < CLUSTER_ROWS; cr = cr + 1) begin
                    for (g = 0; g < NUM_GLB_PSUM; g = g + 1) begin
                      if((((cc*CLUSTER_ROWS*NUM_GLB_PSUM+cr*NUM_GLB_PSUM+g)*ROUTER_MODES_PSUM) >= psum_mode_pos_ext)
                        &(((cc*CLUSTER_ROWS*NUM_GLB_PSUM+cr*NUM_GLB_PSUM+g)*ROUTER_MODES_PSUM) < psum_mode_pos_ext + PSUM_WORD_BITS))begin
                        router_mode_psum_loaded[cc * CLUSTER_ROWS * NUM_GLB_PSUM * ROUTER_MODES_PSUM +
                                            cr * NUM_GLB_PSUM * ROUTER_MODES_PSUM +
                                            g * ROUTER_MODES_PSUM +:ROUTER_MODES_PSUM] <=
                        data_dma_i_reg_i[(cc*CLUSTER_ROWS*NUM_GLB_PSUM+cr*NUM_GLB_PSUM+g)*ROUTER_MODES_PSUM-psum_mode_pos_ext+:ROUTER_MODES_PSUM];
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end else begin
        psum_choose_i_reg_o <= (2 ** (PSUM_CHOOSE_ROW_BITS) - 1);
      end
      if (reset_cycle_i) begin
        router_mode_iact_loaded         <= 0;
        psum_choose_i_reg_o                 <= 0;
      end
    end
  end

endmodule
