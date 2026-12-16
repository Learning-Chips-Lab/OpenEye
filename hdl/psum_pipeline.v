// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1

`timescale 1ns / 1ps

/// Module: psum_pipeline
///
/// Extracted partial-sum FSM for OpenEye_FPGA. It owns the PSUM sequencing,
/// maintains the psum staging-buffer address and control signals, and drives
/// the DMA output / quantization write-back paths.
module psum_pipeline #(
    parameter CLUSTER_ROWS = 2,
    parameter CLUSTER_COLUMNS = 2,
    parameter NUM_GLB_IACT = 3,
    parameter NUM_GLB_PSUM = 4,
    parameter NUM_GLB_WGHT = 3,
    parameter CLUSTERS = CLUSTER_COLUMNS * CLUSTER_ROWS,
    parameter PARALLEL_MACS = 2,
    parameter TRANS_WORDS = 8,
    parameter TRANS_BITWIDTH_PSUM = 32,
    parameter BUFFER_WIDTH = 10,
    parameter DMA_BITWIDTH = 64,
    parameter ROUTER_MODES_PSUM = 3,
    parameter QUANT_AMOUNT = 32,
    parameter DATA_PSUM_BITWIDTH = 32,
    parameter PSUM_PER_PE = 32,
    parameter PSUM_CYCLES_ONE_WORD_ALL_CELLS = 2,
    parameter PSUM_OUTPUT_WORDS = 2,
    parameter LOOP_LIMIT_SIZE = 12,
    parameter TRANS_PSUM_WIDTH = 16,
    parameter CYCLE_WIDTH = 32,
    parameter CHANNEL_CYCLE_WIDTH = 16
) (
    input wire clk_i,
    input wire rst_n,

    input wire [DMA_BITWIDTH-1:0] data_dma_i_reg,
    input wire [TRANS_BITWIDTH_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] psum_buffer_data_r,
    input wire enable_dma_i_reg,
    input wire ready_dma_i,

    input wire [CLUSTERS*NUM_GLB_PSUM-1:0] psum_ready_o_reg,
    input wire [TRANS_BITWIDTH_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] psum_data_o_w,
    input wire [CLUSTERS*NUM_GLB_PSUM-1:0] psum_enable_o,
    input wire [ROUTER_MODES_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] router_mode_psum,
    input wire [CLUSTERS*NUM_GLB_WGHT-1:0] wght_enable_i_reg,
    input wire [CLUSTERS*NUM_GLB_IACT-1:0] iact_enable_i_oep_w,
    input wire compute_reg,
    input wire status_reg_enable_reg,
    input wire [3:0] fsm_current_state,

    input wire [11:0] psum_size_x,
    input wire [7:0] psum_size_y,
    input wire [7:0] iact_x_line_repetitions,
    input wire [4:0] kernels_per_calc,
    input wire [7:0] needed_wght_cycles,
    input wire [$clog2(CLUSTER_ROWS+1)-1:0] needed_y_cls_reg,
    input wire [7:0] needed_psum_storage_cycles_reg,
    input wire [3:0] iact_channels_per_pe_next_layer,
    input wire [5:0] filters,
    input wire [11:0] psum_x_with_add_up,
    input wire [15:0] psum_x_all_cluster,
    input wire [3:0] iteration_for_kernels,
    input wire [CYCLE_WIDTH-1:0] needed_cycles,
    input wire [TRANS_PSUM_WIDTH-1:0] trans_cycles_psum,
    input wire [7:0] iact_size_y,
    input wire [11:0] iact_size_x,
    input wire       fully_connected_layer,
    input wire       store_in_psum,
    input wire [BUFFER_WIDTH-1:0] psum_addr_start,
    input wire [BUFFER_WIDTH-1:0] psum_addr_skip,
    input wire       send_data_out,
    input wire       quantize_output,                             // 1: send the quantized results to the host
    input wire [LOOP_LIMIT_SIZE-1:0] quant_filter_cycles,         // Read cycles per filter pair, 0: one factor for all
    input wire       packed_valid_i,                              // Quantized results from the activation packer
    input wire [8*((TRANS_WORDS < NUM_GLB_PSUM) ? TRANS_WORDS : NUM_GLB_PSUM)-1:0] packed_data_i,

    input wire [8*QUANT_AMOUNT-1:0] quant_offset_flat,
    input wire [7*QUANT_AMOUNT-1:0] quant_exp_flat,
    input wire [25*QUANT_AMOUNT-1:0] quant_mant_flat,
    input wire [24-1:0] fsm_psum_limit,
    input wire [24-1:0] output_words,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cluster_limit_0,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cluster_limit_1,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cluster_limit_2,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cluster_limit_3,
    input wire [  3:0] psum_cluster_inc_0,
    input wire [  3:0] psum_cluster_inc_1,
    input wire [  3:0] psum_cluster_inc_2,
    input wire [  3:0] psum_cluster_inc_3,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_limit_0,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_limit_1,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_limit_2,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_limit_3,
    input wire [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_limit_4,
    input wire [BUFFER_WIDTH-1:0] psum_cycle_addr_inc_0,
    input wire [BUFFER_WIDTH-1:0] psum_cycle_addr_inc_1,
    input wire [BUFFER_WIDTH-1:0] psum_cycle_addr_inc_2,
    input wire [BUFFER_WIDTH-1:0] psum_cycle_addr_inc_3,
    input wire [BUFFER_WIDTH-1:0] psum_cycle_addr_inc_4,

    output reg [(CLUSTERS*((NUM_GLB_PSUM+1)/2))-1:0] psum_buffer_en_r,
    output reg [(CLUSTERS*((NUM_GLB_PSUM+1)/2))-1:0] psum_buffer_en_w,
    output     [(BUFFER_WIDTH*CLUSTERS*((NUM_GLB_PSUM+1)/2))-1:0] psum_buffer_addr,
    output reg [TRANS_BITWIDTH_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] psum_buffer_data_w,
    output reg [TRANS_BITWIDTH_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] psum_data_i_reg,
    output reg [CLUSTERS*NUM_GLB_PSUM-1:0] psum_enable_i_reg,
    output reg [CLUSTERS*NUM_GLB_PSUM-1:0] psum_ready_i_reg,
    output     [8*TRANS_WORDS-1:0] quantized_value_flat,
    output reg [DMA_BITWIDTH-1:0] data_dma_o,
    output reg enable_dma_o,
    output reg last_data_o,
    output wire quant_stall,
    output reg [3:0] fsm_psum_last_state,
    output reg [3:0] fsm_psum_current_state,
    output reg [CYCLE_WIDTH-1:0] fsm_psum_cycle,
    output reg psum_transmitted,
    output reg start_new_cycle,
    output reg [BUFFER_WIDTH-1:0] psum_cnt,
    output reg [7:0] current_filter
);

  localparam PSUM_IDLE                 = 0;
  localparam WAIT_TO_SEND_READY_SIGNAL = 1;
  localparam CALCULATE_PSUM            = 2;
  localparam PSUM_GET_RESULTS          = 3;
  localparam WAIT_FOR_SENDING_RESULTS  = 4;
  localparam PSUM_SEND_RESULTS         = 5;
  localparam SEND_PSUM_TO_IACT         = 6;

  localparam GET_PARAMETERS =  4'd1;
  localparam GET_BIAS = 4'd5;

  localparam PSUM_CLSUTER_SELECT_WIDTH = CLUSTERS == 1 ? 1 : $clog2(CLUSTERS);
  // Match the activation packer's active lanes, independently of how many
  // quantization units were instantiated.
  localparam WRITEBACK_WORDS = TRANS_WORDS < NUM_GLB_PSUM ? TRANS_WORDS : NUM_GLB_PSUM;

  reg [7:0] storage_cycles;
  reg [LOOP_LIMIT_SIZE-1:0] psum_select_cnt_0;
  reg [LOOP_LIMIT_SIZE-1:0] psum_select_cnt_1;
  reg [LOOP_LIMIT_SIZE-1:0] psum_select_cnt_2;
  reg [LOOP_LIMIT_SIZE-1:0] psum_select_cnt_3;
  reg [             24-1:0] psum_cycle_loop_cnt_0;
  reg [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_cnt_1;
  reg [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_cnt_2;
  reg [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_cnt_3;
  reg [LOOP_LIMIT_SIZE-1:0] psum_cycle_loop_cnt_4;
  reg [3:0]  sending_cluster_rows;
  reg [3:0]  psum_cluster_select_0;
  reg [3:0]  psum_cluster_select_1;
  reg [3:0]  psum_cluster_select_2;
  reg [3:0]  psum_cluster_select_3;
  reg [BUFFER_WIDTH-1:0] psum_cycle_addr_0;
  reg [BUFFER_WIDTH-1:0] psum_cycle_addr_1;
  reg [BUFFER_WIDTH-1:0] psum_cycle_addr_2;
  reg [BUFFER_WIDTH-1:0] psum_cycle_addr_3;
  reg [BUFFER_WIDTH-1:0] psum_cycle_addr_4;
  reg [CYCLE_WIDTH-1:0] finished_cycles_psum;
  reg [BUFFER_WIDTH-1:0] psum_buffer_addr_storage;
  // Tiling: a transmission may hold only some filter sets. After its last set the
  // address skips the sets that belong to the other transmissions.
  reg [7:0] filter_set_cnt;
  wire last_filter_set = filter_set_cnt == needed_wght_cycles - 1;
  wire [31:0] filters_ext = {26'b0, filters};
  wire [BUFFER_WIDTH-1:0] psum_buffer_addr_next = psum_buffer_addr_storage + filters_ext[BUFFER_WIDTH-1:0]
                                                + (last_filter_set ? psum_addr_skip : {BUFFER_WIDTH{1'b0}});
  reg [BUFFER_WIDTH-1:0] psum_buffer_addr_array [CLUSTER_COLUMNS-1:0][CLUSTER_ROWS-1:0][((NUM_GLB_PSUM+1)/2)-1:0];
  reg [1:0] fsm_x_cl_psum;
  reg [7:0] fsm_y_cl_psum;
  reg [PSUM_CLSUTER_SELECT_WIDTH-1:0] psum_cluster_select;
  reg [3:0] fsm_psum_r;
  reg [3:0] fsm_psum_r_q;
  reg [7:0] fsm_x_cl_psum_reg;
  reg [7:0] fsm_y_cl_psum_reg;
  reg [DMA_BITWIDTH-1:0] data_dma_o_q1;
  reg [DMA_BITWIDTH-1:0] data_dma_o_q2;
  reg [2:0] data_dma_o_counter;
  reg results_ready;
  reg [7:0] psum_cycle_loop_limit;
  reg [7:0] psum_cycle_count;
  reg [7:0] psum_cycle_loop_cnt;
  wire [13:0] calc_filters_wght = filters * needed_wght_cycles;
  wire [6:0] current_shift;
  wire [8-1:0] quant_offset[QUANT_AMOUNT-1:0];
  wire [7-1:0] quant_exp[QUANT_AMOUNT-1:0];
  wire [25-1:0] quant_mant[QUANT_AMOUNT-1:0];
  reg [TRANS_BITWIDTH_PSUM-1:0] pre_quantized_value[TRANS_WORDS-1:0];
  wire [8-1:0] quant_result[TRANS_WORDS-1:0];
  reg [TRANS_BITWIDTH_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] psum_buffer_data_temp_reg;

  // Quantized output: the results take the path to the activation buffer (psum
  // buffer, quantizers, packer) and are sent to the host instead of being stored.
  // While the host does not take a word, the whole path stands still.
  localparam PACKED_WIDTH = 8 * WRITEBACK_WORDS;
  localparam PACKED_PER_DMA_WORD = DMA_BITWIDTH / PACKED_WIDTH;
  assign quant_stall = quantize_output & enable_dma_o & !ready_dma_i;
  wire [DMA_BITWIDTH+PACKED_WIDTH-1:0] packed_shift = {packed_data_i, data_dma_o};
  reg [7:0] packed_cnt;
  reg [24-1:0] quant_word_cnt;

  // The output register of the psum RAM cannot be stopped: keep its value of the first stalled cycle.
  reg quant_stall_q;
  reg [TRANS_BITWIDTH_PSUM*WRITEBACK_WORDS-1:0] psum_lanes_hold;
  wire [TRANS_BITWIDTH_PSUM*WRITEBACK_WORDS-1:0] psum_lanes_ram =
      psum_buffer_data_r[psum_cluster_select*TRANS_BITWIDTH_PSUM*NUM_GLB_PSUM+:TRANS_BITWIDTH_PSUM*WRITEBACK_WORDS];
  wire [TRANS_BITWIDTH_PSUM*WRITEBACK_WORDS-1:0] psum_lanes = quant_stall_q ? psum_lanes_hold : psum_lanes_ram;

  // Filter of the value in pre_quantized_value: the read order alternates between the
  // two filters of a pair and stays quant_filter_cycles cycles on a pair.
  reg [LOOP_LIMIT_SIZE-1:0] quant_filter_cnt;
  reg [7:0] quant_filter_pair;
  // Convolution emits PSUM_OUTPUT_WORDS tightly packed accumulator values
  // per DMA beat, with unused high DMA bits zero. Advancing by DMA_BITWIDTH
  // drops bits whenever the accumulator width is less than a DMA slot.
  localparam CONV_DMA_PAYLOAD_WIDTH = PSUM_OUTPUT_WORDS * TRANS_BITWIDTH_PSUM;
  localparam CONV_BIAS_CYCLES = (CLUSTERS * NUM_GLB_PSUM + PSUM_OUTPUT_WORDS - 1) / PSUM_OUTPUT_WORDS;
  wire [DMA_BITWIDTH-1:0] psum_dma_word = fully_connected_layer ?
      psum_buffer_data_temp_reg[0+:DMA_BITWIDTH] :
      {{(DMA_BITWIDTH-CONV_DMA_PAYLOAD_WIDTH){1'b0}},
       psum_buffer_data_temp_reg[0+:CONV_DMA_PAYLOAD_WIDTH]};

  // Read-out source for PSUM_SEND_RESULTS. A fully-connected layer leaves one
  // result per cluster column per buffer address, in GLB 0 of cluster row 0
  // (the same slots the FC branch of SEND_PSUM_TO_IACT reads), and the FC
  // branch below steps fsm_x_cl_psum once per DMA word. So DMA word cc must
  // carry cluster column cc's GLB-0 psum. Shifting the raw buffer bus
  // instead emitted cluster (0,0)'s unused GLB 2/3 slot as every second word
  // and never reached cluster column 1.
  reg [TRANS_BITWIDTH_PSUM*CLUSTERS*NUM_GLB_PSUM-1:0] psum_readout_src;
  integer cc_fc;
  always @(*) begin
    psum_readout_src = psum_buffer_data_r;
    if (fully_connected_layer) begin
      psum_readout_src = 0;
      for (cc_fc = 0; cc_fc < CLUSTER_COLUMNS; cc_fc = cc_fc + 1) begin
        if (cc_fc*DMA_BITWIDTH + TRANS_BITWIDTH_PSUM <= TRANS_BITWIDTH_PSUM*CLUSTERS*NUM_GLB_PSUM) begin
          psum_readout_src[cc_fc*DMA_BITWIDTH+:TRANS_BITWIDTH_PSUM] =
            psum_buffer_data_r[cc_fc*TRANS_BITWIDTH_PSUM*NUM_GLB_PSUM+:TRANS_BITWIDTH_PSUM];
        end
      end
    end
  end
  reg ready_dma_i_q1;
  reg ready_dma_i_q2;
  // current_filter always stays below QUANT_AMOUNT.
  localparam QUANT_INDEX_WIDTH = QUANT_AMOUNT <= 2 ? 1 : (QUANT_AMOUNT > 128 ? 8 : $clog2(QUANT_AMOUNT));
  wire [QUANT_INDEX_WIDTH-1:0] quant_index = current_filter[QUANT_INDEX_WIDTH-1:0];
  assign current_shift = quant_exp[quant_index];

  
  wire [3:0] psum_cluster_select_0_next;
  wire [3:0] psum_cluster_select_1_next;
  wire [3:0] psum_cluster_select_2_next;
  wire [3:0] psum_cluster_select_3_next;
  wire [31:0] psum_cluster_sum_0  = {28'b0, psum_cluster_select_0} + {28'b0, psum_cluster_inc_0};
  wire [31:0] psum_cluster_wrap_0 = psum_cluster_sum_0 >= CLUSTERS ? psum_cluster_sum_0 - CLUSTERS : psum_cluster_sum_0;
  assign psum_cluster_select_0_next = psum_cluster_wrap_0[3:0];
  wire [31:0] psum_cluster_sum_1  = {28'b0, psum_cluster_select_1} + {28'b0, psum_cluster_inc_1};
  wire [31:0] psum_cluster_wrap_1 = psum_cluster_sum_1 >= CLUSTERS ? psum_cluster_sum_1 - CLUSTERS : psum_cluster_sum_1;
  assign psum_cluster_select_1_next = psum_cluster_wrap_1[3:0];
  wire [31:0] psum_cluster_sum_2  = {28'b0, psum_cluster_select_2} + {28'b0, psum_cluster_inc_2};
  wire [31:0] psum_cluster_wrap_2 = psum_cluster_sum_2 >= CLUSTERS ? psum_cluster_sum_2 - CLUSTERS : psum_cluster_sum_2;
  assign psum_cluster_select_2_next = psum_cluster_wrap_2[3:0];
  wire [31:0] psum_cluster_sum_3  = {28'b0, psum_cluster_select_3} + {28'b0, psum_cluster_inc_3};
  wire [31:0] psum_cluster_wrap_3 = psum_cluster_sum_3 >= CLUSTERS ? psum_cluster_sum_3 - CLUSTERS : psum_cluster_sum_3;
  assign psum_cluster_select_3_next = psum_cluster_wrap_3[3:0];
  wire [BUFFER_WIDTH-1:0] psum_cycle_addr_0_next;
  wire [BUFFER_WIDTH-1:0] psum_cycle_addr_1_next;
  wire [BUFFER_WIDTH-1:0] psum_cycle_addr_2_next;
  wire [BUFFER_WIDTH-1:0] psum_cycle_addr_3_next;
  wire [BUFFER_WIDTH-1:0] psum_cycle_addr_4_next;
  assign psum_cycle_addr_0_next = psum_cycle_addr_0 + psum_cycle_addr_inc_0;
  assign psum_cycle_addr_1_next = psum_cycle_addr_1 + psum_cycle_addr_inc_1;
  assign psum_cycle_addr_2_next = psum_cycle_addr_2 + psum_cycle_addr_inc_2;
  assign psum_cycle_addr_3_next = psum_cycle_addr_3 + psum_cycle_addr_inc_3;
  assign psum_cycle_addr_4_next = psum_cycle_addr_4 + psum_cycle_addr_inc_4;

  integer g_psum, b_psum, cc_psum, cr_psum, trans_idx;
  genvar i_addr, j_addr, g_addr, quant_flat_gen, trans_gen;
  generate
    for (quant_flat_gen = 0; quant_flat_gen < QUANT_AMOUNT; quant_flat_gen=quant_flat_gen+1) begin : gen_flat_quant_wires
      assign quant_offset[quant_flat_gen] = quant_offset_flat[8*quant_flat_gen+:8];
      assign quant_exp[quant_flat_gen] = quant_exp_flat[7*quant_flat_gen+:7];
      assign quant_mant[quant_flat_gen] = quant_mant_flat[25*quant_flat_gen+:25];
    end
    for (trans_gen = 0; trans_gen < TRANS_WORDS; trans_gen=trans_gen+1) begin : gen_trans_quant_wires
      assign quantized_value_flat[8*trans_gen+:8] = quant_result[trans_gen];
    end
    for (i_addr = 0; i_addr < CLUSTER_COLUMNS; i_addr = i_addr + 1) begin : ADDR_X
      for (j_addr = 0; j_addr < CLUSTER_ROWS; j_addr = j_addr + 1) begin : ADDR_Y
        for (g_addr = 0; g_addr < (NUM_GLB_PSUM+1)/2; g_addr = g_addr + 1) begin : ADDR_GLB
          assign psum_buffer_addr[(i_addr*BUFFER_WIDTH*((NUM_GLB_PSUM+1)/2))+(j_addr*CLUSTER_COLUMNS*BUFFER_WIDTH*((NUM_GLB_PSUM+1)/2))+(g_addr*BUFFER_WIDTH)+:BUFFER_WIDTH] = psum_buffer_addr_array[i_addr][j_addr][g_addr];
        end
      end
    end
  endgenerate

  always @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      psum_transmitted            <= 0;
      fsm_psum_cycle              <= 0;
      fsm_psum_last_state         <= PSUM_IDLE;
      fsm_psum_current_state      <= PSUM_IDLE;
      for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
        for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
          for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
            psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= ~0;
          end
        end
      end
      psum_buffer_addr_storage    <= 0;
      filter_set_cnt              <= 0;
      psum_enable_i_reg           <= 0;
      psum_ready_i_reg            <= 0;
      storage_cycles              <= 0;
      results_ready               = 0;
      psum_cnt                    <= 0;
      start_new_cycle             <= 0;
      enable_dma_o                <= 0;
      data_dma_o                  <= 0;
      fsm_x_cl_psum               <= 0;
      fsm_y_cl_psum               <= 0;
      fsm_psum_r                  <= 0;
      fsm_psum_r_q                <= 0;
      psum_buffer_en_r            <= 0;
      last_data_o                 <= 0;
      current_filter              <= 0;
      
      psum_select_cnt_0           <= 0;
      psum_select_cnt_1           <= 0;
      psum_select_cnt_2           <= 0;
      psum_select_cnt_3           <= 0;
      psum_cycle_loop_cnt_0       <= 0;
      psum_cycle_loop_cnt_1       <= 0;
      psum_cycle_loop_cnt_2       <= 0;
      psum_cycle_loop_cnt_3       <= 0;
      psum_cycle_loop_cnt_4       <= 0;
      sending_cluster_rows        <= 0;
      psum_cluster_select_0       <= 0;
      psum_cluster_select_1       <= 0;
      psum_cluster_select_2       <= 0;
      psum_cluster_select_3       <= 0;
      psum_cycle_addr_0           <= 0;
      psum_cycle_addr_1           <= 0;
      psum_cycle_addr_2           <= 0;
      psum_cycle_addr_3           <= 0;
      psum_cycle_addr_4           <= 0;
      psum_cluster_select         <= 0;
      psum_data_i_reg             <= 0;
      psum_cycle_count            <= 0;
      finished_cycles_psum        <= 0;
      psum_buffer_data_w          <= 0;
      data_dma_o_q1               <= 0;
      data_dma_o_q2               <= 0;
      data_dma_o_counter          <= 0;
      psum_buffer_data_temp_reg   <= 0;
      ready_dma_i_q1              <= 0;
      ready_dma_i_q2              <= 0;
      packed_cnt                  <= 0;
      quant_word_cnt              <= 0;
      quant_stall_q               <= 0;
      psum_lanes_hold             <= 0;
      quant_filter_cnt            <= 0;
      quant_filter_pair           <= 0;
    end else begin
      quant_stall_q <= quant_stall;
      if (quant_stall & !quant_stall_q) begin
        psum_lanes_hold <= psum_lanes_ram;
      end
      ready_dma_i_q1 <= ready_dma_i;
      ready_dma_i_q2 <= ready_dma_i_q1;
      case (fsm_psum_current_state)
        PSUM_IDLE: begin
          psum_buffer_en_w      <= 0;
          psum_enable_i_reg     <= 0;
          current_filter        <= 0;
          quant_filter_cnt      <= 0;
          quant_filter_pair     <= 0;
          psum_select_cnt_0     <= 0;
          psum_select_cnt_1     <= 0;
          psum_select_cnt_2     <= 0;
          psum_select_cnt_3     <= 0;
          psum_cycle_loop_cnt_0 <= 0;
          psum_data_i_reg       <= 0;
          if (ready_dma_i == 1) begin
            enable_dma_o <= 0;
            last_data_o  <= 0;
          end
          if (GET_PARAMETERS == fsm_current_state) begin
            for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
              for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                  psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= ~0;
                end
              end
            end
            fsm_x_cl_psum <= 0;
          end
          if (GET_BIAS == fsm_current_state) begin
            if (enable_dma_i_reg) begin
              fsm_psum_cycle   <= fsm_psum_cycle + 1;
              psum_cycle_count <= psum_cycle_count + 1;
              if (fsm_psum_cycle == {{(32-TRANS_PSUM_WIDTH){1'b0}}, trans_cycles_psum} - 1) begin
                fsm_psum_cycle <= 0;
                psum_cnt       <= psum_buffer_addr_array[0][0][0] + 1;
              end
              // Dense/FC bias loading (DensePsumStreamMapper.get_psum_stream)
              // sends one bias word per DMA cycle, cycling through all
              // CLUSTER_COLUMNS x-clusters' values for the current filter
              // index before moving to the next filter - unlike Conv's
              // packed-wide-word scheme that needs
              // PSUM_CYCLES_ONE_WORD_ALL_CELLS cycles to gather one advance's
              // worth of data. Write the current cycle's word into just its
              // cc slot (broadcast across cr/g, which all share one bias
              // value per filter) and advance the shared address only after
              // CLUSTER_COLUMNS cycles, so trans_cycles_psum can equal the
              // actual DMA stream length the test harness sends (fixed
              // lockstep schedule, no flow control) instead of being inflated
              // by PSUM_CYCLES_ONE_WORD_ALL_CELLS and starving later
              // sections.
              // The FC branch must not also take the shared low-slot write
              // the conv branch uses: that put every bias word into cluster
              // column 0's slot, so column 1 never got a bias, and the second
              // word of each pair overwrote the first before the buffer write
              // landed. Only 8 of the 16 per-column addresses were filled and
              // CALCULATE_PSUM then fed X into the top of the psum chain.
              if (fully_connected_layer) begin
                for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                  for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                    psum_buffer_data_w[fsm_x_cl_psum*TRANS_BITWIDTH_PSUM*NUM_GLB_PSUM+cr_psum*CLUSTER_COLUMNS*TRANS_BITWIDTH_PSUM*NUM_GLB_PSUM+g_psum*TRANS_BITWIDTH_PSUM*PARALLEL_MACS+:TRANS_BITWIDTH_PSUM*PARALLEL_MACS] <= data_dma_i_reg[TRANS_BITWIDTH_PSUM*PARALLEL_MACS-1:0];
                  end
                end
                psum_buffer_en_w <= 0;
                fsm_x_cl_psum <= fsm_x_cl_psum + 1;
                if (fsm_x_cl_psum == CLUSTER_COLUMNS - 1) begin
                  fsm_x_cl_psum <= 0;
                  for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                    for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                      for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                        psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_array[cc_psum][cr_psum][g_psum] + 1;
                      end
                    end
                  end
                  psum_buffer_en_w <= ~0;
                end
              end else begin
                psum_buffer_data_w <= (psum_buffer_data_w << CONV_DMA_PAYLOAD_WIDTH) |
                    {{(TRANS_BITWIDTH_PSUM*CLUSTERS*NUM_GLB_PSUM-CONV_DMA_PAYLOAD_WIDTH){1'b0}},
                     data_dma_i_reg[0+:CONV_DMA_PAYLOAD_WIDTH]};
                psum_buffer_en_w <= 0;
                if ({24'b0, psum_cycle_count} == CONV_BIAS_CYCLES - 1) begin
                  psum_cycle_count <= 0;
                  for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                    for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                      for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                        psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_array[cc_psum][cr_psum][g_psum] + 1;
                      end
                    end
                  end
                  psum_buffer_en_w <= ~0;
                end
              end
            end
          end
          psum_transmitted    <= 0;
          fsm_psum_last_state <= PSUM_IDLE;
          storage_cycles      <= 0;
          if (compute_reg) begin
            psum_buffer_addr_storage <= psum_addr_start;
            filter_set_cnt           <= 0;
            for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
              for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                  psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_addr_start;
                end
              end
            end
            psum_buffer_data_w     <= 0;
            fsm_psum_last_state    <= PSUM_IDLE;
            fsm_psum_current_state <= WAIT_TO_SEND_READY_SIGNAL;
            fsm_psum_cycle         <= 0;
          end
        end

        WAIT_TO_SEND_READY_SIGNAL: begin
          results_ready     = 0;
          psum_transmitted <= 1;
          if ((wght_enable_i_reg == 0) & (iact_enable_i_oep_w == 0)) begin
            fsm_psum_cycle <= fsm_psum_cycle + 1;
          end
          psum_buffer_en_r <= {(CLUSTERS*((NUM_GLB_PSUM+1)/2)){1'd1}};
          // OpenEye_Parallel starts the next pass after psum_transmitted was high for
          // 2 * needed_y_cls cycles, so wait as long before looking at the PEs again.
          if (fsm_psum_cycle == ({{(32-$clog2(CLUSTER_ROWS+1)){1'b0}}, needed_y_cls_reg} << 1) + 2) begin
            fsm_psum_cycle         <= 0;
            psum_ready_i_reg       <= {(NUM_GLB_PSUM*CLUSTER_ROWS*CLUSTER_COLUMNS){1'd1}};
            fsm_psum_last_state    <= WAIT_TO_SEND_READY_SIGNAL;
            fsm_psum_current_state <= CALCULATE_PSUM;
            psum_transmitted       <= 0;
          end
        end

        CALCULATE_PSUM: begin
          if (psum_ready_i_reg != 0) begin
            psum_ready_i_reg <= psum_ready_i_reg;
          end
          psum_buffer_en_r <= {(CLUSTERS*((NUM_GLB_PSUM+1)/2)){1'd1}};
          if ((results_ready == 0) & (psum_ready_i_reg != 0)) begin
            results_ready = 1;
            for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
              for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                for (g_psum = 0; g_psum < NUM_GLB_PSUM; g_psum = g_psum + 1) begin
                  results_ready = results_ready & (psum_ready_o_reg[cc_psum*NUM_GLB_PSUM+cr_psum*CLUSTER_COLUMNS*NUM_GLB_PSUM+g_psum] |
                   ((router_mode_psum[cc_psum * NUM_GLB_PSUM * ROUTER_MODES_PSUM + cr_psum * CLUSTER_COLUMNS * NUM_GLB_PSUM * ROUTER_MODES_PSUM + g_psum * ROUTER_MODES_PSUM + 2] == 0) & (CLUSTER_ROWS != 1)));
                end
              end
            end
          end
          if (results_ready & (psum_ready_i_reg != 0)) begin
            fsm_psum_cycle  <= fsm_psum_cycle + 1;
            psum_data_i_reg <= psum_buffer_data_r;
            for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
              for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                  if (router_mode_psum[cc_psum * NUM_GLB_PSUM * ROUTER_MODES_PSUM + cr_psum * CLUSTER_COLUMNS * NUM_GLB_PSUM * ROUTER_MODES_PSUM + g_psum * ROUTER_MODES_PSUM * 2 + 2] == 1 | (CLUSTER_ROWS == 1)) begin
                    psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_array[cc_psum][cr_psum][g_psum] + 1;
                  end
                  // g_psum indexes GLB pairs (loop bound (NUM_GLB_PSUM+1)/2), so
                  // the stride into the full NUM_GLB_PSUM-wide router field
                  // must be g_psum*ROUTER_MODES_PSUM*2, matching every other
                  // use of this bit-2 check in this state (lines above/below).
                  if ((fsm_psum_cycle != 0) & ((router_mode_psum[(cc_psum * NUM_GLB_PSUM * ROUTER_MODES_PSUM) + (cr_psum * CLUSTER_COLUMNS * NUM_GLB_PSUM * ROUTER_MODES_PSUM) + (g_psum * ROUTER_MODES_PSUM * 2) + 2] == 1) | (CLUSTER_ROWS == 1))) begin
                    psum_enable_i_reg[cc_psum*NUM_GLB_PSUM+cr_psum*CLUSTER_COLUMNS*NUM_GLB_PSUM+g_psum * 2] <= 1;
                    psum_enable_i_reg[cc_psum*NUM_GLB_PSUM+cr_psum*CLUSTER_COLUMNS*NUM_GLB_PSUM+g_psum * 2 + 1] <= 1;
                  end
                end
              end
            end
            if (fsm_psum_cycle > {{10{1'd0}},filters}) begin
              psum_enable_i_reg      <= 0;
              psum_buffer_en_r       <= 0;
              fsm_psum_last_state    <= CALCULATE_PSUM;
              fsm_psum_current_state <= PSUM_GET_RESULTS;
              results_ready          = 1;
              fsm_psum_cycle         <= 0;
              for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                  for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                    if ((router_mode_psum[cc_psum * NUM_GLB_PSUM * ROUTER_MODES_PSUM + cr_psum * CLUSTER_COLUMNS * NUM_GLB_PSUM * ROUTER_MODES_PSUM + g_psum * ROUTER_MODES_PSUM * 2 + 2] == 1) | (CLUSTER_ROWS == 1)) begin
                      psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_storage;
                    end
                  end
                end
              end
            end
          end
        end

        PSUM_GET_RESULTS: begin
          // psum_enable_i must stay held high for the whole streaming burst
          // (PE.v SEND_PSUM only advances/streams while its psum_enable_i
          // is asserted, and returns to IDLE the instant it sees it low).
          // The two exit branches below explicitly clear psum_enable_i_reg
          // once the burst is actually done; do not clear it every cycle
          // here or the compute core streams exactly one result then stops.
          results_ready      = 1;
          psum_ready_i_reg   <= psum_ready_i_reg;
          psum_buffer_data_w <= psum_data_o_w;
          for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
            for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
              for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                // Row-major, matching how psum_buffer_en_w is written below and
                // wired to the buffer RAMs in OpenEye_FPGA. The column-major
                // form checked bits 4-5 for cluster (col 1, row 0) whose enable
                // sits at bits 2-3, so that cluster's write address never
                // advanced: all of its filter results overwrote address 0 and
                // only the last one survived.
                if (psum_buffer_en_w[cc_psum*((NUM_GLB_PSUM+1)/2)+cr_psum*CLUSTER_COLUMNS*((NUM_GLB_PSUM+1)/2)+g_psum]) begin
                  psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_array[cc_psum][cr_psum][g_psum] + 1;
                end
                results_ready = results_ready & (psum_enable_o[cc_psum*NUM_GLB_PSUM+cr_psum*CLUSTER_COLUMNS*NUM_GLB_PSUM+g_psum * 2] |
                ((router_mode_psum[cc_psum * NUM_GLB_PSUM * ROUTER_MODES_PSUM + cr_psum * CLUSTER_COLUMNS * NUM_GLB_PSUM * ROUTER_MODES_PSUM + g_psum * ROUTER_MODES_PSUM * 2 + 2] == 0) & (CLUSTER_ROWS != 1)));
                // Row-major, as OpenEye_Parallel drives psum_enable_o and as the
                // results_ready term above already reads it. The column-major
                // form looked at bit 8 for cluster (col 1, row 0) whose enable
                // sits at bit 4, so that cluster never captured its result.
                if (psum_enable_o[cc_psum*NUM_GLB_PSUM+cr_psum*CLUSTER_COLUMNS*NUM_GLB_PSUM+g_psum * 2] != 0) begin
                  psum_buffer_en_w[cc_psum*((NUM_GLB_PSUM+1)/2)+cr_psum*CLUSTER_COLUMNS*((NUM_GLB_PSUM+1)/2)+g_psum] <= 1;
                end else begin
                  psum_buffer_en_w[cc_psum*((NUM_GLB_PSUM+1)/2)+cr_psum*CLUSTER_COLUMNS*((NUM_GLB_PSUM+1)/2)+g_psum] <= 0;
                end
              end
            end
          end
          if (results_ready) begin
            fsm_psum_cycle      <= fsm_psum_cycle + 1;
          end
          if (fsm_psum_cycle == filters_ext) begin
            fsm_psum_cycle         <= 0;
            psum_transmitted       <= 1;
            if ((finished_cycles_psum == needed_cycles - 1)) begin
              for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                  for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                    psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= 0;
                  end
                end
              end
              fsm_psum_last_state    <= PSUM_GET_RESULTS;
              fsm_psum_current_state <= WAIT_FOR_SENDING_RESULTS;
              psum_ready_i_reg       <= 0;
              psum_buffer_en_w       <= 0;
              psum_buffer_en_r       <= ~0;
              psum_enable_i_reg      <= 0;
            end else begin
              finished_cycles_psum <= finished_cycles_psum + 1;
              fsm_psum_last_state    <= PSUM_GET_RESULTS;
              fsm_psum_current_state <= WAIT_TO_SEND_READY_SIGNAL;
              psum_buffer_en_w       <= 0;
              if (storage_cycles == needed_psum_storage_cycles_reg - 1) begin
                storage_cycles <= 0;
                psum_buffer_addr_storage <= psum_buffer_addr_next;
                filter_set_cnt <= last_filter_set ? 0 : filter_set_cnt + 1;
                for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                  for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                    for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                      psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_next;
                    end
                  end
                end
              end else begin
                storage_cycles <= storage_cycles + 1;
                for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                  for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                    for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                      psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_storage;
                    end
                  end
                end
              end
            end
          end
        end

        WAIT_FOR_SENDING_RESULTS: begin
          fsm_psum_cycle        <= fsm_psum_cycle + 1;
          fsm_psum_last_state   <= WAIT_FOR_SENDING_RESULTS;
          psum_select_cnt_0     <= 0;
          psum_select_cnt_1     <= 0;
          psum_select_cnt_2     <= 0;
          psum_select_cnt_3     <= 0;
          psum_cycle_loop_cnt_0 <= 0;
          if (send_data_out) begin
            if (fsm_psum_cycle == 2) begin
              fsm_psum_cycle            <= 0;
              psum_buffer_data_temp_reg <= psum_readout_src;
              fsm_psum_current_state    <= PSUM_SEND_RESULTS;
              psum_buffer_en_r          <= {(CLUSTERS*((NUM_GLB_PSUM+1)/2)){1'd1}};
              psum_cycle_loop_cnt_1       <= 1;
              for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                  for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                    psum_buffer_en_r[cc_psum*((NUM_GLB_PSUM+1)/2)+cr_psum*CLUSTER_COLUMNS*((NUM_GLB_PSUM+1)/2)+g_psum] <= 1;
                    psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_array[cc_psum][cr_psum][g_psum] + 1;
                  end
                end
              end
            end
          end else begin
            fsm_y_cl_psum          <= 0;
            if (fsm_psum_cycle >= 2) begin
              if (store_in_psum == 0) begin
                fsm_psum_current_state    <= SEND_PSUM_TO_IACT;
                if (CLUSTER_COLUMNS * NUM_GLB_PSUM < TRANS_WORDS) begin
                  sending_cluster_rows <= CLUSTER_COLUMNS;
                end else begin
                  sending_cluster_rows <= 1;
                end
                if (psum_size_x <= NUM_GLB_PSUM) begin
                  sending_cluster_rows <= 1;
                end
              end else begin
                fsm_psum_current_state <= PSUM_IDLE;
              end
              fsm_psum_cycle        <= 0;
              psum_select_cnt_0     <= 0;
              psum_select_cnt_1     <= 0;
              psum_select_cnt_2     <= 0;
              psum_select_cnt_3     <= 0;
              psum_cycle_loop_cnt_0 <= 0;
              psum_cycle_loop_cnt_1 <= 0;
              psum_cycle_loop_cnt_2 <= 0;
              psum_cycle_loop_cnt_3 <= 0;
              psum_cycle_loop_cnt_4 <= 0;
              psum_cluster_select   <= 0;
              psum_cluster_select_0 <= 0;
              psum_cluster_select_1 <= 0;
              psum_cluster_select_2 <= 0;
              psum_cluster_select_3 <= 0;
              psum_cycle_addr_0     <= 0;
              psum_cycle_addr_1     <= 0;
              psum_cycle_addr_2     <= 0;
              psum_cycle_addr_3     <= 0;
              psum_cycle_addr_4     <= 0;
            end
          end
          fsm_psum_r    <= 0;
          fsm_y_cl_psum <= 0;
          fsm_x_cl_psum <= 0;
        end

        PSUM_SEND_RESULTS: begin
          if (ready_dma_i == 1) begin
            psum_cycle_loop_cnt_1 <= psum_cycle_loop_cnt_1 + 1;
            if (((fsm_psum_cycle >= 1 + fully_connected_layer) & CLUSTER_COLUMNS == 1) |
                 (fsm_psum_cycle >= 1 & CLUSTER_COLUMNS != 1)) begin
              psum_cycle_loop_cnt_0     <= psum_cycle_loop_cnt_0 + 1;
              enable_dma_o              <= 1;
              data_dma_o                <= psum_dma_word;
              psum_buffer_data_temp_reg <= psum_buffer_data_temp_reg >> (fully_connected_layer ? DMA_BITWIDTH : CONV_DMA_PAYLOAD_WIDTH);
            end
            if (psum_cycle_loop_cnt_1 == 0) begin
              psum_buffer_data_temp_reg <= psum_readout_src;
            end
            if (data_dma_o_counter != 0) begin
              data_dma_o_counter        <= data_dma_o_counter -1;
              data_dma_o                <= data_dma_o_q1;
              data_dma_o_q1             <= data_dma_o_q2;
              data_dma_o_q2             <= 0;
              fsm_psum_r_q              <= fsm_psum_r;
              psum_buffer_data_temp_reg <= psum_buffer_data_temp_reg;
            end
            psum_buffer_en_r   <= 0;
            fsm_psum_cycle     <= fsm_psum_cycle + 1;
            data_dma_o_q1      <= 0;
            data_dma_o_q2      <= data_dma_o_q1;
            data_dma_o_counter <= 0;
            fsm_psum_r         <= fsm_psum_r + PSUM_OUTPUT_WORDS;
            if ((fsm_psum_r == (NUM_GLB_PSUM - PSUM_OUTPUT_WORDS)) | fully_connected_layer) begin
              fsm_psum_r    <= 0;
              fsm_x_cl_psum <= fsm_x_cl_psum + 1;
              if (fsm_x_cl_psum == CLUSTER_COLUMNS - 1) begin
                fsm_x_cl_psum <= 0;
                // FC mode: CALCULATE_PSUM/PSUM_GET_RESULTS gate all bias-feed
                // and result-capture activity on router_mode_psum bit 2, which
                // dense_mapper.py's write_router_psum() sets to 1 only on
                // cluster row 0 (mode 5, "chain start") - row 0 is the port the
                // hardware actually drives psum_enable_o/psum_data_o_w on for
                // the whole chain, confirmed by simulation trace (psum_ready_o,
                // psum_enable_o and psum_buffer_en_w all read active only for
                // cr=0 throughout CALCULATE_PSUM/PSUM_GET_RESULTS). So results
                // live in row 0's bank, not CLUSTER_ROWS-1; keep fsm_y_cl_psum
                // at 0 here (matching the write side) instead of sweeping.
                fsm_y_cl_psum <= fully_connected_layer ? 0 : (fsm_y_cl_psum + 1);
                if ((fsm_y_cl_psum >= CLUSTER_ROWS - 1) | fully_connected_layer) begin
                  fsm_y_cl_psum         <= 0;
                  psum_cycle_loop_cnt_1 <= 0;
                  for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                    for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                      for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                        psum_buffer_en_r[cc_psum*((NUM_GLB_PSUM+1)/2)+cr_psum*CLUSTER_COLUMNS*((NUM_GLB_PSUM+1)/2)+g_psum] <= 1;
                        psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_array[cc_psum][cr_psum][g_psum] + 1;
                      end
                    end
                  end
                end
              end
            end
            if (psum_cycle_loop_cnt_0 == output_words - 1) begin
              psum_cycle_loop_cnt_0      <= 0;
              for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
                for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                  for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                    psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= 0;
                  end
                end
              end
              psum_buffer_en_r       <= 0;
              last_data_o            <= 1;
              finished_cycles_psum   <= 0;
              fsm_psum_last_state    <= PSUM_SEND_RESULTS;
              fsm_psum_current_state <= PSUM_IDLE;
              fsm_psum_r             <= 0;
              fsm_y_cl_psum          <= 0;
              fsm_x_cl_psum          <= 0;
            end
          end
          if (ready_dma_i == 0) begin
            fsm_psum_r          <= fsm_psum_r;
            fsm_x_cl_psum       <= fsm_x_cl_psum;
            fsm_y_cl_psum       <= fsm_y_cl_psum;
            for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
              for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
                for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
                  psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_buffer_addr_array[cc_psum][cr_psum][g_psum];
                end
              end
            end
            if (data_dma_o_counter != 2) begin
              data_dma_o_counter        <= data_dma_o_counter + 1;
              if (data_dma_o_counter == 0) begin
                data_dma_o_q1             <= psum_dma_word;
                psum_buffer_data_temp_reg <= psum_buffer_data_temp_reg >> (fully_connected_layer ? DMA_BITWIDTH : CONV_DMA_PAYLOAD_WIDTH);
              end
              if (data_dma_o_counter == 1) begin
                data_dma_o_q2 <= psum_dma_word;
              end
              psum_cycle_loop_cnt_1 <= psum_cycle_loop_cnt_1 + 1;
              if (psum_cycle_loop_cnt_1 == 0) begin
                psum_buffer_data_temp_reg <= psum_readout_src;
              end
            end
          end
        end

        SEND_PSUM_TO_IACT: if (!quant_stall) begin
          if (fsm_psum_cycle >= 3) begin
            if (quant_filter_cycles != 0) begin
              current_filter   <= quant_filter_pair + quant_filter_cnt[0];
              quant_filter_cnt <= quant_filter_cnt + 1;
              if (quant_filter_cnt == quant_filter_cycles - 1) begin
                quant_filter_cnt  <= 0;
                quant_filter_pair <= (quant_filter_pair >= QUANT_AMOUNT - 2) ? 0 : quant_filter_pair + 2;
              end
            end
            if (CLUSTERS != 1) begin 
              for (cc_psum = 0; cc_psum < TRANS_WORDS; cc_psum = cc_psum + 1) begin
                if (cc_psum < WRITEBACK_WORDS)
                  if (fsm_psum_cycle < {8'b0, fsm_psum_limit} - 8) begin
                    pre_quantized_value[cc_psum] <= psum_lanes[cc_psum*TRANS_BITWIDTH_PSUM+:TRANS_BITWIDTH_PSUM];
                  end else begin
                    pre_quantized_value[cc_psum] <= 0;
                  end
                else
                  pre_quantized_value[cc_psum] <= 0;
              end
              psum_cluster_select_0 <= psum_cluster_select_0_next;
              psum_cluster_select   <= psum_cluster_select_0_next[PSUM_CLSUTER_SELECT_WIDTH-1:0];
              psum_select_cnt_0     <= psum_select_cnt_0 + 1;
              if (psum_select_cnt_0 == psum_cluster_limit_0) begin
                psum_select_cnt_0   <= 0;
                psum_cluster_select_0 <= psum_cluster_select_1_next;
                psum_cluster_select_1 <= psum_cluster_select_1_next;
                psum_cluster_select   <= psum_cluster_select_1_next[PSUM_CLSUTER_SELECT_WIDTH-1:0];
                psum_select_cnt_1 <= psum_select_cnt_1 + 1;
                if (psum_select_cnt_1 == psum_cluster_limit_1) begin
                  psum_select_cnt_1     <= 0;
                  psum_cluster_select_0 <= psum_cluster_select_2_next;
                  psum_cluster_select_1 <= psum_cluster_select_2_next;
                  psum_cluster_select_2 <= psum_cluster_select_2_next;
                  psum_cluster_select   <= psum_cluster_select_2_next[PSUM_CLSUTER_SELECT_WIDTH-1:0];
                  psum_select_cnt_2 <= psum_select_cnt_2 + 1;
                  if (psum_select_cnt_2 == psum_cluster_limit_2) begin
                    psum_select_cnt_2     <= 0;
                    psum_cluster_select_0 <= psum_cluster_select_3_next;
                    psum_cluster_select_1 <= psum_cluster_select_3_next;
                    psum_cluster_select_2 <= psum_cluster_select_3_next;
                    psum_cluster_select_3 <= psum_cluster_select_3_next;
                    psum_cluster_select   <= psum_cluster_select_3_next[PSUM_CLSUTER_SELECT_WIDTH-1:0];
                    psum_select_cnt_3     <= psum_select_cnt_3 + 1;
                    if (psum_select_cnt_3 == psum_cluster_limit_3) begin
                      psum_select_cnt_3     <= 0;
                      psum_cluster_select_0 <= 0;
                      psum_cluster_select_1 <= 0;
                      psum_cluster_select_2 <= 0;
                      psum_cluster_select_3 <= 0;
                      psum_cluster_select   <= 0;
                    end
                  end
                end
              end
            end else begin
              for (cc_psum = 0; cc_psum < TRANS_WORDS; cc_psum = cc_psum + 1) begin
                if (cc_psum < WRITEBACK_WORDS)
                  if (fsm_psum_cycle < {8'b0, fsm_psum_limit} - 8) begin
                    pre_quantized_value[cc_psum] <= psum_lanes[cc_psum*TRANS_BITWIDTH_PSUM+:TRANS_BITWIDTH_PSUM];
                  end else begin
                    pre_quantized_value[cc_psum] <= 0;
                  end
                else
                  pre_quantized_value[cc_psum] <= 0;
              end
            end
          end
          psum_cycle_addr_0     <= psum_cycle_addr_0_next;
          psum_cycle_loop_cnt_0 <= psum_cycle_loop_cnt_0 + 1;
          if ((psum_cycle_loop_cnt_0 == {{(24-LOOP_LIMIT_SIZE){1'b0}}, psum_cycle_loop_limit_0})) begin
            psum_cycle_loop_cnt_0 <= 0;
            psum_cycle_addr_0     <= psum_cycle_addr_1_next;
            psum_cycle_addr_1     <= psum_cycle_addr_1_next;
            psum_cycle_loop_cnt_1 <= psum_cycle_loop_cnt_1 + 1;
            if (psum_cycle_loop_cnt_1 == psum_cycle_loop_limit_1) begin
              psum_cycle_loop_cnt_1 <= 0;
              psum_cycle_addr_0     <= psum_cycle_addr_2_next;
              psum_cycle_addr_1     <= psum_cycle_addr_2_next;
              psum_cycle_addr_2     <= psum_cycle_addr_2_next;
              psum_cycle_loop_cnt_2 <= psum_cycle_loop_cnt_2 + 1;
              if (psum_cycle_loop_cnt_2 == psum_cycle_loop_limit_2) begin
                psum_cycle_loop_cnt_2 <= 0;
                psum_cycle_addr_0     <= psum_cycle_addr_3_next;
                psum_cycle_addr_1     <= psum_cycle_addr_3_next;
                psum_cycle_addr_2     <= psum_cycle_addr_3_next;
                psum_cycle_addr_3     <= psum_cycle_addr_3_next;
                psum_cycle_loop_cnt_3 <= psum_cycle_loop_cnt_3 + 1;
                if ((psum_cycle_loop_cnt_3 == psum_cycle_loop_limit_3) ) begin
                  psum_cycle_loop_cnt_3 <= 0;
                  psum_cycle_addr_0     <= psum_cycle_addr_4_next;
                  psum_cycle_addr_1     <= psum_cycle_addr_4_next;
                  psum_cycle_addr_2     <= psum_cycle_addr_4_next;
                  psum_cycle_addr_3     <= psum_cycle_addr_4_next;
                  psum_cycle_addr_4     <= psum_cycle_addr_4_next;
                  psum_cycle_loop_cnt_4 <= psum_cycle_loop_cnt_4 + 1;
                  if (psum_cycle_loop_cnt_4 == psum_cycle_loop_limit_4) begin
                    psum_cycle_loop_cnt_4 <= 0;
                  end
                end
              end
            end 
          end
          for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
            for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
              for (g_psum = 0; g_psum < ((NUM_GLB_PSUM+1)/2); g_psum = g_psum + 1) begin
                psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= psum_cycle_addr_0;
              end
            end
          end

          fsm_psum_cycle <= fsm_psum_cycle + 1;
          if (fsm_psum_cycle == {8'b0, fsm_psum_limit}) begin
            fsm_psum_cycle              <= 0;
            fsm_psum_last_state         <= SEND_PSUM_TO_IACT;
            fsm_psum_current_state      <= PSUM_IDLE;
            fsm_psum_r                  <= 0;
            fsm_y_cl_psum               <= 0;
            fsm_x_cl_psum               <= 0;
            psum_cycle_loop_cnt_0       <= 0;
          end
        end

        default: begin
        end
      endcase

      // Quantized output: collect the packed results into DMA words. The first value is in
      // the lowest bits. What the packer flushes after the last word is ignored.
      if (quantize_output) begin
        if (ready_dma_i) begin
          enable_dma_o <= 0;
          last_data_o  <= 0;
        end
        if (packed_valid_i & !quant_stall & (quant_word_cnt != output_words)) begin
          data_dma_o <= packed_shift[PACKED_WIDTH+:DMA_BITWIDTH];
          packed_cnt <= packed_cnt + 1;
          if (packed_cnt == PACKED_PER_DMA_WORD - 1) begin
            packed_cnt     <= 0;
            quant_word_cnt <= quant_word_cnt + 1;
            enable_dma_o   <= 1;
            last_data_o    <= quant_word_cnt == output_words - 1;
          end
        end
      end
      if (status_reg_enable_reg) begin
        packed_cnt                  <= 0;
        quant_word_cnt              <= 0;
        psum_transmitted            <= 0;
        for (cc_psum = 0; cc_psum < CLUSTER_COLUMNS; cc_psum = cc_psum + 1) begin
          for (cr_psum = 0; cr_psum < CLUSTER_ROWS; cr_psum = cr_psum + 1) begin
            for (g_psum = 0; g_psum < (NUM_GLB_PSUM+1)/2; g_psum = g_psum + 1) begin
              psum_buffer_addr_array[cc_psum][cr_psum][g_psum] <= ~0;
            end
          end
        end
        psum_enable_i_reg           <= 0;
        psum_ready_i_reg            <= 0;
        fsm_psum_last_state         <= PSUM_SEND_RESULTS;
        fsm_psum_current_state      <= PSUM_IDLE;
        fsm_psum_cycle              <= 0;
        storage_cycles              <= 0;
        results_ready               = 0;
        psum_cnt                    <= 0;
        start_new_cycle             <= 0;
        enable_dma_o                <= 0;
        data_dma_o                  <= 0;
        data_dma_o_q1               <= 0;
        data_dma_o_q2               <= 0;
        data_dma_o_counter          <= 0;
        fsm_x_cl_psum               <= 0;
        fsm_y_cl_psum               <= 0;
        psum_buffer_en_r            <= 0;
        finished_cycles_psum        <= 0;
        fsm_psum_r                  <= 0;
        fsm_x_cl_psum               <= 0;
      end
    end
  end

genvar gi;
generate
  for (gi = 0; gi < TRANS_WORDS; gi = gi + 1) begin : gen_quant_unit
    quantization_unit #(
        .PSUM_WIDTH   (TRANS_BITWIDTH_PSUM),
        .MANT_WIDTH   (25),
        .OFFSET_WIDTH (8),
        .SHIFT_WIDTH  (7),
        .OUT_WIDTH    (8)
    ) u_quant_unit (
        .clk_i          (clk_i),
        .rst_n          (rst_n),
        .en_i           (!quant_stall),
        .quant_mant     (quant_mant[quant_index]),
        .psum_data      (pre_quantized_value[gi]),
        .quant_offset   (quant_offset[quant_index]),
        .current_shift  (current_shift),
        .quantized_value(quant_result[gi])
    );
  end
endgenerate
endmodule
