// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

// Simplified PE with the same interface as PE.v.
//
// Sparsity is removed.  PE_simple computes the same dense GEMM as PE.v:
//
//     for m in 0..M0-1:
//         psum[m] = bias[m] + sum_i( iact[i] * wght[i*M0 + m] )   for i in 0..N-1
//
//   * N  = number of input activations (iact_addr_max_reg + 1)
//   * M0 = number of output channels  (filters_reg_M0)
//   * Weights are stored row-major: weight for contraction index i and output
//     channel m lives at flat weight-SPad address (i*M0 + m).
//   * bias[m] is streamed in via psum_data_i during the SEND_PSUM phase and is
//     added to the accumulated psum before it is driven out on psum_data_o,
//     exactly as PE.v folds in the upstream partial sum.
//
// One MAC per cycle, single-ported psum SPad.  FSM:
//   IDLE -> LOADING_1 -> CALCULATING -> WAIT_TO_SEND_PSUM -> SEND_PSUM
//
// SYSTOLIC_GEMM_EN overrides the iact source from the pass-through input when
// iact_pass_enable_i is high.

module PE_simple #(

    parameter IS_TOPLEVEL = 1,
    parameter SERIAL      = 1,
    parameter CREATE_VCD  = 0,

    parameter PE_X = 0,
    parameter PE_Y = 0,

    parameter integer PARALLEL_MACS = 2,

    parameter integer SPARSITY_EN      = 1,
    parameter integer USE_DSP          = 0,
    parameter integer SYSTOLIC_GEMM_EN = 0,

    parameter integer DATA_IACT_BITWIDTH     = 8,
    parameter integer DATA_WGHT_BITWIDTH     = 8,
    parameter integer DATA_PSUM_BITWIDTH     = 20,
    parameter integer DATA_IACT_OVERHEAD     = 4,
    parameter integer DATA_WGHT_IGNORE_ZEROS = 4,

    parameter integer IACT_DATA_ADDR = 16,
    parameter integer IACT_ADDR_ADDR = 9,

    parameter integer WGHT_DATA_ADDR = 96,
    parameter integer WGHT_ADDR_ADDR = 16,

    parameter integer PSUM_ADDR = 32,

    parameter integer TRANS_BITWIDTH_IACT = 24,
    parameter integer TRANS_BITWIDTH_WGHT = 24,

    parameter integer NUM_GLB_IACT = 3,
    parameter integer CONFIG_WORD_WIDTH = 12,

    // Fields of the config stream
    localparam integer FILTERS_WIDTH           = $clog2(PSUM_ADDR),
    localparam integer CHANNELS_WIDTH          = 4,
    localparam integer STRIDE_WIDTH            = 3,
    localparam integer WGHT_LEN_WIDTH          = 8,
    localparam integer REPETITIONS_WIDTH       = 4,
    localparam integer CONFIG_STATE_WIDTH      = 2,
    localparam integer FSM_STATE_WIDTH         = 4,
    localparam integer EXT_WIDTH               = 32,  // Operands that are combined with integer parameters

    localparam integer IACT_ADDR_DATA          = $clog2(IACT_DATA_ADDR),
    localparam integer WGHT_ADDR_DATA          = $clog2(WGHT_DATA_ADDR),
    localparam integer IACT_ADDR_ADDR_BITWIDTH = $clog2(IACT_ADDR_ADDR),
    localparam integer IACT_DATA_ADDR_BITWIDTH = $clog2(IACT_DATA_ADDR),

    // Dense only: no overhead bits
    localparam integer IACT_DATA_DATA          = DATA_IACT_BITWIDTH,
    localparam integer IACT_DATA_DATA_BITWIDTH = $clog2(IACT_DATA_DATA),

    // Dense only: PARALLEL_MACS weights per word (no ignore_zeros)
    localparam integer WGHT_DATA_DATA          = DATA_WGHT_BITWIDTH * PARALLEL_MACS,
    localparam integer WGHT_ADDR_ADDR_BITWIDTH = $clog2(WGHT_ADDR_ADDR),
    localparam integer WGHT_ADDR_DATA_BITWIDTH = $clog2(WGHT_ADDR_DATA),
    localparam integer WGHT_DATA_ADDR_BITWIDTH = $clog2(WGHT_DATA_ADDR),
    localparam integer WGHT_DATA_DATA_BITWIDTH = $clog2(WGHT_DATA_DATA),

    localparam integer PSUM_DATA               = DATA_PSUM_BITWIDTH,
    localparam integer PSUM_ADDR_BITWIDTH      = $clog2(PSUM_ADDR),
    localparam integer PSUM_DATA_BITWIDTH      = $clog2(PSUM_DATA),
    localparam integer PSUM_WORDS_PER_TRANSFER = (SERIAL ? 1 : PARALLEL_MACS),
    localparam integer TRANS_BITWIDTH_PSUM     = DATA_PSUM_BITWIDTH * PSUM_WORDS_PER_TRANSFER,
    localparam integer VALUES_OF_IACTS         = $rtoi($ceil(TRANS_BITWIDTH_IACT / DATA_IACT_BITWIDTH))

) (
    input                                              clk_i,
    input                                              rst_ni,
    input      [           $clog2(NUM_GLB_IACT+1)-1:0] iact_select_i,
    input      [ TRANS_BITWIDTH_IACT*NUM_GLB_IACT-1:0] iact_data_i,
    input      [                     NUM_GLB_IACT-1:0] iact_enable_i,
    output     [                     NUM_GLB_IACT-1:0] iact_ready_o,
    input      [              TRANS_BITWIDTH_WGHT-1:0] wght_data_i,
    input                                              wght_enable_i,
    output reg                                         wght_ready_o,
    input      [              TRANS_BITWIDTH_PSUM-1:0] psum_data_i,
    input                                              psum_enable_i,
    output                                             psum_ready_o,
    output     [              TRANS_BITWIDTH_PSUM-1:0] psum_data_o,
    output                                             psum_enable_o,
    input                                              psum_ready_i,
    input                                              compute_i,
    input                                              enable_stream_i,
    input      [                CONFIG_WORD_WIDTH-1:0] data_stream_i,
    input      [          DATA_IACT_BITWIDTH-1:0]      iact_pass_data_i,
    input                                              iact_pass_enable_i,
    output                                             iact_pass_ready_o,
    output     [          DATA_IACT_BITWIDTH-1:0]      iact_pass_data_o,
    output                                             iact_pass_enable_o,
    input                                              iact_pass_ready_i
);

  // =========================================================================
  // FSM state encoding
  // =========================================================================
  localparam [FSM_STATE_WIDTH-1:0]
    IDLE             = 0,
    LOADING_1        = 1,
    CALCULATING      = 2,
    WAIT_TO_SEND_PSUM = 3,
    SEND_PSUM        = 4;

  localparam [CONFIG_STATE_WIDTH-1:0]
    FIRST_PARAMS  = 0,
    SECOND_PARAMS = 1,
    THIRD_PARAMS  = 2,
    FOURTH_PARAMS = 3;

  // =========================================================================
  // Scratch-pad memories (simple Verilog arrays)
  // =========================================================================
  reg [DATA_IACT_BITWIDTH-1:0]  iact_data_spad [0:IACT_DATA_ADDR-1];
  // Weights stored one per address (loader unpacks the PARALLEL_MACS lanes).
  reg [DATA_WGHT_BITWIDTH-1:0]  wght_data_spad [0:WGHT_DATA_ADDR-1];
  reg [DATA_PSUM_BITWIDTH-1:0]  psum_spad      [0:PSUM_ADDR-1];

  // =========================================================================
  // Configuration registers
  // =========================================================================
  reg [CONFIG_STATE_WIDTH-1:0]                          current_state_stream;
  reg [IACT_DATA_ADDR_BITWIDTH-1:0]  iact_addr_max_reg;
  reg [WGHT_DATA_ADDR_BITWIDTH-1:0]  wght_addr_max_reg;
  reg [FILTERS_WIDTH-1:0]                          filters_reg_M0;
  reg [CHANNELS_WIDTH-1:0]                          channel_reg_C0;
  reg [STRIDE_WIDTH-1:0]                          stride_reg;
  reg                                data_mode_reg;
  reg [$clog2(DATA_PSUM_BITWIDTH)-1:0] fraction_bit_reg;
  reg [REPETITIONS_WIDTH-1:0]                          iact_x_line_repetitions;

  // =========================================================================
  // Compute FSM state
  // =========================================================================
  reg [FSM_STATE_WIDTH-1:0] current_state_computing;

  // =========================================================================
  // Data-loaded flags
  // =========================================================================
  reg iact_set;
  reg wght_set;

  // =========================================================================
  // Iact SPad loading
  // =========================================================================
  // One activation per transfer: the low DATA_IACT_BITWIDTH bits of the bus.
  reg [IACT_DATA_ADDR_BITWIDTH-1:0] iact_spad_waddr;
  reg                                iact_ready_r;
  reg [IACT_DATA_ADDR_BITWIDTH-1:0]  iact_load_cnt;

  wire [TRANS_BITWIDTH_IACT-1:0] sel_iact_data;
  wire                            sel_iact_enable;

  wire [EXT_WIDTH-1:0] iact_select_index = {{(EXT_WIDTH-$clog2(NUM_GLB_IACT+1)){1'b0}}, iact_select_i} - 1;
  assign sel_iact_data   = (iact_select_i == 0) ? {TRANS_BITWIDTH_IACT{1'b0}}
                         : iact_data_i[iact_select_index*TRANS_BITWIDTH_IACT +: TRANS_BITWIDTH_IACT];
  assign sel_iact_enable = (iact_select_i == 0) ? 1'b0
                         : iact_enable_i[iact_select_index];

  genvar gi;
  generate
    for (gi = 0; gi < NUM_GLB_IACT; gi = gi + 1) begin : gen_iact_ready
      assign iact_ready_o[gi] = (iact_select_i == (gi + 1)) ? iact_ready_r : 1'b0;
    end
  endgenerate

  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      iact_spad_waddr <= 0;
      iact_load_cnt   <= 0;
      iact_set        <= 0;
      iact_ready_r    <= 1;
    end else begin
      if (current_state_computing == IDLE && !iact_set) begin
        if (sel_iact_enable && iact_ready_r) begin
          iact_data_spad[iact_spad_waddr] <= sel_iact_data[DATA_IACT_BITWIDTH-1:0];
          iact_spad_waddr <= iact_spad_waddr + 1;
          iact_load_cnt   <= iact_load_cnt + 1;

          if (iact_load_cnt == iact_addr_max_reg) begin
            iact_set     <= 1;
            iact_ready_r <= 0;
          end
        end
      end

      // Reset after psum send completes (going back to IDLE for next layer)
      if (current_state_computing == SEND_PSUM && !psum_enable_i) begin
        iact_set        <= 0;
        iact_spad_waddr <= 0;
        iact_load_cnt   <= 0;
        iact_ready_r    <= 1;
      end
    end
  end

  // =========================================================================
  // Weight SPad loading
  // =========================================================================
  // Each TRANS_BITWIDTH_WGHT word packs PARALLEL_MACS * DATA_WGHT_BITWIDTH bits.
  // The PARALLEL_MACS lanes are unpacked into consecutive SPad addresses so that
  // wght_data_spad[k] holds the k-th weight in row-major (i*M0 + m) order.
  reg [WGHT_DATA_ADDR_BITWIDTH-1:0] wght_spad_waddr;
  wire [EXT_WIDTH-1:0] wght_spad_waddr_ext  = {{(EXT_WIDTH-WGHT_DATA_ADDR_BITWIDTH){1'b0}}, wght_spad_waddr};
  wire [EXT_WIDTH-1:0] wght_spad_waddr_next = wght_spad_waddr_ext + PARALLEL_MACS;
  reg [WGHT_DATA_ADDR_BITWIDTH-1:0] wght_load_cnt;   // counts received words

  wire [EXT_WIDTH-1:0] wght_addr_max_ext = {{(EXT_WIDTH-WGHT_LEN_WIDTH){1'b0}}, data_stream_i[1+:WGHT_LEN_WIDTH]};
  integer wl;
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      wght_spad_waddr <= 0;
      wght_load_cnt   <= 0;
      wght_set        <= 0;
      wght_ready_o    <= 1;
    end else begin
      if (current_state_computing == IDLE && !wght_set) begin
        if (wght_enable_i && wght_ready_o) begin
          for (wl = 0; wl < PARALLEL_MACS; wl = wl + 1) begin
            wght_data_spad[wght_spad_waddr_ext + wl] <=
              wght_data_i[wl*DATA_WGHT_BITWIDTH +: DATA_WGHT_BITWIDTH];
          end
          wght_spad_waddr <= wght_spad_waddr_next[WGHT_DATA_ADDR_BITWIDTH-1:0];
          wght_load_cnt   <= wght_load_cnt + 1;
          if (wght_load_cnt == wght_addr_max_reg) begin
            wght_set     <= 1;
            wght_ready_o <= 0;
          end
        end
      end

      if (current_state_computing == SEND_PSUM && !psum_enable_i) begin
        wght_set        <= 0;
        wght_spad_waddr <= 0;
        wght_load_cnt   <= 0;
        wght_ready_o    <= 1;
      end
    end
  end

  // =========================================================================
  // Configuration streaming FSM
  // =========================================================================
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      current_state_stream    <= FIRST_PARAMS;
      stride_reg              <= 0;
      wght_addr_max_reg       <= 0;
      filters_reg_M0          <= 0;
      channel_reg_C0          <= 0;
      iact_addr_max_reg       <= 0;
      data_mode_reg           <= 0;
      fraction_bit_reg        <= 0;
      iact_x_line_repetitions <= 0;
    end else begin
      case (current_state_stream)
        FIRST_PARAMS: if (enable_stream_i) begin
          stride_reg            <= data_stream_i[CONFIG_WORD_WIDTH-1-:STRIDE_WIDTH];
          wght_addr_max_reg     <= wght_addr_max_ext[WGHT_DATA_ADDR_BITWIDTH-1:0];
          current_state_stream  <= SECOND_PARAMS;
        end
        SECOND_PARAMS: if (enable_stream_i) begin
          filters_reg_M0        <= data_stream_i[CONFIG_WORD_WIDTH-1-:FILTERS_WIDTH];
          channel_reg_C0        <= data_stream_i[3+:CHANNELS_WIDTH];
          current_state_stream  <= THIRD_PARAMS;
        end
        THIRD_PARAMS: if (enable_stream_i) begin
          iact_addr_max_reg     <= data_stream_i[IACT_DATA_ADDR_BITWIDTH:1];
          data_mode_reg         <= data_stream_i[0];
          current_state_stream  <= FOURTH_PARAMS;
        end
        FOURTH_PARAMS: if (enable_stream_i) begin
          fraction_bit_reg        <= data_stream_i[1+:$clog2(DATA_PSUM_BITWIDTH)];
          iact_x_line_repetitions <= data_stream_i[6+:REPETITIONS_WIDTH];
          current_state_stream    <= FIRST_PARAMS;
        end
        default: current_state_stream <= FIRST_PARAMS;
      endcase
    end
  end

  // =========================================================================
  // Compute FSM + MAC datapath
  // =========================================================================
  // Nested loop: outer over contraction index i (0..iact_addr_max_reg),
  //              inner over output channel m (0..filters_reg_M0-1).
  // Each cycle issues one MAC: psum[m] += iact[i] * wght[i*M0 + m].
  reg [IACT_DATA_ADDR_BITWIDTH-1:0] i_idx;        // contraction index
  reg [FILTERS_WIDTH-1:0]                          m_idx;        // output-channel index
  reg [WGHT_DATA_ADDR_BITWIDTH-1:0]  wght_flat;    // i*M0 + m, running pointer
  reg [PSUM_ADDR_BITWIDTH-1:0]       psum_send_addr;

  // One-cycle pipeline: read operands this cycle, accumulate next cycle.
  reg [DATA_IACT_BITWIDTH-1:0]  iact_val_pipe;
  reg [DATA_WGHT_BITWIDTH-1:0]  wght_val_pipe;
  reg [PSUM_ADDR_BITWIDTH-1:0]  psum_wr_addr;
  reg                            mac_valid;

  // iact source mux: systolic pass-through or SPad
  wire [DATA_IACT_BITWIDTH-1:0] iact_src =
      ((SYSTOLIC_GEMM_EN != 0) && iact_pass_enable_i) ? iact_pass_data_i
                                               : iact_data_spad[i_idx];

  // Weight source: flat row-major address
  wire [DATA_WGHT_BITWIDTH-1:0] wght_src = wght_data_spad[wght_flat];

  // Accumulated psum (read-then-add)
  wire [DATA_PSUM_BITWIDTH-1:0] psum_cur = psum_spad[psum_wr_addr];

  // MAC
  wire signed [DATA_IACT_BITWIDTH-1:0]  iact_signed = $signed(iact_val_pipe);
  wire signed [DATA_WGHT_BITWIDTH-1:0]  wght_signed = $signed(wght_val_pipe);
  wire signed [DATA_PSUM_BITWIDTH-1:0]  mac_out     = iact_signed * wght_signed;

  wire [FILTERS_WIDTH-1:0] m_max = (filters_reg_M0 == 0) ? 0 : filters_reg_M0 - 1;

  integer p;
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      current_state_computing <= IDLE;
      i_idx          <= 0;
      m_idx          <= 0;
      wght_flat      <= 0;
      psum_send_addr <= 0;
      mac_valid      <= 0;
      iact_val_pipe  <= 0;
      wght_val_pipe  <= 0;
      psum_wr_addr   <= 0;
      for (p = 0; p < PSUM_ADDR; p = p + 1)
        psum_spad[p] <= 0;
    end else begin
      mac_valid     <= 0;

      // Commit previous MAC result into psum SPad
      if (mac_valid) begin
        psum_spad[psum_wr_addr] <= psum_cur + mac_out;
      end

      case (current_state_computing)

        // -------------------------------------------------------------------
        IDLE: begin
          if (compute_i && iact_set && wght_set) begin
            // Zero psum SPad before a new compute pass
            for (p = 0; p < PSUM_ADDR; p = p + 1)
              psum_spad[p] <= 0;
            i_idx     <= 0;
            m_idx     <= 0;
            wght_flat <= 0;
            current_state_computing <= LOADING_1;
          end
        end

        // -------------------------------------------------------------------
        // LOADING_1: latch first iact/wght so CALCULATING has valid operands.
        LOADING_1: begin
          iact_val_pipe <= iact_src;
          wght_val_pipe <= wght_src;
          psum_wr_addr  <= m_idx;
          mac_valid     <= 1;
          // advance to the next (i,m) pair
          if (m_idx == m_max) begin
            m_idx     <= 0;
            i_idx     <= i_idx + 1;
          end else begin
            m_idx     <= m_idx + 1;
          end
          wght_flat <= wght_flat + 1;
          current_state_computing <= CALCULATING;
        end

        // -------------------------------------------------------------------
        CALCULATING: begin
          // Latch operands for the pair selected last cycle and fire a MAC.
          iact_val_pipe <= iact_src;
          wght_val_pipe <= wght_src;
          psum_wr_addr  <= m_idx;
          mac_valid     <= 1;

          if (i_idx == iact_addr_max_reg && m_idx == m_max) begin
            // Last (i,m) pair just latched; it commits next cycle.
            current_state_computing <= WAIT_TO_SEND_PSUM;
          end else if (m_idx == m_max) begin
            m_idx     <= 0;
            i_idx     <= i_idx + 1;
            wght_flat <= wght_flat + 1;
          end else begin
            m_idx     <= m_idx + 1;
            wght_flat <= wght_flat + 1;
          end
        end

        // -------------------------------------------------------------------
        // WAIT_TO_SEND_PSUM: final mac_valid commits via top-of-always.
        //                    Wait for psum_enable_i from upstream / controller.
        WAIT_TO_SEND_PSUM: begin
          psum_send_addr <= 0;
          if (psum_enable_i)
            current_state_computing <= SEND_PSUM;
        end

        // -------------------------------------------------------------------
        // SEND_PSUM: psum_enable_o is driven combinationally below.  Advance
        //            the readout address on each accepted handshake; the last
        //            address (m_max) returns to IDLE once accepted.
        SEND_PSUM: begin
          if (psum_ready_i) begin
            if (psum_send_addr == m_max) begin
              current_state_computing <= IDLE;
            end else begin
              psum_send_addr <= psum_send_addr + 1;
            end
          end
        end

        default: current_state_computing <= IDLE;
      endcase
    end
  end

  // =========================================================================
  // Psum output: add incoming bias/partial sum from upstream PE
  // =========================================================================
  wire [DATA_PSUM_BITWIDTH-1:0] psum_local = psum_spad[psum_send_addr];
  wire [DATA_PSUM_BITWIDTH-1:0] psum_accum = psum_local + psum_data_i[DATA_PSUM_BITWIDTH-1:0];

  assign psum_data_o  = {{(TRANS_BITWIDTH_PSUM-DATA_PSUM_BITWIDTH){1'b0}}, psum_accum};
  assign psum_ready_o = (current_state_computing == WAIT_TO_SEND_PSUM ||
                         current_state_computing == SEND_PSUM);
  // Valid throughout SEND_PSUM; combinational so it tracks psum_send_addr/
  // psum_data_o in the same cycle (no registered one-cycle skew on readout).
  assign psum_enable_o = (current_state_computing == SEND_PSUM);

  // =========================================================================
  // Systolic iact pass-through
  // =========================================================================
  generate
    if (SYSTOLIC_GEMM_EN != 0) begin : gen_systolic
      reg [DATA_IACT_BITWIDTH-1:0] iact_pass_data_reg;
      reg                           iact_pass_enable_reg;
      always @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
          iact_pass_data_reg   <= 0;
          iact_pass_enable_reg <= 0;
        end else begin
          iact_pass_data_reg   <= iact_pass_data_i;
          iact_pass_enable_reg <= iact_pass_enable_i;
        end
      end
      assign iact_pass_data_o   = iact_pass_data_reg;
      assign iact_pass_enable_o = iact_pass_enable_reg;
      assign iact_pass_ready_o  = iact_pass_ready_i;
    end else begin : gen_no_systolic
      assign iact_pass_data_o   = {DATA_IACT_BITWIDTH{1'b0}};
      assign iact_pass_enable_o = 1'b0;
      assign iact_pass_ready_o  = 1'b0;
    end
  endgenerate

  // =========================================================================
  // data_set (convenience wire matching PE.v interface)
  // =========================================================================
  wire data_set = iact_set && wght_set;

  // ============================================================================
  // FST Waveform Dump Configuration (for CocoTB simulation)
  // ============================================================================
`ifndef NO_TRACE
  reg[1023:0] fst_path;
  initial begin
    if (IS_TOPLEVEL) begin
      if ($value$plusargs("FST_PATH=%s", fst_path)) begin
        $dumpfile(fst_path);
        $dumpvars(0, PE_simple);
      end else begin
        $dumpfile("PE_simple.fst");
        $dumpvars(0, PE_simple);
      end
    end
  end
`endif

endmodule
