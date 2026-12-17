// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: delay_cluster
///
/// Delay line between the psum routers and the psum output of a cluster (OpenEye_Cluster): data and
/// enable are delayed by NUM_STAGES cycles, ready by one cycle. The delay is fixed: delay_psum_glb_i
/// is not used (a selectable delay would also need a chain for ready). Every stage costs
/// DATA_BITWIDTH + 1 flip-flops. NUM_STAGES comes from PSUM_DELAY_STAGES (FPGA documentation 3.7).
///
/// Parameters:
///    DATA_BITWIDTH - Width of data_i and data_o
///    DELAY_WIDTH   - Width of delay_psum_glb_i
///    NUM_STAGES    - Delay of data and enable in cycles, at least 1
///
/// Ports:
///    clk_i            - Clock
///    rst_ni           - Asynchronous reset, active low
///    data_i           - Psums from the router
///    enable_i         - data_i is valid
///    ready_i          - Ready of the receiving side
///    data_o           - data_i delayed by NUM_STAGES cycles
///    enable_o         - enable_i delayed by NUM_STAGES cycles
///    ready_o          - ready_i delayed by one cycle
///    delay_psum_glb_i - Not used
///

module delay_cluster #(
    parameter integer DATA_BITWIDTH = 20,
    parameter integer DELAY_WIDTH   = 6,
    parameter integer NUM_STAGES    = 22
) (
    input                       clk_i,
    input                       rst_ni,

    input  [DATA_BITWIDTH-1:0] data_i,
    input                       enable_i,
    input                       ready_i,

    output reg [DATA_BITWIDTH-1:0] data_o,
    output reg                     enable_o,
    output reg                     ready_o,
    input [DELAY_WIDTH-1:0]                    delay_psum_glb_i
);

  // Delay registers for data, enable, and ready signals
  reg [NUM_STAGES*DATA_BITWIDTH-1:0] data_regs;
  reg [NUM_STAGES-1:0]               enable_regs;
  reg                                ready_reg;  // ready is delayed by one cycle only

  // Input of every stage: data_i for stage 0, otherwise the stage before
  wire [NUM_STAGES*DATA_BITWIDTH-1:0] data_stage;
  wire [NUM_STAGES-1:0]               enable_stage;

  // Generate shift register update logic
  generate
    genvar i;
    for (i = 0; i < NUM_STAGES; i = i + 1) begin : gen_data_shift
      if (i == 0) begin : gen_first
        assign data_stage[i*DATA_BITWIDTH +: DATA_BITWIDTH] = data_i;
      end else begin : gen_next
        assign data_stage[i*DATA_BITWIDTH +: DATA_BITWIDTH] = data_regs[(i-1)*DATA_BITWIDTH +: DATA_BITWIDTH];
      end
    end
  endgenerate

  generate
    for (i = 0; i < NUM_STAGES; i = i + 1) begin : gen_enable_shift
      if (i == 0) begin : gen_first
        assign enable_stage[i] = enable_i;
      end else begin : gen_next
        assign enable_stage[i] = enable_regs[i-1];
      end
    end
  endgenerate

  // Update registers on clock edge
  always @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin
      data_regs   <= 0;
      enable_regs <= 0;
      ready_reg   <= 0;
    end else begin
      data_regs   <= data_stage;
      enable_regs <= enable_stage;
      ready_reg   <= ready_i;
    end
  end

  // Output of the last stage. The delay is fixed; delay_psum_glb_i is not used. A delay
  // selected by delay_psum_glb_i would also need a chain of ready registers like enable_regs.
  integer idx;
  always @(*) begin
    idx       = NUM_STAGES - 1;
    data_o    = data_regs[idx*DATA_BITWIDTH +: DATA_BITWIDTH];
    enable_o  = enable_regs[idx];
    ready_o   = ready_reg;
  end

endmodule

