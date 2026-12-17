// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: RAM_DP_RW_generic
///
/// Generic implementation of RAM_DP_RW (registers, or what the synthesis tool infers): two read
/// ports and two write ports on one clock. Reads are registered (memout_a/b) and keep the word
/// until the next read of the port; Pipelined = 1 adds an output register. A read of an address
/// that is written in the same cycle is a collision: X and an $error in simulation, the old word
/// after synthesis. Two writes to the same address are not checked; port B wins.
///
/// Parameters:
///    AddrWidth - Address width, 2^AddrWidth words
///    DataWidth - Width of a word
///    Pipelined - 1: one more output register
///
/// Ports:
///    clk_i      - Clock
///    rd_en_a_i      - Read enable of port A
///    rd_en_b_i      - Read enable of port B
///    wr_en_a_i      - Write enable of port A
///    wr_en_b_i      - Write enable of port B
///    addr_r_a_i - Read address of port A
///    addr_r_b_i - Read address of port B
///    addr_w_a_i - Write address of port A
///    addr_w_b_i - Write address of port B
///    data_a_i   - Write data of port A
///    data_b_i   - Write data of port B
///    data_a_o   - Read data of port A
///    data_b_o   - Read data of port B
///

module RAM_DP_RW_generic #(
    parameter AddrWidth = 16,
    parameter DataWidth = 32,
    parameter Pipelined = 0
) (
    // Common clock
    input wire clk_i,
    // We deliberately leave out a reset here so that it is obvious 
    // that memory content is undefined prior to writing to it

    // read enable, active high
    input wire rd_en_a_i,
    input wire rd_en_b_i,
    // write enable, active high
    // when both rd_en and wr_en are deasserted, the RAM is inactive
    input wire wr_en_a_i,
    input wire wr_en_b_i,

    // address inputs
    input wire [AddrWidth-1:0] addr_r_a_i,
    input wire [AddrWidth-1:0] addr_r_b_i,
    input wire [AddrWidth-1:0] addr_w_a_i,
    input wire [AddrWidth-1:0] addr_w_b_i,

    // data inputs
    input wire [DataWidth-1:0] data_a_i,
    input wire [DataWidth-1:0] data_b_i,

    // data outputs
    output reg [DataWidth-1:0] data_a_o,
    output reg [DataWidth-1:0] data_b_o
);

  localparam Depth = 2 ** AddrWidth;

  reg [DataWidth-1:0] mem[0:Depth-1];

  reg [DataWidth-1:0] memout_a;
  reg [DataWidth-1:0] memout_b;

  // write process
  always @(posedge clk_i) begin
    if (wr_en_a_i) begin
      mem[addr_w_a_i] <= data_a_i;
    end

    if (wr_en_b_i) begin
      mem[addr_w_b_i] <= data_b_i;
    end
  end

  //read process
  always @(posedge clk_i) begin
    if (rd_en_a_i) begin
      memout_a <= mem[addr_r_a_i];

      // cadence synthesis_off
      // synopsys translate_off
      // In standard cell memory, concurrent read and write access should not lead to undefined behavior,
      // but it's probably still a good idea not to allow it
`ifndef SYNTHESIS
      if (wr_en_a_i && addr_r_a_i == addr_w_a_i) begin
        $error("Collision between Port A/Read and Port A/Write");
        memout_a <= {DataWidth{1'bx}};
      end

      if (wr_en_b_i && addr_r_a_i == addr_w_b_i) begin
        $error("Collision between Port A/Read and Port B/Write");
        memout_a <= {DataWidth{1'bx}};
      end
`endif
      // synopsys translate_on
      // cadence synthesis_on
    end

    if (rd_en_b_i) begin
      memout_b <= mem[addr_r_b_i];

      // cadence synthesis_off
      // synopsys translate_off
`ifndef SYNTHESIS
      if (wr_en_a_i && addr_r_b_i == addr_w_a_i) begin
        $error("Collision between Port B/Read and Port A/Write");
        memout_b <= {DataWidth{1'bx}};
      end

      if (wr_en_b_i && addr_r_b_i == addr_w_b_i) begin
        $error("Collision between Port B/Read and Port B/Write");
        memout_b <= {DataWidth{1'bx}};
      end
`endif
      // synopsys translate_on
      // cadence synthesis_on
    end
  end


  // output
  generate
    if (Pipelined) begin : gen_pipelined
      always @(posedge clk_i) begin
        data_a_o <= memout_a;
        data_b_o <= memout_b;
      end
    end else begin : gen_not_pipelined
      always @(*) begin
        data_a_o = memout_a;
        data_b_o = memout_b;
      end
    end
  endgenerate
endmodule
