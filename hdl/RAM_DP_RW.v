// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: RAM_DP_RW
///
/// Memory with two read ports and two write ports (A and B) on one clock. Wrapper that hides the
/// implementation; the only one is RAM_DP_RW_generic. A read port shows the word one cycle after
/// its read enable (two with Pipelined = 1) and keeps it until its next read. See
/// RAM_DP_RW_generic for collisions. No reset: the content is undefined until it is written.
///
/// Parameters:
///    AddrWidth      - Address width, 2^AddrWidth words
///    DataWidth      - Width of a word
///    Pipelined      - 1: one more output register
///    Implementation - Not used, there is only the generic implementation
///
/// Ports:
///    clk_i      - Clock
///    re_a_i         - Read enable of port A
///    re_b_i         - Read enable of port B
///    we_a_i         - Write enable of port A
///    we_b_i         - Write enable of port B
///    addr_r_a_i - Read address of port A
///    addr_r_b_i - Read address of port B
///    addr_w_a_i - Write address of port A
///    addr_w_b_i - Write address of port B
///    data_a_i   - Write data of port A
///    data_b_i   - Write data of port B
///    data_a_o   - Read data of port A
///    data_b_o   - Read data of port B
///

module RAM_DP_RW #(
    parameter AddrWidth = 16,
    parameter DataWidth = 32,
    parameter Pipelined = 0,

    // Hint for physical implementation.
    parameter Implementation = "generic"
) (
    // Common clock
    input wire clk_i,
    // We deliberately leave out a reset here so that it is obvious 
    // that memory content is undefined prior to writing to it

    // read enable, active high
    input wire re_a_i,
    input wire re_b_i,
    // write enable, active high
    // when both rd_en and wr_en are deasserted, the RAM is inactive
    input wire we_a_i,
    input wire we_b_i,

    // address input
    input wire [AddrWidth-1:0] addr_r_a_i,
    input wire [AddrWidth-1:0] addr_r_b_i,
    input wire [AddrWidth-1:0] addr_w_a_i,
    input wire [AddrWidth-1:0] addr_w_b_i,

    // data input
    input wire [DataWidth-1:0] data_a_i,
    input wire [DataWidth-1:0] data_b_i,

    // data output
    output wire [DataWidth-1:0] data_a_o,
    output wire [DataWidth-1:0] data_b_o
);


  RAM_DP_RW_generic #(
      .AddrWidth(AddrWidth),
      .DataWidth(DataWidth),
      .Pipelined(Pipelined)
  ) impl (
      .clk_i     (clk_i),
      .rd_en_a_i (re_a_i),
      .rd_en_b_i (re_b_i),
      .wr_en_a_i (we_a_i),
      .wr_en_b_i (we_b_i),
      .addr_r_a_i(addr_r_a_i),
      .addr_r_b_i(addr_r_b_i),
      .addr_w_a_i(addr_w_a_i),
      .addr_w_b_i(addr_w_b_i),
      .data_a_i  (data_a_i),
      .data_b_i  (data_b_i),
      .data_a_o  (data_a_o),
      .data_b_o  (data_b_o)
  );

endmodule
