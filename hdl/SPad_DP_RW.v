// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: SPad_DP_RW
///
/// Scratchpad of a PE with two read ports and two write ports (A and B): a RAM_DP_RW without
/// output register. A read port shows the word one cycle after its read enable and keeps it
/// until its next read. Reading an address that is written in the same cycle is a collision
/// (X and an error in simulation, see RAM_DP_RW_generic). Two writes to the same address are not
/// checked; port B wins. No reset.
///
/// Parameters:
///    DATA_WIDTH - Width of a word
///    ADDR_WIDTH - Address width, 2^ADDR_WIDTH words
///
/// Ports:
///    clk_i      - Clock
///    re_a_i     - Read enable of port A
///    re_b_i     - Read enable of port B
///    we_a_i     - Write enable of port A
///    we_b_i     - Write enable of port B
///    addr_r_a_i - Read address of port A
///    addr_r_b_i - Read address of port B
///    addr_w_a_i - Write address of port A
///    addr_w_b_i - Write address of port B
///    data_a_i   - Write data of port A
///    data_b_i   - Write data of port B
///    data_a_o   - Read data of port A
///    data_b_o   - Read data of port B
///

module SPad_DP_RW #(
    parameter DATA_WIDTH = 8,
    parameter ADDR_WIDTH = 10
) (
    input wire clk_i,

    // No reset port, although standard cells could be reset: the interface stays the same as
    // that of an SRAM.
    //input                           rst_ni,

    input wire re_a_i,
    input wire re_b_i,

    input wire we_a_i,
    input wire we_b_i,

    input wire [ADDR_WIDTH-1:0] addr_r_a_i,
    input wire [ADDR_WIDTH-1:0] addr_r_b_i,
    input wire [ADDR_WIDTH-1:0] addr_w_a_i,
    input wire [ADDR_WIDTH-1:0] addr_w_b_i,

    input wire [DATA_WIDTH-1:0] data_a_i,
    input wire [DATA_WIDTH-1:0] data_b_i,

    output wire [DATA_WIDTH-1:0] data_a_o,
    output wire [DATA_WIDTH-1:0] data_b_o
);


  RAM_DP_RW #(
      .AddrWidth(ADDR_WIDTH),
      .DataWidth(DATA_WIDTH),
      .Pipelined(0)
  ) ram (
      .clk_i     (clk_i),
      .re_a_i    (re_a_i),
      .re_b_i    (re_b_i),
      .we_a_i    (we_a_i),
      .we_b_i    (we_b_i),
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
