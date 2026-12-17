// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: RAM_DP
///
/// RAM with one read port and one write port on one clock, active-high enables; a wrapper around
/// RAM_DP_generic (used by SPad_DP). data_o shows the word one cycle after rd_en_i (two with
/// Pipelined = 1). In a cycle without rd_en_i the read register becomes X (undefined after
/// synthesis), so data_o only holds the word in the cycle after the read. Reading the address that
/// is written in the same cycle is a collision: X and an error in simulation. No reset.
///
/// Parameters:
///    AddrWidth - Address width, 2^AddrWidth words
///    DataWidth - Width of a word
///    Pipelined - 1: one more output register
///
/// Ports:
///    clk_i    - Clock
///    rd_en_i  - Read enable
///    wr_en_i  - Write enable
///    addr_r_i - Read address
///    addr_w_i - Write address
///    data_i   - Write data
///    data_o   - Read data
///

module RAM_DP #(
    parameter AddrWidth = 16,
    parameter DataWidth = 32,
    parameter Pipelined = 0
) (
    input wire clk_i,
    // We deliberately leave out a reset here so that it is obvious 
    // that memory content is undefined prior to writing to it

    // read enable, active high
    input wire rd_en_i,
    // write enable, active high
    // when both rd_en and wr_en are deasserted, the RAM is inactive
    input wire wr_en_i,

    // address input
    input wire [AddrWidth-1:0] addr_r_i,
    input wire [AddrWidth-1:0] addr_w_i,

    // data input
    input wire [DataWidth-1:0] data_i,

    // data output
    output wire [DataWidth-1:0] data_o
);


  RAM_DP_generic #(
      .AddrWidth(AddrWidth),
      .DataWidth(DataWidth),
      .Pipelined(Pipelined)
  ) impl (
      .clkA(clk_i),
      .clkB(clk_i),

      .cenA(!(rd_en_i)),
      .cenB(!(wr_en_i)),

      .aA(addr_r_i),
      .aB(addr_w_i),

      .d (data_i),
      .q (data_o)
  );

endmodule
