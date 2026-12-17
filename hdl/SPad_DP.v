// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: SPad_DP
///
/// Scratchpad of a PE with one read and one write port: a RAM_DP without output register.
/// data_o shows the word one cycle after re_i; after a cycle without re_i it is X (undefined
/// after synthesis), see RAM_DP_generic. Reading the address that is written in the same cycle
/// is a collision: X and an error in simulation. No reset.
///
/// Parameters:
///    DATA_WIDTH - Width of a word
///    ADDR_WIDTH - Address width, 2^ADDR_WIDTH words
///
/// Ports:
///    clk_i    - Clock
///    re_i     - Read enable
///    we_i     - Write enable
///    addr_r_i - Read address
///    addr_w_i - Write address
///    data_i   - Write data
///    data_o   - Read data
///

module SPad_DP #(
    parameter DATA_WIDTH = 8,
    parameter ADDR_WIDTH = 10
) (
    input wire clk_i,

    // No reset port: the spad may be built as an SRAM, whose content cannot be reset.
    //input                         rst_ni,

    input  wire                  re_i,
    input  wire                  we_i,
    input  wire [ADDR_WIDTH-1:0] addr_r_i,
    input  wire [ADDR_WIDTH-1:0] addr_w_i,
    input  wire [DATA_WIDTH-1:0] data_i,
    output wire [DATA_WIDTH-1:0] data_o
);

  RAM_DP #(
      .AddrWidth(ADDR_WIDTH),
      .DataWidth(DATA_WIDTH),
      .Pipelined(0)
  ) ram (
      .clk_i   (clk_i),
      .rd_en_i (re_i),
      .wr_en_i (we_i),
      .addr_r_i(addr_r_i),
      .addr_w_i(addr_w_i),
      .data_i  (data_i),
      .data_o  (data_o)
  );
endmodule
