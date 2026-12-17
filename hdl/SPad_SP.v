// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: SPad_SP
///
/// Single-port scratchpad of a PE: a RAM_SP without write mask and without output register.
/// A write (we_i) has priority over a read (re_i). data_o shows the word one cycle after re_i
/// and keeps it until the next read. No reset: the content is undefined until it is written.
///
/// Parameters:
///    DATA_WIDTH - Width of a word
///    ADDR_WIDTH - Address width, 2^ADDR_WIDTH words
///
/// Ports:
///    clk_i  - Clock
///    re_i   - Read enable
///    we_i   - Write enable, has priority over re_i
///    addr_i - Address of the read or the write
///    data_i - Write data
///    data_o - Read data
///

module SPad_SP #(
    parameter DATA_WIDTH = 8,
    parameter ADDR_WIDTH = 10
) (
    input clk_i,

    // No reset port: the spad may be built as an SRAM, whose content cannot be reset.
    //input                         rst_ni,

    input                   re_i,
    input                   we_i,
    input  [ADDR_WIDTH-1:0] addr_i,
    input  [DATA_WIDTH-1:0] data_i,
    output [DATA_WIDTH-1:0] data_o
);

  RAM_SP #(
      .AddrWidth(ADDR_WIDTH),
      .DataWidth(DATA_WIDTH),
      .Pipelined(0)
  ) ram (
      .clk_i  (clk_i),
      .rd_en_i(re_i),
      .wr_en_i(we_i),
      .addr_i (addr_i),
      .data_i (data_i),
      .wr_mask_i(1'b0),
      .data_o (data_o)
  );

endmodule
