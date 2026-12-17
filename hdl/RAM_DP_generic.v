// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: RAM_DP_generic
///
/// Generic implementation of RAM_DP (registers, or what the synthesis tool infers) with read
/// port A and write port B. Every port has its own clock and an active-low enable; RAM_DP connects
/// the same clock to both. The read is registered (memout); Pipelined = 1 adds an output register.
/// In a cycle without read (cenA = 1) memout becomes X. A read of the address that is written in
/// the same cycle gives X and an $error in simulation; after synthesis memout keeps its last value.
/// No reset.
///
/// Parameters:
///    AddrWidth - Address width, 2^AddrWidth words
///    DataWidth - Width of a word
///    Pipelined - 1: one more output register
///
/// Ports:
///    clkA - Clock of the read port
///    clkB - Clock of the write port
///    cenA - Read enable, active low
///    cenB - Write enable, active low
///    aA   - Read address
///    aB   - Write address
///    d    - Write data
///    q    - Read data
///

module RAM_DP_generic #(
    parameter AddrWidth = 12,
    parameter DataWidth = 8,
    parameter Pipelined = 0
) (
    input wire clkA,
    input wire clkB,

    input wire cenA,
    input wire cenB,

    input wire [AddrWidth-1:0] aA,
    input wire [AddrWidth-1:0] aB,

    input  wire [DataWidth-1:0] d,
    output reg  [DataWidth-1:0] q
);

  reg [DataWidth-1:0] mem    [0:(2**AddrWidth)-1];

  reg [DataWidth-1:0] memout;

  generate
    if (Pipelined) begin : gen_pipelined
      always @(posedge clkA) q <= memout;
    end else begin : gen_not_pipelined
      always @* q = memout;
    end
  endgenerate

  // No async. set or reset for FF
  always @(posedge clkB) begin
    if (!cenB) begin
      mem[aB] <= d;
    end
  end

  always @(posedge clkA) begin
    if (!cenA) begin
      if (!cenB && aA == aB) begin
        // cadence synthesis_off
`ifndef SYNTHESIS
        $error("R/W collision in DP sram");
        memout <= {DataWidth{1'bx}};
`endif
        // cadence synthesis_on
      end else begin
        memout <= mem[aA];
      end
    end else begin
      memout <= {DataWidth{1'bx}};
    end
  end

endmodule
