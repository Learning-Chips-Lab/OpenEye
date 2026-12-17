// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

// -----------------------------------------------------------------------
// pagu
//
// Programmable address generation unit: LEVELS nested loops, level 0 is the
// innermost one. Level l runs limit_i[l] + 1 times and adds inc_i[l] to the
// address it had at its last step. All levels below start from there again.
//
// Unused levels have limit 0. open_eye/layer_parameters.py removes them and
// puts the used ones into the lowest levels, so only their number matters.
// After the last step of the whole nest the address is 0 again.
// -----------------------------------------------------------------------
module pagu #(
    parameter LEVELS      = 5,
    parameter LIMIT_WIDTH = 16,
    parameter ADDR_WIDTH  = 16
) (
    input  wire                          clk_i,
    input  wire                          rst_ni,
    input  wire                          clear_i,  // Back to the start, has priority over step_i
    input  wire                          step_i,   // Go to the next address
    input  wire [LEVELS*LIMIT_WIDTH-1:0] limit_i,  // Runs of every level minus 1
    input  wire [ LEVELS*ADDR_WIDTH-1:0] inc_i,
    output wire [        ADDR_WIDTH-1:0] addr_o,
    output reg  [        ADDR_WIDTH-1:0] next_o    // Address after the next step
);

  reg [LEVELS*LIMIT_WIDTH-1:0] cnt;
  reg [ LEVELS*ADDR_WIDTH-1:0] base;     // Address of every level at its last step
  reg [            LEVELS-1:0] advance;  // Levels that take part in the next step
  reg [            LEVELS-1:0] last;     // Levels in their last run

  assign addr_o = base[0+:ADDR_WIDTH];

  integer l;
  always @(*) begin
    next_o = {ADDR_WIDTH{1'b0}};
    for (l = 0; l < LEVELS; l = l + 1) begin
      last[l]    = cnt[l*LIMIT_WIDTH+:LIMIT_WIDTH] == limit_i[l*LIMIT_WIDTH+:LIMIT_WIDTH];
      advance[l] = 1'b1;
    end
    for (l = 1; l < LEVELS; l = l + 1) begin
      advance[l] = advance[l-1] & last[l-1];
    end
    // The outermost level that advances gives the next address.
    for (l = 0; l < LEVELS; l = l + 1) begin
      if (advance[l] & !last[l]) begin
        next_o = base[l*ADDR_WIDTH+:ADDR_WIDTH] + inc_i[l*ADDR_WIDTH+:ADDR_WIDTH];
      end
    end
  end

  integer s;
  always @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin
      cnt  <= {(LEVELS*LIMIT_WIDTH) {1'b0}};
      base <= {(LEVELS*ADDR_WIDTH) {1'b0}};
    end else if (clear_i) begin
      cnt  <= {(LEVELS*LIMIT_WIDTH) {1'b0}};
      base <= {(LEVELS*ADDR_WIDTH) {1'b0}};
    end else if (step_i) begin
      for (s = 0; s < LEVELS; s = s + 1) begin
        if (advance[s]) begin
          cnt[s*LIMIT_WIDTH+:LIMIT_WIDTH] <= last[s] ? {LIMIT_WIDTH{1'b0}} : cnt[s*LIMIT_WIDTH+:LIMIT_WIDTH] + 1'b1;
          base[s*ADDR_WIDTH+:ADDR_WIDTH]  <= next_o;
        end
      end
    end
  end

endmodule
