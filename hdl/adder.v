// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: adder
///
/// Registered signed adder: sum_o = summand_1_i + summand_2_i one cycle later, 0 while adder_en_i
/// is low. The sum keeps DATA_WIDTH_SUM bits, an overflow wraps around.
///
/// Parameters:
///   DATA_WIDTH_SUM:   Width of the summands and of the sum
///   RESET_VALUE:      Value of sum_o during reset
///
/// Ports:
///   clk_i:            Clock
///   rst_ni:           Asynchronous reset, active low
///   adder_en_i:       1: register the sum, 0: register 0
///   summand_1_i:      First summand (signed)
///   summand_2_i:      Second summand (signed)
///   sum_o:            Registered sum (signed)
///

module adder #(
    parameter DATA_WIDTH_SUM = 20,
    parameter RESET_VALUE = 0
) (
    input                                  clk_i,
    input                                  rst_ni,
    input                                  adder_en_i,
    input  signed     [DATA_WIDTH_SUM-1:0] summand_1_i,
    input  signed     [DATA_WIDTH_SUM-1:0] summand_2_i,
    output reg signed [DATA_WIDTH_SUM-1:0] sum_o
);

  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin  // Reset
      sum_o <= RESET_VALUE;
    end else begin
      if (adder_en_i) begin
        sum_o <= summand_1_i + summand_2_i;
      end else begin  // Set to 0, if `adder_en_i` is low
        sum_o <= 0;
      end
    end
  end
endmodule
