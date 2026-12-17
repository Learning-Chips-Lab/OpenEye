// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: multiplier
///
/// Registered signed multiplier of a PE: product = factor_1 * factor_2 one cycle later, 0 while
/// multiplier_en_i is low. The product is cut to DATA_WIDTH_PROD bits, there is no saturation.
/// DATATYPE selects between two generate branches that are identical: there is no fixed-point mode.
///
/// Parameters:
///    DATATYPE        - 0: integer; 1: reserved for fixed point, currently the same as 0
///    DATA_WIDTH_FAC1 - Width of factor_1
///    DATA_WIDTH_FAC2 - Width of factor_2
///    DATA_WIDTH_PROD - Width of product
///
/// Ports:
///    clk_i           - Clock
///    rst_ni          - Asynchronous reset, active low
///    multiplier_en_i - 1: register the product, 0: register 0
///    factor_1        - First factor (signed)
///    factor_2        - Second factor (signed)
///    product         - Registered product
///

module multiplier #(
    parameter DATATYPE        = 0,
    parameter DATA_WIDTH_FAC1 = 8,
    parameter DATA_WIDTH_FAC2 = 8,
    parameter DATA_WIDTH_PROD = 20
) (
    input                                   clk_i,
    input                                   rst_ni,
    input                                   multiplier_en_i,
    input  signed     [DATA_WIDTH_FAC1-1:0] factor_1,
    input  signed     [DATA_WIDTH_FAC2-1:0] factor_2,
    output reg signed [DATA_WIDTH_PROD-1:0] product
);
  generate
    if (DATATYPE == 0) begin : gen_integer
      always @(posedge clk_i, negedge rst_ni) begin
        if (!rst_ni) begin  ///Reset
          product <= 0;
        end else begin
          if (multiplier_en_i) begin
            product <= factor_1 * factor_2;
          end else begin
            product <= 0;
          end
        end
      end
    end else begin : gen_fixed_point
      always @(posedge clk_i, negedge rst_ni) begin
        if (!rst_ni) begin  ///Reset
          product <= 0;
        end else begin
          if (multiplier_en_i) begin
            product <= factor_1 * factor_2;
          end else begin
            product <= 0;
          end
        end
      end

    end
  endgenerate
endmodule
