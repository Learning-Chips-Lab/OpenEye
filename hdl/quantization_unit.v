// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: quantization_unit
///
/// Requantizes a psum to OUT_WIDTH bits (used in psum_pipeline.v, TRANS_WORDS instances):
///   quantized_value = clamp((quant_mant * (psum_data + quant_offset)) >>> current_shift)
/// in three register stages: 1. sum, 2. product, 3. arithmetic shift and saturation to the
/// signed OUT_WIDTH range. A result appears three enabled cycles after its inputs; en_i = 0
/// holds all stages. There is no valid output, the caller counts the cycles. The sum is one bit
/// wider than its operands and the product MANT_WIDTH bits wider, so neither overflows.
///
/// Parameters:
///    PSUM_WIDTH   - Width of psum_data
///    MANT_WIDTH   - Width of quant_mant
///    OFFSET_WIDTH - Width of quant_offset
///    SHIFT_WIDTH  - Width of current_shift
///    OUT_WIDTH    - Width of quantized_value
///
/// Ports:
///    clk_i           - Clock
///    rst_n           - Asynchronous reset, active low
///    en_i            - 1: advance the pipeline, 0: hold all stages
///    quant_mant      - Factor of the filter (signed)
///    psum_data       - Psum (signed)
///    quant_offset    - Offset of the filter, added before the multiplication (signed)
///    current_shift   - Arithmetic right shift after the multiplication
///    quantized_value - Saturated result, three enabled cycles after the inputs
///
module quantization_unit #(
    parameter PSUM_WIDTH   = 32,   // width of one PSUM word (psum_buffer_data_r slice)
    parameter MANT_WIDTH   = 8,    // width of quant_mant
    parameter OFFSET_WIDTH = 16,   // width of quant_offset
    parameter SHIFT_WIDTH  = 5,    // width of current_shift
    parameter OUT_WIDTH    = 8    // width of quantized_value
) (
    input  wire                           clk_i,
    input  wire                           rst_n,          // asynchronous, active-low reset
    input  wire                           en_i,           // 0: hold all pipeline stages

    input  wire signed [MANT_WIDTH-1:0]   quant_mant,      // quantization multiplier (per filter)
    input  wire signed [PSUM_WIDTH-1:0]   psum_data,       // raw accumulated PSUM word
    input  wire signed [OFFSET_WIDTH-1:0] quant_offset,    // quantization offset (per filter)
    input  wire        [SHIFT_WIDTH-1:0]  current_shift,   // arithmetic right-shift amount

    output reg  signed [OUT_WIDTH-1:0]    quantized_value // saturated result, three enabled cycles after the inputs
);

    // Internal widths sized to avoid overflow in the intermediate steps.
    localparam SUM_WIDTH  = ((PSUM_WIDTH > OFFSET_WIDTH) ? PSUM_WIDTH : OFFSET_WIDTH) + 1;
    localparam PROD_WIDTH = SUM_WIDTH + MANT_WIDTH;

    // ---------------------------------------------------------------
    // Stage 1: sum = psum_data + quant_offset
    // ---------------------------------------------------------------
    // Both operands sign-extended to the width of the sum.
    wire signed [SUM_WIDTH-1:0]  psum_data_ext =
        $signed({{(SUM_WIDTH-PSUM_WIDTH){psum_data[PSUM_WIDTH-1]}}, psum_data});
    wire signed [SUM_WIDTH-1:0]  quant_offset_ext =
        $signed({{(SUM_WIDTH-OFFSET_WIDTH){quant_offset[OFFSET_WIDTH-1]}}, quant_offset});
    reg signed [SUM_WIDTH-1:0]   sum_s1;
    reg signed [MANT_WIDTH-1:0]  mant_s1;
    reg        [SHIFT_WIDTH-1:0] shift_s1;

    always @(posedge clk_i or negedge rst_n) begin
        if (!rst_n) begin
            sum_s1   <= {SUM_WIDTH{1'b0}};
            mant_s1  <= {MANT_WIDTH{1'b0}};
            shift_s1 <= {SHIFT_WIDTH{1'b0}};
        end else if (en_i) begin
            sum_s1   <= psum_data_ext + quant_offset_ext;
            mant_s1  <= quant_mant;
            shift_s1 <= current_shift;
        end
    end

    // ---------------------------------------------------------------
    // Stage 2: prod = mant_s1 * sum_s1
    // ---------------------------------------------------------------
    reg signed [PROD_WIDTH-1:0]  prod_s2;
    reg        [SHIFT_WIDTH-1:0] shift_s2;

    always @(posedge clk_i or negedge rst_n) begin
        if (!rst_n) begin
            prod_s2  <= {PROD_WIDTH{1'b0}};
            shift_s2 <= {SHIFT_WIDTH{1'b0}};
        end else if (en_i) begin
            prod_s2  <= mant_s1 * sum_s1;
            shift_s2 <= shift_s1;
        end
    end

    // ---------------------------------------------------------------
    // Stage 3: quantized_value = clamp(prod_s2 >>> shift_s2)
    // ---------------------------------------------------------------
    wire signed [PROD_WIDTH-1:0] shifted = prod_s2 >>> shift_s2;
    // The value fits if all bits above the output sign bit equal the sign.
    wire fits = (shifted[PROD_WIDTH-1:OUT_WIDTH-1] == {(PROD_WIDTH-OUT_WIDTH+1){shifted[PROD_WIDTH-1]}});

    always @(posedge clk_i or negedge rst_n) begin
        if (!rst_n) begin
            quantized_value <= {OUT_WIDTH{1'b0}};
        end else if (en_i) begin
            quantized_value <= fits ? shifted[OUT_WIDTH-1:0] : {shifted[PROD_WIDTH-1], {(OUT_WIDTH-1){!shifted[PROD_WIDTH-1]}}};
        end
    end

endmodule
