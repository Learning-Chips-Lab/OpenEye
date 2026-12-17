// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: dsp_unit
///
/// Multiply-add stage of a PE for DSP blocks (used by PE.v with USE_DSP=1). It registers
/// a_in * b_in, then registers c_in + product (adder_sel_i = 0) or c_in + d_in (adder_sel_i = 1).
/// A product therefore reaches p_out two cycles after a_in/b_in. A disabled stage loads 0.
/// The reset is synchronous like the registers of a DSP block.
///
/// Parameters:
///    DATA_WIDTH_FAC1 - Width of a_in
///    DATA_WIDTH_FAC2 - Width of b_in
///    DATA_WIDTH_ADDI - Width of c_in, d_in and p_out
///    DATA_WIDTH_PROD - Width of the product register, DATA_WIDTH_FAC1 + DATA_WIDTH_FAC2
///
/// Ports:
///    clk_i       - Clock
///    rst_ni      - Synchronous reset, active low
///    multi_en_i  - 1: register a_in * b_in, 0: register 0
///    adder_en_i  - 1: register the sum, 0: register 0
///    adder_sel_i - 0: c_in + product, 1: c_in + d_in
///    a_in        - First factor (signed)
///    b_in        - Second factor (signed)
///    c_in        - First summand (signed)
///    d_in        - Second summand for adder_sel_i = 1 (signed)
///    p_out       - Registered sum
///

(* use_dsp = "yes" *)
module dsp_unit #(
    parameter DATA_WIDTH_FAC1 = 1,
    parameter DATA_WIDTH_FAC2 = 1,
    parameter DATA_WIDTH_ADDI = 20,
    parameter DATA_WIDTH_PROD = DATA_WIDTH_FAC1+DATA_WIDTH_FAC2
) (
    input                               clk_i,
    input                               rst_ni,
    input                               multi_en_i,
    input                               adder_en_i,
    input                               adder_sel_i,
    input signed  [DATA_WIDTH_FAC1-1:0] a_in,
    input signed  [DATA_WIDTH_FAC2-1:0] b_in,
    input signed  [DATA_WIDTH_ADDI-1:0] c_in,
    input signed  [DATA_WIDTH_ADDI-1:0] d_in,
    output signed [DATA_WIDTH_ADDI-1:0] p_out
);
    reg signed [DATA_WIDTH_PROD-1:0] m_reg;
    reg signed [DATA_WIDTH_ADDI-1:0] p_reg;
    // Product sign-extended to the adder width
    wire signed [DATA_WIDTH_ADDI-1:0] m_ext =
        $signed({{(DATA_WIDTH_ADDI-DATA_WIDTH_PROD){m_reg[DATA_WIDTH_PROD-1]}}, m_reg});

    always @(posedge clk_i) begin
        if (!rst_ni) begin
            m_reg <= 0;
            p_reg <= 0;
        end else begin
            if (multi_en_i) begin
                m_reg <= a_in * b_in;
            end else begin
                m_reg <= 0;
            end
            if (adder_en_i) begin
                p_reg <= (!adder_sel_i) ? (c_in + m_ext) : (c_in + d_in);
            end else begin
                p_reg <= 0;
            end
        end
    end
    assign p_out = p_reg;
endmodule
