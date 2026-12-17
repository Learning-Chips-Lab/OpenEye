// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: mux_iact
///
/// Iact input selection of a PE: passes the data (a_i) and the enable (b_i) of the input sel_i
/// on and sends the ready of the PE (c_i) to all inputs (c_o). With sel_i >= I_COUNT no input is
/// selected and a_o and b_o are 0. Combinational.
///
/// Parameters:
///    WIDTH   - Width of the data of one input
///    I_COUNT - Number of inputs
///
/// Ports:
///    a_i   - Data of all inputs, input k in bits [k*WIDTH +: WIDTH]
///    b_i   - Enable of every input
///    c_o   - Ready to every input, a copy of c_i
///    sel_i - Selected input; I_COUNT or more: none
///    a_o   - Data of the selected input, 0 without selection
///    b_o   - Enable of the selected input, 0 without selection
///    c_i   - Ready of the PE
///

module mux_iact #(
    parameter WIDTH   = 24,
    parameter I_COUNT = 3
) (
    input      [    WIDTH*I_COUNT-1:0] a_i,
    input      [          I_COUNT-1:0] b_i,
    output reg [          I_COUNT-1:0] c_o,
    input      [$clog2(I_COUNT+1)-1:0] sel_i,
    output reg [            WIDTH-1:0] a_o,
    output reg                         b_o,
    input                              c_i
);
  integer j;

always @* begin : configure_mux
    if (sel_i < I_COUNT) begin
      a_o = a_i[sel_i*WIDTH +: WIDTH];
      b_o = b_i[sel_i];
    end else begin
      a_o = 0;
      b_o = 0;
    end
    for (j = 0; j < I_COUNT; j = j + 1) begin
      c_o[j] = c_i;
    end
  end

endmodule
