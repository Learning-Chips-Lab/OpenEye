// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: mux2
///
/// 2-to-1 multiplexer: y_o = sel_i ? a_in : b_in, combinational.
///
/// Parameters:
///    DATA_WIDTH - Width of a_in, b_in and y_o
///
/// Ports:
///    a_in  - Selected with sel_i = 1
///    b_in  - Selected with sel_i = 0
///    sel_i - Select
///    y_o   - Output
///

module mux2 #(
    parameter DATA_WIDTH = 20
) (
    input  [DATA_WIDTH-1:0] a_in,
    input  [DATA_WIDTH-1:0] b_in,
    input                   sel_i,
    output [DATA_WIDTH-1:0] y_o
);

  assign y_o = sel_i ? a_in : b_in;

endmodule
