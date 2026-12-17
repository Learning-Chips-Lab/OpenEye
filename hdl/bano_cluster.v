// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: bano_cluster
///
/// Batch-normalization stub: shifts every DATA_BITWIDTH-bit value right by bn_offset_i (a logical
/// shift, the data is unsigned) and passes enable and ready through. Not instantiated in the current
/// design. data_i and data_o are only DATA_BITWIDTH bits wide, which fits SERIAL = 1; with
/// SERIAL = 0 the loop over PARALLEL_MACS values indexes beyond the ports.
///
/// Parameters:
///    SERIAL         - 1: one value, 0: PARALLEL_MACS values (see above)
///    PARALLEL_MACS  - Number of values with SERIAL = 0
///    DATA_BITWIDTH  - Width of a value
///    BN_OFFSET_BITS - Width of bn_offset_i
///
/// Ports:
///    bn_offset_i - Shift amount
///    ready_o     - ready_i
///    data_i      - Input values
///    enable_i    - data_i is valid
///    ready_i     - Ready of the receiver
///    data_o      - Shifted values
///    enable_o    - enable_i
///

module bano_cluster #(
    parameter         SERIAL         = 1'b1,
    parameter integer PARALLEL_MACS  = 2,
    parameter integer DATA_BITWIDTH  = 20,
    parameter integer BN_OFFSET_BITS = 8
) (
    input  [BN_OFFSET_BITS-1:0] bn_offset_i,
    output                      ready_o,
    input  [ DATA_BITWIDTH-1:0] data_i,
    input                       enable_i,
    input                       ready_i,
    output [ DATA_BITWIDTH-1:0] data_o,
    output                      enable_o

);
  localparam integer NUM_DATA = SERIAL ? 1 : PARALLEL_MACS;

  assign ready_o  = ready_i;
  assign enable_o = enable_i;
  genvar data_pos;
  for (data_pos = 0; data_pos < NUM_DATA; data_pos = data_pos + 1) begin
    assign data_o[(DATA_BITWIDTH*(1+data_pos))-1:DATA_BITWIDTH*data_pos] = (data_i[(DATA_BITWIDTH*(1+data_pos))-1:DATA_BITWIDTH*data_pos]>>bn_offset_i);
  end
endmodule
