// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: RST_SYNC
///
/// Reset synchronizer: rst_no goes low together with rst_ni (asynchronously) and goes high
/// NumStages clock cycles after rst_ni, synchronous to clk_i. Used in OpenEye_FPGA,
/// OpenEye_Parallel, OpenEye_Cluster and PE_cluster, all with the default NumStages = 2.
///
/// rst_no is taken from the last stage. NumStages must be at least 2.
/// With the define OPENEYE_RST_SYNC_TRANSPARENT, rst_no is rst_ni.
///
/// Parameters:
///    NumStages - Number of synchronizer flip-flops (>= 2)
///
/// Ports:
///    clk_i  - Clock of the reset domain
///    rst_ni - Asynchronous reset input, active low
///    rst_no - Synchronized reset output, active low
///

module RST_SYNC #(
    parameter NumStages = 2
) (
    input  clk_i,
    input  rst_ni,
    output rst_no
);

`ifndef OPENEYE_RST_SYNC_TRANSPARENT
  reg [NumStages-1:0] sync_stages;

  assign rst_no = sync_stages[NumStages-1];

  always @(posedge clk_i, negedge rst_ni) begin
    if (rst_ni == 1'b0) begin
      sync_stages <= 0;
    end else begin
      sync_stages <= {sync_stages[NumStages-2:0], 1'b1};
    end
  end

`else
  assign rst_no = rst_ni;
`endif


endmodule
