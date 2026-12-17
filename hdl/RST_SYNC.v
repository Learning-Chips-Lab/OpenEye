// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: RST_SYNC
///
/// Reset synchronizer: rst_no goes low together with rst_ni (asynchronously) and goes high two
/// clock cycles after rst_ni, synchronous to clk_i. Used in OpenEye_FPGA, OpenEye_Parallel,
/// OpenEye_Cluster and PE_cluster, all with the default NumStages = 2.
///
/// rst_no is always taken from the second stage: NumStages > 2 only adds unused flip-flops and
/// NumStages < 2 does not elaborate (test/cocotb_rst_sync marks this as a known fault).
/// With the define OPENEYE_RST_SYNC_TRANSPARENT, rst_no is rst_ni.
///
/// Parameters:
///    NumStages - Number of synchronizer flip-flops; only 2 works as intended
///
/// Ports:
///    clk_i  - Clock of the reset domain
///    rst_ni - Asynchronous reset input, active low
///    rst_no - Synchronized reset output, active low
///

module RST_SYNC #(
    // number of stages fixed to 2 for now...
    parameter NumStages = 2
) (
    input  clk_i,
    input  rst_ni,
    output rst_no
);

`ifndef OPENEYE_RST_SYNC_TRANSPARENT
  reg [NumStages-1:0] sync_stages;

  assign rst_no = sync_stages[1];

  always @(posedge clk_i, negedge rst_ni) begin
    if (rst_ni == 1'b0) begin
      sync_stages <= 0;
    end else begin
      sync_stages <= {sync_stages[0], 1'b1};
    end
  end

`else
  assign rst_no = rst_ni;
`endif


endmodule
