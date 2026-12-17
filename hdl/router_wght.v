// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: router_wght
///
/// Weight router of a cluster, one per weight GLB. Port 0 is the weight GLB (source) and the PE
/// cluster (destination), port 1 the neighbouring cluster of the same cluster row.
///   Mode 0: GLB -> PEs and GLB -> port 1. The GLB waits until both are ready.
///   Mode 1: port 1 -> PEs. Nothing is sent on to port 1, so the weights travel one hop.
///
/// Parameters:
///    DATA_WIDTH - Width of the weight data
///
/// Ports:
///    router_mode_i     - 0: weights from the GLB, 1: weights from port 1
///    ready_src_port_0  - Ready to the weight GLB
///    data_src_port_0   - Data from the weight GLB
///    enable_src_port_0 - Enable from the weight GLB
///    ready_src_port_1  - Ready to the neighbouring cluster
///    data_src_port_1   - Data from the neighbouring cluster
///    enable_src_port_1 - Enable from the neighbouring cluster
///    ready_dst_port_0  - Ready of the PE cluster
///    data_dst_port_0   - Data to the PE cluster
///    enable_dst_port_0 - Enable to the PE cluster
///    ready_dst_port_1  - Ready of the neighbouring cluster
///    data_dst_port_1   - Data to the neighbouring cluster
///    enable_dst_port_1 - Enable to the neighbouring cluster
///

module router_wght #(
    parameter integer DATA_WIDTH = 8
) (
    input router_mode_i,

    ///SRC Port 0
    output                  ready_src_port_0,
    input  [DATA_WIDTH-1:0] data_src_port_0,
    input                   enable_src_port_0,

    ///SRC Port 1
    output                  ready_src_port_1,
    input  [DATA_WIDTH-1:0] data_src_port_1,
    input                   enable_src_port_1,

    ///DST Port 0
    input                   ready_dst_port_0,
    output [DATA_WIDTH-1:0] data_dst_port_0,
    output                  enable_dst_port_0,

    ///DST Port 1
    input                   ready_dst_port_1,
    output [DATA_WIDTH-1:0] data_dst_port_1,
    output                  enable_dst_port_1
);
  ///Signals in Router
  ////////////////////////////////////////

  wire e00;
  wire e01;
  wire e10;
  wire r00;
  wire r01;
  wire r10;
  wire r11;

  ///Destination Port: Data
  ////////////////////////////////////////

  assign data_dst_port_0 = ({DATA_WIDTH{e00}}            & data_src_port_0)
                         | ({DATA_WIDTH{~e00 & e10}} & data_src_port_1);

  assign data_dst_port_1 = router_mode_i ? 0 : ({DATA_WIDTH{e01}} & data_src_port_0);

  ///Destination Port: Enable
  ////////////////////////////////////////

  assign enable_dst_port_0 = e00 | e10;
  assign enable_dst_port_1 = router_mode_i ? 0 : e01;

  ///Source Port: Ready
  ////////////////////////////////////////

  assign ready_src_port_0 = r00 & r01;
  assign ready_src_port_1 = r10 & r11;

  ///Source Port: Enable
  ////////////////////////////////////////

  assign e00 = router_mode_i ? 0 : enable_src_port_0;
  assign e01 = router_mode_i ? 0 : enable_src_port_0;

  assign e10 = router_mode_i ? enable_src_port_1 : 0;


  ///Destination Port: Ready
  ////////////////////////////////////////

  assign r00 = router_mode_i ? 1 : ready_dst_port_0;
  assign r10 = router_mode_i ? ready_dst_port_0 : 1;

  assign r01 = router_mode_i ? 1 : ready_dst_port_1;
  assign r11 = router_mode_i ? 1 : 1;

endmodule
