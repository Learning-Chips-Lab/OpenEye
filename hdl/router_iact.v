// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: router_iact
///
/// Iact router of a cluster, one per iact GLB. Port 0 is the iact GLB (source) and the PE cluster
/// (destination); port 1 is the cluster row above (top), port 2 the cluster beside it (side),
/// port 3 the cluster row below (bottom).
///
/// router_mode_i[5:4] selects the source (0 GLB, 1 top, 2 side, 3 bottom), router_mode_i[3:0] the
/// destinations (bit 0 PEs, 1 top, 2 side, 3 bottom). The source waits until all selected
/// destinations are ready. Only these routes exist: GLB -> all, top -> PEs and bottom,
/// side -> PEs and top, bottom -> PEs and top. That is intended: no route sends data back to the
/// port it came from, and top/bottom cannot reach the side, so the iacts cannot run in a loop
/// between clusters. On a missing route nothing is transferred: the destination gets no enable, or
/// the source never sees ready (side -> bottom and bottom -> side; side -> bottom carries data only
/// with LEFT_CLUSTER). Modes in use: 9, 25, 17, with iact rotation also 11, 49, 51 (FPGA
/// documentation 3.4).
///
/// Parameters:
///    LEFT_CLUSTER      - 1: the data path side -> bottom exists
///    DATA_WIDTH        - Width of the iact data
///    ROUTER_MODE_WIDTH - Width of router_mode_i (6)
///
/// Ports:
///    router_mode_i     - Source and destinations, see above
///    ready_src_port_0  - Ready to the iact GLB
///    data_src_port_0   - Data from the iact GLB
///    enable_src_port_0 - Enable from the iact GLB
///    ready_src_port_1  - Ready to the cluster above
///    data_src_port_1   - Data from the cluster above
///    enable_src_port_1 - Enable from the cluster above
///    ready_src_port_2  - Ready to the cluster beside
///    data_src_port_2   - Data from the cluster beside
///    enable_src_port_2 - Enable from the cluster beside
///    ready_src_port_3  - Ready to the cluster below
///    data_src_port_3   - Data from the cluster below
///    enable_src_port_3 - Enable from the cluster below
///    ready_dst_port_0  - Ready of the PE cluster
///    data_dst_port_0   - Data to the PE cluster
///    enable_dst_port_0 - Enable to the PE cluster
///    ready_dst_port_1  - Ready of the cluster above
///    data_dst_port_1   - Data to the cluster above
///    enable_dst_port_1 - Enable to the cluster above
///    ready_dst_port_2  - Ready of the cluster beside
///    data_dst_port_2   - Data to the cluster beside
///    enable_dst_port_2 - Enable to the cluster beside
///    ready_dst_port_3  - Ready of the cluster below
///    data_dst_port_3   - Data to the cluster below
///    enable_dst_port_3 - Enable to the cluster below
///

module router_iact #(
    parameter         LEFT_CLUSTER = 0,
    parameter integer DATA_WIDTH   = 8,
    parameter integer ROUTER_MODE_WIDTH = 6
) (
    input  [ROUTER_MODE_WIDTH-1:0] router_mode_i,
    ///SRC Port C
    output                  ready_src_port_0,
    input  [DATA_WIDTH-1:0] data_src_port_0,
    input                   enable_src_port_0,
    ///SRC Port N
    output                  ready_src_port_1,
    input  [DATA_WIDTH-1:0] data_src_port_1,
    input                   enable_src_port_1,
    ///SRC Port EW
    output                  ready_src_port_2,
    input  [DATA_WIDTH-1:0] data_src_port_2,
    input                   enable_src_port_2,
    ///SRC Port S
    output                  ready_src_port_3,
    input  [DATA_WIDTH-1:0] data_src_port_3,
    input                   enable_src_port_3,
    ///DST Port C
    input                   ready_dst_port_0,
    output [DATA_WIDTH-1:0] data_dst_port_0,
    output                  enable_dst_port_0,
    ///DST Port N
    input                   ready_dst_port_1,
    output [DATA_WIDTH-1:0] data_dst_port_1,
    output                  enable_dst_port_1,
    ///DST Port EW
    input                   ready_dst_port_2,
    output [DATA_WIDTH-1:0] data_dst_port_2,
    output                  enable_dst_port_2,
    ///DST Port S
    input                   ready_dst_port_3,
    output [DATA_WIDTH-1:0] data_dst_port_3,
    output                  enable_dst_port_3
);
  ///Signals in Router
  ////////////////////////////////////////
  wire e00;
  wire e01;
  wire e02;
  wire e03;
  wire e10;
  wire e11;
  wire e12;
  wire e13;
  wire e20;
  wire e21;
  wire e23;
  wire e30;
  wire e31;
  wire e32;
  wire r00;
  wire r01;
  wire r02;
  wire r03;
  wire r10;
  wire r12;
  wire r13;
  wire r20;
  wire r21;
  wire r23;
  wire r30;
  wire r31;
  wire r32;

  ///Destination Port: Data
  ////////////////////////////////////////
  ///Center
  assign data_dst_port_0 = ({DATA_WIDTH{e00}}                      & data_src_port_0)
                         | ({DATA_WIDTH{~e00 & e10}}               & data_src_port_1)
                         | ({DATA_WIDTH{~e00 & ~e10 & e20}}        & data_src_port_2)
                         | ({DATA_WIDTH{~e00 & ~e10 & ~e20 & e30}} & data_src_port_3);
  ///North
  assign data_dst_port_1 = ({DATA_WIDTH{e01 & ~e11 & ~e21}} & data_src_port_0)
      //| ({DATA_WIDTH{~e01 & e11}}               & data_src_port_1)
      | ({DATA_WIDTH{~e01 & ~e11 & e21}}        & data_src_port_2)
                         | ({DATA_WIDTH{~e01 & ~e11 & ~e21 & e31}} & data_src_port_3);
  ///East/West
  assign data_dst_port_2 = ({DATA_WIDTH{e02 & ~e12 & ~e32}}                      & data_src_port_0)
                         | ({DATA_WIDTH{~e02 & e12 & ~e32}}               & data_src_port_1)
      | ({DATA_WIDTH{LEFT_CLUSTER != 0}} & ({DATA_WIDTH{~e02 & ~e12 & e32}} & data_src_port_3));
  ///South
  assign data_dst_port_3 = ({DATA_WIDTH{e03 & ~e13 & ~e23}}                      & data_src_port_0)
                         | ({DATA_WIDTH{~e03 & e13 & ~e23}}               & data_src_port_1)
                         | ({DATA_WIDTH{LEFT_CLUSTER != 0}} & ({DATA_WIDTH{~e03 & ~e13 & e23}}        & data_src_port_2));

  ///Destination Port: Enable
  ////////////////////////////////////////

  assign enable_dst_port_0 = e00 | e10 | e20 | e30;
  assign enable_dst_port_1 = e01       | e21 | e31;
  assign enable_dst_port_2 = e02 | e12       | e32;
  assign enable_dst_port_3 = e03 | e13 | e23;

  ///Source Port: Ready
  ////////////////////////////////////////

  assign ready_src_port_0 = r00 & r01 & r02 & r03;
  assign ready_src_port_1 = r10       & r12 & r13;
  assign ready_src_port_2 = r20 & r21       & r23;
  assign ready_src_port_3 = r30 & r31 & r32;

  ///Source Port: Enable
  ////////////////////////////////////////

  assign e00 = (2'd0 == router_mode_i[5:4]) & router_mode_i[0] ? enable_src_port_0 : 0;
  assign e01 = (2'd0 == router_mode_i[5:4]) & router_mode_i[1] ? enable_src_port_0 : 0;
  assign e02 = (2'd0 == router_mode_i[5:4]) & router_mode_i[2] ? enable_src_port_0 : 0;
  assign e03 = (2'd0 == router_mode_i[5:4]) & router_mode_i[3] ? enable_src_port_0 : 0;

  assign e10 = (2'd1 == router_mode_i[5:4]) & router_mode_i[0] ? enable_src_port_1 : 0;
  assign e11 = (2'd1 == router_mode_i[5:4]) & router_mode_i[1] ? 0 : 0;
  //assign e12 = (2'd1 == router_mode_i[5:4]) & router_mode_i[2] ? enable_src_port_1 : 0;
  assign e12 = 0;
  assign e13 = (2'd1 == router_mode_i[5:4]) & router_mode_i[3] ? enable_src_port_1 : 0;

  assign e20 = (2'd2 == router_mode_i[5:4]) & router_mode_i[0] ? enable_src_port_2 : 0;
  assign e21 = (2'd2 == router_mode_i[5:4]) & router_mode_i[1] ? enable_src_port_2 : 0;
  assign e23 = (2'd2 == router_mode_i[5:4]) & router_mode_i[3] ? enable_src_port_2 : 0;

  assign e30 = (2'd3 == router_mode_i[5:4]) & router_mode_i[0] ? enable_src_port_3 : 0;
  assign e31 = (2'd3 == router_mode_i[5:4]) & router_mode_i[1] ? enable_src_port_3 : 0;
  //assign e32 = (2'd3 == router_mode_i[5:4]) & router_mode_i[2] ? enable_src_port_3 : 0;
  assign e32 =  0;

  ///Destination Port: Ready
  ////////////////////////////////////////

  assign r00 = (2'd0 == router_mode_i[5:4]) ? (router_mode_i[0] ? ready_dst_port_0 : 1) : ready_dst_port_0;
  assign r10 = (2'd1 == router_mode_i[5:4]) ? (router_mode_i[0] ? ready_dst_port_0 : 1) : (2'd0 == router_mode_i[5:4]) ? ready_dst_port_0 : 1;
  assign r20 = (2'd2 == router_mode_i[5:4]) ? (router_mode_i[0] ? ready_dst_port_0 : 1) : 1;
  assign r30 = (2'd3 == router_mode_i[5:4]) ? (router_mode_i[0] ? ready_dst_port_0 : 1) : (2'd0 == router_mode_i[5:4]) ? ready_dst_port_0 : 1;

  assign r01 = (2'd0 == router_mode_i[5:4]) ? (router_mode_i[1] ? ready_dst_port_1 : 1) : (2'd1 == router_mode_i[5:4]) ? ready_dst_port_1 : 1;
  assign r21 = (2'd2 == router_mode_i[5:4]) ? (router_mode_i[1] ? ready_dst_port_1 : 1) : 1;
  assign r31 = (2'd3 == router_mode_i[5:4]) ? (router_mode_i[1] ? ready_dst_port_1 : 1) : (2'd1 == router_mode_i[5:4]) ? ready_dst_port_1 : 1;

  assign r02 = (2'd0 == router_mode_i[5:4]) ? (router_mode_i[2] ? ready_dst_port_2 : 1) : (2'd2 == router_mode_i[5:4]) ? ready_dst_port_2 : 1;
  assign r12 = (2'd1 == router_mode_i[5:4]) ? (router_mode_i[2] ? ready_dst_port_2 : 1) : (2'd2 == router_mode_i[5:4]) ? ready_dst_port_2 : 1;
  assign r32 = (2'd3 == router_mode_i[5:4]) ? (router_mode_i[2] ? 0 : 1) : (2'd2 == router_mode_i[5:4]) ? ready_dst_port_2 : 1;

  assign r03 = (2'd0 == router_mode_i[5:4]) ? (router_mode_i[3] ? ready_dst_port_3 : 1) : (2'd3 == router_mode_i[5:4]) ? ready_dst_port_3 : 1;
  assign r13 = (2'd1 == router_mode_i[5:4]) ? (router_mode_i[3] ? ready_dst_port_3 : 1) :  (2'd3 == router_mode_i[5:4]) ? ready_dst_port_3 : 1;
  assign r23 = (2'd2 == router_mode_i[5:4]) ? (router_mode_i[3] ? 0 : 1) : 1;
endmodule
