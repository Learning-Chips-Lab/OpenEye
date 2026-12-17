// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: router_psum
///
/// Psum router of a cluster, one per psum GLB. Port 0: source is the psum GLB (biases), destination
/// the delay_cluster towards the psum output. Port 1: the PE cluster (its results as source, its
/// psum input as destination). Port 2: source is the cluster row above, destination the row below.
///
/// router_mode_i (3 bits):
///   0, 4: GLB -> PEs, PEs -> output (single cluster row)
///   1: PEs -> row below
///   2: row above -> row below
///   3: row above -> PEs
///   5: GLB -> row below, PEs -> output (first row of a package, storing)
///   6: GLB -> row below, row above -> output (storing row in between, psum rotation)
///   7: GLB -> PEs, row above -> output (storing last row, psum rotation)
/// A package of n cluster rows uses 5, 2, ..., 3: the biases run down from the first row, the PE
/// clusters pass the psums up to the first row, which sends them out. router_configurator.v
/// changes the modes for the psum rotation. Mode bit 2 marks the row that stores the results
/// (psum_pipeline.v).
///
/// Parameters:
///    DATA_WIDTH        - Width of the psum data
///    ROUTER_MODE_WIDTH - Width of router_mode_i (3)
///
/// Ports:
///    router_mode_i     - Mode, see above
///    ready_src_port_0  - Ready to the psum GLB
///    data_src_port_0   - Data from the psum GLB
///    enable_src_port_0 - Enable from the psum GLB
///    ready_src_port_1  - Ready to the PE cluster
///    data_src_port_1   - Results of the PE cluster
///    enable_src_port_1 - Enable from the PE cluster
///    ready_src_port_2  - Ready to the cluster above
///    data_src_port_2   - Data from the cluster above
///    enable_src_port_2 - Enable from the cluster above
///    ready_dst_port_0  - Ready of the psum output (delay_cluster)
///    data_dst_port_0   - Data to the psum output
///    enable_dst_port_0 - Enable to the psum output
///    ready_dst_port_1  - Ready of the PE cluster
///    data_dst_port_1   - Psums into the PE cluster
///    enable_dst_port_1 - Enable to the PE cluster
///    ready_dst_port_2  - Ready of the cluster below
///    data_dst_port_2   - Data to the cluster below
///    enable_dst_port_2 - Enable to the cluster below
///

module router_psum #(
    parameter integer DATA_WIDTH = 20,
    parameter integer ROUTER_MODE_WIDTH = 3
) (
    input [ROUTER_MODE_WIDTH-1:0] router_mode_i,

    ///SRC Port 0
    output                  ready_src_port_0,
    input  [DATA_WIDTH-1:0] data_src_port_0,
    input                   enable_src_port_0,

    ///SRC Port 1
    output                  ready_src_port_1,
    input  [DATA_WIDTH-1:0] data_src_port_1,
    input                   enable_src_port_1,

    ///SRC Port 2
    output                  ready_src_port_2,
    input  [DATA_WIDTH-1:0] data_src_port_2,
    input                   enable_src_port_2,

    ///DST Port 0
    input                   ready_dst_port_0,
    output [DATA_WIDTH-1:0] data_dst_port_0,
    output                  enable_dst_port_0,

    ///DST Port 1
    input                   ready_dst_port_1,
    output [DATA_WIDTH-1:0] data_dst_port_1,
    output                  enable_dst_port_1,

    ///DST Port 2
    input                   ready_dst_port_2,
    output [DATA_WIDTH-1:0] data_dst_port_2,
    output                  enable_dst_port_2
);

  ///Signals in Router
  ////////////////////////////////////////

  wire e00;
  wire e01;
  wire e02;
  wire e10;
  wire e11;
  wire e12;
  wire e20;
  wire e21;
  wire e22;
  wire r01;
  wire r02;
  wire r10;
  wire r12;
  wire r20;
  wire r21;
  wire r22;

  ///Destination Port: Data
  ////////////////////////////////////////

  assign data_dst_port_0 = ({DATA_WIDTH{e00}}               & data_src_port_0)
                         | ({DATA_WIDTH{~e00 & e10}}        & data_src_port_1)
                         | ({DATA_WIDTH{~e00 & ~e10 & e20}} & data_src_port_2);

  assign data_dst_port_1 = ({DATA_WIDTH{e01}}               & data_src_port_0)
                         | ({DATA_WIDTH{~e01 & e11}}        & data_src_port_1)
                         | ({DATA_WIDTH{~e01 & ~e11 & e21}} & data_src_port_2);

  assign data_dst_port_2 = ({DATA_WIDTH{e02}}               & data_src_port_0)
                         | ({DATA_WIDTH{~e02 & e12}}        & data_src_port_1)
                         | ({DATA_WIDTH{~e02 & ~e12 & e22}} & data_src_port_2);

  ///Destination Port: Enable
  ////////////////////////////////////////

  assign enable_dst_port_0 = e00 | e10 | e20;
  assign enable_dst_port_1 = e01 | e11 | e21;
  assign enable_dst_port_2 = e02 | e12 | e22;

  ///Source Port: Ready
  ////////////////////////////////////////

  assign ready_src_port_0 = r01 & r02;
  assign ready_src_port_1 = r10 & r12;
  assign ready_src_port_2 = r20 & r21 & r22;

  ///Source Port: Enable
  ////////////////////////////////////////

  assign e00 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;
  assign e01 = (router_mode_i[2:0] == 3'd0) ? enable_src_port_0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? enable_src_port_0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? enable_src_port_0 : 0;
  assign e02 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? enable_src_port_0 :
               (router_mode_i[2:0] == 3'd6) ? enable_src_port_0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;

  assign e10 = (router_mode_i[2:0] == 3'd0) ? enable_src_port_1 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? enable_src_port_1 :
               (router_mode_i[2:0] == 3'd5) ? enable_src_port_1 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;
  assign e11 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;
  assign e12 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? enable_src_port_1 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;

  assign e20 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? enable_src_port_2 :
               (router_mode_i[2:0] == 3'd7) ? enable_src_port_2 : 0;
  assign e21 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? enable_src_port_2 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;
  assign e22 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? enable_src_port_2 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;

  ///Destination Port: Ready
  ////////////////////////////////////////

  assign r10 = (router_mode_i[2:0] == 3'd0) ? ready_dst_port_0 :
               (router_mode_i[2:0] == 3'd1) ? 1 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? ready_dst_port_0 :
               (router_mode_i[2:0] == 3'd5) ? ready_dst_port_0 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;
  assign r20 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 1 :
               (router_mode_i[2:0] == 3'd3) ? 1 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? ready_dst_port_0 :
               (router_mode_i[2:0] == 3'd7) ? ready_dst_port_0 : 0;

  assign r01 = (router_mode_i[2:0] == 3'd0) ? ready_dst_port_1 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? ready_dst_port_1 :
               (router_mode_i[2:0] == 3'd5) ? 1 :
               (router_mode_i[2:0] == 3'd6) ? 1 :
               (router_mode_i[2:0] == 3'd7) ? ready_dst_port_1 : 0;
  assign r21 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? 1 :
               (router_mode_i[2:0] == 3'd3) ? ready_dst_port_1 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? 1 :
               (router_mode_i[2:0] == 3'd7) ? 1 : 0;

  assign r02 = (router_mode_i[2:0] == 3'd0) ? 1 :
               (router_mode_i[2:0] == 3'd1) ? 1 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? 1 :
               (router_mode_i[2:0] == 3'd5) ? ready_dst_port_2 :
               (router_mode_i[2:0] == 3'd6) ? ready_dst_port_2 :
               (router_mode_i[2:0] == 3'd7) ? 1 : 0;
  assign r12 = (router_mode_i[2:0] == 3'd0) ? 1 :
               (router_mode_i[2:0] == 3'd1) ? ready_dst_port_2 :
               (router_mode_i[2:0] == 3'd2) ? 0 :
               (router_mode_i[2:0] == 3'd3) ? 0 :
               (router_mode_i[2:0] == 3'd4) ? 1 :
               (router_mode_i[2:0] == 3'd5) ? 1 :
               (router_mode_i[2:0] == 3'd6) ? 0 :
               (router_mode_i[2:0] == 3'd7) ? 0 : 0;
  assign r22 = (router_mode_i[2:0] == 3'd0) ? 0 :
               (router_mode_i[2:0] == 3'd1) ? 0 :
               (router_mode_i[2:0] == 3'd2) ? ready_dst_port_2 :
               (router_mode_i[2:0] == 3'd3) ? 1 :
               (router_mode_i[2:0] == 3'd4) ? 0 :
               (router_mode_i[2:0] == 3'd5) ? 0 :
               (router_mode_i[2:0] == 3'd6) ? 1 :
               (router_mode_i[2:0] == 3'd7) ? 1 : 0;
endmodule
