// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: RAM_SP
///
/// Single-port RAM with active-high enables, used for the GLBs, the buffers of OpenEye_FPGA, the
/// iact_stream_constructor and SPad_SP. A write has priority: with wr_en_i = 1 nothing is read.
/// data_o shows the word one cycle after rd_en_i (two with Pipelined = 1) and keeps it until the
/// next read. No reset: the content is undefined until it is written.
///
/// The define OPENEYE_RAM_SPECIFIC is a hook for technology-specific memories: the included code
/// has to open an `if (...) begin` branch of the generate block, RAM_SP_generic is its else branch.
/// No such code is in the repository.
///
/// Parameters:
///    AddrWidth      - Address width, 2^AddrWidth words
///    DataWidth      - Width of a word, a multiple of WriteMaskWidth
///    Pipelined      - 1: one more output register
///    WriteMaskWidth - Number of equal write lanes of a word; 1: wr_mask_i is ignored
///
/// Ports:
///    clk_i     - Clock
///    rd_en_i   - Read enable
///    wr_en_i   - Write enable, has priority over rd_en_i
///    addr_i    - Address of the read or the write
///    data_i    - Write data
///    data_o    - Read data
///    wr_mask_i - Write mask, one bit per lane
///

module RAM_SP 
#(
    parameter AddrWidth = 16,
    parameter DataWidth = 32,
    parameter Pipelined = 0,
    // One mask bit per equal-sized subword. With the default value of 1,
    // writes remain unmasked and wr_mask_i may be left unconnected.
    parameter WriteMaskWidth = 1
    
) (
    input   wire                        clk_i,
    // We deliberately leave out a reset here so that it is obvious 
    // that memory content is undefined prior to writing to it

    // read enable, active high
    input   wire                        rd_en_i,
    // write enable, active high
    // when both rd_en and wr_en are deasserted, the RAM is inactive
    input   wire                        wr_en_i,

    // address input
    input   wire    [AddrWidth-1:0]     addr_i,

    // data input
    input   wire    [DataWidth-1:0]     data_i,

    // data output
    output  wire    [DataWidth-1:0]     data_o,
    input   wire [WriteMaskWidth-1:0]   wr_mask_i
);

    wire                    clk;
    wire                    cen;
    wire                    rdwen;
    wire  [AddrWidth-1:0]   addr;
    wire  [DataWidth-1:0]   d;
    wire  [DataWidth-1:0]   q;
    
    assign clk          = clk_i;
    assign cen          = !(rd_en_i || wr_en_i);
    assign rdwen        = !wr_en_i;
    assign addr         = addr_i;
    assign d            = data_i;

    assign data_o = q;

`ifdef OPENEYE_RAM_SPECIFIC
    generate
        // Technology-specific memories: the included code opens an `if (...) begin` branch,
        // RAM_SP_generic below is its else branch.
        //`include "impl/OpenRAM/SP_OpenRAM_specific.vh"
    else begin
`endif
        RAM_SP_generic #(
            .AddrWidth          (AddrWidth),
            .DataWidth          (DataWidth),
            .Pipelined          (Pipelined),
            .WriteMaskWidth     (WriteMaskWidth)
        ) impl (
            .clk                (clk),
            .cen                (cen),
            .rdwen              (rdwen),
            .wm                 (wr_mask_i),
            .a                  (addr),
            .d                  (d),
            .q                  (q)
        );
`ifdef OPENEYE_RAM_SPECIFIC
    end
    endgenerate
`endif

endmodule
