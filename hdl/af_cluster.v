// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: af_cluster
///
/// Activation-function stub: a delay line of DEPTH stages per lane, with an optional ReLU on the
/// input. Not instantiated in the current design (only test/af_cluster/af_cluster_tb.v).
/// Known fault: data_i is unsigned, so the comparison with 0 is never true and the ReLU passes
/// negative values unchanged.
///
/// Parameters:
///    WIDTH       - Width of a value
///    DEPTH       - Delay in cycles
///    VECTOR_SIZE - Number of lanes
///
/// Ports:
///    clk_i     - Clock
///    rst_ni    - Asynchronous reset, active low
///    relu_en_i - 1: ReLU (see the fault above), 0: pass the values through
///    data_i    - Values of all lanes, lane k in bits [k*WIDTH +: WIDTH]
///    data_o    - data_i delayed by DEPTH cycles
///

module af_cluster #(
    parameter integer WIDTH = 8,
    parameter integer DEPTH = 1,
    parameter integer VECTOR_SIZE = 4
) (
    input  wire                           clk_i,
    input  wire                           rst_ni,
    input  wire                           relu_en_i,
    input  wire [WIDTH*VECTOR_SIZE-1:0]   data_i,
    output wire [WIDTH*VECTOR_SIZE-1:0]   data_o
);

    // One-dimensional register array used as a simple shift register for each
    // vector element. Each entry stores one delayed sample, so the outputs are
    // available on the next clock cycle after the inputs are captured.
    reg [WIDTH-1:0] pipeline_reg [0:DEPTH-1][0:VECTOR_SIZE-1];
    wire [WIDTH-1:0]input_lane[0:VECTOR_SIZE-1];
    wire [WIDTH-1:0]output_lane[0:VECTOR_SIZE-1];

    integer idx;
    integer lane;


    // Main sequential logic.
    always @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            // Clear the pipeline on reset.
            for (idx = 0; idx < DEPTH; idx = idx + 1) begin
                for (lane = 0; lane < VECTOR_SIZE; lane = lane + 1) begin
                    pipeline_reg[idx][lane] <= {WIDTH{1'b0}};
                end
            end
        end else begin
            // Shift the previous values through the pipeline for each lane.
            for (idx = DEPTH-1; idx > 0; idx = idx - 1) begin
                for (lane = 0; lane < VECTOR_SIZE; lane = lane + 1) begin
                    pipeline_reg[idx][lane] <= pipeline_reg[idx-1][lane];
                end
            end

            // Apply the optional ReLU operation element-wise before storing the
            // new samples.
            for (lane = 0; lane < VECTOR_SIZE; lane = lane + 1) begin
                if (relu_en_i) begin
                    if (input_lane[lane] < 0) begin
                        pipeline_reg[0][lane] <= {WIDTH{1'b0}};
                    end else begin
                        pipeline_reg[0][lane] <= input_lane[lane];
                    end
                end else begin
                    pipeline_reg[0][lane] <= input_lane[lane];
                end
            end
        end
    end

    // Drive the outputs directly from the last pipeline stage.
    genvar gv;
    generate
        for (gv = 0; gv < VECTOR_SIZE; gv = gv + 1) begin : gen_data_o
            assign input_lane[gv] = data_i[WIDTH*gv+:WIDTH];
            assign output_lane[gv] = pipeline_reg[DEPTH-1][gv];
            assign data_o[WIDTH*gv+:WIDTH] = output_lane[gv];
        end
    endgenerate

endmodule
