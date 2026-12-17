// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: pooling_unit
///
/// 2x2 max pooling with stride 2 on the quantized results of a layer, between the activation
/// packer and the activation buffer / DMA output.
///
/// Input and output have the layout of the activation buffer: filter pair, y, x, filter within the
/// pair, without gaps. One word holds two pixels (PIXEL_WIDTH: two filters each), so a row with an
/// odd size_x_i ends in the middle of a word and the next one starts there.
///   Stage 1: maximum of two neighbouring pixels of a row
///   Stage 2: maximum with the same position of the row above (line buffer); two results are
///            joined to one output word
/// The last row/column of an odd size is dropped (padding "valid"): a result needs both rows.
/// flush_i = 1 (no more input) sends a single remaining result, filled with zeros.
/// en_i = 0 holds all stages.
///
/// Parameters:
///    DATA_WIDTH   - Width of one value
///    LINE_ADDR    - Address width of the line buffer, size_x_i <= 2 << LINE_ADDR
///    SIZE_X_WIDTH - Width of size_x_i
///    SIZE_Y_WIDTH - Width of size_y_i
///
/// Ports:
///    clk_i    - Clock
///    rst_n    - Asynchronous reset, active low
///    clear_i  - New layer or tile
///    en_i     - 0: hold all stages
///    size_x_i - Width before pooling
///    size_y_i - Height before pooling
///    valid_i  - data_i is valid
///    data_i   - Two pixels of two filters each
///    flush_i  - No more input: send a remaining single result
///    valid_o  - data_o is valid
///    data_o   - Two pooled pixels of two filters each
///    busy_o   - Results are still on their way
///
module pooling_unit #(
    parameter DATA_WIDTH = 8,   // width of one value
    parameter LINE_ADDR  = 8,    // address width of the line buffer, size_x_i <= 2 << LINE_ADDR
    parameter SIZE_X_WIDTH = 12,
    parameter SIZE_Y_WIDTH = 8
) (
    input  wire                    clk_i,
    input  wire                    rst_n,    // asynchronous, active-low reset
    input  wire                    clear_i,  // new layer or tile
    input  wire                    en_i,     // 0: hold all stages

    input  wire [SIZE_X_WIDTH-1:0] size_x_i, // size before pooling
    input  wire [SIZE_Y_WIDTH-1:0] size_y_i,

    input  wire                    valid_i,
    input  wire [4*DATA_WIDTH-1:0] data_i,
    input  wire                    flush_i,

    output reg                     valid_o,
    output reg  [4*DATA_WIDTH-1:0] data_o,
    output wire                    busy_o    // results are still on their way
);
  localparam PIXEL_WIDTH = 2 * DATA_WIDTH;

  // Maximum of two pixels, separately for both filters
  function [PIXEL_WIDTH-1:0] max_pixel(input [PIXEL_WIDTH-1:0] a, input [PIXEL_WIDTH-1:0] b);
    integer i;
    for (i = 0; i < 2; i = i + 1) begin
      max_pixel[i*DATA_WIDTH+:DATA_WIDTH] =
        ($signed(a[i*DATA_WIDTH+:DATA_WIDTH]) > $signed(b[i*DATA_WIDTH+:DATA_WIDTH])) ?
        a[i*DATA_WIDTH+:DATA_WIDTH] : b[i*DATA_WIDTH+:DATA_WIDTH];
    end
  endfunction

  // -----------------------------------------------------------------------
  // Stage 1: pixel 0 of the word is at pos_x, pixel 1 follows (maybe in the next row)
  // -----------------------------------------------------------------------
  wire [PIXEL_WIDTH-1:0] pixel_0 = data_i[0+:PIXEL_WIDTH];
  wire [PIXEL_WIDTH-1:0] pixel_1 = data_i[PIXEL_WIDTH+:PIXEL_WIDTH];

  reg  [SIZE_X_WIDTH-1:0] pos_x;
  reg  [SIZE_Y_WIDTH-1:0] pos_y;
  reg  [PIXEL_WIDTH-1:0] left;        // left pixel of a pair whose right one is in the next word

  wire last_0   = pos_x == size_x_i - 1;                 // pixel 0 ends the row
  wire last_1   = pos_x == size_x_i - 2;                 // pixel 1 ends the row
  wire last_row = pos_y == size_y_i - 1;
  wire pair     = pos_x[0] | !last_0;                    // the word completes a pair of this row

  reg                    pair_valid;
  reg                    pair_lower;  // lower row of the 2x2 window
  reg  [  LINE_ADDR-1:0] pair_addr;
  reg  [PIXEL_WIDTH-1:0] pair_max;

  always @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      pos_x      <= 0;
      pos_y      <= 0;
      left       <= 0;
      pair_valid <= 0;
      pair_lower <= 0;
      pair_addr  <= 0;
      pair_max   <= 0;
    end else if (clear_i) begin
      pos_x      <= 0;
      pos_y      <= 0;
      pair_valid <= 0;
    end else if (en_i) begin
      pair_valid <= valid_i & pair;
      if (valid_i) begin
        left       <= pixel_1;
        pair_lower <= pos_y[0];
        pair_addr  <= pos_x[1+:LINE_ADDR];
        pair_max   <= pos_x[0] ? max_pixel(left, pixel_0) : max_pixel(pixel_0, pixel_1);
        pos_x      <= last_0 ? 1 : last_1 ? 0 : pos_x + 2;
        if (last_0 | last_1) begin
          pos_y <= last_row ? 0 : pos_y + 1;
        end
      end
    end
  end

  // -----------------------------------------------------------------------
  // Line buffer: pairs of the upper row. In a row with a single pair (size_x_i 2 or 3) the
  // lower row may follow directly, then the pair is passed on while it is written.
  // -----------------------------------------------------------------------
  reg [PIXEL_WIDTH-1:0] line_buffer[(1<<LINE_ADDR)-1:0];
  reg [PIXEL_WIDTH-1:0] pair_above;

  always @(posedge clk_i) begin
    if (en_i) begin
      if (pair_valid & !pair_lower) begin
        line_buffer[pair_addr] <= pair_max;
      end
      pair_above <= (pair_valid & !pair_lower & (pair_addr == pos_x[1+:LINE_ADDR])) ? pair_max :
                    line_buffer[pos_x[1+:LINE_ADDR]];
    end
  end

  // -----------------------------------------------------------------------
  // Stage 2: finish the window and join two results
  // -----------------------------------------------------------------------
  reg                    half_valid;  // one result waits for a second one
  reg  [PIXEL_WIDTH-1:0] half;
  wire [PIXEL_WIDTH-1:0] window_max = max_pixel(pair_above, pair_max);

  assign busy_o = pair_valid | half_valid | valid_o;

  always @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
      half_valid <= 0;
      half       <= 0;
      valid_o    <= 0;
      data_o     <= 0;
    end else if (clear_i) begin
      half_valid <= 0;
      valid_o    <= 0;
    end else if (en_i) begin
      valid_o <= 0;
      if (pair_valid & pair_lower) begin
        half_valid <= !half_valid;
        half       <= window_max;
        valid_o    <= half_valid;
        data_o     <= {window_max, half};
      end else if (flush_i & !pair_valid & half_valid) begin
        half_valid <= 0;
        valid_o    <= 1;
        data_o     <= {{PIXEL_WIDTH{1'b0}}, half};
      end
    end
  end
endmodule
