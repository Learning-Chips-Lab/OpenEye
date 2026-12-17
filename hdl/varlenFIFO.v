// This file is part of the OpenEye project.
// © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
// SPDX-License-Identifier: SHL-2.1
// For more details, see the LICENSE file in the root directory of this project.

`timescale 1ns / 1ps

/// Module: varlenFIFO
///
/// FIFO with DEPTH words. It is not instantiated in the current design and has known faults that
/// are not fixed for that reason:
/// - after the last word has been read, empty stays 0 (the code sets 0 instead of 1);
/// - with rd_en and wr_en in the same cycle, count, empty and full keep their values, also if the
///   FIFO is empty or full and only one of the two takes place;
/// - a read of an empty FIFO puts data_i on data_o.
/// new_stream_i empties the FIFO. The reset clears the pointers, not the memory.
///
/// Parameters:
///    DATA_WIDTH - Width of a word
///    DEPTH      - Number of words, a power of two
///
/// Ports:
///    clk_i        - Clock
///    rst_ni       - Asynchronous reset, active low
///    wr_en        - Write data_i (ignored if full)
///    rd_en        - Read the oldest word to data_o
///    new_stream_i - Empty the FIFO
///    data_i       - Write data
///    data_o       - Read data, registered
///    empty        - No word stored (see the faults above)
///    full         - DEPTH words stored
///

module varlenFIFO #(
    parameter DATA_WIDTH = 8,
    parameter DEPTH = 16
) (
    input  wire                  clk_i,
    input  wire                  rst_ni,
    input  wire                  wr_en,
    input  wire                  rd_en,
    input  wire                  new_stream_i,
    input  wire [DATA_WIDTH-1:0] data_i,
    output reg  [DATA_WIDTH-1:0] data_o,
    output reg                   empty,
    output reg                   full
);

  reg     [      DATA_WIDTH-1:0] flat_help_var;  // Needed for flattening packed arrays
  reg     [DATA_WIDTH*DEPTH-1:0] memory;

  reg     [   $clog2(DEPTH)-1:0] write_ptr;  // Write pointer address
  reg     [   $clog2(DEPTH)-1:0] read_ptr;  // Read pointer address
  reg     [     $clog2(DEPTH):0] count;


  // Read & Write process
  integer                        b;
  always @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin  // Reset
      read_ptr      <= 0;
      count         <= 0;
      data_o        <= 0;
      write_ptr     <= 0;
      flat_help_var  = 0;
      empty         <= 1;
      full          <= 0;
    end else begin
      if (rd_en) begin  // Reading process
        if (count > 0) begin  // Check, if there is data to read
          flat_help_var = 0;
          for (b = 0; b < DATA_WIDTH; b = b + 1) begin
            flat_help_var[b] = memory[read_ptr*DATA_WIDTH+b];
          end
          data_o <= flat_help_var;
          flat_help_var = 0;
          read_ptr <= read_ptr + 1;
          count    <= count - 1;
          full     <= 0;
          if ((count - 1) == 0) begin
            empty <= 0;
          end
        end else begin
          data_o <= data_i;
        end
      end

      if (wr_en && count < DEPTH) begin  // Writing process
        flat_help_var = data_i;
        for (b = 0; b < DATA_WIDTH; b = b + 1) begin
          memory[write_ptr*DATA_WIDTH+b] = flat_help_var[b];
        end
        flat_help_var = 0;
        write_ptr <= write_ptr + 1;
        count     <= count + 1;
        empty     <= 0;
        if ((count + 1) == DEPTH) begin
          full <= 1;
        end
      end

      if (rd_en && wr_en) begin  // If Read and Write occur simultaneous
        count <= count;
        empty <= empty;
        full  <= full;
      end

      if (new_stream_i) begin  // If new stream is sent
        write_ptr <= 0;
        read_ptr  <= 0;
        count     <= 0;
        empty     <= 1;
        full      <= 0;
      end
    end
  end

endmodule
