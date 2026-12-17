`timescale 1ns / 1ps

/// Module: iact_stream_constructor
///
/// The Input Activation Stream Constructor (iact_stream_constructor) is a sophisticated
/// module in the OpenEye architecture responsible for organizing and streaming input
/// activation data to processing elements. It handles complex data formatting,
/// buffering, and distribution patterns required for efficient neural network processing.
///
/// Key Features:
/// - Stream Organization:
///   * Configurable data formatting
///   * Multi-channel support
///   * Variable batch processing
///
/// - Memory Management:
///   * RAM-based buffering
///   * Flexible addressing
///   * Dynamic data loading
///
/// - Processing Support:
///   * PE cluster distribution
///   * Channel interleaving
///   * Padding management
///
/// - Control Mechanisms:
///   * Stream synchronization
///   * Flow control
///   * Configuration interface
///
/// Operational Modes:
/// 1. Configuration Mode:
///    - Parameter setup
///    - Stream initialization
///    - Memory organization
///
/// 2. Storage Mode:
///    - Data buffering
///    - Address management
///    - Write operations
///
/// 3. Streaming Mode:
///    - Data distribution
///    - Channel routing
///    - PE synchronization
///
/// Architecture Integration:
/// The module serves as:
/// 1. Input activation formatter
/// 2. Data distribution controller
/// 3. PE cluster interface
/// 4. Memory buffer manager
///
module iact_stream_constructor #(
    parameter  IS_TOPLEVEL         = 1,
    parameter  CLUSTER_COLUMNS     = 2,    // Number of PE cluster coloumns
    parameter  CLUSTER_ROWS        = 8,    // Number of PE cluster rows
    parameter  NUM_GLB_IACT        = 3,    // Global buffer interfaces
    parameter  PE_X                = 4,    // PE array width
    parameter  PE_Y                = 3,    // PE array height
    parameter  DATA_IACT_BITWIDTH  = 8,    // Activation data width
    parameter  WORD_BITWIDTH       = 72,   // Total word width
    parameter  ADDRWIDTH           = 13,   // Address width
    parameter  LIMIT_SIZE_IACT     = 18,
    parameter  RD_LEVELS           = 5,    // Nested loops of the read addresses, at least 2
    parameter  WR_LEVELS           = 3,    // Nested loops of the write addresses
    parameter  SIZE_X_WIDTH        = 12,   // Positions and sizes in x direction
    parameter  KERNEL_WIDTH        = 4,
    parameter  STRIDE_WIDTH        = 3,
    parameter  CHANNELS_WIDTH      = 4,    // Channels per PE
    parameter  PE_POS_WIDTH        = 8,    // Positions in the window of a PE cluster and router cycles
    parameter  COMPUTE_CYCLE_WIDTH = 12,   // Cycles needed to send the iacts of one computation
    localparam ROW_OFFSET_WIDTH    = $clog2(CLUSTER_ROWS * PE_Y + 1),
    localparam EXT_WIDTH           = 32,   // Operands that are combined with integer parameters
    localparam FSM_STATE_WIDTH     = 2,
    localparam PES                 = PE_X * PE_Y,
    localparam BITS_PER_ROUTER     = WORD_BITWIDTH / NUM_GLB_IACT,
    localparam WORDS_PER_TRANS     = BITS_PER_ROUTER / DATA_IACT_BITWIDTH,
    localparam IACT_CHOOSE_BITS    = $clog2(NUM_GLB_IACT+1),    
    localparam MAX_CHANNELS_IACT_GLB     = 2

) (
    input                                                clk_i,
    input                                                rst_ni,
    input                                                reset_cycle_i,
    input      [      ROW_OFFSET_WIDTH+SIZE_X_WIDTH-1:0] params,
    input                                                enable_config,
    input                                                enable_store,
    input                                                enable_converter,
    input      [ WORDS_PER_TRANS*DATA_IACT_BITWIDTH-1:0] storage_i,
    output reg                                           ready_o,
    input      [                       NUM_GLB_IACT-1:0] iact_ready_i,
    output reg [       NUM_GLB_IACT*BITS_PER_ROUTER-1:0] iact_data_o,
    output reg [                       NUM_GLB_IACT-1:0] iact_enable_o,
    output reg [       (PES*$clog2(NUM_GLB_IACT+1))-1:0] iact_choose_o,
    input signed [                     SIZE_X_WIDTH-1:0] iact_x_add_up,
    input      [                     CHANNELS_WIDTH-1:0] iact_channels_per_pe_i,
    input      [                       PE_POS_WIDTH-1:0] needed_iact_router_cycles_i,
    input      [                       KERNEL_WIDTH-1:0] wght_size_x_i,
    input      [                       STRIDE_WIDTH-1:0] stride_x_i,
    input                                                fully_connected_i,
    input      [                       SIZE_X_WIDTH-1:0] x_pos_inc,          // Distance of two stored parts of a row
    // Iact rotation: the rows of a package take turns in sending. Only the sending row reads its RAM.
    input                                                rotation_i,
    input                                                source_i,           // This row sends the next iacts (rotation only)
    // Rotation over channel groups: this row stores the activation in storage_i. 1 without it.
    input                                                store_i,
    output                                               enc_done_o,         // Pulse: the iacts of a computation are sent
    input      [                          ADDRWIDTH-1:0] needed_iact_buffer_words_i,
    input      [                COMPUTE_CYCLE_WIDTH-1:0] iact_words_per_compute,
    // Level 0 of the read loops runs during one computation, the others step once per computation.
    input      [          RD_LEVELS*LIMIT_SIZE_IACT-1:0] rd_loop_limit,
    input      [                RD_LEVELS*ADDRWIDTH-1:0] rd_addr_inc,
    input      [          WR_LEVELS*LIMIT_SIZE_IACT-1:0] wr_loop_limit,
    input      [                WR_LEVELS*ADDRWIDTH-1:0] wr_addr_inc
);
  wire single_channel = !fully_connected_i && (iact_channels_per_pe_i == 1);
  wire sending;  // This constructor sends; the others only select the PEs of their cluster (iact_choose_o)
  reg                           ram_wr_en;
  reg                           configured;
  reg                           ram_rd_en;
  reg  [         ADDRWIDTH-1:0] ram_rd_addr;
  wire [     WORD_BITWIDTH-1:0] ram_data_o;
  reg  [  ROW_OFFSET_WIDTH-1:0] fsm_row_offset;
  reg  [      SIZE_X_WIDTH-1:0] x_start;
  reg  [      SIZE_X_WIDTH-1:0] x_range_lower_bound;
  reg                           enc_first_word;         // no data from the RAM yet, iact_enable_o stays low
  reg  [      PE_POS_WIDTH-1:0] current_iact_cycle_mod_reg;
  reg  [      KERNEL_WIDTH-1:0] wght_size_x;
  reg  [DATA_IACT_BITWIDTH-1:0] mem_data_payload_reg   [NUM_GLB_IACT-1:0][  WORDS_PER_TRANS-1:0];

  localparam [FSM_STATE_WIDTH-1:0] FSM_INITIALIZE = 0;
  localparam [FSM_STATE_WIDTH-1:0] GET_PARAMETER = 1;
  localparam [FSM_STATE_WIDTH-1:0] WRITE_TO_MEMORY = 2;

  localparam IDLE = 1'b0;
  localparam ENCODE = 1'b1;


  reg [1023:0] fst_path;
  `ifndef NO_TRACE
    initial begin
      if (IS_TOPLEVEL) begin
        // Read the path from the command line argument
        if ($value$plusargs("FST_PATH=%s", fst_path)) begin
          $dumpfile(fst_path);
          $dumpvars(0, iact_stream_constructor);
        end else begin
          // Fallback for when the argument is not provided
          $dumpfile("iact_stream_constructor.fst");
          $dumpvars(0, iact_stream_constructor);
        end
      end
    end
  `endif

  generate
    reg [COMPUTE_CYCLE_WIDTH-1:0] fsm_enc_cycle;

    reg [FSM_STATE_WIDTH-1:0] fsm_current_state;
    reg [CHANNELS_WIDTH-1:0] ram_inc_counter;
    reg         fsm_enc_current_state;

    reg [ADDRWIDTH-1:0] fsm_cycle;
    reg [ADDRWIDTH-1:0] rd_addr_0;
    reg [LIMIT_SIZE_IACT-1:0] rd_cycle_loop_cnt_0;
    reg [SIZE_X_WIDTH-1:0] x_pos_in_w_cycle;
    reg [PE_POS_WIDTH-1:0] router_cycle;
    reg [PE_POS_WIDTH-1:0] pe_value;
    reg [PE_POS_WIDTH-1:0] pe_position;  // pe_value plus the offset of the cluster row
    wire [CHANNELS_WIDTH-1:0] values_per_word;
    wire [PE_POS_WIDTH-1:0] fsm_row_offset_ext = {{(PE_POS_WIDTH-ROW_OFFSET_WIDTH){1'b0}}, fsm_row_offset};
    wire [EXT_WIDTH-1:0] stride_x_ext = {{(EXT_WIDTH-STRIDE_WIDTH){1'b0}}, stride_x_i};
    // Last position in x direction that is stored, the kernel overlap included
    wire [EXT_WIDTH-1:0] x_pos_last = {{(EXT_WIDTH-SIZE_X_WIDTH){1'b0}}, iact_x_add_up}
                                    + {{(EXT_WIDTH-KERNEL_WIDTH){1'b0}}, wght_size_x} - stride_x_ext - 1;
    assign values_per_word = fully_connected_i ? 1 : iact_channels_per_pe_i;
    // Write addresses. Every bank holds the serial input window. Read neighboring
    // pixels from different banks, then skip those pixels when advancing to the next group.
    wire [ADDRWIDTH-1:0] ram_wr_addr;
    pagu #(
        .LEVELS     (WR_LEVELS),
        .LIMIT_WIDTH(LIMIT_SIZE_IACT),
        .ADDR_WIDTH (ADDRWIDTH)
    ) wr_pagu (
        .clk_i  (clk_i),
        .rst_ni (rst_ni),
        .clear_i(fsm_current_state != WRITE_TO_MEMORY),
        .step_i (ram_wr_en),
        .limit_i(wr_loop_limit),
        .inc_i  (wr_addr_inc),
        .addr_o (ram_wr_addr),
        .next_o ()
    );

    // Read addresses. The loops above level 0 step at the end of each computation.
    wire [ADDRWIDTH-1:0] rd_addr_next;
    wire                 last_enc_cycle = fsm_enc_cycle == iact_words_per_compute;
    // Without rotation the first row of a package sends, the routers pass the iacts down.
    assign sending    = rotation_i ? source_i : (fsm_row_offset == 0);
    assign enc_done_o = (fsm_enc_current_state == ENCODE) & last_enc_cycle;
    pagu #(
        .LEVELS     (RD_LEVELS - 1),
        .LIMIT_WIDTH(LIMIT_SIZE_IACT),
        .ADDR_WIDTH (ADDRWIDTH)
    ) rd_pagu (
        .clk_i  (clk_i),
        .rst_ni (rst_ni),
        .clear_i((fsm_enc_current_state == IDLE) & enable_store),
        .step_i ((fsm_enc_current_state == ENCODE) & last_enc_cycle & sending),
        .limit_i(rd_loop_limit[RD_LEVELS*LIMIT_SIZE_IACT-1:LIMIT_SIZE_IACT]),
        .inc_i  (rd_addr_inc[RD_LEVELS*ADDRWIDTH-1:ADDRWIDTH]),
        .addr_o (),
        .next_o (rd_addr_next)
    );
    wire [ADDRWIDTH-1:0] rd_addr_0_next = rd_addr_0 + rd_addr_inc[ADDRWIDTH-1:0];

    integer pec, per;
    always @(posedge clk_i, negedge rst_ni) begin
      if (!rst_ni) begin
        fsm_enc_current_state      <= IDLE;
        iact_data_o                <= 0;
        iact_enable_o              <= 0;
        iact_choose_o              <= 0;
        fsm_enc_cycle              <= 0;
        ram_inc_counter            <= 0;
        ram_rd_addr                <= 0;
        ram_rd_en                  <= 0;
        enc_first_word             <= 0;
        current_iact_cycle_mod_reg <= 0;
        rd_addr_0                  <= 0;
        pe_value                    = 0;
        pe_position                 = 0;
        rd_cycle_loop_cnt_0        <= 0;
      end else begin
        case (fsm_enc_current_state)
          IDLE: begin
            iact_data_o                <= 0;
            iact_choose_o              <= {PES{NUM_GLB_IACT[IACT_CHOOSE_BITS-1:0]}};
            fsm_enc_cycle              <= 0;
            ram_inc_counter            <= 0;
            ram_rd_en                  <= 0;
            current_iact_cycle_mod_reg <= 0;
            enc_first_word             <= 0;
            if (enable_store) begin
              ram_rd_addr <= 0;
              rd_addr_0   <= 0;
            end
            if (fsm_enc_cycle == 0) begin
              iact_enable_o <= 0;
            end
            if (fsm_enc_cycle == 1) begin
              if (iact_ready_i != {((NUM_GLB_IACT)) {1'b1}}) begin
                fsm_enc_cycle <= fsm_enc_cycle;
              end else begin
                fsm_enc_current_state     <= ENCODE;
                fsm_enc_cycle             <= 0;
                enc_first_word            <= 1;
                // The window register is pre-decremented so its first advance
                // lands on row 0. It used to start at ~0 with a +1 step; since
                // 4cc9e07 it steps by NUM_GLB_IACT, and ~0 + NUM_GLB_IACT wraps
                // to NUM_GLB_IACT-1, which skipped rows 0..NUM_GLB_IACT-2 and
                // never met the wrap compare, so iact_choose selected almost no
                // PE and conv layers stalled without iacts.
                current_iact_cycle_mod_reg <= 0 - NUM_GLB_IACT;
                ram_inc_counter            <= ~0;
                if (sending) begin
                  ram_rd_en <= 1;
                end
              end
            end
          end
          ENCODE: begin
            fsm_enc_cycle <= fsm_enc_cycle + 1;
            ram_rd_en     <= 0;
            iact_enable_o <= 0;
            if (sending) begin
              ram_rd_en             <= 1;
              if (!enc_first_word) begin
                iact_enable_o <= {((NUM_GLB_IACT)){1'b1}};
              end
              iact_data_o <= ram_data_o;
            end
            //Delay for one cycle
            //Check, wether amount of channels is odd
            for (pec = 0; pec < PE_X; pec = pec + 1) begin
              for (per = 0; per < PE_Y; per = per + 1) begin
                pe_value = (pec[PE_POS_WIDTH-1:0] * stride_x_ext[PE_POS_WIDTH-1:0]) + per[PE_POS_WIDTH-1:0];
                pe_position = pe_value + fsm_row_offset_ext;
                if ((pe_position >= current_iact_cycle_mod_reg)
                &   (pe_position < (current_iact_cycle_mod_reg + NUM_GLB_IACT))
                ) begin
                  // The distance is less than NUM_GLB_IACT, so the low bits of both are enough.
                  iact_choose_o[per*PE_X*$clog2(NUM_GLB_IACT+1)+pec*$clog2(NUM_GLB_IACT+1)+: $clog2(NUM_GLB_IACT+1)] <=
                      pe_position[IACT_CHOOSE_BITS-1:0] - current_iact_cycle_mod_reg[IACT_CHOOSE_BITS-1:0];
                end else begin
                  iact_choose_o[per*PE_X*$clog2(NUM_GLB_IACT+1)+pec*$clog2(NUM_GLB_IACT+1)+: $clog2(NUM_GLB_IACT+1)] <=
                      NUM_GLB_IACT;
                end
                if (fully_connected_i & (pec != 0)) begin
                  iact_choose_o[per*PE_X*$clog2(NUM_GLB_IACT+1)+pec*$clog2(NUM_GLB_IACT+1)+: $clog2(NUM_GLB_IACT+1)] <=
                      NUM_GLB_IACT;
                end
              end
            end
            pe_value    = 0;
            pe_position = 0;
            // Full Iact Cycle
            ram_inc_counter <= ram_inc_counter + 1;
            if ((ram_inc_counter >= values_per_word - 1) & (ram_inc_counter != 0)) begin
              ram_inc_counter        <= 0;
            end
            // Single-channel delivery advances every clock. Prefetch its
            // next address one clock before advancing the PE selection so
            // the two-stage RAM read has completed when enable is asserted.
            if (single_channel ||
                ((ram_inc_counter + 1) % MAX_CHANNELS_IACT_GLB == MAX_CHANNELS_IACT_GLB - 1)) begin
              if ((single_channel && (ram_inc_counter != {CHANNELS_WIDTH{1'b1}})) || (ram_inc_counter == 0)) begin
                  current_iact_cycle_mod_reg <= current_iact_cycle_mod_reg + NUM_GLB_IACT;
                  if (current_iact_cycle_mod_reg == (needed_iact_router_cycles_i - 1) * NUM_GLB_IACT) begin
                    current_iact_cycle_mod_reg <= 0;
                  end
              end
              //All Iacts per Computing Cycle are transmitted
              if (!single_channel || (ram_inc_counter != {CHANNELS_WIDTH{1'b1}})) enc_first_word <= 0;
              // A row that does not send keeps its read addresses for its next turn.
              if (sending) begin
                ram_rd_addr            <= ram_rd_addr + 1;
                rd_cycle_loop_cnt_0    <= rd_cycle_loop_cnt_0 + 1;
                if (rd_cycle_loop_cnt_0 == rd_loop_limit[LIMIT_SIZE_IACT-1:0]) begin
                  rd_cycle_loop_cnt_0  <= 0;
                  rd_addr_0            <= rd_addr_0_next;
                  ram_rd_addr          <= rd_addr_0_next;
                end
              end
            end
            if (last_enc_cycle) begin
              if (sending) begin
                ram_rd_addr              <= rd_addr_next;
                rd_addr_0                <= rd_addr_next;
              end
              fsm_enc_current_state      <= IDLE;
              rd_cycle_loop_cnt_0        <= 0;
              current_iact_cycle_mod_reg <= 0;
              ram_rd_en                  <= 0;
              ram_inc_counter            <= 0;
              fsm_enc_cycle              <= 0;
            end
          end
          default: begin
            ram_rd_en             <= 0;
            fsm_enc_current_state <= IDLE;
          end
        endcase
        if (enable_converter & configured) begin
          fsm_enc_cycle <= 1;
        end
        if (reset_cycle_i) begin
          fsm_enc_current_state      <= IDLE;
          iact_data_o                <= 0;
          iact_enable_o              <= 0;
          iact_choose_o              <= 0;
          fsm_enc_cycle              <= 0;
          ram_inc_counter            <= 0;
          ram_rd_addr                <= 0;
          ram_rd_en                  <= 0;
          enc_first_word             <= 0;
          current_iact_cycle_mod_reg <= 0;
        end
      end
    end
reg [SIZE_X_WIDTH-1:0] iact_values_per_cluster_transmit;
wire [SIZE_X_WIDTH-1:0] next_x_value_add;
assign next_x_value_add = x_range_lower_bound + x_pos_inc;

reg enable_write_to_storage;
    integer signed r, w;
    always @(posedge clk_i, negedge rst_ni) begin
      // Reset
      if (!rst_ni) begin
        // Initialize the FSM cycle counter to 0 for tracking FSM state transitions
        fsm_cycle                     <= 0;
        enable_write_to_storage       <= 0;
        router_cycle                  <= 0;
        fsm_current_state             <= FSM_INITIALIZE;
        fsm_row_offset                <= 0;
        x_range_lower_bound           <= 0;
        x_start                       <= 0;
        ready_o                       <= 0;
        configured                    <= 0;
        ram_wr_en                     <= 0;
        wght_size_x                   <= 0;
        x_pos_in_w_cycle              <= 0;
        iact_values_per_cluster_transmit <= 0;
        for (r = 0; r < NUM_GLB_IACT; r = r + 1) begin
          for (w = 0; w < WORDS_PER_TRANS; w = w + 1) begin
            mem_data_payload_reg[r][w]  <= 0;
          end
        end
      end else begin
        case (fsm_current_state)
          FSM_INITIALIZE: begin
            fsm_cycle               <= 0;
            enable_write_to_storage <= 0;
            router_cycle            <= 0;
            fsm_current_state       <= GET_PARAMETER;
            fsm_row_offset          <= 0;
            ram_wr_en               <= 0;
            wght_size_x                   <= 0;
            x_pos_in_w_cycle              <= 0;
            ready_o                       <= 1;
          end

          GET_PARAMETER: begin
            fsm_cycle                  <= 0;
            x_pos_in_w_cycle           <= 0;
            router_cycle               <= 0;
            ram_wr_en                  <= 0;
            if (fully_connected_i) begin
              iact_values_per_cluster_transmit <= ({{(SIZE_X_WIDTH-CHANNELS_WIDTH){1'b0}}, iact_channels_per_pe_i}/2) * PE_Y;
            end else begin
              iact_values_per_cluster_transmit <= needed_iact_router_cycles_i * NUM_GLB_IACT;
            end
            if (enable_store) begin
              fsm_current_state   <= WRITE_TO_MEMORY;
              x_pos_in_w_cycle    <= 0;
              x_range_lower_bound <= x_start;
              router_cycle        <= 0;
            end
          end

          WRITE_TO_MEMORY: begin
            // With rotation every row stores its own parts of the input row, otherwise some
            // configurations store the whole row.
            if (((CLUSTER_ROWS != 1 & (CLUSTER_ROWS * PE_Y >= 2 * wght_size_x_i)) | CLUSTER_COLUMNS != 1) |
            (NUM_GLB_IACT != 1) | rotation_i) begin
              enable_write_to_storage <= 0;
              if (x_pos_in_w_cycle >= x_range_lower_bound) begin
                if (x_pos_in_w_cycle < x_range_lower_bound + iact_values_per_cluster_transmit) begin
                  enable_write_to_storage <= 1;
                end else begin
                  if (next_x_value_add >= iact_x_add_up) begin
                    x_range_lower_bound <= x_start;
                  end else begin
                    x_range_lower_bound <= next_x_value_add;
                    if (x_pos_in_w_cycle <= next_x_value_add + iact_values_per_cluster_transmit) begin
                      if (x_pos_in_w_cycle >= next_x_value_add) begin
                        enable_write_to_storage <= 1;
                      end
                    end
                  end
                end
              end
              x_pos_in_w_cycle <= x_pos_in_w_cycle + 1;
              if ({{(EXT_WIDTH-SIZE_X_WIDTH){1'b0}}, x_pos_in_w_cycle} == x_pos_last) begin
                x_pos_in_w_cycle    <= 0;
                x_range_lower_bound <= x_start;
              end
            end else begin
              enable_write_to_storage <= 1;
            end
            ram_wr_en <= 0;
            // The x position counts on for activations of other rows, only the words of this row are stored.
            if (enable_write_to_storage & store_i) begin
              for (w = 0; w < WORDS_PER_TRANS; w = w + 1) begin
                for (r = 0; r < NUM_GLB_IACT; r = r + 1) begin
                  if ({{(EXT_WIDTH-PE_POS_WIDTH){1'b0}}, router_cycle} == r) begin
                    mem_data_payload_reg[r][w] <= storage_i[w*DATA_IACT_BITWIDTH+:DATA_IACT_BITWIDTH];
                  end
                end
              end
              router_cycle <= router_cycle + 1;
              if (router_cycle == NUM_GLB_IACT - 1) begin
                router_cycle        <= 0;
                ram_wr_en           <= 1;
              end
            end
            if (ram_wr_en) begin
              fsm_cycle           <= fsm_cycle + 1;
            end
            if (fsm_cycle == needed_iact_buffer_words_i - 1) begin
              fsm_cycle           <= 0;
              fsm_current_state   <= GET_PARAMETER;
              ram_wr_en           <= 0;
            end
          end

          default: begin
            fsm_current_state <= FSM_INITIALIZE;

          end
        endcase
        if (enable_config) begin
          fsm_row_offset <= params[SIZE_X_WIDTH+:ROW_OFFSET_WIDTH];
          x_start        <= params[SIZE_X_WIDTH-1:0];
          ready_o        <= 1;
          configured     <= 1;
        end
        wght_size_x                   <= wght_size_x_i;
        if (reset_cycle_i) begin
          fsm_current_state <= FSM_INITIALIZE;
        end
      end
    end

    genvar r_gen, w_gen;
    for (r_gen = 0; r_gen < NUM_GLB_IACT; r_gen = r_gen + 1) begin : BUFFER
      wire [BITS_PER_ROUTER-1:0]ram_data_i_w;
      wire [BITS_PER_ROUTER-1:0]ram_data_o_w;
      wire [ADDRWIDTH-1:0] bank_addr = ram_wr_en ? ram_wr_addr :ram_rd_addr;
      RAM_SP #(
          .DataWidth(BITS_PER_ROUTER),
          .AddrWidth(ADDRWIDTH),
          .Pipelined(1)
      ) iact_buffer_SP (
          .clk_i   (clk_i),
          .rd_en_i (ram_rd_en),
          .wr_mask_i(1'b1),
          .wr_en_i (ram_wr_en & (!fully_connected_i | (r_gen == 0))),
          .addr_i  (bank_addr),
          .data_i  (ram_data_i_w),
          .data_o  (ram_data_o_w)
      );
    end
    for (r_gen = 0; r_gen < NUM_GLB_IACT; r_gen = r_gen + 1) begin
      assign ram_data_o[r_gen * BITS_PER_ROUTER+:BITS_PER_ROUTER]=BUFFER[r_gen].ram_data_o_w;
      for (w_gen = 0; w_gen < WORDS_PER_TRANS; w_gen = w_gen + 1) begin
        assign BUFFER[r_gen].ram_data_i_w[w_gen * DATA_IACT_BITWIDTH +:DATA_IACT_BITWIDTH] = mem_data_payload_reg[r_gen][w_gen];
      end
    end
  endgenerate
endmodule
