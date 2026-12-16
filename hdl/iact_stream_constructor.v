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
    input      [                       SIZE_X_WIDTH-1:0] x_pos_inc,
    input      [                          ADDRWIDTH-1:0] needed_iact_buffer_words_i,
    input      [                COMPUTE_CYCLE_WIDTH-1:0] iact_words_per_compute,
    input      [                    LIMIT_SIZE_IACT-1:0] rd_loop_limit_0,
    input      [                    LIMIT_SIZE_IACT-1:0] rd_loop_limit_1,
    input      [                    LIMIT_SIZE_IACT-1:0] rd_loop_limit_2,
    input      [                    LIMIT_SIZE_IACT-1:0] rd_loop_limit_3,
    input      [                    LIMIT_SIZE_IACT-1:0] rd_loop_limit_4,
    input      [                          ADDRWIDTH-1:0] rd_addr_inc_0,
    input      [                          ADDRWIDTH-1:0] rd_addr_inc_1,
    input      [                          ADDRWIDTH-1:0] rd_addr_inc_2,
    input      [                          ADDRWIDTH-1:0] rd_addr_inc_3,
    input      [                          ADDRWIDTH-1:0] rd_addr_inc_4,
    input      [                    LIMIT_SIZE_IACT-1:0] wr_loop_limit_0,
    input      [                    LIMIT_SIZE_IACT-1:0] wr_loop_limit_1,
    input      [                    LIMIT_SIZE_IACT-1:0] wr_loop_limit_2,
    input      [                          ADDRWIDTH-1:0] wr_addr_inc_0,
    input      [                          ADDRWIDTH-1:0] wr_addr_inc_1,
    input      [                          ADDRWIDTH-1:0] wr_addr_inc_2,
    input      [                          ADDRWIDTH-1:0] wr_addr_inc_3
);
  // Dense input arrives as consecutive pairs. Pairs rotate through PE rows,
  // then through cluster rows, matching DenseWghtStreamMapper.
  // The source stream rotates over PE rows. A physical activation bank can
  // hold more than one row's slice when there are fewer banks than PE rows.
  reg [IACT_CHOOSE_BITS-1:0] fc_write_bank_q;
  // Single-channel rows share the two subwords consumed by the PE pipeline.
  reg single_write_half_q;
  wire single_channel = !fully_connected_i && (iact_channels_per_pe_i == 1);
  reg                           ram_wr_en;
  reg                           configured;
  reg  [         ADDRWIDTH-1:0] ram_wr_addr;
  reg                           ram_rd_en;
  reg  [         ADDRWIDTH-1:0] ram_rd_addr;
  wire [     WORD_BITWIDTH-1:0] ram_data_o;
  reg  [         ADDRWIDTH-1:0] address_storage;
  reg  [  ROW_OFFSET_WIDTH-1:0] fsm_row_offset;
  reg  [      SIZE_X_WIDTH-1:0] x_start;
  reg  [      SIZE_X_WIDTH-1:0] x_range_lower_bound;
  reg  [      PE_POS_WIDTH-1:0] needed_iact_router_cycles_reg;
  reg                           enc_first_word;         // no data from the RAM yet, iact_enable_o stays low
  reg  [      PE_POS_WIDTH-1:0] current_iact_cycle_mod_reg;
  reg  [      KERNEL_WIDTH-1:0] wght_size_x;
  reg  [DATA_IACT_BITWIDTH-1:0] mem_data_payload_reg   [NUM_GLB_IACT-1:0][  WORDS_PER_TRANS-1:0];
  reg  [      PE_POS_WIDTH-1:0] iact_router_counter;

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
    reg         ram_inc_counter_offset;
    reg         fsm_enc_current_state;
    reg [CHANNELS_WIDTH-1:0] iacts_in_one_trans;

    reg [ADDRWIDTH-1:0] fsm_cycle;
    reg [ADDRWIDTH-1:0] wr_addr_0;
    reg [ADDRWIDTH-1:0] wr_addr_1;
    reg [ADDRWIDTH-1:0] wr_addr_2;
    reg [ADDRWIDTH-1:0] wr_addr_3;
    reg [ADDRWIDTH-1:0] rd_addr_0;
    reg [ADDRWIDTH-1:0] rd_addr_1;
    reg [ADDRWIDTH-1:0] rd_addr_2;
    reg [ADDRWIDTH-1:0] rd_addr_3;
    reg [ADDRWIDTH-1:0] rd_addr_4;
    reg [LIMIT_SIZE_IACT-1:0] wr_cycle_loop_cnt_0;
    reg [LIMIT_SIZE_IACT-1:0] wr_cycle_loop_cnt_1;
    reg [LIMIT_SIZE_IACT-1:0] wr_cycle_loop_cnt_2;
    reg [LIMIT_SIZE_IACT-1:0] rd_cycle_loop_cnt_0;
    reg [LIMIT_SIZE_IACT-1:0] rd_cycle_loop_cnt_1;
    reg [LIMIT_SIZE_IACT-1:0] rd_cycle_loop_cnt_2;
    reg [LIMIT_SIZE_IACT-1:0] rd_cycle_loop_cnt_3;
    reg [LIMIT_SIZE_IACT-1:0] rd_cycle_loop_cnt_4;
    reg [SIZE_X_WIDTH-1:0] x_pos_in_w_cycle;
    reg [PE_POS_WIDTH-1:0] router_cycle;
    reg [CHANNELS_WIDTH-1:0] extra_compute_cycles;
    reg [CHANNELS_WIDTH-1:0] extra_cycles;
    reg [PE_POS_WIDTH-1:0] choose_offset;
    reg [PE_POS_WIDTH-1:0] pe_value;
    reg [PE_POS_WIDTH-1:0] pe_position;  // pe_value plus the offset of the cluster row
    wire [ADDRWIDTH-1:0] wr_addr_inc_0_next;
    wire [ADDRWIDTH-1:0] wr_addr_inc_1_next;
    wire [ADDRWIDTH-1:0] wr_addr_inc_2_next;
    wire [ADDRWIDTH-1:0] wr_addr_inc_3_next;
    wire [ADDRWIDTH-1:0] rd_addr_inc_0_next;
    wire [ADDRWIDTH-1:0] rd_addr_inc_1_next;
    wire [ADDRWIDTH-1:0] rd_addr_inc_2_next;
    wire [ADDRWIDTH-1:0] rd_addr_inc_3_next;
    wire [ADDRWIDTH-1:0] rd_addr_inc_4_next;
    wire [CHANNELS_WIDTH-1:0] values_per_word;
    wire [LIMIT_SIZE_IACT-1:0] rd_loop_limit_with_extra;
    wire [   PE_POS_WIDTH-1:0] pe_value_offset;
    wire [COMPUTE_CYCLE_WIDTH-1:0] compute_cycles;
    wire [PE_POS_WIDTH-1:0] fsm_row_offset_ext = {{(PE_POS_WIDTH-ROW_OFFSET_WIDTH){1'b0}}, fsm_row_offset};
    wire [EXT_WIDTH-1:0] stride_x_ext = {{(EXT_WIDTH-STRIDE_WIDTH){1'b0}}, stride_x_i};
    // Last position in x direction that is stored, the kernel overlap included
    wire [EXT_WIDTH-1:0] x_pos_last = {{(EXT_WIDTH-SIZE_X_WIDTH){1'b0}}, iact_x_add_up}
                                    + {{(EXT_WIDTH-KERNEL_WIDTH){1'b0}}, wght_size_x} - stride_x_ext - 1;
    assign values_per_word = fully_connected_i ? 1 : iact_channels_per_pe_i;
    // Every bank holds the serial input window. Read neighboring pixels from
    // different banks, then skip those pixels when advancing to the next group.
    assign wr_addr_inc_0_next = wr_addr_0 + wr_addr_inc_0;
    assign wr_addr_inc_1_next = wr_addr_1 + wr_addr_inc_1;
    assign wr_addr_inc_2_next = wr_addr_2 + wr_addr_inc_2;
    assign wr_addr_inc_3_next = wr_addr_3 + wr_addr_inc_3;
    assign rd_addr_inc_0_next = rd_addr_0 + rd_addr_inc_0;
    assign rd_addr_inc_1_next = rd_addr_1 + rd_addr_inc_1;
    assign rd_addr_inc_2_next = rd_addr_2 + rd_addr_inc_2;
    assign rd_addr_inc_3_next = rd_addr_3 + rd_addr_inc_3;
    assign rd_loop_limit_with_extra = NUM_GLB_IACT == 1 ? rd_loop_limit_0 : rd_loop_limit_0 + {{(LIMIT_SIZE_IACT-CHANNELS_WIDTH){1'b0}}, extra_cycles};
    assign pe_value_offset = NUM_GLB_IACT == 1 ? fsm_row_offset_ext : fsm_row_offset_ext + choose_offset;
    assign compute_cycles = NUM_GLB_IACT == 1 ? iact_words_per_compute : iact_words_per_compute + {{(COMPUTE_CYCLE_WIDTH-CHANNELS_WIDTH){1'b0}}, extra_compute_cycles};
    // Single-channel RAM words hold two image rows. Move by whole row pairs,
    // keeping the remaining half-row for the next window's initial read.
    assign rd_addr_inc_4_next = rd_addr_4 + rd_addr_inc_4;

    integer pec, per;
    always @(posedge clk_i, negedge rst_ni) begin
      if (!rst_ni) begin
        fsm_enc_current_state      <= IDLE;
        iact_data_o                <= 0;
        iact_enable_o              <= 0;
        iact_choose_o              <= 0;
        fsm_enc_cycle              <= 0;
        ram_inc_counter            <= 0;
        ram_inc_counter_offset     <= 0;
        ram_rd_addr                <= 0;
        ram_rd_en                  <= 0;
        enc_first_word             <= 0;
        current_iact_cycle_mod_reg <= 0;
        rd_addr_0                  <= 0;
        rd_addr_1                  <= 0;
        rd_addr_2                  <= 0;
        rd_addr_3                  <= 0;
        rd_addr_4                  <= 0;
        extra_compute_cycles       <= 0;
        extra_cycles               <= 0;
        choose_offset              <= 0;
        pe_value                    = 0;
        pe_position                 = 0;
        rd_cycle_loop_cnt_0        <= 0;
        rd_cycle_loop_cnt_1        <= 0;
        rd_cycle_loop_cnt_2        <= 0;
        rd_cycle_loop_cnt_3        <= 0;
        rd_cycle_loop_cnt_4        <= 0;
      end else begin
        case (fsm_enc_current_state)
          IDLE: begin
            iact_data_o                <= 0;
            iact_choose_o              <= {PES{NUM_GLB_IACT[IACT_CHOOSE_BITS-1:0]}};
            fsm_enc_cycle              <= 0;
            ram_inc_counter            <= 0;
            ram_inc_counter_offset     <= 0;
            ram_rd_en                  <= 0;
            current_iact_cycle_mod_reg <= 0;
            enc_first_word             <= 0;
            if (enable_store) begin
              ram_rd_addr <= 0;
              rd_addr_0   <= 0;
              rd_addr_1   <= 0;
              rd_addr_2   <= 0;
              rd_addr_3   <= 0;
              rd_addr_4   <= 0;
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
                if (fsm_row_offset == 0) begin
                  ram_rd_en <= 1;
                end
              end
            end
          end
          ENCODE: begin
            fsm_enc_cycle <= fsm_enc_cycle + 1;
            ram_rd_en     <= 0;
            iact_enable_o <= 0;
            if (fsm_row_offset == 0) begin
              ram_rd_en             <= 1;
              if (!enc_first_word) begin
                if ((ram_rd_addr <= address_storage)) begin
                  iact_enable_o <= {((NUM_GLB_IACT)){1'b1}};
                end
              end
              iact_data_o <= ram_data_o;
            end
            //Delay for one cycle
            //Check, wether amount of channels is odd
            for (pec = 0; pec < PE_X; pec = pec + 1) begin
              for (per = 0; per < PE_Y; per = per + 1) begin
                pe_value = (pec[PE_POS_WIDTH-1:0] * stride_x_ext[PE_POS_WIDTH-1:0]) + per[PE_POS_WIDTH-1:0];
                pe_position = pe_value + pe_value_offset;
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
            if ((ram_inc_counter + ram_inc_counter_offset >= values_per_word - 1) & (ram_inc_counter + ram_inc_counter_offset != 0)) begin
              ram_inc_counter        <= 0;
              ram_inc_counter_offset <= 0;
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
              ram_rd_addr            <= ram_rd_addr + 1;
              rd_cycle_loop_cnt_0    <= rd_cycle_loop_cnt_0 + 1;
              if (rd_cycle_loop_cnt_0 == rd_loop_limit_with_extra) begin
                rd_cycle_loop_cnt_0  <= 0;
                rd_addr_0            <= rd_addr_inc_0_next;
                ram_rd_addr          <= rd_addr_inc_0_next;
              end
            end
            if (fsm_enc_cycle == compute_cycles) begin
              ram_rd_addr         <= rd_addr_inc_1_next;
              rd_addr_0           <= rd_addr_inc_1_next;
              rd_addr_1           <= rd_addr_inc_1_next;
              rd_cycle_loop_cnt_1 <= rd_cycle_loop_cnt_1 + 1;
              if (rd_cycle_loop_cnt_1 == rd_loop_limit_1) begin
                rd_cycle_loop_cnt_1 <= 0;
                ram_rd_addr         <= rd_addr_inc_2_next;
                rd_addr_0           <= rd_addr_inc_2_next;
                rd_addr_1           <= rd_addr_inc_2_next;
                rd_addr_2           <= rd_addr_inc_2_next;
                rd_cycle_loop_cnt_2 <= rd_cycle_loop_cnt_2 + 1;
                if (rd_cycle_loop_cnt_2 == rd_loop_limit_2) begin
                  rd_cycle_loop_cnt_2 <= 0;
                  ram_rd_addr         <= rd_addr_inc_3_next;
                  rd_addr_0           <= rd_addr_inc_3_next;
                  rd_addr_1           <= rd_addr_inc_3_next;
                  rd_addr_2           <= rd_addr_inc_3_next;
                  rd_addr_3           <= rd_addr_inc_3_next;
                  rd_cycle_loop_cnt_3 <= rd_cycle_loop_cnt_3 + 1;
                  if (rd_cycle_loop_cnt_3 == rd_loop_limit_3) begin
                    rd_cycle_loop_cnt_3 <= 0;
                    ram_rd_addr         <= rd_addr_inc_4_next;
                    rd_addr_0           <= rd_addr_inc_4_next;
                    rd_addr_1           <= rd_addr_inc_4_next;
                    rd_addr_2           <= rd_addr_inc_4_next;
                    rd_addr_3           <= rd_addr_inc_4_next;
                    rd_addr_4           <= rd_addr_inc_4_next;
                    rd_cycle_loop_cnt_4 <= rd_cycle_loop_cnt_4;
                    if (rd_cycle_loop_cnt_4 == rd_loop_limit_4) begin
                      rd_cycle_loop_cnt_4 <= 0;
                      ram_rd_addr         <= 0;
                      rd_addr_0           <= 0;
                      rd_addr_1           <= 0;
                      rd_addr_2           <= 0;
                      rd_addr_3           <= 0;
                      rd_addr_4           <= 0;
                    end
                  end
                end
              end
              fsm_enc_current_state      <= IDLE;
              extra_compute_cycles                  <= 0;
              extra_cycles               <= 0;
              choose_offset              <= 0;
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
          if (fully_connected_i) rd_addr_2 <= 0;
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
        single_write_half_q           <= 0;
        // Initialize the FSM cycle counter to 0 for tracking FSM state transitions
        fc_write_bank_q               <= 0;
        fsm_cycle                     <= 0;
        enable_write_to_storage       <= 0;
        wr_addr_0                     <= 0;
        wr_addr_1                     <= 0;
        wr_addr_2                     <= 0;
        wr_addr_3                     <= 0;
        iacts_in_one_trans            <= 0;
        router_cycle                  <= 0;
        fsm_current_state             <= FSM_INITIALIZE;
        fsm_row_offset                <= 0;
        x_range_lower_bound           <= 0;
        x_start                       <= 0;
        ready_o                       <= 0;
        configured                    <= 0;
        ram_wr_en                     <= 0;
        ram_wr_addr                   <= 0;
        address_storage               <= 0;
        iact_router_counter           <= 0;
        needed_iact_router_cycles_reg <= 0;
        wght_size_x                   <= 0;
        x_pos_in_w_cycle              <= 0;
        wr_cycle_loop_cnt_0           <= 0;
        wr_cycle_loop_cnt_1           <= 0;
        wr_cycle_loop_cnt_2           <= 0;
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
            wr_addr_1               <= 0;
            wr_addr_2               <= 0;
            router_cycle            <= 0;
            fsm_current_state       <= GET_PARAMETER;
            fsm_row_offset          <= 0;
            ram_wr_en               <= 0;
            ram_wr_addr             <= 0;
            address_storage         <= -1;
            iact_router_counter     <= 0;
            needed_iact_router_cycles_reg <= 0;
            wght_size_x                   <= 0;
            x_pos_in_w_cycle              <= 0;
            ready_o                       <= 1;
          end

          GET_PARAMETER: begin
            fsm_cycle                  <= 0;
            ram_wr_addr                <= 0;
            x_pos_in_w_cycle           <= 0;
            router_cycle               <= 0;
            ram_wr_en                  <= 0;
            iact_router_counter        <= 0;
            iacts_in_one_trans         <= ((values_per_word+1) / MAX_CHANNELS_IACT_GLB);
            if (fully_connected_i) begin
              iact_values_per_cluster_transmit <= ({{(SIZE_X_WIDTH-CHANNELS_WIDTH){1'b0}}, iact_channels_per_pe_i}/2) * PE_Y;
            end else begin
              iact_values_per_cluster_transmit <= needed_iact_router_cycles_i * NUM_GLB_IACT;
            end
            if (enable_store) begin
              fsm_current_state   <= WRITE_TO_MEMORY;
              wr_addr_0           <= 0;
              wr_addr_1           <= 0;
              wr_addr_2           <= 0;
              wr_addr_3           <= 0;
              wr_cycle_loop_cnt_0 <= 0;
              x_pos_in_w_cycle    <= 0;
              x_range_lower_bound <= x_start;
              if (0 == (iacts_in_one_trans - 1)) begin
                router_cycle        <= 0;
                iact_router_counter <= iact_router_counter + 1;
                if (iact_router_counter == needed_iact_router_cycles_reg - 1) begin
                  iact_router_counter <= 0;
                end
              end
              router_cycle <= 0;
            end
          end

          WRITE_TO_MEMORY: begin
            if (((CLUSTER_ROWS != 1 & (CLUSTER_ROWS * PE_Y >= 2 * wght_size_x_i)) | CLUSTER_COLUMNS != 1) |
            (NUM_GLB_IACT != 1)) begin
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
            if (enable_write_to_storage) begin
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
              ram_wr_addr         <= wr_addr_inc_0_next;
              wr_addr_0           <= wr_addr_inc_0_next;
              wr_cycle_loop_cnt_0 <= wr_cycle_loop_cnt_0 + 1;
              if (wr_cycle_loop_cnt_0 == wr_loop_limit_0) begin
                wr_cycle_loop_cnt_0 <= 0;
                wr_addr_0           <= wr_addr_inc_1_next;
                wr_addr_1           <= wr_addr_inc_1_next;
                ram_wr_addr         <= wr_addr_inc_1_next;
                wr_cycle_loop_cnt_1 <= wr_cycle_loop_cnt_1 + 1;
                if (wr_cycle_loop_cnt_1 == wr_loop_limit_1) begin
                  wr_cycle_loop_cnt_1 <= 0;
                  wr_addr_0           <= wr_addr_inc_2_next;
                  wr_addr_1           <= wr_addr_inc_2_next;
                  wr_addr_2           <= wr_addr_inc_2_next;
                  ram_wr_addr         <= wr_addr_inc_2_next;
                  wr_cycle_loop_cnt_2 <= wr_cycle_loop_cnt_2 + 1;
                  if (wr_cycle_loop_cnt_2 == wr_loop_limit_2) begin
                    wr_cycle_loop_cnt_2 <= 0;
                    wr_addr_0           <= wr_addr_inc_3_next;
                    wr_addr_1           <= wr_addr_inc_3_next;
                    wr_addr_2           <= wr_addr_inc_3_next;
                    wr_addr_3           <= wr_addr_inc_3_next;
                    ram_wr_addr         <= wr_addr_inc_3_next;
                  end
                end
              end
            end
            if (fsm_cycle == needed_iact_buffer_words_i - 1) begin
              fsm_cycle           <= 0;
              fsm_current_state   <= GET_PARAMETER;
              ram_wr_en           <= 0;
              wr_cycle_loop_cnt_0 <= 0;
              wr_cycle_loop_cnt_1 <= 0;
              wr_cycle_loop_cnt_2 <= 0;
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
        needed_iact_router_cycles_reg <= needed_iact_router_cycles_i;
        wght_size_x                   <= wght_size_x_i;
        if (reset_cycle_i) begin
          fsm_current_state <= FSM_INITIALIZE;
          if (fully_connected_i) begin
            ram_wr_addr <= 0;
          end
        end
      end
    end

    genvar r_gen, w_gen;
    for (r_gen = 0; r_gen < NUM_GLB_IACT; r_gen = r_gen + 1) begin : BUFFER
      wire [BITS_PER_ROUTER-1:0]ram_data_i_w;
      wire [BITS_PER_ROUTER-1:0]ram_data_o_w;
      wire [ADDRWIDTH-1:0] bank_addr = ram_wr_en ? ram_wr_addr :ram_rd_addr;
      wire [WORDS_PER_TRANS-1:0] write_mask;
      wire [BITS_PER_ROUTER-1:0] write_data;
      for (w_gen = 0; w_gen < WORDS_PER_TRANS; w_gen = w_gen + 1) begin : WRITE_LANE
        // Successive single-channel rows fill the low and high halves.
        // A low-half write also clears the upper half for odd-height padding.
        assign write_mask[w_gen] = !single_channel || (w_gen != 0) || !single_write_half_q;
        assign write_data[w_gen*DATA_IACT_BITWIDTH+:DATA_IACT_BITWIDTH] = ram_data_i_w[w_gen*DATA_IACT_BITWIDTH+:DATA_IACT_BITWIDTH];
      end
      RAM_SP #(
          .DataWidth(BITS_PER_ROUTER),
          .AddrWidth(ADDRWIDTH),
          .Pipelined(1),
          .WriteMaskWidth(WORDS_PER_TRANS)
      ) iact_buffer_SP (
          .clk_i   (clk_i),
          .rd_en_i (ram_rd_en),
          .wr_en_i (ram_wr_en & (!fully_connected_i | (fc_write_bank_q == r_gen))),
          .wr_mask_i(write_mask),
          .addr_i  (bank_addr),
          .data_i  (write_data),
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
