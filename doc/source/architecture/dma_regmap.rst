.. _dma_regmap:

DMA Register Map System
=======================

Overview
--------

The DMA Register Map is a critical component of the OpenEye accelerator that enables efficient transfer of layer configuration parameters from software to hardware. This system implements a bit-packing protocol that reduces DMA bus traffic by ~90% compared to sending individual parameters.

The Problem
-----------

Hardware Challenge
~~~~~~~~~~~~~~~~~~

Each neural network layer requires approximately 40 configuration parameters to control execution:

.. list-table:: Layer Configuration Parameters
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter Category
     - Count
     - Examples
   * - Execution Control
     - 12
     - ``wght_cycles_reg``, ``stride_x_reg``, ``skipIact_reg``
   * - Buffer Management
     - 8
     - ``iact_channels_per_pe``, ``fc_size_reg``, ``iact_size_x``, ``iact_size_y``
   * - Advanced Control
     - 17
     - ``store_in_psum``, ``max_pooling``, ``filters_reg``, ``needed_y_cls_reg``
   * - Layer Type Flags
     - 2
     - ``send_data_out``, ``needed_iact_buffer_words_reg``

**Total**: 39+ parameters per layer

Efficiency Problem
~~~~~~~~~~~~~~~~~~

Sending these parameters individually would require:

.. code-block:: text

    40 parameters × 1 DMA transaction each = 40 bus transactions per layer

    For a 10-layer network:
      40 transactions/layer × 10 layers = 400 total DMA transactions

    Each DMA transaction has overhead:
      - Address setup: ~2 cycles
      - Bus arbitration: ~1 cycle
      - Data transfer: 1 cycle
      - Acknowledge: ~1 cycle
      ──────────────────────────────
      Total: ~5 cycles per parameter

    Total cycles: 400 transactions × 5 cycles = 2000 cycles

This represents significant latency before layer execution can begin.

The Solution
------------

Bit-Packing Protocol
~~~~~~~~~~~~~~~~~~~~

The register map system packs multiple parameters into 64-bit DMA words:

.. code-block:: text

    Traditional Approach:            Bit-Packed Approach:
    ┌─────────────────┐             ┌───────────────────────────────┐
    │ Transaction 1   │             │ Transaction 1 (64 bits)       │
    │ wght_cycles: 9  │             │ ┌────┬──┬──┬─┬─┬─┬────┬────┐ │
    └─────────────────┘             │ │wgt │sx│sy│i│w│p│psum│kern│ │
    ┌─────────────────┐             │ │cyc │  │  │a│g│s│dly │_sz │ │
    │ Transaction 2   │      ══>    │ │8bit│3b│3b│1│1│1│4bit│4bit│ │
    │ stride_x: 1     │             │ └────┴──┴──┴─┴─┴─┴────┴────┘ │
    └─────────────────┘             │  ...more params... (64 bits)  │
    ┌─────────────────┐             └───────────────────────────────┘
    │ Transaction 3   │             ┌───────────────────────────────┐
    │ stride_y: 1     │             │ Transaction 2 (64 bits)       │
    └─────────────────┘             │  ...buffer params...          │
    ...                             └───────────────────────────────┘
    (40 transactions)               (4 transactions total)

**Result**: 40 transactions → 4 transactions (90% reduction)

Architecture
------------

Component Overview
~~~~~~~~~~~~~~~~~~

The register map system consists of four components:

.. code-block:: text

    ┌────────────────────────────────────────────────────────┐
    │                   regmap.yaml                          │
    │    (Human-editable specification)                      │
    │    - Register names and bit widths                     │
    │    - Order determines packing                          │
    └─────────────────┬──────────────────────────────────────┘
                      │
                      ▼
    ┌────────────────────────────────────────────────────────┐
    │                 generator.py                           │
    │    (Code generator)                                    │
    │    - Calculates bit positions                          │
    │    - Determines transmission boundaries                │
    │    - Generates 3 output files                          │
    └────┬─────────────┬─────────────┬────────────────────────┘
         │             │             │
         ▼             ▼             ▼
    ┌─────────┐  ┌──────────┐  ┌─────────────┐
    │regmap_  │  │regmap_   │  │dma_storage.v│
    │params.vh│  │pack.py   │  │             │
    └─────────┘  └──────────┘  └─────────────┘
         │             │             │
         └─────────────┴─────────────┘
                      │
            Used by hardware and software

YAML Specification (regmap.yaml)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The YAML file defines the register layout:

.. code-block:: yaml

    dma_bitwidth: 64
    registers:
      # Execution control parameters
      - {name: wght_cycles_reg, width: 8}
      - {name: stride_x_reg, width: 3}
      - {name: stride_y_reg, width: 3}
      - {name: skipIact_reg, width: 1}
      - {name: skipWght_reg, width: 1}

      # Buffer management
      - {name: iact_channels_per_pe, width: 8}
      - {name: fc_size_reg, width: 12}

      # Advanced control
      - {name: store_in_psum, width: 1}
      - {name: max_pooling, width: 1}

      # ... more parameters ...

**Key Properties**:

- **Order matters**: Parameters are packed in the order specified
- **Width expressions**: Can use expressions like ``ceil(log2(CLUSTER_ROWS))``
- **No gaps**: All parameters form one bit stream that is cut into DMA words. A parameter may span several words
- **Optional parameters**: See :ref:`disabled_registers`

.. _disabled_registers:

Disabled Registers
~~~~~~~~~~~~~~~~~~

A register that only matters for an optional hardware feature can be switched off with an ``enable`` expression:

.. code-block:: yaml

    - {name: concat_limit, width: 16, enable: int(BRANCHES) > 1}
    - {name: stride_x, width: 3, enable: int(STRIDE_ENABLED), off_value: 1}

If the expression is 0 for the hardware configuration, the register takes no bits in the stream. Its output port in ``dma_storage.v`` keeps the full width and is driven with the constant 0, so synthesis removes the logic behind it:

.. code-block:: verilog

    output wire [15:0] concat_limit,
    // ...
    assign concat_limit = 16'd0;  // disabled in this configuration

``pack_registers`` raises a ``ValueError`` if a layer needs a disabled register, i.e. if its value is neither 0 nor ``off_value``. ``off_value`` is the value the hardware uses without the register (stride 1 in the example above).

``pack_registers`` also raises a ``ValueError`` if a value does not fit into its register. The message names the width expression, so the parameter to increase is visible. Negative increments are allowed, they wrap around in the hardware.

Registers with Several Values
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``count`` expression gives a register several values of the same width, for example one per loop level of an address generator:

.. code-block:: yaml

    - {name: psum_pagu_limit, width: int(LIMIT_SIZE_PSUM), count: int(PAGU_LEVELS_PSUM)}

``dma_storage.v`` has one port for all values, the first one in the lowest bits. ``pack_registers`` takes a list, missing values at its end are 0, and it raises a ``ValueError`` if the list is longer than ``count``.

Generator (generator.py)
~~~~~~~~~~~~~~~~~~~~~~~~

The generator reads the YAML and produces three files:

**Algorithm**:

.. code-block:: python

    layout = []
    bit_position = 0

    for register in yaml_registers:
        layout.append({
            'name': register.name,
            'width': register.width,
            'pos': bit_position            # position in the whole stream
        })
        if register.enabled:
            bit_position += register.width

    transmissions = ceil(bit_position / dma_bitwidth)

**Execution**:

.. code-block:: bash

    # Generate for main codebase
    python generator.py /path/to/regmap_dir

    # Generate for test environment
    python generator.py /path/to/test/cocotb_fpga

Generated Files
~~~~~~~~~~~~~~~

1. **regmap_params.vh** (Verilog Parameters)

   Defines bit positions for Verilog extraction:

   .. code-block:: verilog

       parameter DMA_BITWIDTH = 64;
       parameter TRANSMISSIONS = 4;

       // First bit of every register in the gapless parameter stream
       parameter PARAMETER_POS_stride_x = 0;
       parameter PARAMETER_POS_stride_y = 3;
       parameter PARAMETER_POS_skipIact_reg = 6;
       // ...

2. **regmap_pack.py** (Python Pack/Unpack)

   Provides functions for software to pack parameters:

   .. code-block:: python

       REGISTERS = [
           {'name': 'stride_x', 'width': 3, 'pos': 0},
           {'name': 'stride_y', 'width': 3, 'pos': 3},
           # ...
       ]

       def pack_registers(values):
           """Pack parameter dict into DMA words"""
           stream = 0
           for reg in REGISTERS:
               mask = (1 << reg['width']) - 1
               stream |= (values.get(reg['name'], 0) & mask) << reg['pos']
           word_mask = (1 << DMA_BITWIDTH) - 1
           return [(stream >> (i * DMA_BITWIDTH)) & word_mask for i in range(TRANSMISSIONS)]

3. **dma_storage.v** (Verilog Unpacking Module)

   Hardware module that receives DMA data and extracts parameters:

   .. code-block:: verilog

       module dma_storage (
           input  wire clk_i,
           input  wire rst_ni,
           input  wire write_en,
           input  wire [DMA_BITWIDTH-1:0] dma_data_i,
           output wire [2:0] stride_x,
           output wire [2:0] stride_y,
           // ... all other parameters ...
       );

       reg [(DMA_BITWIDTH * TRANSMISSIONS)-1:0] pipe_chain_reg;

       // After TRANSMISSIONS words, word 0 is in the lowest stage
       always @(posedge clk_i, negedge rst_ni) begin
           if (!rst_ni)
               pipe_chain_reg <= 0;
           else if (write_en)
               pipe_chain_reg <= {dma_data_i, pipe_chain_reg[(DMA_BITWIDTH * TRANSMISSIONS)-1:DMA_BITWIDTH]};
       end

       // Pure wiring, also for registers that span two words
       assign stride_x = pipe_chain_reg[PARAMETER_POS_stride_x + 2 : PARAMETER_POS_stride_x];
       assign stride_y = pipe_chain_reg[PARAMETER_POS_stride_y + 2 : PARAMETER_POS_stride_y];
       // ...
       endmodule

Data Flow
---------

Complete Flow for One Layer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following diagram shows how layer parameters flow from Python to hardware:

.. code-block:: text

    ┌────────────────────────────────────────────────────┐
    │ Python (layer_parameters.py)                       │
    │                                                    │
    │ 1. Calculate layer parameters:                    │
    │    params = {                                      │
    │        'wght_cycles_reg': 9,                       │
    │        'stride_x_reg': 1,                          │
    │        'stride_y_reg': 1,                          │
    │        'skipIact_reg': 0,                          │
    │        ...  (40 parameters total)                  │
    │    }                                               │
    └─────────────────┬──────────────────────────────────┘
                      │
                      ▼
    ┌────────────────────────────────────────────────────┐
    │ Python (regmap_pack.py)                            │
    │                                                    │
    │ 2. Pack parameters into 64-bit words:              │
    │    from regmap_pack import pack_registers          │
    │    words = pack_registers(params)                  │
    │                                                    │
    │    Result: [0x0000012345678901,  # Trans 0        │
    │             0xABCDEF0123456789,  # Trans 1        │
    │             0x9876543210ABCDEF,  # Trans 2        │
    │             0x0000000000000123]  # Trans 3        │
    └─────────────────┬──────────────────────────────────┘
                      │
                      ▼
    ┌────────────────────────────────────────────────────┐
    │ DMA Controller / Testbench                         │
    │                                                    │
    │ 3. Write each word over DMA:                       │
    │    for word in words:                              │
    │        dma_write(word)                             │
    │                                                    │
    │    Signals:                                        │
    │      write_en = 1                                  │
    │      dma_data_i = 64-bit word                      │
    └─────────────────┬──────────────────────────────────┘
                      │
                      ▼
    ┌────────────────────────────────────────────────────┐
    │ Hardware (dma_storage.v)                           │
    │                                                    │
    │ 4. Shift the words into a register chain and wire  │
    │    every parameter to its bits:                    │
    │    assign stride_x =                               │
    │        pipe_chain_reg[PARAMETER_POS_stride_x + 2   │
    │                       : PARAMETER_POS_stride_x];   │
    │                                                    │
    │ Output: Individual register values                 │
    └─────────────────┬──────────────────────────────────┘
                      │
                      ▼
    ┌────────────────────────────────────────────────────┐
    │ Other Hardware Modules                             │
    │ (PE_cluster, GLB_cluster, etc.)                    │
    │                                                    │
    │ 5. Read configuration registers:                   │
    │    - PE array uses stride_x_reg, stride_y_reg      │
    │    - GLB uses buffer size registers                │
    │    - Router uses skip flags                        │
    │    - Control logic uses layer type flags           │
    └────────────────────────────────────────────────────┘

Bit-Packing Details
-------------------

Packing Algorithm
~~~~~~~~~~~~~~~~~

Parameters are packed using bitwise operations:

.. code-block:: python

    # Packing (Python); the stream is cut into DMA words afterwards
    stream = 0
    for param in params:
        value = param_values[param.name]
        mask = (1 << param.width) - 1         # Create width-bit mask
        masked_value = value & mask           # Mask to width bits
        stream |= masked_value << param.pos   # Shift to position and OR

**Example**: Packing 3 parameters into transmission 0:

.. code-block:: python

    # Parameter values
    wght_cycles = 9     # 8 bits
    stride_x = 1        # 3 bits
    stride_y = 1        # 3 bits

    # Packing
    word = 0
    word |= (9 & 0xFF) << 0    # Bits [7:0]   = 0x09
    word |= (1 & 0x07) << 8    # Bits [10:8]  = 0x1
    word |= (1 & 0x07) << 11   # Bits [13:11] = 0x1

    # Result: word = 0x0909 (binary: 0000...0001001000001001)
    #                                        ^^^^--^^^^---^^^^
    #                                         sy    sx   wght

Unpacking Algorithm
~~~~~~~~~~~~~~~~~~~

Parameters are extracted using bit slicing:

.. code-block:: verilog

    // Unpacking (Verilog)
    wght_cycles_reg <= dma_data_i[7:0];      // Extract bits [7:0]
    stride_x_reg    <= dma_data_i[10:8];     // Extract bits [10:8]
    stride_y_reg    <= dma_data_i[13:11];    // Extract bits [13:11]

Or in Python for verification:

.. code-block:: python

    # Unpacking (Python)
    word = 0x0909
    wght_cycles = (word >> 0) & 0xFF    # Shift right 0, mask 8 bits → 9
    stride_x    = (word >> 8) & 0x07    # Shift right 8, mask 3 bits → 1
    stride_y    = (word >> 11) & 0x07   # Shift right 11, mask 3 bits → 1

Usage Examples
--------------

Generating the Register Map
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When adding a new parameter or modifying widths:

.. code-block:: bash

    # 1. Edit regmap.yaml
    vim test/cocotb_fpga/regmap.yaml

    # 2. Add your new parameter
    #    registers:
    #      ...
    #      - {name: my_new_param_reg, width: 6}

    # 3. Regenerate files
    cd test/cocotb_fpga
    make gen_rtl

    # Files updated:
    #   - hdl/include/regmap_params.vh
    #   - hdl/dma_storage.v
    #   - src/open_eye/regmap_pack.py

Using in Python Code
~~~~~~~~~~~~~~~~~~~~

From layer_parameters.py or test code:

.. code-block:: python

    from open_eye.regmap_pack import pack_registers, unpack_registers

    # Prepare parameter dictionary
    params = {
        'wght_cycles_reg': layer.weight_cycles,
        'stride_x_reg': layer.stride[0],
        'stride_y_reg': layer.stride[1],
        'skipIact_reg': 0 if layer.needs_iact else 1,
        # ... all 40 parameters ...
    }

    # Pack into DMA words
    dma_words = pack_registers(params)
    # Result: [0x..., 0x..., 0x..., 0x...]  (4 words)

    # Send to hardware
    for word in dma_words:
        dut.write_en.value = 1
        dut.dma_data_i.value = word
        await RisingEdge(dut.clk_i)

    # Verify (optional)
    readback = unpack_registers(dma_words)
    assert readback['wght_cycles_reg'] == layer.weight_cycles

Using in Verilog Code
~~~~~~~~~~~~~~~~~~~~~

From PE_cluster.v or other hardware modules:

.. code-block:: verilog

    `include "regmap_params.vh"

    module my_hardware_module (
        input wire clk_i,
        input wire [7:0] wght_cycles_reg,    // From dma_storage
        input wire [2:0] stride_x_reg,       // From dma_storage
        // ...
    );

    // Use the parameters
    always @(posedge clk_i) begin
        if (cycle_counter < wght_cycles_reg) begin
            // Process weight cycles
            stride_offset = pixel_x * stride_x_reg;
            // ...
        end
    end

    endmodule

Performance Analysis
--------------------

Bus Traffic Reduction
~~~~~~~~~~~~~~~~~~~~~

Comparison of traditional vs. bit-packed approach:

.. list-table:: DMA Traffic Comparison
   :header-rows: 1
   :widths: 30 25 25 20

   * - Metric
     - Traditional (Individual)
     - Bit-Packed
     - Improvement
   * - Parameters per layer
     - 40
     - 40
     - --
   * - Bits per parameter
     - 64 (padded)
     - 1-18 (actual)
     - Varies
   * - DMA transactions/layer
     - 40
     - 4
     - **90% fewer**
   * - Bits transferred/layer
     - 2560
     - 256
     - **90% less**
   * - Setup overhead/layer
     - 160 cycles
     - 16 cycles
     - **90% less**

For a 10-layer network:

.. code-block:: text

    Traditional:  400 transactions × 5 cycles = 2000 cycles
    Bit-packed:    40 transactions × 5 cycles =  200 cycles

    Speedup: 10× faster parameter loading

Bit Utilization
~~~~~~~~~~~~~~~~

Since the parameters form one gapless stream, only the end of the last word is unused. Example: 2x2 clusters with ``BRANCHES=2``, ``STRIDE_ENABLED=1``, ``BUFFER_WIDTH_IACT=17``, ``BUFFER_WIDTH_PSUM=19`` and ``BUFFER_WIDTH_WGHT=19`` need 17 words with 64-bit DMA and 33 words with 32-bit DMA.

Timing Analysis
~~~~~~~~~~~~~~~

Critical path considerations:

.. code-block:: text

    DMA Write Path:
    ┌──────────────────────────────────────────────┐
    │ DMA data input → Register                    │  Tcq ~ 0.5ns
    │ (No combinational logic)                     │
    └──────────────────────────────────────────────┘

    Read Path (from other modules):
    ┌──────────────────────────────────────────────┐
    │ Register output → Module input               │  Wire delay ~ 0.1ns
    │ (Direct connection)                          │
    └──────────────────────────────────────────────┘

The bit slicing is purely structural (no gates), so there's zero impact on timing.

Design Considerations
---------------------

Parameter Ordering
~~~~~~~~~~~~~~~~~~

The order of the parameters in regmap.yaml does not change the number of DMA words. Group related parameters together to keep the file readable.

Parameter Width Selection
~~~~~~~~~~~~~~~~~~~~~~~~~

Choose widths carefully based on actual range:

.. code-block:: yaml

    # Calculate minimum required bits

    # stride can be 1, 2, or 3 → need ceil(log2(4)) = 2 bits
    # BUT: Allow headroom for stride=4 → use 3 bits
    - {name: stride_x_reg, width: 3}

    # kernel_size ranges 1-9 → need ceil(log2(10)) = 4 bits
    - {name: kernel_size, width: 4}

    # Boolean flags always 1 bit
    - {name: max_pooling, width: 1}

Dynamic Width Calculation
~~~~~~~~~~~~~~~~~~~~~~~~~~

Some widths depend on hardware parameters:

.. code-block:: yaml

    # Width depends on CLUSTER_ROWS parameter
    - {name: needed_y_cls_reg, width: ceil(log2(int(CLUSTER_ROWS)+1))}

    # If CLUSTER_ROWS=4: width = ceil(log2(5)) = 3 bits
    # If CLUSTER_ROWS=8: width = ceil(log2(9)) = 4 bits

The generator evaluates these expressions at generation time.

Limitations and Trade-offs
---------------------------

Current Limitations
~~~~~~~~~~~~~~~~~~~

1. **Fixed transmission count**: Determined at generation time, not runtime

2. **Sequential packing**: Parameters are packed in YAML order

Design Trade-offs
~~~~~~~~~~~~~~~~~

.. list-table:: Design Decisions
   :header-rows: 1
   :widths: 30 35 35

   * - Decision
     - Benefit
     - Cost
   * - Parameters may span words
     - Fewest possible DMA words
     - Values in a word dump are harder to read
   * - Fixed packing order
     - Deterministic layout
     - Less packing optimization
Future Enhancements
-------------------

Potential improvements:

1. **Compression**: Huffman coding for frequently-zero parameters
2. **Delta encoding**: Only send changed parameters between layers
3. **Runtime configuration**: Reconfigurable packing based on layer types

See Also
--------

- :ref:`software_integration` - Software architecture overview
- :ref:`architecture` - Overall hardware architecture
- Generator source: ``src/open_eye/generator.py``
- Register list: ``test/cocotb_fpga/regmap.yaml``
- Pack/unpack code: ``src/open_eye/regmap_pack.py``
