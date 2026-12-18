# Vivado projects for the boards

`create_project.tcl` builds a block design with the Zynq UltraScale+ PS, an AXI DMA (simple mode,
64 bit) and the packaged OpenEye IP (`open_eye_mt`, see `fpga/ip/`):

```bash
vivado -mode batch -source fpga/vivado/create_project.tcl \
  -tclargs <te0865|zcu104|kv260> -ip_repo /path/to/ip_repo -dir /path/to/projects -build 1
```

Without `-dir` the project is created in the current directory. `-build 1` also runs synthesis,
implementation, the bitstream and the XSA, and fails on negative setup or hold slack. Further options
(`-ila`, `-firewall`, `-avoid_regions`, `-ps_if_regions`, `-ip KEY=VALUE`, ...) are described at the
top of the script.

| Board | Part | Notes |
|---|---|---|
| `te0865` | xczu19eg-ffvc1760-1-e | Trenz TE0865 module; PS configuration in `boards/te0865_ps.tcl` |
| `zcu104` | xczu7ev-ffvc1156-2-e | board preset |
| `kv260` | xck26-sfvc784-2LV-c | board preset with the KV260 carrier; ILA off by default |

Address map: OpenEye configuration registers at `0xA0000000`, AXI DMA at `0xA0010000`
(firewall control at `0xB0000000` with `-firewall 1`). The PL clock is `pl_clk0` at 100 MHz.

Use bitstreams with IP version 1.2 or later: earlier versions lose or repeat a DMA word when the
stream of the next layer follows directly, so nets with several layers fail on the board.

## Known board issues

- **TE0865 (xczu19eg), our module:** configuration readback shows stuck configuration cells in clock
  regions X1Y1 and X1Y2 (about SLICE X23-39, Y90-129); designs whose logic or routing lands there do
  not work. `-avoid_regions X1Y1,X1Y2 -ps_if_regions X1Y0,X2Y0 -ila 0` keeps the design out of these
  regions. Do not read PL addresses through the JTAG DAP while the PL may not answer: the DAP then
  stays locked until the module is really without power.
- **ZCU104, our board:** the first byte of the board serial number in the board EEPROM (24C08 behind
  the I2C mux) was overwritten with `0x00` on 2026-12-18 by an I2C read that sent a two-byte address
  to this one-byte-address EEPROM. The rest of the serial number and the board name are intact; the
  board works normally. Read such EEPROMs with current-address reads only.
