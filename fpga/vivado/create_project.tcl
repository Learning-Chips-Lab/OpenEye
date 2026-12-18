# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
#
# Create a Vivado project with the OpenEye IP for one board, and optionally build it.
#
#   vivado -mode batch -source create_project.tcl -tclargs <board> [options]
#
# Boards:
#   te0865   Trenz TE0865 (xczu19eg), PS configuration from boards/te0865_ps.tcl
#   zcu104   AMD ZCU104 (xczu7ev), PS from the board preset
#   kv260    AMD Kria KV260 (K26 SOM), PS from the board preset
#
# Options:
#   -ip_repo <dir>   directory that contains the packaged OpenEye IP (default: $OPENEYE_IP_REPO)
#   -dir <dir>       parent directory of the project (default: current directory)
#   -name <name>     project name (default: openeye_<board>)
#   -ila 0|1         add the debug cores (default: 1, except kv260: 0, too few BRAMs)
#   -firewall 0|1    put an AXI Firewall (MI side) between HPM0 and the register interconnect
#                    (default: 0). If the DMA or OpenEye does not answer a register access,
#                    the firewall ends it with an error after a timeout, so neither the CPU
#                    nor the JTAG debug port hangs. Its own registers are reached over HPM1 at
#                    0xB000_0000 (status, unblock). It cannot help if the PL is not configured
#                    or has no clock.
#   -avoid_regions <list>
#                    clock regions to keep free, comma separated, e.g. X1Y1,X1Y2 (default:
#                    none). Nothing is placed there and the routing of the PL stays outside
#                    (pblock with CONTAIN_ROUTING); after routing the script checks that no
#                    net uses a wire in these regions. For a device with faulty configuration
#                    memory (te0865 board 251633009047A: X1Y1 and X1Y2, found by readback 2026-12-18).
#                    HPM1 is left out then: its PL pins are in X1Y1/X1Y2 of the xczu19eg, and only
#                    the firewall uses it (so not together with -firewall 1). pl_clk0, pl_resetn0
#                    and their BUFG_PS sit at the PS and are only reported.
#   -ps_if_regions <list>
#                    with -avoid_regions: clock regions for the logic at the PS ports (register
#                    interconnect, SmartConnect, DMA, reset), e.g. X1Y0,X2Y0 on the xczu19eg,
#                    where HPM0 and HP0 enter the PL. Without it the router may take the PS nets
#                    through an avoided region, because nets to the PS are not contained.
#   -avoid_margin <rows>
#                    with -avoid_regions: slice rows (BRAM/DSP scaled) next to an avoided region
#                    above or below that stay out of the pblocks too (default: 0). On the te0865,
#                    10 rows made the nets at HPM0 unroutable, which enters the PL at the top of X1Y0.
#   -build 0|1       run synthesis, implementation, bitstream and XSA (default: 0)
#   -jobs <n>        parallel jobs for the runs (default: 16)
#   -ip KEY=VALUE    set a parameter of the OpenEye IP; may be repeated
#   -force           overwrite an existing project directory
#
# The block design and its cells have the same names as in mt_open_eye_zu19eg, so the
# bare-metal application in fpga/sw finds the same xparameters. Address map:
#   0xA000_0000  OpenEye configuration registers
#   0xA001_0000  AXI DMA (simple mode, 64-bit streams, reads and writes DDR via HP0)
# Clock: pl_clk0 at 100 MHz for the whole PL.

set script_dir [file dirname [file normalize [info script]]]

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
proc usage {msg} {
    puts "ERROR: $msg"
    puts "usage: vivado -mode batch -source create_project.tcl -tclargs <te0865|zcu104|kv260> \[-ip_repo dir\] \[-dir dir\] \[-name name\] \[-ila 0|1\] \[-firewall 0|1\] \[-avoid_regions X1Y1,...\] \[-ps_if_regions X1Y0,...\] \[-avoid_margin rows\] \[-build 0|1\] \[-jobs n\] \[-ip KEY=VALUE\]... \[-force\]"
    exit 1
}

if {[llength $argv] < 1} { usage "no board given" }
set board [lindex $argv 0]
set opt(ip_repo) [expr {[info exists ::env(OPENEYE_IP_REPO)] ? $::env(OPENEYE_IP_REPO) : ""}]
set opt(dir)     [pwd]
set opt(name)    "openeye_$board"
set opt(ila)     [expr {$board eq "kv260" ? 0 : 1}]
set opt(firewall) 0
set opt(avoid_regions) ""
set opt(ps_if_regions) ""
set opt(avoid_margin) 0
set opt(build)   0
set opt(jobs)    16
set opt(force)   0
set ip_params    {}

set rest [lrange $argv 1 end]
while {[llength $rest] > 0} {
    set key [lindex $rest 0]
    switch -- $key {
        -force { set opt(force) 1; set rest [lrange $rest 1 end]; continue }
        -ip_repo - -dir - -name - -ila - -firewall - -avoid_regions - -ps_if_regions - -avoid_margin - -build - -jobs {
            if {[llength $rest] < 2} { usage "$key needs a value" }
            set opt([string range $key 1 end]) [lindex $rest 1]
        }
        -ip {
            if {[llength $rest] < 2 || ![regexp {^([A-Za-z0-9_]+)=(.*)$} [lindex $rest 1] -> k v]} {
                usage "-ip needs KEY=VALUE"
            }
            lappend ip_params CONFIG.$k $v
        }
        default { usage "unknown option $key" }
    }
    set rest [lrange $rest 2 end]
}

if {$opt(ip_repo) eq "" || ![file isdirectory $opt(ip_repo)]} {
    usage "IP repository not found, give -ip_repo or set OPENEYE_IP_REPO"
}
set opt(ip_repo) [file normalize $opt(ip_repo)]
set avoid [split [string map {" " ""} $opt(avoid_regions)] ,]
set avoid [lsearch -all -inline -not -exact $avoid ""]
foreach cr $avoid {
    if {![regexp {^X\d+Y\d+$} $cr]} { usage "-avoid_regions: $cr is no clock region (XnYm)" }
}
set psif [lsearch -all -inline -not -exact [split [string map {" " ""} $opt(ps_if_regions)] ,] ""]
if {[llength $psif] && ![llength $avoid]} { usage "-ps_if_regions needs -avoid_regions" }
foreach cr $psif {
    if {[lsearch -exact $avoid $cr] >= 0} { usage "-ps_if_regions: $cr is avoided" }
}
# HPM1 carries only the registers of the firewall; without the firewall the register
# interconnect gets it as a second, unused master port (as in mt_open_eye_zu19eg).
set hpm1 [expr {[llength $avoid] == 0}]
if {$opt(firewall) && !$hpm1} { usage "-firewall 1 needs HPM1, which -avoid_regions leaves out" }

# ---------------------------------------------------------------------------
# Boards
# ---------------------------------------------------------------------------
switch -- $board {
    te0865 {
        set part        xczu19eg-ffvc1760-1-e
        set board_part  ""
        set board_conn  ""
        set ps_tcl      [file join $script_dir boards te0865_ps.tcl]
    }
    zcu104 {
        set part        xczu7ev-ffvc1156-2-e
        set board_part  xilinx.com:zcu104:part0:1.1
        set board_conn  ""
        set ps_tcl      ""
    }
    kv260 {
        set part        xck26-sfvc784-2LV-c
        set board_part  xilinx.com:kv260_som:part0:1.4
        set board_conn  {som240_1_connector xilinx.com:kv260_carrier:som240_1_connector:1.3}
        set ps_tcl      ""
    }
    default { usage "unknown board $board" }
}

# Settings of the PS that the PL side needs, on every board: two master ports for the
# registers, HP0 for the DMA, all 128 bit wide, and the 100 MHz PL clock.
set ps_pl_side [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 [expr {$hpm1 ? 1 : 0}] \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
]
if {$hpm1} { lappend ps_pl_side CONFIG.PSU__MAXIGP1__DATA_WIDTH {128} }

# Configuration of the OpenEye IP that mt_open_eye_zu19eg uses (1x1 cluster, dense,
# one MAC per PE); everything else keeps the defaults of the IP. -ip overrides it.
set ip_default [list \
    CONFIG.CLUSTER_COLUMNS {1} \
    CONFIG.CLUSTER_ROWS {1} \
    CONFIG.NUM_GLB_IACT {1} \
    CONFIG.NUM_GLB_PSUM {4} \
    CONFIG.NUM_GLB_WGHT {3} \
    CONFIG.PARALLEL_MACS {1} \
    CONFIG.PSUM_ROTATION {0} \
    CONFIG.QUANT_AMOUNT {1024} \
    CONFIG.SPARSITY_EN {0} \
]

# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------
set proj_dir [file normalize [file join $opt(dir) $opt(name)]]
if {[file exists $proj_dir]} {
    if {!$opt(force)} { usage "$proj_dir exists, give -force to overwrite it" }
    file delete -force $proj_dir
}

puts "INFO: board $board, part $part, project $proj_dir, ILA $opt(ila), firewall $opt(firewall), avoid_regions \"$opt(avoid_regions)\""
create_project $opt(name) $proj_dir -part $part
if {$board_part ne ""} {
    set_property board_part $board_part [current_project]
    if {$board_conn ne ""} { set_property board_connections $board_conn [current_project] }
}
set_property target_language Verilog [current_project]
set_property ip_repo_paths $opt(ip_repo) [current_project]
update_ip_catalog -rebuild

set design_name open_eye_bd
create_bd_design $design_name

# ---------------------------------------------------------------------------
# Processing system
# ---------------------------------------------------------------------------
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
if {$ps_tcl ne ""} {
    # Full PS configuration of the board (DDR, MIO, clocks), with the PL side included.
    source $ps_tcl
} else {
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
        -config {apply_board_preset "1"} $ps
}
# The PS must be configured completely before anything is connected to it: switching a
# port off and on again later does not restore its nets.
set_property -dict $ps_pl_side $ps

foreach {k v} $ps_pl_side {
    if {[get_property $k $ps] ne $v} {
        puts "ERROR: PS setting $k is [get_property $k $ps], expected $v"
        exit 1
    }
}

# ---------------------------------------------------------------------------
# PL side
# ---------------------------------------------------------------------------
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_ps8_0_100M]

set periph [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect ps8_0_axi_periph]
set_property -dict [list CONFIG.NUM_MI {2} CONFIG.NUM_SI [expr {$opt(firewall) || !$hpm1 ? 1 : 2}]] $periph

set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma axi_dma_0]
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_m_axi_mm2s_data_width {64} \
    CONFIG.c_m_axi_s2mm_data_width {64} \
    CONFIG.c_m_axis_mm2s_tdata_width {64} \
    CONFIG.c_mm2s_burst_size {8} \
    CONFIG.c_s2mm_burst_size {8} \
    CONFIG.c_s_axis_s2mm_tdata_width {64} \
    CONFIG.c_sg_length_width {20} \
] $dma

set smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc]
set_property CONFIG.NUM_SI {2} $smc

set oe [create_bd_cell -type ip -vlnv user.org:user:open_eye_mt open_eye_mt_0]
set_property -dict [concat $ip_default $ip_params] $oe

# Streams and memory-mapped ports
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins open_eye_mt_0/dma_i]
connect_bd_intf_net [get_bd_intf_pins open_eye_mt_0/dma_o] [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins axi_smc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] [get_bd_intf_pins axi_smc/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]
if {$opt(firewall)} {
    set fw [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_firewall axi_firewall_0]
    set_property CONFIG.FIREWALL_MODE {MI_SIDE} $fw
    set fw_smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc_fw_ctl]
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $fw_smc
    connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] [get_bd_intf_pins axi_firewall_0/S_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_firewall_0/M_AXI] [get_bd_intf_pins ps8_0_axi_periph/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM1_FPD] [get_bd_intf_pins axi_smc_fw_ctl/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins axi_smc_fw_ctl/M00_AXI] [get_bd_intf_pins axi_firewall_0/S_AXI_CTL]
} else {
    connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] [get_bd_intf_pins ps8_0_axi_periph/S00_AXI]
    if {$hpm1} {
        connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM1_FPD] [get_bd_intf_pins ps8_0_axi_periph/S01_AXI]
    }
}
connect_bd_intf_net [get_bd_intf_pins ps8_0_axi_periph/M00_AXI] [get_bd_intf_pins axi_dma_0/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins ps8_0_axi_periph/M01_AXI] [get_bd_intf_pins open_eye_mt_0/cfg_reg]

# One clock and one reset for the whole PL
set clk_pins {
    open_eye_mt_0/clk open_eye_mt_0/cfg_reg_aclk open_eye_mt_0/dma_i_aclk open_eye_mt_0/dma_o_aclk
    axi_dma_0/s_axi_lite_aclk axi_dma_0/m_axi_mm2s_aclk axi_dma_0/m_axi_s2mm_aclk
    axi_smc/aclk rst_ps8_0_100M/slowest_sync_clk
    ps8_0_axi_periph/ACLK ps8_0_axi_periph/S00_ACLK
    ps8_0_axi_periph/M00_ACLK ps8_0_axi_periph/M01_ACLK
    zynq_ultra_ps_e_0/maxihpm0_fpd_aclk
    zynq_ultra_ps_e_0/saxihp0_fpd_aclk
}
set rst_pins {
    open_eye_mt_0/rstn open_eye_mt_0/cfg_reg_aresetn open_eye_mt_0/dma_i_aresetn open_eye_mt_0/dma_o_aresetn
    axi_dma_0/axi_resetn axi_smc/aresetn
    ps8_0_axi_periph/ARESETN ps8_0_axi_periph/S00_ARESETN
    ps8_0_axi_periph/M00_ARESETN ps8_0_axi_periph/M01_ARESETN
}
if {$hpm1} { lappend clk_pins zynq_ultra_ps_e_0/maxihpm1_fpd_aclk }
if {$opt(firewall)} {
    lappend clk_pins axi_firewall_0/aclk axi_smc_fw_ctl/aclk
    lappend rst_pins axi_firewall_0/aresetn axi_smc_fw_ctl/aresetn
} elseif {$hpm1} {
    lappend clk_pins ps8_0_axi_periph/S01_ACLK
    lappend rst_pins ps8_0_axi_periph/S01_ARESETN
}

# ---------------------------------------------------------------------------
# Debug cores (same as in mt_open_eye_zu19eg)
# ---------------------------------------------------------------------------
if {$opt(ila)} {
    # FSM states and cycle counter of the core
    set ila [create_bd_cell -type ip -vlnv xilinx.com:ip:ila ila_0]
    set_property -dict [list \
        CONFIG.C_DATA_DEPTH {32768} \
        CONFIG.C_ENABLE_ILA_AXI_MON {false} \
        CONFIG.C_MONITOR_TYPE {Native} \
        CONFIG.C_NUM_OF_PROBES {3} \
        CONFIG.C_PROBE0_WIDTH {32} \
        CONFIG.C_PROBE1_WIDTH {4} \
        CONFIG.C_PROBE2_WIDTH {4} \
    ] $ila
    connect_bd_net [get_bd_pins open_eye_mt_0/debug_fsm_cycle_o] [get_bd_pins ila_0/probe0]
    connect_bd_net [get_bd_pins open_eye_mt_0/debug_fsm_current_state] [get_bd_pins ila_0/probe1]
    connect_bd_net [get_bd_pins open_eye_mt_0/debug_fsm_psum_state] [get_bd_pins ila_0/probe2]
    lappend clk_pins ila_0/clk

    # Both streams, the DMA read port and HP0
    set sila [create_bd_cell -type ip -vlnv xilinx.com:ip:system_ila system_ila_0]
    set sila_cfg [list \
        CONFIG.C_DATA_DEPTH {2048} \
        CONFIG.C_MON_TYPE {INTERFACE} \
        CONFIG.C_NUM_MONITOR_SLOTS {4} \
        CONFIG.C_SLOT_0_INTF_TYPE {xilinx.com:interface:axis_rtl:1.0} \
        CONFIG.C_SLOT_1_INTF_TYPE {xilinx.com:interface:axis_rtl:1.0} \
        CONFIG.C_SLOT_2_INTF_TYPE {xilinx.com:interface:aximm_rtl:1.0} \
        CONFIG.C_SLOT_3_INTF_TYPE {xilinx.com:interface:aximm_rtl:1.0} \
    ]
    foreach s {2 3} {
        foreach {ch trig} {AR 1 AW 0 B 0 R 1 W 0} {
            lappend sila_cfg CONFIG.C_SLOT_${s}_AXI_${ch}_SEL_DATA {1} CONFIG.C_SLOT_${s}_AXI_${ch}_SEL_TRIG $trig
        }
        lappend sila_cfg CONFIG.C_SLOT_${s}_APC_EN {0}
    }
    set_property -dict $sila_cfg $sila
    connect_bd_intf_net [get_bd_intf_pins system_ila_0/SLOT_0_AXIS] [get_bd_intf_pins open_eye_mt_0/dma_o]
    connect_bd_intf_net [get_bd_intf_pins system_ila_0/SLOT_1_AXIS] [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S]
    connect_bd_intf_net [get_bd_intf_pins system_ila_0/SLOT_2_AXI] [get_bd_intf_pins axi_dma_0/M_AXI_MM2S]
    connect_bd_intf_net [get_bd_intf_pins system_ila_0/SLOT_3_AXI] [get_bd_intf_pins axi_smc/M00_AXI]
    lappend clk_pins system_ila_0/clk
    lappend rst_pins system_ila_0/resetn
}

# Debug marking of the monitored read path, as set by the ILA automation
if {$opt(ila)} {
    foreach pin {axi_dma_0/M_AXI_MM2S axi_smc/M00_AXI} {
        set_property HDL_ATTRIBUTE.DEBUG {true} [get_bd_intf_nets -of_objects [get_bd_intf_pins $pin]]
    }
}

connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] {*}[lmap p $clk_pins {get_bd_pins $p}]
connect_bd_net [get_bd_pins rst_ps8_0_100M/peripheral_aresetn] {*}[lmap p $rst_pins {get_bd_pins $p}]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins rst_ps8_0_100M/ext_reset_in]

# ---------------------------------------------------------------------------
# Address map
# ---------------------------------------------------------------------------
assign_bd_address -offset 0xA0000000 -range 0x00010000 \
    -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
    [get_bd_addr_segs open_eye_mt_0/cfg_reg/cfg_reg_reg] -force
assign_bd_address -offset 0xA0010000 -range 0x00010000 \
    -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
    [get_bd_addr_segs axi_dma_0/S_AXI_LITE/Reg] -force
if {$opt(firewall)} {
    assign_bd_address -offset 0xB0000000 -range 0x00010000 \
        -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
        [get_bd_addr_segs axi_firewall_0/S_AXI_CTL/*] -force
}
foreach sp {Data_MM2S Data_S2MM} {
    assign_bd_address -offset 0x00000000 -range 0x80000000 \
        -target_address_space [get_bd_addr_spaces axi_dma_0/$sp] \
        [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW] -force
}

validate_bd_design
save_bd_design

set bd_file [get_files $design_name.bd]
generate_target all $bd_file
set wrapper [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper
set_property top ${design_name}_wrapper [current_fileset]
update_compile_order -fileset sources_1

if {[llength $avoid]} {
    # Tcl constraint file, read in the implementation only: it needs the device to list the
    # clock regions that stay usable.
    set ctcl [file join $proj_dir avoid_regions.tcl]
    set f [open $ctcl w]
    puts $f "# Keep the PL out of the clock regions $avoid (create_project.tcl -avoid_regions)"
    puts $f "set avoid {$avoid}"
    puts $f "set psif {$psif}"
    puts $f "set margin $opt(avoid_margin)"
    puts $f {# Rows next to an avoided region above or below stay free, so that the router has no reason
# to cross the border (CONTAIN_ROUTING alone let a few nets use the first rows behind it).
proc avoid_margin {pb avoid margin} {
    if {$margin <= 0} return
    foreach cr [get_property GRID_RANGES $pb] {
        regexp {CLOCKREGION_X(\d+)Y(\d+)} $cr -> x y
        foreach {dir dy} {top 1 bottom -1} {
            if {[lsearch -exact $avoid X${x}Y[expr {$y + $dy}]] < 0} continue
            foreach {type div} {SLICE 1 RAMB18 2.5 RAMB36 5 DSP48E2 2.5} {
                set rows [expr {max(1, int(ceil($margin / $div)))}]
                set sites [get_sites -quiet -of_objects [get_clock_regions X${x}Y$y] -filter "NAME =~ ${type}_X*"]
                if {![llength $sites]} continue
                set x0 1000000; set x1 -1; set y0 1000000; set y1 -1
                foreach st $sites {
                    regexp {X(\d+)Y(\d+)$} [get_property NAME $st] -> sx sy
                    if {$sx < $x0} { set x0 $sx }; if {$sx > $x1} { set x1 $sx }
                    if {$sy < $y0} { set y0 $sy }; if {$sy > $y1} { set y1 $sy }
                }
                if {$dir eq "top"} { set r0 [expr {$y1 - $rows + 1}]; set r1 $y1 } else { set r0 $y0; set r1 [expr {$y0 + $rows - 1}] }
                resize_pblock $pb -remove ${type}_X${x0}Y${r0}:${type}_X${x1}Y${r1}
            }
        }
    }
}
set ok {}
foreach cr [get_clock_regions] { if {[lsearch -exact $avoid [get_property NAME $cr]] < 0} { lappend ok CLOCKREGION_[get_property NAME $cr]:CLOCKREGION_[get_property NAME $cr] } }
create_pblock pb_avoid
add_cells_to_pblock [get_pblocks pb_avoid] [get_cells -filter {NAME !~ *zynq_ultra_ps_e_0} open_eye_bd_i/*]
resize_pblock [get_pblocks pb_avoid] -add $ok
set_property CONTAIN_ROUTING true [get_pblocks pb_avoid]
set_property IS_SOFT false [get_pblocks pb_avoid]
set_property PROHIBIT true [get_sites -of_objects [get_clock_regions $avoid] -filter {SITE_TYPE =~ SLICE* || SITE_TYPE =~ RAMB* || SITE_TYPE =~ DSP* || SITE_TYPE =~ URAM*}]
if {[llength $psif]} {
    create_pblock pb_ps_if
    add_cells_to_pblock [get_pblocks pb_ps_if] [get_cells -quiet {open_eye_bd_i/ps8_0_axi_periph open_eye_bd_i/axi_smc open_eye_bd_i/axi_dma_0 open_eye_bd_i/rst_ps8_0_100M}]
    resize_pblock [get_pblocks pb_ps_if] -add [lmap cr $psif {string cat CLOCKREGION_$cr:CLOCKREGION_$cr}]
    set_property PARENT pb_avoid [get_pblocks pb_ps_if]
    set_property CONTAIN_ROUTING true [get_pblocks pb_ps_if]
    avoid_margin [get_pblocks pb_ps_if] $avoid $margin
}
avoid_margin [get_pblocks pb_avoid] $avoid $margin}
    close $f
    add_files -fileset constrs_1 -norecurse $ctcl
    set_property USED_IN_SYNTHESIS false [get_files $ctcl]
}

puts "INFO: project created: $proj_dir/$opt(name).xpr"

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
if {$opt(build)} {
    launch_runs synth_1 -jobs $opt(jobs)
    wait_on_run synth_1
    if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
        puts "ERROR: synthesis failed"; exit 1
    }
    launch_runs impl_1 -to_step write_bitstream -jobs $opt(jobs)
    wait_on_run impl_1
    if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
        puts "ERROR: implementation failed"; exit 1
    }
    open_run impl_1
    set wns [get_property SLACK [get_timing_paths -setup]]
    set whs [get_property SLACK [get_timing_paths -hold]]
    puts "INFO: timing WNS $wns ns, WHS $whs ns"
    report_utilization -file $proj_dir/utilization.rpt
    if {[llength $avoid]} {
        set tiles [get_tiles -of_objects [get_clock_regions $avoid]]
        set cells [get_cells -quiet -of_objects [get_sites -quiet -of_objects [get_clock_regions $avoid]]]
        foreach c [filter -quiet $cells {REF_NAME == BUFG_PS}] { puts "INFO:   PS clock buffer (fixed at the PS, not checked) $c [get_property LOC $c]" }
        set cells [filter -quiet $cells {REF_NAME != BUFG_PS}]
        # Only routing switches (PIPs) inside the regions use their configuration bits; nets that
        # merely pass through on a long wire do not count.
        set tset [dict create]
        foreach t $tiles { dict set tset $t 1 }
        set touch [filter -quiet [get_nets -quiet -of_objects [get_nodes -quiet -of_objects $tiles]] {TYPE != POWER && TYPE != GROUND}]
        set ps_nets [filter -quiet $touch {TYPE == GLOBAL_CLOCK || NAME =~ */pl_clk_unbuffered* || NAME =~ */pl_resetn0*}]
        set nets {}
        set pips 0
        foreach n [filter -quiet $touch {TYPE != GLOBAL_CLOCK && NAME !~ */pl_clk_unbuffered* && NAME !~ */pl_resetn0*}] {
            # a PIP is named <tile>/<tile type>.<from>-><to>
            set used {}
            foreach p [get_pips -quiet -of_objects $n] {
                set t [lindex [split $p /] 0]
                if {[dict exists $tset $t]} { lappend used $t }
            }
            if {[llength $used]} {
                lappend nets $n
                incr pips [llength $used]
                puts "INFO:   net $n uses [llength $used] PIPs in [lsort -unique $used]"
            }
        }
        puts "INFO: avoid_regions: [llength $tiles] tiles, [llength $cells] cells, [llength $touch] nets touch $avoid, [llength $nets] use $pips PIPs there"
        foreach n $ps_nets { puts "INFO:   clock or reset net of the PS (not checked) $n" }
        if {[llength $cells] || [llength $nets]} { set avoid_failed 1 }
    }
    set xsa $proj_dir/${design_name}_wrapper.xsa
    write_hw_platform -fixed -include_bit -force $xsa
    puts "INFO: bitstream [get_property DIRECTORY [get_runs impl_1]]/${design_name}_wrapper.bit"
    puts "INFO: XSA $xsa"
    if {$wns < 0 || $whs < 0} { puts "ERROR: timing not met"; exit 1 }
    if {[info exists avoid_failed]} { puts "ERROR: the design uses the regions $avoid"; exit 1 }
}
