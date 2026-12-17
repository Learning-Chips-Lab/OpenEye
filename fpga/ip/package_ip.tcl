# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
#
# Updates the IP-XACT description (component.xml, xgui) of the OpenEye IP after
# update_ip.py has copied the sources and written the parameters of the top:
#
#   python fpga/ip/update_ip.py IP_DIR
#   vivado -mode batch -source fpga/ip/package_ip.tcl -tclargs IP_DIR [VERSION]
#
# The file groups get all files of src/ and hdl/, ports and parameters are read
# from the HDL, the GUI shows every parameter of the top on pages, and the
# widths of the AXI streams follow DMA_BITWIDTH.

if {[llength $argv] < 1} {
    error "usage: vivado -mode batch -source package_ip.tcl -tclargs IP_DIR \[VERSION\]"
}
set ip_dir [file normalize [lindex $argv 0]]
set version [expr {[llength $argv] > 1 ? [lindex $argv 1] : ""}]
set top open_eye_mt_v1_0
set part xczu19eg-ffvc1760-1-e

# Temporary project with the sources of the IP, from which the core takes the changes
set tmp [file join [pwd] .package_ip_tmp]
file delete -force $tmp
create_project -force pkg $tmp -part $part
# Only the top and its AXI-Lite slave; the AXIS templates of hdl/ are not used
set top_files [list hdl/$top.v hdl/${top}_cfg_reg.v]
foreach f $top_files { add_files -norecurse $ip_dir/$f }
add_files -norecurse [glob $ip_dir/src/*.v]
add_files -norecurse [glob $ip_dir/src/*.vh]
set_property file_type {Verilog Header} [get_files -of_objects [get_filesets sources_1] *.vh]
set_property include_dirs [list $ip_dir/src] [get_filesets sources_1]
set_property top $top [get_filesets sources_1]
update_compile_order -fileset sources_1

ipx::open_ipxact_file $ip_dir/component.xml
set core [ipx::current_core]

# Files: the groups take the files of the project, stale ones are removed
foreach fg {xilinx_verilogsynthesis xilinx_verilogbehavioralsimulation} {
    set g [ipx::get_file_groups $fg -of_objects $core]
    foreach f [ipx::get_files -of_objects $g] {
        set n [get_property name $f]
        if {[string match src/* $n] || [string match hdl/* $n]} { ipx::remove_file $n $g }
    }
    foreach f [concat [lsort [glob -tails -directory $ip_dir src/*.v]] $top_files] {
        ipx::add_file $f $g
        set_property type verilogSource [ipx::get_files $f -of_objects $g]
    }
    foreach f [lsort [glob -tails -directory $ip_dir src/*.vh]] {
        ipx::add_file $f $g
        set_property type verilogSource [ipx::get_files $f -of_objects $g]
        set_property is_include true [ipx::get_files $f -of_objects $g]
    }
    set_property model_name $top $g
}

# Ports and parameters from the HDL
ipx::merge_project_changes hdl_parameters $core
ipx::merge_project_changes ports $core

# Parameters that are no longer in the HDL
foreach name {TRANSMISSIONS TRANS_BITWIDTH_IACT TRANS_BITWIDTH_WGHT IACT_ADDR_PER_PE PSUM_PER_PE} {
    if {[llength [ipx::get_user_parameters $name -of_objects $core]]} { ipx::remove_user_parameter $name $core }
    if {[llength [ipx::get_hdl_parameters $name -of_objects $core]]} { ipx::remove_hdl_parameter $name $core }
}
# A user parameter (GUI) for every new HDL parameter
foreach h [ipx::get_hdl_parameters -of_objects $core] {
    set name [get_property name $h]
    if {![llength [ipx::get_user_parameters $name -of_objects $core]]} {
        set u [ipx::add_user_parameter $name $core]
        set_property value_resolve_type user $u
        set_property display_name $name $u
        set_property value_format long $u
        set_property value [get_property value $h] $u
        ipgui::add_param -name $name -component $core
    }
}

# The stream widths follow DMA_BITWIDTH
foreach name {C_dma_i_TDATA_WIDTH C_dma_o_TDATA_WIDTH} {
    set p [ipx::get_user_parameters $name -of_objects $core]
    set_property value_tcl_expr {expr $DMA_BITWIDTH} $p
    set_property enablement_value false $p
}

# Allowed values
proc allow_list {core names values} {
    foreach name $names {
        set p [ipx::get_user_parameters $name -of_objects $core]
        set_property value_validation_type list $p
        set_property value_validation_list $values $p
    }
}
proc allow_range {core names min max} {
    foreach name $names {
        set p [ipx::get_user_parameters $name -of_objects $core]
        set_property value_validation_type range_long $p
        set_property value_validation_range_minimum $min $p
        set_property value_validation_range_maximum $max $p
    }
}
allow_list  $core {SPARSITY_EN USE_DSP STRIDE_ENABLED DEPTHWISE_ENABLED MAX_POOLING PSUM_ROTATION
                   TILING_ENABLED QUANTIZED_OUTPUT_ENABLED} {0 1}
allow_list  $core AVERAGE_POOLING 0               ;# reserved, not implemented
allow_list  $core CLUSTER_COLUMNS {1 2}           ;# more columns are not supported
allow_list  $core DMA_BITWIDTH {32 64}            ;# 128 bit does not work yet
allow_list  $core BRANCHES {1 2 4}                ;# power of two
allow_list  $core PARALLEL_MACS {1 2}
allow_range $core CLUSTER_ROWS 1 8
allow_range $core KERNEL_WIDTH 1 7
allow_range $core PAGU_LEVELS_IACT_READ 2 8
allow_range $core {PAGU_LEVELS_IACT_WRITE PAGU_LEVELS_PSUM} 1 8
allow_range $core PSUM_DELAY_STAGES 1 64

# GUI pages
set pages {
    "Array"    {CLUSTER_ROWS CLUSTER_COLUMNS NUM_GLB_IACT NUM_GLB_PSUM NUM_GLB_WGHT PARALLEL_MACS
                SPARSITY_EN USE_DSP PSUM_DELAY_STAGES}
    "Memories" {BUFFER_WIDTH_IACT BUFFER_WIDTH_PSUM BUFFER_WIDTH_WGHT IACT_RAM_CELLS TRANS_WORDS
                LIMIT_SIZE_IACT LIMIT_SIZE_WGHT LIMIT_SIZE_PSUM QUANT_AMOUNT DATA_PSUM_BITWIDTH}
    "Features" {STRIDE_ENABLED DEPTHWISE_ENABLED MAX_POOLING AVERAGE_POOLING PSUM_ROTATION
                TILING_ENABLED QUANTIZED_OUTPUT_ENABLED BRANCHES
                PAGU_LEVELS_IACT_READ PAGU_LEVELS_IACT_WRITE PAGU_LEVELS_PSUM}
    "Register widths" {CYCLE_WIDTH CHANNEL_CYCLE_WIDTH SIZE_X_WIDTH SIZE_Y_WIDTH FC_SIZE_WIDTH
                KERNEL_WIDTH STRIDE_WIDTH PE_POS_WIDTH COMPUTE_CYCLE_WIDTH WGHT_CYCLE_WIDTH
                TRANS_IACT_WIDTH TRANS_WGHT_WIDTH TRANS_PSUM_WIDTH}
    "AXI"      {DMA_BITWIDTH C_dma_i_TDATA_WIDTH C_dma_o_TDATA_WIDTH C_dma_o_START_COUNT
                C_cfg_reg_DATA_WIDTH C_cfg_reg_ADDR_WIDTH}
}
foreach {page names} $pages {
    set old [ipgui::get_pagespec -quiet -name $page -component $core]
    if {$old ne ""} { ipgui::remove_page -component $core $old }
}
set placed {}
foreach {page names} $pages {
    set ps [ipgui::add_page -name $page -component $core -display_name $page]
    set i 0
    foreach name $names {
        if {![llength [ipx::get_user_parameters $name -of_objects $core]]} {
            error "GUI page $page: no parameter $name"
        }
        set g [ipgui::get_guiparamspec -quiet -name $name -component $core]
        if {$g eq ""} { set g [ipgui::add_param -name $name -component $core] }
        ipgui::move_param -component $core -order $i $g -parent $ps
        lappend placed $name
        incr i
    }
}
# The old page is empty now
set old [ipgui::get_pagespec -quiet -name "Page 0" -component $core]
if {$old ne ""} { ipgui::remove_page -component $core $old }
foreach p [ipx::get_user_parameters -of_objects $core] {
    set name [get_property name $p]
    if {$name ne "Component_Name" && [lsearch $placed $name] < 0 &&
        [llength [ipx::get_hdl_parameters $name -of_objects $core]]} {
        error "Parameter $name is on no GUI page: add it to package_ip.tcl"
    }
}

if {$version ne ""} { set_property version $version $core }
set_property core_revision [expr {[get_property core_revision $core] + 1}] $core
ipx::create_xgui_files $core
# xgui files of other versions are no longer referenced
set xgui [get_property name [ipx::get_files -of_objects [ipx::get_file_groups xilinx_xpgui -of_objects $core]]]
foreach f [glob -nocomplain -tails -directory $ip_dir xgui/*.tcl] {
    if {[lsearch $xgui $f] < 0} { file delete [file join $ip_dir $f] }
}
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
puts "OPENEYE_IP: [get_property vlnv $core], [llength [ipx::get_user_parameters -of_objects $core]] user parameters,\
 [llength [ipx::get_ports -of_objects $core]] ports"

close_project
file delete -force $tmp
