# Writes the timing summary and the partition (pblock_rp) utilization of both
# implementation runs to results/vivado_<filter>/, so they survive the next
# rebuild (dfx_project.tcl deletes the project folder).
#
# Vivado Tcl Console, after export_dfx.tcl (the project may be open or closed):
#   set dfx_filter fir
#   source <repo>/pl/vivado/report_rp.tcl
#
# Output, one pair per module (cnn, snn):
#   results/vivado_<filter>/util_rp_<module>.rpt
#   results/vivado_<filter>/timing_<module>.rpt
# results/collect.py reads these files.

if {![info exists dfx_filter]} {
    error "set dfx_filter fir (or iir) before sourcing report_rp.tcl"
}

set repo [file normalize [file join [file dirname [info script]] .. ..]]
set proj [file join $repo pl vivado dfx_$dfx_filter dfx_$dfx_filter.xpr]
set out  [file join $repo results vivado_$dfx_filter]
file mkdir $out

# Open the project unless it is already open
if {[llength [get_projects -quiet]] == 0} {
    open_project $proj
}

foreach run {impl_1 child_0_impl_1} {
    open_run $run -name $run

    # Which module this run holds (the RP cell instantiates rm_cnn_inst_0 or rm_snn_inst_0)
    set module $run
    foreach m {cnn snn} {
        if {[llength [get_cells -quiet -hierarchical -filter "REF_NAME =~ rm_${m}_inst*"]] > 0} {
            set module $m
        }
    }

    report_utilization -pblocks [get_pblocks pblock_rp] -file [file join $out util_rp_${module}.rpt]
    report_timing_summary -file [file join $out timing_${module}.rpt]
    puts "DFX: $run ($module) reports written"
    close_design
}

puts "DFX: reports written to $out"
