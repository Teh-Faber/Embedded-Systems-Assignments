# ip

This directory contains historical HLS packages. The default CNN and Event-SNN build uses the fresh IP repositories in [build guide step 3](../../build_guide.md#3-build-and-verify-both-hls-ips). For custom modules, `../vivado/dfx_project.tcl` accepts `modules` and `dfx_ip_repos`.

## Temporary placeholders

| Folder | Top function | Origin |
|---|---|---|
| `ds_cnn/` | `ds_cnn` | Image CNN of assignment 2 |
| `snn_mlp/` | `snn_mlp` | Image SNN of assignment 2 |

These two IPs are temporary. They stay until the IMU models are exported, so that the DFX build gives partial bitstreams and the debug inference has a module to run. Their outputs for an IMU window have no meaning. Their HLS sources are no longer in the repo; they are in the git history (assignment 2). Delete both folders when the IMU models are in place.

## IMU models

The IMU CNN and Event-SNN share one partition with the same boundary. Their FIR250 input is an int16[250][6] window with channels a_x a_y a_z g_x g_y g_z, oldest sample first. CNN returns five scores, and Event-SNN returns five output spike counts plus four activity counters.

## Generate an IP

For the main model pair, use the commands and work directories in the build guide. For a custom component, run from its source directory in a shell with the Vitis settings script (`settings64.bat` or `settings64.sh`).

```
vitis-run --mode hls --csim    --config hls_config.cfg --work_dir build
v++ -c    --mode hls           --config hls_config.cfg --work_dir build
vitis-run --mode hls --package --config hls_config.cfg --work_dir build
```

1. C simulation with the testbench.
2. C synthesis. Check timing and utilization in `build/reports/`.
3. Packaging as a Vivado IP. The result is in `build/hls/impl/ip/`.

Point `dfx_ip_repos` at the package directories containing `component.xml` for a custom build. In the Vitis GUI the same three steps are **C Simulation**, **C Synthesis** and **Package**.

## What the IP must look like

Both modules share one partition, so they need the same ports:

- one `s_axilite` bundle with all arguments and `port=return`
- one `m_axi` port for the input window, read-only (`const` pointer), 16-bit elements
- no other ports
- timing met at 10 ns. The static design clocks the partition at 100 MHz

Use the SNN first in `set modules {rm_snn <SNN top> rm_cnn <CNN top>}` for the wider control interface. The PS takes register addresses from the generated drivers in the exported Vitis platform (see `ps/README.md`).

Next step: `pl/README.md`.
