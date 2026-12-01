# Embedded Systems - Final Assignment: IMU gesture recognition

PYNQ-Z2 with an LSM6DSO32 IMU on PMOD JB. The static PL reads the IMU, filters the samples (FIR or IIR) and keeps the newest window in a BRAM. The PS streams the samples to the PC for training data. The PS also runs debug inference: the PC sends a window, the accelerator in the reconfigurable partition classifies it and the PS sends the result back.

The design uses the work of assignment 1 (BRAM sequence lock), lab 6 (IMU, FIR Compiler) and assignment 2 (DFX with a CNN and an SNN in one partition).

## Layout

| Folder | Content |
|---|---|
| `filters/` | Filter design (`design_filters.py`), the bit-exact fixed-point model (`filter_model.py`) and `take_loader.py` (loads the takes as raw, FIR or IIR for training) |
| `cnn/` | CNN training (`train_cnn.py`) and HLS IP (`imu_cnn.cpp`, testbench, `hls_config.cfg`) |
| `snn/` | SNN training (`snn_mlp.py`) and HLS IP (`imu_snn.cpp`, testbench, `hls_config.cfg`) |
| `results/` | Numbers and figures per configuration: `collect.py` gathers them, `plot_results.py` draws them |
| `pl/` | RTL, Vivado scripts, constraints, HLS IP for the partition, GHDL testbench (see `pl/README.md`) |
| `ps/` | Bare-metal C for the PS and a host test (see `ps/README.md`) |
| `app_component/` | Vitis application component. It uses the sources in `ps/` |
| `pc/` | `imu_tool.py`: board status, recording, filter check, debug inference. `imu_path.py`: 3D path view of recorded takes. `replay_test.py`: runs the test windows on the board and compares with Python |
| `docs/` | `imu_system.md`: system, BRAM layout, UART protocol, test results |
| `data/` | Recordings from `imu_tool.py`. Not in git |

## Where to start

- From clone to recordings: `build_guide.md`
- [Browser demo and five-class build on Windows](docs/imu_live.md)
- Five-class SNN training, tuning and test: [`snn/README.md`](snn/README.md)
- System, protocol and test results: `docs/imu_system.md`
- PL and DFX: `pl/README.md`. PS: `ps/README.md`. HLS models: `pl/ip/README.md`

## Status (29 Nov 2026)

- Both static designs (FIR and IIR) are built and tested on the board. The hardware filters are bit-exact with `filters/filter_model.py`. Streams of 60 s have no lost samples.
- The sensor gives 97.6 Hz (nominal 104 Hz). The window has 200 samples (about 2 s).
- Dataset: 80 takes, 4 classes (circle, square, stroke, triangle), 20 each. Split by take 14/3/3 per class with a fixed seed (42), the same for CNN and SNN.
- The partition holds the IMU models (`pl/ip/imu_cnn`, `pl/ip/imu_snn`). They replace the assignment 2 placeholders.
- The whole chain works for the FIR build: training, HLS, DFX on the board, board replay, figures. Results in `results/` (FIR, seed 42):

| | CNN (trained with augmentation) | SNN (trained with `--no-augment`) |
|---|---|---|
| Test accuracy, Python / board | 68.3% / 67.5% | 70.0% / 68.3% |
| Board = HLS C-sim | 120/120 | 120/120 |
| Board = Python | 118/120 (fixed-point rounding) | 116/120 (integer LIF rounding) |
| Inference on the board | 88 µs | 5137 µs |
| Partition use (LUT / DSP) | 7.4% / 50.6% | 17.9% / 5.0% |

- The SNN IP also counts spikes per layer. On the board they equal the C-sim exactly.
- DFX switch between the models: 42.5 ms.

## How to rebuild

Run from the repo root, with the Python environment active and `source /tools/2026.1/Vitis/settings64.sh`.

1. Train: `cd cnn && python train_cnn.py --filter fir --seed 42` and `cd snn && python snn_mlp.py --filter fir --seed 42 --no-augment`. Options: `--filter raw|fir|iir`, `--seed N`, `--no-augment`.
2. HLS, in `cnn/` and in `snn/`: `vitis-run --mode hls --csim`, `v++ -c --mode hls`, `vitis-run --mode hls --package` (all with `--config hls_config.cfg --work_dir build`), then copy `build/hls/impl/ip/*` to `pl/ip/imu_cnn/` or `pl/ip/imu_snn/`.
3. Vivado Tcl console: `set dfx_filter fir`, `set modules {rm_snn imu_snn rm_cnn imu_cnn}`, then `dfx_project.tcl`, `launch_runs impl_1 child_0_impl_1 -to_step write_bitstream`, `export_dfx.tcl`, `close_project`, then `pl/vivado/report_rp.tcl` (with `set dfx_filter fir`).
4. Vitis: Update XSA from `pl/vivado/dfx_static_fir.xsa`, build the platform, Clean + Build `app_component`, Run.
5. Board and figures: `cd pc && python replay_test.py --port /dev/ttyUSB1 --repeat 5`, then `python results/collect.py` and `python results/plot_results.py`.

**Watch out:**
- The SNN must be the **first** module in `set modules`. The partition's control address width comes from the first module. The SNN needs 7 address bits (its outputs are at 0x40-0x5F), the CNN only 6. With the CNN first, SNN reads above 0x3F wrap to 0x00. A proper fix in `dfx_project.tcl` is still open.
- The PS reads the register offsets from the packaged HLS headers, including shifts in the score array when Idle is included.
- In Vitis, click **Run** after every build, or the board keeps the old bitstreams.

## To do

- [x] Record training data (`imu_tool.py record`)
- [ ] Choose the filter cutoff from the data, run `design_filters.py` again and rebuild
- [ ] Move the partition to clock regions X1Y0..X1Y2 (`pl/constraints/dfx_pblock.xdc`) and rebuild
- [x] IMU CNN and SNN in HLS, export to `pl/ip/`, rebuild (`pl/ip/README.md`)
- [ ] Demonstrate the five-class live build with both models ([Windows guide](docs/imu_live.md))
- [x] Debug inference on the board (`pc/replay_test.py`)
- [ ] Train raw and IIR for both models, build the IIR design (6 configurations)
- [ ] Fix the partition address width in `dfx_project.tcl` (see "Watch out")
- [ ] CNN overfits (train 95%, validation 71%): head and training settings still open
- [ ] Measurements for the report: end-to-end latency, several seeds
- [ ] Report and video

## Paths

The repo has no absolute paths. Scripts and testbenches find files relative to their own location, so you can clone the repo to any folder. Exception: `app_component/src/app.yaml` holds the absolute path of the Vitis platform on the computer that built it last (see `build_guide.md`, step 5).
