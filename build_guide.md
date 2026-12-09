# Build guide for the PYNQ-Z2

Use Vivado and Vitis 2026.1, a PYNQ-Z2, and an LSM6DSO32 on PMOD JB. Run terminal commands from the repository root unless a step gives another folder.

The main build pairs the CNN with the tuned Event-SNN for IIR, 250 samples and five classes including Idle. IIR was chosen over FIR and raw from `filters/analyze_filters.py` and the board results: the same noise removal as FIR at 58 ms delay instead of 151 ms. Both models were trained with the grouped `final.csv` in `data_final.zip`. `cnn/trained_model` is the IIR CNN, seed 3, with the dense head. `snn/event_model` is the IIR Event-SNN package, seed 45, with encoder threshold factor 0.15. The FIR models are kept in `cnn/trained_model_fir` and `snn/event_model_fir`. Generate both HLS IPs from the current sources before creating the Vivado project. The tracked packages in `pl/ip/` are older build artifacts.

The [FIR250 baseline branch](https://github.com/Teh-Faber/Embedded-Systems-Assignments/tree/experiment/snn-baseline-fir250) preserves the baseline SNN and its benchmark.

## 0. One-time setup

- **Vivado licence.** In Vivado License Manager, open **Load License → Copy License** and select your Enterprise `.lic` file. In Vivado's Tcl Console, run `get_vivado_tier`. Expect `ENTERPRISE`. [AMD licensing guide](https://docs.amd.com/r/2026.1-English/ug973-vivado-release-notes-install-license/Install-Certificate-Based-Node-Locked-License-Key-File)
- **Board files.** Install the PYNQ-Z2 board files from the Vivado Store if the board does not appear in Vivado.
- **Sensor.** With the board powered off, connect the LSM6DSO32 to the PMOD JB top row as in lab 6. Use JB1 for CS, JB2 for SDO, JB3 for SDA, JB4 for SCL, plus 3.3 V and GND. [Board constraints](pl/constraints/imu_pins.xdc)
- **Ubuntu serial access.** If the USB serial port reports `Permission denied`, run `sudo usermod -aG dialout "$USER"`, then log out and back in.

## 1. Get the code

For a new clone, run:

```sh
git clone --branch main https://github.com/Teh-Faber/Embedded-Systems-Assignments.git
cd Embedded-Systems-Assignments
```

For an existing clone, run `git switch main` and `git pull --ff-only`. Expect `pc/imu_live.py` and `snn/event_model/event_weights.h`. If the team has shared the update on a feature branch, check out that branch instead.

## 2. Set up Python and find the serial port

Use Python 3.10 or later in a regular terminal. In **Windows PowerShell**:

```powershell
py -3 -m venv pc/.venv
$imuPython = (Resolve-Path .\pc\.venv\Scripts\python.exe).Path
& $imuPython -m pip install -r .\pc\requirements-live.txt
& $imuPython -m serial.tools.list_ports -v
$imuPort = 'COM3' # Replace with the board's USB serial port
```

On **Ubuntu**:

```bash
python3 -m venv pc/.venv
imu_python=pc/.venv/bin/python
"$imu_python" -m pip install -r pc/requirements-live.txt
"$imu_python" -m serial.tools.list_ports -v
imu_port=/dev/ttyUSB1 # Replace with the board's USB serial port
```

If the venv already exists, reuse it. The list should include a USB serial port when the board is plugged in. Use the same terminal for the tests in step 6.

## 3. Build and verify both HLS IPs

The checked-in CNN weights build a five-class IIR250 CNN. The Event-SNN HLS build reads `snn/event_model/event_weights.h` directly. This header contains the quantised weights, encoder thresholds and Q15 decay table for the selected checkpoint. The Event-SNN testbench checks the predicted class and all nine output words against the reference vectors. For a paired accuracy comparison on the final grouped split, train the CNN as described in step 7 before packaging.

In **Windows Command Prompt**, load the Vitis 2026.1 settings and use your own clone path. Run each HLS command after the previous one succeeds.

```bat
call "C:\AMDDesignTools\2026.1\Vitis\settings64.bat"
cd /d "C:\es_projects\mini_project\Embedded-Systems-Assignments\cnn"
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build/iir250
v++ -c --mode hls --config hls_config.cfg --work_dir build/iir250
vitis-run --mode hls --package --config hls_config.cfg --work_dir build/iir250

cd ..\snn
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build/event_iir250
v++ -c --mode hls --config hls_config.cfg --work_dir build/event_iir250
vitis-run --mode hls --package --config hls_config.cfg --work_dir build/event_iir250
```

On Ubuntu, adjust the settings script path for your Vitis installation and run from the repo root.

```bash
source /tools/2026.1/Vitis/settings64.sh
(cd cnn &&
  vitis-run --mode hls --csim --config hls_config.cfg --work_dir build/iir250 &&
  v++ -c --mode hls --config hls_config.cfg --work_dir build/iir250 &&
  vitis-run --mode hls --package --config hls_config.cfg --work_dir build/iir250)
(cd snn &&
  vitis-run --mode hls --csim --config hls_config.cfg --work_dir build/event_iir250 &&
  v++ -c --mode hls --config hls_config.cfg --work_dir build/event_iir250 &&
  vitis-run --mode hls --package --config hls_config.cfg --work_dir build/event_iir250)
```

The Event-SNN C-simulation prints `Agreement with Python: N/N (fixed-point class and all nine output words)`. Vivado's default model pair reads the components directly from these fresh HLS outputs.

| Model | IP repository | `DEPTH_LOGITS_OUT` in the generated driver |
| --- | --- | ---: |
| CNN | `cnn/build/iir250/hls/impl/ip` | 5 |
| Event-SNN | `snn/build/event_iir250/hls/impl/ip` | 9 |

From the repo root in PowerShell, check both driver headers.

```powershell
$cnnHw = '.\cnn\build\iir250\hls\impl\ip\drivers\imu_cnn_v1_0\src\ximu_cnn_hw.h'
$snnHw = '.\snn\build\event_iir250\hls\impl\ip\drivers\imu_snn_v1_0\src\ximu_snn_hw.h'
Select-String -Path $cnnHw, $snnHw -Pattern 'DEPTH_LOGITS_OUT'
```

The Event-SNN writes five spike-count scores followed by four counters for the encoder and the three FC/LIF layers. The PS application takes the register offsets and the number of scores from the driver headers in `pl/ip/` (`ps/ps_imu_models.h`). Copy both fresh headers there. With the shipped models `git status` shows no change; after a change of classes or interface it does, and the old headers make `replay_test.py` stop with "must match the board's ... classes".

```bash
cp cnn/build/iir250/hls/impl/ip/drivers/imu_cnn_v1_0/src/ximu_cnn_hw.h pl/ip/imu_cnn/drivers/imu_cnn_v1_0/src/
cp snn/build/event_iir250/hls/impl/ip/drivers/imu_snn_v1_0/src/ximu_snn_hw.h pl/ip/imu_snn/drivers/imu_snn_v1_0/src/
```

In PowerShell, use `Copy-Item` with the same paths.

## 4. Build and export the IIR design in Vivado

Close any open Vivado project. In the **Vivado Tcl Console**, set `repo` to the absolute path of your clone. Use forward slashes on Windows.

```tcl
set repo {C:/es_projects/mini_project/Embedded-Systems-Assignments}
set dfx_filter iir
set modules {rm_snn imu_snn rm_cnn imu_cnn}
source [file join $repo pl vivado dfx_project.tcl]
```

Expect `DFX: project ready` and two implementation runs. The SNN must come first in `set modules` because it needs the wider AXI control interface. [PL design](pl/README.md)

1. In **Design Runs**, right-click `child_0_impl_1` and select **Launch Runs**. Vivado also runs `impl_1`. Wait for both to show `route_design Complete!` and check WNS and WHS are each at least zero.
2. Dismiss the completion dialog. Select both runs and right-click **Generate Bitstream** (or **Generate Device Image**, depending on the menu). Wait for `write_bitstream Complete!` on both runs. [AMD DFX tutorial](https://docs.amd.com/r/2026.1-English/ug947-vivado-partial-reconfiguration-tutorial/Step-10-Implement-the-Configurations-and-Generate-Bitstreams)
3. In the Tcl Console, run `source [file join $repo pl vivado export_dfx.tcl]`. The line `DFX: partial bitstreams written for:` should list `cnn` and `snn`. Then run `source [file join $repo pl vivado report_rp.tcl]` to save the timing and partition utilisation reports for this build.

Check that all three exports have timestamps from this build:

| File | Used for |
| --- | --- |
| `pl/vivado/dfx_static_iir.xsa` | Vitis platform |
| `ps/bitstreams/iir/cnn_partial.bin` | Loading the CNN through DFX |
| `ps/bitstreams/iir/snn_partial.bin` | Loading the SNN through DFX |

## 5. Build and run the Vitis application

1. **Workspace.** Open your clone's root folder as the workspace. Choose **Update** if Vitis prompts for a workspace update.
2. **Platform.** The first time, choose **File → New Component → Platform**. Name it `platform`, choose **Hardware Design** and `pl/vivado/dfx_static_iir.xsa`, use `standalone` on `ps7_cortexa9_0`, and enable **Generate boot artifacts**. After a later export, use **platform → Settings → vitis-comp.json → Update XSA**. Build `platform` and look for `Platform Build Finished successfully`. [AMD Vitis guide](https://docs.amd.com/r/2026.1-English/ug1400-vitis-embedded/Creating-a-Platform-Component-from-XSA)
3. **Application.** Open the existing `app_component`. In `app_component/src/app.yaml`, point `domain_path` to the absolute path of `platform/export/platform/sw/standalone_ps7_cortexa9_0` in your clone. In `app_component/src/UserConfig.cmake`, use `../../ps/bitstreams/iir` to match the XSA. Keep your machine's `app.yaml` path local.
4. **Build.** Use **Clean** and then **Build** on `app_component` after each export so the ELF embeds the new `.bin` files. Expect `Build Finished successfully` and `app_component.elf`.
5. **Launch.** Set the PYNQ-Z2 boot jumper to **JTAG**, connect USB and power on. Select `app_component` and choose **Run**. If Vitis asks for a launch configuration, create one for the local hardware using **Baremetal Debug**. Under **Board Initialization**, choose **FSBL** and use the fresh `fsbl.elf` from the platform build. In **Bitstream File**, select `pl/vivado/dfx_iir/dfx_iir.runs/impl_1/dfx_static_wrapper.bit`. Enable **Program Device**, leave **Partial Bitstream** unchecked, and run. Expect LD1 on and LD0 blinking.

To locate the FSBL in PowerShell, run `Get-ChildItem .\platform -Recurse -Filter fsbl.elf -File`. On Ubuntu, run `find platform -name fsbl.elf`. If you use Tcl initialisation, select the platform's generated `ps7_init.tcl` and enable **Run ps7_init** and **Run Ps7 Post Init**.

## 6. Verify the sensor stream and run both models

Set **SW1 low**. In Windows PowerShell, run:

```powershell
& $imuPython .\pc\imu_tool.py --port $imuPort info
& $imuPython .\pc\imu_tool.py --port $imuPort stream --seconds 10 --out .\data\iir_test.csv
& $imuPython .\pc\imu_tool.py check .\data\iir_test.csv
& $imuPython .\pc\imu_live.py --port $imuPort
```

On Ubuntu, run:

```bash
"$imu_python" pc/imu_tool.py --port "$imu_port" info
"$imu_python" pc/imu_tool.py --port "$imu_port" stream --seconds 10 --out data/iir_test.csv
"$imu_python" pc/imu_tool.py check data/iir_test.csv
"$imu_python" pc/imu_live.py --port "$imu_port"
```

`info` should show `who_am_i 0x6C`, `imu_ok True`, `app_version 3`, `n_samples 250`, `filter iir` and `n_classes 5`. Expect `no samples lost` for the stream and `PASS` for the filter check.

In the browser, open `http://127.0.0.1:8000`. Select **Both models → Apply → Start on PC** and make a gesture when the page says **Capturing**. Expect **250 / 250 samples**, raw and filtered curves, and a class with five scores per model. The SNN slot holds Event-SNN. The gyro trigger is available with **SW1 high**. Set **Next gesture (for the log)** before each capture to label it; finished captures are logged to `results/live/<date>_<time>.jsonl`. [Live dashboard and gyro settings](docs/imu_live.md)

Stop the web server with **Ctrl+C** to release the port. With SW1 low, verify each model against its software reference.

```powershell
& $imuPython .\pc\replay_test.py --port $imuPort --models both --repeat 5
```

On Ubuntu, run `"$imu_python" pc/replay_test.py --port "$imu_port" --models both --repeat 5`. Expect a confusion matrix for each model, zero failed runs and zero Event-SNN fixed-point output mismatches. Replay writes `replay.json` to each model's result folder. DFX load time and inference time appear as separate measurements.

To check the UART protocol and its error handling, run `"$imu_python" pc/board_selftest.py --port "$imu_port"` with SW1 low. Expect all checks to pass. Add `--sw1` and set SW1 high to also check that PC inference is refused. To summarise a logged live session per model (accuracy against the labels, idle false detections, delays, lost samples), run `"$imu_python" pc/live_summary.py results/live/<file>.jsonl`.

## 7. Compare CNN and Event-SNN on paired windows

The Event-SNN package contains the reference outputs for 700 held-out windows from `data_final.zip`. For a paired board comparison, train an IIR250 CNN on the same recordings and grouped split. Select the dense head, which the CNN HLS implementation uses. The command below reproduces the shipped CNN (seed 3); `train_cnn.py` writes it to `cnn/trained_model`.

```powershell
Expand-Archive -LiteralPath .\data_final.zip -DestinationPath .\cnn\build\recordings_final
& $imuPython -m pip install tensorflow scikit-learn
& $imuPython .\cnn\train_cnn.py --filter iir --head dense --data-root .\cnn\build\recordings_final\imu_v2 --split-manifest .\snn\event_model\split.csv --seed 3 --dropout 0.3 --time-stretch 0.3
```

On Ubuntu, create the destination with `mkdir -p cnn/build/recordings_final` and run `unzip data_final.zip -d cnn/build/recordings_final`. Use the same Python arguments with forward slashes. The manifest selects all five classes. After training, repeat steps 3–6 with the newly exported CNN weights, then run paired replay.

```powershell
& $imuPython .\pc\replay_test.py --port $imuPort --models both --paired --repeat 5
& $imuPython .\results\collect.py
& $imuPython .\results\plot_results.py --config cnn_iir_s3_idle --config snn_iir_s45_idle_event
```

`--paired` checks that the two models receive identical labelled input windows before either inference loop runs. Expect 700 windows per model with the shared split. Collect reports after the fresh build and paired replay so accuracy, latency and resource usage refer to the same hardware configuration.

## 8. Record or change the models and filters

To record a take, stop the dashboard and run `imu_tool.py record` from the same Python environment. **Enter** starts a take, or `--auto` gives a countdown. After the take, **Enter** saves it, **Space** repeats it, and **q** stops. In PowerShell, for example:

```powershell
& $imuPython .\pc\imu_tool.py --port $imuPort record --label circle --takes 20
& $imuPython .\pc\imu_tool.py check .\data\imu\circle
```

For Idle, capture stationary takes with the IMU mounted as for the other gestures. Keep whole recording runs together when creating train, validation and test splits. [Recording and live controls](docs/imu_live.md) · [Event-SNN checkpoint export](snn/README.md)

If you change filter settings, run `filters/design_filters.py` with the PC Python environment. It regenerates `filters/filters.json`, `filters/fir_lowpass.coe`, `pl/hdl/iir_coeffs_pkg.vhd` and `pl/vivado/imu_params.tcl`. The shipped models are for IIR. `filters/analyze_filters.py` compares the filters on the train and validation takes and writes `results/filter_analysis/`. FIR and raw (no filter) designs also exist. For one of them, put that filter's models in `cnn/trained_model` and `snn/event_model` (the FIR models are in `cnn/trained_model_fir` and `snn/event_model_fir`), build both HLS IPs into `cnn/build/<filter>250` and `snn/build/event_<filter>250` (for example `fir250` and `event_fir250`), and set `dfx_filter fir` or `raw`. `dfx_project.tcl` takes the IPs from those folders; set `dfx_ip_repos` only for IPs elsewhere, SNN first. Use the matching `_<filter>.xsa`, `dfx_<filter>` full bitstream and `../../ps/bitstreams/<filter>` together in step 5. For an optional RTL check on Linux or WSL with GHDL 4, run `cd pl/sim/imu && ./run_ghdl.sh`. [Filter design and training data](docs/imu_system.md)

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `BASIC ... does not cover DFX` | Load the Enterprise licence and check `get_vivado_tier` in step 0. |
| `PYNQ-Z2 board files are not installed` | Install the board files and run the script from the GUI. Batch mode may require `board.repoPaths` set to the installed board-store path. |
| `couldn't read file ... dfx_project.tcl` | Set `repo` to your own absolute path in step 4. |
| `missing HLS package` | Generate both fresh IPs in step 3. The tracked four-class packages are from earlier builds. |
| `create_project` cannot remove `dfx_<filter>.runs` | Wait for any old runs to finish and close the old Vivado project. |
| `replay_test.py`: vectors `must match the board's` samples or classes | Copy the fresh driver headers into `pl/ip/` (step 3), then clean, build and run the application again. |
| `file not found: cnn_partial.bin` | Export both finished runs and check the include directory in `UserConfig.cmake`. |
| Build cannot find the domain or BSP | Build `platform` and check your local `domain_path` in `app.yaml`. |
| `invalid command name "ps7_init"` | Use FSBL initialisation or select the generated platform `ps7_init.tcl` in step 5. |
| `ModuleNotFoundError: No module named 'serial'` | Run with the venv Python from step 2. |
| Serial port busy or board does not answer | Close any serial monitor and stop the dashboard before opening the port again. Check the port and that the Vitis launch ran. |
| `who_am_i 0xFF`, `imu_ok False` | Check the sensor's power and SPI wiring. An open MISO can read `0xFF`. |
| Board stops answering after a rebuild | Use the XSA, full bitstream and partial bitstreams from the same export. Clean and rebuild the application, then run it again. |
