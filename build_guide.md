# Build guide for the PYNQ-Z2

Use Vivado and Vitis 2026.1, a PYNQ-Z2, and an LSM6DSO32 on PMOD JB. Run terminal commands from the repository root unless a step gives another folder.

Steps 0–6 build and run the FIR demo from the packaged CNN and SNN IPs in Git. The standard demo uses a 200-sample window. Step 3 tells you whether your checkout includes Idle. Follow step 7 when you want to change a model or the filter design.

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

For an existing clone, run `git switch main` and `git pull --ff-only`. Expect `pc/imu_live.py` and both IP definitions, `pl/ip/imu_cnn/component.xml` and `pl/ip/imu_snn/component.xml`. If the team has shared the update on a feature branch, check out that branch instead.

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

## 3. Check which models the build will use

The drivers in the packaged IPs specify the model output sizes. To check them in PowerShell, run:

```powershell
Select-String -Path .\pl\ip\imu_cnn\drivers\imu_cnn_v1_0\src\ximu_cnn_hw.h, .\pl\ip\imu_snn\drivers\imu_snn_v1_0\src\ximu_snn_hw.h -Pattern 'DEPTH_LOGITS_OUT'
```

On Ubuntu, run:

```bash
grep -H DEPTH_LOGITS_OUT \
  pl/ip/imu_cnn/drivers/imu_cnn_v1_0/src/ximu_cnn_hw.h \
  pl/ip/imu_snn/drivers/imu_snn_v1_0/src/ximu_snn_hw.h
```

| Models in the build | CNN output depth | SNN output depth | `imu_tool.py info` after programming |
| --- | ---: | ---: | --- |
| Four gestures | 4 | 8 | `app_version 2`, `n_classes 4` |
| Four gestures and Idle | 5 | 9 | `app_version 3`, `n_classes 5` |

The SNN's output includes four spike counts in addition to the class scores. With both IPs already packaged in Git, you can continue straight to Vivado.

## 4. Build and export the FIR design in Vivado

Close any open Vivado project. In the **Vivado Tcl Console**, set `repo` to the absolute path of your clone. Use forward slashes on Windows.

```tcl
set repo {C:/es_projects/mini_project/Embedded-Systems-Assignments}
set dfx_filter fir
set modules {rm_snn imu_snn rm_cnn imu_cnn}
source [file join $repo pl vivado dfx_project.tcl]
```

Expect `DFX: project ready` and two implementation runs. The SNN must come first in `set modules` because it needs the wider AXI control interface. [PL design](pl/README.md)

1. In **Design Runs**, right-click `child_0_impl_1` and select **Launch Runs**. Vivado also runs `impl_1`. Wait for both to show `route_design Complete!` and check WNS and WHS are each at least zero.
2. Dismiss the completion dialog. Select both runs and right-click **Generate Bitstream** (or **Generate Device Image**, depending on the menu). Wait for `write_bitstream Complete!` on both runs. [AMD DFX tutorial](https://docs.amd.com/r/2026.1-English/ug947-vivado-partial-reconfiguration-tutorial/Step-10-Implement-the-Configurations-and-Generate-Bitstreams)
3. In the Tcl Console, run `source [file join $repo pl vivado export_dfx.tcl]`. The line `DFX: partial bitstreams written for:` should list `cnn` and `snn`.

Check that all three exports have timestamps from this build:

| File | Used for |
| --- | --- |
| `pl/vivado/dfx_static_fir.xsa` | Vitis platform |
| `ps/bitstreams/fir/cnn_partial.bin` | Loading the CNN through DFX |
| `ps/bitstreams/fir/snn_partial.bin` | Loading the SNN through DFX |

## 5. Build and run the Vitis application

1. **Workspace.** Open your clone's root folder as the workspace. Choose **Update** if Vitis prompts for a workspace update.
2. **Platform.** The first time, choose **File → New Component → Platform**. Name it `platform`, choose **Hardware Design** and `pl/vivado/dfx_static_fir.xsa`, use `standalone` on `ps7_cortexa9_0`, and enable **Generate boot artifacts**. After a later export, use **platform → Settings → vitis-comp.json → Update XSA**. Build `platform` and look for `Platform Build Finished successfully`. [AMD Vitis guide](https://docs.amd.com/r/2026.1-English/ug1400-vitis-embedded/Creating-a-Platform-Component-from-XSA)
3. **Application.** Open the existing `app_component`. In `app_component/src/app.yaml`, point `domain_path` to the absolute path of `platform/export/platform/sw/standalone_ps7_cortexa9_0` in your clone. In `app_component/src/UserConfig.cmake`, use `../../ps/bitstreams/fir` to match the XSA. Keep your machine's `app.yaml` path local.
4. **Build.** Use **Clean** and then **Build** on `app_component` after each export so the ELF embeds the new `.bin` files. Expect `Build Finished successfully` and `app_component.elf`.
5. **Launch.** Set the PYNQ-Z2 boot jumper to **JTAG**, connect USB and power on. Select `app_component` and choose **Run**. If Vitis asks for a launch configuration, create one for the local hardware using **Baremetal Debug**. Under **Board Initialization**, choose **FSBL** and use the fresh `fsbl.elf` from the platform build. In **Bitstream File**, select `pl/vivado/dfx_fir/dfx_fir.runs/impl_1/dfx_static_wrapper.bit`. Enable **Program Device**, leave **Partial Bitstream** unchecked, and run. Expect LD1 on and LD0 blinking.

To locate the FSBL in PowerShell, run `Get-ChildItem .\platform -Recurse -Filter fsbl.elf -File`. On Ubuntu, run `find platform -name fsbl.elf`. If you use Tcl initialisation, select the platform's generated `ps7_init.tcl` and enable **Run ps7_init** and **Run Ps7 Post Init**.

## 6. Verify the sensor stream and run both models

Set **SW1 low**. In Windows PowerShell, run:

```powershell
& $imuPython .\pc\imu_tool.py --port $imuPort info
& $imuPython .\pc\imu_tool.py --port $imuPort stream --seconds 10 --out .\data\fir_test.csv
& $imuPython .\pc\imu_tool.py check .\data\fir_test.csv
& $imuPython .\pc\imu_live.py --port $imuPort
```

On Ubuntu, run:

```bash
"$imu_python" pc/imu_tool.py --port "$imu_port" info
"$imu_python" pc/imu_tool.py --port "$imu_port" stream --seconds 10 --out data/fir_test.csv
"$imu_python" pc/imu_tool.py check data/fir_test.csv
"$imu_python" pc/imu_live.py --port "$imu_port"
```

`info` should show `who_am_i 0x6C`, `imu_ok True`, `n_samples 200`, `filter fir` and the class count from step 3. Expect `no samples lost` for the stream and `PASS` for the filter check.

In the browser, open `http://127.0.0.1:8000`. Select **Begge modeller → Anvend → Start på pc** and make a gesture when the page says **Optager**. Expect **200 / 200 samples**, raw and filtered curves, and a class with four or five scores per model. The gyro trigger is also available on the updated firmware with **SW1 high**. [Live dashboard and gyro settings](docs/imu_live.md)

Stop the web server with **Ctrl+C** to release the port. With SW1 low, run replay using the test vectors for the two packaged models.

```powershell
& $imuPython .\pc\replay_test.py --port $imuPort --models both
```

On Ubuntu, run `"$imu_python" pc/replay_test.py --port "$imu_port" --models both`. Expect a confusion matrix for each model and zero reported failed runs. Replay writes `replay.json` into each model's `results/` folder.

## 7. Record or change the models and filters

To record a take, stop the dashboard and run `imu_tool.py record` from the same Python environment. **Enter** starts a take, or `--auto` gives a countdown. After the take, **Enter** saves it, **Space** repeats it, and **q** stops. In PowerShell, for example:

```powershell
& $imuPython .\pc\imu_tool.py --port $imuPort record --label circle --takes 20
& $imuPython .\pc\imu_tool.py check .\data\imu\circle
```

For Idle, capture stationary takes with the IMU mounted as for the other gestures. Train both models with `--include-idle` and export both HLS IPs. Check for output depths **5** and **9** using step 3, then repeat steps 4–6. On the board, test a gesture and an Idle take and run replay. Share the matching model weights, test vectors and both packaged IP directories together when the new build is ready. [Recording, training and HLS export](docs/imu_live.md)

If you change filter settings, run `filters/design_filters.py` with the PC Python environment. It regenerates `filters/filters.json`, `filters/fir_lowpass.coe`, `pl/hdl/iir_coeffs_pkg.vhd` and `pl/vivado/imu_params.tcl`. For IIR, use `set dfx_filter iir` in step 4, then use the `_iir.xsa`, `dfx_iir` full bitstream and `../../ps/bitstreams/iir` together in step 5. For an inference comparison use models trained with the corresponding preprocessing. For an optional RTL check on Linux or WSL with GHDL 4, run `cd pl/sim/imu && ./run_ghdl.sh`. [Filter design and training data](docs/imu_system.md)

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `BASIC ... does not cover DFX` | Load the Enterprise licence and check `get_vivado_tier` in step 0. |
| `PYNQ-Z2 board files are not installed` | Install the board files and run the script from the GUI. Batch mode may require `board.repoPaths` set to the installed board-store path. |
| `couldn't read file ... dfx_project.tcl` | Set `repo` to your own absolute path in step 4. |
| `create_project` cannot remove `dfx_<filter>.runs` | Wait for any old runs to finish and close the old Vivado project. |
| `file not found: cnn_partial.bin` | Export both finished runs and check the include directory in `UserConfig.cmake`. |
| Build cannot find the domain or BSP | Build `platform` and check your local `domain_path` in `app.yaml`. |
| `invalid command name "ps7_init"` | Use FSBL initialisation or select the generated platform `ps7_init.tcl` in step 5. |
| `ModuleNotFoundError: No module named 'serial'` | Run with the venv Python from step 2. |
| Serial port busy or board does not answer | Close any serial monitor and stop the dashboard before opening the port again. Check the port and that the Vitis launch ran. |
| `who_am_i 0xFF`, `imu_ok False` | Check the sensor's power and SPI wiring. An open MISO can read `0xFF`. |
| Board stops answering after a rebuild | Use the XSA, full bitstream and partial bitstreams from the same export. Clean and rebuild the application, then run it again. |
