# IMU live view and Idle on the PYNQ-Z2

Windows 11, Vivado/Vitis 2026.1, LSM6DSO32 and COM3. The demo on main uses the CNN and Event-SNN with FIR, 250 samples per window and five classes.

## 1. Run the web page on the programmed board

Reuse your Python environment and run PowerShell from the repository root. Follow the [build guide](../build_guide.md), steps 3–5, to program the FIR250 build.

```powershell
Set-Location 'C:\es_projects\mini_project\Embedded-Systems-Assignments'
$imuPython = (Resolve-Path .\pc\.venv\Scripts\python.exe).Path
& $imuPython -m pip install -r .\pc\requirements-live.txt
& $imuPython .\pc\imu_live.py --port COM3
```

Open [IMU Live](http://127.0.0.1:8000). Set **SW1 low**, choose **Both models → Apply → Start on PC**, and move the IMU when the page says **Capturing**. Expect **250 / 250 samples** with five class scores for the CNN and the Event-SNN. Stop the server with **Ctrl+C** to free COM3 before you record training data.

With the updated PS firmware you can also set **SW1 high** and start from the gyro trigger on the board. Hold your hand still briefly before you move it. The page shows **Capturing → Result** when the gyro trigger fires. The defaults are a high threshold of 40 °/s, a low threshold of 20 °/s and 50 samples (about 0.5 s) before the trigger. On the original firmware build, Start on PC is available with SW1 low.

## 2. Record training data

Mount the sensor on the hand as for the gestures. Keep the hand still for three seconds during an Idle take. Vary the hand position between takes, and also record natural pauses and small movements that are not one of the four gestures. Use the same sensor placement for testing and training.

```powershell
& $imuPython .\pc\imu_tool.py --port COM3 record --label idle --takes 7 --seconds 3 --auto
```

Save each take with **Enter**, or press **Space** to record it again. Repeat in at least three separate recording runs in different sessions. Also make separate runs for `circle`, `square`, `stroke` and `triangle`. A run is one `record` command with its saved takes. Keep `runs/<run>/stream.csv` and `run.json`, so the filtering can be recreated from the raw data. `data.zip` holds the five-class `data/imu_v2` dataset that the main model uses.

```powershell
& $imuPython .\pc\imu_tool.py check .\data\imu\idle
```

Expect `PASS` for the recordings. Also check the four gesture folders before you train.

## 3. Build the CNN and Event-SNN

Follow the [build guide](../build_guide.md), steps 3–5, for HLS, Vivado and Vitis. main has the selected Event-SNN weights in `snn/event_model/event_weights.h`. Package both HLS IPs again, and build the Vitis platform from the new XSA. Step 7 uses the shared `imu_v2` split if the CNN and the Event-SNN are to be measured on the same test windows.

## 4. Run and test the FIR250 build

After the Vitis launch in step 5 of the build guide, expect LD1 on and LD0 blinking. Set **SW1 low**, and run in PowerShell with COM3 free.

```powershell
& $imuPython .\pc\imu_tool.py --port COM3 info
& $imuPython .\pc\imu_live.py --port COM3
```

Expect `app_version 3`, `n_classes 5`, `n_samples 250`, `filter fir` and `imu_ok True`. Choose **Both models → Apply → Start on PC** on [IMU Live](http://127.0.0.1:8000). Test a gesture first, then a window with the hand held still. Both results must have five class scores. The Event-SNN shows the number of output spikes per class. The chosen class depends on the models. Repeat in several positions to measure how often Idle is classified correctly.

Also use replay with SW1 low, after you have closed the server with **Ctrl+C**.

```powershell
& $imuPython .\pc\replay_test.py --port COM3 --models both
```

Replay must show test windows with five classes and a confusion matrix for each model. Use the Idle row to see which movements the models may confuse with rest.

Use `--paired` for replay after the CNN has been trained with `snn/event_model/split.csv`. See [step 7 of the build guide](../build_guide.md#7-compare-cnn-and-event-snn-on-paired-windows) for the commands.

## 5. Logged live session and board self-test

Every finished capture is logged as one JSON line in `results/live/<start time>.jsonl`; the server prints the file name at start-up and the page shows it under **Next gesture (for the log)**. Before each gesture, choose what you are about to do in that list (`circle` … `idle`, or `incomplete` and `unknown` for deliberately unfinished or foreign movements). Each line holds the active filter, the trigger source, the window indices, the expected gesture, each model's class, scores, inference time, copy time and DFX load time, and an estimated end-to-end time from the last window sample to the result at the PC (board and PC clocks matched from the sample stream, resolution about 20 ms).

```powershell
& $imuPython .\pc\live_summary.py .\results\live\<session>.jsonl --json .\results\live\summary.json
```

The summary gives, per model, the confusion against the announced gestures, idle false detections, gestures missed as idle, what incomplete and unknown movements were taken as, and each timing stage with mean, standard deviation, range and run count, plus samples lost and the prediction rate.

With the server stopped, `pc/board_selftest.py` sends malformed and invalid requests to the board (short body, wrong window length, invalid model mask, unknown type and command, wrong protocol version, garbage bytes, a truncated frame), checks every error status and that the board still answers, then streams for 5 s and checks that no sample is lost. `--sw1` also checks that PC inference is refused with SW1 high.

```powershell
& $imuPython .\pc\board_selftest.py --port COM3 --sw1
```
