# Event-SNN for FIR250

The `imu_snn` HLS IP in this directory uses the bias-free Event-SNN. Send-on-delta emits ON/OFF spikes from six input channels. A layer runs when it receives a spike. It applies the Q15 decay for the elapsed samples, integrates the active weights and resets a firing neuron immediately to zero. The five class scores count output spikes. Zero output spikes select Idle.

## Build with the selected model

The package uses `final.csv` from `data_final.zip` with FIR, 250 samples and five classes. The selected checkpoint is `event_01_s43.pt` at epoch 92. [The export report](event_model/reports/test_results.json) records its SHA-256, data fingerprint, complete training settings and validation results.

| Setting | Value |
| --- | --- |
| Encoder threshold factor | 0.25 |
| Encoder thresholds in accelerometer X/Y/Z and gyro X/Y/Z order | 114, 94, 11, 32, 67, 217 |
| Membrane retention per sample | β = 0.90 |
| Training settings | Stride 2, learning rate 0.001, original augmentation, time stretch 0 |
| Validation and test stride | 10 |

`event_model/event_weights.h` supplies the three quantised weight matrices, six encoder thresholds and the Q15 decay table to the existing HLS configuration. From the Vitis environment, follow [build guide steps 3–5](../build_guide.md#3-build-and-verify-both-hls-ips) to run C simulation, package the fresh IP and build the Vivado project and application.

`event_model/golden_vectors.txt` checks the class and all nine result words in C simulation. `event_model/replay.npz` supplies all 700 fixed-point test windows for `pc/replay_test.py --models snn`. The grouped manifest is in `event_model/split.csv`.

Seed 43 reached **87.71% fixed-point software accuracy** on the 700 held-out windows. The host C++ test reproduced the Python class and all nine output words on all 700 windows. The [three-seed report](event_model/reports/test_summary.json) records the mean software accuracy of 88.86% in fixed-point and 88.81% in float. Checkpoints are selected by fixed-point validation balanced accuracy, then validation gesture accuracy. Measure board accuracy and latency with the newly built IP.

## Export a new checkpoint

Use the final Event-SNN tuning directory containing `ranking.json` and the selected checkpoint. From the repository root, run the exporter in the training Python environment with PyTorch and NumPy. Extract `data_final.zip` into `data_final` to use the paths below.

```powershell
& $imuPython .\snn\export_event_model.py --sweep-dir "C:\path\to\run\final" --data-root .\data_final\imu_v2 --split-manifest .\snn\event_model\split.csv --output-dir .\snn\build\event_export_review
```

The exporter checks the tuning fingerprint against the recorded samples and the grouped split. It also reproduces the selected checkpoint's fixed-point validation confusion matrix. Review the export, then update the model package together before rebuilding the HLS IP. Export corresponding weights, thresholds and reference windows when changing preprocessing. The packaged model on main uses FIR.

The [FIR250 baseline branch](https://github.com/Teh-Faber/Embedded-Systems-Assignments/tree/experiment/snn-baseline-fir250) retains baseline HLS and benchmark results. `snn_mlp.py` and `snn_mlp_model/` are its historical training flow and outputs.
