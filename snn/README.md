# Event-SNN for FIR250

The `imu_snn` HLS IP in this directory uses the bias-free Event-SNN. Send-on-delta emits ON/OFF spikes from six input channels. A layer runs when it receives a spike. It applies the Q15 decay for the elapsed samples, integrates the active weights and resets a firing neuron immediately to zero. The five class scores count output spikes. Zero output spikes select Idle.

## Build with the selected model

Follow the [build guide](../build_guide.md). `event_model/event_weights.h` supplies the three quantised weight matrices, six encoder thresholds and the Q15 decay table. `event_model/golden_vectors.txt` checks the class and all nine result words in C simulation. `event_model/replay.npz` holds the full fixed-point test reference used by `pc/replay_test.py`.

The grouped split is in `event_model/split.csv`. The chosen checkpoint, data fingerprint, validation results and fixed-point test results are recorded in `event_model/reports/test_results.json`. Checkpoints are selected by fixed-point validation balanced accuracy, then validation gesture accuracy. The test data is evaluated after selection.

## Export a new checkpoint

Run paired training in [experiment/snn-event](https://github.com/Teh-Faber/Embedded-Systems-Assignments/tree/experiment/snn-event). To export its final Event-SNN checkpoint for the same split, use the training Python environment with PyTorch and NumPy from the main repo root.

```powershell
& $imuPython .\snn\export_event_model.py --sweep-dir "C:\path\to\run\final" --data-root "C:\path\to\data\imu_v2" --split-manifest .\snn\event_model\split.csv --output-dir .\snn\build\event_export_review
```

The exporter checks the tuning fingerprint against the recorded samples and the grouped split. It also reproduces the selected checkpoint's fixed-point validation confusion matrix. Review the export, then update the model package together before rebuilding the HLS IP. Export corresponding weights, thresholds and reference windows when changing preprocessing. The packaged model on main uses FIR.

The [FIR250 baseline branch](https://github.com/Teh-Faber/Embedded-Systems-Assignments/tree/experiment/snn-baseline-fir250) retains baseline HLS and benchmark results. `snn_mlp.py` and `snn_mlp_model/` are its historical training flow and outputs.
