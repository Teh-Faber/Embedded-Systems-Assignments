# SNN training and tuning

The IMU model uses the existing send-on-delta encoder and 200 LIF steps per window. The grouped training flow uses five labels in the order `circle, square, stroke, triangle, idle`. Idle is class ID 4.

## Status (1 Dec 2026)

- Added a session-based split manifest, validation-only runs and a sweep script.
- Added a separate test run that loads the selected checkpoint and exports the HLS header and replay vectors.
- The final five-class recordings are still needed. The previous four-class FIR run remains a baseline for bring-up.

## Files

| File | Use |
|---|---|
| `snn_mlp.py` | Train the existing model, choose the best validation epoch, or evaluate a selected checkpoint |
| `tune_snn.py` | Vary one setting at a time, repeat with fixed seeds and write a validation ranking |
| `../filters/split_manifest.py` | Read a shared CSV of takes and check that each group belongs to one split |
| `imu_snn.cpp` | Read the exported Q15 leak factor. Older headers use the original 0.9 value |

## 1. Prepare the recordings

Use the class folders under `data/imu/` and retain each `runs/<run>/stream.csv` from `imu_tool.py`. Record idle with the IMU mounted as in the gesture tests. Include realistic pauses and small movements without a gesture.

Before making windows, give each whole take a group ID for its recording session. Group by participant instead if you want to test on unseen people. List the takes to use in `data/snn_split.csv`. The table below is an excerpt. Each split must contain takes for all five classes.

| take | group | split |
|---|---|---|
| `circle/circle_001.csv` | `session_01` | `train` |
| `idle/idle_001.csv` | `session_01` | `train` |
| `idle/idle_009.csv` | `session_02` | `val` |
| `idle/idle_013.csv` | `session_03` | `test` |

Use CSV columns `take,group,split`. Keep the same manifest for every comparison. The trainers check for duplicate takes, groups or identified capture runs crossing splits, missing takes and windows shorter than the configured window. For the six-way comparison, pass the same `--split-manifest` to `cnn/train_cnn.py` and `snn/snn_mlp.py`.

## 2. Run the baseline

From the repo root, use the Python environment with PyTorch, snnTorch, NumPy, Matplotlib, tqdm and scikit-learn. Install SciPy for the filter design scripts. Use `--data-root` if the class folders are elsewhere.

```sh
python snn/snn_mlp.py --data-root data/imu --split-manifest data/snn_split.csv --filter fir --seed 42 --no-augment --validation-only --output-dir build/snn/baseline
```

The baseline uses 0.50 × training standard deviation per channel for the delta threshold, beta 0.90, Adam at 0.001 and 100 epochs. The trainer picks the epoch with highest validation accuracy using all 200 steps. Out of equal epochs it keeps the earliest. The validation run writes a checkpoint, per-class confusion, macro F1, input spikes by axis and spikes per layer. `idle_false_gesture_rate` is the fraction of true idle windows predicted as a movement.

## 3. Tune one setting at a time

| Order | Setting | Suggested values | What to look at |
|---|---|---|---|
| 1 | `delta-threshold` | 0.25, 0.50, 0.75 | Validation accuracy, idle errors and which axes fire |
| 2 | `beta` | 0.85, 0.90, 0.95 | Validation accuracy and output spike activity with the chosen threshold |
| 3 | `lr` | 0.0003, 0.001, 0.003 | Validation accuracy and the learning curve |

```sh
python snn/tune_snn.py --split-manifest data/snn_split.csv --filter fir --sweep delta-threshold --output-dir build/snn/threshold
python snn/tune_snn.py --split-manifest data/snn_split.csv --filter fir --sweep beta --delta-threshold 0.50 --output-dir build/snn/beta
```

Replace `0.50` in the second command with the selected threshold. Use `--dry-run` to print the commands before the dataset is ready. Set `--epochs 2` for a short smoke run once the manifest is complete. Compare candidates with the same epoch budget and augmentation policy.

`trials.csv` gives one row per seed and a checkpoint path relative to the sweep folder. `ranking.csv` orders parameter values by mean validation accuracy, then by lower idle error. Inspect macro F1, the idle error rate and spike counts before making a choice. Run close candidates with `--seeds 42 43 44` and report variation. Choose the final seed before opening the test results. Validation activity is reported in spikes per window. Board inference time is measured later.

## 4. Evaluate the selected checkpoint

Use the checkpoint from the chosen row in `trials.csv`. This example selects the second threshold value with seed 42.

```sh
python snn/snn_mlp.py --evaluate-checkpoint build/snn/threshold/trial_02_s42/models/snn_mlp_checkpoint.pt --output-dir build/snn/selected_fir
```

The checkpoint carries the threshold, beta, filter and split. The trainer reloads the same inputs and checks their fingerprint before evaluating the held-out test windows. Use `--data-root` to point to a relocated copy of the dataset. The selected run contains `reports/test_results.json`, `reports/test_vectors.txt` and `models/fpga_export/fpga_weights.h`.

## FPGA handoff

The training and sweep commands above write to their own folders under `build/`. Copy the selected export and its corresponding test results to the SNN paths used by HLS and `replay_test.py`. In PowerShell from the repo root, for the selected run in step 4:

```powershell
$selected = '.\build\snn\selected_fir'
Copy-Item "$selected\models\fpga_export\*" .\snn\snn_mlp_model\models\fpga_export\ -Force
Copy-Item "$selected\reports\*" .\snn\snn_mlp_model\reports\ -Force
Copy-Item "$selected\run_info.txt" .\snn\snn_mlp_model\run_info.txt -Force
```

The header includes `SNN_BETA_Q15` and the six integer encoder thresholds. The five-class SNN returns five logits and four spike counters. The PS uses the depth and address in the newly packaged HLS headers. Follow the [build steps](../docs/imu_live.md#4-eksportér-de-to-hls-iper).

Repeat training and test for the raw and IIR conditions using the same recording manifest. Without a manifest, use `--include-idle --split-by-run` for the shared five-class split described in the [live guide](../docs/imu_live.md). Omitting the Idle and split options uses the historical four-class take split.
