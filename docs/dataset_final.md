# Final dataset (wire-pull, two people)

`data_final.zip` supplies the grouped `final.csv` recordings for the CNN software results and the packaged FIR250 Event-SNN. The 5 Dec archive and its split reproduce the earlier Event-SNN at commit [f6a5d31](https://github.com/Teh-Faber/Embedded-Systems-Assignments/tree/f6a5d31).

Unzip it into its own folder, not into `data/`:

```bash
unzip -q data_final.zip -d data_final          # Linux
```
```powershell
Expand-Archive .\data_final.zip -DestinationPath .\data_final   # Windows
```

This gives `data_final/imu_v2/` (the takes and their run streams) and `data_final/imu_v2_splits/` (the split files). Train with:

```text
--data-root data_final/imu_v2 --split-manifest data_final/imu_v2_splits/final.csv
```

## Do not mix it with data.zip

The two zips use the same take names for different recordings.

- `data.zip` (5 Dec) has 20 upside-down idle takes, `idle_001`–`idle_020`, recorded on 2 Dec with a_z about −7880. The earlier Event-SNN export at `f6a5d31` used these recordings.
- In `data_final.zip` those 20 takes are deleted. `idle_001`–`idle_020` are new takes from 7 Dec (the group mate's idle runs 09:39 and 10:24).

A model trained on one zip cannot be reproduced or exported with the other. The data fingerprint check in `snn/export_event_model.py` and `tune_pair.py` stops with an error if the data does not match.

## Recording technique

All takes in the final split use the same technique:

- The sensor lies flat on `gesture_sheet_A4_v2.pdf`, chip up, and is pulled by its wire.
- It keeps facing the same way for the whole shape (no turning with the wire).
- Circle, square and triangle go counter-clockwise from the START mark. The stroke may start at either end.
- Takes are 3 s at about 98.9 Hz (297 samples). The model window is 250 samples.
- Idle has two kinds: the sensor lying still, and a hand resting on the wire as if about to draw.

The 5 Dec dataset used a finger on top of the sensor instead. A CNN trained on one technique reaches only about 62 % on the other, so models trained on `data.zip` must be retrained on `data_final.zip`.

## Contents

| Class | Takes | Runs | People |
| --- | --- | --- | --- |
| circle, square, stroke, triangle | 180 each | 18 each | first person (5–6 Dec), group mate (7 Dec) |
| idle | 170 | 16 | both |

Every run passed `pc/imu_tool.py check` (the board's FIR output is bit-exact with `filters/filter_model.py`). Raw, FIR and IIR are all computed from the raw columns by `filters/take_loader.py`.

## The split

`final.csv` is the split for both models. `final_U.csv` and `final_M.csv` have the same training and validation takes and differ only in the test set, so each person's accuracy can be reported separately. A whole recording run always stays in one split.

Gestures (the same runs for every shape):

| Split | First person | Group mate | Takes per shape |
| --- | --- | --- | --- |
| train | 6 Dec 10:38, 12:17, 12:34, 12:42 | 7 Dec 09:56, 10:11 | 60 |
| val | 6 Dec 12:47 | 7 Dec 10:17 | 20 |
| test (`final_U`) | 6 Dec 10:43 | – | 10 |
| test (`final_M`) | – | 7 Dec 09:27 (first run) | 10 |

Idle:

| Split | Lying still | Hand on the wire | Takes |
| --- | --- | --- | --- |
| train | 5 Dec 11:45, 6 Dec 11:19, 7 Dec 10:24, 10:34 | 7 Dec 14:09 (first person), 09:39 and 15:13 (group mate) | 80 |
| val | 6 Dec 08:02, 7 Dec 10:25 | 7 Dec 15:13:59 (group mate) | 30 |
| test (`final_U`) | 6 Dec 08:09, 11:20 | 7 Dec 14:10 (first person) | 30 |
| test (`final_M`) | 7 Dec 10:26 | 7 Dec 14:11, 15:14 (group mate) | 30 |

`final.csv` combines both test sets for 320 train, 110 validation and 140 test takes. The shipped [Event-SNN split](../snn/event_model/split.csv) is a copy of this manifest and yields 700 test windows at stride 10.

Hand-on-wire idle must be in training and validation. Without it, a resting hand on the wire is read as a stroke, because the sensor then sits in the same posture as at the start of a stroke.

## Takes not in the split

These are kept on purpose, as robustness test sets:

| Takes per shape | Runs | Why they are left out |
| --- | --- | --- |
| 001–040 | 5 Dec, 4 runs | finger technique |
| 041–050 | 6 Dec 08:00 | finger technique |
| 051–060 | 6 Dec 08:05 | wire-pull, sensor turned about 38° during the shape |
| 061–080 | 6 Dec 10:05, 10:10 | wire-pull with turning and other start corners |

The other split files in `imu_v2_splits/` (base_*, wire*, st, duo*, …) belong to the experiments in the CNN results log. Files made before the upside-down idle takes were deleted no longer load.

## CNN reference on this split

Dense head (`--head dense`), dropout 0.3, time-stretch 0.3, 3 seeds:

| Input | Test U | Test M | Filter delay |
| --- | --- | --- | --- |
| FIR | 98.3 % ± 2.0 | 98.3 % ± 1.0 | 15 samples (152 ms) |
| IIR | 98.6 % ± 0.8 | 98.3 % ± 1.0 | 5–6 samples (54–63 ms) |
| raw | 98.1 % ± 1.4 | 97.0 % ± 0.9 | none |

Trained on the first person only, the CNN reaches 61.7 % on the group mate's runs. That is the new-user result, because in this split the group mate is no longer held out.

## Open points

- The task asks for raw, FIR and IIR for both models. `experiments/snn_event/tune_pair.py` loads FIR only (`load_manifest_takes(..., "fir", ...)`), so the SNN needs a change for raw and IIR.
- The board's IIR filter has never been compared with `filter_model.py`; every recording used FIR. Check it before choosing IIR for deployment.
- Both models must use the same deployment filter, because they read the same filtered stream.
