# IIR live measurements, 15 December 2026

Both classifiers processed each 250-sample window on PYNQ-Z2. Gesture windows used gyroscope triggering (SW1 high; high threshold 40 deg/s, low threshold 20 deg/s, 50 pre-trigger samples). Idle used manual PC capture with SW1 low. The expected class was entered by the operator before capture.

## Results by intended class

| Class | Capture | Windows | CNN correct | Event-SNN correct | CNN mean inference (ms) | Event-SNN mean inference (ms) | Raw log |
|---|---|---:|---:|---:|---:|---:|---|
| Triangle | gyro | 19 | 19/19 | 16/19 | 0.109 | 4.840 | [2026-12-15_073453.jsonl](2026-12-15_073453.jsonl) |
| Square | gyro | 35 | 15/35 | 17/35 | 0.109 | 5.194 | [2026-12-15_074227.jsonl](2026-12-15_074227.jsonl) |
| Circle | gyro | 17 | 17/17 | 17/17 | 0.109 | 5.138 | [2026-12-15_080021.jsonl](2026-12-15_080021.jsonl) |
| Stroke | gyro | 14 | 8/14 | 14/14 | 0.109 | 4.742 | [2026-12-15_074932.jsonl](2026-12-15_074932.jsonl) |
| Idle | pc | 20 | 20/20 | 20/20 | 0.109 | 0.727 | [2026-12-15_075310.jsonl](2026-12-15_075310.jsonl) |

The collection uses the repeated Square and Circle sessions. Earlier attempts are outside this analysis. All 105 selected captures completed with results from both models. All completed windows are included regardless of correctness.

## Timing for the 85 gyro-triggered windows

| Measurement | CNN (ms) | Event-SNN (ms) |
|---|---:|---:|
| First to last sample, median | 2516.33 | 2516.33 |
| DDR copy, mean | 0.0010 | 0.0010 |
| Accelerator inference, mean | 0.1090 | 5.0295 |
| DFX, mean over switches | 42.454 (n=43) | 42.454 (n=43) |
| Window end to dashboard result, mean +/- sample SD | 47.47 +/- 14.02 | 46.69 +/- 14.74 |

Inference is the PS timer from AP_START to observed AP_DONE, including SNN encoding. DDR preparation is shared by the two models. Dashboard latency starts at the estimated last sample time and can include the preceding model and a DFX switch. UART and other PS processing have no separate timing in these logs. Idle dashboard times are not pooled with gyro-triggered results.
