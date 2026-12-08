#pragma once

#include <cstdint>
#include "event_model/event_weights.h"

constexpr int CHANNELS = 6;
constexpr int ENCODER_OUTPUTS = 2 * CHANNELS;
constexpr int HIDDEN1 = 64;
constexpr int HIDDEN2 = 32;
constexpr int CLASSES = 5;
constexpr int IDLE = 4;
constexpr int SPIKE_COUNTS = 4;
constexpr int RESULT_COUNT = CLASSES + SPIKE_COUNTS;
constexpr int INPUT_DEPTH = WINDOW * CHANNELS;

void imu_snn(const int16_t *input, int *pred_out, int32_t logits_out[RESULT_COUNT]);
