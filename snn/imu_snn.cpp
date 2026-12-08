#include "imu_snn.h"

// Match the normal imu_snn IP interfaces. Scores here are output spike counts.

static int encode_step(const int16_t sample[CHANNELS], int32_t reference[CHANNELS],
                       bool output[ENCODER_OUTPUTS]) {
#pragma HLS INLINE
    int count = 0;
    for (int channel = 0; channel < CHANNELS; ++channel) {
#pragma HLS UNROLL
        const int32_t delta = static_cast<int32_t>(sample[channel]) - reference[channel];
        const int32_t threshold = ENC_THRESHOLDS[channel];
        const bool on = delta >= threshold;
        const bool off = delta <= -threshold;
        output[channel] = on;
        output[CHANNELS + channel] = off;
        reference[channel] += (static_cast<int>(on) - static_cast<int>(off)) * threshold;
        count += on + off;
    }
    return count;
}

template <int Inputs, int Outputs, int InputLanes>
static int fc_lif(const bool (&input)[Inputs], const int16_t (&weights)[Outputs][Inputs],
                  uint16_t decay_q15, int32_t (&membrane)[Outputs], bool (&output)[Outputs]) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=weights cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=weights cyclic factor=2 dim=2
#pragma HLS ARRAY_PARTITION variable=membrane cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=output cyclic factor=4 dim=1
    static_assert(Inputs % InputLanes == 0, "Input lanes must divide the layer width");
    int count = 0;
    for (int neuron = 0; neuron < Outputs; ++neuron) {
#pragma HLS UNROLL factor=4
        int32_t current = 0;
        for (int i = 0; i < Inputs; i += InputLanes) {
#pragma HLS PIPELINE II=1
            for (int lane = 0; lane < InputLanes; ++lane) {
#pragma HLS UNROLL
                if (input[i + lane]) {
                    current += weights[neuron][i + lane];
                }
            }
        }
        const int64_t product = static_cast<int64_t>(membrane[neuron]) * decay_q15;
        const int32_t leaked = static_cast<int32_t>((product + 16384) >> 15);
        const int32_t voltage = leaked + current;
        const bool fired = voltage > WEIGHT_SCALE;
        membrane[neuron] = fired ? 0 : voltage;
        output[neuron] = fired;
        count += fired;
    }
    return count;
}

static int classify(const int16_t window[WINDOW][CHANNELS], int32_t result[RESULT_COUNT]) {
#pragma HLS INLINE off
    int32_t reference[CHANNELS];
    int32_t mem1[HIDDEN1] = {};
    int32_t mem2[HIDDEN2] = {};
    int32_t mem3[CLASSES] = {};
    bool input_spikes[ENCODER_OUTPUTS];
    bool spikes1[HIDDEN1];
    bool spikes2[HIDDEN2];
    bool spikes3[CLASSES];
    int last1 = 0, last2 = 0, last3 = 0;
#pragma HLS ARRAY_PARTITION variable=reference complete dim=1
#pragma HLS ARRAY_PARTITION variable=input_spikes complete dim=1
#pragma HLS ARRAY_PARTITION variable=mem1 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=mem2 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=mem3 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=spikes1 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=spikes2 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=spikes3 cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=result complete dim=1

    for (int channel = 0; channel < CHANNELS; ++channel) {
#pragma HLS UNROLL
        reference[channel] = window[0][channel];
    }

    // Keep this loop sequential at the layer-call level. An inactive layer
    // bypasses the entire FC/LIF loop and has no spikes for the following layer.
    for (int t = 0; t < WINDOW; ++t) {
        const int encoded = encode_step(window[t], reference, input_spikes);
        result[CLASSES] += encoded;
        if (encoded == 0) {
            continue;
        }
        const int fired1 = fc_lif<ENCODER_OUTPUTS, HIDDEN1, 2>(
            input_spikes, FC1_W, DECAY_Q15[t - last1], mem1, spikes1);
        last1 = t;
        result[CLASSES + 1] += fired1;
        if (fired1 == 0) {
            continue;
        }
        const int fired2 = fc_lif<HIDDEN1, HIDDEN2, 1>(
            spikes1, FC2_W, DECAY_Q15[t - last2], mem2, spikes2);
        last2 = t;
        result[CLASSES + 2] += fired2;
        if (fired2 == 0) {
            continue;
        }
        result[CLASSES + 3] += fc_lif<HIDDEN2, CLASSES, 1>(
            spikes2, FC3_W, DECAY_Q15[t - last3], mem3, spikes3);
        last3 = t;
        for (int label = 0; label < CLASSES; ++label) {
#pragma HLS UNROLL
            result[label] += spikes3[label];
        }
    }

    if (result[CLASSES + 3] == 0) {
        return IDLE;
    }
    int best = 0;
    for (int label = 1; label < CLASSES; ++label) {
#pragma HLS UNROLL
        if (result[label] > result[best]) {
            best = label;
        }
    }
    return best;
}

void imu_snn(const int16_t *input, int *pred_out, int32_t logits_out[RESULT_COUNT]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem depth=INPUT_DEPTH
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=pred_out bundle=control
#pragma HLS INTERFACE s_axilite port=logits_out bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    int16_t window[WINDOW][CHANNELS];
    int32_t result[RESULT_COUNT] = {};
#pragma HLS ARRAY_PARTITION variable=window complete dim=2
#pragma HLS ARRAY_PARTITION variable=result complete dim=1
    for (int i = 0; i < INPUT_DEPTH; ++i) {
#pragma HLS PIPELINE II=1
        window[i / CHANNELS][i % CHANNELS] = input[i];
    }
    *pred_out = classify(window, result);
    for (int i = 0; i < RESULT_COUNT; ++i) {
        logits_out[i] = result[i];
    }
}
