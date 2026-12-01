

// ============================================================================
// IMU SNN Inference for Vitis HLS (adapted from the assignment 2 snn_mlp)
//
// Input : the filtered window from the static PL, int16[WINDOW][N_CH] in raw
//         sensor units, oldest sample first (same buffer as the CNN).
// Stage 1: delta (send-on-delta) ON/OFF encoder, one time step per sample
//          (bit-exact with window_to_spikes() in snn_mlp.py).
// Stage 2: spiking MLP (unchanged), run for T_STEPS = WINDOW steps.
// ============================================================================

#include "ap_int.h"
#include "snn_mlp_model/models/fpga_export/fpga_weights.h"

// Spike counts returned after the logits: input, layer 1, layer 2, output layer
#define N_SPIKE_COUNTS 4

typedef ap_int<16> data_t;
typedef ap_int<16> weight_t;
typedef ap_int<32> acc_t;
typedef ap_uint<1> spike_t;
static constexpr int INPUT_DEPTH = WINDOW * N_CH;

// ---------------------------------------------------------------------------
// LIF parameters
// ---------------------------------------------------------------------------
// Older weight headers use the original beta = 0.9 in Q15.
#ifndef SNN_BETA_Q15
#define SNN_BETA_Q15 29491
#endif
static const acc_t BETA_Q15 = SNN_BETA_Q15;
static const acc_t LIF_THRESHOLD = WEIGHT_SCALE;

// ---------------------------------------------------------------------------
// Unroll factors
// ---------------------------------------------------------------------------
static const int FC1_NEURON_UNROLL = 4;
static const int FC2_NEURON_UNROLL = 4;
static const int FC3_OUT_UNROLL    = 4;

// ============================================================================
// LIF update
// ============================================================================
static spike_t lif_update(acc_t input_current, acc_t &mem)
{
#pragma HLS INLINE

    // Determine reset from the previous membrane voltage.
    spike_t previous_spike = (mem > LIF_THRESHOLD);

    // Integrate current and apply the delayed reset.
    // Leak with rounding to nearest (+2^14 before >> 15), then add the input current.
    mem = (acc_t)(((ap_int<48>)mem * BETA_Q15 + 16384) >> 15) + input_current;

    if (previous_spike) {
        mem -= LIF_THRESHOLD;
    }

    // Generate the current spike without immediately resetting mem.
    return (mem > LIF_THRESHOLD) ? spike_t(1) : spike_t(0);
}

// ============================================================================
// Delta encoder, one time step.
// Mirrors window_to_spikes() + spikes_to_snn_mlp_features() in snn_mlp.py:
// a channel fires ON when it has risen enc_th above its reference, OFF when it
// has fallen enc_th below it; the reference then moves by enc_th.
// Feature order: ON a_x..g_z, then OFF a_x..g_z. A spike enters fc1 as WEIGHT_SCALE.
// ============================================================================
typedef ap_int<16> sample_t;   // raw filtered sensor value
typedef ap_int<18> ref_t;      // encoder reference (stays within one threshold of the signal)

static void encode_step(
    const sample_t sample[N_CH],
    ref_t ref[N_CH],
    data_t x[N_FEATURES]
) {
#pragma HLS INLINE

    for (int c = 0; c < N_CH; c++) {
#pragma HLS UNROLL
        const ap_int<19> d = sample[c] - ref[c];
        const bool on  = d >= enc_th[c];
        const bool off = d <= -enc_th[c];

        x[c]        = on  ? (data_t)WEIGHT_SCALE : (data_t)0;
        x[N_CH + c] = off ? (data_t)WEIGHT_SCALE : (data_t)0;

        if (on)  ref[c] += enc_th[c];
        if (off) ref[c] -= enc_th[c];
    }
}

// ============================================================================
// FC1 + LIF
// ============================================================================
static void fc1_lif(
    data_t x[N_FEATURES],
    spike_t spk1[HIDDEN1],
    acc_t mem1[HIDDEN1]
) {
#pragma HLS INLINE off

#pragma HLS ARRAY_PARTITION variable=fc1_w cyclic factor=FC1_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=fc1_w cyclic factor=2 dim=2
#pragma HLS ARRAY_PARTITION variable=fc1_b cyclic factor=FC1_NEURON_UNROLL dim=1

#pragma HLS ARRAY_PARTITION variable=x cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=mem1 cyclic factor=FC1_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=spk1 cyclic factor=FC1_NEURON_UNROLL dim=1

    for (int h = 0; h < HIDDEN1; h++) {
#pragma HLS UNROLL factor=FC1_NEURON_UNROLL

        // Accumulate full-precision products (scale 128*128) and rescale once.
        // Shifting each product individually rounds toward -inf ~100 times per
        // neuron, biasing the current negative and costing ~19% accuracy.
        acc_t acc = 0;

        for (int i = 0; i < N_FEATURES; i += 2) {
#pragma HLS PIPELINE II=1

            if (x[i] != 0) {
                acc += (acc_t)x[i] * (acc_t)fc1_w[h][i];
            }

            if (x[i + 1] != 0) {
                acc += (acc_t)x[i + 1] * (acc_t)fc1_w[h][i + 1];
            }
        }

        acc = ((acc + 64) >> 7) + fc1_b[h];

        spk1[h] = lif_update(acc, mem1[h]);
    }
}

// ============================================================================
// FC2 + LIF
// ============================================================================
static void fc2_lif(
    spike_t spk1[HIDDEN1],
    spike_t spk2[HIDDEN2],
    acc_t mem2[HIDDEN2]
) {
#pragma HLS INLINE off

#pragma HLS ARRAY_PARTITION variable=fc2_w cyclic factor=FC2_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=fc2_b cyclic factor=FC2_NEURON_UNROLL dim=1

#pragma HLS ARRAY_PARTITION variable=mem2 cyclic factor=FC2_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=spk2 cyclic factor=FC2_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=spk1 cyclic factor=FC1_NEURON_UNROLL dim=1

    for (int h = 0; h < HIDDEN2; h++) {
#pragma HLS UNROLL factor=FC2_NEURON_UNROLL

        acc_t acc = fc2_b[h];

        for (int i = 0; i < HIDDEN1; i++) {
#pragma HLS PIPELINE II=1

            if (spk1[i]) {
                acc += fc2_w[h][i];
            }
        }

        spk2[h] = lif_update(acc, mem2[h]);
    }
}

// ============================================================================
// FC3 output layer
// ============================================================================
static void fc3_lif(
    spike_t spk2[HIDDEN2],
    spike_t spk3[NUM_CLASSES],
    acc_t mem3[NUM_CLASSES]
) {
#pragma HLS INLINE off

#pragma HLS ARRAY_PARTITION variable=fc3_w complete dim=1
#pragma HLS ARRAY_PARTITION variable=fc3_b complete dim=1
#pragma HLS ARRAY_PARTITION variable=spk3 complete dim=1
#pragma HLS ARRAY_PARTITION variable=mem3 complete dim=1

    for (int o = 0; o < NUM_CLASSES; o++) {
#pragma HLS UNROLL factor=FC3_OUT_UNROLL

        acc_t acc = fc3_b[o];

        for (int i = 0; i < HIDDEN2; i++) {
#pragma HLS PIPELINE II=1
            if (spk2[i]) {
                acc += fc3_w[o][i];
            }
        }

        spk3[o] = lif_update(acc, mem3[o]);
    }
}

// ============================================================================
// Argmax
// ============================================================================
static int argmax_logits(acc_t logits_sum[NUM_CLASSES])
{
#pragma HLS INLINE

    int best = 0;
    acc_t best_val = logits_sum[0];

    for (int i = 1; i < NUM_CLASSES; i++) {
#pragma HLS UNROLL

        if (logits_sum[i] > best_val) {
            best_val = logits_sum[i];
            best = i;
        }
    }

    return best;
}

// ============================================================================
// SNN core
// ============================================================================
static int snn_core(
    sample_t window[T_STEPS][N_CH],
    acc_t logits_out[NUM_CLASSES],
    acc_t spike_counts[N_SPIKE_COUNTS]
)
{
#pragma HLS INLINE off

    // Spikes over all T steps: input (encoder), layer 1, layer 2, output layer.
    // Same counts as snn_mlp.py writes to test_spikes.csv.
    acc_t n_in = 0, n_l1 = 0, n_l2 = 0, n_l3 = 0;

    data_t x[N_FEATURES];          // encoder output for the current step
    ref_t  ref[N_CH];              // encoder references
#pragma HLS ARRAY_PARTITION variable=x   complete dim=1
#pragma HLS ARRAY_PARTITION variable=ref complete dim=1

    acc_t mem1[HIDDEN1];
    acc_t mem2[HIDDEN2];
    acc_t mem3[NUM_CLASSES];

    spike_t spk1[HIDDEN1];
    spike_t spk2[HIDDEN2];
    spike_t spk3[NUM_CLASSES];

    acc_t logits_sum[NUM_CLASSES];

#pragma HLS ARRAY_PARTITION variable=mem1 cyclic factor=FC1_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=mem2 cyclic factor=FC2_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=mem3 complete dim=1

#pragma HLS ARRAY_PARTITION variable=spk1 cyclic factor=FC1_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=spk2 cyclic factor=FC2_NEURON_UNROLL dim=1
#pragma HLS ARRAY_PARTITION variable=spk3 complete dim=1

#pragma HLS ARRAY_PARTITION variable=logits_sum complete dim=1

    for (int i = 0; i < HIDDEN1; i++) {
#pragma HLS PIPELINE II=1
        mem1[i] = 0;
        spk1[i] = 0;
    }

    for (int i = 0; i < HIDDEN2; i++) {
#pragma HLS PIPELINE II=1
        mem2[i] = 0;
        spk2[i] = 0;
    }

    for (int i = 0; i < NUM_CLASSES; i++) {
#pragma HLS UNROLL
        mem3[i] = 0;
        spk3[i] = 0;
        logits_sum[i] = 0;
    }

    // The reference starts at the first sample, so step 0 gives no spikes (like Python).
    for (int c = 0; c < N_CH; c++) {
#pragma HLS UNROLL
        ref[c] = window[0][c];
    }

    for (int t = 0; t < T_STEPS; t++) {
        encode_step(window[t], ref, x);
        fc1_lif(x, spk1, mem1);
        fc2_lif(spk1, spk2, mem2);
        fc3_lif(spk2, spk3, mem3);

        for (int o = 0; o < NUM_CLASSES; o++) {
#pragma HLS UNROLL
            logits_sum[o] += mem3[o];
        }

        // ---- Spike counters for this step ----
        COUNT_IN:
        for (int i = 0; i < N_FEATURES; i++) {
#pragma HLS UNROLL
            n_in += (x[i] != 0) ? 1 : 0;
        }
        COUNT_L1:
        for (int i = 0; i < HIDDEN1; i++) {
#pragma HLS UNROLL factor=FC1_NEURON_UNROLL
#pragma HLS PIPELINE II=1
            n_l1 += spk1[i];
        }
        COUNT_L2:
        for (int i = 0; i < HIDDEN2; i++) {
#pragma HLS UNROLL factor=FC2_NEURON_UNROLL
#pragma HLS PIPELINE II=1
            n_l2 += spk2[i];
        }
        COUNT_L3:
        for (int o = 0; o < NUM_CLASSES; o++) {
#pragma HLS UNROLL
            n_l3 += spk3[o];
        }
    }

    for (int o = 0; o < NUM_CLASSES; o++) {
    #pragma HLS UNROLL
        logits_out[o] = logits_sum[o];
    }
    spike_counts[0] = n_in;
    spike_counts[1] = n_l1;
    spike_counts[2] = n_l2;
    spike_counts[3] = n_l3;

    return argmax_logits(logits_sum);
}


// ============================================================================
// Top-level HLS function
// PS writes the filtered IMU window into DDR (same buffer as for the CNN).
// HLS reads it over AXI, encodes and runs the SNN step by step,
// and returns prediction + logits (sum of mem3 over all steps) through AXI-Lite.
// logits_out also carries the spike counts after the class scores:
//   [0 .. NUM_CLASSES-1]                 logits
//   [NUM_CLASSES .. NUM_CLASSES+3]       spikes over the window: input, layer 1, layer 2, output
// The PS reads as many words as the PC asks for (n_classes), so asking for
// NUM_CLASSES + 4 returns the spike counts without any change to the PS.
//
// DFX interface (see pl/ip/README.md): same argument names and order as
// imu_cnn(input, pred_out, logits_out), one s_axilite bundle, one
// read-only m_axi port with 16-bit elements.
// ============================================================================
void imu_snn(
    const ap_int<16> *input,                       // int16[WINDOW][N_CH], a_x a_y a_z g_x g_y g_z, oldest first
    ap_uint<8> *pred_out,                          // predicted class index
    ap_int<32> logits_out[NUM_CLASSES + N_SPIKE_COUNTS]  // raw integer logits, then spike counts
) {
#pragma HLS INTERFACE m_axi     port=input      offset=slave bundle=gmem depth=INPUT_DEPTH
#pragma HLS INTERFACE s_axilite port=input      bundle=control
#pragma HLS INTERFACE s_axilite port=pred_out   bundle=control
#pragma HLS INTERFACE s_axilite port=logits_out bundle=control
#pragma HLS INTERFACE s_axilite port=return     bundle=control

    sample_t window[T_STEPS][N_CH];

#pragma HLS BIND_STORAGE variable=window type=ram_2p impl=bram
#pragma HLS ARRAY_PARTITION variable=window complete dim=2

    // Read the window from DDR (one burst)
    READ_WIN:
    for (int i = 0; i < T_STEPS * N_CH; i++) {
#pragma HLS PIPELINE II=1
        window[i / N_CH][i % N_CH] = input[i];
    }

    acc_t local_logits[NUM_CLASSES];
    acc_t local_spikes[N_SPIKE_COUNTS];
    #pragma HLS ARRAY_PARTITION variable=local_logits complete dim=1
    #pragma HLS ARRAY_PARTITION variable=local_spikes complete dim=1

    int best = snn_core(window, local_logits, local_spikes);

    *pred_out = (ap_uint<8>)best;

    for (int i = 0; i < NUM_CLASSES; i++) {
    #pragma HLS UNROLL
        logits_out[i] = local_logits[i];
    }
    for (int i = 0; i < N_SPIKE_COUNTS; i++) {
    #pragma HLS UNROLL
        logits_out[NUM_CLASSES + i] = local_spikes[i];
    }
}
