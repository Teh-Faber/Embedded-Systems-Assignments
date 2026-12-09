#include "ap_fixed.h"
#include "ap_int.h"
#include "imu_cnn_weights_data.h"

// IMU gesture CNN (1D version of the assignment 2 ds_cnn).
// Input: the filtered window from the static PL, int16[WINDOW][N_CH] in raw
// sensor units, oldest sample first. Normalization is done here.

typedef ap_fixed<24,12> acc_t;
typedef ap_fixed<16,8,AP_RND,AP_SAT> norm_t;   // saturate instead of wrap at the input
static constexpr int INPUT_DEPTH = WINDOW * N_CH;

// ============================================================
// ReLU
// ============================================================
static inline data_t relu_dt(data_t x){
#pragma HLS INLINE
    return (x>0)?x:(data_t)0;
}

// ============================================================
// CONV1D k3 (6 -> 16) + ReLU + MAXPOOL 2  (TF SAME)
// ============================================================
static void conv1_relu_maxpool(
    data_t x[WINDOW][N_CH],
    data_t out[P1][C1])
{
#pragma HLS INLINE off
#pragma HLS BIND_OP op=mul impl=dsp

for(int pt=0;pt<P1;pt++)
for(int oc=0;oc<C1;oc++)
{
#pragma HLS PIPELINE II=1

    data_t maxv=0;

    for(int p=0;p<2;p++){

        int t=2*pt+p;

        acc_t acc=weights::CONV1_B[oc];

        for(int k=0;k<K;k++)
        for(int ic=0;ic<N_CH;ic++){

            int it=t+k-1;

            // ALWAYS MAC (zero padding at both ends, like Keras "same")
            data_t inval =
                ((unsigned)it < WINDOW)
                ? x[it][ic]
                : (data_t)0;

            acc += inval *
                   weights::CONV1_W[k*N_CH+ic][oc];
        }

        data_t v=relu_dt((data_t)acc);
        if(p==0) maxv=v;
        else if(v>maxv) maxv=v;
    }
    out[pt][oc]=maxv;
}
}

// ============================================================
// DEPTHWISE k3 + POINTWISE (TF SAME)
// ============================================================
static void depthwise_pointwise_relu_fused(
    data_t in[P1][C1],
    data_t out[P1][BOTTLENECK_CH])
{
#pragma HLS INLINE off
#pragma HLS BIND_OP op=mul impl=dsp

for(int t=0;t<P1;t++)
{
    data_t dw_relu[C1];
#pragma HLS ARRAY_PARTITION variable=dw_relu complete dim=1

    // -------- DEPTHWISE --------
    for(int ic=0;ic<C1;ic++)
    {
#pragma HLS PIPELINE II=1

        acc_t acc=weights::DW_B[ic];

        for(int k=0;k<K;k++){

            int it=t+k-1;

            // ALWAYS MAC (zero padding at both ends)
            data_t inval =
                ((unsigned)it < P1)
                ? in[it][ic]
                : (data_t)0;

            acc += inval *
                   weights::DW_W[ic][k];
        }
        dw_relu[ic]=relu_dt((data_t)acc);
    }

    // -------- POINTWISE --------
    for(int oc=0;oc<BOTTLENECK_CH;oc++)
    {
#pragma HLS PIPELINE II=1

        acc_t acc=weights::PW_B[oc];

        for(int ic=0;ic<C1;ic++)
            acc+=dw_relu[ic]*
                 weights::PW_W[ic][oc];

        out[t][oc]=relu_dt((data_t)acc);
    }
}
}

// ============================================================
// AVGPOOL (BIN) → NB bins
// ============================================================
static void avgpool_bins(
    data_t in[P1][BOTTLENECK_CH],
    data_t out[NB][BOTTLENECK_CH])
{
#pragma HLS INLINE off
const acc_t inv_bin=(acc_t)1/BIN;

for(int b=0;b<NB;b++)
for(int c=0;c<BOTTLENECK_CH;c++)
{
#pragma HLS PIPELINE II=1

    acc_t acc=0;

    for(int p=0;p<BIN;p++)
        acc+=in[b*BIN+p][c];

    out[b][c]=(data_t)(acc*inv_bin);
}
}

#if CNN_HEAD_DENSE
// ============================================================
// DENSE over the flattened bins (keeps the order of the bins)
// logit[o] = B[o] + sum over bin b, channel c of bins[b][c] * W[b*CH + c][o]
// ============================================================
static int dense_logits_argmax(
    data_t bins[NB][BOTTLENECK_CH],
    data_t logits_out[N_CLASSES])
{
#pragma HLS INLINE off
#pragma HLS BIND_OP op=mul impl=dsp

    acc_t logits[N_CLASSES];
#pragma HLS ARRAY_PARTITION variable=logits complete dim=1
// all N_CLASSES weights of one input are read in the same cycle
#pragma HLS ARRAY_PARTITION variable=weights::DENSE_W complete dim=2

    for(int o=0;o<N_CLASSES;o++)
        logits[o]=weights::DENSE_B[o];

    // 40 inputs x N_CLASSES; one input per iteration, all classes in parallel
    for(int b=0;b<NB;b++)
    for(int c=0;c<BOTTLENECK_CH;c++)
    {
#pragma HLS PIPELINE II=1
        data_t v=bins[b][c];
        for(int o=0;o<N_CLASSES;o++)
            logits[o]+=v*weights::DENSE_W[b*BOTTLENECK_CH+c][o];
    }

    for(int o=0;o<N_CLASSES;o++)
        logits_out[o]=(data_t)logits[o];

    // -------- ARGMAX --------
    int argmax=0;
    data_t maxv=(data_t)logits[0];

    for(int o=1;o<N_CLASSES;o++){
        data_t v=(data_t)logits[o];
        if(v>maxv){ maxv=v; argmax=o; }
    }
    return argmax;
}
#else
// ============================================================
// GAP → CLS
// ============================================================
static int cls_gap_logits_argmax(
    data_t bins[NB][BOTTLENECK_CH],
    data_t logits_out[N_CLASSES])
{
#pragma HLS INLINE off

    acc_t gap[BOTTLENECK_CH];
#pragma HLS ARRAY_PARTITION variable=gap complete dim=1

    // -------- GAP FIRST --------
    for(int ic=0; ic<BOTTLENECK_CH; ic++)
        gap[ic]=0;

    for(int b=0; b<NB; b++)
    for(int ic=0; ic<BOTTLENECK_CH; ic++)
    {
#pragma HLS PIPELINE II=1
        gap[ic]+=bins[b][ic];
    }

    const acc_t inv_nb=(acc_t)1/NB;

    for(int ic=0; ic<BOTTLENECK_CH; ic++)
        gap[ic]*=inv_nb;

    // -------- CLS AFTER GAP --------
    acc_t logits[N_CLASSES];
#pragma HLS ARRAY_PARTITION variable=logits complete dim=1

    for(int o=0;o<N_CLASSES;o++){
        acc_t acc=weights::CLS_B[o];     // add bias ONCE!
        for(int ic=0;ic<BOTTLENECK_CH;ic++)
            acc+=gap[ic]*
                 weights::CLS_W[ic][o];
        logits[o]=acc;
        logits_out[o]=(data_t)acc;
    }

    // -------- ARGMAX --------
    int argmax=0;
    data_t maxv=(data_t)logits[0];

    for(int o=1;o<N_CLASSES;o++){
        data_t v=(data_t)logits[o];
        if(v>maxv){ maxv=v; argmax=o; }
    }
    return argmax;
}
#endif

// ============================================================
// TOP
// ============================================================
void imu_cnn(
    const ap_int<16> *input,      // int16[WINDOW][N_CH], a_x a_y a_z g_x g_y g_z, oldest first
    int *pred_out,                // class index
    data_t logits_out[N_CLASSES]  // one score per class
){

#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem depth=INPUT_DEPTH
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=pred_out bundle=control
#pragma HLS INTERFACE s_axilite port=logits_out bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control


static data_t x[WINDOW][N_CH];
static data_t pool1[P1][C1];
static data_t pw[P1][BOTTLENECK_CH];
static data_t bins[NB][BOTTLENECK_CH];

#pragma HLS BIND_STORAGE variable=x     type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=pool1 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=pw    type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=bins  type=ram_2p impl=lutram

// Read the window and normalize: (raw - mean) / std, like train_cnn.py
for(int i=0;i<WINDOW*N_CH;i++){
#pragma HLS PIPELINE II=1
    int c=i%N_CH;
    ap_int<18> d=(ap_int<18>)input[i]-weights::NORM_MEAN[c];
    x[i/N_CH][c]=(data_t)(norm_t)(d*weights::NORM_INVSTD[c]);
}

conv1_relu_maxpool(x,pool1);
depthwise_pointwise_relu_fused(pool1,pw);
avgpool_bins(pw,bins);

#if CNN_HEAD_DENSE
*pred_out = dense_logits_argmax(bins, logits_out);
#else
*pred_out = cls_gap_logits_argmax(bins, logits_out);
#endif

}



