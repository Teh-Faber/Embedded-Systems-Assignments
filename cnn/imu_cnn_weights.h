#ifndef CNN_WEIGHTS_H
#define CNN_WEIGHTS_H

#include "ap_fixed.h"
#include "trained_model/weights_cstyle_folded/model_config.h"

// ---------- types ----------
typedef ap_fixed<16,8> data_t;
typedef ap_ufixed<16,-8> istd_t;       // 1/std, LSB 2^-24 (values < 2^-8)

// ---------- network sizes ----------
static const int WINDOW = CNN_WINDOW;
static const int N_CH = 6;             // a_x a_y a_z g_x g_y g_z
static const int K = 3;                // kernel length (conv1 and dw)

static const int C1 = 16;              // conv1 output channels
static const int BOTTLENECK_CH = 8;    // pw output channels
static const int N_CLASSES = CNN_CLASSES;

static const int P1 = WINDOW / 2;      // after maxpool 2
static const int BIN = CNN_BIN;        // avgpool size from training
static const int NB = P1 / BIN;        // 5 bins

// ---------- weights namespace ----------
namespace weights {

// input normalization (training-set statistics, raw sensor units)
extern const int    NORM_MEAN[N_CH];
extern const istd_t NORM_INVSTD[N_CH];

// conv1 (k3, Cin=6 -> C1), row = k*N_CH + in_channel
extern const data_t CONV1_W[K * N_CH][C1];   // 18 x 16
extern const data_t CONV1_B[C1];

// depthwise (k3 per channel, C1 -> C1)
extern const data_t DW_W[C1][K];        // 16 x 3
extern const data_t DW_B[C1];

// pointwise (1x1, C1 -> BOTTLENECK_CH)
extern const data_t PW_W[C1][BOTTLENECK_CH];  // 16 x 8
extern const data_t PW_B[BOTTLENECK_CH];

// classifier (1x1, BOTTLENECK_CH -> N_CLASSES)
extern const data_t CLS_W[BOTTLENECK_CH][N_CLASSES];
extern const data_t CLS_B[N_CLASSES];

} // namespace weights

#endif // CNN_WEIGHTS_H
