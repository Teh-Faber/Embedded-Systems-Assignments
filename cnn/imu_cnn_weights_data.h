#ifndef CNN_WEIGHTS_DATA_H
#define CNN_WEIGHTS_DATA_H

#include "imu_cnn_weights.h"

namespace weights {

// Written by train_cnn.py into trained_model/weights_cstyle_folded/

// ================= Input normalization =================
const int NORM_MEAN[N_CH] =
#include "trained_model/weights_cstyle_folded/layer_0_norm_MEAN.txt"
;

const istd_t NORM_INVSTD[N_CH] =
#include "trained_model/weights_cstyle_folded/layer_0_norm_INVSTD.txt"
;

// ================= CONV1 (k3, 6 -> 16) =================
const data_t CONV1_W[K * N_CH][C1] =
#include "trained_model/weights_cstyle_folded/layer_1_conv1_WEIGHTS.txt"
;

const data_t CONV1_B[C1] =
#include "trained_model/weights_cstyle_folded/layer_1_conv1_BIAS.txt"
;

// ================= DW k3 (depthwise, 16 -> 16) =================
const data_t DW_W[C1][K] =
#include "trained_model/weights_cstyle_folded/layer_2_dw3x3_WEIGHTS.txt"
;

const data_t DW_B[C1] =
#include "trained_model/weights_cstyle_folded/layer_2_dw3x3_BIAS.txt"
;

// ================= PW1x1 (1x1, 16 -> 8) =================
const data_t PW_W[C1][BOTTLENECK_CH] =
#include "trained_model/weights_cstyle_folded/layer_3_pw1x1_WEIGHTS.txt"
;

const data_t PW_B[BOTTLENECK_CH] =
#include "trained_model/weights_cstyle_folded/layer_3_pw1x1_BIAS.txt"
;

#if CNN_HEAD_DENSE
// ================= DENSE (flatten 5 bins x 8 -> N_CLASSES) =================
const data_t DENSE_W[NB * BOTTLENECK_CH][N_CLASSES] =
#include "trained_model/weights_cstyle_folded/layer_4_dense_WEIGHTS.txt"
;

const data_t DENSE_B[N_CLASSES] =
#include "trained_model/weights_cstyle_folded/layer_4_dense_BIAS.txt"
;
#else
// ================= CLS 1x1 (1x1, 8 -> N_CLASSES) =================
const data_t CLS_W[BOTTLENECK_CH][N_CLASSES] =
#include "trained_model/weights_cstyle_folded/layer_4_cls_1x1_WEIGHTS.txt"
;

const data_t CLS_B[N_CLASSES] =
#include "trained_model/weights_cstyle_folded/layer_4_cls_1x1_BIAS.txt"
;
#endif

} // namespace weights

#endif // CNN_WEIGHTS_DATA_H
