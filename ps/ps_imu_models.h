#ifndef PS_IMU_MODELS_H
#define PS_IMU_MODELS_H

/* Keep this tied to the same exported IPs that Vivado packages in the XSA. */
#include "../pl/ip/imu_cnn/drivers/imu_cnn_v1_0/src/ximu_cnn_hw.h"
#include "../pl/ip/imu_snn/drivers/imu_snn_v1_0/src/ximu_snn_hw.h"

#define IMU_MODEL_CLASSES XIMU_CNN_CONTROL_DEPTH_LOGITS_OUT
#define IMU_SNN_SPIKE_COUNTS 4u

#endif
